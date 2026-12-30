"""Smooth 3D surfaces of one exported scan and an off-screen stage to photograph them.

Meshes are for display only: masks are lightly smoothed before the surface is extracted, and no
metric anywhere is computed from them.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pyvista as pv
from numpy.typing import NDArray
from scipy import ndimage

from ctpa_triage.demo.palette import BY_KEY, Rgb

VOXEL_MM = 1.5
BACKGROUND: Rgb = (11, 16, 24)
WINDOW_SHIFT = -0.3  # moves the model to the right so the left column stays free for text
SMOOTH_SIGMA = 1.1
TAUBIN_ITERATIONS = 40
ANATOMY_FILES = {
    "lungs": "lungs",
    "airways": "lung_airways",
    "arteries": "lung_arteries",
    "veins": "lung_veins",
}


@dataclass(frozen=True)
class ClotMesh:
    """One clot (or false alarm) surface with the facts the captions need."""

    ident: int
    outcome: str
    mesh: pv.PolyData
    centre: NDArray[np.float64]
    volume_ml: float
    central: bool


@dataclass
class Scene:
    """Everything drawn for one scan, in millimetres, plus the CT for slice shots."""

    case_id: str
    anatomy: dict[str, pv.PolyData]
    clots: list[ClotMesh]
    alarms: list[ClotMesh]
    centre: NDArray[np.float64]
    radius: float
    ct: NDArray[np.uint8]
    findings: dict[str, Any] = field(default_factory=dict)

    @property
    def focal(self) -> tuple[float, float, float]:
        """The scene centre as a camera focal point."""
        return (float(self.centre[0]), float(self.centre[1]), float(self.centre[2]))


def read_mask(path: Path) -> NDArray[np.float32]:
    """Read a NIfTI volume in file (x, y, z) order."""
    image = nib.Nifti1Image.from_filename(path)
    return np.asarray(np.asanyarray(image.dataobj), dtype=np.float32)


def mask_mesh(mask: NDArray[np.float32], smooth: bool = True) -> pv.PolyData | None:
    """Extract a smooth surface from a binary mask, or None if the mask is empty."""
    if not (mask > 0).any():
        return None
    padded = np.pad((mask > 0).astype(np.float32), 2)
    field_values = ndimage.gaussian_filter(padded, SMOOTH_SIGMA) if smooth else padded
    grid = pv.ImageData(
        dimensions=padded.shape, spacing=(VOXEL_MM,) * 3, origin=(-2 * VOXEL_MM,) * 3
    )
    grid.point_data["m"] = field_values.ravel(order="F")
    surface = grid.contour([0.5], scalars="m")
    if surface.n_points == 0:
        return None
    if smooth:
        surface = surface.smooth_taubin(n_iter=TAUBIN_ITERATIONS, pass_band=0.1)
    normals: pv.PolyData = surface.compute_normals(auto_orient_normals=False, split_vertices=False)
    return normals


def _instances(
    labels: NDArray[np.float32], items: list[dict[str, Any]], key: str
) -> list[ClotMesh]:
    out = []
    for item in items:
        mesh = mask_mesh(labels == item["id"], smooth=True)
        if mesh is None:
            continue
        out.append(
            ClotMesh(
                int(item["id"]),
                str(item.get("outcome", "false_alarm")),
                mesh,
                np.asarray(mesh.center, dtype=np.float64),
                float(item["volume_ml"]),
                bool(item.get("central", False)),
            )
        )
    del key
    return out


def load_scene(case_dir: Path, findings: dict[str, Any]) -> Scene:
    """Build the surfaces of an exported scan.

    Raises:
        FileNotFoundError: an exported file is missing.
    """
    anatomy = {}
    for key, name in ANATOMY_FILES.items():
        mesh = mask_mesh(read_mask(case_dir / f"{name}.nii.gz"))
        if mesh is not None:
            anatomy[key] = mesh
    clots = _instances(read_mask(case_dir / "clots.nii.gz"), findings["clots"], "clots")
    alarms = _instances(
        read_mask(case_dir / "model_regions.nii.gz"), findings["false_alarms"], "alarms"
    )
    tree = [anatomy[key].bounds for key in ("arteries", "veins") if key in anatomy]
    bounds = np.asarray(tree, dtype=np.float64).reshape(-1, 3, 2)
    bounds = np.stack([bounds[:, :, 0].min(axis=0), bounds[:, :, 1].max(axis=0)], axis=1)
    centre = bounds.mean(axis=1)
    radius = float(np.linalg.norm(bounds[:, 1] - bounds[:, 0]) / 2.0)
    ct = np.asarray(nib.Nifti1Image.from_filename(case_dir / "ct.nii.gz").dataobj, dtype=np.uint8)
    return Scene(case_dir.name, anatomy, clots, alarms, centre, radius, ct, findings)


@dataclass(frozen=True)
class Look:
    """How one layer is drawn right now: opacity 0 hides it."""

    opacity: float = 0.0
    style: str = "surface"
    emphasis: float = 0.0


@dataclass(frozen=True)
class Camera:
    """Orbit camera: angles in degrees, distance in millimetres, focal point in world mm."""

    azimuth: float
    elevation: float
    distance: float
    focal: tuple[float, float, float]
    view_angle: float = 30.0


class Stage:
    """An off-screen VTK window with soft light, ambient occlusion and anti-aliasing."""

    def __init__(self, scene: Scene, size: tuple[int, int]) -> None:
        pv.OFF_SCREEN = True
        self.scene = scene
        self.size = size
        factory: Any = pv.Plotter
        self.plotter: Any = factory(off_screen=True, window_size=list(size))
        self.plotter.set_background([c / 255 for c in BACKGROUND])
        self.plotter.enable_lightkit()
        self.plotter.enable_anti_aliasing("ssaa")
        self.plotter.enable_ssao(radius=12.0, bias=1.0, kernel_size=128, blur=True)
        self.actors: dict[str, Any] = {}
        for key, mesh in scene.anatomy.items():
            self.actors[key] = self._add(mesh, BY_KEY[key].color, key)
        for clot in scene.clots:
            self.actors[f"clot{clot.ident}"] = self._add(
                clot.mesh, BY_KEY[clot.outcome].color, "clot"
            )
        for alarm in scene.alarms:
            self.actors[f"alarm{alarm.ident}"] = self._add(
                alarm.mesh, BY_KEY["false_alarm"].color, "alarm"
            )

    def _add(self, mesh: pv.PolyData, color: Rgb, kind: str) -> Any:
        actor = self.plotter.add_mesh(
            mesh,
            color=[c / 255 for c in color],
            smooth_shading=True,
            specular=0.25 if kind in ("clot", "alarm") else 0.05,
            ambient=0.25,
            opacity=1.0,
        )
        actor.SetVisibility(False)
        return actor

    def apply(self, looks: dict[str, Look], clot_colors: dict[str, Rgb] | None = None) -> None:
        """Show, hide and style layers. Keys not listed are hidden."""
        for key, actor in self.actors.items():
            look = looks.get(key, Look())
            actor.SetVisibility(look.opacity > 0)
            prop = actor.GetProperty()
            prop.SetOpacity(look.opacity)
            if look.style == "wire":
                prop.SetRepresentationToWireframe()
                prop.SetLineWidth(2.5)
            else:
                prop.SetRepresentationToSurface()
            prop.SetAmbient(0.25 + 0.55 * look.emphasis)
            if clot_colors and key in clot_colors:
                prop.SetColor([c / 255 for c in clot_colors[key]])

    def set_camera(self, camera: Camera) -> None:
        """Place the camera on an orbit around ``camera.focal``."""
        azimuth, elevation = np.deg2rad(camera.azimuth), np.deg2rad(camera.elevation)
        offset = camera.distance * np.array(
            [
                np.sin(azimuth) * np.cos(elevation),
                -np.cos(azimuth) * np.cos(elevation),
                np.sin(elevation),
            ]
        )
        focal = np.asarray(camera.focal)
        self.plotter.camera_position = [tuple(focal + offset), tuple(focal), (0.0, 0.0, 1.0)]
        self.plotter.camera.SetViewAngle(camera.view_angle)
        self.plotter.camera.SetWindowCenter(WINDOW_SHIFT, 0.0)
        self.plotter.renderer.ResetCameraClippingRange()

    def render(self) -> NDArray[np.uint8]:
        """Return the current frame as an RGB array."""
        self.plotter.render()
        return np.asarray(self.plotter.screenshot(return_img=True), dtype=np.uint8)

    def project(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map world points (n, 3) to pixel positions (n, 2), origin at the top left."""
        width, height = self.size
        camera = self.plotter.camera
        matrix = np.empty((4, 4))
        vtk_matrix = camera.GetCompositeProjectionTransformMatrix(width / height, -1, 1)
        for row in range(4):
            for column in range(4):
                matrix[row, column] = vtk_matrix.GetElement(row, column)
        homogeneous = np.c_[points, np.ones(len(points))] @ matrix.T
        ndc = homogeneous[:, :2] / homogeneous[:, 3:4]
        pixels: NDArray[np.float64] = np.c_[
            (ndc[:, 0] + 1) / 2 * width, (1 - ndc[:, 1]) / 2 * height
        ]
        return pixels

    def close(self) -> None:
        """Release the window."""
        self.plotter.close()


def silhouette(frame: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Pixels that are not background: where the 3D model is."""
    difference = np.abs(frame.astype(np.int16) - np.array(BACKGROUND, dtype=np.int16)).max(axis=2)
    return np.asarray(difference > 30)
