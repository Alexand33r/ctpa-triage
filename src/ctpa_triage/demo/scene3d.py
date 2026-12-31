"""Smooth 3D surfaces of one exported scan and an off-screen stage to photograph them.

Meshes are for display only: masks are lightly smoothed before the surface is extracted, and no
metric anywhere is computed from them.
"""

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pyvista as pv
from numpy.typing import NDArray
from scipy import ndimage
from scipy.spatial import cKDTree

from ctpa_triage.demo.flow import Flow, centreline
from ctpa_triage.demo.palette import BY_KEY, Rgb

VOXEL_MM = 1.5
BACKGROUND: Rgb = (11, 16, 24)
WINDOW_SHIFT = -0.3  # moves the model to the right so the left column stays free for text
SMOOTH_SIGMA = 1.1
TAUBIN_ITERATIONS = 40
OCCLUSION_MIN_DISTANCE = 2.2  # in scene radii: closer cameras draw without ambient occlusion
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
    voxels: NDArray[np.int64]  # (n, 3) indices of the mask in file (x, y, z) order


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
    marks: NDArray[np.uint8]
    lungs: NDArray[np.bool_]
    findings: dict[str, Any] = field(default_factory=dict)
    flow: Flow | None = None

    @property
    def focal(self) -> tuple[float, float, float]:
        """The scene centre as a camera focal point."""
        return (float(self.centre[0]), float(self.centre[1]), float(self.centre[2]))


def read_mask(path: Path) -> NDArray[np.float32]:
    """Read a NIfTI volume in file (x, y, z) order."""
    image = nib.Nifti1Image.from_filename(path)
    return np.asarray(np.asanyarray(image.dataobj), dtype=np.float32)


SMALL_MASK_VOXELS = 80


def _contour(values: NDArray[np.float32], shape: tuple[int, ...]) -> pv.PolyData:
    grid = pv.ImageData(dimensions=shape, spacing=(VOXEL_MM,) * 3, origin=(-2 * VOXEL_MM,) * 3)
    grid.point_data["m"] = values.ravel(order="F")
    surface: pv.PolyData = grid.contour([0.5], scalars="m")
    return surface


def mask_mesh(mask: NDArray[np.float32], smooth: bool = True) -> pv.PolyData | None:
    """Extract a surface from a binary mask, or None if the mask is empty.

    Smoothing is for display only. Small masks are not smoothed (it would erase them), so
    no marked clot is lost.
    """
    if not (mask > 0).any():
        return None
    padded = np.pad((mask > 0).astype(np.float32), 2)
    smooth = smooth and int((mask > 0).sum()) >= SMALL_MASK_VOXELS
    surface = _contour(
        ndimage.gaussian_filter(padded, SMOOTH_SIGMA) if smooth else padded, padded.shape
    )
    if smooth:
        surface = surface.smooth_taubin(n_iter=TAUBIN_ITERATIONS, pass_band=0.1)
    normals: pv.PolyData = surface.compute_normals(auto_orient_normals=False, split_vertices=False)
    return normals


def _anchor(mesh: pv.PolyData) -> NDArray[np.float64]:
    """The surface point nearest the mesh centroid, so rings and cameras land on the clot."""
    points = np.asarray(mesh.points, dtype=np.float64)
    centroid = np.asarray(mesh.center, dtype=np.float64)
    return np.asarray(points[int(np.argmin(((points - centroid) ** 2).sum(axis=1)))])


def _instances(
    labels: NDArray[np.float32], items: list[dict[str, Any]], key: str
) -> list[ClotMesh]:
    out = []
    for item in items:
        mask = labels == item["id"]
        mesh = mask_mesh(mask, smooth=True)
        if mesh is None:
            continue
        out.append(
            ClotMesh(
                int(item["id"]),
                str(item.get("outcome", "false_alarm")),
                mesh,
                _anchor(mesh),
                float(item["volume_ml"]),
                bool(item.get("central", False)),
                np.argwhere(mask),
            )
        )
    del key
    return out


def load_scene(case_dir: Path, findings: dict[str, Any]) -> Scene:
    """Build the surfaces of an exported scan.

    Raises:
        FileNotFoundError: an exported file is missing.
        ValueError: a marked clot is neither drawn nor counted as lost.
    """
    anatomy = {}
    for key, name in ANATOMY_FILES.items():
        mesh = mask_mesh(read_mask(case_dir / f"{name}.nii.gz"))
        if mesh is not None:
            anatomy[key] = mesh
    clots = _instances(read_mask(case_dir / "clots.nii.gz"), findings["clots"], "clots")
    lost = int(findings.get("lost_clots", 0))
    if len(clots) + lost != int(findings["reference_clots"]):
        raise ValueError(
            f"scan {case_dir.name}: {len(clots)} clots drawn and {lost} lost, but "
            f"{findings['reference_clots']} marked"
        )
    alarms = _instances(
        read_mask(case_dir / "model_regions.nii.gz"), findings["false_alarms"], "alarms"
    )
    tree = [anatomy[key].bounds for key in ("arteries", "veins") if key in anatomy]
    bounds = np.asarray(tree, dtype=np.float64).reshape(-1, 3, 2)
    bounds = np.stack([bounds[:, :, 0].min(axis=0), bounds[:, :, 1].max(axis=0)], axis=1)
    centre = bounds.mean(axis=1)
    radius = float(np.linalg.norm(bounds[:, 1] - bounds[:, 0]) / 2.0)
    ct = np.asarray(nib.Nifti1Image.from_filename(case_dir / "ct.nii.gz").dataobj, dtype=np.uint8)
    marks = _marks(
        read_mask(case_dir / "clots.nii.gz"), read_mask(case_dir / "model_regions.nii.gz"), findings
    )
    lungs = read_mask(case_dir / "lungs.nii.gz") > 0
    flow = _flow(read_mask(case_dir / "lung_arteries.nii.gz") > 0, clots)
    return Scene(
        case_dir.name, anatomy, clots, alarms, centre, radius, ct, marks, lungs, findings, flow
    )


def _flow(arteries: NDArray[np.bool_], clots: list[ClotMesh]) -> Flow | None:
    """The route to the largest marked clot that lies in the artery tree, if there is one."""
    order = sorted(range(len(clots)), key=lambda k: -clots[k].volume_ml)
    found = centreline(arteries, [clots[k].centre for k in order], VOXEL_MM)
    return None if found is None else replace(found, clot_index=order[found.clot_index])


MARK_CODES = {"found": 1, "missed": 2, "false_alarm": 3}


def _marks(
    clots: NDArray[np.float32], regions: NDArray[np.float32], findings: dict[str, Any]
) -> NDArray[np.uint8]:
    """Label volume of the outcomes: 1 found, 2 missed, 3 false alarm (display only)."""
    marks = np.zeros(clots.shape, dtype=np.uint8)
    for item in findings["clots"]:
        marks[clots == item["id"]] = MARK_CODES.get(str(item["outcome"]), 0)
    for item in findings["false_alarms"]:
        marks[regions == item["id"]] = MARK_CODES["false_alarm"]
    return marks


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
        self.occlusion = False
        self.actors: dict[str, Any] = {}
        self.base_colors: dict[str, Rgb] = {}
        for key, mesh in scene.anatomy.items():
            self.actors[key] = self._add(key, mesh, BY_KEY[key].color, key)
        for clot in scene.clots:
            name = f"clot{clot.ident}"
            self.actors[name] = self._add(name, clot.mesh, BY_KEY[clot.outcome].color, "clot")
        for alarm in scene.alarms:
            name = f"alarm{alarm.ident}"
            self.actors[name] = self._add(name, alarm.mesh, BY_KEY["false_alarm"].color, "alarm")
        self.cells: dict[str, Any] = {}
        if scene.flow is not None and "arteries" in scene.anatomy:
            behind, rest = split_wall(scene.anatomy["arteries"], scene.flow)
            for key, piece in (("wall_rest", rest), ("wall_behind", behind)):
                if piece is not None:
                    self.actors[key] = self._add(key, piece, BY_KEY["arteries"].color, key)
        low, high = scene.centre - scene.radius, scene.centre + scene.radius
        plane = pv.Plane(
            center=(*scene.centre[:2], low[2]),
            direction=(0, 0, 1),
            i_size=float(high[0] - low[0]),
            j_size=float(high[1] - low[1]),
        )
        self.actors["plane"] = self._add("plane", plane, (170, 200, 240), "plane")

    def set_plane(self, z: float | None) -> None:
        """Show the scanning plane at height ``z`` (mm), or hide it."""
        actor = self.actors["plane"]
        actor.SetVisibility(z is not None)
        if z is not None:
            actor.SetPosition(0.0, 0.0, z - float(self.scene.centre[2] - self.scene.radius))
            actor.GetProperty().SetOpacity(0.22)

    def _add(self, key: str, mesh: pv.PolyData, color: Rgb, kind: str) -> Any:
        self.base_colors[key] = color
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
        for cells in self.cells.values():
            cells.SetVisibility(False)
        for key, actor in self.actors.items():
            if key == "plane":
                continue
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
            chosen = (clot_colors or {}).get(key, self.base_colors[key])
            prop.SetColor([c / 255 for c in chosen])

    def set_cells(self, key: str, points: NDArray[np.float64], color: Rgb, size_mm: float) -> None:
        """Show small round particles (blood cells) at ``points``; ``size_mm`` is their diameter.

        Call after ``apply``, which hides every particle layer. No points hides the layer.
        """
        old = self.cells.pop(key, None)
        if old is not None:
            self.plotter.remove_actor(old)
        if len(points) == 0:
            return
        height = float(self.size[1])
        view = np.deg2rad(self.plotter.camera.GetViewAngle())
        eye = np.asarray(self.plotter.camera_position[0], dtype=np.float64)
        near = float(np.linalg.norm(points - eye, axis=1).mean())
        pixels = max(2.0, size_mm * height / (2.0 * np.tan(view / 2.0) * max(near, 1.0)))
        actor = self.plotter.add_mesh(
            pv.PolyData(np.asarray(points, dtype=np.float64)),
            color=[c / 255 for c in color],
            render_points_as_spheres=True,
            point_size=float(pixels),
            ambient=0.6,
            lighting=False,
        )
        self.cells[key] = actor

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
        self._set_occlusion(camera.distance > OCCLUSION_MIN_DISTANCE * self.scene.radius)
        self.plotter.camera.SetWindowCenter(WINDOW_SHIFT, 0.0)
        self.plotter.renderer.ResetCameraClippingRange()

    def _set_occlusion(self, wanted: bool) -> None:
        """Ambient occlusion in overview shots; close-ups draw without it (it bands up there)."""
        if wanted and not self.occlusion:
            self.plotter.enable_ssao(radius=12.0, bias=1.0, kernel_size=128, blur=True)
        elif self.occlusion and not wanted:
            self.plotter.disable_ssao()
        self.occlusion = wanted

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

    def surface_point(
        self, key: str, anchor: tuple[float, float]
    ) -> tuple[NDArray[np.float64], tuple[float, float]]:
        """Return the visible surface point of layer ``key`` nearest to the pixel ``anchor``.

        Only points facing the camera are considered, so a leader line never ends in empty space
        or behind the structure. Returns the world point and its pixel position.
        """
        mesh = self.scene.anatomy[key]
        points = np.asarray(mesh.points, dtype=np.float64)
        normals = np.asarray(mesh.point_data["Normals"], dtype=np.float64)
        eye = np.asarray(self.plotter.camera_position[0], dtype=np.float64)
        facing = np.einsum("ij,ij->i", normals, eye - points) > 0
        points = points[facing] if facing.any() else points
        pixels = self.project(points)
        nearest = int(np.argmin(np.hypot(pixels[:, 0] - anchor[0], pixels[:, 1] - anchor[1])))
        return points[nearest], (float(pixels[nearest, 0]), float(pixels[nearest, 1]))

    def close(self) -> None:
        """Release the window."""
        self.plotter.close()


def split_wall(mesh: pv.PolyData, flow: Flow) -> tuple[pv.PolyData | None, pv.PolyData | None]:
    """Split the artery surface into the part behind the clot and the rest (display only)."""
    if len(flow.behind) == 0:
        return None, mesh
    points = np.asarray(mesh.points, dtype=np.float64)
    near_behind = np.asarray(cKDTree(flow.behind).query(points)[0], dtype=np.float64)
    near_rest = (
        np.asarray(cKDTree(flow.elsewhere).query(points)[0], dtype=np.float64)
        if len(flow.elsewhere)
        else near_behind + 1
    )
    behind = near_behind < near_rest
    pieces: list[pv.PolyData | None] = []
    for chosen in (behind, ~behind):
        part = mesh.extract_points(chosen.tolist(), adjacent_cells=False) if chosen.any() else None
        pieces.append(
            None
            if part is None or part.n_points == 0
            else part.extract_surface(algorithm="dataset_surface")
        )
    return pieces[0], pieces[1]


def silhouette(frame: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Pixels that are not background: where the 3D model is."""
    difference = np.abs(frame.astype(np.int16) - np.array(BACKGROUND, dtype=np.int16)).max(axis=2)
    return np.asarray(difference > 30)
