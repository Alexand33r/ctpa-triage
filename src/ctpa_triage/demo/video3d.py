"""Render the rotating 3D video: vessel tree, clot marking and model clots, then the numbers.

Everything is drawn from the NIfTI masks written by ``clot export`` (CAD-PE scans only), with a
small point renderer in numpy, so no GPU or browser is needed.
"""

import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from ctpa_triage.demo.content import ATTRIBUTION, CLOT_GROUPS, LOCALIZATION
from ctpa_triage.demo.video import (
    ACCENT,
    BACKGROUND,
    HEIGHT,
    MUTED,
    TEXT,
    WIDTH,
    VideoError,
    _font,
    _text_frame,
    _wrap,
)

FPS = 24
STAGE_SECONDS = 18.0
SPIN_DEGREES = 300.0
MAX_POINTS = 200_000
VOXEL_MM = 1.5
LAYERS = ("lung_arteries", "lung_veins", "truth", "model")
ARTERY = np.array([70, 130, 255], dtype=np.float32)
VEIN = np.array([200, 80, 220], dtype=np.float32)
RADIOLOGIST = np.array([60, 220, 90], dtype=np.float32)
MODEL = np.array([255, 70, 70], dtype=np.float32)
Frame = Image.Image


@dataclass(frozen=True)
class Scene:
    """Voxel centres of every layer of one scan, in mm around the lung centre."""

    case_id: str
    points: dict[str, NDArray[np.float32]]
    radius: float


def _centres(path: Path, limit: int, rng: np.random.Generator) -> NDArray[np.float32]:
    image = nib.Nifti1Image.from_filename(path)
    voxels = np.argwhere(np.asanyarray(image.dataobj) > 0).astype(np.float32)
    if len(voxels) > limit:
        voxels = voxels[rng.choice(len(voxels), limit, replace=False)]
    return voxels * float(abs(image.affine[0, 0]))


def load_scene(directory: Path, case_id: str) -> Scene:
    """Read the vessel and clot masks of a scan exported by ``clot export``.

    Raises:
        VideoError: a mask is missing, for example because the vessels were not computed.
    """
    rng = np.random.default_rng(42)
    points = {}
    for name in LAYERS:
        path = directory / case_id / f"{name}.nii.gz"
        if not path.is_file():
            raise VideoError(f"missing {case_id}/{name}.nii.gz")
        points[name] = _centres(path, MAX_POINTS if name.startswith("lung") else 20_000, rng)
    everything = np.concatenate(list(points.values()))
    centre = (everything.min(axis=0) + everything.max(axis=0)) / 2.0
    points = {name: values - centre for name, values in points.items()}
    radius = float(np.abs(np.concatenate(list(points.values()))).max())
    return Scene(case_id, points, radius)


def _rotate(points: NDArray[np.float32], degrees: float) -> NDArray[np.float32]:
    angle = np.deg2rad(degrees)
    cos, sin = np.cos(angle), np.sin(angle)
    x = points[:, 0] * cos + points[:, 1] * sin
    depth = -points[:, 0] * sin + points[:, 1] * cos
    return np.stack([x, points[:, 2], depth], axis=1).astype(np.float32)


def draw_scene(scene: Scene, degrees: float, radiologist: float, model: float) -> Frame:
    """Draw one frame: vessels always, clot layers lit by ``radiologist`` and ``model`` in 0..1."""
    layers = (
        ("lung_arteries", ARTERY, 0.45, 1),
        ("lung_veins", VEIN, 0.4, 1),
        ("truth", RADIOLOGIST, radiologist, 2),
        ("model", MODEL, model, 2),
    )
    xs, ys, depths, colors, sizes = [], [], [], [], []
    for name, color, strength, pixels in layers:
        if strength <= 0:
            continue
        rotated = _rotate(scene.points[name], degrees)
        shade = 0.55 + 0.45 * (rotated[:, 2] / scene.radius + 1.0) / 2.0
        xs.append(rotated[:, 0])
        ys.append(rotated[:, 1])
        depths.append(rotated[:, 2] + (scene.radius if pixels == 2 else 0.0))
        colors.append(color[None, :] * shade[:, None] * min(1.0, 0.45 + strength))
        sizes.append(np.full(len(rotated), pixels))
    x, y = np.concatenate(xs), np.concatenate(ys)
    depth, color, size = np.concatenate(depths), np.concatenate(colors), np.concatenate(sizes)
    scale = 0.46 * HEIGHT / scene.radius
    px = np.rint(WIDTH / 2 + x * scale).astype(int)
    py = np.rint(HEIGHT / 2 - y * scale).astype(int)
    canvas = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    canvas[:] = BACKGROUND
    order = np.argsort(depth)
    footprint = np.ceil(size * VOXEL_MM * scale).astype(int) + 1
    for dx in range(int(footprint.max())):
        for dy in range(int(footprint.max())):
            selected = order[(footprint[order] > dx) & (footprint[order] > dy)]
            sx = np.clip(px[selected] + dx, 0, WIDTH - 1)
            sy = np.clip(py[selected] + dy, 0, HEIGHT - 1)
            canvas[sy, sx] = np.clip(color[selected], 0, 255).astype(np.uint8)
    return Image.fromarray(canvas)


def _caption(frame: Frame, title: str, body: str) -> Frame:
    draw = ImageDraw.Draw(frame)
    draw.text((50, 36), title, fill=TEXT, font=_font(40))
    for index, line in enumerate(_wrap(draw, body, _font(26), 520)):
        draw.text((50, 96 + index * 36), line, fill=MUTED, font=_font(26))
    return frame


def scene_frames(scene: Scene, seconds: float = STAGE_SECONDS) -> Iterator[Frame]:
    """Yield the frames of one scan: vessels, then radiologist clots, then the model's clots."""
    count = round(seconds * FPS)
    for index in range(count):
        progress = index / count
        degrees = SPIN_DEGREES * progress
        radiologist = float(np.clip((progress - 0.22) / 0.1, 0.0, 1.0))
        model = float(np.clip((progress - 0.55) / 0.1, 0.0, 1.0))
        frame = draw_scene(scene, degrees, radiologist, model)
        if progress < 0.22:
            title, body = (
                "The pulmonary vessel tree",
                (
                    f"CAD-PE scan {scene.case_id}. Arteries in blue, veins in purple, found by "
                    "TotalSegmentator."
                ),
            )
        elif progress < 0.55:
            title, body = (
                "The radiologist's marking",
                ("Green is where a radiologist marked blood clots: real ground truth."),
            )
        else:
            title, body = (
                "The model's clots",
                ("Red is what the model flagged on this held-out scan, at 1 false alarm per scan."),
            )
        yield _caption(frame, title, body)


def _numbers_frame() -> Frame:
    frame = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(frame)
    draw.text((80, 50), "How well does it find clots?", fill=TEXT, font=_font(48))
    rows = [*LOCALIZATION, *CLOT_GROUPS]
    for index, (label, value) in enumerate(rows):
        y = 140 + index * 48 + (24 if index >= len(LOCALIZATION) else 0)
        draw.text((80, y), label, fill=TEXT, font=_font(28))
        draw.rectangle((520, y + 4, 520 + int(600 * value), y + 32), fill=ACCENT)
        draw.text((530 + int(600 * value), y), f"{value:.2f}", fill=TEXT, font=_font(28))
    note = (
        "Share of marked clots found, mean over 5 folds. 89 of 91 scans contain clots: "
        "localization, not triage. Research use only."
    )
    for index, line in enumerate(_wrap(draw, note, _font(24), WIDTH - 160)):
        draw.text((80, 600 + index * 32), line, fill=MUTED, font=_font(24))
    return frame


def video_frames(directory: Path, case_ids: list[str]) -> Iterator[Frame]:
    """Yield every frame: intro, a rotation per scan, the pipeline, the numbers, attribution."""
    scenes = [load_scene(directory, case_id) for case_id in case_ids]
    intro = _text_frame(
        "Triage and clot localization on CT",
        "Where is the clot? Three held-out scans: the vessel tree, the radiologist and the model.",
    )
    for _ in range(4 * FPS):
        yield intro
    for scene in scenes:
        yield from scene_frames(scene)
    pipeline = _text_frame(
        "How a scan becomes a model input",
        "Clip the Hounsfield values, find the lungs, keep the body, crop around the lungs, "
        "resize. The same code prepares the RSPECT triage data and these scans.",
    )
    for _ in range(8 * FPS):
        yield pipeline
    numbers = _numbers_frame()
    for _ in range(10 * FPS):
        yield numbers
    attribution = _text_frame("Attribution", ATTRIBUTION)
    for _ in range(5 * FPS):
        yield attribution


def render_clot_video(
    directory: Path, case_ids: list[str], output: Path, ffmpeg: str = "ffmpeg"
) -> float:
    """Write an H.264 mp4 and return its length in seconds."""
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
        "-framerate", str(FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output),
    ]  # fmt: skip
    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
    except OSError as error:
        raise VideoError(f"cannot start ffmpeg ({type(error).__name__})") from None
    assert process.stdin is not None
    count = 0
    try:
        for frame in video_frames(directory, case_ids):
            process.stdin.write(frame.tobytes())
            count += 1
    finally:
        process.stdin.close()
        code = process.wait()
    if code != 0:
        raise VideoError(f"ffmpeg exited with code {code}")
    return count / FPS
