"""The explainer film: real CAD-PE scans, smooth 3D surfaces, plain-words labels and numbers.

The story is "Is there a clot? Where is it? How sure can we be?": question card, hook, why it
matters, anatomy, the doctor's marks, the model's answer, an honest miss, how it was built,
results, a worklist illustration with the real RSPECT result, end card. Everything drawn comes
from the exported scans and the result files; labels are asserted to stay in the safe area and
off the 3D model. Each shot is
a function of its progress ``t`` in 0..1, so any moment can be rendered on its own.
"""

import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from ctpa_triage.clot.headline import Headline
from ctpa_triage.demo.flow import Flow, along, stream
from ctpa_triage.demo.joint import JointSummary
from ctpa_triage.demo.palette import ARTERIES, BY_KEY, DOCTOR, Layer, Rgb
from ctpa_triage.demo.scene3d import (
    BACKGROUND,
    VOXEL_MM,
    Camera,
    ClotMesh,
    Look,
    Scene,
    Stage,
    silhouette,
)

WIDTH, HEIGHT, FPS = 1920, 1080, 30
SAFE = 96
TEXT: Rgb = (240, 244, 250)
MUTED: Rgb = (170, 180, 194)
PANEL: Rgb = (24, 32, 44)
MAX_WORDS = 14
LEFT = 640  # width of the text column; the 3D model lives to the right of it
FONT_FILE = Path(__file__).parent / "fonts" / "Inter.ttf"
Frame = NDArray[np.uint8]
Notes = Callable[["Canvas"], None]


class FilmError(Exception):
    """The film cannot be rendered or violates a layout rule."""


@cache
def font(size: int, weight: int = 500) -> ImageFont.FreeTypeFont:
    """Return Inter (SIL Open Font License) at ``size`` pixels and the given weight."""
    face = ImageFont.truetype(str(FONT_FILE), size)
    face.set_variation_by_axes([float(min(32, max(14, size))), float(weight)])
    return face


def ease(t: float) -> float:
    """Smooth start and stop."""
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def part(t: float, start: float, end: float) -> float:
    """Progress of ``t`` between ``start`` and ``end``, clamped to 0..1."""
    return min(1.0, max(0.0, (t - start) / (end - start)))


def wrap(
    draw: ImageDraw.ImageDraw, text: str, size: int, width: int, weight: int = 500
) -> list[str]:
    """Split ``text`` into lines no wider than ``width`` pixels."""
    lines: list[str] = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if draw.textlength(candidate, font=font(size, weight)) <= width:
            line = candidate
        else:
            lines.append(line)
            line = word
    return [*lines, line] if line else lines


@dataclass
class Box:
    """A drawn text block, kept so layout rules can be checked."""

    x: int
    y: int
    w: int
    h: int
    words: int
    solid: bool = False


class Canvas:
    """A frame being annotated: draws text, labels with leader lines, legend and counters."""

    def __init__(self, base: Frame, model: NDArray[np.bool_] | None = None) -> None:
        self.image = Image.fromarray(base)
        self.draw = ImageDraw.Draw(self.image, "RGBA")
        self.model = model
        self.boxes: list[Box] = []

    def text(
        self,
        xy: tuple[int, int],
        text: str,
        size: int = 44,
        fill: Rgb = TEXT,
        width: int = LEFT,
        weight: int = 500,
        panel: bool = False,
    ) -> Box:
        """Draw wrapped text with its top-left at ``xy`` and return its box.

        With ``panel`` the text sits on a solid panel, so it may cross the 3D model.
        """
        x, y = xy
        lines = wrap(self.draw, text, size, width, weight)
        if panel:
            span = int(max(self.draw.textlength(line, font=font(size, weight)) for line in lines))
            self.draw.rounded_rectangle(
                (x - 16, y - 8, x + span + 16, y + int(size * 1.28) * len(lines) + 4),
                14,
                fill=(*PANEL, 245),
            )
        for index, line in enumerate(lines):
            self.draw.text(
                (x, y + index * int(size * 1.28)), line, fill=fill, font=font(size, weight)
            )
        used = int(max(self.draw.textlength(line, font=font(size, weight)) for line in lines))
        box = Box(x, y, used, int(size * 1.28) * len(lines), len(text.split()), panel)
        self.boxes.append(box)
        return box

    def label(self, y: int, title: str, body: str, color: Rgb, target: tuple[float, float]) -> Box:
        """A panel in the left column with a leader line to ``target`` (pixels on the model)."""
        x, width, height = SAFE, LEFT - SAFE, 210
        self.draw.rounded_rectangle((x, y, x + width, y + height), 16, fill=(*PANEL, 240))
        self.draw.rectangle((x, y, x + 10, y + height), fill=color)
        self.draw.text((x + 32, y + 18), title, fill=TEXT, font=font(42, 650))
        for index, line in enumerate(wrap(self.draw, body, 32, width - 60)):
            self.draw.text((x + 32, y + 78 + index * 42), line, fill=MUTED, font=font(32))
        edge = (x + width, y + height // 2)
        self.draw.line((*edge, *target), fill=(*color, 235), width=4)
        self.draw.ellipse(
            (target[0] - 9, target[1] - 9, target[0] + 9, target[1] + 9),
            fill=color,
            outline=TEXT,
            width=2,
        )
        box = Box(x, y, width, height, len(title.split()) + len(body.split()))
        self.boxes.append(box)
        return box

    def legend(self, layers: list[Layer]) -> None:
        """A small persistent legend of the layers now visible."""
        if not layers:
            return
        row = 46
        size = 30
        width = max(int(self.draw.textlength(layer.label, font=font(size))) for layer in layers)
        top = HEIGHT - SAFE - row * len(layers)
        self.draw.rounded_rectangle(
            (SAFE - 16, top - 12, SAFE + 62 + width + 8, HEIGHT - SAFE + 10),
            14,
            fill=(*PANEL, 235),
        )
        for index, layer in enumerate(layers):
            cy = top + index * row
            self.mark((SAFE + 15, cy + 17), 13, layer.key, layer.color)
            self.draw.text((SAFE + 46, cy), layer.label, fill=TEXT, font=font(size))
        self.boxes.append(Box(SAFE, top, width + 46, row * len(layers), len(layers), True))

    def mark(self, centre: tuple[float, float], radius: int, key: str, color: Rgb) -> None:
        """A symbol of an outcome with its non-colour cue: solid, solid with a ring, hollow."""
        x, y = centre
        box = (x - radius, y - radius, x + radius, y + radius)
        if key == "false_alarm":
            self.draw.ellipse(box, outline=color, width=4)
        else:
            self.draw.ellipse(box, fill=color)
            if key == "missed":
                grown = radius + 6
                self.draw.ellipse(
                    (x - grown, y - grown, x + grown, y + grown), outline=TEXT, width=3
                )

    def ring(self, centre: tuple[float, float], radius: float, color: Rgb, width: int = 5) -> None:
        """A ring around something on the model."""
        x, y = centre
        self.draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius), outline=color, width=width
        )

    def counters(self, y: int, items: list[tuple[str, int]]) -> None:
        """Three separate counters, each in the colour and cue of its outcome."""
        x = SAFE
        self.draw.rounded_rectangle((SAFE - 16, y - 10, SAFE + 800, y + 76), 14, fill=(*PANEL, 235))
        for key, count in items:
            layer = BY_KEY[key]
            self.mark((x + 22, y + 30), 14, key, layer.color)
            number = str(count)
            self.draw.text((x + 52, y), number, fill=layer.color, font=font(52, 700))
            width = int(self.draw.textlength(number, font=font(52, 700)))
            short = {"found": "found", "missed": "missed", "false_alarm": "false alarms"}[key]
            self.draw.text((x + 64 + width, y + 16), short, fill=TEXT, font=font(30))
            x += 64 + width + int(self.draw.textlength(short, font=font(30))) + 36

    def inset(self, image: Image.Image, xy: tuple[int, int], caption: str) -> None:
        """A CT slice in a frame with a caption above it."""
        x, y = xy
        self.text((x, y - 50), caption, 30, MUTED, LEFT, panel=True)
        self.image.paste(image, (x, y))
        self.boxes.append(Box(x, y, image.width, image.height, 0, True))
        self.draw.rectangle(
            (x - 2, y - 2, x + image.width + 1, y + image.height + 1), outline=MUTED
        )

    def check(self) -> None:
        """Raise FilmError if a box leaves the safe area or covers the 3D model."""
        for box in self.boxes:
            if box.x < SAFE - 1 or box.y < 32 or box.x + box.w > WIDTH - SAFE + 1:
                raise FilmError(f"label outside the safe area at {box.x},{box.y}")
            if box.y + box.h > HEIGHT - SAFE // 2:
                raise FilmError(f"label outside the safe area at {box.x},{box.y}")
            if box.words > MAX_WORDS * 3:
                raise FilmError("too many words on screen")
            if self.model is not None and not box.solid:
                covered = self.model[box.y : box.y + box.h, box.x : box.x + box.w]
                if covered.mean() > 0.02:
                    raise FilmError(f"label covers the 3D model at {box.x},{box.y}")
        for index, one in enumerate(self.boxes):
            for other in self.boxes[index + 1 :]:
                if (
                    one.x < other.x + other.w
                    and other.x < one.x + one.w
                    and one.y < other.y + other.h
                    and other.y < one.y + one.h
                ):
                    raise FilmError(
                        f"text overlaps text at {one.x},{one.y} and {other.x},{other.y}"
                    )

    def done(self) -> Frame:
        """Check the layout and return the frame."""
        self.check()
        return np.asarray(self.image.convert("RGB"), dtype=np.uint8)


def blank() -> Frame:
    """A background-coloured frame."""
    return np.full((HEIGHT, WIDTH, 3), BACKGROUND, dtype=np.uint8)


def ct_slice(scene: Scene, index: int) -> NDArray[np.uint8]:
    """One axial CT slice with the spine at the bottom (radiology convention)."""
    return np.ascontiguousarray(scene.ct[:, :, index].T)


def slice_image(scene: Scene, index: int, side: int, marks: bool = False) -> Image.Image:
    """A slice as an RGB image; with ``marks`` the outcomes are tinted on it (display only)."""
    grey = ct_slice(scene, index)
    rgb = np.stack([grey] * 3, axis=2)
    if marks:
        codes = scene.marks[:, :, index].T
        for key, code in (("found", 1), ("missed", 2), ("false_alarm", 3)):
            rgb[codes == code] = BY_KEY[key].color
    return Image.fromarray(rgb).resize((side, side), Image.Resampling.BILINEAR)


def slice_of(clot: ClotMesh) -> int:
    """Index of the CT slice with clot voxels that is nearest to the clot's centre."""
    levels = clot.voxels[:, 2]
    return int(levels[np.argmin(np.abs(levels - clot.centre[2] / VOXEL_MM))])


def ring_point(clot: ClotMesh) -> tuple[int, int]:
    """The clot voxel on its slice nearest the middle of the clot there, as (x, y).

    A branched clot's centroid can lie outside the clot; this point never does.
    """
    here = clot.voxels[clot.voxels[:, 2] == slice_of(clot), :2]
    nearest = here[int(np.argmin(((here - here.mean(axis=0)) ** 2).sum(axis=1)))]
    return int(nearest[0]), int(nearest[1])


def ring_on(
    image: Image.Image, scene: Scene, clot: ClotMesh, color: Rgb, radius: float | None = None
) -> Image.Image:
    """Draw a ring around ``clot`` on a slice image of the scene (display only)."""
    draw = ImageDraw.Draw(image)
    scale = image.width / scene.ct.shape[0]
    x, y = ring_point(clot)
    cx, cy = (x + 0.5) * scale, (y + 0.5) * scale
    r = radius or max(20.0, 0.12 * image.width)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=4)
    return image


def slice_with_ring(scene: Scene, clot: ClotMesh, side: int, color: Rgb) -> Image.Image:
    """The slice through ``clot`` with a ring around it."""
    return ring_on(slice_image(scene, slice_of(clot), side), scene, clot, color)


def crop_around(scene: Scene, clot: ClotMesh, side: int, marks: bool = False) -> Image.Image:
    """A square close-up of the slice through ``clot``, centred on it."""
    full = slice_image(scene, slice_of(clot), scene.ct.shape[0], marks)
    half = 40
    x, y = ring_point(clot)
    cx = int(np.clip(x, half, scene.ct.shape[0] - half))
    cy = int(np.clip(y, half, scene.ct.shape[1] - half))
    return full.crop((cx - half, cy - half, cx + half, cy + half)).resize(
        (side, side), Image.Resampling.BILINEAR
    )


def marked_total(scene: Scene) -> int:
    """How many clots the doctor marked in this scan, including any too small to draw."""
    return int(scene.findings.get("reference_clots", len(scene.clots)))


def lost_count(scene: Scene) -> int:
    """Marked clots that vanished when the scan was resampled; they count as missed."""
    return int(scene.findings.get("lost_clots", 0))


@dataclass(frozen=True)
class Shot:
    """One shot: its length in seconds and a function from progress 0..1 to a frame."""

    name: str
    seconds: float
    render: Callable[[float], Frame]
    captions: tuple[tuple[float, float, str], ...] = field(default_factory=tuple)


# --------------------------------------------------------------------------- 1 and 2: hook, why


QUESTIONS = ("Is there a clot?", "Where is it?", "How sure can we be?")


def question() -> Shot:
    """Opening card: the three questions the film answers, one after another."""

    def render(t: float) -> Frame:
        canvas = Canvas(blank())
        for index, line in enumerate(QUESTIONS):
            if t >= 0.25 * index:
                canvas.text((SAFE, 300 + 170 * index), line, 92, width=1730, weight=700)
        return canvas.done()

    return Shot("question", 6.0, render, ((0.05, 0.95, " ".join(QUESTIONS)),))


def hook(scene: Scene) -> Shot:
    """Shot 1: the real scan scrolls to the slice with a clot, and the clot is ringed."""
    target = max(scene.clots, key=lambda c: c.volume_ml)
    last = slice_of(target)
    slices = scene.ct.shape[2]
    sentence = "Somewhere in these images is a blood clot."
    reveal = "Here it is, marked by a doctor."

    def render(t: float) -> Frame:
        position = int(ease(min(1.0, t / 0.8)) * last)
        canvas = Canvas(blank())
        image = slice_image(scene, position, 740)
        if t > 0.8:
            ring_on(image, scene, target, DOCTOR.color, 60.0)
        canvas.image.paste(image, (WIDTH // 2 - 370, 190))
        canvas.text((SAFE, 44), reveal if t > 0.8 else sentence, 62, width=1730, weight=650)
        canvas.text((WIDTH // 2 - 370, 945), f"Slice {position + 1} of {slices}", 38, MUTED, 740)
        return canvas.done()

    return Shot("hook", 7.0, render, ((0.05, 0.78, sentence), (0.8, 0.98, reveal)))


CELLS = Layer(
    "cells", (214, 226, 246), "Blood cells (animated)", "drawn for the animation", "small dots"
)
CELL_COUNT = 150
CELL_SIZE_MM = 2.0
LEAD_MM = 150.0  # length of the vessel the animation follows, ending at the clot
EYE_MM = 120.0  # camera distance while flying along the vessel


def _side_azimuth(path: NDArray[np.float64], arc: float) -> float:
    """Azimuth (degrees) that looks at the vessel from the side at arc length ``arc``."""
    ends, _ = along(path, np.array([arc - 30.0, arc + 30.0]))
    direction = ends[1] - ends[0]
    return float(np.degrees(np.arctan2(-direction[1], direction[0])))


def _cells(
    flow: Flow, path: NDArray[np.float64], radii: NDArray[np.float64], t: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Blood-cell positions at progress ``t``: upstream of the clot, and the sparse ones behind."""
    rng = np.random.default_rng(7)
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    seeds = np.stack([rng.uniform(0.0, 0.5, CELL_COUNT), rng.uniform(4.0, 30.0, CELL_COUNT)], 1)
    arc = stream(length, seeds, t)
    visible = arc >= 0
    points, tangents = along(path, arc[visible])
    sideways = np.cross(tangents, rng.normal(size=(CELL_COUNT, 3))[visible])
    sideways /= np.maximum(np.linalg.norm(sideways, axis=1, keepdims=True), 1e-9)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    local = np.interp(arc[visible], np.concatenate([[0.0], np.cumsum(steps)]), radii)
    upstream = points + sideways * (local * rng.uniform(0.0, 0.5, visible.sum()))[:, None]
    behind = []
    for number, route in enumerate(flow.branches):
        span = float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum())
        phase = (np.arange(8) / 8.0 + 0.11 * number + 0.15 * t) % 1.0
        behind.append(along(route, phase * span)[0])
    return upstream, np.concatenate(behind) if behind else np.zeros((0, 3))


def why(stage: Stage) -> Shot:
    """Shot 2: fly into a real lung artery of the featured scan and watch the flow stop at a clot.

    The flow is an animation along the real vessel centreline, not a measurement.
    """
    scene = stage.scene
    flow = scene.flow
    if flow is None:
        raise FilmError(f"scan {scene.case_id}: no marked clot in a lung artery to animate")
    clot = scene.clots[flow.clot_index]
    total = flow.length
    start = max(0.0, total - LEAD_MM)
    steps = np.linalg.norm(np.diff(flow.path, axis=0), axis=1)
    arcs = np.concatenate([[0.0], np.cumsum(steps)])
    keep = arcs >= start
    path, radii = flow.path[keep], flow.radii[keep]
    length = total - start
    first = "A clot blocks blood flow."
    second = "Behind it, less blood reaches the lung."
    third = "Many clots block only part of the vessel."
    tag = "Animation on a real scan, not a measurement."
    far = orbit(scene, 0.0)
    eye = max(EYE_MM, 2.2 * clot.mesh.length)

    def render(t: float) -> Frame:
        entry = float(path[0, 0]), float(path[0, 1]), float(path[0, 2])
        travel = ease(part(t, 0.12, 0.78))
        lead = max(0.0, length - 30.0) * travel
        focal, _ = along(path, np.array([lead]))
        place = (float(focal[0, 0]), float(focal[0, 1]), float(focal[0, 2]))
        if t > 0.78:
            u = ease(part(t, 0.78, 0.95))
            c = clot.centre
            place = tuple(a + (float(b) - a) * u for a, b in zip(place, c, strict=True))  # type: ignore[assignment]
        close = Camera(_side_azimuth(path, max(lead, 30.0)), 14.0, eye, place)
        approach = Camera(close.azimuth, 14.0, eye, entry)
        camera = fly(far, approach, part(t, 0.0, 0.12)) if t < 0.12 else close
        fade = ease(part(t, 0.0, 0.12))
        looks = {
            "wall_rest": Look(0.72 - 0.5 * fade),
            "wall_behind": Look((0.72 - 0.5 * fade) * (1.0 - 0.55 * ease(part(t, 0.7, 0.9)))),
            f"clot{clot.ident}": Look(1.0, emphasis=1.0),
        }
        upstream, behind = _cells(flow, path, radii, t)
        dim = 0.5 * (1.0 - 0.0)

        def notes(canvas: Canvas) -> None:
            words = first if t < 0.45 else second if t < 0.8 else third
            canvas.text((SAFE, 56), words, 62, width=LEFT, weight=650, panel=True)
            canvas.text((SAFE, 330), tag, 32, MUTED, LEFT, panel=True)

        stage.apply(looks, {f"clot{clot.ident}": DOCTOR.color})
        stage.set_plane(None)
        stage.set_camera(camera)
        stage.set_cells("up", upstream, CELLS.color, CELL_SIZE_MM)
        stage.set_cells(
            "behind",
            behind if t > 0.0 else behind[:0],
            tuple(int(c * dim) for c in CELLS.color),  # type: ignore[arg-type]
            CELL_SIZE_MM * 0.8,
        )
        base = stage.render()
        canvas = Canvas(base, silhouette(base))
        notes(canvas)
        canvas.legend([ARTERIES, CELLS, DOCTOR])
        return canvas.done()

    return Shot("why", 9.0, render, ((0.05, 0.45, first), (0.45, 0.8, second), (0.8, 0.98, third)))


# --------------------------------------------------------------------------- 3D shared helpers


def orbit(scene: Scene, t: float, base: float = 330.0, sweep: float = 50.0) -> Camera:
    """A slow orbit starting at a front view."""
    return Camera(base + sweep * t, 8.0, scene.radius * 3.2, scene.focal)


def fly(start: Camera, end: Camera, u: float) -> Camera:
    """Interpolate two camera poses with easing."""
    u = ease(u)
    focal = tuple(a + (b - a) * u for a, b in zip(start.focal, end.focal, strict=True))
    return Camera(
        start.azimuth + (end.azimuth - start.azimuth) * u,
        start.elevation + (end.elevation - start.elevation) * u,
        start.distance + (end.distance - start.distance) * u,
        (focal[0], focal[1], focal[2]),
    )


def closeness(scene: Scene, clot: ClotMesh) -> float:
    """Camera distance that frames a whole clot: about three clot lengths, at most 1.3 radii."""
    return float(min(scene.radius * 1.3, max(110.0, 3.2 * clot.mesh.length)))


def clot_camera(clot: ClotMesh, distance: float, azimuth: float = 20.0) -> Camera:
    """A close camera looking at one clot."""
    c = clot.centre
    return Camera(azimuth, 10.0, distance, (float(c[0]), float(c[1]), float(c[2])))


def legend_for(
    looks: dict[str, Look], scene: Scene, colors: dict[str, Rgb] | None = None
) -> list[Layer]:
    """Layers visible now: anatomy, the doctor's marks while clots are white, outcomes."""
    shown = [
        BY_KEY[k]
        for k in ("lungs", "airways", "arteries", "veins")
        if looks.get(k, Look()).opacity > 0
    ]
    visible = [c for c in scene.clots if looks.get(f"clot{c.ident}", Look()).opacity > 0]
    white = [c for c in visible if (colors or {}).get(f"clot{c.ident}") == DOCTOR.color]
    if white:
        shown.append(DOCTOR)
    outcomes = {c.outcome for c in visible if c not in white}
    shown += [BY_KEY[o] for o in ("found", "missed") if o in outcomes]
    if any(looks.get(f"alarm{a.ident}", Look()).opacity > 0 for a in scene.alarms):
        shown.append(BY_KEY["false_alarm"])
    return shown


def draw_frame(
    stage: Stage,
    looks: dict[str, Look],
    camera: Camera,
    notes: Notes,
    colors: dict[str, Rgb] | None = None,
    plane: float | None = None,
    rings: list[tuple[ClotMesh, Rgb, float]] | None = None,
) -> Frame:
    """Render the 3D scene, then add text, rings, the legend and check the layout."""
    stage.apply(looks, colors)
    stage.set_plane(plane)
    stage.set_camera(camera)
    base = stage.render()
    canvas = Canvas(base, silhouette(base))
    for clot, color, radius in rings or []:
        point = stage.project(np.array([clot.centre]))[0]
        canvas.ring((float(point[0]), float(point[1])), radius, color, 4)
    notes(canvas)
    canvas.legend(legend_for(looks, stage.scene, colors))
    return canvas.done()


BASE_LOOKS = {
    "lungs": Look(0.16),
    "airways": Look(0.55),
    "arteries": Look(0.68),
    "veins": Look(0.52),
}
ANATOMY_STEPS = ("lungs", "airways", "arteries", "veins")


def anatomy(stage: Stage) -> Shot:
    """Shot 3: lungs, airways, arteries and veins appear one by one, each named."""
    scene = stage.scene
    captions = tuple(
        (0.25 * k + 0.01, 0.25 * k + 0.24, f"{BY_KEY[key].label}: {BY_KEY[key].explanation}.")
        for k, key in enumerate(ANATOMY_STEPS)
    )

    def render(t: float) -> Frame:
        index = min(3, int(t * 4))
        looks = {
            key: Look(BASE_LOOKS[key].opacity * ease(part(t, 0.25 * k, 0.25 * k + 0.05)))
            for k, key in enumerate(ANATOMY_STEPS)
            if t >= 0.25 * k
        }
        layer = BY_KEY[ANATOMY_STEPS[index]]

        def notes(canvas: Canvas) -> None:
            _point, target = stage.surface_point(layer.key, (LEFT, 520))
            canvas.label(
                420, layer.label, layer.explanation.capitalize() + ".", layer.color, target
            )

        return draw_frame(stage, looks, orbit(scene, t), notes)

    return Shot("anatomy", 16.0, render, captions)


def ordered(scene: Scene) -> list[ClotMesh]:
    """Clots from the bottom of the chest to the top."""
    return sorted(scene.clots, key=lambda c: float(c.centre[2]))


def marks(stage: Stage) -> Shot:
    """Shot 4: the doctor's marks light up one by one with a counter."""
    scene = stage.scene
    order = ordered(scene)
    total = marked_total(scene)
    sentence = f"A doctor marked {total} clots in this scan."

    def render(t: float) -> Frame:
        shown = int(ease(t * 1.2) * len(order) + 0.5)
        counted = total if shown == len(order) else shown
        looks = dict(BASE_LOOKS)
        colors: dict[str, Rgb] = {}
        for clot in order[:shown]:
            looks[f"clot{clot.ident}"] = Look(1.0, emphasis=1.0)
            colors[f"clot{clot.ident}"] = DOCTOR.color

        def notes(canvas: Canvas) -> None:
            canvas.text(
                (SAFE, 56),
                f"Doctor marked {counted} of {total}",
                60,
                width=LEFT,
                weight=650,
                panel=True,
            )

        return draw_frame(stage, looks, orbit(scene, 0.6 + 0.4 * t), notes, colors)

    return Shot("marks", 8.0, render, ((0.05, 0.95, sentence),))


def best_found(scene: Scene) -> ClotMesh:
    """The largest clot the model found (or the largest clot if it found none)."""
    found = [c for c in scene.clots if c.outcome == "found"] or scene.clots
    return max(found, key=lambda c: c.volume_ml)


def answer(stage: Stage) -> Shot:
    """Shot 5: the model scans the volume, answers appear, the camera flies to a found clot."""
    scene = stage.scene
    order = ordered(scene)
    items = [("clot", c) for c in order] + [("alarm", a) for a in scene.alarms]
    target = best_found(scene)
    low = float(scene.centre[2] - scene.radius)
    high = float(scene.centre[2] + scene.radius)
    end_pose = orbit(scene, 1.0)
    captions = (
        (0.02, 0.3, "The AI reads the whole 3D scan."),
        (0.3, 0.6, "Then it shows what it found."),
        (0.65, 0.98, "Here is one clot it found, on the CT slice."),
    )

    def render(t: float) -> Frame:
        looks = dict(BASE_LOOKS)
        found = missed = alarms = 0
        revealed = part(t, 0.3, 0.6)
        count = int(ease(revealed) * len(items) + 0.5)
        ringed: list[tuple[ClotMesh, Rgb, float]] = []
        for kind, item in items[:count]:
            if kind == "clot":
                looks[f"clot{item.ident}"] = Look(1.0, emphasis=1.0)
                found += item.outcome == "found"
                missed += item.outcome == "missed"
                if item.outcome == "missed":
                    ringed.append((item, BY_KEY["missed"].color, 34.0))
            else:
                looks[f"alarm{item.ident}"] = Look(1.0, "wire")
                alarms += 1
        if count == len(items):
            missed += lost_count(scene)
        plane = low + (high - low) * part(t, 0.02, 0.3) if t < 0.3 else None
        landing = part(t, 0.65, 0.95)
        camera = fly(end_pose, clot_camera(target, closeness(scene, target)), landing)
        camera = camera if t >= 0.65 else orbit(scene, t / 0.65)
        if landing > 0:
            fade = ease(landing)
            for key in ("arteries", "veins"):
                looks[key] = Look(BASE_LOOKS[key].opacity * (1 - 0.7 * fade))
            looks["airways"] = Look(0.55 * (1 - fade))
            looks["lungs"] = Look(0.16 * (1 - fade))
            if landing > 0.5:
                ringed.append((target, BY_KEY["found"].color, 70.0))

        def notes(canvas: Canvas) -> None:
            if t < 0.3:
                canvas.text(
                    (SAFE, 56),
                    "The AI reads the whole 3D scan.",
                    56,
                    width=LEFT,
                    weight=650,
                    panel=True,
                )
                return
            canvas.text((SAFE, 56), QUESTIONS[1], 56, width=LEFT, weight=650, panel=True)
            canvas.counters(150, [("found", found), ("missed", missed), ("false_alarm", alarms)])
            if landing > 0.4:
                canvas.inset(
                    slice_with_ring(scene, target, 380, BY_KEY["found"].color),
                    (SAFE, 300),
                    "The same clot on the CT slice",
                )

        return draw_frame(stage, looks, camera, notes, None, plane, ringed)

    return Shot("answer", 15.0, render, captions)


def middle(items: list[ClotMesh]) -> ClotMesh | None:
    """The clot of median size among ``items``."""
    return sorted(items, key=lambda c: c.volume_ml)[len(items) // 2] if items else None


def miss(stage: Stage) -> Shot:
    """Shot 6: fade the rest, fly close to a missed clot of median size and ring it."""
    scene = stage.scene
    target = middle([c for c in scene.clots if c.outcome == "missed"]) or scene.clots[0]
    start = orbit(scene, 1.0)
    sentence = "Small clots are hard."
    detail = f"Only {target.volume_ml:.2f} ml. The model missed it."

    def render(t: float) -> Frame:
        fade = ease(part(t, 0.0, 0.35))
        looks = {
            "arteries": Look(0.8 - 0.65 * fade),
            "veins": Look(0.65 - 0.52 * fade),
            "airways": Look(0.55 * (1 - fade)),
            "lungs": Look(0.16 * (1 - fade)),
        }
        for clot in scene.clots:
            hero = clot is target
            looks[f"clot{clot.ident}"] = Look(
                1.0 if hero else 1.0 - 0.92 * fade, emphasis=float(hero)
            )
        camera = fly(start, clot_camera(target, 170.0, 25.0), part(t, 0.0, 0.5))

        def notes(canvas: Canvas) -> None:
            canvas.text((SAFE, 56), sentence, 62, width=LEFT, weight=650, panel=True)
            canvas.text((SAFE, 200), detail, 38, TEXT, LEFT, panel=True)
            if t > 0.5:
                canvas.inset(
                    slice_with_ring(scene, target, 380, BY_KEY["missed"].color),
                    (SAFE, 360),
                    "The same clot on the CT slice",
                )

        ringed = [(target, BY_KEY["missed"].color, 80.0)] if t > 0.4 else None
        return draw_frame(stage, looks, camera, notes, None, None, ringed)

    return Shot("miss", 9.0, render, ((0.05, 0.5, sentence), (0.5, 0.95, detail)))


# --------------------------------------------------------------------------- 7: how it works

GRID_COLUMNS, GRID_ROWS = 13, 9
FIELD_COLORS: dict[str, Rgb] = {
    "Data engineering": (120, 180, 255),
    "Data quality": (255, 170, 90),
    "Machine learning": (190, 150, 255),
    "Data science": (250, 220, 110),
    "Software": (150, 230, 190),
}
PIPELINE = (
    ("Scans arrive", "7,161 studies, one at a time", "Data engineering", "RSPECT"),
    ("Checked", "118 rejected, 43 turned right way up", "Data quality", "RSPECT"),
    (
        "Cleaned, cropped",
        "Versioned, hashed preprocessing",
        "Data engineering",
        "RSPECT and CAD-PE",
    ),
    ("3D neural net", "3D U-Net in PyTorch and MONAI", "Machine learning", "CAD-PE"),
    ("Clot map", "5-fold cross-validation", "Data science", "CAD-PE"),
    ("You can click it", "Tests, CI, model card, weights", "Software", "CAD-PE"),
)
PIPELINE_CAPTIONS = (
    "Scans arrive one at a time from a 492 GB (compressed) archive: 7,161 studies.",
    "Bad scans are caught: 118 rejected, upside-down ones turned.",
    "Each scan is cleaned and cropped to the lungs.",
    "A 3D neural network looks at the volume in patches.",
    "Cross-validation keeps the test honest.",
    "Tests, a model card and a web demo make it usable.",
)


def pill(canvas: Canvas, xy: tuple[int, int], text: str, color: Rgb, size: int = 34) -> int:
    """A rounded tag; returns its right edge."""
    x, y = xy
    width = int(canvas.draw.textlength(text, font=font(size, 650))) + 44
    canvas.draw.rounded_rectangle((x, y, x + width, y + size + 24), 30, fill=(*color, 255))
    canvas.draw.text((x + 22, y + 10), text, fill=(14, 18, 26), font=font(size, 650))
    canvas.boxes.append(Box(x, y, width, size + 24, len(text.split()), True))
    return x + width


def thumbnail_strip(canvas: Canvas, scene: Scene, u: float) -> None:
    """Stage 1: real slices stream across the frame like scans arriving."""
    slices = scene.ct.shape[2]
    for k in range(9):
        x = int(WIDTH - 260 - ((u * 1500 + k * 260) % 2340))
        if -220 < x < WIDTH:
            index = (k * 17 + int(u * 60)) % slices
            canvas.image.paste(slice_image(scene, index, 220), (x, 440))
    canvas.text((SAFE, 300), f"{int(7161 * ease(u)):,} studies", 84, width=1200, weight=700)


def flip_demo(canvas: Canvas, scene: Scene, u: float) -> None:
    """Stage 2: an upside-down slice is caught and turned (a labelled illustration)."""
    index = scene.ct.shape[2] // 2
    upright = slice_image(scene, index, 360)
    flipped = upright.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    turn = part(u, 0.35, 0.65)
    height = max(8, int(360 * abs(1 - 2 * ease(turn))))
    shown = flipped if turn < 0.5 else upright
    shown = shown.resize((360, height))
    caught = turn < 1.0
    border = (230, 90, 90) if turn < 0.5 else (90, 220, 150)
    x, y = 760, 320 + (360 - height) // 2
    canvas.image.paste(shown, (x, y))
    canvas.draw.rectangle((x - 3, y - 3, x + 363, y + height + 3), outline=border, width=6)
    verdict = "Upside down!" if turn < 0.5 else "Turned the right way"
    canvas.text((x - 80, 720), verdict, 44, border, 560, 650)
    canvas.text((SAFE, 270), "118", 96, TEXT, 300, 700)
    canvas.text((SAFE, 420), "scans rejected", 36, MUTED, 560)
    canvas.text((SAFE, 510), "43", 96, TEXT, 300, 700)
    canvas.text((SAFE, 650), "upside-down scans fixed", 36, MUTED, 600)
    canvas.text((1220, 380), "Illustration: a CAD-PE slice turned upside down.", 30, MUTED, 600)
    del caught


def crop_demo(canvas: Canvas, scene: Scene, u: float) -> None:
    """Stage 3: a box closes in on the lungs; the crop becomes a 384 x 384 image."""
    index = scene.ct.shape[2] // 2
    side, left, top = 520, 700, 290
    canvas.image.paste(slice_image(scene, index, side), (left, top))
    lungs = scene.lungs[:, :, index].T
    rows, cols = np.nonzero(lungs)
    shape = lungs.shape[0]
    full = (0.0, 0.0, float(shape), float(shape))
    target = (cols.min() - 4.0, rows.min() - 4.0, cols.max() + 4.0, rows.max() + 4.0)
    k = ease(part(u, 0.1, 0.6))
    box = [(a + (b - a) * k) * side / shape for a, b in zip(full, target, strict=True)]
    canvas.draw.rectangle(
        (left + box[0], top + box[1], left + box[2], top + box[3]), outline=(255, 235, 60), width=6
    )
    if u > 0.6:
        crop = slice_image(scene, index, 384).crop((0, 0, 384, 384))
        canvas.image.paste(crop, (1340, 330))
        canvas.text((1340, 730), "384 × 384 crop", 38, TEXT, 420, 650)  # noqa: RUF001
    canvas.text((SAFE, 300), "Lungs found, scan cropped", 44, TEXT, 560, 650)
    canvas.text((SAFE, 470), "Zarr + Parquet", 34, MUTED, 560)


def network_demo(canvas: Canvas, scene: Scene, u: float) -> None:
    """Stage 4: a patch of a real slice goes into a U-Net drawn as blocks; a clot map comes out."""
    target = max(scene.clots, key=lambda c: c.volume_ml)
    side, top = 300, 330
    canvas.image.paste(crop_around(scene, target, side), (SAFE, top))
    canvas.draw.rectangle(
        (SAFE - 3, top - 3, SAFE + side + 3, top + side + 3), outline=(255, 235, 60), width=5
    )
    canvas.text((SAFE, top + side + 14), "Patch in", 34, TEXT, side, 650)
    heights = (260, 210, 160, 115, 85, 115, 160, 210, 260)
    x0 = SAFE + side + 70
    for k, h in enumerate(heights):
        x = x0 + k * 92
        lit = u * (len(heights) + 2) > k
        color = (*ARTERIES.color, 255) if lit else (*PANEL, 255)
        canvas.draw.rounded_rectangle((x, 480 - h // 2, x + 54, 480 + h // 2), 10, fill=color)
    out_x = x0 + len(heights) * 92 + 50
    if u > 0.55:
        shown = crop_around(scene, target, side)
        marked = crop_around(scene, target, side, marks=True)
        shown = Image.blend(shown, marked, ease(part(u, 0.55, 0.85)))
        canvas.image.paste(shown, (out_x, top))
        canvas.draw.rectangle(
            (out_x - 3, top - 3, out_x + side + 3, top + side + 3), outline=TEXT, width=3
        )
        canvas.text((out_x, top + side + 14), "Clot map out", 34, TEXT, side, 650)


def map_demo(canvas: Canvas, scene: Scene, u: float) -> None:
    """Stage 5: the clot map appears on the slice with the most marked voxels."""
    counts = (scene.marks > 0).sum(axis=(0, 1))
    index = int(np.argmax(counts))
    base = slice_image(scene, index, 560)
    marked = slice_image(scene, index, 560, marks=True)
    blended = Image.blend(base, marked, ease(part(u, 0.15, 0.6)))
    canvas.image.paste(blended, (360, 270))
    canvas.text((1000, 300), "5-fold cross-validation:", 40, TEXT, 700, 650)
    canvas.text((1000, 370), "each scan is tested by a model that never saw it.", 34, MUTED, 760)
    for row, key in enumerate(("found", "missed", "false_alarm")):
        canvas.mark((1030, 520 + row * 70), 14, key, BY_KEY[key].color)
        canvas.draw.text((1070, 500 + row * 70), BY_KEY[key].label, fill=TEXT, font=font(32))


def web_demo(canvas: Canvas, frame3d: Frame, u: float) -> None:
    """Stage 6: a browser window with the interactive demo."""
    x, y, w, h = 420, 270, 1080, 450
    canvas.draw.rounded_rectangle(
        (x, y, x + w, y + h), 18, fill=(*PANEL, 255), outline=MUTED, width=3
    )
    canvas.draw.rectangle((x, y, x + w, y + 46), fill=(40, 52, 70, 255))
    canvas.draw.text(
        (x + 24, y + 6), "alexand33r.github.io/ctpa-triage/demo", fill=MUTED, font=font(26)
    )
    full = Image.fromarray(frame3d)
    wanted = (w - 8) / (h - 56)
    rows = int(full.width / wanted)
    margin = max(0, (full.height - rows) // 2)
    view = full.crop((0, margin, full.width, margin + rows)).resize((w - 8, h - 56))
    canvas.image.paste(view, (x + 4, y + 52))
    for k, word in enumerate(("Tests", "CI", "Model card", "Weights")):
        if u > 0.15 + 0.2 * k:
            pill(canvas, (x + 20 + k * 250, y + h + 28), word, (150, 230, 190), 30)


def how_it_works(scene: Scene, frame3d: Callable[[], Frame]) -> Shot:
    """Shot 7: one scan travels through the real system, each stage named with its field."""
    count = len(PIPELINE)
    spans = tuple(
        (k / count + 0.005, (k + 1) / count - 0.005, PIPELINE_CAPTIONS[k]) for k in range(count)
    )

    def render(t: float) -> Frame:
        active = min(count - 1, int(t * count))
        u = t * count - active
        canvas = Canvas(blank())
        canvas.text((SAFE, 36), "How it was built", 56, width=1000, weight=700)
        for k, (name, _detail, field_name, _data) in enumerate(PIPELINE):
            x = SAFE + k * 282
            lit = k <= active
            fill = (*FIELD_COLORS[field_name], 255) if lit else (*PANEL, 255)
            canvas.draw.rounded_rectangle((x, 130, x + 268, 200), 16, fill=fill)
            canvas.draw.text(
                (x + 16, 146),
                name,
                fill=(14, 18, 26) if lit else MUTED,
                font=font(27, 650),
            )
            if k == active:
                canvas.draw.rounded_rectangle((x - 5, 125, x + 273, 205), 18, outline=TEXT, width=3)
        canvas.text((SAFE, 214), "Example images: CAD-PE scan", 30, MUTED, 700)
        if active == 0:
            thumbnail_strip(canvas, scene, u)
        elif active == 1:
            flip_demo(canvas, scene, u)
        elif active == 2:
            crop_demo(canvas, scene, u)
        elif active == 3:
            network_demo(canvas, scene, u)
        elif active == 4:
            map_demo(canvas, scene, u)
        else:
            web_demo(canvas, frame3d(), u)
        name, detail, field_name, data = PIPELINE[active]
        canvas.text((SAFE, 840), detail, 46, TEXT, 1730, 650)
        edge = pill(canvas, (SAFE, 935), field_name, FIELD_COLORS[field_name])
        pill(canvas, (edge + 20, 935), data, (200, 206, 216))
        return canvas.done()

    return Shot("how_it_works", 24.0, render, spans)


# --------------------------------------------------------------------------- 8, 9: results, end


def results(head: Headline, strict: int | None = None) -> Shot:
    """Shot 8: whole numbers from the result files and a dot grid of every marked clot.

    ``strict`` is the number of clots found under the stricter 10% coverage rule.
    """
    clots = sorted(head.clots, key=lambda c: c.volume_mm3)
    groups = ("small", "medium", "large")
    sentence = (
        f"Found {head.found} of {len(clots)} marked clots, "
        f"with {head.fp_per_scan:.1f} false alarms per scan."
    )
    near, far = head.group("central"), head.group("peripheral")
    footnotes = [
        "Solid dot: found. Dot with a ring: missed.",
        f"Near chest centre: {near[0]} of {near[1]}. Far: {far[0]} of {far[1]}.",
    ]
    if strict is not None:
        footnotes.append(f"Stricter rule, at least 10% covered: {strict} of {len(clots)}.")

    def render(t: float) -> Frame:
        reveal = ease(part(t, 0.15, 0.55))
        canvas = Canvas(blank())
        title = QUESTIONS[2] if t < 0.15 else sentence
        canvas.text((SAFE, 44), title, 58, width=1730, weight=700)
        for column, name in enumerate(groups):
            members = [c for c in clots if head.group_of(c) == name]
            found, total = head.group(name)
            x0 = SAFE + column * 592
            canvas.text((x0, 270), f"{name.title()} clots", 44, TEXT, 560, 650)
            canvas.text((x0, 335), f"{found} of {total} found", 56, BY_KEY["found"].color, 560, 700)
            if len(members) > GRID_COLUMNS * GRID_ROWS:
                raise FilmError("too many clots in one size group for the dot grid")
            shown = int(reveal * len(members))
            for k, clot in enumerate(members[:shown]):
                cx, cy = x0 + 20 + (k % GRID_COLUMNS) * 41, 480 + (k // GRID_COLUMNS) * 46
                key = "found" if clot.found else "missed"
                canvas.mark((cx, cy), 13, key, BY_KEY[key].color)
        step = max(0, min(len(footnotes) - 1, int(part(t, 0.4, 1.0) * len(footnotes))))
        canvas.text((SAFE, 950), footnotes[step], 46, TEXT, 1730, 650)
        return canvas.done()

    spans = tuple(
        (0.4 + 0.6 * k / len(footnotes), 0.39 + 0.6 * (k + 1) / len(footnotes), text)
        for k, text in enumerate(footnotes)
    )
    return Shot("results", 15.0, render, ((0.16, 0.39, sentence), *spans))


# Invented scores for the illustration only: no real scan, patient or model output.
WORKLIST_SCORES = (0.22, 0.64, 0.12, 0.91, 0.38, 0.77, 0.30)
ROW_TOP, ROW_STEP, ROW_X = 250, 104, 960


def worklist(joint: JointSummary) -> Shot:
    """A waiting list re-orders by model score (an illustration), then the real RSPECT result."""
    order = sorted(range(len(WORKLIST_SCORES)), key=lambda k: -WORKLIST_SCORES[k])
    tag = "Illustration, not real patients."
    lines = (
        "Could it sort a waiting list?",
        f"Tested on {joint.studies:,} scans from other hospitals.",
        joint.score_text,
        "0.50 is guessing, 1.00 is perfect.",
        joint.verdict,
        joint.alarm_text,
    )
    starts = (0.1, 0.34, 0.47, 0.6, 0.71, 0.85, 1.0)

    def render(t: float) -> Frame:
        canvas = Canvas(blank())
        canvas.text((SAFE, 56), QUESTIONS[0], 62, width=780, weight=700)
        move = ease(part(t, 0.15, 0.32))
        for scan, score in enumerate(WORKLIST_SCORES):
            row = scan + (order.index(scan) - scan) * move
            y = int(ROW_TOP + row * ROW_STEP)
            # A card on its way up swings out to the left, so passing cards stay readable.
            x = ROW_X - (int(110 * np.sin(np.pi * move)) if order.index(scan) < scan else 0)
            canvas.draw.rounded_rectangle(
                (x, y, x + 864, y + 84), 14, fill=(*PANEL, 255), outline=(70, 84, 108), width=2
            )
            name = f"Scan {chr(ord('A') + scan)}"
            canvas.draw.text((x + 30, y + 22), name, fill=TEXT, font=font(34, 650))
            left = x + 240
            canvas.draw.rounded_rectangle((left, y + 30, left + 590, y + 54), 12, fill=(52, 64, 84))
            canvas.draw.rounded_rectangle(
                (left, y + 30, left + int(590 * score), y + 54), 12, fill=MUTED
            )
        canvas.text((ROW_X, 180), tag, 34, (255, 235, 60), 864, 650)
        if t >= starts[0]:
            current = max(k for k in range(len(lines)) if t >= starts[k])
            canvas.text((SAFE, 420), lines[current], 56, TEXT, 780, 650)
        return canvas.done()

    captions = tuple((starts[k], starts[k + 1] - 0.01, line) for k, line in enumerate(lines))
    return Shot("worklist", 22.0, render, ((0.0, 0.09, tag), *captions))


def end_card(credit: str) -> Shot:
    """Shot 9: name, addresses, research-use line and credits."""

    def render(_t: float) -> Frame:
        canvas = Canvas(blank())
        canvas.text((SAFE, 150), "CTPA Triage", 92, width=1730, weight=700)
        canvas.text((SAFE, 290), "Finding blood clots on lung CT scans", 52, MUTED, 1730)
        canvas.text(
            (SAFE, 450),
            "github.com/Alexand33r/ctpa-triage",
            46,
            width=1730,
            weight=650,
        )
        canvas.text(
            (SAFE, 530), "alexand33r.github.io/ctpa-triage/demo", 46, width=1730, weight=650
        )
        canvas.text(
            (SAFE, 650), "Research use only. Not a medical device.", 46, (255, 235, 60), 1730, 650
        )
        canvas.text((SAFE, 780), credit, 28, MUTED, 1730)
        return canvas.done()

    return Shot("end", 6.0, render, ((0.05, 0.95, "Research use only. Not a medical device."),))


# --------------------------------------------------------------------------- output


def encode(
    frames: Iterator[Frame], output: Path, ffmpeg: str = "ffmpeg", audio: Path | None = None
) -> int:
    """Pipe frames into ffmpeg (H.264, 30 fps); return the number of frames written."""
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "-",
    ]
    if audio is not None:
        command += ["-i", str(audio), "-shortest", "-c:a", "aac"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
    except OSError as error:
        raise FilmError(f"cannot start ffmpeg ({type(error).__name__})") from None
    assert process.stdin is not None
    written = 0
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
            written += 1
    finally:
        process.stdin.close()
        code = process.wait()
    if code != 0:
        raise FilmError(f"ffmpeg exited with code {code}")
    return written


def shots(
    stage: Stage,
    head: Headline,
    credit: str,
    strict: int | None = None,
    joint: JointSummary | None = None,
) -> list[Shot]:
    """The shots in order; the worklist is left out while there is no joint result."""
    scene = stage.scene
    cache: list[Frame] = []

    def frame3d() -> Frame:
        if not cache:
            cache.append(
                draw_frame(
                    stage, BASE_LOOKS | {"airways": Look(0.55)}, orbit(scene, 0.5), lambda _c: None
                )
            )
        return cache[0]

    return [
        question(),
        hook(scene),
        why(stage),
        anatomy(stage),
        marks(stage),
        answer(stage),
        miss(stage),
        how_it_works(scene, frame3d),
        results(head, strict),
        *([] if joint is None else [worklist(joint)]),
        end_card(credit),
    ]


def storyboard(
    shot_list: list[Shot],
    scale: float = 1.0,
    captions: list[tuple[float, float, str]] | None = None,
    starts: dict[str, tuple[float, float]] | None = None,
) -> Iterator[Frame]:
    """Render every shot in order. ``scale`` shortens each (tests); ``captions`` collects
    ``(start second, end second, text)`` for the subtitle file; ``starts`` records each shot's
    start and length in seconds."""
    clock = 0.0
    for shot in shot_list:
        count = max(1, round(shot.seconds * scale * FPS))
        length = count / FPS
        if starts is not None:
            starts[shot.name] = (clock, length)
        if captions is not None:
            captions.extend(
                (clock + a * length, clock + b * length, text) for a, b, text in shot.captions
            )
        for index in range(count):
            yield shot.render(index / count)
        clock += length


def srt(captions: list[tuple[float, float, str]]) -> str:
    """Render captions as a SubRip subtitle file."""

    def stamp(seconds: float) -> str:
        millis = round(seconds * 1000)
        hours, rest = divmod(millis, 3_600_000)
        minutes, rest = divmod(rest, 60_000)
        return f"{hours:02d}:{minutes:02d}:{rest // 1000:02d},{rest % 1000:03d}"

    blocks = [
        f"{number}\n{stamp(start)} --> {stamp(end)}\n{text}\n"
        for number, (start, end, text) in enumerate(captions, start=1)
    ]
    return "\n".join(blocks)
