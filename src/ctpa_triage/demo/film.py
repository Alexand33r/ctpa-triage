"""The explainer film: real CAD-PE scans, smooth 3D surfaces, plain-words labels and numbers.

Nine shots (hook, why it matters, anatomy, the doctor's marks, the model's answer, an honest
miss, how it was built, results, end card). Everything drawn comes from the exported scans and
the result files; labels are asserted to stay in the safe area and off the 3D model.
"""

import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyvista as pv
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from ctpa_triage.clot.headline import Headline
from ctpa_triage.demo.palette import (
    ARTERIES,
    BY_KEY,
    DOCTOR,
    Layer,
    Rgb,
)
from ctpa_triage.demo.scene3d import BACKGROUND, Camera, Look, Scene, Stage, silhouette

WIDTH, HEIGHT, FPS = 1920, 1080, 30
SAFE = 96
TEXT: Rgb = (236, 240, 246)
MUTED: Rgb = (160, 170, 184)
PANEL: Rgb = (24, 32, 44)
MAX_WORDS = 14
Frame = NDArray[np.uint8]


class FilmError(Exception):
    """The film cannot be rendered or violates a layout rule."""


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Return the built-in font at ``size`` pixels."""
    return ImageFont.load_default(size=size)


def ease(t: float) -> float:
    """Smooth start and stop."""
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def wrap(draw: ImageDraw.ImageDraw, text: str, size: int, width: int) -> list[str]:
    """Split ``text`` into lines no wider than ``width`` pixels."""
    lines: list[str] = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if draw.textlength(candidate, font=font(size)) <= width:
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


class Canvas:
    """A frame being annotated: draws text, labels with leader lines, legend and counters."""

    def __init__(self, base: Frame, model: NDArray[np.bool_] | None = None) -> None:
        self.image = Image.fromarray(base)
        self.draw = ImageDraw.Draw(self.image, "RGBA")
        self.model = model
        self.boxes: list[Box] = []

    def text(
        self, xy: tuple[int, int], text: str, size: int = 40, fill: Rgb = TEXT, width: int = 700
    ) -> Box:
        """Draw wrapped text with its top-left at ``xy`` and return its box."""
        x, y = xy
        lines = wrap(self.draw, text, size, width)
        for index, line in enumerate(lines):
            self.draw.text((x, y + index * int(size * 1.3)), line, fill=fill, font=font(size))
        used = int(max(self.draw.textlength(line, font=font(size)) for line in lines))
        box = Box(x, y, used, int(size * 1.3) * len(lines), len(text.split()))
        self.boxes.append(box)
        return box

    def label(
        self, side: str, y: int, title: str, body: str, color: Rgb, target: tuple[float, float]
    ) -> Box:
        """A panel in the left or right margin with a leader line to ``target`` (pixels)."""
        x = SAFE if side == "left" else WIDTH - SAFE - 440
        self.draw.rounded_rectangle((x, y, x + 440, y + 150), 14, fill=(*PANEL, 235))
        self.draw.rectangle((x, y, x + 8, y + 150), fill=color)
        self.draw.text((x + 26, y + 14), title, fill=TEXT, font=font(34))
        for index, line in enumerate(wrap(self.draw, body, 26, 390)):
            self.draw.text((x + 26, y + 62 + index * 34), line, fill=MUTED, font=font(26))
        edge = (x + 440 if side == "left" else x, y + 75)
        self.draw.line((*edge, *target), fill=(*color, 230), width=3)
        self.draw.ellipse((target[0] - 7, target[1] - 7, target[0] + 7, target[1] + 7), fill=color)
        box = Box(x, y, 440, 150, len(title.split()) + len(body.split()))
        self.boxes.append(box)
        return box

    def legend(self, layers: list[Layer]) -> None:
        """A small persistent legend of the layers now visible."""
        y = HEIGHT - SAFE - 46 * len(layers)
        for index, layer in enumerate(layers):
            cy = y + index * 46
            self.draw.rounded_rectangle(
                (SAFE, cy, SAFE + 30, cy + 30), 8, fill=layer.color, outline=TEXT, width=1
            )
            self.draw.text(
                (SAFE + 44, cy - 2), f"{layer.label} ({layer.cue})", fill=TEXT, font=font(28)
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
            if self.model is not None:
                covered = self.model[box.y : box.y + box.h, box.x : box.x + box.w]
                if covered.mean() > 0.02:
                    raise FilmError(f"label covers the 3D model at {box.x},{box.y}")

    def done(self) -> Frame:
        """Check the layout and return the frame."""
        self.check()
        return np.asarray(self.image.convert("RGB"), dtype=np.uint8)


def blank() -> Frame:
    """A background-coloured frame."""
    return np.full((HEIGHT, WIDTH, 3), BACKGROUND, dtype=np.uint8)


def _slice_image(scene: Scene, index: int, side: int) -> Image.Image:
    plane = np.rot90(scene.ct[:, :, index])
    return Image.fromarray(plane).convert("RGB").resize((side, side))


def hook(scene: Scene, seconds: float = 6.0) -> Iterator[Frame]:
    """Shot 1: the real scan scrolls through its slices."""
    count = round(seconds * FPS)
    slices = scene.ct.shape[2]
    for index in range(count):
        position = int(ease(index / count) * (slices - 1))
        canvas = Canvas(blank())
        canvas.image.paste(_slice_image(scene, position, 760), (WIDTH // 2 - 380, 150))
        canvas.text((SAFE, 40), "Somewhere in these images is a blood clot.", 52, width=1700)
        canvas.text((WIDTH // 2 - 380, 930), f"Slice {position + 1} of {slices}", 36, MUTED, 760)
        yield canvas.done()


def why(seconds: float = 8.0) -> Iterator[Frame]:
    """Shot 2: a schematic of a blocked artery and why minutes count (an illustration)."""
    count = round(seconds * FPS)
    for index in range(count):
        t = ease(index / count)
        canvas = Canvas(blank())
        d = canvas.draw
        d.rounded_rectangle((300, 470, 1620, 590), 60, fill=(*ARTERIES.color, 255))
        clot_x = int(300 + 800 * t)
        d.ellipse((clot_x, 480, clot_x + 150, 580), fill=(*DOCTOR.color, 255))
        for k in range(6):
            x = 330 + ((k * 230 + int(t * 700)) % 650)
            if x + 40 < clot_x:
                d.polygon([(x, 520), (x + 40, 530), (x, 540)], fill=(230, 120, 120, 255))
        canvas.text((SAFE, 60), "A clot blocks blood flow to part of the lung.", 56, width=1700)
        canvas.text((SAFE, 700), "Minutes count: treatment is urgent.", 56, width=1700)
        canvas.text((SAFE, 880), "Illustration, not a real scan.", 30, MUTED, 900)
        yield canvas.done()


def _orbit(scene: Scene, t: float, base: float = 200.0, sweep: float = 70.0) -> Camera:
    return Camera(base + sweep * t, 6.0, scene.radius * 4.3, scene.focal)


def _legend_for(looks: dict[str, Look], scene: Scene) -> list[Layer]:
    shown = []
    for key in ("lungs", "airways", "arteries", "veins"):
        if looks.get(key, Look()).opacity > 0:
            shown.append(BY_KEY[key])
    outcomes = {c.outcome for c in scene.clots if looks.get(f"clot{c.ident}", Look()).opacity > 0}
    shown += [BY_KEY[o] for o in ("found", "missed") if o in outcomes]
    if any(looks.get(f"alarm{a.ident}", Look()).opacity > 0 for a in scene.alarms):
        shown.append(BY_KEY["false_alarm"])
    return shown


def _frame(
    stage: Stage,
    looks: dict[str, Look],
    camera: Camera,
    notes: Callable[[Canvas], None],
    colors: dict[str, Rgb] | None = None,
) -> Frame:
    stage.apply(looks, colors)
    stage.set_camera(camera)
    base = stage.render()
    canvas = Canvas(base, silhouette(base))
    notes(canvas)
    canvas.legend(_legend_for(looks, stage.scene))
    return canvas.done()


BASE_LOOKS = {
    "lungs": Look(0.14),
    "airways": Look(0.35),
    "arteries": Look(0.4),
    "veins": Look(0.28),
}


def anatomy(stage: Stage, seconds: float = 16.0) -> Iterator[Frame]:
    """Shot 3: the lungs, airways, arteries and veins appear one by one, each named."""
    scene = stage.scene
    steps = [("lungs", 0.0), ("airways", 0.25), ("arteries", 0.5), ("veins", 0.75)]
    count = round(seconds * FPS)
    for index in range(count):
        t = index / count
        looks = {
            k: Look(v.opacity * ease((t - start) * 8))
            for (k, start), v in ((s, BASE_LOOKS[s[0]]) for s in steps)
            if t >= start
        }
        current = max((s for s in steps if t >= s[1]), key=lambda s: s[1])[0]
        layer = BY_KEY[current]
        mesh = scene.anatomy[current]
        side = "left"

        def notes(
            canvas: Canvas, layer: Layer = layer, side: str = side, mesh: pv.PolyData = mesh
        ) -> None:
            target = stage.project(np.array([mesh.center]))[0]
            canvas.label(
                side, 380, layer.label, layer.explanation, layer.color, (target[0], target[1])
            )

        yield _frame(stage, looks, _orbit(scene, t), notes)


def _ordered(scene: Scene) -> list[int]:
    return [c.ident for c in sorted(scene.clots, key=lambda c: c.centre[2])]


def marks(stage: Stage, seconds: float = 8.0) -> Iterator[Frame]:
    """Shot 4: the doctor's marks light up one by one with a counter."""
    scene = stage.scene
    order = _ordered(scene)
    count = round(seconds * FPS)
    for index in range(count):
        t = index / count
        shown = int(ease(t * 1.15) * len(order) + 0.5)
        looks = dict(BASE_LOOKS)
        colors = {}
        for ident in order[:shown]:
            looks[f"clot{ident}"] = Look(1.0, emphasis=1.0)
            colors[f"clot{ident}"] = DOCTOR.color

        def notes(canvas: Canvas, shown: int = shown) -> None:
            canvas.text((SAFE, 60), f"Doctor marked {shown} of {len(order)} clots", 46, width=620)

        yield _frame(stage, looks, _orbit(scene, 0.7 + 0.3 * t), notes, colors)


def answer(stage: Stage, seconds: float = 12.0) -> Iterator[Frame]:
    """Shot 5: the model reads the volume, then its answers appear with live counters."""
    scene = stage.scene
    order = sorted(scene.clots, key=lambda c: c.centre[2])
    count = round(seconds * FPS)
    for index in range(count):
        t = index / count
        revealed = t > 0.4
        appear = int(ease((t - 0.4) / 0.4) * (len(order) + len(scene.alarms)) + 0.5)
        looks = dict(BASE_LOOKS)
        found = missed = alarms = 0
        for position, clot in enumerate(order):
            if revealed and position < appear:
                looks[f"clot{clot.ident}"] = Look(1.0, emphasis=1.0)
                found += clot.outcome == "found"
                missed += clot.outcome == "missed"
        for position, alarm in enumerate(scene.alarms):
            if revealed and len(order) + position < appear:
                looks[f"alarm{alarm.ident}"] = Look(1.0, "wire")
                alarms += 1
        message = (
            "The model reads the whole 3D volume."
            if not revealed
            else f"Found {found}   Missed {missed}   False alarms {alarms}"
        )

        def notes(canvas: Canvas, message: str = message) -> None:
            canvas.text((SAFE, 60), message, 46, width=620)

        yield _frame(stage, looks, _orbit(scene, 1.0, sweep=40.0), notes)


def miss(stage: Stage, seconds: float = 7.0) -> Iterator[Frame]:
    """Shot 6: fly to a small missed clot. Small clots are hard."""
    scene = stage.scene
    missed = [c for c in scene.clots if c.outcome == "missed"]
    target = min(missed, key=lambda c: c.volume_ml) if missed else scene.clots[0]
    count = round(seconds * FPS)
    for index in range(count):
        t = ease(index / count)
        looks = dict(BASE_LOOKS)
        for clot in scene.clots:
            looks[f"clot{clot.ident}"] = Look(1.0, emphasis=1.0 if clot is target else 0.0)
        blend = scene.centre * (1 - t) + target.centre * t
        focal = (float(blend[0]), float(blend[1]), float(blend[2]))
        camera = Camera(240.0 + 30 * t, 8.0, scene.radius * (4.3 - 2.0 * t), focal)

        def notes(canvas: Canvas) -> None:
            canvas.text((SAFE, 60), "Small clots are hard.", 50, width=620)
            canvas.text(
                (SAFE, 150), f"This one: {target.volume_ml:.2f} ml, missed.", 40, MUTED, 900
            )

        yield _frame(stage, looks, camera, notes)


PIPELINE = (
    (
        "Scan arrives",
        "Streaming ingestion of 7,161 studies from a 492 GB archive",
        "Data engineering",
    ),
    (
        "Checked",
        "118 quarantined; upside-down and erased-lung scans found and fixed",
        "Data quality",
    ),
    (
        "Cleaned and cropped",
        "Versioned, hashed preprocessing; Zarr store, Parquet manifest",
        "Data engineering",
    ),
    ("3D neural network", "3D U-Net in PyTorch and MONAI, tracked runs", "Machine learning"),
    ("Clot map", "5-fold cross-validation, thresholds from other folds", "Data science"),
    ("You can click it", "Tests, CI, model card, released weights, static demo", "Software"),
)


def how_it_works(seconds: float = 22.0) -> Iterator[Frame]:
    """Shot 7: one scan travels through the real system, each stage lit with its field."""
    count = round(seconds * FPS)
    for index in range(count):
        t = index / count
        active = min(len(PIPELINE) - 1, int(t * len(PIPELINE)))
        canvas = Canvas(blank())
        d = canvas.draw
        canvas.text((SAFE, 50), "How it was built", 60, width=1000)
        for k, (name, _detail, _field) in enumerate(PIPELINE):
            x = SAFE + k * 295
            lit = k <= active
            d.rounded_rectangle(
                (x, 330, x + 270, 470), 18, fill=(*ARTERIES.color, 255) if lit else (*PANEL, 255)
            )
            for j, line in enumerate(wrap(d, name, 30, 230)):
                d.text((x + 20, 350 + 36 * j), line, fill=TEXT, font=font(30))
            if k < len(PIPELINE) - 1:
                d.polygon([(x + 276, 390), (x + 292, 400), (x + 276, 410)], fill=MUTED)
        name, detail, field = PIPELINE[active]
        canvas.text((SAFE, 580), detail, 44, width=1600)
        canvas.text((SAFE, 760), field, 52, BY_KEY["found"].color, 1000)
        canvas.text(
            (SAFE, 900),
            "RSPECT: the 7,161-study pipeline and triage baseline. CAD-PE: the clot model.",
            28,
            MUTED,
            1700,
        )
        yield canvas.done()


def results(head: Headline, seconds: float = 12.0) -> Iterator[Frame]:
    """Shot 8: whole numbers from the result files, with the false alarm rate, and a dot grid."""
    count = round(seconds * FPS)
    clots = sorted(head.clots, key=lambda c: c.volume_mm3)
    for index in range(count):
        t = ease(index / count * 1.3)
        canvas = Canvas(blank())
        d = canvas.draw
        shown = int(t * len(clots))
        canvas.text(
            (SAFE, 50),
            f"Found {head.found} of {len(clots)} marked clots, "
            f"with {head.fp_per_scan:.1f} false alarms per scan.",
            52,
            width=1700,
        )
        cols = 40
        for k, clot in enumerate(clots[:shown]):
            cx, cy = SAFE + 20 + (k % cols) * 22, 300 + (k // cols) * 30
            color = BY_KEY["found"].color if clot.found else BY_KEY["missed"].color
            if clot.found:
                d.ellipse((cx, cy, cx + 16, cy + 16), fill=color)
            else:
                d.ellipse((cx, cy, cx + 16, cy + 16), fill=color, outline=TEXT, width=2)
        for row, name in enumerate(("small", "medium", "large")):
            f, n = head.group(name)
            canvas.text(
                (SAFE + 100 + row * 560, 700), f"{name.title()} clots: {f} of {n}", 40, width=540
            )
        canvas.text(
            (SAFE, 900),
            "Dots run from smallest to largest clot. Rings mark missed clots.",
            28,
            MUTED,
            1700,
        )
        yield canvas.done()


def end_card(credit: str, seconds: float = 6.0) -> Iterator[Frame]:
    """Shot 9: name, addresses, research-use line and credits."""
    canvas = Canvas(blank())
    canvas.text((SAFE, 150), "CTPA Triage: finding pulmonary emboli on CT", 64, width=1700)
    canvas.text(
        (SAFE, 300),
        "github.com/Alexand33r/ctpa-triage   alexand33r.github.io/ctpa-triage/demo",
        40,
        MUTED,
        1700,
    )
    canvas.text((SAFE, 420), "Research use only. Not a medical device.", 44, width=1700)
    canvas.text((SAFE, 560), credit, 28, MUTED, 1700)
    frame = canvas.done()
    for _ in range(round(seconds * FPS)):
        yield frame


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


def storyboard(stage: Stage, head: Headline, credit: str, scale: float = 1.0) -> Iterator[Frame]:
    """All shots in order. ``scale`` shortens every shot (used by tests)."""
    yield from hook(stage.scene, 6.0 * scale)
    yield from why(8.0 * scale)
    yield from anatomy(stage, 16.0 * scale)
    yield from marks(stage, 8.0 * scale)
    yield from answer(stage, 12.0 * scale)
    yield from miss(stage, 7.0 * scale)
    yield from how_it_works(22.0 * scale)
    yield from results(head, 12.0 * scale)
    yield from end_card(credit, 6.0 * scale)
