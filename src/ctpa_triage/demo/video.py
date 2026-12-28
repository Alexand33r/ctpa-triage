"""Render the walkthrough video of the stage images with ffmpeg."""

import subprocess
from collections.abc import Iterator
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ctpa_triage.demo.content import ATTRIBUTION, STAGES

WIDTH, HEIGHT = 1280, 720
IMAGE_SIDE = 640
SECONDS_PER_STAGE = 2.5
INTRO_SECONDS = 4.0
OUTRO_SECONDS = 5.0
FRAME_RATE = 2
BACKGROUND = (13, 17, 23)
TEXT = (230, 237, 243)
MUTED = (139, 148, 158)
ACCENT = (56, 139, 253)


class VideoError(Exception):
    """The video cannot be rendered."""


Font = ImageFont.FreeTypeFont | ImageFont.ImageFont


def _font(size: int) -> Font:
    return ImageFont.load_default(size=size)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: Font, width: int) -> list[str]:
    lines: list[str] = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if draw.textlength(candidate, font=font) <= width:
            line = candidate
        else:
            lines.append(line)
            line = word
    return [*lines, line] if line else lines


def _text_frame(title: str, body: str) -> Image.Image:
    frame = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(frame)
    draw.text((80, 200), title, fill=TEXT, font=_font(56))
    for index, line in enumerate(_wrap(draw, body, _font(30), WIDTH - 160)):
        draw.text((80, 300 + index * 44), line, fill=MUTED, font=_font(30))
    return frame


def _stage_frame(
    image: Image.Image, title: str, caption: str, study_id: str, step: int
) -> Image.Image:
    frame = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    frame.paste(image.resize((IMAGE_SIDE, IMAGE_SIDE), Image.Resampling.LANCZOS), (40, 40))
    draw = ImageDraw.Draw(frame)
    draw.text((720, 70), f"CAD-PE case {study_id}", fill=MUTED, font=_font(26))
    draw.text((720, 120), title, fill=TEXT, font=_font(44))
    for index, line in enumerate(_wrap(draw, caption, _font(28), WIDTH - 760)):
        draw.text((720, 200 + index * 40), line, fill=TEXT, font=_font(28))
    total = len(STAGES)
    draw.rectangle((720, 660, 1240, 668), fill=(48, 54, 61))
    draw.rectangle((720, 660, 720 + 520 * step // total, 668), fill=ACCENT)
    return frame


def scenes(image_dir: Path, study_ids: list[str]) -> Iterator[tuple[Image.Image, float]]:
    """Yield ``(frame, seconds)`` for the intro, every stage of every study, and the outro."""
    yield (
        _text_frame(
            "From CT scan to model input",
            "Each study passes through the same preprocessing code that prepares the research "
            "data. Research use only; not a medical device.",
        ),
        INTRO_SECONDS,
    )
    for study_id in study_ids:
        for step, (key, title, caption) in enumerate(STAGES, start=1):
            path = image_dir / "img" / study_id / f"{key}.png"
            if not path.is_file():
                raise VideoError(f"missing stage image {study_id}/{key}.png")
            with Image.open(path) as image:
                yield (
                    _stage_frame(image.convert("RGB"), title, caption, study_id, step),
                    (SECONDS_PER_STAGE),
                )
    yield _text_frame("Attribution", ATTRIBUTION), OUTRO_SECONDS


def render_video(
    image_dir: Path, study_ids: list[str], output: Path, ffmpeg: str = "ffmpeg"
) -> float:
    """Write an H.264 mp4 of the walkthrough and return its length in seconds."""
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
        "-framerate", str(FRAME_RATE), "-i", "-",
        "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output),
    ]  # fmt: skip
    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
    except OSError as error:
        raise VideoError(f"cannot start ffmpeg ({type(error).__name__})") from None
    assert process.stdin is not None
    total = 0.0
    try:
        for frame, seconds in scenes(image_dir, study_ids):
            data = frame.tobytes()
            for _ in range(round(seconds * FRAME_RATE)):
                process.stdin.write(data)
            total += seconds
    finally:
        process.stdin.close()
        code = process.wait()
    if code != 0:
        raise VideoError(f"ffmpeg exited with code {code}")
    return total
