"""Finishing the film: music, silent copy, short loop and poster, all with ffmpeg."""

import subprocess
from pathlib import Path

from ctpa_triage.demo.film import FilmError

TARGET_LUFS = -20
FADE_IN = 2.0
FADE_OUT = 5.0


def run_ffmpeg(arguments: list[str], ffmpeg: str = "ffmpeg") -> None:
    """Run ffmpeg quietly; raise FilmError if it cannot start or fails."""
    try:
        done = subprocess.run([ffmpeg, "-y", "-loglevel", "error", *arguments], check=False)
    except OSError as error:
        raise FilmError(f"cannot start ffmpeg ({type(error).__name__})") from None
    if done.returncode != 0:
        raise FilmError(f"ffmpeg exited with code {done.returncode}")


def probe_seconds(path: Path, ffprobe: str = "ffprobe") -> float:
    """Return the duration of a media file in seconds."""
    try:
        done = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return float(done.stdout.strip())
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        raise FilmError(f"cannot read the length of {path.name} ({type(error).__name__})") from None


CROSSFADE = 4.0


def add_music(
    silent: Path,
    music: Path,
    output: Path,
    music_seconds: float,
    film_seconds: float,
    ffmpeg: str = "ffmpeg",
) -> None:
    """Mix ``music`` under the whole film at about -20 LUFS with a fade in and a fade out.

    The film is never cut. If the music is shorter, it is played twice with a crossfade, and the
    sound ends with the film.
    """
    loops = film_seconds > music_seconds - FADE_OUT
    tail = (
        "loudnorm=I={lufs}:TP=-2:LRA=11,afade=t=in:st=0:d={fin},afade=t=out:st={out:.2f}:d={fout}"
    )
    tail = tail.format(
        lufs=TARGET_LUFS, fin=FADE_IN, out=max(0.0, film_seconds - FADE_OUT), fout=FADE_OUT
    )
    inputs = ["-i", str(silent), "-i", str(music), *(["-i", str(music)] if loops else [])]
    graph = f"[1:a][2:a]acrossfade=d={CROSSFADE},{tail}[a]" if loops else f"[1:a]{tail}[a]"
    run_ffmpeg(
        [
            *inputs,
            *("-filter_complex", graph, "-map", "0:v", "-map", "[a]"),
            *("-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{film_seconds:.2f}"),
            str(output),
        ],
        ffmpeg,
    )


def cut_loop(
    silent: Path,
    output: Path,
    start: float,
    seconds: float,
    width: int = 960,
    ffmpeg: str = "ffmpeg",
) -> None:
    """Cut a small muted loop (H.264, no audio) from the silent film."""
    run_ffmpeg(
        [
            *("-ss", f"{start:.2f}", "-t", f"{seconds:.2f}", "-i", str(silent), "-an"),
            *("-vf", f"scale={width}:-2", "-c:v", "libx264", "-crf", "30", "-preset", "slow"),
            *("-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)),
        ],
        ffmpeg,
    )


def poster(silent: Path, output: Path, at: float, ffmpeg: str = "ffmpeg") -> None:
    """Save one frame of the silent film as the poster image."""
    run_ffmpeg(["-ss", f"{at:.2f}", "-i", str(silent), "-frames:v", "1", str(output)], ffmpeg)
