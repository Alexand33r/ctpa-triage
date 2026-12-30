from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
from typer.testing import CliRunner

from ctpa_triage import cli as cli_module
from ctpa_triage.cli import app
from ctpa_triage.demo import video3d
from ctpa_triage.demo.video import HEIGHT, WIDTH, VideoError
from ctpa_triage.demo.video3d import (
    LAYERS,
    load_scene,
    render_clot_video,
    scene_frames,
    video_frames,
)

nifti: Any = nib.Nifti1Image


class FakeStdin:
    def __init__(self) -> None:
        self.size = 0
        self.closed = False

    def write(self, data: bytes) -> None:
        self.size += len(data)

    def close(self) -> None:
        self.closed = True


class FakeProcess:
    def __init__(self, code: int = 0) -> None:
        self.stdin = FakeStdin()
        self.code = code

    def wait(self) -> int:
        return self.code


def write_masks(root: Path, case_id: str, points: int = 3000) -> None:
    directory = root / case_id
    directory.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name in LAYERS:
        data = np.zeros((24, 24, 24), np.uint8)
        index = rng.integers(0, 24, size=(points if name.startswith("lung") else 40, 3))
        data[index[:, 0], index[:, 1], index[:, 2]] = 1
        nib.save(nifti(data, np.diag([1.5, 1.5, 1.5, 1.0])), directory / f"{name}.nii.gz")


def test_load_scene_centres_and_subsamples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_masks(tmp_path, "001")
    monkeypatch.setattr(video3d, "MAX_POINTS", 500)
    scene = load_scene(tmp_path, "001")
    assert len(scene.points["lung_arteries"]) == 500
    assert scene.radius > 0
    with pytest.raises(VideoError, match="missing 002/lung_arteries"):
        load_scene(tmp_path, "002")


def test_frames_and_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_masks(tmp_path, "001")
    monkeypatch.setattr(video3d, "FPS", 1)
    scene = load_scene(tmp_path, "001")
    frames = list(scene_frames(scene, 10))
    assert len(frames) == 10
    assert frames[0].size == (WIDTH, HEIGHT)
    assert frames[0].tobytes() != frames[-1].tobytes()
    assert len(list(video_frames(tmp_path, ["001"]))) == 4 + 18 + 8 + 10 + 5

    process = FakeProcess()
    captured: list[list[str]] = []

    def popen(command: list[str], **_: object) -> FakeProcess:
        captured.append(command)
        return process

    monkeypatch.setattr("subprocess.Popen", popen)
    seconds = render_clot_video(tmp_path, ["001"], tmp_path / "out" / "v.mp4")
    assert seconds == 45
    assert captured[0][-1].endswith("v.mp4")
    assert process.stdin.size == 45 * WIDTH * HEIGHT * 3
    assert process.stdin.closed


def test_video_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_masks(tmp_path, "001")
    monkeypatch.setattr(video3d, "FPS", 1)
    monkeypatch.setattr("subprocess.Popen", lambda *_a, **_k: FakeProcess(1))
    with pytest.raises(VideoError, match="code 1"):
        render_clot_video(tmp_path, ["001"], tmp_path / "v.mp4")

    def refuse(*_a: object, **_k: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr("subprocess.Popen", refuse)
    with pytest.raises(VideoError, match="cannot start ffmpeg"):
        render_clot_video(tmp_path, ["001"], tmp_path / "v.mp4")


def test_cli_video3d(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CTPA_ARCHIVE_URL", "https://archive.invalid/x.zip")
    monkeypatch.setenv("CTPA_DATA_DIR", str(tmp_path / "data"))
    runner = CliRunner()
    monkeypatch.setattr(cli_module, "render_clot_video", lambda *_a: 63.2)
    done = runner.invoke(app, ["demo", "video3d", "--source", str(tmp_path)])
    assert "wrote clot-localization.mp4: 63 s" in done.output
    assert runner.invoke(app, ["demo", "video3d", "--case", "BAD"]).exit_code == 1

    def broken(*_a: object) -> float:
        raise VideoError("missing 001/model.nii.gz")

    monkeypatch.setattr(cli_module, "render_clot_video", broken)
    assert runner.invoke(app, ["demo", "video3d"]).exit_code == 1
