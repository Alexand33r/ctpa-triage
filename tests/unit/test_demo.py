from __future__ import annotations

import gzip
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image
from typer.testing import CliRunner

from ctpa_triage import cli as cli_module
from ctpa_triage.cli import app
from ctpa_triage.clot.headline import GRID, ClotOutcome, Headline
from ctpa_triage.demo.content import HOW_BUILT, REPO, STAGES
from ctpa_triage.demo.joint import JointSummary
from ctpa_triage.demo.nrrd import NrrdError, NrrdVolume, read_nrrd
from ctpa_triage.demo.page import StudyEntry, build_page
from ctpa_triage.demo.stages import (
    DISPLAY_SIZE,
    STAGE_KEYS,
    _outline,
    render_stages,
    save_stages,
)
from ctpa_triage.demo.video import HEIGHT, WIDTH, VideoError, render_video, scenes

if TYPE_CHECKING:
    from conftest import PhantomFactory

HEADER = (
    "NRRD0004\ntype: short\ndimension: 3\nspace: left-posterior-superior\n"
    "sizes: {sizes}\nspace directions: {directions}\nkinds: domain domain domain\n"
    "endian: little\nencoding: {encoding}\n"
)


def write_nrrd(
    path: Path,
    voxels: NDArray[np.int16],
    *,
    directions: str = "(0.7,0,0) (0,0.8,0) (0,0,2.5)",
    encoding: str = "gzip",
    sizes: str | None = None,
    header: str | None = None,
    payload: bytes | None = None,
) -> None:
    shape = " ".join(str(part) for part in voxels.shape[::-1])
    text = header or HEADER.format(sizes=sizes or shape, directions=directions, encoding=encoding)
    data = payload if payload is not None else gzip.compress(voxels.astype("<i2").tobytes())
    path.write_bytes(text.encode() + b"\n" + data)


def volume_of(factory: PhantomFactory, **options: Any) -> NrrdVolume:
    phantom = factory(**options)
    return NrrdVolume(
        phantom.voxels, phantom.z_spacing_mm, phantom.row_spacing_mm, phantom.column_spacing_mm
    )


def test_read_nrrd_raw_encoding(tmp_path: Path) -> None:
    voxels = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    write_nrrd(tmp_path / "r.nrrd", voxels, encoding="raw", payload=voxels.astype("<i2").tobytes())
    assert np.array_equal(read_nrrd(tmp_path / "r.nrrd").voxels, voxels)


def test_read_nrrd_round_trip(tmp_path: Path) -> None:
    voxels = np.arange(2 * 3 * 4, dtype=np.int16).reshape(2, 3, 4)
    write_nrrd(tmp_path / "a.nrrd", voxels)
    volume = read_nrrd(tmp_path / "a.nrrd")
    assert np.array_equal(volume.voxels, voxels)
    assert (volume.z_spacing_mm, volume.row_spacing_mm, volume.column_spacing_mm) == (
        2.5,
        0.8,
        0.7,
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"encoding": "ascii"}, "raw encodings"),
        ({"sizes": "4 3"}, "three positive"),
        ({"sizes": "4 3 0"}, "three positive"),
        ({"sizes": "4 3 5"}, "does not match"),
        ({"directions": "(1,0,0) (0,1,0)"}, "three 3D"),
        ({"directions": "(1,0) (0,1) (0,0,1)"}, "three 3D"),
        ({"directions": "(1,0.5,0) (0,1,0) (0,0,1)"}, "axis-aligned"),
        ({"directions": "(-1,0,0) (0,1,0) (0,0,1)"}, "positive"),
    ],
)
def test_read_nrrd_rejects(tmp_path: Path, kwargs: dict[str, Any], message: str) -> None:
    write_nrrd(tmp_path / "a.nrrd", np.zeros((2, 3, 4), dtype=np.int16), **kwargs)
    with pytest.raises(NrrdError, match=message):
        read_nrrd(tmp_path / "a.nrrd")


def test_read_nrrd_rejects_other_headers(tmp_path: Path) -> None:
    path = tmp_path / "a.nrrd"
    path.write_bytes(b"not an nrrd")
    with pytest.raises(NrrdError, match="not an NRRD"):
        read_nrrd(path)
    voxels = np.zeros((2, 3, 4), dtype=np.int16)
    base = HEADER.format(sizes="4 3 2", directions="(1,0,0) (0,1,0) (0,0,1)", encoding="gzip")
    for header, message in (
        (base.replace("dimension: 3", "dimension: 2"), "3D"),
        (base.replace("type: short", "type: float"), "int16"),
        (base.replace("endian: little", "endian: big"), "little-endian"),
        (base.replace("left-posterior-superior", "right-anterior-superior"), "space is"),
    ):
        write_nrrd(path, voxels, header=header)
        with pytest.raises(NrrdError, match=message):
            read_nrrd(path)


def test_read_nrrd_ignores_comments_and_defaults_endian(tmp_path: Path) -> None:
    voxels = np.ones((2, 3, 4), dtype=np.int16)
    header = HEADER.format(sizes="4 3 2", directions="(1,0,0) (0,1,0) (0,0,1)", encoding="gzip")
    header = "# note: x\n".join(["NRRD0004\n", header.split("\n", 1)[1]]).replace(
        "endian: little\n", ""
    )
    write_nrrd(tmp_path / "a.nrrd", voxels, header=header)
    assert read_nrrd(tmp_path / "a.nrrd").voxels.shape == (2, 3, 4)


def test_stages_render_all_six(ct_phantom: PhantomFactory, tmp_path: Path) -> None:
    volume = volume_of(ct_phantom)
    labels = np.zeros(volume.voxels.shape, dtype=np.uint32)
    labels[18:24, 60:68, 60:68] = 1
    result = render_stages(volume, labels)
    assert tuple(result.images) == STAGE_KEYS
    assert not np.array_equal(result.images["final"], result.images["clots"])
    assert result.slice_index in range(18, 24) or result.stored_slices > 0
    assert result.status == "ok"
    for image in result.images.values():
        assert image.shape == (DISPLAY_SIZE, DISPLAY_SIZE, 3)
        assert image.dtype == np.uint8
    assert not np.array_equal(result.images["raw"], result.images["hu_clip"])
    assert not np.array_equal(result.images["hu_clip"], result.images["lung_mask"])
    assert result.stored_slices <= result.slices
    save_stages(result, tmp_path / "out")
    assert sorted(path.stem for path in (tmp_path / "out").glob("*.png")) == sorted(STAGE_KEYS)


def test_stages_without_lungs_fall_back(ct_phantom: PhantomFactory) -> None:
    volume = volume_of(ct_phantom, lungs=(), trachea=False, bowel=False)
    result = render_stages(volume, np.zeros(volume.voxels.shape, dtype=np.uint32))
    assert result.status == "no_component"
    assert result.stored_slices == result.slices


def test_outline_is_clipped_to_the_frame() -> None:
    frame = np.zeros((20, 20, 3), dtype=np.float32)
    inside = _outline(frame, 2, 2, 10)
    assert inside[2, 5].tolist() == [255, 200, 0]
    beyond = _outline(frame, -5, -5, 40)
    assert beyond.shape == frame.shape
    assert not beyond[10, 10].any()


def entries() -> list[StudyEntry]:
    return [StudyEntry("001", "ok", 100, 288, 240), StudyEntry("e<1>", "narrow", 5, 10, 8)]


def synthetic_head() -> Headline:
    clots = [
        ClotOutcome(f"{i // 3:03d}", 50.0 * (i + 1) ** 1.5, i % 2 == 0, i % 3 != 0)
        for i in range(30)
    ]
    curve = np.linspace(0.2, 0.9, GRID.size)
    return Headline(clots, 12, 10, 300.0, 3000.0, [curve - 0.05, curve, curve + 0.05])


def finding(case_id: str, *, alarms: bool = True) -> dict[str, object]:
    item: dict[str, object] = {
        "case_id": case_id,
        "reference_clots": 2,
        "reference_volume_ml": 1.5,
        "reference_found": 1,
        "reference_central": 1,
        "vessels": True,
        "clots": [
            {"id": 1, "outcome": "found", "volume_ml": 1.0, "central": True, "centre": [1, 2, 3]},
        ],
    }
    if alarms:
        item["false_alarms"] = [{"id": 1, "volume_ml": 0.2, "centre": [3, 2, 1]}]
    return item


def test_page_has_aggregates_attribution_and_no_external_request() -> None:
    page = build_page(
        entries()[::-1], [finding("001"), finding("003", alarms=False)], synthetic_head()
    )
    assert 'src="img/e&lt;1&gt;/final.png"' in page
    assert "e&lt;1&gt;" in page
    assert "<1>" not in page
    for text in ("7,161", "6,854", "0.65 (0.62 to 0.68)", "CC BY", "10.21227/9bw7-6823"):
        assert text in page
    for text in ("found 20 of 30 clots", "1.2 false alarms", "What it cannot do", "89 of the 91"):
        assert text in page
    for item in HOW_BUILT:
        assert f'id="panel-{item[0]}"' in page
        assert f"{REPO}{item[7]}" in page
    assert page.count('<svg class="chart"') == 3
    assert "Triage on the RSPECT research data" in page
    assert "Doctor marked it and the model found it" in page
    assert "False alarm" in page
    assert 'src="http' not in page
    assert 'href="http' in page


def test_page_shows_the_strict_rule_and_the_joint_result() -> None:
    joint = JointSummary(1073, 340, 0.62, 0.58, 0.66, -0.08, 0.02, 0.65, 1.4)
    page = build_page([], [finding("001")], synthetic_head(), 17, joint)
    for text in ("17 of 30", "Do the two halves meet?", "too weak", "1.4 false alarms"):
        assert text in page
    for text in ('id="where"', 'id="how-sure"', 'id="is-there"', "Where the two meet"):
        assert text in page
    assert "no external validation" not in page
    assert "only yes or no was tested" in page
    bare = build_page([], None, synthetic_head())
    assert "Do the two halves meet?" not in bare
    assert "Two ways of counting" not in bare
    assert "no external validation" in bare
    assert 'id="where"' not in bare


def test_page_without_results_findings_or_studies() -> None:
    page = build_page([])
    assert "Triage on the RSPECT research data" not in page
    assert "niivue.umd.js" not in page
    assert 'id="step-slider"' not in page
    assert "What it cannot do" in page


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


def make_images(root: Path, study_ids: list[str]) -> None:
    for study_id in study_ids:
        (root / "img" / study_id).mkdir(parents=True)
        for key in (stage[0] for stage in STAGES):
            Image.new("L", (DISPLAY_SIZE, DISPLAY_SIZE), 90).save(
                root / "img" / study_id / f"{key}.png"
            )


def test_scenes_and_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_images(tmp_path, ["001"])
    assert len(list(scenes(tmp_path, ["001"]))) == 2 + len(STAGES)
    process = FakeProcess()
    captured: list[list[str]] = []

    def popen(command: list[str], **_: object) -> FakeProcess:
        captured.append(command)
        return process

    monkeypatch.setattr("subprocess.Popen", popen)
    seconds = render_video(tmp_path, ["001"], tmp_path / "out" / "v.mp4")
    assert seconds == pytest.approx(4.0 + len(STAGES) * 2.5 + 5.0)
    assert captured[0][0] == "ffmpeg"
    assert captured[0][-1].endswith("v.mp4")
    frame_bytes = WIDTH * HEIGHT * 3
    assert process.stdin.size % frame_bytes == 0
    assert process.stdin.size > 0
    assert process.stdin.closed


def test_video_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(VideoError, match="missing stage image"):
        list(scenes(tmp_path, ["001"]))
    make_images(tmp_path, ["001"])
    monkeypatch.setattr("subprocess.Popen", lambda *_a, **_k: FakeProcess(1))
    with pytest.raises(VideoError, match="code 1"):
        render_video(tmp_path, ["001"], tmp_path / "v.mp4")

    def refuse(*_a: object, **_k: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr("subprocess.Popen", refuse)
    with pytest.raises(VideoError, match="cannot start ffmpeg"):
        render_video(tmp_path, ["001"], tmp_path / "v.mp4")


def configure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CTPA_ARCHIVE_URL", "https://archive.invalid/x.zip")
    monkeypatch.setenv("CTPA_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data"


def test_cli_build_and_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ct_phantom: PhantomFactory
) -> None:
    data = configure(tmp_path, monkeypatch)
    images = data / "cadpe" / "images"
    images.mkdir(parents=True)
    phantom = ct_phantom()
    directions = (
        f"({phantom.column_spacing_mm},0,0) ({0},{phantom.row_spacing_mm},0) "
        f"(0,0,{phantom.z_spacing_mm})"
    )
    for name in ("001", "003"):
        write_nrrd(images / f"{name}.nrrd", phantom.voxels, directions=directions)
    masks = data / "cadpe" / "rs"
    masks.mkdir()
    for file in ("0001RefStd", "0003RefStd"):
        write_nrrd(masks / f"{file}.nrrd", np.zeros_like(phantom.voxels), directions=directions)
    runner = CliRunner()
    built = runner.invoke(app, ["demo", "build", "--case", "001", "--case", "003"])
    assert built.exit_code == 0
    assert "001: ok" in built.output
    page = (tmp_path / "docs" / "demo" / "index.html").read_text()
    assert "CAD-PE case 001" in page
    assert (tmp_path / "docs" / "demo" / "img" / "001" / "final.png").is_file()
    assert "no result files found" in built.output
    monkeypatch.setattr(cli_module, "_headline", lambda _derived: synthetic_head())
    with_results = runner.invoke(app, ["demo", "build", "--case", "001"])
    assert "no result files found" not in with_results.output
    assert "found 20 of 30 clots" in (tmp_path / "docs" / "demo" / "index.html").read_text()
    monkeypatch.undo()
    configure(tmp_path, monkeypatch)

    seen: list[tuple[Path, list[str], Path]] = []

    def fake_render(source: Path, cases: list[str], target: Path) -> float:
        seen.append((source, cases, target))
        return 54.0

    monkeypatch.setattr(cli_module, "render_video", fake_render)
    video = runner.invoke(app, ["demo", "video", "--case", "001"])
    assert video.exit_code == 0
    assert "54 s" in video.output
    assert seen[0][2] == data / "cadpe" / "demo" / "pipeline-walkthrough.mp4"
    assert seen[0][1] == ["001"]


def test_cli_demo_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    configure(tmp_path, monkeypatch)
    assert runner.invoke(app, ["demo", "build"]).exit_code == 1
    assert runner.invoke(app, ["demo", "build", "--case", "../x"]).exit_code == 1
    assert runner.invoke(app, ["demo", "video", "--case", "BAD"]).exit_code == 1
    bad = tmp_path / "data" / "cadpe" / "images"
    bad.mkdir(parents=True)
    (bad / "001.nrrd").write_bytes(b"junk")
    failed = runner.invoke(app, ["demo", "build", "--case", "001"])
    assert failed.exit_code == 1
    assert "cannot read" in failed.output
    write_nrrd(bad / "002.nrrd", np.zeros((2, 3, 4), dtype=np.int16))
    no_mask = runner.invoke(app, ["demo", "build", "--case", "002"])
    assert no_mask.exit_code == 1
    assert "clot mask" in no_mask.output
    assert runner.invoke(app, ["demo", "video", "--case", "001"]).exit_code == 1
    monkeypatch.delenv("CTPA_DATA_DIR")
    assert runner.invoke(app, ["demo", "build"]).exit_code == 1
    assert runner.invoke(app, ["demo", "video"]).exit_code == 1


def test_plural_and_counts_wording() -> None:
    from ctpa_triage.demo.page import plural

    assert plural(1, "region") == "1 region"
    assert plural(0, "clot") == "0 clots"
    assert plural(13, "clot") == "13 clots"
    page = build_page(entries(), None, synthetic_head())
    assert "89 of the 91" in page
    assert "weights CC BY 4.0" not in page


def test_headline_text_uses_whole_numbers() -> None:
    from ctpa_triage.demo.charts import headline_text

    text = headline_text(synthetic_head())
    assert text["lead"].startswith("The model found 20 of 30 clots")
    assert "1.2 false alarms per scan" in text["lead"]


def test_cli_headline_from_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ctpa_triage.clot.run import Derived

    derived = Derived(tmp_path)
    assert cli_module._headline(derived) is None
    derived.results.mkdir(parents=True)
    head = synthetic_head()
    monkeypatch.setattr(cli_module, "load_results", lambda _path: [])
    monkeypatch.setattr(cli_module, "read_folds", lambda _path: {})
    monkeypatch.setattr(cli_module, "validation_thresholds", lambda _d, _fp: {})
    monkeypatch.setattr(cli_module, "compute", lambda _r, _f, _t: head)
    assert cli_module._headline(derived) is head


def test_froc_chart_ignores_false_alarm_rates_no_fold_reaches() -> None:
    from ctpa_triage.demo.charts import froc_chart

    curve = np.linspace(0.2, 0.9, GRID.size)
    short = curve.copy()
    short[GRID > 2.0] = np.nan
    gone = np.full(GRID.size, np.nan)
    head = synthetic_head()
    head = Headline(head.clots, 12, 10, 300.0, 3000.0, [short, curve, gone])
    assert froc_chart(head).startswith("<svg")
