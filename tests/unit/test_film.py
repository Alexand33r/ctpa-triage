# ruff: noqa: PT018
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
from typer.testing import CliRunner

from ctpa_triage import cli as cli_module
from ctpa_triage.cli import app
from ctpa_triage.clot.froc import CaseResult
from ctpa_triage.clot.headline import (
    ClotOutcome,
    Headline,
    compute,
    load_results,
    select_cases,
)
from ctpa_triage.clot.run import Derived
from ctpa_triage.demo import film
from ctpa_triage.demo.film import (
    SAFE,
    Canvas,
    FilmError,
    blank,
    ease,
    encode,
)
from ctpa_triage.demo.joint import JointSummary, read_joint
from ctpa_triage.demo.palette import BY_KEY
from ctpa_triage.demo.scene3d import Camera, Look, Stage, load_scene, mask_mesh, silhouette
from ctpa_triage.eval.joint import result_path
from ctpa_triage.eval.layout import EvalLayout

nifti: Any = nib.Nifti1Image


def blob(shape: tuple[int, int, int], lo: tuple[int, ...], hi: tuple[int, ...], value: int = 1):  # type: ignore[no-untyped-def]
    data = np.zeros(shape, np.uint8)
    data[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = value
    return data


def write_export(root: Path) -> tuple[Path, dict[str, Any]]:
    directory = root / "009"
    directory.mkdir(parents=True)
    shape = (40, 40, 40)
    layers = {
        "lungs": blob(shape, (4, 4, 4), (18, 36, 36)) + blob(shape, (22, 4, 4), (36, 36, 36)),
        "lung_airways": blob(shape, (19, 18, 4), (21, 22, 36)),
        "lung_arteries": blob(shape, (8, 18, 8), (32, 24, 14)),
        "lung_veins": blob(shape, (8, 18, 24), (32, 24, 30)),
        "ct": blob(shape, (0, 0, 0), (40, 40, 40), 120),
        "clots": blob(shape, (10, 19, 9), (14, 23, 13), 1)
        + blob(shape, (26, 19, 9), (30, 23, 13), 2),
        "model_regions": blob(shape, (10, 19, 9), (14, 23, 13), 1)
        + blob(shape, (20, 6, 26), (24, 10, 30), 2),
    }
    for name, data in layers.items():
        nib.save(nifti(data, np.diag([1.5, 1.5, 1.5, 1.0])), directory / f"{name}.nii.gz")
    findings = {
        "case_id": "009",
        "reference_clots": 2,
        "lost_clots": 0,
        "clots": [
            {
                "id": 1,
                "outcome": "found",
                "volume_ml": 0.2,
                "central": True,
                "centre": [12, 21, 11],
            },
            {
                "id": 2,
                "outcome": "missed",
                "volume_ml": 0.1,
                "central": False,
                "centre": [28, 21, 11],
            },
        ],
        "false_alarms": [{"id": 2, "volume_ml": 0.3, "centre": [22, 8, 28]}],
    }
    return directory, findings


def small_head() -> Headline:
    clots = [ClotOutcome("009", 50.0 * (i + 1), i % 2 == 0, i % 3 != 0) for i in range(9)]
    return Headline(clots, 3, 3, 150.0, 350.0, [np.linspace(0, 1, 81)] * 5)


def test_scene_stage_and_colours(tmp_path: Path) -> None:
    directory, findings = write_export(tmp_path)
    scene = load_scene(directory, findings)
    assert len(scene.clots) == 2 and len(scene.alarms) == 1
    assert scene.radius > 0 and len(scene.focal) == 3
    assert set(np.unique(scene.marks)) == {0, 1, 2, 3}
    tiny = np.zeros((9, 9, 9), np.float32)
    tiny[4, 4, 4] = 1
    assert mask_mesh(tiny) is not None  # a one-voxel clot is not smoothed away
    with pytest.raises(ValueError, match="marked"):
        load_scene(directory, {**findings, "reference_clots": 3})
    ghost = {"id": 7, "outcome": "missed", "volume_ml": 0.1, "central": False, "centre": [1, 1, 1]}
    assert len(load_scene(directory, {**findings, "clots": [*findings["clots"], ghost]}).clots) == 2
    nib.save(
        nifti(np.zeros((40, 40, 40), np.uint8), np.diag([1.5, 1.5, 1.5, 1.0])),
        directory / "lung_airways.nii.gz",
    )
    assert "airways" not in load_scene(directory, findings).anatomy
    assert mask_mesh(np.zeros((4, 4, 4), np.float32)) is None
    assert mask_mesh(np.ones((1, 1, 1), np.float32), smooth=False) is not None
    stage = Stage(scene, (film.WIDTH, film.HEIGHT))
    try:
        white = {"clot1": (255, 255, 255)}
        stage.apply({"arteries": Look(0.5), "clot1": Look(1.0, "wire", 1.0)}, white)
        assert stage.actors["clot1"].GetProperty().GetColor() == (1.0, 1.0, 1.0)
        stage.apply({"clot1": Look(1.0)})  # R4.1: the outcome colour comes back
        found = tuple(c / 255 for c in BY_KEY["found"].color)
        assert stage.actors["clot1"].GetProperty().GetColor() == pytest.approx(found)
        stage.set_plane(30.0)
        stage.set_plane(None)
        stage.set_camera(Camera(200, 6, scene.radius * 3.4, scene.focal))
        assert stage.occlusion
        image = stage.render()
        assert image.shape == (film.HEIGHT, film.WIDTH, 3)
        assert silhouette(image).any()
        pixels = stage.project(np.array([scene.centre]))
        assert 0 < pixels[0, 0] < film.WIDTH
        stage.set_camera(Camera(200, 6, scene.radius * 0.5, scene.focal))
        assert not stage.occlusion
        point, pixel = stage.surface_point("arteries", (0.0, 500.0))
        assert point.shape == (3,) and len(pixel) == 2
        stage.set_camera(Camera(200, 6, scene.radius * 3.4, scene.focal))
        assert stage.occlusion
    finally:
        stage.close()


def test_ct_slice_has_the_spine_at_the_bottom(tmp_path: Path) -> None:
    directory, findings = write_export(tmp_path)
    scene = load_scene(directory, findings)
    scene.ct[:] = 0
    scene.ct[:, 35:38, :] = 255  # large y is posterior (spine side)
    rows = film.ct_slice(scene, 5)
    assert rows[30:, :].mean() > rows[:10, :].mean()
    assert film.slice_with_ring(scene, scene.clots[0], 200, (1, 2, 3)).size == (200, 200)


SUMMARY = JointSummary(1073, 340, 0.62, 0.58, 0.66, -0.08, 0.02, 0.65, 1.4)


def test_joint_result_in_plain_words(tmp_path: Path) -> None:
    assert read_joint(tmp_path) is None
    path = result_path(EvalLayout.at(tmp_path))
    path.parent.mkdir(parents=True)
    interval = {"value": 0.62, "low": 0.58, "high": 0.66}
    path.write_text(
        json.dumps(
            {
                "studies": 1073,
                "positives": 340,
                "metrics": {
                    "auroc": interval,
                    "auroc_minus_baseline": {"value": -0.03, "low": -0.08, "high": 0.02},
                },
                "baseline_auroc": 0.65,
                "alarms_per_negative_scan": 1.4,
            }
        )
    )
    assert read_joint(tmp_path) == SUMMARY
    assert "0.62, range 0.58 to 0.66" in SUMMARY.score_text
    assert "too weak" in SUMMARY.verdict and "No clear difference" in SUMMARY.comparison
    assert "1.4 false alarms" in SUMMARY.alarm_text
    assert "chance" in replace(SUMMARY, low=0.49).verdict
    assert "moderate" in replace(SUMMARY, auroc=0.75).verdict
    assert "useful" in replace(SUMMARY, auroc=0.85).verdict
    assert SUMMARY.comparison != replace(SUMMARY, difference_low=0.01).comparison
    assert replace(SUMMARY, difference_low=0.01).comparison.startswith("Better")
    assert replace(SUMMARY, difference_high=-0.01).comparison.startswith("Worse")


def test_ring_snaps_to_a_clot_voxel_on_its_slice(tmp_path: Path) -> None:
    directory, findings = write_export(tmp_path)
    clot = load_scene(directory, findings).clots[0]
    # Two far-apart branches: the centroid lies between them, outside the clot.
    branched = replace(
        clot,
        voxels=np.array([[2, 2, 7], [3, 2, 7], [20, 2, 7], [5, 5, 9]]),
        centre=np.array([12.0, 3.0, 12.0]),
    )
    assert film.slice_of(branched) == 7  # slice 8 holds no voxel; 7 is the nearest that does
    assert film.ring_point(branched) == (3, 2)


def test_every_shot_renders_at_key_moments(tmp_path: Path) -> None:
    directory, findings = write_export(tmp_path)
    scene = load_scene(directory, findings)
    stage = Stage(scene, (film.WIDTH, film.HEIGHT))
    try:
        listed = film.shots(stage, small_head(), "credit")
        assert [s.name for s in listed] == [
            "question",
            "hook",
            "why",
            "anatomy",
            "marks",
            "answer",
            "miss",
            "how_it_works",
            "results",
            "end",
        ]
        judged = film.shots(stage, small_head(), "credit", 4, SUMMARY)
        assert [s.name for s in judged][-3:] == ["results", "worklist", "end"]
        for name in ("results", "worklist"):
            shot = next(s for s in judged if s.name == name)
            for k in range(20):  # the layout check runs inside render()
                assert shot.render((k + 0.5) / 20).shape == (film.HEIGHT, film.WIDTH, 3)
            assert shot.captions
        moments = {
            "question": (0.0, 0.9),
            "hook": (0.0, 1.0),
            "why": (0.0, 0.1, 0.3, 0.6, 0.85, 0.95, 0.999),
            "anatomy": (0.05, 0.3, 0.55, 0.9),
            "marks": (0.1, 0.9),
            "answer": (0.1, 0.4, 0.7, 0.95),
            "miss": (0.1, 0.9),
            "how_it_works": (*((k + 0.5) / 6 for k in range(6)), 2.8 / 6, 3.9 / 6, 5.9 / 6),
            "results": (0.1, 0.9),
            "end": (0.5,),
        }
        for shot in listed:
            for t in moments[shot.name]:
                frame = shot.render(t)
                assert frame.shape == (film.HEIGHT, film.WIDTH, 3), (shot.name, t)
        captions: list[tuple[float, float, str]] = []
        starts: dict[str, tuple[float, float]] = {}
        frames = list(film.storyboard(listed[1:3], scale=0.02, captions=captions, starts=starts))
        assert set(starts) == {"hook", "why"}
        assert len(frames) == 9 and captions
        assert len(list(film.storyboard(listed[-1:], scale=0.02))) == 4
        assert film.srt(captions).startswith("1\n00:00:00,")
        assert film.middle([]) is None
        with pytest.raises(FilmError, match="too many clots"):
            film.results(
                Headline(
                    [ClotOutcome("x", 1.0, True, True)] * 200, 1, 1, 10.0, 20.0, [np.zeros(81)] * 5
                )
            ).render(0.9)
    finally:
        stage.close()


def test_flow_shot_streams_cells_and_passes_the_layout_check(tmp_path: Path) -> None:
    directory, findings = write_export(tmp_path)
    scene = load_scene(directory, findings)
    assert scene.flow is not None
    stage = Stage(scene, (film.WIDTH, film.HEIGHT))
    try:
        assert "wall_rest" in stage.actors
        shot = film.why(stage)
        for k in range(20):  # the layout check runs inside render()
            assert shot.render((k + 0.5) / 20).shape == (film.HEIGHT, film.WIDTH, 3)
        assert len(shot.captions) == 3
        stage.set_cells("up", np.array([[10.0, 10.0, 10.0]]), (200, 200, 200), 2.0)
        assert "up" in stage.cells
        stage.set_cells("up", np.zeros((0, 3)), (200, 200, 200), 2.0)
        assert "up" not in stage.cells
        stage.apply({})  # every particle layer is hidden by apply
        flow = scene.flow
        up, behind = film._cells(flow, flow.path, flow.radii, 0.2)
        late, _ = film._cells(flow, flow.path, flow.radii, 0.95)
        assert len(up) < len(late) <= film.CELL_COUNT and behind.shape[1] == 3
        assert abs(film._side_azimuth(flow.path, 10.0)) <= 180.0
        scene.flow = None
        with pytest.raises(FilmError, match="no marked clot in a lung artery"):
            film.why(stage)
    finally:
        stage.close()


def test_walls_are_only_split_when_there_is_a_route_with_something_behind_it(
    tmp_path: Path,
) -> None:
    directory, findings = write_export(tmp_path)
    scene = load_scene(directory, findings)
    assert scene.flow is not None
    plain = Stage(replace(scene, flow=None), (320, 180))
    ended = Stage(
        replace(scene, flow=replace(scene.flow, behind=scene.flow.behind[:0])), (320, 180)
    )
    try:
        assert "wall_rest" not in plain.actors
        assert "wall_behind" not in ended.actors
        assert "wall_rest" in ended.actors
    finally:
        plain.close()
        ended.close()


def test_layout_rules_and_helpers() -> None:
    empty = Canvas(blank())
    empty.legend([])
    assert empty.boxes == []
    crowded = Canvas(blank())
    crowded.text((SAFE, 300), "first line", 60, width=600)
    crowded.text((SAFE + 20, 330), "second line", 60, width=600)
    with pytest.raises(FilmError, match="overlaps"):
        crowded.check()
    assert ease(-1) == 0 and ease(2) == 1 and ease(0.5) == 0.5
    outside = Canvas(blank())
    outside.text((0, 100), "x", 30)
    with pytest.raises(FilmError, match="safe area"):
        outside.check()
    low = Canvas(blank())
    low.text((SAFE, film.HEIGHT - 10), "x", 30)
    with pytest.raises(FilmError, match="safe area"):
        low.check()
    crowded = Canvas(blank())
    crowded.text((SAFE, 100), " ".join(["word"] * 60), 20, width=1700)
    with pytest.raises(FilmError, match="too many words"):
        crowded.check()
    model = np.ones((film.HEIGHT, film.WIDTH), bool)
    covered = Canvas(blank(), model)
    covered.text((SAFE, 100), "hello", 30)
    with pytest.raises(FilmError, match="covers the 3D model"):
        covered.check()
    clean = Canvas(blank(), np.zeros((film.HEIGHT, film.WIDTH), bool))
    clean.label(
        300, "Lung arteries", "carry blood to the lungs", BY_KEY["arteries"].color, (900, 500)
    )
    clean.legend([BY_KEY["found"], BY_KEY["missed"], BY_KEY["false_alarm"]])
    clean.counters(150, [("found", 1), ("missed", 2), ("false_alarm", 0)])
    assert clean.done().shape == (film.HEIGHT, film.WIDTH, 3)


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


def test_encode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    process = FakeProcess()
    seen: list[list[str]] = []

    def popen(command: list[str], **_: object) -> FakeProcess:
        seen.append(command)
        return process

    monkeypatch.setattr("subprocess.Popen", popen)
    frames = iter([blank(), blank()])
    assert encode(frames, tmp_path / "o" / "v.mp4", audio=tmp_path / "m.mp3") == 2
    assert "-shortest" in seen[0] and process.stdin.closed
    assert process.stdin.size == 2 * film.WIDTH * film.HEIGHT * 3
    monkeypatch.setattr("subprocess.Popen", lambda *_a, **_k: FakeProcess(2))
    with pytest.raises(FilmError, match="code 2"):
        encode(iter([blank()]), tmp_path / "v.mp4")

    def refuse(*_a: object, **_k: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr("subprocess.Popen", refuse)
    with pytest.raises(FilmError, match="cannot start ffmpeg"):
        encode(iter([blank()]), tmp_path / "v.mp4")


def result(case_id: str, score: float | None, volume: float, fps: list[float]) -> CaseResult:
    return CaseResult(case_id, [1], [score], [volume], [volume > 100], fps, [])


def make_results() -> tuple[list[CaseResult], dict[str, int]]:
    cases = [
        result(f"c{i:02d}", 0.9 if i % 2 else None, 50.0 * (i + 1), [0.6] if i % 3 == 0 else [])
        for i in range(20)
    ]
    return cases, {c.case_id: i % 5 for i, c in enumerate(cases)}


def test_headline_numbers_groups_and_selection(tmp_path: Path) -> None:
    cases, folds = make_results()
    head = compute(cases, folds, dict.fromkeys(range(5), 0.5))
    assert len(head.clots) == 20 and head.found == 10
    assert head.fp_per_scan == head.false_alarms / 20
    totals = sum(head.group(g)[1] for g in ("small", "medium", "large"))
    assert totals == 20
    assert sum(head.group(g)[1] for g in ("central", "peripheral")) == 20
    assert len(head.froc) == 5
    for curve in head.froc:  # no extrapolation past the largest false alarm rate of a fold
        assert np.isnan(curve[-1])
        assert not np.isnan(curve[0])
    multi = [
        CaseResult(
            f"m{i}", [1, 2, 3], [0.9, None, 0.9 if i % 2 else None], [10.0] * 3, [True] * 3, [], []
        )
        for i in range(8)
    ]
    chosen = select_cases(
        compute(
            multi, {c.case_id: i % 5 for i, c in enumerate(multi)}, dict.fromkeys(range(5), 0.5)
        )
    )
    assert len(chosen) == 3 and len(set(chosen)) == 3
    for fold in range(5):
        path = tmp_path / "model" / f"fold{fold}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"cases": [c.__dict__ for c in cases[fold::5]]}))
    assert len(load_results(tmp_path)) == 20
    two = [ClotOutcome(case, 10.0, k % 2 == 0, True) for case in ("a", "b") for k in range(3)]
    assert len(select_cases(Headline(two, 1, 1, 1.0, 1.0, [np.zeros(81)] * 5))) == 2


def test_strict_count_follows_the_published_system(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    derived = Derived(tmp_path)
    assert cli_module._strict(derived) is None
    derived.results.mkdir(parents=True)
    (derived.results / "anatomy.json").write_text(
        json.dumps([{"strict_found": 2}, {"strict_found": 3}])
    )
    monkeypatch.setattr(cli_module, "final_system", lambda _derived: object())
    assert cli_module._strict(derived) == 5


def test_cli_film(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CTPA_ARCHIVE_URL", "https://archive.invalid/x.zip")
    monkeypatch.setenv("CTPA_DATA_DIR", str(tmp_path / "data"))
    runner = CliRunner()
    cases, folds = make_results()
    head = compute(cases, folds, dict.fromkeys(range(5), 0.5))
    assert runner.invoke(app, ["demo", "film"]).exit_code == 1  # no result files yet
    monkeypatch.setattr(cli_module, "_headline", lambda _derived: head)
    monkeypatch.setattr(cli_module, "_strict", lambda _derived: 7)
    source = tmp_path / "3d"
    source.mkdir()
    (source / "findings.json").write_text(json.dumps([{"case_id": "c01"}]))
    monkeypatch.setattr(cli_module, "load_scene", lambda *_a: object())
    monkeypatch.setattr(cli_module, "Stage", lambda *_a: object())
    monkeypatch.setattr(cli_module, "shots", lambda *_a: [])
    monkeypatch.setattr(cli_module, "storyboard", lambda *_a, **_k: iter(()))
    monkeypatch.setattr(cli_module, "encode", lambda *_a: 90)
    made: list[str] = []
    monkeypatch.setattr(cli_module, "cut_loop", lambda *_a: made.append("loop"))
    monkeypatch.setattr(cli_module, "poster", lambda *_a: made.append("poster"))
    monkeypatch.setattr(cli_module, "add_music", lambda *_a: made.append("music"))
    monkeypatch.setattr(cli_module, "probe_seconds", lambda *_a: 98.0)
    monkeypatch.setattr(
        cli_module,
        "storyboard",
        lambda *_a, starts, **_k: starts.update(answer=(1.0, 15.0)) or iter(()),
    )
    done = runner.invoke(app, ["demo", "film", "--case", "c01", "--source", str(source)])
    assert "wrote clot-film.mp4: 3 s" in done.output and made == ["loop", "poster"]
    with_music = runner.invoke(
        app, ["demo", "film", "--case", "c01", "--source", str(source), "--music", "m.ogg"]
    )
    assert with_music.exit_code == 0 and made[-1] == "music"

    def broken(*_a: object) -> None:
        raise FilmError("no sound")

    monkeypatch.setattr(cli_module, "add_music", broken)
    failed = runner.invoke(
        app, ["demo", "film", "--case", "c01", "--source", str(source), "--music", "m.ogg"]
    )
    assert failed.exit_code == 1 and "no sound" in failed.output
    picked = runner.invoke(app, ["demo", "film", "--source", str(source)])
    assert picked.exit_code == 1
    assert runner.invoke(app, ["demo", "film", "--case", "BAD!"]).exit_code == 1


def test_release_steps_call_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ctpa_triage.demo import release

    calls: list[list[str]] = []

    class Done:
        returncode = 0
        stdout = "98.4\n"

    def fake_run(command: list[str], **_: object) -> Done:
        calls.append(command)
        return Done()

    monkeypatch.setattr("subprocess.run", fake_run)
    silent, music = tmp_path / "s.mp4", tmp_path / "m.ogg"
    release.add_music(silent, music, tmp_path / "o.mp4", 98.4, 105.0)
    release.add_music(silent, music, tmp_path / "o2.mp4", 98.4, 60.0)
    release.cut_loop(silent, tmp_path / "l.mp4", 30.0, 14.0)
    release.poster(silent, tmp_path / "p.png", 40.0)
    assert release.probe_seconds(music) == pytest.approx(98.4)
    assert "loudnorm=I=-20" in " ".join(calls[0]) and "acrossfade" in " ".join(calls[0])
    assert "acrossfade" not in " ".join(calls[1]) and calls[1].count("-i") == 2
    assert "scale=960:-2" in " ".join(calls[2]) and "-frames:v" in calls[3]

    class Failed:
        returncode = 3

    monkeypatch.setattr("subprocess.run", lambda *_a, **_k: Failed())
    with pytest.raises(FilmError, match="code 3"):
        release.poster(silent, tmp_path / "p.png", 1.0)

    def refuse(*_a: object, **_k: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr("subprocess.run", refuse)
    with pytest.raises(FilmError, match="cannot start ffmpeg"):
        release.poster(silent, tmp_path / "p.png", 1.0)
    with pytest.raises(FilmError, match="cannot read the length"):
        release.probe_seconds(music)
