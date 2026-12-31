import json
import subprocess
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
import pytest
from clot_helpers import write_prepared
from typer.testing import CliRunner

from ctpa_triage import cli as cli_module
from ctpa_triage.cli import _export_rules, _headline, app
from ctpa_triage.clot.anatomy import (
    BASELINE,
    SETTINGS,
    Setting,
    artery_distance,
    build_report,
    case_results,
    choose_setting,
    compare_folds,
    filter_candidates,
    final_system,
    run_comparison,
)
from ctpa_triage.clot.data import (
    CROP_AFFINE,
    PreparedCase,
    make_folds,
    read_folds,
    save_prepared,
    write_folds,
)
from ctpa_triage.clot.export import export_cases
from ctpa_triage.clot.froc import Candidates, CaseResult
from ctpa_triage.clot.run import Derived
from ctpa_triage.clot.vessels import VesselError, segment_all, write_hu_crop

nifti: Any = nib.Nifti1Image


def write_arteries(path: Path, voxel: tuple[int, int, int] | None) -> None:
    data = np.zeros((32, 32, 32), np.uint8)
    if voxel is not None:
        data[voxel] = 1
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nifti(data, np.diag([1.5, 1.5, 1.5, 1.0])), path)


def test_artery_distance_in_mm_and_empty_mask(tmp_path: Path) -> None:
    write_arteries(tmp_path / "a.nii.gz", (2, 3, 4))
    distance = artery_distance(tmp_path / "a.nii.gz")
    assert distance[4, 3, 2] == 0.0
    assert distance[4, 3, 4] == pytest.approx(3.0)
    write_arteries(tmp_path / "b.nii.gz", None)
    assert np.isinf(artery_distance(tmp_path / "b.nii.gz")).all()


def test_artery_mask_must_match_the_crop_grid(tmp_path: Path) -> None:
    write_arteries(tmp_path / "a.nii.gz", (2, 3, 4))
    assert artery_distance(tmp_path / "a.nii.gz", (32, 32, 32)).shape == (32, 32, 32)
    with pytest.raises(ValueError, match="!= crop"):
        artery_distance(tmp_path / "a.nii.gz", (32, 32, 31))
    data = np.zeros((4, 4, 4), np.uint8)
    for name, affine in (
        ("size", np.eye(4)),
        ("rotated", np.array([[0, 1.5, 0, 0], [1.5, 0, 0, 0], [0, 0, 1.5, 0], [0, 0, 0, 1.0]])),
    ):
        nib.save(nifti(data, affine), tmp_path / f"{name}.nii.gz")
        with pytest.raises(ValueError, match=r"1\.5 mm crop grid"):
            artery_distance(tmp_path / f"{name}.nii.gz")


def test_filter_candidates_keeps_near_and_weights_far() -> None:
    labels = np.zeros((1, 1, 10), np.int32)
    labels[0, 0, 1] = 1
    labels[0, 0, 8] = 2
    candidates = Candidates(labels, np.array([0.9, 0.8]))
    distance = np.broadcast_to(np.arange(10, dtype=np.float32) * 1.5, (1, 1, 10)).copy()
    kept = filter_candidates(candidates, distance, Setting(3.0, 0.5))
    assert list(kept.scores) == pytest.approx([0.9, 0.8 + np.log(0.5)])
    removed = filter_candidates(candidates, distance, Setting(3.0, 0.0))
    assert list(removed.scores) == [0.9]
    assert removed.labels.max() == 1
    floored = filter_candidates(candidates, distance, Setting(3.0, 0.5), floor=0.5)
    assert list(floored.scores) == [0.9]
    empty = Candidates(np.zeros((1, 1, 10), np.int32), np.zeros(0))
    assert filter_candidates(empty, distance, BASELINE) is empty


def fake_result(case_id: str, hit: float | None, fp: list[float]) -> CaseResult:
    return CaseResult(case_id, [1], [hit], [100.0], [True], fp, [0.5] if hit else [])


def fake_results(better: str) -> dict[str, dict[str, CaseResult]]:
    ids = [f"c{i}" for i in range(10)]
    out: dict[str, dict[str, CaseResult]] = {BASELINE.name: {}}
    for case_id in ids:
        out[BASELINE.name][case_id] = fake_result(case_id, 0.6, [0.9, 0.8])
    for setting in SETTINGS:
        out[setting.name] = {}
        for case_id in ids:
            good = setting.name == better
            out[setting.name][case_id] = fake_result(case_id, 0.6, [] if good else [0.9, 0.8])
    return out


def test_choose_setting_and_compare_folds() -> None:
    results = fake_results("m6_w0.25")
    folds = make_folds(sorted(results[BASELINE.name]))
    others = {name: list(per.values()) for name, per in results.items()}
    assert choose_setting(others).name == "m6_w0.25"
    ties = {name: list(per.values()) for name, per in fake_results("none").items()}
    assert choose_setting(ties) == Setting(18.0, 0.5)
    validation = dict.fromkeys(range(5), results)
    rows = compare_folds(results, validation, folds)
    assert [row["fold"] for row in rows] == [0, 1, 2, 3, 4]
    assert all(row["setting"] == "m6_w0.25" for row in rows)
    report = build_report(rows)
    assert "5 of 5 folds improve" in report
    assert "Mean paired difference at 1 FP per scan: +1.000" in report


def test_case_results_run_comparison_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    derived = Derived(tmp_path / "data")
    ids = [f"{i:03d}" for i in range(1, 11)]
    write_prepared(derived.prep, ids)
    write_folds(make_folds(ids), derived.folds)
    derived.pred.mkdir(parents=True)
    for fold in range(5):
        (derived.pred / "val" / f"fold{fold}").mkdir(parents=True)
    for case_id in ids:
        logits = np.full((32, 32, 32), -10.0, np.float16)
        logits[14:18, 14:18, 14:18] = 4.0
        np.savez_compressed(derived.pred / f"{case_id}.npz", logit=logits)
        np.savez_compressed(
            derived.pred / "val" / f"fold{read_folds(derived.folds)[case_id]}" / f"{case_id}.npz",
            logit=logits,
        )
        write_arteries(
            derived.root / "vessels" / f"seg_{case_id}" / "lung_arteries.nii.gz", (16, 16, 16)
        )
    per = case_results(derived.prep, derived.pred, derived.root / "vessels", "001")
    assert set(per) == {BASELINE.name, *(s.name for s in SETTINGS)}
    path = run_comparison(derived)
    rows = json.loads(path.read_text())
    assert len(rows) == 5
    assert all("strict_found" in row and row["cases"] for row in rows)
    assert "Stricter rule with the filter" in build_report(rows)

    for row in rows:
        row["new"]["sensitivity_at_1_fp"] = row["old"]["sensitivity_at_1_fp"]
    path.write_text(json.dumps(rows))
    assert final_system(derived) is None
    assert _export_rules(derived)[1] is None
    rows[0]["new"]["sensitivity_at_1_fp"] += 0.5
    path.write_text(json.dumps(rows))
    final = final_system(derived)
    assert final is not None
    assert len(final.results) == len(ids)
    threshold_for, refine_for = _export_rules(derived)
    assert refine_for is not None
    head = _headline(derived)
    assert head is not None
    assert head.scans == len(ids)
    exported = export_cases(
        derived.prep,
        derived.pred,
        ["001"],
        tmp_path / "3d",
        threshold_for,
        refine_for=refine_for,
    )
    assert exported[0]["score_threshold"] == round(threshold_for("001"), 3)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CTPA_ARCHIVE_URL", "https://archive.invalid/x.zip")
    monkeypatch.setenv("CTPA_DATA_DIR", str(tmp_path / "data"))
    runner = CliRunner()
    out = tmp_path / "a.md"
    done = runner.invoke(app, ["clot", "anatomy", "--out", str(out)])
    assert done.exit_code == 0
    assert out.read_text().startswith("# Results: anatomy filter")
    monkeypatch.setattr(cli_module, "run_comparison", lambda *_a: (_ for _ in ()).throw(OSError()))
    assert runner.invoke(app, ["clot", "anatomy", "--out", str(out)]).exit_code == 1


def test_segment_all_is_resumable_and_reports_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prep, vessels = tmp_path / "prep", tmp_path / "vessels"
    write_prepared(prep, ["001", "002"])
    write_hu_crop(prep, "001", tmp_path / "x.nii.gz")
    assert nib.Nifti1Image.from_filename(tmp_path / "x.nii.gz").shape == (32, 32, 32)
    calls: list[list[str]] = []

    def run(command: list[str], **_: object) -> subprocess.CompletedProcess[bytes]:
        calls.append(command)
        write_arteries(Path(command[4]) / "lung_arteries.nii.gz", None)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("subprocess.run", run)
    seen: list[str] = []
    assert segment_all(prep, vessels, Path("ts"), seen.append) == 2
    assert segment_all(prep, vessels, Path("ts"), seen.append) == 0
    assert len(calls) == 2
    assert seen == ["001: segmented", "002: segmented"]
    assert "-d" not in calls[0]
    (vessels / "seg_001" / "lung_arteries.nii.gz").unlink()
    assert segment_all(prep, vessels, Path("ts"), device="mps") == 1
    assert calls[-1][-2:] == ["-d", "mps"]

    (vessels / "seg_002" / "lung_arteries.nii.gz").unlink()
    monkeypatch.setattr("subprocess.run", lambda c, **_: subprocess.CompletedProcess(c, 3))
    with pytest.raises(VesselError, match="002: TotalSegmentator exited with code 3"):
        segment_all(prep, vessels, Path("ts"))

    def refuse(*_a: object, **_k: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr("subprocess.run", refuse)
    with pytest.raises(VesselError, match="cannot start"):
        segment_all(prep, vessels, Path("ts"))


def test_cli_vessels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CTPA_ARCHIVE_URL", "https://archive.invalid/x.zip")
    monkeypatch.setenv("CTPA_DATA_DIR", str(tmp_path / "data"))
    runner = CliRunner()
    monkeypatch.setattr(cli_module, "segment_all", lambda *_a: 3)
    assert "segmented 3 scans" in runner.invoke(app, ["clot", "vessels"]).output

    def fail(*_a: object) -> int:
        raise VesselError("boom")

    monkeypatch.setattr(cli_module, "segment_all", fail)
    assert runner.invoke(app, ["clot", "vessels", "--executable", "x"]).exit_code == 1


def test_crop_for_totalsegmentator_has_the_nrrd_orientation(tmp_path: Path) -> None:
    prep = tmp_path / "prep"
    image = np.zeros((4, 5, 6), dtype=np.int16)
    image[1, 2, 3] = 500
    save_prepared(
        PreparedCase("007", image, np.zeros_like(image, dtype=np.uint8), 1.5, {}, [], "ok"), prep
    )
    write_hu_crop(prep, "007", tmp_path / "007.nii.gz")
    loaded: Any = nib.load(tmp_path / "007.nii.gz")
    assert np.array_equal(loaded.affine, CROP_AFFINE)
    assert cast(Any, nib).aff2axcodes(loaded.affine) == ("L", "P", "S")
