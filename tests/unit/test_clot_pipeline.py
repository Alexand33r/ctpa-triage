from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import nibabel as nib
import numpy as np
import pytest
import torch
from clot_helpers import TINY, synthetic_case, write_prepared
from test_demo import write_nrrd
from typer.testing import CliRunner

from ctpa_triage import cli as cli_module
from ctpa_triage.cli import app
from ctpa_triage.clot import run as run_module
from ctpa_triage.clot.data import (
    Case,
    ClotDataError,
    _resample,
    _resample_labels,
    crop_labels,
    list_cases,
    load_prepared,
    make_folds,
    mask_filename,
    prepare_case,
    read_folds,
    save_prepared,
    write_folds,
)
from ctpa_triage.clot.rule import rule_candidates
from ctpa_triage.clot.run import Derived, build_report, evaluate_fold, prepare_all, train_one
from ctpa_triage.clot.train import (
    build_model,
    load_model,
    normalise,
    predict,
    sample_patch,
    train_fold,
    validation_dice,
)
from ctpa_triage.demo.nrrd import NrrdError, read_labels
from ctpa_triage.preprocessing.transform import preprocess_volume

if TYPE_CHECKING:
    from conftest import PhantomFactory

CPU = torch.device("cpu")


def write_pair(
    root: Path,
    name: str,
    phantom_voxels: np.ndarray,
    labels: np.ndarray,
    spacing: tuple[float, float, float],
) -> None:
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "rs").mkdir(parents=True, exist_ok=True)
    z, y, x = spacing
    directions = f"({x},0,0) (0,{y},0) (0,0,{z})"
    write_nrrd(root / "images" / f"{name}.nrrd", phantom_voxels, directions=directions)
    header = None
    mask_path = root / "rs" / mask_filename(name)
    write_nrrd(mask_path, labels.astype(np.int16), directions=directions, header=header)
    raw = mask_path.read_bytes().replace(b"type: short", b"type: unsigned short")
    mask_path.write_bytes(raw)


def test_mask_filenames_and_listing(tmp_path: Path) -> None:
    assert mask_filename("001") == "0001RefStd.nrrd"
    assert mask_filename("e0032") == "e0032RefStd.nrrd"
    with pytest.raises(ClotDataError, match="no CAD-PE"):
        list_cases(tmp_path)
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "001.nrrd").write_bytes(b"")
    with pytest.raises(ClotDataError, match="mask file is missing"):
        list_cases(tmp_path)
    (tmp_path / "rs").mkdir()
    (tmp_path / "rs" / "0001RefStd.nrrd").write_bytes(b"")
    assert [case.case_id for case in list_cases(tmp_path)] == ["001"]


def test_read_labels_types(tmp_path: Path) -> None:
    write_nrrd(tmp_path / "a.nrrd", np.arange(24, dtype=np.int16).reshape(2, 3, 4))
    labels, spacing = read_labels(tmp_path / "a.nrrd")
    assert labels.dtype == np.uint32
    assert spacing == (2.5, 0.8, 0.7)
    write_nrrd(tmp_path / "n.nrrd", -np.ones((2, 3, 4), dtype=np.int16))
    with pytest.raises(NrrdError, match="negative"):
        read_labels(tmp_path / "n.nrrd")
    header = (tmp_path / "a.nrrd").read_bytes().replace(b"type: short", b"type: float")
    (tmp_path / "f.nrrd").write_bytes(header)
    with pytest.raises(NrrdError, match="integer labels"):
        read_labels(tmp_path / "f.nrrd")


def test_prepare_case_aligns_labels_with_the_crop(
    ct_phantom: PhantomFactory, tmp_path: Path
) -> None:
    phantom = ct_phantom()
    labels = np.zeros(phantom.voxels.shape, dtype=np.uint16)
    labels[18:24, 60:68, 60:68] = 1
    labels[20:22, 70:71, 70:71] = 2
    spacing = (phantom.z_spacing_mm, phantom.row_spacing_mm, phantom.column_spacing_mm)
    write_pair(tmp_path, "001", phantom.voxels, labels, spacing)
    case = list_cases(tmp_path)[0]
    prepared = prepare_case(case)
    assert prepared.image.dtype == np.int16
    assert prepared.labels.shape == prepared.image.shape
    assert prepared.status == "ok"
    assert set(prepared.clot_volume_mm3) == {1, 2}
    assert (prepared.labels == 1).any()
    assert prepared.lost_clots == []
    save_prepared(prepared, tmp_path / "prep")
    loaded = load_prepared(tmp_path / "prep", "001")
    assert np.array_equal(loaded.labels, prepared.labels)
    assert loaded.lost_clots == []
    with pytest.raises(ClotDataError, match="not prepared"):
        load_prepared(tmp_path / "prep", "zzz")
    crop = preprocess_volume(
        phantom.voxels,
        row_spacing_mm=phantom.row_spacing_mm,
        column_spacing_mm=phantom.column_spacing_mm,
        z_spacing_mm=phantom.z_spacing_mm,
    )
    cropped = crop_labels(labels.astype(np.uint32), crop)
    assert cropped.shape == crop.voxels.shape
    assert (cropped == 1).any()
    flat = dataclasses.replace(crop, crop_side_px=384, crop_y_start=0, crop_x_start=0)
    assert crop_labels(labels.astype(np.uint32), flat).shape == crop.voxels.shape


def test_upsampling_skips_smoothing() -> None:
    grid = _resample(np.ones((4, 4, 4), dtype=np.float32), (2.0, 2.0, 2.0), 1)
    assert grid.shape == (8, 8, 8)


def test_tiny_clots_are_reported_lost() -> None:
    labels = np.zeros((40, 40, 40), dtype=np.uint32)
    labels[20, 20, 20] = 4
    out, lost = _resample_labels(labels, (0.05, 0.05, 0.05), (2, 2, 2))
    assert lost == [4]
    assert out.sum() == 0
    kept, none = _resample_labels(labels, (1.0, 1.0, 1.0), (40, 40, 40))
    assert none == []
    assert kept[20, 20, 20] == 4


def test_prepare_case_errors(ct_phantom: PhantomFactory, tmp_path: Path) -> None:
    phantom = ct_phantom()
    spacing = (phantom.z_spacing_mm, phantom.row_spacing_mm, phantom.column_spacing_mm)
    labels = np.zeros(phantom.voxels.shape, dtype=np.uint16)
    write_pair(tmp_path, "001", phantom.voxels, labels[:-1], spacing)
    with pytest.raises(ClotDataError, match="geometry differ"):
        prepare_case(list_cases(tmp_path)[0])
    big = np.zeros(phantom.voxels.shape, dtype=np.uint16)
    big[18:22, 60:64, 60:64] = 300
    write_pair(tmp_path / "b", "001", phantom.voxels, big, spacing)
    with pytest.raises(ClotDataError, match="exceeds 255"):
        prepare_case(list_cases(tmp_path / "b")[0])


def test_folds_are_balanced_and_written_once(tmp_path: Path) -> None:
    ids = [f"{i:03d}" for i in range(11)]
    folds = make_folds(ids)
    assert sorted(set(folds.values())) == [0, 1, 2, 3, 4]
    assert folds == make_folds(ids[::-1])
    path = tmp_path / "x" / "folds.json"
    with pytest.raises(ClotDataError, match="does not exist"):
        read_folds(path)
    write_folds(folds, path)
    assert read_folds(path) == folds
    with pytest.raises(ClotDataError, match="already exists"):
        write_folds(folds, path)


def test_rule_finds_a_hole_in_a_bright_vessel() -> None:
    case = synthetic_case("a", clots=1)
    candidates = rule_candidates(case.image)
    assert candidates.scores.size >= 1
    assert (candidates.labels[case.labels > 0] > 0).any()
    assert rule_candidates(np.full((8, 8, 8), -800, dtype=np.int16)).scores.size == 0


def test_sampling_model_and_prediction() -> None:
    case = synthetic_case("a")
    image = normalise(case.image)
    assert image.min() >= 0.0
    assert image.max() <= 1.0
    rng = np.random.default_rng(0)
    patch, label = sample_patch(image, case.labels, 16, rng, 1.0)
    assert patch.shape == label.shape == (16, 16, 16)
    assert label.sum() > 0
    edge, _ = sample_patch(image, np.zeros_like(case.labels), 48, rng, 1.0)
    assert edge.shape == (48, 48, 48)
    model = build_model(TINY)
    logits = predict(model, case.image, CPU, TINY.patch, TINY.overlap)
    assert logits.shape == case.image.shape
    assert np.isfinite(logits).all()
    assert validation_dice(model, [case], CPU, TINY) >= 0.0
    assert validation_dice(model, [synthetic_case("e", clots=0)], CPU, TINY) == 0.0


def test_train_resume_and_load(tmp_path: Path) -> None:
    train = [synthetic_case("a", seed=1), synthetic_case("b", seed=2)]
    val = [synthetic_case("c", seed=3)]
    lines: list[str] = []
    directory = tmp_path / "models" / "fold0"
    best = train_fold(train, val, TINY, directory, CPU, lines.append)
    assert best.is_file()
    assert (directory / "last.pt").is_file()
    assert len(lines) == 2
    assert "val_dice" in lines[0]
    again = train_fold(train, val, TINY, directory, CPU, lines.append)
    assert again == best
    assert len(lines) == 2
    assert isinstance(load_model(best, TINY, CPU), torch.nn.Module)
    assert (tmp_path / "mlflow.db").is_file()
    skip = train_fold(
        train,
        val,
        TINY.__class__(**{**TINY.__dict__, "validate_every": 9, "epochs": 1}),
        tmp_path / "m2" / "f",
        CPU,
    )
    assert skip.is_file()


def make_derived(tmp_path: Path) -> Derived:
    derived = Derived(tmp_path / "data")
    ids = [f"{i:03d}" for i in range(10)]
    write_prepared(derived.prep, ids)
    write_folds(make_folds(ids), derived.folds)
    return derived


def test_best_checkpoint_follows_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scores = iter([0.5, 0.1])
    monkeypatch.setattr("ctpa_triage.clot.train.validation_dice", lambda *_a: next(scores))
    lines: list[str] = []
    config = dataclasses.replace(TINY, epochs=3, validate_every=2)
    train_fold(
        [synthetic_case("a")],
        [synthetic_case("b")],
        config,
        tmp_path / "m" / "f",
        CPU,
        lines.append,
    )
    assert "val_dice" not in lines[0]
    assert "val_dice 0.5000" in lines[1]
    assert "val_dice 0.1000" in lines[2]


def test_train_evaluate_and_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    derived = make_derived(tmp_path)
    train_one(derived, 0, TINY, CPU)
    for method in ("model", "rule"):
        payload = evaluate_fold(derived, 0, method, TINY, CPU)
        assert payload["fold"] == 0
        assert derived.result_path(method, 0).is_file()
        json.loads(derived.result_path(method, 0).read_text())
    assert (derived.pred / next(iter(derived.pred.iterdir())).name).is_file()
    report = build_report(derived)
    assert "3D U-Net (1 folds)" in report
    assert "Intensity rule" in report
    assert "curve value, threshold chosen on the test fold" in report
    assert "No validation results exist for this method" in report
    assert "Operating point" in report
    assert "Stricter rule" not in report
    evaluate_fold(derived, 0, "model", TINY, CPU, split="val")
    evaluate_fold(derived, 0, "rule", TINY, CPU, split="val")
    report = build_report(derived)
    assert "Found " in report
    assert "false alarms over" in report
    assert "Stricter rule: " in report
    assert 0 <= (run_module.strict_count(derived) or 0) <= 100
    assert run_module.strict_count(Derived(tmp_path / "empty")) is None
    assert "near the chest centre" in report
    assert "Dice, missed counted as 0" in report
    for path in derived.pred.glob("*.npz"):
        path.unlink()
    assert "Stricter rule" not in build_report(derived)
    assert build_report(Derived(tmp_path / "empty")).count("|") > 0
    monkeypatch.setattr(run_module, "train_fold", lambda *a, **k: Path("x"))
    assert train_one(derived, 1, TINY, CPU) == Path("x")


def test_prepare_all_and_cli(
    ct_phantom: PhantomFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    phantom = ct_phantom()
    data = tmp_path / "data"
    labels = np.zeros(phantom.voxels.shape, dtype=np.uint16)
    labels[18:24, 60:68, 60:68] = 1
    spacing = (phantom.z_spacing_mm, phantom.row_spacing_mm, phantom.column_spacing_mm)
    for name in ("001", "e0032"):
        write_pair(data / "cadpe", name, phantom.voxels, labels, spacing)
    derived = Derived(data)
    lines: list[str] = []
    assert prepare_all(derived, lines.append) == {"scans": 2, "lost_clots": 0}
    assert prepare_all(derived) == {"scans": 2, "lost_clots": 0}
    assert len(lines) == 2

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CTPA_ARCHIVE_URL", "https://archive.invalid/x.zip")
    monkeypatch.setenv("CTPA_DATA_DIR", str(data))
    runner = CliRunner()
    shutil_target = data / "cadpe" / "derived" / "prep-v1"
    for file in shutil_target.glob("*.npz"):
        file.unlink()
    assert "scans: 2" in runner.invoke(app, ["clot", "prepare"]).output
    seen: list[tuple[int, int, int]] = []

    def fake_train(_d: Derived, fold: int, config: object, _dev: object, _log: object) -> Path:
        seen.append((fold, config.epochs, config.iterations_per_epoch))  # type: ignore[attr-defined]
        return Path("best.pt")

    monkeypatch.setattr(cli_module, "train_one", fake_train)
    trained = runner.invoke(
        app, ["clot", "train", "--fold", "2", "--epochs", "3", "--iterations", "4"]
    )
    assert trained.exit_code == 0
    assert seen == [(2, 3, 4)]
    assert runner.invoke(app, ["clot", "train", "--fold", "2", "--sampling", "bad"]).exit_code == 1
    balanced = runner.invoke(
        app,
        ["clot", "train", "--fold", "1", "--sampling", "clot", "--version", "v3a", "--epochs", "2"],
    )
    assert balanced.exit_code == 0
    assert runner.invoke(app, ["clot", "evaluate", "--method", "bad"]).exit_code == 1
    assert (
        runner.invoke(app, ["clot", "evaluate", "--method", "rule", "--split", "bad"]).exit_code
        == 1
    )
    monkeypatch.setattr(
        cli_module,
        "evaluate_fold",
        lambda *_a: {"summary": {"sensitivity_at_2_fp": 0.5, "mean_dice": 0.25}},
    )
    ev = runner.invoke(app, ["clot", "evaluate", "--method", "rule", "--fold", "1"])
    assert "fold 1: sensitivity at 2 FP 0.50, Dice 0.25" in ev.output
    ev_all = runner.invoke(app, ["clot", "evaluate", "--method", "rule"])
    assert ev_all.output.count("fold") == 5
    out = tmp_path / "r.md"
    assert runner.invoke(app, ["clot", "report", "--out", str(out)]).exit_code == 0
    assert out.read_text().startswith("# Results: clot")


def test_cli_clot_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CTPA_ARCHIVE_URL", "https://archive.invalid/x.zip")
    monkeypatch.setenv("CTPA_DATA_DIR", str(tmp_path / "data"))
    runner = CliRunner()
    for args in (["prepare"], ["train", "--fold", "0"], ["evaluate", "--method", "rule"]):
        assert runner.invoke(app, ["clot", *args]).exit_code == 1
    assert Case("a", tmp_path, tmp_path).case_id == "a"


def test_export_cases_and_viewer_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ctpa_triage.clot.export import export_case, export_cases, predicted_mask
    from ctpa_triage.demo.page import StudyEntry, build_page

    derived = Derived(tmp_path / "data")
    write_prepared(derived.prep, ["001", "002"])
    derived.pred.mkdir(parents=True)
    case = synthetic_case("001", clots=2, seed=0)
    logits = np.where(case.labels > 0, 4.0, -10.0).astype(np.float32)
    np.savez_compressed(derived.pred / "001.npz", logit=logits.astype(np.float16))
    np.savez_compressed(derived.pred / "002.npz", logit=np.full((32, 32, 32), -10.0, np.float16))
    out = tmp_path / "3d"
    findings = export_cases(derived.prep, derived.pred, ["001", "002"], out, lambda _c: 0.5)
    assert findings[0]["model_clots"] == 2
    assert findings[0]["reference_found"] == findings[0]["reference_clots"]
    assert findings[1]["reference_clots"] == 1
    assert (out / "001" / "truth.nii.gz").stat().st_size > 0
    assert (out / "findings.json").is_file()
    assert predicted_mask(logits, 2.0).max() == 2
    assert predicted_mask(logits, 6.0).max() == 0
    assert export_case(case, logits, tmp_path / "x", 2.0)["case_id"] == "001"
    page = build_page([StudyEntry("001", "ok", 1, 2, 2)], findings)
    assert "niivue.umd.js" in page
    assert "radiologist" in page
    assert "false alarms per scan" in page
    assert "niivue.umd.js" not in build_page([StudyEntry("001", "ok", 1, 2, 2)])

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CTPA_ARCHIVE_URL", "https://archive.invalid/x.zip")
    monkeypatch.setenv("CTPA_DATA_DIR", str(tmp_path / "data"))
    runner = CliRunner()
    monkeypatch.setattr(cli_module, "operating_threshold", lambda *_a: 0.5)
    done = runner.invoke(app, ["clot", "export", "--case", "001", "--out", str(tmp_path / "o")])
    assert "exported 1 scans" in done.output
    assert (
        runner.invoke(app, ["clot", "export", "--case", "zzz", "--out", str(tmp_path)]).exit_code
        == 1
    )


def test_operating_threshold_comes_from_the_models_own_validation_scans(tmp_path: Path) -> None:
    from ctpa_triage.clot.run import operating_threshold, validation_thresholds

    derived = Derived(tmp_path)
    derived.folds.parent.mkdir(parents=True)
    derived.folds.write_text(json.dumps({"a": 0, "b": 1}))

    def case(case_id: str, fp: float) -> dict[str, object]:
        return {
            "case_id": case_id,
            "clot_ids": [1],
            "clot_scores": [0.9],
            "clot_volumes_mm3": [10.0],
            "clot_central": [True],
            "fp_scores": [fp],
            "dice": [],
        }

    for fold, fp in ((0, 0.99), (1, 0.3)):
        path = derived.result_path("model", fold, "val")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"fold": fold, "cases": [case("x", fp)]}))
    assert validation_thresholds(derived, 1) == pytest.approx({0: 0.9, 1: 0.3})
    assert operating_threshold(derived, "a", 1) == pytest.approx(0.9)
    assert operating_threshold(derived, "b", 1) == pytest.approx(0.3)


def test_the_head_can_express_confidence() -> None:
    """Regression (ADR 0005, second addendum): the v1 head could not exceed ~0.52."""
    torch.manual_seed(0)
    model = build_model(TINY)
    x = torch.zeros(1, 1, 16, 16, 16)
    x[..., 4:12, 4:12, 4:12] = 1.0
    y = torch.zeros_like(x)
    y[..., 4:12, 4:12, 4:12] = 1.0
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(150):
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        backward: Any = loss.backward
        backward()
        optimiser.step()
    probability = torch.sigmoid(model(x))
    assert float(probability[y > 0].min()) > 0.95
    assert float(probability[y == 0].max()) < 0.05


_axcodes: Any = nib.aff2axcodes
_apply: Any = nib.affines.apply_affine


def test_export_vessels_copies_masks_and_flags_missing(tmp_path: Path) -> None:

    nifti: Any = nib.Nifti1Image

    from ctpa_triage.clot.export import VESSEL_FILES, export_cases, export_vessels

    seg = tmp_path / "seg_001"
    seg.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    assert export_vessels(seg, out) is False
    nib.save(nifti(np.zeros((4, 4, 4), np.uint8), np.eye(4)), out / "ct.nii.gz")
    for name in VESSEL_FILES:
        data = np.zeros((4, 4, 4), np.uint8)
        data[1, 1, 1] = 7
        nib.save(nifti(data, np.eye(4)), seg / f"{name}.nii.gz")
    assert export_vessels(seg, out) is True
    saved = nib.Nifti1Image.from_filename(out / "lung_veins.nii.gz")
    assert int(np.asanyarray(saved.dataobj).max()) == 1
    assert _axcodes(saved.affine) == ("L", "P", "S")
    nib.save(nifti(np.zeros((5, 4, 4), np.uint8), np.eye(4)), seg / "lung_veins.nii.gz")
    with pytest.raises(ValueError, match="differs"):
        export_vessels(seg, out)

    derived = Derived(tmp_path / "data")
    write_prepared(derived.prep, ["001"])
    derived.pred.mkdir(parents=True)
    np.savez_compressed(derived.pred / "001.npz", logit=np.full((32, 32, 32), -10.0, np.float16))
    vessels = tmp_path / "vessels"
    (vessels / "seg_001").mkdir(parents=True)
    for name in VESSEL_FILES:
        data = np.zeros((32, 32, 32), np.uint8)
        nib.save(nifti(data, np.eye(4)), vessels / "seg_001" / f"{name}.nii.gz")
    findings = export_cases(
        derived.prep, derived.pred, ["001"], tmp_path / "e", lambda _c: 0.5, vessels
    )
    assert findings[0]["vessels"] is True
    assert (tmp_path / "e" / "001" / "lung_arteries.nii.gz").is_file()


def test_exported_orientation_matches_the_nrrd_direction(tmp_path: Path) -> None:
    """A marker on the patient's left stays on the left from NRRD to NIfTI (LPS to RAS)."""

    from ctpa_triage.clot.data import CROP_AFFINE
    from ctpa_triage.clot.export import _save
    from ctpa_triage.demo.nrrd import read_nrrd

    voxels = np.zeros((4, 5, 6), np.int16)  # (z, y, x)
    voxels[3, 1, 5] = 1  # high x = left, low y = anterior, high z = superior in LPS
    header = (
        "NRRD0004\ntype: short\ndimension: 3\nspace: left-posterior-superior\n"
        "sizes: 6 5 4\nspace directions: (1.5,0,0) (0,1.5,0) (0,0,1.5)\n"
        "kinds: domain domain domain\nendian: little\nencoding: raw\n\n"
    )
    (tmp_path / "a.nrrd").write_bytes(header.encode() + voxels.astype("<i2").tobytes())
    read = read_nrrd(tmp_path / "a.nrrd").voxels
    _save((read > 0).astype(np.uint8), tmp_path / "m.nii.gz")
    image = nib.Nifti1Image.from_filename(tmp_path / "m.nii.gz")
    assert _axcodes(image.affine) == ("L", "P", "S")
    x, y, z = (int(v[0]) for v in np.nonzero(np.asanyarray(image.dataobj)))
    world = _apply(image.affine, (x, y, z))
    assert world[0] < 0  # RAS world: negative x is the patient's left
    assert y == 1  # a low y index stays at the anterior end (axcode P: y grows to posterior)
    assert world[2] > 0  # superior
    assert np.array_equal(image.affine, CROP_AFFINE)


def test_exported_outcomes_equal_the_headline_rule(tmp_path: Path) -> None:
    """Found or missed in findings.json is the same call the headline makes at that threshold."""
    from ctpa_triage.clot.export import export_case
    from ctpa_triage.clot.froc import (
        CANDIDATE_THRESHOLD,
        OPERATING_THRESHOLD,
        evaluate_case,
        find_candidates,
    )

    case = synthetic_case("001", clots=2, seed=0)
    logits = np.full(case.labels.shape, -10.0, dtype=np.float32)
    logits[case.labels == 1] = 12.0
    logits[case.labels == 2] = 3.0
    saved = logits.astype(np.float16).astype(np.float32)
    result = evaluate_case(
        "001",
        case.labels,
        find_candidates(saved, CANDIDATE_THRESHOLD),
        find_candidates(saved, OPERATING_THRESHOLD),
        [],
        case.clot_volume_mm3,
    )
    for threshold in (2.0, 5.0, 13.0):
        finding = export_case(case, saved, tmp_path / str(threshold), threshold)
        headline_found = sum(s is not None and s >= threshold for s in result.clot_scores)
        assert finding["reference_found"] == headline_found


def test_lung_outline_drops_a_loose_pocket_of_air() -> None:
    from ctpa_triage.clot.export import lung_outline

    image = np.full((30, 30, 30), 40, dtype=np.int16)
    image[5:15, 5:25, 5:12] = -800  # left lung
    image[5:15, 5:25, 16:23] = -800  # right lung
    image[22:25, 14:17, 14:17] = -800  # small pocket of air below
    outline = lung_outline(image)
    assert outline[10, 10, 8] == 1
    assert outline[10, 10, 20] == 1
    assert outline[23, 15, 15] == 0
    assert lung_outline(np.full((8, 8, 8), 40, dtype=np.int16)).max() == 0


def test_clot_sampling_picks_small_clots_as_often_as_large_ones() -> None:
    labels = np.zeros((40, 40, 40), dtype=np.uint8)
    labels[2:30, 2:30, 2:30] = 1
    labels[35:37, 35:37, 35:37] = 2
    image = np.zeros(labels.shape, dtype=np.float32)
    small = {"voxel": 0, "clot": 0}
    for mode in small:
        rng = np.random.default_rng(0)
        for _ in range(200):
            _patch, label = sample_patch(image, labels, 6, rng, 1.0, mode)
            small[mode] += int(label.sum() > 0 and label.sum() <= 8)
    assert small["voxel"] < 10
    assert 60 < small["clot"] < 140
