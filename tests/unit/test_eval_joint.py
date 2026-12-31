import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from test_eval_models_run import _prepare
from typer.testing import CliRunner

from ctpa_triage import cli as cli_module
from ctpa_triage.cli import app
from ctpa_triage.clot.froc import CANDIDATE_THRESHOLD
from ctpa_triage.clot.train import TrainConfig
from ctpa_triage.eval import joint
from ctpa_triage.eval.layout import EvalLayout
from ctpa_triage.eval.run import EvalError, run_test
from ctpa_triage.store.volume_store import StoredVolume

DEVICE = torch.device("cpu")


def stored(voxels: np.ndarray[Any, Any], spacing: float = 1.5) -> StoredVolume:
    attributes = {f"output_{axis}_spacing_mm": spacing for axis in ("z", "row", "column")}
    return StoredVolume(voxels, attributes)


def fake_predict(
    model: torch.nn.Module, image: np.ndarray[Any, Any], *_: object
) -> np.ndarray[Any, Any]:
    logits = np.full(image.shape, -9.0, dtype=np.float32)
    level = float(getattr(model, "level", -9.0)) + float(image.mean()) / 1000.0
    logits[0, 0, :4] = level
    return logits


class Fake(torch.nn.Module):
    def __init__(self, level: float) -> None:
        super().__init__()
        self.level = level


def test_study_input_resamples_and_checks_the_crop() -> None:
    voxels = np.zeros((4, 8, 8), dtype=np.int16)
    image = joint.study_input(stored(voxels, 3.0))
    assert image.shape == (8, 16, 16)
    with pytest.raises(EvalError, match="HU range"):
        joint.study_input(stored(np.full((2, 2, 2), 2000, dtype=np.int16)))
    with pytest.raises(EvalError, match="spacing"):
        joint.study_input(stored(voxels, 0.0))


def test_score_image_takes_the_highest_logit_or_the_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(joint, "predict", fake_predict)
    image = np.zeros((8, 8, 8), dtype=np.int16)
    maxima, alarms = joint.score_image(
        image, [Fake(3.0), Fake(-9.0)], [2.0, 2.0], DEVICE, TrainConfig()
    )
    assert maxima == [3.0, CANDIDATE_THRESHOLD]
    assert alarms == [1, 0]


def _ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(joint, "predict", fake_predict)
    monkeypatch.setattr(
        joint, "read_volume", lambda directory: stored(_voxels(directory.name), 1.5)
    )
    data_dir = _prepare(tmp_path)
    run_test(data_dir)
    return data_dir


def _voxels(study_id: str) -> np.ndarray[Any, Any]:
    return np.full((8, 8, 8), int(study_id[1:]) % 100, dtype=np.int16)


def test_flow_scores_each_study_once_and_writes_one_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = _ready(tmp_path, monkeypatch)
    layout = EvalLayout.at(data_dir)
    models = [Fake(3.0), Fake(1.0)]
    ran = joint.score_split(data_dir, "test", models, [2.0, 2.0], DEVICE, TrainConfig(), limit=2)
    assert ran == 2
    with pytest.raises(EvalError, match="not scored"):
        joint.evaluate(data_dir)
    total = len(joint.split_ids(layout, "test"))
    assert (
        joint.score_split(data_dir, "test", models, [2.0, 2.0], DEVICE, TrainConfig()) == total - 2
    )
    result = joint.evaluate(data_dir)
    assert result["studies"] == total
    assert result["positives"] + result["negatives"] == total
    assert result["alarms_per_negative_scan"] == 0.5
    assert set(result["groups"]) == {"critical", "positive_non_critical"}
    low, high = result["metrics"]["auroc"]["low"], result["metrics"]["auroc"]["high"]
    assert low <= result["metrics"]["auroc"]["value"] <= high
    text = joint.render(result)
    assert "zero-shot" in text
    assert "s0" not in text
    with pytest.raises(EvalError, match="already scored"):
        joint.evaluate(data_dir)
    with pytest.raises(EvalError, match="already scored"):
        joint.score_split(data_dir, "test", models, [2.0, 2.0], DEVICE, TrainConfig())


def test_excluded_and_unreproducible_baseline_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = _ready(tmp_path, monkeypatch)
    with pytest.raises(EvalError, match="excluded"):
        joint.score_split(data_dir, "excluded", [], [], DEVICE, TrainConfig())
    joint.score_split(data_dir, "test", [Fake(1.0)], [2.0], DEVICE, TrainConfig())
    layout = EvalLayout.at(data_dir)
    published = json.loads(layout.result_path.read_text())
    published["metrics"]["B2"]["auroc"]["value"] = 0.123
    layout.result_path.write_text(json.dumps(published))
    with pytest.raises(EvalError, match="reproduce"):
        joint.evaluate(data_dir)


def test_render_marks_missing_values() -> None:
    interval = {"value": 0.5, "low": 0.4, "high": 0.6}
    result = {
        "studies": 1,
        "positives": 0,
        "baseline_auroc": 0.65,
        "alarms_per_negative_scan": 0.0,
        "metrics": dict.fromkeys((*joint.METRICS, "auroc_minus_baseline"), interval),
        "groups": {"critical": {"studies": 0, "found": 0, "auroc": None}},
        "slice_thickness": {"<=1.0 mm": {"studies": 1, "positives": 0, "auroc": None}},
    }
    assert joint.render(result).count("n/a") == 2


def test_cli_scores_and_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CTPA_ARCHIVE_URL", "https://archive.invalid/x.zip")
    monkeypatch.setenv("CTPA_DATA_DIR", str(tmp_path / "data"))
    data_dir = _ready(tmp_path / "data", monkeypatch)
    assert data_dir == tmp_path / "data"
    monkeypatch.setattr(
        cli_module, "validation_thresholds", lambda *_a: dict.fromkeys(range(5), 2.0)
    )
    monkeypatch.setattr(cli_module, "load_model", lambda *_a: Fake(1.0))
    runner = CliRunner()
    assert runner.invoke(app, ["eval", "joint-score", "--split", "bad"]).exit_code == 1
    early = runner.invoke(app, ["eval", "joint-report"])
    assert early.exit_code == 1
    scored = runner.invoke(app, ["eval", "joint-score", "--split", "test"])
    assert scored.exit_code == 0, scored.output
    out = tmp_path / "joint.md"
    report = runner.invoke(app, ["eval", "joint-report", "--out", str(out)])
    assert report.exit_code == 0, report.output
    assert out.read_text().startswith("# Results")
    failed = runner.invoke(app, ["eval", "joint-score", "--split", "test"])
    assert failed.exit_code == 1


def test_bootstrap_redraws_a_resample_with_one_class() -> None:
    labels = np.array([0, 1], dtype=np.int64)
    scores = np.array([0.1, 0.9])
    result = joint.bootstrap(labels, scores, scores, resamples=20)
    assert result["auroc"]["value"] == 1.0
    assert result["auroc_minus_baseline"]["value"] == 0.0
