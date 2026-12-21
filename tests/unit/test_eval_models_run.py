import json
from pathlib import Path

import numpy as np
import pytest
from eval_helpers import fake_encoder, synthetic_manifest, write_store
from typer.testing import CliRunner

from ctpa_triage import cli as cli_module
from ctpa_triage.cli import app
from ctpa_triage.eval.layout import EvalLayout
from ctpa_triage.eval.models import (
    C_GRID,
    fit_embedding_probe,
    fit_metadata_probe,
    metadata_frame,
    prior_scores,
)
from ctpa_triage.eval.report import render_results
from ctpa_triage.eval.run import EvalError, create_split, embed_all, run_test
from ctpa_triage.eval.split import SplitError


def test_metadata_frame_fills_missing_values() -> None:
    manifest = synthetic_manifest()
    manifest.loc[3, "patient_position"] = None
    frame = metadata_frame(manifest)
    assert list(frame.columns) == [
        "mask_status",
        "convolution_kernel",
        "thickness_bin",
        "patient_position",
    ]
    assert frame.loc[3, "patient_position"] == "unknown"
    assert "unknown" in set(frame["thickness_bin"])


def test_prior_is_the_training_prevalence() -> None:
    scores = prior_scores(np.array([0, 0, 0, 1], dtype=np.int64), 3)
    assert scores.tolist() == [0.25, 0.25, 0.25]


def test_probes_separate_a_clear_signal() -> None:
    rng = np.random.default_rng(0)
    labels = np.array([0, 1] * 60, dtype=np.int64)
    features = rng.normal(size=(120, 5)) + labels[:, None] * 2.0
    fitted = fit_embedding_probe(features[:80], labels[:80], features[80:], labels[80:])
    assert fitted.c in C_GRID
    assert fitted.val_auroc > 0.9
    assert fitted.score(features[80:]).shape == (40,)
    meta = metadata_frame(synthetic_manifest()).iloc[:120]
    meta_probe = fit_metadata_probe(meta[:80], labels[:80], meta[80:], labels[80:])
    assert 0.0 <= meta_probe.val_auroc <= 1.0


def _prepare(tmp_path: Path) -> Path:
    write_store(tmp_path, synthetic_manifest())
    create_split(tmp_path)
    embed_all(tmp_path, fake_encoder)
    return tmp_path


def test_full_flow_scores_test_once(tmp_path: Path) -> None:
    data_dir = _prepare(tmp_path)
    result = run_test(data_dir)
    assert result["studies"]["train"] + result["studies"]["val"] + result["studies"]["test"] == 118
    assert result["metrics"]["B0"]["auroc"]["value"] == 0.5
    assert result["metrics"]["B2"]["auroc"]["value"] > 0.9
    assert set(result["breakdown"]) == {"mask_status", "slice_thickness", "kernel"}
    saved = json.loads(EvalLayout.at(data_dir).result_path.read_text())
    assert saved["design_version"] == result["design_version"]
    with pytest.raises(EvalError, match="already scored"):
        run_test(data_dir)
    text = render_results(result)
    assert "B2 embeddings" in text
    assert "| ok |" in text
    assert "s0" not in text.replace("s0.", "")


def test_render_marks_missing_values() -> None:
    result = {
        "studies": {"train": 1},
        "positives": {"train": 1},
        "metrics": {},
        "threshold_source": "t",
        "breakdown": {
            "kernel": [
                {
                    "subgroup": "a",
                    "studies": 1,
                    "positives": 1,
                    "sensitivity": None,
                    "specificity": float("nan"),
                    "auroc": 0.5,
                }
            ]
        },
    }
    assert "n/a | n/a | 0.50" in render_results(result)


def test_errors_without_inputs(tmp_path: Path) -> None:
    with pytest.raises(EvalError, match="manifest"):
        create_split(tmp_path)
    write_store(tmp_path, synthetic_manifest())
    with pytest.raises(SplitError):
        embed_all(tmp_path, fake_encoder)
    create_split(tmp_path)
    with pytest.raises(EvalError, match="no embedding"):
        run_test(tmp_path)


def test_cli_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CTPA_ARCHIVE_URL", "https://archive.invalid/x.zip")
    monkeypatch.setenv("CTPA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(cli_module, "load_encoder", lambda _device: fake_encoder)
    write_store(tmp_path / "data", synthetic_manifest())
    runner = CliRunner()
    split = runner.invoke(app, ["eval", "split"])
    assert split.exit_code == 0
    assert "excluded: 2" in split.output
    again = runner.invoke(app, ["eval", "split"])
    assert again.exit_code == 1
    embed = runner.invoke(app, ["eval", "embed"])
    assert embed.exit_code == 0
    assert "embedded 118 new studies" in embed.output
    report = tmp_path / "results.md"
    test = runner.invoke(app, ["eval", "test", "--report", str(report)])
    assert test.exit_code == 0
    assert report.read_text().startswith("# Results")
    repeat = runner.invoke(app, ["eval", "test"])
    assert repeat.exit_code == 1


def test_cli_progress_prints_every_500(capsys: pytest.CaptureFixture[str]) -> None:
    cli_module._echo_embed_progress(500, 900)
    cli_module._echo_embed_progress(7, 900)
    cli_module._echo_embed_progress(900, 900)
    assert capsys.readouterr().err.count("embed:") == 2


def test_cli_errors_with_bad_settings_and_missing_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    for name in ("CTPA_ARCHIVE_URL", "CTPA_DATA_DIR"):
        monkeypatch.delenv(name, raising=False)
    runner = CliRunner()
    for command in ("split", "embed", "test"):
        assert runner.invoke(app, ["eval", command]).exit_code == 1
    monkeypatch.setenv("CTPA_ARCHIVE_URL", "https://archive.invalid/x.zip")
    monkeypatch.setenv("CTPA_DATA_DIR", str(tmp_path / "empty"))
    monkeypatch.setattr(cli_module, "load_encoder", lambda _device: fake_encoder)
    for command in ("split", "embed", "test"):
        assert runner.invoke(app, ["eval", command]).exit_code == 1


def test_cli_test_without_report_prints_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CTPA_ARCHIVE_URL", "https://archive.invalid/x.zip")
    monkeypatch.setenv("CTPA_DATA_DIR", str(tmp_path / "data"))
    _prepare(tmp_path / "data")
    result = CliRunner().invoke(app, ["eval", "test"])
    assert result.exit_code == 0
    assert "# Results" in result.output
    assert not list(tmp_path.glob("*.md"))
