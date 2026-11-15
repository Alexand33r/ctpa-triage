from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

import ctpa_triage
from ctpa_triage.cli import app

ARCHIVE_URL = "https://archive.invalid/rspect.zip"
STUDY_COUNT = 600


def configure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **values: str) -> Path:
    """Run in an empty working directory with only the given CTPA_ variables set."""
    monkeypatch.chdir(tmp_path)
    for name in ("CTPA_ARCHIVE_URL", "CTPA_DATA_DIR", "CTPA_FETCH_CONCURRENCY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return tmp_path / "data"


def configure_valid(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    return configure(
        monkeypatch,
        tmp_path,
        CTPA_ARCHIVE_URL=ARCHIVE_URL,
        CTPA_DATA_DIR=str(tmp_path / "data"),
    )


def write_metadata(data_dir: Path, *, drop_label_study: bool = False) -> None:
    """Write a synthetic RSPECT metadata directory with 600 studies in four label groups."""
    metadata = data_dir / "rspect" / "metadata"
    metadata.mkdir(parents=True)
    rows: list[tuple[str, int, int, int, int]] = [
        ("test/", 0, 0, 0, 0),
        ("test/test-0/s/x.dcm", 10, 8, 5, 9),
    ]
    labels: list[dict[str, object]] = []
    offset = 1000
    for number in range(STUDY_COUNT):
        key = f"study-{number:04d}"
        rows.append((f"train/{key}/", offset, 0, 0, 0))
        for image in range(2):
            offset += 100
            rows.append((f"train/{key}/s/img-{image}.dcm", offset, 8, 1000 + number, 2000))
            labels.append(
                {
                    "StudyInstanceUID": key,
                    "pe_present_on_image": 0,
                    "negative_exam_for_pe": int(number % 4 == 0),
                    "indeterminate": int(number % 4 == 1),
                    "rv_lv_ratio_gte_1": int(number % 4 == 3),
                    "central_pe": 0,
                }
            )
        offset += 100
    pd.DataFrame(
        rows,
        columns=["filename", "header_offset", "compress_type", "compress_size", "file_size"],
    ).sample(frac=1, random_state=1).to_parquet(metadata / "zip_index.parquet")
    frame = pd.DataFrame(labels)
    if drop_label_study:
        frame = frame[frame["StudyInstanceUID"] != "study-0000"]
    frame.to_csv(metadata / "train.csv", index=False)


def test_version_prints_package_version() -> None:
    result = CliRunner().invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.output.strip() == ctpa_triage.__version__


def test_ingest_without_a_command_lists_plan() -> None:
    result = CliRunner().invoke(app, ["ingest"])

    assert "plan" in result.output


def test_plan_with_missing_settings_fails_and_names_the_variables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path)

    result = CliRunner().invoke(app, ["ingest", "plan"])

    assert result.exit_code != 0
    assert "CTPA_ARCHIVE_URL" in result.output
    assert "CTPA_DATA_DIR" in result.output


def test_plan_with_invalid_settings_never_echoes_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(
        monkeypatch,
        tmp_path,
        CTPA_ARCHIVE_URL="http://leak.invalid/token-4711",
        CTPA_DATA_DIR="relative-dir-marker",
        CTPA_FETCH_CONCURRENCY="4242",
    )

    result = CliRunner().invoke(app, ["ingest", "plan"])

    assert result.exit_code != 0
    for name in ("CTPA_ARCHIVE_URL", "CTPA_DATA_DIR", "CTPA_FETCH_CONCURRENCY"):
        assert name in result.output
    for leaked in ("leak.invalid", "token-4711", "relative-dir-marker", "4242"):
        assert leaked not in result.output


def test_plan_without_input_files_names_the_missing_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure_valid(monkeypatch, tmp_path)

    result = CliRunner().invoke(app, ["ingest", "plan"])

    assert result.exit_code == 1
    assert "zip_index.parquet" in result.output


def test_plan_writes_the_selection_and_prints_counts_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = configure_valid(monkeypatch, tmp_path)
    write_metadata(data_dir)

    result = CliRunner().invoke(app, ["ingest", "plan"])

    assert result.exit_code == 0, result.output
    for line in (
        "  negative: 60",
        "  indeterminate: 30",
        "  positive_non_critical: 50",
        "  critical: 60",
        "  positive_non_critical, tercile 2: 16",
    ):
        assert line in result.output.splitlines()
    assert "Total compressed bytes:" in result.output
    assert "study-" not in result.output
    assert "archive.invalid" not in result.output
    derived = data_dir / "rspect" / "derived"
    assert [path.name for path in derived.iterdir()] == ["stage1_selection.parquet"]
    selection = pd.read_parquet(derived / "stage1_selection.parquet")
    assert len(selection) == 200


def test_plan_reports_ingest_errors_without_study_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = configure_valid(monkeypatch, tmp_path)
    write_metadata(data_dir, drop_label_study=True)

    result = CliRunner().invoke(app, ["ingest", "plan"])

    assert result.exit_code == 1
    assert "Cannot plan ingestion" in result.output
    assert "1 studies appear only in the archive index" in result.output
    assert "study-" not in result.output
    assert not (data_dir / "rspect" / "derived").exists()
