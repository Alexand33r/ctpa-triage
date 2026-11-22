import logging
import time
from collections.abc import Callable
from logging.handlers import QueueHandler
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner, Result

import ctpa_triage
from ctpa_triage.cli import app
from ctpa_triage.ingest.manifest import build_manifest, write_manifest
from ctpa_triage.ingest.outcome import RetryPolicy
from ctpa_triage.ingest.runner import (
    ProgressSnapshot,
    RunConfig,
    RunResult,
    Subset,
    default_workers,
    spawn_executor_factory,
)
from ctpa_triage.ingest.worker import LogQueue
from ctpa_triage.store.spec import INT16_SPEC
from ctpa_triage.store.volume_store import StoreLayout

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


def test_ingest_help_lists_plan_and_run() -> None:
    result = CliRunner().invoke(app, ["ingest", "--help"])

    assert "plan" in result.output
    assert "run" in result.output


class FakeRun:
    """Stands in for ``run_ingestion``: records its call and returns or raises as told."""

    def __init__(
        self,
        exit_code: int = 0,
        *,
        error: Exception | None = None,
        body: Callable[[RunConfig, LogQueue], None] | None = None,
    ) -> None:
        self.exit_code = exit_code
        self.error = error
        self.body = body
        self.config: RunConfig | None = None
        self.kwargs: dict[str, Any] = {}

    def __call__(self, config: RunConfig, **kwargs: Any) -> RunResult:
        self.config = config
        self.kwargs = kwargs
        if self.body is not None:
            self.body(config, kwargs["log_queue"])
        if self.error is not None:
            raise self.error
        return RunResult(self.exit_code, {}, {}, 0)


def install(monkeypatch: pytest.MonkeyPatch, fake: FakeRun) -> FakeRun:
    monkeypatch.setattr("ctpa_triage.cli.run_ingestion", fake)
    return fake


def run_cli(*args: str) -> Result:
    return CliRunner().invoke(app, ["ingest", "run", *args])


def study_row(index: int, key: str) -> dict[str, object]:
    return {
        "study_key": key,
        "study_id": f"s{index:04d}",
        "study_index": index,
        "state": "done",
        "spec_hash": "a",
        "store_spec_hash": "b",
        "voxels_sha256": "c",
        "group": "negative",
        "mask_status": "ok",
        "stored_bytes": 1000,
    }


def write_store_manifest(data_dir: Path, key: str) -> None:
    layout = StoreLayout.at(data_dir)
    write_manifest(build_manifest([study_row(0, key)]), layout.manifest_path)


@pytest.mark.parametrize("code", [0, 1, 3, 4, 5, 130])
def test_run_passes_the_exit_code_through(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, code: int
) -> None:
    configure_valid(monkeypatch, tmp_path)
    install(monkeypatch, FakeRun(code))

    assert run_cli().exit_code == code


def test_run_with_invalid_settings_exits_1_and_never_echoes_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(
        monkeypatch,
        tmp_path,
        CTPA_ARCHIVE_URL="http://leak.invalid/token-4711",
        CTPA_DATA_DIR="relative-dir-marker",
    )
    fake = install(monkeypatch, FakeRun())

    result = run_cli()

    assert result.exit_code == 1
    assert "Missing or invalid settings:" in result.output
    assert "CTPA_ARCHIVE_URL" in result.output
    for leaked in ("leak.invalid", "token-4711", "relative-dir-marker"):
        assert leaked not in result.output
    assert fake.config is None


@pytest.mark.parametrize(
    "args",
    [
        ["--workers", "0"],
        ["--workers", "9"],
        ["--subset", "bogus"],
        ["--store-spec", "uint8"],
        ["--retry-quarantined", "bogus"],
        ["--limit", "-1"],
        ["--max-outage", "0"],
        ["--min-free-gb", "-1"],
    ],
)
def test_run_rejects_out_of_range_and_unknown_values_as_usage_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, args: list[str]
) -> None:
    configure_valid(monkeypatch, tmp_path)
    fake = install(monkeypatch, FakeRun())

    assert run_cli(*args).exit_code == 2
    assert fake.config is None


def test_run_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    configure(
        monkeypatch,
        tmp_path,
        CTPA_ARCHIVE_URL=ARCHIVE_URL,
        CTPA_DATA_DIR=str(tmp_path / "data"),
        CTPA_FETCH_CONCURRENCY="2",
    )
    fake = install(monkeypatch, FakeRun())

    assert run_cli().exit_code == 0

    config = fake.config
    assert config is not None
    assert config.data_dir == tmp_path / "data"
    assert config.archive_url.get_secret_value() == ARCHIVE_URL
    assert config.subset is Subset.STAGE1
    assert config.store_spec is INT16_SPEC
    assert config.workers == default_workers(2) == 3
    assert config.retry_policy is RetryPolicy.TRANSIENT
    assert config.limit is None
    assert config.max_outage_seconds == 30 * 60
    assert config.min_free_gb == 20
    assert fake.kwargs["executor_factory"] is spawn_executor_factory
    assert fake.kwargs["clock"] is time.monotonic
    assert fake.kwargs["log_queue"] is not None
    assert callable(fake.kwargs["progress"])


def test_run_passes_explicit_options(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    configure_valid(monkeypatch, tmp_path)
    fake = install(monkeypatch, FakeRun())

    result = run_cli(
        "--subset",
        "all",
        "--store-spec",
        "int16",
        "--workers",
        "6",
        "--retry-quarantined",
        "none",
        "--limit",
        "0",
        "--max-outage",
        "5",
        "--min-free-gb",
        "1.5",
    )

    assert result.exit_code == 0, result.output
    config = fake.config
    assert config is not None
    assert config.subset is Subset.ALL
    assert config.workers == 6
    assert config.retry_policy is RetryPolicy.NONE
    assert config.limit == 0
    assert config.max_outage_seconds == 300.0
    assert config.min_free_gb == 1.5


def test_run_progress_lines_go_to_stderr(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    configure_valid(monkeypatch, tmp_path)

    def report(config: RunConfig, queue: LogQueue) -> None:
        fake.kwargs["progress"](ProgressSnapshot(done=1, quarantined=0, pending=2, fetched_bytes=0))

    fake = install(monkeypatch, FakeRun(body=report))

    result = run_cli()

    assert "progress: done 1 | quarantined 0 | pending 2 |" in result.stderr
    assert "progress:" not in result.stdout


def test_run_prints_no_manifest_message_when_none_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure_valid(monkeypatch, tmp_path)
    install(monkeypatch, FakeRun(1))

    result = run_cli()

    assert "No manifest was written." in result.stderr
    assert "Store summary:" not in result.output


def test_run_prints_the_store_summary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    data_dir = configure_valid(monkeypatch, tmp_path)
    install(
        monkeypatch,
        FakeRun(body=lambda config, queue: write_store_manifest(data_dir, "key-0")),
    )

    result = run_cli()

    lines = result.stderr.splitlines()
    assert "Store summary:" in lines
    assert "  done: 1" in lines
    assert "Stored bytes of done studies: 1,000" in lines
    assert "No manifest was written." not in result.output
    assert result.stdout == ""


def test_run_failure_exits_4_hides_the_message_and_still_prints_the_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = configure_valid(monkeypatch, tmp_path)
    install(
        monkeypatch,
        FakeRun(
            error=RuntimeError("bad study study-key-4711"),
            body=lambda config, queue: write_store_manifest(data_dir, "study-key-4711"),
        ),
    )

    result = run_cli()

    assert result.exit_code == 4
    assert "ERROR: ingestion failed: RuntimeError at " in result.stderr
    assert "Store summary:" in result.stderr
    log_text = log_file_text(data_dir)
    assert "ingestion failed: RuntimeError at " in log_text
    for text in (result.output, log_text):
        assert "study-key-4711" not in text


def log_file_text(data_dir: Path) -> str:
    logs = list(StoreLayout.at(data_dir).logs_dir.glob("run-*.log"))
    assert len(logs) == 1
    return logs[0].read_text(encoding="utf-8")


def test_run_logs_and_output_carry_neither_the_url_nor_a_study_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data_dir = configure_valid(monkeypatch, tmp_path)

    def work(config: RunConfig, queue: LogQueue) -> None:
        handler = QueueHandler(queue)
        logging.getLogger().addHandler(handler)
        try:
            logging.getLogger("httpx").info("HTTP Request: GET %s", ARCHIVE_URL)
            logging.getLogger("ctpa.test.worker").info("worker line for s0000")
        finally:
            logging.getLogger().removeHandler(handler)
        logging.getLogger("ctpa.test.parent").info("parent line")
        write_store_manifest(data_dir, "study-key-4711")

    install(monkeypatch, FakeRun(body=work))

    result = run_cli()

    assert result.exit_code == 0, result.output
    log_text = log_file_text(data_dir)
    assert "worker line for s0000" in log_text
    assert "parent line" in log_text
    for text in (result.stdout, result.stderr, log_text):
        assert "archive.invalid" not in text
        assert "study-key-4711" not in text
    assert "Store summary:" in result.stderr
