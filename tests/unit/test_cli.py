from __future__ import annotations

import functools
import json
import logging
import os
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from logging.handlers import QueueHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner, Result

import ctpa_triage
from ctpa_triage.cli import app
from ctpa_triage.ingest.manifest import build_manifest, write_manifest
from ctpa_triage.ingest.outcome import RetryPolicy
from ctpa_triage.ingest.qc import QcReport
from ctpa_triage.ingest.runner import (
    ProgressSnapshot,
    RunConfig,
    RunResult,
    Subset,
    default_workers,
    spawn_executor_factory,
)
from ctpa_triage.ingest.validate import (
    Defect,
    ManifestState,
    ValidationReport,
    validate_store,
)
from ctpa_triage.ingest.worker import LogQueue
from ctpa_triage.preprocessing.masks import MaskStatus
from ctpa_triage.store.spec import INT16_SPEC
from ctpa_triage.store.volume_store import SHARD_PATH, StoreLayout, acquire_store_lock

if TYPE_CHECKING:
    from conftest import IngestedStoreFactory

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
    assert "validate" in result.output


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


@pytest.mark.parametrize(
    "args",
    [
        ["--study-id", "s12"],
        ["--study-id", "s0001", "--study-id", "s00012"],
        ["--subset", "all", "--study-id", "s0001"],
    ],
    ids=["bad_id", "one_bad_id", "with_the_full_subset"],
)
def test_run_checks_study_ids_before_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, args: list[str]
) -> None:
    configure(monkeypatch, tmp_path)
    fake = install(monkeypatch, FakeRun())

    assert run_cli(*args).exit_code == 2
    assert fake.config is None


def test_run_passes_repeated_study_ids_as_a_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure_valid(monkeypatch, tmp_path)
    fake = install(monkeypatch, FakeRun())
    args = [value for sid in ("s0002", "s0001", "s0002") for value in ("--study-id", sid)]

    assert run_cli(*args).exit_code == 0
    assert fake.config is not None
    assert fake.config.study_ids == frozenset({"s0001", "s0002"})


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
    assert config.study_ids == frozenset()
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


# ingest validate


def validate_cli() -> Result:
    return CliRunner().invoke(app, ["ingest", "validate"])


def fake_report(
    study_defects: dict[str, tuple[Defect, ...]] | None = None,
) -> ValidationReport:
    found = study_defects or {}
    return ValidationReport(
        study_defects=found,
        studies_checked=3,
        current=3,
        stale=0,
        quarantine_records=0,
        shadowed_records=0,
        tmp_leftovers=0,
        not_in_manifest=0,
        manifest_state=ManifestState.OK,
        manifest_out_of_date=0,
        unexpected_entries=0,
        z_flip_not_current=0,
        defect_counts={
            defect: sum(defect in defects for defects in found.values()) for defect in Defect
        },
    )


def install_validate(
    monkeypatch: pytest.MonkeyPatch,
    report: ValidationReport | None = None,
    *,
    error: Exception | None = None,
    progress: tuple[int, int] | None = None,
) -> None:
    """Replace ``validate_store`` with one that reports progress, then returns or raises."""

    def fake(layout: StoreLayout, **kwargs: Any) -> ValidationReport:
        if progress is not None:
            kwargs["progress"](*progress)
        if error is not None:
            raise error
        assert report is not None
        return report

    monkeypatch.setattr("ctpa_triage.cli.validate_store", fake)


def create_store(data_dir: Path) -> StoreLayout:
    layout = StoreLayout.at(data_dir)
    layout.create()
    return layout


def assert_lock_free(layout: StoreLayout) -> None:
    descriptor = acquire_store_lock(layout.lock_path)
    assert descriptor is not None
    os.close(descriptor)


def test_validate_a_clean_store_exits_0_with_counts_on_stdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested = ingested_store()
    configure_valid(monkeypatch, tmp_path)

    result = validate_cli()

    assert result.exit_code == 0, result.output
    assert "Studies checked: 3" in result.stdout
    # The CLI validates against the default spec; test stores use a 32-pixel spec, so stale.
    assert "  stale, redone by the next run: 3" in result.stdout
    assert "Manifest: ok" in result.stdout
    assert "s000" not in result.stdout
    assert result.stderr == ""
    assert_lock_free(StoreLayout.at(ingested.train.data_dir))


def _drop_last_row(path: Path) -> None:
    table = pq.read_table(path)
    pq.write_table(table.slice(0, table.num_rows - 1), path)


def test_validate_counts_that_are_not_defects_exit_0(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested = ingested_store()
    configure_valid(monkeypatch, tmp_path)
    layout = StoreLayout.at(ingested.train.data_dir)
    (layout.quarantine_dir / "s0000.json").write_text(
        json.dumps(
            {"study_id": "s0000", "quarantine_reason": "zip_inflate", "failed_stage": "unzip"}
        )
    )
    (layout.tmp_dir / "s0001.leftover").mkdir()
    (layout.studies_dir / "notes.txt").write_text("x")
    _drop_last_row(layout.manifest_path)

    result = validate_cli()

    assert result.exit_code == 0, result.output
    for line in (
        "  shadowed by a published study: 1",
        "Leftovers in tmp/: 1",
        "Published studies not in the manifest: 1",
        "Unexpected entries: 1",
    ):
        assert line in result.stdout
    assert "notes" not in result.output


def test_validate_a_z_flip_mismatch_exits_3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested = ingested_store()
    configure_valid(monkeypatch, tmp_path)
    layout = StoreLayout.at(ingested.train.data_dir)
    path = layout.study_dir("s0001") / "volume.zarr" / "zarr.json"
    document = json.loads(path.read_text())
    document["attributes"]["z_flipped"] = True
    path.write_text(json.dumps(document))
    monkeypatch.setattr(
        "ctpa_triage.cli.validate_store",
        functools.partial(validate_store, preprocess_spec=ingested.spec),
    )

    result = validate_cli()

    assert result.exit_code == 3, result.output
    assert "s0001: z_flip_mismatch" in result.stderr
    assert "  z_flip_mismatch: 1" in result.stdout
    assert "Listed z-flip studies that are not current: 43" in result.stdout


def _mark_all_pending(path: Path) -> None:
    table = pq.read_table(path)
    rows = table.to_pylist()
    for row in rows:
        row.update(
            state="pending",
            spec_hash=None,
            store_spec_hash=None,
            voxels_sha256=None,
            completed_at=None,
        )
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)


def test_validate_a_manifest_left_pending_by_a_kill_exits_0(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested = ingested_store()
    configure_valid(monkeypatch, tmp_path)
    _mark_all_pending(StoreLayout.at(ingested.train.data_dir).manifest_path)
    # The CLI checks the default spec, and pending rows count only for current studies.
    monkeypatch.setattr(
        "ctpa_triage.cli.validate_store",
        functools.partial(validate_store, preprocess_spec=ingested.spec),
    )

    result = validate_cli()

    assert result.exit_code == 0, result.output
    assert "  current: 3" in result.stdout
    assert "Studies the manifest is out of date for, rebuilt by the next run: 3" in result.stdout


@pytest.mark.parametrize(
    ("report", "code"),
    [
        (fake_report(), 0),
        (fake_report({"s0001": (Defect.SHARD_MISSING,)}), 3),
    ],
    ids=["clean", "study_defect"],
)
def test_validate_exit_code_follows_the_defects(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, report: ValidationReport, code: int
) -> None:
    create_store(configure_valid(monkeypatch, tmp_path))
    install_validate(monkeypatch, report)

    assert validate_cli().exit_code == code


def test_validate_writes_progress_and_defects_to_stderr_and_counts_to_stdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    create_store(configure_valid(monkeypatch, tmp_path))
    report = fake_report({"s0001": (Defect.RUN_RECORD_INVALID, Defect.SHARD_MISSING)})
    install_validate(monkeypatch, report, progress=(2, 3))

    result = validate_cli()

    assert result.exit_code == 3
    assert result.stderr.splitlines() == [
        "validate: 2 of 3 studies checked",
        "s0001: run_record_invalid, shard_missing",
    ]
    assert "  shard_missing: 1" in result.stdout
    assert "s0001" not in result.stdout


def test_validate_while_the_lock_is_held_exits_5(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    layout = create_store(configure_valid(monkeypatch, tmp_path))
    install_validate(monkeypatch, error=AssertionError("validate_store must not run"))
    descriptor = acquire_store_lock(layout.lock_path)
    assert descriptor is not None
    try:
        result = validate_cli()
    finally:
        os.close(descriptor)

    assert result.exit_code == 5
    assert result.stderr == "Another process holds the store lock.\n"
    assert result.stdout == ""


@pytest.mark.parametrize("existing", [None, "root"], ids=["no_root", "no_studies"])
def test_validate_without_a_store_exits_1_and_creates_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, existing: str | None
) -> None:
    layout = StoreLayout.at(configure_valid(monkeypatch, tmp_path))
    if existing:
        layout.root.mkdir(parents=True)
    before = sorted(tmp_path.rglob("*"))

    result = validate_cli()

    assert result.exit_code == 1
    assert result.stderr == "Store not found.\n"
    assert sorted(tmp_path.rglob("*")) == before
    assert not layout.studies_dir.exists()


def test_validate_with_invalid_settings_exits_1_and_never_echoes_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path, CTPA_ARCHIVE_URL="http://leak.invalid/token-4711")

    result = validate_cli()

    assert result.exit_code == 1
    assert "Missing or invalid settings:" in result.output
    assert "CTPA_DATA_DIR" in result.output
    for leaked in ("leak.invalid", "token-4711"):
        assert leaked not in result.output


def test_validate_failure_exits_4_hides_the_message_and_releases_the_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    layout = create_store(configure_valid(monkeypatch, tmp_path))
    install_validate(monkeypatch, error=RuntimeError("bad study study-key-4711"))

    result = validate_cli()

    assert result.exit_code == 4
    assert result.stderr.startswith("Validation failed: RuntimeError at ")
    assert "study-key-4711" not in result.output
    assert result.stdout == ""
    assert_lock_free(layout)


def test_validate_output_carries_neither_a_study_key_nor_the_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested = ingested_store()
    configure_valid(monkeypatch, tmp_path)
    layout = StoreLayout.at(ingested.train.data_dir)
    layout.study_dir("s0001").joinpath("volume.zarr", *SHARD_PATH).unlink()
    keys = ingested.train.keys
    (layout.quarantine_dir / "s0002.json").write_text(
        json.dumps({"study_id": keys[2], "quarantine_reason": "dicom_parse"})
    )
    table = pq.read_table(layout.manifest_path)
    sizes = table.column("stored_bytes").to_pylist()
    sizes[0] += 1
    column = table.schema.get_field_index("stored_bytes")
    table = table.set_column(column, table.schema.field(column), pa.array(sizes, pa.int64()))
    pq.write_table(table, layout.manifest_path)

    result = validate_cli()

    assert result.exit_code == 3
    assert result.stderr.splitlines() == [
        "s0001: shard_missing",
        "s0002: record_invalid",
    ]
    assert "out of date for, rebuilt by the next run: 2" in result.stdout
    for text in (result.stdout, result.stderr):
        for key in keys:
            assert key not in text
        for url in (ingested.server.url, ARCHIVE_URL, "127.0.0.1"):
            assert url not in text
    for study_id in ("s0000", "s0001", "s0002"):
        assert study_id not in result.stdout


# ingest qc

QC_TIME = datetime(2026, 11, 24, 10, 30, 5, tzinfo=UTC)
QC_DIR = Path("rspect", "derived", "qc", "stage1-20261124T103005Z")


def qc_cli() -> Result:
    return CliRunner().invoke(app, ["ingest", "qc"])


def fix_qc_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ctpa_triage.cli._utc_now", lambda: QC_TIME)


def snapshot(root: Path) -> dict[Path, bytes]:
    """Every file under ``root`` except the lock, by path."""
    return {
        path: path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "LOCK"
    }


def test_qc_writes_the_sheet_and_reports_counts_on_stdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested = ingested_store()
    data_dir = configure_valid(monkeypatch, tmp_path)
    fix_qc_time(monkeypatch)
    layout = StoreLayout.at(data_dir)
    before = snapshot(layout.root)

    result = qc_cli()

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    lines = result.stdout.splitlines()
    assert lines[0] == f"QC sheet: {QC_DIR}/"
    assert lines[1] == "Studies rendered: 3"
    assert lines[2] == "Studies per section:"
    assert sum(int(line.rsplit(": ", 1)[1]) for line in lines[3:]) == 3
    out_dir = data_dir / QC_DIR
    assert (out_dir / "index.html").is_file()
    assert sorted(path.name for path in (out_dir / "tiles").iterdir()) == [
        "s0000.png",
        "s0001.png",
        "s0002.png",
    ]
    assert "Generated 2026-11-24 10:30:05 UTC" in (out_dir / "index.html").read_text()
    assert snapshot(layout.root) == before
    assert_lock_free(layout)
    assert str(data_dir) not in result.output
    assert ingested.server.url not in result.output


def test_qc_with_an_unreadable_study_exits_3_and_names_it_on_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested = ingested_store()
    data_dir = configure_valid(monkeypatch, tmp_path)
    fix_qc_time(monkeypatch)
    layout = StoreLayout.at(data_dir)
    shard = layout.study_dir("s0001").joinpath("volume.zarr", *SHARD_PATH)
    shard.write_bytes(shard.read_bytes()[:10])

    result = qc_cli()

    assert result.exit_code == 3
    assert result.stderr == "s0001: unreadable\n"
    assert "Studies rendered: 2" in result.stdout
    out_dir = data_dir / QC_DIR
    assert not (out_dir / "tiles" / "s0001.png").exists()
    assert 'class="placeholder"' in (out_dir / "index.html").read_text()
    assert_lock_free(layout)
    for text in (result.stdout, result.stderr, (out_dir / "index.html").read_text()):
        for key in ingested.train.keys:
            assert key not in text
        for url in (ingested.server.url, ARCHIVE_URL, "127.0.0.1"):
            assert url not in text


def test_qc_while_the_lock_is_held_exits_5_and_creates_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested_store()
    data_dir = configure_valid(monkeypatch, tmp_path)
    fix_qc_time(monkeypatch)
    layout = StoreLayout.at(data_dir)
    descriptor = acquire_store_lock(layout.lock_path)
    assert descriptor is not None
    try:
        result = qc_cli()
    finally:
        os.close(descriptor)

    assert result.exit_code == 5
    assert result.stderr == "Another process holds the store lock.\n"
    assert result.stdout == ""
    assert not (data_dir / "rspect" / "derived" / "qc").exists()


@pytest.mark.parametrize("existing", [None, "root"], ids=["no_root", "no_studies"])
def test_qc_without_a_store_exits_1_and_creates_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, existing: str | None
) -> None:
    layout = StoreLayout.at(configure_valid(monkeypatch, tmp_path))
    if existing:
        layout.root.mkdir(parents=True)
    before = sorted(tmp_path.rglob("*"))

    result = qc_cli()

    assert result.exit_code == 1
    assert result.stderr == "Store not found.\n"
    assert sorted(tmp_path.rglob("*")) == before


def test_qc_without_a_manifest_exits_1_and_creates_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    create_store(configure_valid(monkeypatch, tmp_path))
    before = sorted(tmp_path.rglob("*"))

    result = qc_cli()

    assert result.exit_code == 1
    assert result.stderr == "Manifest not found. Run ingest first.\n"
    assert result.stdout == ""
    assert sorted(tmp_path.rglob("*")) == before


def test_qc_into_an_existing_output_directory_exits_1_and_keeps_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested_store()
    data_dir = configure_valid(monkeypatch, tmp_path)
    fix_qc_time(monkeypatch)
    out_dir = data_dir / QC_DIR
    out_dir.mkdir(parents=True)
    (out_dir / "keep.txt").write_text("x")

    result = qc_cli()

    assert result.exit_code == 1
    assert result.stderr == "Output directory already exists.\n"
    assert result.stdout == ""
    assert [path.name for path in out_dir.iterdir()] == ["keep.txt"]
    assert_lock_free(StoreLayout.at(data_dir))


def test_qc_with_invalid_settings_exits_1_and_never_echoes_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    configure(monkeypatch, tmp_path, CTPA_ARCHIVE_URL="http://leak.invalid/token-4711")

    result = qc_cli()

    assert result.exit_code == 1
    assert "Missing or invalid settings:" in result.output
    for leaked in ("leak.invalid", "token-4711"):
        assert leaked not in result.output


def test_qc_failure_exits_4_hides_the_message_and_releases_the_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested_store()
    data_dir = configure_valid(monkeypatch, tmp_path)

    def fail(layout: StoreLayout, out_dir: Path, **kwargs: Any) -> QcReport:
        raise RuntimeError("bad study study-key-4711")

    monkeypatch.setattr("ctpa_triage.cli.build_qc_sheet", fail)

    result = qc_cli()

    assert result.exit_code == 4
    assert result.stderr.startswith("QC failed: RuntimeError at ")
    assert "study-key-4711" not in result.output
    assert result.stdout == ""
    assert_lock_free(StoreLayout.at(data_dir))


def test_qc_names_the_output_directory_after_the_utc_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested_store()
    data_dir = configure_valid(monkeypatch, tmp_path)

    result = qc_cli()

    assert result.exit_code == 0, result.output
    [created] = (data_dir / "rspect" / "derived" / "qc").iterdir()
    assert re.fullmatch(r"stage1-\d{8}T\d{6}Z", created.name)


def set_mask_status(layout: StoreLayout, status: MaskStatus) -> None:
    manifest = pd.read_parquet(layout.manifest_path)
    manifest["mask_status"] = str(status)
    manifest.to_parquet(layout.manifest_path, index=False)


def test_qc_mask_status_selects_studies_and_names_the_directory_after_the_statuses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested_store()
    data_dir = configure_valid(monkeypatch, tmp_path)
    fix_qc_time(monkeypatch)
    set_mask_status(StoreLayout.at(data_dir), MaskStatus.NARROW)

    result = CliRunner().invoke(
        app, ["ingest", "qc", "--mask-status", "short_extent", "--mask-status", "narrow"]
    )

    assert result.exit_code == 0, result.output
    assert result.stderr == ""
    lines = result.stdout.splitlines()
    assert lines[0] == "QC sheet: rspect/derived/qc/mask-narrow-short_extent-20261124T103005Z/"
    assert lines[1] == "Studies rendered: 3"
    page = (data_dir / lines[0].removeprefix("QC sheet: ") / "index.html").read_text()
    assert "<h1>QC sheet: mask status narrow, short_extent</h1>" in page


def test_qc_with_a_single_mask_status_and_no_match_renders_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested_store()
    data_dir = configure_valid(monkeypatch, tmp_path)
    fix_qc_time(monkeypatch)
    set_mask_status(StoreLayout.at(data_dir), MaskStatus.OK)

    result = CliRunner().invoke(app, ["ingest", "qc", "--mask-status", "implausible_volume"])

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[:2] == [
        "QC sheet: rspect/derived/qc/mask-implausible_volume-20261124T103005Z/",
        "Studies rendered: 0",
    ]


def test_qc_with_an_invalid_mask_status_exits_2_and_creates_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested_store()
    data_dir = configure_valid(monkeypatch, tmp_path)

    result = CliRunner().invoke(app, ["ingest", "qc", "--mask-status", "blurry"])

    assert result.exit_code == 2
    assert result.stdout == ""
    assert not (data_dir / "rspect" / "derived" / "qc").exists()


def test_qc_study_id_selects_studies_and_reports_the_missing_on_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested_store()
    data_dir = configure_valid(monkeypatch, tmp_path)
    fix_qc_time(monkeypatch)

    result = CliRunner().invoke(
        app, ["ingest", "qc", "--study-id", "s0001", "--study-id", "s0001", "--study-id", "s0077"]
    )

    assert result.exit_code == 0, result.output
    assert result.stderr == "s0077: not found\n"
    lines = result.stdout.splitlines()
    assert lines[0] == "QC sheet: rspect/derived/qc/ids-2-20261124T103005Z/"
    assert lines[1] == "Studies rendered: 1"
    page = (data_dir / lines[0].removeprefix("QC sheet: ") / "index.html").read_text()
    assert "<h1>QC sheet: selected studies (2)</h1>" in page


def test_qc_study_id_with_every_id_missing_exits_1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested_store()
    configure_valid(monkeypatch, tmp_path)

    result = CliRunner().invoke(app, ["ingest", "qc", "--study-id", "s0077", "--study-id", "s0078"])

    assert result.exit_code == 1
    assert result.stderr == "s0077: not found\ns0078: not found\n"
    assert result.stdout.splitlines()[1] == "Studies rendered: 0"


@pytest.mark.parametrize("value", ["0001", "s001", "s00001", "S0001", "s0001 ", "s000a"])
def test_qc_with_an_invalid_study_id_exits_2_and_creates_nothing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ingested_store: IngestedStoreFactory,
    value: str,
) -> None:
    ingested_store()
    data_dir = configure_valid(monkeypatch, tmp_path)

    result = CliRunner().invoke(app, ["ingest", "qc", "--study-id", "s0000", "--study-id", value])

    assert result.exit_code == 2
    assert result.stdout == ""
    assert not (data_dir / "rspect" / "derived" / "qc").exists()


def test_qc_with_study_id_and_mask_status_exits_2_and_creates_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ingested_store: IngestedStoreFactory
) -> None:
    ingested_store()
    data_dir = configure_valid(monkeypatch, tmp_path)

    result = CliRunner().invoke(
        app, ["ingest", "qc", "--study-id", "s0000", "--mask-status", "narrow"]
    )

    assert result.exit_code == 2
    assert result.stdout == ""
    assert not (data_dir / "rspect" / "derived" / "qc").exists()
