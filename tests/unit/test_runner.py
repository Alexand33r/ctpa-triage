from __future__ import annotations

import dataclasses
import fcntl
import io
import itertools
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import zipfile
from collections.abc import Callable
from concurrent.futures import Executor, Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pydicom
import pytest
from numpy.typing import NDArray
from pydantic import SecretStr

from ctpa_triage.ingest import fetch, runner, worker
from ctpa_triage.ingest.outcome import (
    FailedStage,
    QuarantineReason,
    RetryPolicy,
    StudyState,
)
from ctpa_triage.ingest.rspect_corrections import StudyIdList
from ctpa_triage.ingest.runner import (
    ProgressSnapshot,
    RunConfig,
    RunResult,
    Subset,
    default_workers,
    run_ingestion,
    spawn_executor_factory,
)
from ctpa_triage.ingest.worker import SlotState, StudyTask
from ctpa_triage.preprocessing.spec import PreprocessSpec
from ctpa_triage.preprocessing.transform import PreprocessedVolume, preprocess_volume
from ctpa_triage.store.volume_store import FaultHook, StoreError, StoreLayout, read_volume

if TYPE_CHECKING:
    from conftest import PhantomStudyFactory, RangeServer, TrainStore, TrainStoreFactory

P = ParamSpec("P")
T = TypeVar("T")

SPEC = PreprocessSpec(output_size=32)
OLD_SPEC = PreprocessSpec(version="v0", output_size=32)
WORKER_STEPS = ["metadata_written", "shard_written", "synced", "run_json_written", "staging_synced"]
UNSTABLE_COLUMNS = [
    "fetch_seconds",
    "unzip_seconds",
    "decode_seconds",
    "preprocess_seconds",
    "store_seconds",
    "total_seconds",
    "worker_peak_rss_bytes",
    "completed_at",
    "run_id",
    "package_version",
    "zarr_version",
    "study_attempts",
]
REAL_KILL_PROCESS = runner._kill_process
CHILD_SCRIPT = Path(__file__).parents[1] / "process_child.py"


class SimulatedKill(BaseException):
    """Stands in for process death at a fault step; no ``except Exception`` catches it."""


class FakeClock:
    """A monotonic clock that advances by ``step`` seconds on every call."""

    def __init__(self, step: float = 1.0) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


class InlineExecutor(Executor):
    """Runs the initializer once and every task synchronously in the calling process."""

    def __init__(self, initializer: Callable[..., object], initargs: tuple[object, ...]) -> None:
        initializer(*initargs)
        slot = initargs[2]
        assert isinstance(slot, SlotState)
        self.slot = slot

    def submit(self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        future: Future[T] = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as error:
            future.set_exception(error)
        return future


class Deferred:
    """Executors that run the preflight at once and hold study tasks until ``release``."""

    def __init__(self) -> None:
        self.tasks: list[Callable[[], None]] = []

    def factory(self, initializer: Callable[..., object], initargs: tuple[object, ...]) -> Executor:
        return _DeferredExecutor(initializer, initargs, self)

    def release(self) -> None:
        tasks, self.tasks = self.tasks, []
        for task in tasks:
            task()


class _DeferredExecutor(InlineExecutor):
    def __init__(
        self, initializer: Callable[..., object], initargs: tuple[object, ...], owner: Deferred
    ) -> None:
        super().__init__(initializer, initargs)
        self.owner = owner

    def submit(self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        if fn is worker.preflight:
            return super().submit(fn, *args, **kwargs)
        future: Future[T] = Future()

        def run() -> None:
            future.set_result(fn(*args, **kwargs))

        self.owner.tasks.append(run)
        return future


class Crashing:
    """Executors whose worker dies for the planned studies, a planned number of times."""

    def __init__(self, plan: dict[str, int], stage: FailedStage = FailedStage.DECODE) -> None:
        self.plan = plan
        self.stage = stage
        self.created = 0

    def factory(self, initializer: Callable[..., object], initargs: tuple[object, ...]) -> Executor:
        self.created += 1
        return _CrashingExecutor(initializer, initargs, self)


class _CrashingExecutor(InlineExecutor):
    def __init__(
        self, initializer: Callable[..., object], initargs: tuple[object, ...], owner: Crashing
    ) -> None:
        super().__init__(initializer, initargs)
        self.owner = owner

    def submit(self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        task = args[0] if args else None
        if isinstance(task, StudyTask) and self.owner.plan.get(task.study_id, 0) > 0:
            self.owner.plan[task.study_id] -= 1
            task.staging_dir.mkdir()
            self.slot.set_stage(self.owner.stage)
            future: Future[T] = Future()
            future.set_exception(BrokenProcessPool("the worker died"))
            return future
        return super().submit(fn, *args, **kwargs)


class _CrashBeforeStartExecutor(InlineExecutor):
    """Leaves its slot at the store stage and dies before any study task runs."""

    def __init__(self, initializer: Callable[..., object], initargs: tuple[object, ...]) -> None:
        super().__init__(initializer, initargs)
        self.slot.set_stage(FailedStage.STORE)

    def submit(self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        if fn is worker.preflight:
            return super().submit(fn, *args, **kwargs)
        future: Future[T] = Future()
        future.set_exception(BrokenProcessPool("the worker died"))
        return future


class _BrokenPreflightExecutor(InlineExecutor):
    def submit(self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        future: Future[T] = Future()
        future.set_exception(BrokenProcessPool("the worker died"))
        return future


class _SlowPreflightExecutor(InlineExecutor):
    def submit(self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        if fn is not worker.preflight:
            return super().submit(fn, *args, **kwargs)
        future: Future[T] = Future()
        timer = threading.Timer(0.05, lambda: future.set_result(fn(*args, **kwargs)))
        timer.start()
        return future


class _InterruptedPreflightExecutor(InlineExecutor):
    def submit(self, fn: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Future[T]:
        signal.raise_signal(signal.SIGINT)
        signal.raise_signal(signal.SIGINT)
        return Future()


@pytest.fixture(autouse=True)
def killed(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Run workers in-process safely: no SIGINT override, no real kill, no poll or backoff wait.

    Returns the pids the runner asked to kill.
    """
    pids: list[int] = []
    monkeypatch.setattr(worker, "_ignore_sigint", lambda: None)
    monkeypatch.setattr(runner, "_kill_process", pids.append)
    monkeypatch.setattr(runner, "POLL_SECONDS", 0.0)
    monkeypatch.setattr(fetch, "BACKOFF_BASE_SECONDS", 0.0)
    return pids


@pytest.fixture
def store(train_store: TrainStoreFactory, phantom_study: PhantomStudyFactory) -> TrainStore:
    return train_store([phantom_study(seed) for seed in range(3)])


@pytest.fixture
def serve(range_server: Callable[[Path], RangeServer]) -> Callable[[TrainStore], RangeServer]:
    def start(train: TrainStore) -> RangeServer:
        return range_server(train.archive_path)

    return start


@pytest.fixture
def server(store: TrainStore, serve: Callable[[TrainStore], RangeServer]) -> RangeServer:
    return serve(store)


def _run(
    store: TrainStore,
    server: RangeServer,
    *,
    factory: runner.ExecutorFactory = InlineExecutor,
    clock: Callable[[], float] | None = None,
    parent_fault: FaultHook | None = None,
    worker_fault: FaultHook | None = None,
    progress: Callable[[ProgressSnapshot], None] | None = None,
    **changes: Any,
) -> RunResult:
    config = RunConfig(
        data_dir=store.data_dir,
        archive_url=SecretStr(server.url),
        subset=Subset.STAGE1,
        workers=2,
        retry_policy=RetryPolicy.TRANSIENT,
        limit=None,
        max_outage_seconds=1800.0,
        min_free_gb=0.0,
        preprocess_spec=SPEC,
    )
    return run_ingestion(
        dataclasses.replace(config, **changes),
        executor_factory=factory,
        clock=FakeClock() if clock is None else clock,
        parent_fault=parent_fault,
        worker_fault=worker_fault,
        progress=progress,
    )


def _layout(store: TrainStore) -> StoreLayout:
    return StoreLayout.at(store.data_dir)


def _volume_files(store: TrainStore) -> dict[str, bytes]:
    root = _layout(store).studies_dir
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.glob("*/volume.zarr/**/*"))
        if path.is_file()
    }


def _manifest(store: TrainStore) -> pd.DataFrame:
    manifest: pd.DataFrame = pq.read_table(_layout(store).manifest_path).to_pandas()
    return manifest


def _stable_manifest(store: TrainStore) -> pd.DataFrame:
    return _manifest(store).drop(columns=UNSTABLE_COLUMNS)


def _row(store: TrainStore, study_id: str) -> dict[str, object]:
    table = pq.read_table(_layout(store).manifest_path)
    rows: list[dict[str, object]] = [
        row for row in table.to_pylist() if row["study_id"] == study_id
    ]
    assert len(rows) == 1
    return rows[0]


def _records(store: TrainStore) -> dict[str, dict[str, object]]:
    return {
        path.stem: json.loads(path.read_text())
        for path in sorted(_layout(store).quarantine_dir.glob("*.json"))
    }


def _write_record(store: TrainStore, study_id: str, content: str) -> Path:
    path = _layout(store).quarantine_dir / f"{study_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def _record_json(reason: QuarantineReason, stage: FailedStage) -> str:
    return json.dumps({"quarantine_reason": str(reason), "failed_stage": str(stage)})


def _kill_at(step: str, occurrence: int = 1) -> FaultHook:
    seen = 0

    def hook(current: str) -> None:
        nonlocal seen
        if current == step:
            seen += 1
            if seen == occurrence:
                raise SimulatedKill(current)

    return hook


def _inject_after(
    monkeypatch: pytest.MonkeyPatch, server: RangeServer, count: int, fault: str, times: int = 1
) -> None:
    """Apply ``fault`` to ``times`` requests that follow the first ``count`` requests."""
    original = server.next_request

    def next_request(range_header: str) -> str | None:
        current = original(range_header)
        if server.request_count == count:
            server.inject(fault, times)
        return current

    monkeypatch.setattr(server, "next_request", next_request)


def _corrupt(server: RangeServer, offset: int) -> None:
    data = bytearray(server.data)
    data[offset] ^= 0xFF
    server.data = bytes(data)


def _data_offset(store: TrainStore, rank: int, position: int) -> int:
    entry = store.entries_of(rank).iloc[position]
    return int(entry["header_offset"]) + 30 + len(str(entry["filename"]).encode())


def _assert_matches_reference(store: TrainStore, server: RangeServer, reference_dir: Path) -> None:
    reference = store.clone(reference_dir)
    assert _run(reference, server).exit_code == 0
    assert _volume_files(store) == _volume_files(reference)
    assert len(_volume_files(store)) == 2 * len(store.keys)
    pd.testing.assert_frame_equal(_stable_manifest(store), _stable_manifest(reference))
    assert list(_layout(store).tmp_dir.iterdir()) == []


def _replace_output(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[PreprocessedVolume], PreprocessedVolume]
) -> None:
    def patched(
        voxels: NDArray[np.int16],
        *,
        row_spacing_mm: float,
        column_spacing_mm: float,
        z_spacing_mm: float,
        spec: PreprocessSpec,
    ) -> PreprocessedVolume:
        output = preprocess_volume(
            voxels,
            row_spacing_mm=row_spacing_mm,
            column_spacing_mm=column_spacing_mm,
            z_spacing_mm=z_spacing_mm,
            spec=spec,
        )
        return change(output)

    monkeypatch.setattr(worker, "preprocess_volume", patched)


# Configuration


def test_default_workers_is_fetch_concurrency_plus_one_capped_at_eight() -> None:
    assert [default_workers(n) for n in (1, 4, 7, 8)] == [2, 5, 8, 8]


@pytest.mark.parametrize(("workers", "limit"), [(0, None), (9, None), (2, -1)])
def test_config_rejects_bad_values(tmp_path: Path, workers: int, limit: int | None) -> None:
    with pytest.raises(ValueError, match=r"workers|limit"):
        RunConfig(
            data_dir=tmp_path,
            archive_url=SecretStr("https://example.invalid/a.zip"),
            subset=Subset.STAGE1,
            workers=workers,
            retry_policy=RetryPolicy.TRANSIENT,
            limit=limit,
            max_outage_seconds=1800.0,
            min_free_gb=20.0,
        )


# A complete run


def test_a_complete_run_publishes_every_study_and_writes_the_manifest(
    store: TrainStore, server: RangeServer
) -> None:
    result = _run(store, server)

    assert result.exit_code == 0
    assert result.state_counts == {
        StudyState.DONE: 3,
        StudyState.QUARANTINED: 0,
        StudyState.PENDING: 0,
    }
    assert result.quarantine_counts == {}
    assert result.fetched_bytes > 0
    layout = _layout(store)
    assert sorted(path.name for path in layout.studies_dir.iterdir()) == ["s0000", "s0001", "s0002"]
    for study in layout.studies_dir.iterdir():
        assert sorted(path.name for path in study.iterdir()) == ["run.json", "volume.zarr"]
    assert list(layout.tmp_dir.iterdir()) == []

    row = _row(store, "s0001")
    assert row["study_key"] == store.keys[1]
    assert row["study_index"] == 1
    assert row["state"] == "done"
    assert (row["group"], row["indeterminate"], row["in_stage1"]) == ("indeterminate", True, True)
    assert row["store_dtype"] == "int16"
    assert row["chunk_slices"] == 8
    assert row["stored_rows"] == row["stored_columns"] == 32
    stored_slices = row["stored_slices"]
    assert isinstance(stored_slices, int)
    assert row["uncompressed_bytes"] == stored_slices * 32 * 32 * 2
    shard = layout.study_dir("s0001") / "volume.zarr" / "c" / "0" / "0" / "0"
    assert row["stored_bytes"] == shard.stat().st_size
    assert row["source_slice_count"] == 8
    assert row["image_orientation"] == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    assert row["patient_position"] is None
    assert row["instance_direction"] == 0
    assert row["inplane_rot180"] is False
    assert row["z_flipped"] is False
    assert row["study_attempts"] == 1
    assert row["crc_verified_entries"] == 8
    assert row["quarantine_reason"] is None


def test_an_idempotent_rerun_fetches_only_the_preflight(
    store: TrainStore, server: RangeServer
) -> None:
    assert _run(store, server).exit_code == 0
    files, manifest, requests = _volume_files(store), _stable_manifest(store), server.request_count

    assert _run(store, server).exit_code == 0
    assert server.request_count == requests + 1
    assert server.range_headers[-1] == "bytes=0-3"
    assert _volume_files(store) == files
    pd.testing.assert_frame_equal(_stable_manifest(store), manifest)


def test_progress_is_reported_at_most_every_30_seconds(
    store: TrainStore, server: RangeServer
) -> None:
    clock = FakeClock(step=10.0)
    snapshots: list[tuple[float, ProgressSnapshot]] = []

    def progress(snapshot: ProgressSnapshot) -> None:
        snapshots.append((clock.now, snapshot))

    assert _run(store, server, clock=clock, progress=progress, workers=1).exit_code == 0
    assert snapshots
    times = [time for time, _ in snapshots]
    assert all(later - earlier >= 30.0 for earlier, later in itertools.pairwise(times))
    last = snapshots[-1][1]
    assert last.done + last.quarantined + last.pending == 3
    assert last.fetched_bytes > 0


def test_limit_caps_the_studies_processed(store: TrainStore, server: RangeServer) -> None:
    result = _run(store, server, limit=1)
    assert result.exit_code == 0
    assert result.state_counts[StudyState.DONE] == 1
    assert result.state_counts[StudyState.PENDING] == 2
    assert _row(store, "s0000")["state"] == "done"


def test_subset_all_covers_every_study_and_marks_stage1(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
) -> None:
    store = train_store([phantom_study(seed) for seed in range(3)], stage1=[1])
    server = serve(store)

    assert _run(store, server, limit=0).state_counts[StudyState.PENDING] == 1
    assert _manifest(store)["study_id"].tolist() == ["s0001"]

    result = _run(store, server, subset=Subset.ALL)
    assert result.state_counts[StudyState.DONE] == 3
    assert _manifest(store)["in_stage1"].tolist() == [False, True, False]


# Kill and resume


@pytest.mark.parametrize("step", WORKER_STEPS)
def test_kill_in_the_worker_then_resume(
    store: TrainStore, server: RangeServer, tmp_path: Path, step: str
) -> None:
    with pytest.raises(SimulatedKill):
        _run(store, server, worker_fault=_kill_at(step))
    assert _run(store, server).exit_code == 0
    _assert_matches_reference(store, server, tmp_path / "reference")


@pytest.mark.parametrize("step", ["renamed", "parent_synced"])
def test_kill_while_publishing_then_resume(
    store: TrainStore, server: RangeServer, tmp_path: Path, step: str
) -> None:
    with pytest.raises(SimulatedKill):
        _run(store, server, parent_fault=_kill_at(step))
    assert _run(store, server).exit_code == 0
    _assert_matches_reference(store, server, tmp_path / "reference")


@pytest.mark.parametrize("step", ["moved_aside", "renamed", "parents_synced", "aside_removed"])
def test_kill_while_replacing_a_redone_study_then_resume(
    store: TrainStore, server: RangeServer, tmp_path: Path, step: str
) -> None:
    assert _run(store, server, preprocess_spec=OLD_SPEC).exit_code == 0
    with pytest.raises(SimulatedKill):
        _run(store, server, parent_fault=_kill_at(step))
    assert _run(store, server).exit_code == 0
    _assert_matches_reference(store, server, tmp_path / "reference")


def test_a_redone_study_replaces_the_old_one(store: TrainStore, server: RangeServer) -> None:
    assert _run(store, server, preprocess_spec=OLD_SPEC).exit_code == 0
    old = _row(store, "s0000")["spec_hash"]

    assert _run(store, server, limit=0).state_counts[StudyState.PENDING] == 3
    assert _run(store, server).state_counts[StudyState.DONE] == 3
    assert _row(store, "s0000")["spec_hash"] != old


def test_incomplete_published_directories_are_redone(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = train_store([phantom_study(seed) for seed in range(4)])
    server = serve(store)
    assert _run(store, server).exit_code == 0
    layout = _layout(store)
    run_records = {
        sid: (layout.study_dir(sid) / "run.json").read_bytes()
        for sid in ("s0000", "s0001", "s0002", "s0003")
    }
    volume = "volume.zarr"
    layout.study_dir("s0000").joinpath(volume, "c", "0", "0", "0").unlink()
    (layout.study_dir("s0001") / volume / "zarr.json").unlink()
    shutil.rmtree(layout.study_dir("s0002") / volume)

    caplog.set_level(logging.WARNING)
    assert _run(store, server).exit_code == 0
    changed = [
        sid
        for sid, content in run_records.items()
        if (layout.study_dir(sid) / "run.json").read_bytes() != content
    ]
    assert changed == ["s0000", "s0001", "s0002"]
    warnings = [
        record.getMessage() for record in caplog.records if "incomplete" in record.getMessage()
    ]
    assert warnings == [
        f"{sid}: incomplete published directory, will redo" for sid in ("s0000", "s0001", "s0002")
    ]
    for key in store.keys:
        assert key not in caplog.text
    _assert_matches_reference(store, server, tmp_path / "reference")


def test_an_incomplete_directory_with_a_record_that_is_not_retried_stays_quarantined(
    store: TrainStore, server: RangeServer
) -> None:
    assert _run(store, server).exit_code == 0
    layout = _layout(store)
    (layout.study_dir("s0001") / "volume.zarr" / "zarr.json").unlink()
    run_record = (layout.study_dir("s0001") / "run.json").read_bytes()
    _write_record(store, "s0001", _record_json(QuarantineReason.DICOM_PARSE, FailedStage.DECODE))

    result = _run(store, server)
    assert result.exit_code == 3
    assert (layout.study_dir("s0001") / "run.json").read_bytes() == run_record
    assert _row(store, "s0001")["state"] == "quarantined"
    assert result.state_counts[StudyState.DONE] == 2


def test_kill_before_a_quarantine_record_is_deleted_then_resume(
    store: TrainStore, server: RangeServer, tmp_path: Path
) -> None:
    original = server.data
    _corrupt(server, _data_offset(store, 1, 2) + 40)
    assert _run(store, server).exit_code == 3
    assert list(_records(store)) == ["s0001"]

    server.data = original
    with pytest.raises(SimulatedKill):
        _run(store, server, parent_fault=_kill_at("quarantine_record_deleting"))
    assert _run(store, server).exit_code == 0
    assert _records(store) == {}
    _assert_matches_reference(store, server, tmp_path / "reference")


@pytest.mark.parametrize("occurrence", [1, 2])
def test_kill_while_writing_the_manifest_then_resume(
    store: TrainStore, server: RangeServer, tmp_path: Path, occurrence: int
) -> None:
    with pytest.raises(SimulatedKill):
        _run(store, server, parent_fault=_kill_at("temp_written", occurrence))
    assert sorted(path.name for path in _layout(store).root.iterdir() if path.is_file()) == [
        "LOCK"
    ] + (["manifest.parquet"] if occurrence == 2 else [])
    assert _run(store, server).exit_code == 0
    _assert_matches_reference(store, server, tmp_path / "reference")


def test_a_real_process_killed_at_the_first_rename_resumes(
    store: TrainStore, server: RangeServer, tmp_path: Path
) -> None:
    params = {"data_dir": str(store.data_dir), "url": server.url, "output_size": 32}
    completed = subprocess.run(
        [sys.executable, str(CHILD_SCRIPT)],
        input=json.dumps(params),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 137, completed.stderr
    assert [path.name for path in _layout(store).studies_dir.iterdir()] == ["s0000"]

    assert _run(store, server).exit_code == 0
    _assert_matches_reference(store, server, tmp_path / "reference")


# Quarantine per reason


def _assert_quarantined(
    store: TrainStore,
    result: RunResult,
    study_id: str,
    reason: QuarantineReason,
    stage: FailedStage,
) -> dict[str, object]:
    assert result.exit_code == 3
    assert result.quarantine_counts[reason] >= 1
    record = _records(store)[study_id]
    assert (record["quarantine_reason"], record["failed_stage"]) == (str(reason), str(stage))
    assert record["study_id"] == study_id
    assert record["run_id"] == _row(store, study_id)["run_id"]
    assert not _layout(store).study_dir(study_id).exists()
    row = _row(store, study_id)
    assert (row["state"], row["quarantine_reason"], row["failed_stage"]) == (
        "quarantined",
        str(reason),
        str(stage),
    )
    assert row["entry_count"] is not None
    assert row["spec_hash"] is None
    return record


@pytest.mark.parametrize(
    ("reason", "build"),
    [
        (QuarantineReason.DICOM_PARSE, lambda make: [b"not a dicom file" * 8, *make(1)[1:]]),
        (
            QuarantineReason.PIXEL_ENCODING,
            lambda make: make(1, transfer_syntax="lossy_placeholder"),
        ),
        (QuarantineReason.SLICE_GEOMETRY, lambda make: make(1)[:1]),
        (
            QuarantineReason.UNSUPPORTED_ORIENTATION,
            lambda make: [_rewrite(s, ImageOrientationPatient=[0, 1, 0, 1, 0, 0]) for s in make(1)],
        ),
        (QuarantineReason.HU_RANGE, lambda make: make(1, slope=1000.0)),
    ],
)
def test_decode_reasons_quarantine(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
    reason: QuarantineReason,
    build: Callable[[PhantomStudyFactory], list[bytes]],
) -> None:
    store = train_store([phantom_study(0), build(phantom_study)])
    result = _run(store, serve(store))
    record = _assert_quarantined(store, result, "s0001", reason, FailedStage.DECODE)
    assert record["study_key"] == store.keys[1]
    assert _row(store, "s0000")["state"] == "done"


def _rewrite(data: bytes, **tags: object) -> bytes:
    """Read a synthetic slice, set tags and save it again."""
    dataset = pydicom.dcmread(io.BytesIO(data))
    for keyword, value in tags.items():
        setattr(dataset, keyword, value)
    buffer = io.BytesIO()
    dataset.save_as(buffer, enforce_file_format=True)
    return buffer.getvalue()


def test_a_rotated_study_is_stored_like_its_standard_twin(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
) -> None:
    """The second study is the first one scanned upside down in-plane, so both store the same
    voxels. It also carries a patient position and falling instance numbers."""
    standard = phantom_study(0)
    rotated = [
        _rewrite(
            data,
            PixelData=pydicom.dcmread(io.BytesIO(data)).pixel_array[::-1, ::-1].tobytes(),
            ImageOrientationPatient=[-1, 0, 0, 0, -1, 0],
            PatientPosition="FFS",
            InstanceNumber=len(standard) - i,
        )
        for i, data in enumerate(standard)
    ]
    store = train_store([standard, rotated])
    assert _run(store, serve(store)).exit_code == 0

    twin, row = _row(store, "s0000"), _row(store, "s0001")
    assert (twin["inplane_rot180"], row["inplane_rot180"]) == (False, True)
    assert row["voxels_sha256"] == twin["voxels_sha256"]
    assert row["image_orientation"] == [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0]
    assert (row["patient_position"], row["instance_direction"]) == ("FFS", -1)
    document = json.loads(
        (_layout(store).study_dir("s0001") / "volume.zarr" / "zarr.json").read_text()
    )
    assert document["attributes"]["inplane_rot180"] is True


def test_a_listed_study_is_stored_with_its_z_axis_reversed(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two identical studies, of which only the second is on the z-flip list."""
    listed = StudyIdList(frozenset({"s0001"}), SPEC.z_flip_list_sha256)
    monkeypatch.setattr(runner, "load_z_flip_list", lambda: listed)
    store = train_store([phantom_study(0), phantom_study(0)])
    assert _run(store, serve(store)).exit_code == 0

    plain, flipped = (
        read_volume(_layout(store).study_dir(study_id)) for study_id in ("s0000", "s0001")
    )
    np.testing.assert_array_equal(flipped.voxels, plain.voxels[::-1])
    assert not np.array_equal(flipped.voxels, plain.voxels)
    assert plain.attributes["z_flipped"] is False
    assert flipped.attributes["z_flipped"] is True
    assert _row(store, "s0000")["z_flipped"] is False
    assert _row(store, "s0001")["z_flipped"] is True


def _break_header(store: TrainStore, server: RangeServer) -> None:
    _corrupt(server, int(store.entries_of(1)["header_offset"].iloc[2]))


def _break_data(store: TrainStore, server: RangeServer) -> None:
    _corrupt(server, _data_offset(store, 1, 2) + 200)


def _break_size(store: TrainStore, server: RangeServer) -> None:
    index = store.index.copy()
    name = store.entries_of(1)["filename"].iloc[2]
    index.loc[index["filename"] == name, "file_size"] += 1
    index.to_parquet(store.index_path, index=False)


def test_non_chest_is_flagged_for_pending_done_and_quarantined_studies(
    store: TrainStore, server: RangeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed = StudyIdList(frozenset({"s0000", "s0001"}), "0" * 64)
    monkeypatch.setattr(runner, "load_non_chest_list", lambda: listed)
    study_ids = ("s0000", "s0001", "s0002")

    _run(store, server, limit=0)
    assert [_row(store, sid)["state"] for sid in study_ids] == ["pending"] * 3
    assert [_row(store, sid)["non_chest"] for sid in study_ids] == [True, True, False]

    _break_header(store, server)
    _run(store, server)
    assert [_row(store, sid)["state"] for sid in study_ids] == ["done", "quarantined", "done"]
    assert [_row(store, sid)["non_chest"] for sid in study_ids] == [True, True, False]


@pytest.mark.parametrize(
    ("reason", "compress_type", "damage"),
    [
        (QuarantineReason.ZIP_LOCAL_HEADER, zipfile.ZIP_DEFLATED, _break_header),
        (QuarantineReason.ZIP_CRC_MISMATCH, zipfile.ZIP_STORED, _break_data),
        (QuarantineReason.ZIP_INFLATE, zipfile.ZIP_DEFLATED, _break_size),
    ],
)
def test_zip_reasons_quarantine(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
    reason: QuarantineReason,
    compress_type: int,
    damage: Callable[[TrainStore, RangeServer], None],
) -> None:
    store = train_store([phantom_study(0), phantom_study(1)], compress_type=compress_type)
    server = serve(store)
    damage(store, server)
    _assert_quarantined(store, _run(store, server), "s0001", reason, FailedStage.UNZIP)


def test_preprocess_error_quarantines(
    store: TrainStore, server: RangeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(voxels: object, **kwargs: object) -> None:
        raise RuntimeError("value from the dataset")

    monkeypatch.setattr(worker, "preprocess_volume", broken)
    result = _run(store, server)
    record = _assert_quarantined(
        store, result, "s0000", QuarantineReason.PREPROCESS_ERROR, FailedStage.PREPROCESS
    )
    assert (record["error_type"], record["error_message"]) == ("RuntimeError", "RuntimeError")
    assert result.quarantine_counts == {QuarantineReason.PREPROCESS_ERROR: 3}


def test_unexpected_error_quarantines(
    store: TrainStore, server: RangeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(entries: object, spec: object) -> None:
        raise KeyError("value from the dataset")

    monkeypatch.setattr(worker, "build_volume", broken)
    record = _assert_quarantined(
        store, _run(store, server), "s0002", QuarantineReason.UNEXPECTED_ERROR, FailedStage.DECODE
    )
    assert record["error_message"] == "KeyError"


def test_fetch_retries_exhausted_requeues_twice_then_quarantines(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = train_store([phantom_study(0)])
    server = serve(store)
    _inject_after(monkeypatch, server, 1, "status:500", 3 * fetch.MAX_ATTEMPTS)
    record = _assert_quarantined(
        store,
        _run(store, server, workers=1),
        "s0000",
        QuarantineReason.FETCH_RETRIES_EXHAUSTED,
        FailedStage.FETCH,
    )
    assert record["study_attempts"] == 3
    assert record["error_type"] == "RetriesExhaustedError"
    assert server.request_count == 1 + 3 * fetch.MAX_ATTEMPTS


def test_an_isolated_range_response_is_written_once_a_later_fetch_succeeds(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = train_store([phantom_study(0), phantom_study(1)])
    server = serve(store)
    _inject_after(monkeypatch, server, 1, "status:403")
    _assert_quarantined(
        store,
        _run(store, server, workers=1),
        "s0000",
        QuarantineReason.RANGE_RESPONSE,
        FailedStage.FETCH,
    )
    assert _row(store, "s0001")["state"] == "done"


def test_a_range_response_without_a_later_fetch_stays_pending(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = train_store([phantom_study(0), phantom_study(1)])
    server = serve(store)
    _inject_after(monkeypatch, server, 2, "status:403")
    with caplog.at_level(logging.INFO, logger="ctpa_triage.ingest.runner"):
        result = _run(store, server, workers=1)

    assert result.exit_code == 0
    assert result.state_counts[StudyState.PENDING] == 1
    assert _records(store) == {}
    assert _row(store, "s0001")["state"] == "pending"
    held = [record for record in caplog.records if "range_response" in record.getMessage()]
    assert len(held) == 1
    assert held[0].levelno == logging.INFO
    assert held[0].getMessage().endswith("they stay pending: s0001")
    assert store.keys[1] not in caplog.text


def test_a_worker_crash_is_retried_once(store: TrainStore, server: RangeServer) -> None:
    crashing = Crashing({"s0001": 1})
    result = _run(store, server, factory=crashing.factory)
    assert result.exit_code == 0
    assert _row(store, "s0001")["study_attempts"] == 2
    assert crashing.created == 3
    assert list(_layout(store).tmp_dir.iterdir()) == []


def test_a_second_worker_crash_quarantines(store: TrainStore, server: RangeServer) -> None:
    result = _run(store, server, factory=Crashing({"s0001": 2}).factory)
    record = _assert_quarantined(
        store, result, "s0001", QuarantineReason.WORKER_CRASH, FailedStage.DECODE
    )
    assert (record["error_type"], record["error_message"], record["study_attempts"]) == (
        "BrokenProcessPool",
        "BrokenProcessPool",
        2,
    )
    assert list(_layout(store).tmp_dir.iterdir()) == []


# Aborts


def test_a_crash_before_the_task_starts_is_attributed_to_fetch(
    store: TrainStore, server: RangeServer
) -> None:
    result = _run(store, server, factory=_CrashBeforeStartExecutor, workers=1)
    assert result.exit_code == 4
    record = _records(store)["s0000"]
    assert (record["quarantine_reason"], record["failed_stage"]) == (
        str(QuarantineReason.WORKER_CRASH),
        str(FailedStage.FETCH),
    )


def test_more_than_three_crashes_abort(store: TrainStore, server: RangeServer) -> None:
    result = _run(store, server, factory=Crashing({"s0000": 2, "s0001": 2}).factory, workers=1)
    assert result.exit_code == 4
    assert list(_records(store)) == ["s0000"]
    assert result.state_counts[StudyState.PENDING] == 2


def test_a_source_that_refuses_every_range_aborts_without_records(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = train_store([phantom_study(seed) for seed in range(4)])
    server = serve(store)
    _inject_after(monkeypatch, server, 1, "status:403", 100)
    result = _run(store, server, workers=1)
    assert result.exit_code == 4
    assert _records(store) == {}
    assert result.state_counts[StudyState.PENDING] == 4


def _outage_store(train_store: TrainStoreFactory, phantom_study: PhantomStudyFactory) -> TrainStore:
    return train_store([phantom_study(seed) for seed in range(5)])


def test_an_outage_pauses_then_a_probe_resumes(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _outage_store(train_store, phantom_study)
    server = serve(store)
    _inject_after(monkeypatch, server, 1, "status:500", 4 * fetch.MAX_ATTEMPTS)
    deferred = Deferred()
    clock = FakeClock(step=30.0)
    result = _run(
        store,
        server,
        factory=deferred.factory,
        clock=clock,
        progress=lambda _: deferred.release(),
        workers=1,
    )
    assert result.exit_code == 0
    assert result.state_counts[StudyState.DONE] == 5
    assert _row(store, "s0003")["study_attempts"] == 2
    assert _row(store, "s0000")["study_attempts"] == 2


def test_failed_probes_pause_again_and_use_no_requeue(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _outage_store(train_store, phantom_study)
    server = serve(store)
    _inject_after(monkeypatch, server, 1, "status:500", 6 * fetch.MAX_ATTEMPTS)
    result = _run(store, server, workers=1)
    assert result.exit_code == 0
    assert _row(store, "s0003")["study_attempts"] == 4


def test_studies_failing_during_an_outage_are_held_and_requeued_first(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _outage_store(train_store, phantom_study)
    server = serve(store)
    _inject_after(monkeypatch, server, 1, "status:500", 6 * fetch.MAX_ATTEMPTS)
    result = _run(store, server, workers=3)
    assert result.exit_code == 0
    attempts = {sid: _row(store, sid)["study_attempts"] for sid in ("s0000", "s0003", "s0004")}
    assert attempts == {"s0000": 3, "s0003": 2, "s0004": 2}


def test_an_outage_longer_than_the_maximum_aborts(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _outage_store(train_store, phantom_study)
    server = serve(store)
    _inject_after(monkeypatch, server, 1, "status:500", 10_000)
    result = _run(store, server, workers=1, max_outage_seconds=200.0)
    assert result.exit_code == 4
    assert _records(store) == {}
    assert result.state_counts[StudyState.PENDING] == 5


def test_a_contract_break_aborts_and_outranks_a_later_interrupt(
    store: TrainStore, server: RangeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    _replace_output(monkeypatch, lambda out: dataclasses.replace(out, spec_hash="0" * 64))
    result = _run(
        store,
        server,
        workers=1,
        clock=FakeClock(step=30.0),
        progress=lambda _: signal.raise_signal(signal.SIGINT),
    )
    assert result.exit_code == 4
    assert _records(store) == {}
    assert list(_layout(store).studies_dir.iterdir()) == []


def test_a_storage_error_in_the_worker_aborts(
    store: TrainStore, server: RangeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(worker, "write_volume", broken)
    assert _run(store, server, workers=1).exit_code == 5


@pytest.mark.parametrize(
    ("error", "code"), [(OSError("disk full"), 5), (StoreError("s0000: already published"), 4)]
)
def test_a_failed_publish_aborts(
    store: TrainStore,
    server: RangeServer,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    code: int,
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(runner, "publish_study", broken)
    result = _run(store, server, workers=1)
    assert result.exit_code == code
    assert result.state_counts[StudyState.PENDING] == 3


def test_a_held_lock_exits_5_without_touching_the_store(
    store: TrainStore, server: RangeServer
) -> None:
    layout = _layout(store)
    layout.create()
    descriptor = os.open(layout.lock_path, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = _run(store, server)
    finally:
        os.close(descriptor)
    assert result.exit_code == 5
    assert sum(result.state_counts.values()) == 0
    assert server.request_count == 0
    assert not layout.manifest_path.exists()


def test_disk_below_the_floor_at_start_exits_5(
    store: TrainStore, server: RangeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "_free_bytes", lambda path: 0)
    result = _run(store, server, min_free_gb=1.0)
    assert result.exit_code == 5
    assert server.request_count == 0
    assert result.state_counts[StudyState.PENDING] == 3


def test_disk_below_the_floor_before_a_submit_exits_5(
    store: TrainStore, server: RangeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    free = iter([10**12, 10**12, 0])
    monkeypatch.setattr(runner, "_free_bytes", lambda path: next(free))
    result = _run(store, server, min_free_gb=1.0, workers=1)
    assert result.exit_code == 5
    assert result.state_counts[StudyState.DONE] == 1


@pytest.mark.parametrize(
    "factory", [_BrokenPreflightExecutor, None], ids=["broken_pool", "bad_magic"]
)
def test_a_failed_preflight_exits_4(
    store: TrainStore, server: RangeServer, factory: runner.ExecutorFactory | None
) -> None:
    if factory is None:
        server.data = b"MZ\x00\x00" + server.data[4:]
    result = _run(store, server, factory=factory or InlineExecutor)
    assert result.exit_code == 4
    assert result.state_counts[StudyState.PENDING] == 3
    assert _layout(store).manifest_path.exists()
    assert list(_layout(store).studies_dir.iterdir()) == []


def test_a_slow_preflight_is_awaited(store: TrainStore, server: RangeServer) -> None:
    assert _run(store, server, factory=_SlowPreflightExecutor).exit_code == 0


# Inputs


def _rewrite_selection(store: TrainStore, change: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
    change(pd.read_parquet(store.selection_path)).to_parquet(store.selection_path, index=False)


def _shift_start(selection: pd.DataFrame) -> pd.DataFrame:
    return selection.assign(start_offset=selection["start_offset"] + 1)


def _unknown_key(selection: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([selection, selection.iloc[:1].assign(study_key="UNKNOWN")])


@pytest.mark.parametrize("change", [_shift_start, _unknown_key], ids=["differs", "absent"])
def test_a_selection_that_disagrees_with_the_spans_exits_1(
    store: TrainStore,
    server: RangeServer,
    caplog: pytest.LogCaptureFixture,
    change: Callable[[pd.DataFrame], pd.DataFrame],
) -> None:
    _rewrite_selection(store, change)
    result = _run(store, server)
    assert result.exit_code == 1
    assert server.request_count == 0
    assert "StudySetMismatchError" not in caplog.text
    assert "computed spans" in caplog.text
    assert store.keys[0] not in caplog.text


def test_a_spec_that_pins_another_z_flip_list_exits_1_before_any_input_or_request(
    store: TrainStore, server: RangeServer, caplog: pytest.LogCaptureFixture
) -> None:
    store.index_path.unlink()
    spec = dataclasses.replace(SPEC, z_flip_list_sha256="0" * 64)
    assert _run(store, server, preprocess_spec=spec).exit_code == 1
    assert server.request_count == 0
    assert "the z-flip list does not match the preprocessing spec" in caplog.text
    assert "input file not found" not in caplog.text


@pytest.mark.parametrize("missing", ["index_path", "labels_path", "selection_path"])
def test_a_missing_input_file_exits_1(
    store: TrainStore, server: RangeServer, caplog: pytest.LogCaptureFixture, missing: str
) -> None:
    path: Path = getattr(store, missing)
    path.unlink()
    assert _run(store, server).exit_code == 1
    assert f"input file not found: {path.name}" in caplog.text


def test_a_study_without_labels_exits_1(store: TrainStore, server: RangeServer) -> None:
    labels = pd.read_csv(store.labels_path)
    labels.loc[labels["StudyInstanceUID"] != store.keys[2]].to_csv(store.labels_path, index=False)
    assert _run(store, server).exit_code == 1


# Resume rules


@pytest.mark.parametrize(
    ("reason", "policy", "retried"),
    [
        (QuarantineReason.ZIP_CRC_MISMATCH, RetryPolicy.TRANSIENT, True),
        (QuarantineReason.DICOM_PARSE, RetryPolicy.TRANSIENT, False),
        (QuarantineReason.DICOM_PARSE, RetryPolicy.ALL, True),
        (QuarantineReason.ZIP_CRC_MISMATCH, RetryPolicy.NONE, False),
    ],
)
def test_quarantined_studies_follow_the_retry_policy(
    store: TrainStore,
    server: RangeServer,
    reason: QuarantineReason,
    policy: RetryPolicy,
    retried: bool,
) -> None:
    record = _write_record(store, "s0001", _record_json(reason, FailedStage.DECODE))
    result = _run(store, server, retry_policy=policy)
    assert result.exit_code == (0 if retried else 3)
    assert record.exists() is not retried
    assert _layout(store).study_dir("s0001").exists() is retried
    assert _row(store, "s0001")["state"] == ("done" if retried else "quarantined")


def test_a_done_study_wins_over_a_record(store: TrainStore, server: RangeServer) -> None:
    assert _run(store, server).exit_code == 0
    requests = server.request_count
    record = _write_record(
        store, "s0000", _record_json(QuarantineReason.DICOM_PARSE, FailedStage.DECODE)
    )
    assert _run(store, server).exit_code == 0
    assert not record.exists()
    assert server.request_count == requests + 1


@pytest.mark.parametrize(
    "content",
    ["{", "[]", json.dumps({"quarantine_reason": "nope", "failed_stage": "fetch"})],
    ids=["truncated", "not_an_object", "bad_reason"],
)
def test_an_unreadable_record_counts_as_pending(
    store: TrainStore, server: RangeServer, content: str
) -> None:
    record = _write_record(store, "s0001", content)
    assert _run(store, server, limit=0).state_counts[StudyState.PENDING] == 3
    assert _run(store, server, retry_policy=RetryPolicy.NONE).exit_code == 0
    assert not record.exists()


def test_a_missing_run_record_leaves_the_run_columns_null(
    store: TrainStore, server: RangeServer
) -> None:
    assert _run(store, server).exit_code == 0
    layout = _layout(store)
    (layout.study_dir("s0000") / "run.json").unlink()
    run_json = layout.study_dir("s0001") / "run.json"
    content = json.loads(run_json.read_text())
    del content["completed_at"]
    run_json.write_text(json.dumps(content))

    assert _run(store, server).exit_code == 0
    manifest = _manifest(store).set_index("study_id")
    assert manifest.loc["s0000", "state"] == "done"
    assert manifest["fetch_seconds"].isna().tolist() == [True, False, False]
    assert manifest["spec_hash"].notna().all()
    assert manifest["completed_at"].isna().tolist() == [True, True, False]
    assert manifest["run_id"].isna().tolist() == [True, False, False]


# Signals


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_a_first_signal_drains_publishes_and_exits_130(
    store: TrainStore, server: RangeServer, signum: signal.Signals
) -> None:
    before = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
    raised = False

    def interrupt(step: str) -> None:
        nonlocal raised
        if step == "staging_synced" and not raised:
            raised = True
            signal.raise_signal(signum)

    result = _run(store, server, worker_fault=interrupt)
    assert result.exit_code == 130
    assert result.state_counts[StudyState.DONE] == 1
    assert result.state_counts[StudyState.PENDING] == 2
    assert _row(store, "s0000")["state"] == "done"
    assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == before


def test_a_second_sigint_kills_the_workers(
    store: TrainStore, server: RangeServer, killed: list[int]
) -> None:
    deferred = Deferred()
    result = _run(
        store,
        server,
        factory=deferred.factory,
        clock=FakeClock(step=30.0),
        progress=lambda _: signal.raise_signal(signal.SIGINT),
    )
    assert result.exit_code == 130
    assert killed == [os.getpid(), os.getpid()]
    assert len(deferred.tasks) == 2
    assert result.state_counts[StudyState.PENDING] == 3
    assert _layout(store).manifest_path.exists()


def test_a_second_sigint_during_the_preflight_kills_the_workers(
    store: TrainStore, server: RangeServer, killed: list[int]
) -> None:
    result = _run(store, server, factory=_InterruptedPreflightExecutor)
    assert result.exit_code == 130
    assert len(killed) == 2
    assert server.request_count == 0


def test_kill_process_sends_sigkill_and_skips_gone_or_unstarted_processes() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    REAL_KILL_PROCESS(child.pid)
    assert child.wait(timeout=10) == -signal.SIGKILL
    REAL_KILL_PROCESS(child.pid)
    REAL_KILL_PROCESS(0)


# Process executors


def test_spawn_executor_factory_runs_tasks_in_a_spawned_worker() -> None:
    slot = SlotState.create()
    executor = spawn_executor_factory(worker.initialize, ("http://127.0.0.1:9/a.zip", None, slot))
    try:
        pid = executor.submit(os.getpid).result(timeout=120)
    finally:
        executor.shutdown()
    assert pid != os.getpid()
    assert slot.pid.value == pid


# Log hygiene


def test_logs_carry_neither_the_url_nor_a_study_key(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = train_store(
        [phantom_study(0), phantom_study(1), [b"not a dicom file" * 8, *phantom_study(2)[1:]]]
    )
    server = serve(store)
    _inject_after(monkeypatch, server, 1, "status:403")

    def leaky(voxels: object, **kwargs: object) -> None:
        raise ValueError(f"{server.url} {store.keys[1]}")

    monkeypatch.setattr(worker, "preprocess_volume", leaky)
    caplog.set_level(logging.DEBUG)
    result = _run(store, server, workers=1)

    assert result.exit_code == 3
    assert result.quarantine_counts == {
        QuarantineReason.RANGE_RESPONSE: 1,
        QuarantineReason.PREPROCESS_ERROR: 1,
        QuarantineReason.DICOM_PARSE: 1,
    }
    assert "s0001" in caplog.text
    assert "127.0.0.1" not in caplog.text
    for key in store.keys:
        assert key not in caplog.text


def test_study_ids_extend_stage1_without_duplicates(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    serve: Callable[[TrainStore], RangeServer],
) -> None:
    store = train_store([phantom_study(seed) for seed in range(3)], stage1=[1])

    result = _run(store, serve(store), study_ids=frozenset({"s0000", "s0001"}))

    assert result.exit_code == 0
    manifest = _manifest(store)
    assert manifest["study_id"].tolist() == ["s0000", "s0001"]
    assert manifest["state"].tolist() == ["done", "done"]
    assert manifest["in_stage1"].tolist() == [False, True]


def test_unknown_study_ids_exit_1_before_any_request_or_manifest_write(
    store: TrainStore, server: RangeServer, caplog: pytest.LogCaptureFixture
) -> None:
    _run(store, server, limit=0)
    manifest, requests = _layout(store).manifest_path.read_bytes(), server.request_count

    result = _run(store, server, study_ids=frozenset({"s9999", "s0000", "s0003"}))

    assert result.exit_code == 1
    assert "unknown study ids: s0003, s9999" in caplog.text
    assert server.request_count == requests
    assert _layout(store).manifest_path.read_bytes() == manifest


def test_study_ids_with_the_full_subset_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="study_ids"):
        RunConfig(
            data_dir=tmp_path,
            archive_url=SecretStr("http://example.invalid/archive.zip"),
            subset=Subset.ALL,
            workers=1,
            retry_policy=RetryPolicy.TRANSIENT,
            limit=None,
            max_outage_seconds=1800.0,
            min_free_gb=0.0,
            study_ids=frozenset({"s0000"}),
        )
