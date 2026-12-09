from __future__ import annotations

import dataclasses
import importlib
import json
import logging
import os
import queue
import signal
import threading
from collections.abc import Callable, Iterable
from logging.handlers import QueueHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from numpy.typing import NDArray

from ctpa_triage.ingest import worker
from ctpa_triage.ingest.errors import CrcMismatchError
from ctpa_triage.ingest.fetch import FetchedEntry
from ctpa_triage.ingest.index import INDEX_COLUMNS, compute_study_spans
from ctpa_triage.ingest.outcome import FailedStage, OutcomeKind, QuarantineReason
from ctpa_triage.ingest.volume import HuVolume, build_volume
from ctpa_triage.ingest.worker import (
    PreflightResult,
    SlotState,
    StudyFailure,
    StudySuccess,
    StudyTask,
    describe_error,
    peak_rss_bytes,
    process_study,
)
from ctpa_triage.preprocessing.spec import PreprocessSpec, spec_hash
from ctpa_triage.preprocessing.transform import PreprocessedVolume, preprocess_volume
from ctpa_triage.store.spec import INT16_SPEC, StoreSpec
from ctpa_triage.store.volume_store import (
    RESERVED_ATTRIBUTES,
    FaultHook,
    read_volume,
    write_volume,
)

if TYPE_CHECKING:
    from conftest import PhantomStudyFactory, RangeServer, TrainStore, TrainStoreFactory

SPEC = PreprocessSpec(output_size=32)
USE_THREADS = "use_threads"
WORKER_STEPS = ["metadata_written", "shard_written", "synced", "run_json_written", "staging_synced"]
ATTRIBUTE_KEYS = {
    "study_key",
    "study_id",
    "spec_hash",
    "mask_status",
    "is_fallback",
    "crop_z_start",
    "crop_z_stop",
    "crop_y_start",
    "crop_x_start",
    "crop_side_px",
    "output_row_spacing_mm",
    "output_column_spacing_mm",
    "output_z_spacing_mm",
    "lung_volume_ml",
    "lung_width_mm",
    "lung_extent_z_mm",
    "source_slice_count",
    "source_rows",
    "source_columns",
    "source_row_spacing_mm",
    "source_column_spacing_mm",
    "slice_thickness_mm",
    "z_spacing_median_mm",
    "z_spacing_min_mm",
    "z_spacing_max_mm",
    "kvp",
    "convolution_kernel",
    "bits_stored",
    "pixel_representation",
    "transfer_syntax_uid",
    "transfer_syntax_name",
    "image_orientation",
    "patient_position",
    "instance_direction",
    "inplane_rot180",
    "z_flipped",
    "entry_count",
    "compressed_bytes",
}
RUN_KEYS = {
    "fetched_bytes",
    "crc_verified_entries",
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
}


class SimulatedKill(BaseException):
    """Stands in for process death at a fault step; no ``except Exception`` catches it."""


@pytest.fixture
def store(train_store: TrainStoreFactory, phantom_study: PhantomStudyFactory) -> TrainStore:
    return train_store([phantom_study(0), [b"not a dicom file" * 8, *phantom_study(1)[1:]]])


@pytest.fixture
def server(store: TrainStore, range_server: Callable[[Path], RangeServer]) -> RangeServer:
    served = range_server(store.archive_path)
    worker.initialize(served.url, None, SlotState.create())
    return served


def _task(store: TrainStore, tmp_path: Path, rank: int = 0, attempt: int = 1) -> StudyTask:
    spans = compute_study_spans(store.index)
    span = spans.loc[spans["study_key"] == store.keys[rank]].iloc[0]
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    return StudyTask(
        study_id=f"s{rank:04d}",
        study_key=store.keys[rank],
        study_index=rank,
        attempt=attempt,
        run_id="run1",
        staging_dir=tmp_dir / f"s{rank:04d}.run1",
        start_offset=int(span["start_offset"]),
        end_offset=int(span["end_offset"]),
        end_is_upper_bound=bool(span["end_is_upper_bound"]),
        compressed_bytes=int(span["compressed_bytes"]),
        entry_count=int(span["entry_count"]),
        entries=store.entries_of(rank).loc[:, INDEX_COLUMNS],
        preprocess_spec=SPEC,
        store_spec=INT16_SPEC,
        z_flip=False,
    )


def _failure(result: object) -> StudyFailure:
    assert isinstance(result, StudyFailure)
    return result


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


# Initialization and slot state


def test_process_study_requires_initialize(store: TrainStore, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="not initialized"):
        process_study(_task(store, tmp_path))


def test_initialize_prepares_the_process() -> None:
    slot = SlotState.create()
    log_queue: queue.Queue[logging.LogRecord] = queue.Queue()
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    try:
        worker.initialize("http://127.0.0.1:9/archive.zip", log_queue, slot)
        first = worker._CLIENT
        worker.initialize("http://127.0.0.1:9/archive.zip", None, slot)
        added = [handler for handler in root.handlers if handler not in handlers]
        assert len(added) == 1
        assert isinstance(added[0], QueueHandler)
        assert root.level == logging.INFO
        assert first is not None
        assert first.is_closed
        assert worker._CLIENT is not None
        assert not worker._CLIENT.is_closed
    finally:
        root.handlers[:] = handlers
        root.setLevel(level)
    assert slot.pid.value > 0
    assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    for name in worker.QUIET_LOGGERS:
        assert logging.getLogger(name).level == logging.WARNING
    assert getattr(importlib.import_module("numcodecs.blosc"), USE_THREADS) is False


class _ExitCalledError(Exception):
    """Raised by a stand-in for ``os._exit``."""


def test_the_watchdog_exits_once_the_parent_sentinel_is_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codes: list[int] = []

    def fake_exit(code: int) -> None:
        codes.append(code)
        raise _ExitCalledError

    monkeypatch.setattr(os, "_exit", fake_exit)
    read_end, write_end = os.pipe()
    try:
        os.close(write_end)
        with pytest.raises(_ExitCalledError):
            worker._watch_parent(read_end)
    finally:
        os.close(read_end)
    assert codes == [worker.ORPHANED_EXIT_CODE]


def test_initialize_watches_the_parent_only_in_a_child_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    watched: list[int] = []
    done = threading.Event()

    def record(sentinel: int) -> None:
        watched.append(sentinel)
        done.set()

    class Parent:
        sentinel = 99

    monkeypatch.setattr(worker, "_watch_parent", record)
    worker.initialize("http://127.0.0.1:9/archive.zip", None, SlotState.create())
    assert watched == []
    monkeypatch.setattr(worker, "parent_process", lambda: Parent())
    worker.initialize("http://127.0.0.1:9/archive.zip", None, SlotState.create())
    assert done.wait(timeout=10)
    assert watched == [99]


def test_slot_state_round_trips_every_stage() -> None:
    slot = SlotState.create()
    assert slot.current_stage() is FailedStage.FETCH
    for stage in FailedStage:
        slot.set_stage(stage)
        assert slot.current_stage() is stage


@pytest.mark.parametrize(("platform", "expected"), [("darwin", 2048), ("linux", 2048 * 1024)])
def test_peak_rss_bytes_normalises_units(platform: str, expected: int) -> None:
    assert peak_rss_bytes(2048, platform) == expected


# Preflight


def test_preflight_accepts_a_zip(server: RangeServer) -> None:
    assert worker.preflight() == PreflightResult(ok=True, error_type=None)
    assert server.range_headers == ["bytes=0-3"]


def test_preflight_rejects_other_bytes(server: RangeServer) -> None:
    server.data = b"MZ\x00\x00" + server.data[4:]
    assert worker.preflight() == PreflightResult(ok=False, error_type=None)


def test_preflight_reports_a_failed_request(server: RangeServer) -> None:
    server.inject("status:403")
    assert worker.preflight() == PreflightResult(ok=False, error_type="RangeResponseError")


# Success


def test_success_stages_volume_and_run_record(
    store: TrainStore, server: RangeServer, tmp_path: Path
) -> None:
    task = _task(store, tmp_path, attempt=2)
    result = process_study(task)

    assert isinstance(result, StudySuccess)
    assert set(result.attributes) == ATTRIBUTE_KEYS
    assert result.attributes["study_key"] == store.keys[0]
    assert result.attributes["spec_hash"] == spec_hash(SPEC)
    assert result.attributes["transfer_syntax_name"] == "Explicit VR Little Endian"
    assert result.attributes["image_orientation"] == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    assert result.attributes["patient_position"] is None
    assert result.attributes["instance_direction"] == 0
    assert result.attributes["inplane_rot180"] is False
    assert result.attributes["z_flipped"] is False
    assert type(result.attributes["mask_status"]) is str
    assert result.attributes["output_z_spacing_mm"] == result.attributes["z_spacing_median_mm"]
    assert result.attributes["entry_count"] == 8
    stored = read_volume(task.staging_dir)
    assert {key: stored.attributes[key] for key in ATTRIBUTE_KEYS} == result.attributes
    assert set(stored.attributes) == ATTRIBUTE_KEYS | RESERVED_ATTRIBUTES
    assert stored.voxels.shape[1:] == (32, 32)

    record = json.loads((task.staging_dir / "run.json").read_text())
    assert set(record) == RUN_KEYS
    assert record == result.run_record
    assert record["crc_verified_entries"] == 8
    assert record["fetched_bytes"] == result.fetched_bytes == task.end_offset - task.start_offset
    assert record["study_attempts"] == 2
    assert record["run_id"] == "run1"
    assert record["completed_at"].endswith("+00:00")
    assert record["worker_peak_rss_bytes"] > 0
    assert all(record[f"{name}_seconds"] >= 0 for name in ("fetch", "unzip", "decode", "store"))
    assert sorted(path.name for path in task.staging_dir.iterdir()) == ["run.json", "volume.zarr"]
    assert worker._SLOT is not None
    assert worker._SLOT.current_stage() is FailedStage.STORE


def test_worker_fault_sees_every_step_in_order(
    store: TrainStore, server: RangeServer, tmp_path: Path
) -> None:
    steps: list[str] = []
    assert isinstance(process_study(_task(store, tmp_path), steps.append), StudySuccess)
    assert steps == WORKER_STEPS


@pytest.mark.parametrize("step", WORKER_STEPS)
def test_a_kill_at_any_step_is_not_swallowed(
    store: TrainStore, server: RangeServer, tmp_path: Path, step: str
) -> None:
    def kill(current: str) -> None:
        if current == step:
            raise SimulatedKill(current)

    with pytest.raises(SimulatedKill):
        process_study(_task(store, tmp_path), kill)


# Failures and their stages


def test_fetch_failure(store: TrainStore, server: RangeServer, tmp_path: Path) -> None:
    server.inject("status:403")
    failure = _failure(process_study(_task(store, tmp_path)))
    assert failure.outcome.reason is QuarantineReason.RANGE_RESPONSE
    assert failure.outcome.stage is FailedStage.FETCH
    assert failure.error_type == "RangeResponseError"
    assert failure.error_message == "range request got HTTP 403 instead of 206"
    assert failure.fetched_bytes == 0


def test_unzip_failure(store: TrainStore, server: RangeServer, tmp_path: Path) -> None:
    offset = int(store.entries_of(0)["header_offset"].iloc[3])
    data = bytearray(server.data)
    data[offset] ^= 0xFF
    server.data = bytes(data)
    failure = _failure(process_study(_task(store, tmp_path)))
    assert failure.outcome.reason is QuarantineReason.ZIP_LOCAL_HEADER
    assert failure.outcome.stage is FailedStage.UNZIP
    assert failure.error_message == "entry 3: wrong local header signature"
    assert failure.fetched_bytes > 0


def test_decode_failure(store: TrainStore, server: RangeServer, tmp_path: Path) -> None:
    failure = _failure(process_study(_task(store, tmp_path, rank=1)))
    assert failure.outcome.reason is QuarantineReason.DICOM_PARSE
    assert failure.outcome.stage is FailedStage.DECODE


def test_unexpected_error_reports_the_class_name_only(
    store: TrainStore, server: RangeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(entries: object, spec: object) -> None:
        raise KeyError(store.keys[0])

    monkeypatch.setattr(worker, "build_volume", broken)
    failure = _failure(process_study(_task(store, tmp_path)))
    assert failure.outcome.reason is QuarantineReason.UNEXPECTED_ERROR
    assert failure.outcome.stage is FailedStage.DECODE
    assert (failure.error_type, failure.error_message) == ("KeyError", "KeyError")


def test_position_and_direction_reach_the_attributes(
    store: TrainStore, server: RangeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def with_position(entries: Iterable[FetchedEntry], spec: PreprocessSpec) -> HuVolume:
        volume = build_volume(entries, spec)
        geometry = dataclasses.replace(
            volume.geometry, patient_position="FFS", instance_direction=-1
        )
        return HuVolume(voxels=volume.voxels, geometry=geometry)

    monkeypatch.setattr(worker, "build_volume", with_position)
    task = _task(store, tmp_path)
    result = process_study(task)

    assert isinstance(result, StudySuccess)
    assert result.attributes["patient_position"] == "FFS"
    assert result.attributes["instance_direction"] == -1
    stored = read_volume(task.staging_dir)
    assert stored.attributes["patient_position"] == "FFS"
    assert stored.attributes["instance_direction"] == -1


def test_the_task_spec_reaches_build_volume(
    store: TrainStore, server: RangeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[PreprocessSpec] = []

    def recording(entries: Iterable[FetchedEntry], spec: PreprocessSpec) -> HuVolume:
        seen.append(spec)
        return build_volume(entries, spec)

    monkeypatch.setattr(worker, "build_volume", recording)
    assert isinstance(process_study(_task(store, tmp_path)), StudySuccess)
    assert seen == [SPEC]


def test_a_z_flip_reverses_the_stored_slices_and_keeps_the_source_attributes(
    store: TrainStore, server: RangeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[NDArray[np.int16]] = []

    def recording(
        staging_dir: Path,
        voxels: NDArray[np.int16],
        spec: StoreSpec,
        attributes: dict[str, Any],
        *,
        fault: FaultHook | None,
    ) -> None:
        written.append(voxels)
        write_volume(staging_dir, voxels, spec, attributes, fault=fault)

    monkeypatch.setattr(worker, "write_volume", recording)
    task = _task(store, tmp_path)
    flipped_task = dataclasses.replace(
        task, z_flip=True, staging_dir=task.staging_dir.with_name("s0000.run2")
    )
    plain, flipped = process_study(task), process_study(flipped_task)

    assert isinstance(plain, StudySuccess)
    assert isinstance(flipped, StudySuccess)
    assert written[1].flags.c_contiguous
    assert not written[1].flags.writeable
    stored = read_volume(flipped_task.staging_dir).voxels
    np.testing.assert_array_equal(stored, read_volume(task.staging_dir).voxels[::-1])
    assert not np.array_equal(stored, stored[::-1])
    assert flipped.attributes == {**plain.attributes, "z_flipped": True}


def test_preprocess_failure(
    store: TrainStore, server: RangeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(voxels: object, **kwargs: object) -> None:
        raise RuntimeError("value 1234 from the dataset")

    monkeypatch.setattr(worker, "preprocess_volume", broken)
    failure = _failure(process_study(_task(store, tmp_path)))
    assert failure.outcome.reason is QuarantineReason.PREPROCESS_ERROR
    assert failure.outcome.stage is FailedStage.PREPROCESS
    assert failure.error_message == "RuntimeError"


def test_store_os_error_aborts_for_storage(
    store: TrainStore, server: RangeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(worker, "write_volume", broken)
    failure = _failure(process_study(_task(store, tmp_path)))
    assert failure.outcome.kind is OutcomeKind.ABORT_STORAGE
    assert failure.outcome.stage is FailedStage.STORE


@pytest.mark.parametrize(
    "change",
    [
        lambda out: dataclasses.replace(out, voxels=out.voxels[:, :16]),
        lambda out: dataclasses.replace(out, voxels=out.voxels.astype(np.int32)),
        lambda out: dataclasses.replace(out, spec_hash="0" * 64),
    ],
    ids=["shape", "dtype", "spec_hash"],
)
def test_contract_breaks_abort(
    store: TrainStore,
    server: RangeServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[PreprocessedVolume], PreprocessedVolume],
) -> None:
    _replace_output(monkeypatch, change)
    task = _task(store, tmp_path)
    failure = _failure(process_study(task))
    assert failure.outcome.kind is OutcomeKind.ABORT_CONTRACT
    assert failure.outcome.stage is FailedStage.STORE
    assert failure.error_type == "ContractViolationError"
    assert not task.staging_dir.exists()


def test_a_value_error_from_write_volume_is_a_contract_break(
    store: TrainStore, server: RangeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def rejecting(*args: object, **kwargs: object) -> None:
        raise ValueError("voxels must not be empty")

    monkeypatch.setattr(worker, "write_volume", rejecting)
    failure = _failure(process_study(_task(store, tmp_path)))
    assert failure.outcome.kind is OutcomeKind.ABORT_CONTRACT
    assert failure.error_message == "the store rejected the output (ValueError)"


# Error descriptions


def test_describe_error_keeps_ingest_messages() -> None:
    assert describe_error(CrcMismatchError("entry 2: CRC32 mismatch")) == (
        "CrcMismatchError: entry 2: CRC32 mismatch"
    )


def test_describe_error_lists_frames_without_message_or_path() -> None:
    def failing() -> None:
        raise ValueError("secret dataset value")

    try:
        failing()
    except ValueError as error:
        text = describe_error(error)
    assert text.startswith("ValueError at test_worker.py:")
    assert "in failing" in text
    assert "secret" not in text
    assert "/" not in text
    assert describe_error(ValueError("secret")) == "ValueError"
