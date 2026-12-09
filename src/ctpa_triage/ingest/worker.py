"""The per-study ingestion pipeline, run in one worker process per slot (ADR 0003, decision 7).

A worker fetches one study's span, unzips and decodes it, preprocesses the volume, checks the
store contract and writes ``volume.zarr`` and ``run.json`` into the study's staging directory
under ``tmp/``. It never renames anything: publishing is the parent's job (decision 2).

The archive URL reaches a worker only through ``initialize``, never through a task, a result, an
exception or a log record. Every failure is classified with ``classify`` and returned as a
picklable ``StudyFailure``; no exception object or traceback crosses the process boundary.

``process_study`` takes an optional fault hook. Besides the steps of ``write_volume``
(``metadata_written``, ``shard_written``, ``synced``) it is called with ``run_json_written`` once
``run.json`` is flushed and with ``staging_synced`` once the staging directory and ``tmp/`` are
flushed. A hook cannot be pickled into a worker process, so a non-None hook requires an executor
that runs tasks in the calling process.
"""

import ctypes
import dataclasses
import json
import logging
import os
import resource
import signal
import sys
import threading
import time
import traceback
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from logging.handlers import QueueHandler
from multiprocessing import get_context, parent_process
from multiprocessing.connection import wait as wait_for_ready
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np
import pandas as pd
import zarr
from numpy.typing import NDArray
from pydantic import JsonValue
from pydicom.uid import UID

from ctpa_triage import __version__
from ctpa_triage.ingest.errors import ContractViolationError, IngestError
from ctpa_triage.ingest.fetch import FetchedEntry, build_client, fetch_span, iter_entries
from ctpa_triage.ingest.outcome import FailedStage, Outcome, classify
from ctpa_triage.ingest.volume import StudyGeometry, build_volume
from ctpa_triage.preprocessing.masks import MaskStatus
from ctpa_triage.preprocessing.spec import PreprocessSpec, spec_hash
from ctpa_triage.preprocessing.transform import PreprocessedVolume, preprocess_volume
from ctpa_triage.store.spec import StoreSpec
from ctpa_triage.store.volume_store import FaultHook, configure_blosc, write_volume

logger = logging.getLogger(__name__)

STAGES: tuple[FailedStage, ...] = tuple(FailedStage)
ZIP_MAGIC = b"PK\x03\x04"
RUN_RECORD_FILENAME = "run.json"
QUIET_LOGGERS = ("httpx", "httpcore")
ORPHANED_EXIT_CODE = 1


class LogQueue(Protocol):
    """The part of a queue that ``logging.handlers.QueueHandler`` uses."""

    def get(self) -> logging.LogRecord: ...

    def put_nowait(self, item: logging.LogRecord, /) -> None: ...


@dataclass(frozen=True)
class SlotState:
    """Values shared between the parent and the worker process of one executor slot.

    ``pid`` is the worker's process id, written by ``initialize``. ``stage`` is the index in
    ``STAGES`` of the stage the worker is in, updated on every stage change, so the parent can
    attribute a crash. It starts at the fetch stage.
    """

    pid: "Synchronized[int]"
    stage: "Synchronized[int]"

    @classmethod
    def create(cls) -> "SlotState":
        """Return a new slot state backed by spawn-context shared values."""
        context = get_context("spawn")
        return cls(
            pid=context.Value(ctypes.c_int64, 0),
            stage=context.Value(ctypes.c_int8, STAGES.index(FailedStage.FETCH)),
        )

    def set_stage(self, stage: FailedStage) -> None:
        """Record the stage the worker is entering."""
        self.stage.value = STAGES.index(stage)

    def current_stage(self) -> FailedStage:
        """Return the stage the worker last entered."""
        return STAGES[self.stage.value]


@dataclass(frozen=True, eq=False)
class StudyTask:
    """Everything a worker needs to ingest one study, apart from the archive URL.

    ``entries`` holds this study's index rows only (``INDEX_COLUMNS``, reset index), in archive
    order. ``staging_dir`` is ``tmp/<study_id>.<run_id>``, which the worker creates.
    ``z_flip`` reverses the z axis of the preprocessed volume.
    """

    study_id: str
    study_key: str
    study_index: int
    attempt: int
    run_id: str
    staging_dir: Path
    start_offset: int
    end_offset: int
    end_is_upper_bound: bool
    compressed_bytes: int
    entry_count: int
    entries: pd.DataFrame = field(repr=False)
    preprocess_spec: PreprocessSpec
    store_spec: StoreSpec
    z_flip: bool


@dataclass(frozen=True)
class StudySuccess:
    """A study staged completely: its array attributes and its ``run.json`` content."""

    study_id: str
    attributes: dict[str, JsonValue]
    run_record: dict[str, JsonValue]
    fetched_bytes: int


@dataclass(frozen=True)
class StudyFailure:
    """A classified failure. ``error_message`` is the class name unless the error is an
    ``IngestError``, whose messages exclude identifiers."""

    study_id: str
    outcome: Outcome
    error_type: str
    error_message: str
    fetched_bytes: int


StudyResult = StudySuccess | StudyFailure


@dataclass(frozen=True)
class PreflightResult:
    """Whether the archive answered a range request for its first bytes with a zip header."""

    ok: bool
    error_type: str | None


_CLIENT: httpx.Client | None = None
_URL: str | None = None
_SLOT: SlotState | None = None


def initialize(url: str, log_queue: LogQueue | None, slot_state: SlotState) -> None:
    """Prepare a worker process: the executor initializer of every slot.

    Disables blosc threads, ignores SIGINT (Ctrl-C reaches the whole process group and only the
    parent decides what to do), in a child process starts a daemon thread that exits the process
    once its parent has died, creates the process's one HTTP client, records the process id in
    ``slot_state`` and, when ``log_queue`` is given, routes logging through a ``QueueHandler``.
    The ``httpx`` and ``httpcore`` loggers are set to WARNING, because at INFO httpx logs the full
    request URL.
    """
    global _CLIENT, _URL, _SLOT
    configure_blosc()
    _ignore_sigint()
    parent = parent_process()
    if parent is not None:
        threading.Thread(
            target=_watch_parent, args=(parent.sentinel,), name="parent-watch", daemon=True
        ).start()
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    if log_queue is not None:
        root = logging.getLogger()
        root.addHandler(QueueHandler(log_queue))
        root.setLevel(logging.INFO)
    if _CLIENT is not None:
        _CLIENT.close()
    _CLIENT = build_client()
    _URL = url
    _SLOT = slot_state
    slot_state.pid.value = os.getpid()


def _ignore_sigint() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _watch_parent(sentinel: int) -> None:
    """Exit this process as soon as the parent's sentinel becomes ready, that is when it dies.

    A worker blocks on its executor's call queue, whose pipe it holds both ends of, so it never
    sees the parent die. After a ``kill -9`` of the runner it would otherwise live on with its
    memory. The sentinel is valid even when the parent died before this process started.
    """
    wait_for_ready([sentinel])
    os._exit(ORPHANED_EXIT_CODE)


def _initialized() -> tuple[httpx.Client, str, SlotState]:
    if _CLIENT is None or _URL is None or _SLOT is None:
        raise RuntimeError("the worker is not initialized; call initialize() first")
    return _CLIENT, _URL, _SLOT


def preflight() -> PreflightResult:
    """Fetch the first four bytes of the archive and check that they start a zip entry."""
    client, url, _ = _initialized()
    try:
        head = fetch_span(client, url, 0, len(ZIP_MAGIC), False)
    except Exception as error:
        logger.warning("preflight request failed: %s", describe_error(error))
        return PreflightResult(ok=False, error_type=type(error).__name__)
    if bytes(head) != ZIP_MAGIC:
        logger.warning("preflight: the archive does not start with a zip local header")
        return PreflightResult(ok=False, error_type=None)
    return PreflightResult(ok=True, error_type=None)


def describe_error(error: BaseException) -> str:
    """Describe an error for a log line without leaking identifiers.

    An ``IngestError`` is described by its class name and message, whose contract excludes
    identifiers. Any other error is described by its class name and, per traceback frame, the
    file name (not its path), line and function, never by its message.
    """
    name = type(error).__name__
    if isinstance(error, IngestError):
        return f"{name}: {error}"
    frames = traceback.extract_tb(error.__traceback__)
    where = "; ".join(
        f"{Path(frame.filename).name}:{frame.lineno} in {frame.name}" for frame in frames
    )
    return f"{name} at {where}" if where else name


def peak_rss_bytes(maxrss: int, platform: str) -> int:
    """Convert ``ru_maxrss`` to bytes: macOS reports bytes, Linux kibibytes."""
    return maxrss if platform == "darwin" else maxrss * 1024


def fsync_path(path: Path) -> None:
    """Flush one file or directory with ``os.fsync``. ``F_FULLFSYNC`` is deliberately not used."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@dataclass
class _Tracker:
    """The current stage and the counters that are kept while entries are parsed."""

    slot: SlotState
    stage: FailedStage = FailedStage.FETCH
    unzip_seconds: float = 0.0
    crc_verified_entries: int = 0

    def enter(self, stage: FailedStage) -> None:
        self.stage = stage
        self.slot.set_stage(stage)


def _tracked(entries: Iterator[FetchedEntry], tracker: _Tracker) -> Iterator[FetchedEntry]:
    """Yield ``entries``, attributing time and errors inside each advance to the unzip stage."""
    while True:
        tracker.enter(FailedStage.UNZIP)
        started = time.perf_counter()
        try:
            entry = next(entries)
        except StopIteration:
            tracker.unzip_seconds += time.perf_counter() - started
            tracker.enter(FailedStage.DECODE)
            return
        tracker.unzip_seconds += time.perf_counter() - started
        tracker.crc_verified_entries += 1
        tracker.enter(FailedStage.DECODE)
        yield entry


def process_study(task: StudyTask, worker_fault: FaultHook | None = None) -> StudyResult:
    """Ingest one study into its staging directory and return a picklable result.

    The steps are fetch, unzip, decode, preprocess, the contract check, ``write_volume`` and
    ``run.json``. Every exception is classified at the stage it occurred and returned as a
    ``StudyFailure``. A non-None ``worker_fault`` requires an in-process executor.

    Raises:
        RuntimeError: ``initialize`` has not run in this process.
    """
    client, url, slot = _initialized()
    tracker = _Tracker(slot)
    tracker.enter(FailedStage.FETCH)
    started = time.perf_counter()
    fetched_bytes = 0
    try:
        span = fetch_span(client, url, task.start_offset, task.end_offset, task.end_is_upper_bound)
        fetched_bytes = len(span)
        fetched = time.perf_counter()
        tracker.enter(FailedStage.DECODE)
        hu = build_volume(
            _tracked(iter_entries(span, task.start_offset, task.entries), tracker),
            spec=task.preprocess_spec,
        )
        del span
        decoded = time.perf_counter()
        geometry = hu.geometry
        tracker.enter(FailedStage.PREPROCESS)
        output = preprocess_volume(
            hu.voxels,
            row_spacing_mm=geometry.row_spacing_mm,
            column_spacing_mm=geometry.column_spacing_mm,
            z_spacing_mm=geometry.z_spacing_median_mm,
            spec=task.preprocess_spec,
        )
        del hu
        if task.z_flip:
            output = dataclasses.replace(output, voxels=_reversed_z(output.voxels))
        preprocessed = time.perf_counter()
        tracker.enter(FailedStage.STORE)
        _check_contract(output, task.preprocess_spec)
        attributes = _attributes(task, geometry, output)
        task.staging_dir.mkdir()
        try:
            write_volume(
                task.staging_dir, output.voxels, task.store_spec, attributes, fault=worker_fault
            )
        except ValueError as error:
            raise ContractViolationError(
                f"the store rejected the output ({type(error).__name__})"
            ) from None
        stored = time.perf_counter()
        run_record: dict[str, JsonValue] = {
            "fetched_bytes": fetched_bytes,
            "crc_verified_entries": tracker.crc_verified_entries,
            "fetch_seconds": fetched - started,
            "unzip_seconds": tracker.unzip_seconds,
            "decode_seconds": decoded - fetched - tracker.unzip_seconds,
            "preprocess_seconds": preprocessed - decoded,
            "store_seconds": stored - preprocessed,
            "total_seconds": stored - started,
            "worker_peak_rss_bytes": peak_rss_bytes(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, sys.platform
            ),
            "completed_at": datetime.now(UTC).isoformat(),
            "run_id": task.run_id,
            "package_version": __version__,
            "zarr_version": zarr.__version__,
            "study_attempts": task.attempt,
        }
        _write_run_record(task.staging_dir, run_record, worker_fault)
    except Exception as error:
        outcome = classify(error, tracker.stage)
        logger.warning(
            "%s failed at stage %s: %s", task.study_id, outcome.stage, describe_error(error)
        )
        return StudyFailure(
            study_id=task.study_id,
            outcome=outcome,
            error_type=type(error).__name__,
            error_message=str(error) if isinstance(error, IngestError) else type(error).__name__,
            fetched_bytes=fetched_bytes,
        )
    logger.info("%s staged in %.1f s", task.study_id, stored - started)
    return StudySuccess(
        study_id=task.study_id,
        attributes=attributes,
        run_record=run_record,
        fetched_bytes=fetched_bytes,
    )


def _reversed_z(voxels: NDArray[np.int16]) -> NDArray[np.int16]:
    """Return a C-contiguous, read-only copy of ``voxels`` with the slice order reversed."""
    reversed_voxels = voxels[::-1].copy()
    reversed_voxels.flags.writeable = False
    return reversed_voxels


def _check_contract(output: PreprocessedVolume, spec: PreprocessSpec) -> None:
    """Require the output shape, dtype and spec hash the store contract promises."""
    expected = (output.crop_z_stop - output.crop_z_start, spec.output_size, spec.output_size)
    if output.voxels.shape != expected:
        raise ContractViolationError(
            f"output shape {output.voxels.shape} differs from the expected {expected}"
        )
    if output.voxels.dtype != np.int16:
        raise ContractViolationError(f"output dtype is {output.voxels.dtype}, not int16")
    if output.spec_hash != spec_hash(spec):
        raise ContractViolationError("output spec_hash differs from the run's spec hash")


def _attributes(
    task: StudyTask, geometry: StudyGeometry, output: PreprocessedVolume
) -> dict[str, JsonValue]:
    """Return the deterministic array attributes, keyed by their manifest column names.

    The crop fields and ``instance_direction`` always describe the sorted source order. When
    ``z_flipped`` is true, the stored slices are in the reverse order: stored index ``i`` is
    source slice ``crop_z_stop - 1 - i``.
    """
    return {
        "study_key": task.study_key,
        "study_id": task.study_id,
        "spec_hash": output.spec_hash,
        "mask_status": str(output.status),
        "is_fallback": output.status is not MaskStatus.OK,
        "crop_z_start": output.crop_z_start,
        "crop_z_stop": output.crop_z_stop,
        "crop_y_start": output.crop_y_start,
        "crop_x_start": output.crop_x_start,
        "crop_side_px": output.crop_side_px,
        "output_row_spacing_mm": output.output_row_spacing_mm,
        "output_column_spacing_mm": output.output_column_spacing_mm,
        "output_z_spacing_mm": geometry.z_spacing_median_mm,
        "lung_volume_ml": output.lung_volume_ml,
        "lung_width_mm": output.lung_width_mm,
        "lung_extent_z_mm": output.lung_extent_z_mm,
        "source_slice_count": geometry.slice_count,
        "source_rows": geometry.rows,
        "source_columns": geometry.columns,
        "source_row_spacing_mm": geometry.row_spacing_mm,
        "source_column_spacing_mm": geometry.column_spacing_mm,
        "slice_thickness_mm": geometry.slice_thickness_mm,
        "z_spacing_median_mm": geometry.z_spacing_median_mm,
        "z_spacing_min_mm": geometry.z_spacing_min_mm,
        "z_spacing_max_mm": geometry.z_spacing_max_mm,
        "kvp": geometry.kvp,
        "convolution_kernel": geometry.convolution_kernel,
        "bits_stored": geometry.bits_stored,
        "pixel_representation": geometry.pixel_representation,
        "transfer_syntax_uid": geometry.transfer_syntax_uid,
        "transfer_syntax_name": UID(geometry.transfer_syntax_uid).name,
        "image_orientation": list(geometry.image_orientation),
        "patient_position": geometry.patient_position,
        "instance_direction": geometry.instance_direction,
        "inplane_rot180": geometry.inplane_rot180,
        "z_flipped": task.z_flip,
        "entry_count": task.entry_count,
        "compressed_bytes": task.compressed_bytes,
    }


def _write_run_record(
    staging_dir: Path, run_record: dict[str, JsonValue], fault: FaultHook | None
) -> None:
    """Write ``run.json``, flush it, then flush the staging directory and ``tmp/``."""
    path = staging_dir / RUN_RECORD_FILENAME
    path.write_text(json.dumps(run_record, sort_keys=True))
    fsync_path(path)
    if fault is not None:
        fault("run_json_written")
    fsync_path(staging_dir)
    fsync_path(staging_dir.parent)
    if fault is not None:
        fault("staging_synced")
