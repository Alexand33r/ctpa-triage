"""The ingestion runner: schedule studies over worker slots, publish, quarantine and resume.

ADR 0003 decisions 2 and 4 to 8. The parent process only schedules, publishes by rename, runs the
circuit breaker and writes quarantine records and the manifest. Each slot is its own executor with
one worker process, so the parent knows which study was in a pool that broke.

Resume never reads ``manifest.parquet``: it scans the store. A published study whose hashes match
the run is done; a mismatching one is redone and replaced, and so is a published directory that is
not a complete study; a quarantine record is retried as the retry policy allows, and a done study
wins over a record.

``run_ingestion`` takes an optional parent fault hook, called with the steps of
``publish_study`` (``renamed``, ``parent_synced``), ``replace_study`` (``moved_aside``,
``renamed``, ``parents_synced``, ``aside_removed``), ``write_manifest`` (``temp_written``) and
with ``quarantine_record_deleting`` immediately before any quarantine record is deleted.

Logs identify studies by study id only and never carry the archive URL.
"""

import contextlib
import dataclasses
import functools
import json
import logging
import os
import shutil
import signal
import threading
from collections import Counter, deque
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, Executor, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from multiprocessing import get_context
from pathlib import Path
from types import FrameType
from uuid import uuid4

import numpy as np
import pandas as pd
from pydantic import SecretStr

from ctpa_triage.ingest.breaker import PAUSE_SECONDS, BreakerDecision, CircuitBreaker
from ctpa_triage.ingest.errors import IngestError, StudySetMismatchError
from ctpa_triage.ingest.index import compute_study_spans, entries_in_span, load_zip_index
from ctpa_triage.ingest.manifest import build_manifest, write_manifest
from ctpa_triage.ingest.outcome import (
    FailedStage,
    OutcomeKind,
    QuarantineReason,
    RetryPolicy,
    StudyState,
    classify,
    retry_policy_allows,
)
from ctpa_triage.ingest.rspect_corrections import load_non_chest_list, load_z_flip_list
from ctpa_triage.ingest.subset import (
    LABEL_COLUMNS,
    STUDY_COLUMN,
    assign_terciles,
    derive_study_labels,
    load_train_labels,
)
from ctpa_triage.ingest.worker import (
    RUN_RECORD_FILENAME,
    LogQueue,
    SlotState,
    StudyFailure,
    StudyResult,
    StudySuccess,
    StudyTask,
    describe_error,
    fsync_path,
    initialize,
    preflight,
    process_study,
)
from ctpa_triage.preprocessing.spec import DEFAULT_SPEC, PreprocessSpec, spec_hash
from ctpa_triage.store.spec import INT16_SPEC, StoreSpec, store_spec_hash
from ctpa_triage.store.volume_store import (
    METADATA_FILENAME,
    SHARD_PATH,
    VOLUME_DIRNAME,
    FaultHook,
    StoreError,
    StoreLayout,
    acquire_store_lock,
    clear_directory,
    format_study_id,
    publish_study,
    replace_study,
    scan_studies,
)

logger = logging.getLogger(__name__)

MAX_WORKERS = 8
MAX_TASKS_PER_CHILD = 200
MAX_REQUEUES = 2
MAX_STUDY_CRASHES = 2
MAX_RUN_CRASHES = 3
PROGRESS_SECONDS = 30.0
POLL_SECONDS = 0.5
BYTES_PER_GB = 1_000_000_000

EXIT_OK = 0
EXIT_INPUTS = 1
EXIT_QUARANTINED = 3
EXIT_ABORT = 4
EXIT_STORAGE = 5
EXIT_INTERRUPTED = 130

_ABORT_EXIT = {
    OutcomeKind.ABORT_INPUTS: EXIT_INPUTS,
    OutcomeKind.ABORT_CONTRACT: EXIT_ABORT,
    OutcomeKind.ABORT_STORAGE: EXIT_STORAGE,
}
_BREAKER_ABORTS = frozenset(
    {
        BreakerDecision.ABORT_SOURCE_FATAL,
        BreakerDecision.ABORT_OUTAGE,
        BreakerDecision.ABORT_SYSTEMATIC,
    }
)
_ATTRIBUTE_COLUMNS = (
    "entry_count",
    "compressed_bytes",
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
    "image_orientation",
    "patient_position",
    "instance_direction",
    "inplane_rot180",
    "z_flipped",
    "convolution_kernel",
    "bits_stored",
    "pixel_representation",
    "transfer_syntax_uid",
    "transfer_syntax_name",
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
    "spec_hash",
    "store_spec_hash",
    "voxels_sha256",
)
_RUN_COLUMNS = (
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
)
_RECORD_COLUMNS = (
    "quarantine_reason",
    "failed_stage",
    "error_type",
    "error_message",
    "study_attempts",
    "run_id",
)


class Subset(StrEnum):
    """Which studies a run covers (``--subset``)."""

    STAGE1 = "stage1"
    ALL = "all"


class InputFileMissingError(Exception):
    """A required input file of the run does not exist. The message names the file only.

    Not an ``IngestError``: it never reaches ``classify``, which maps every ingest error.
    """


class UnknownStudyIdError(Exception):
    """A requested study id is not in the archive. The message names the unknown ids.

    Not an ``IngestError``: it never reaches ``classify``, which maps every ingest error.
    """


class ZFlipListMismatchError(Exception):
    """The packaged z-flip list is not the one whose sha256 the preprocessing spec pins."""


def default_workers(fetch_concurrency: int) -> int:
    """Return the default worker count: one more than the fetch concurrency, at most 8."""
    return min(fetch_concurrency + 1, MAX_WORKERS)


@dataclass(frozen=True)
class RunConfig:
    """Everything one run needs. Nothing here is read from the environment."""

    data_dir: Path
    archive_url: SecretStr
    subset: Subset
    workers: int
    retry_policy: RetryPolicy
    limit: int | None
    max_outage_seconds: float
    min_free_gb: float
    preprocess_spec: PreprocessSpec = DEFAULT_SPEC
    store_spec: StoreSpec = INT16_SPEC
    study_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        """Reject a worker count outside 1..8, a negative limit and ``study_ids`` together with
        the full subset."""
        if not 1 <= self.workers <= MAX_WORKERS:
            raise ValueError(f"workers must be in 1..{MAX_WORKERS}, got {self.workers}")
        if self.limit is not None and self.limit < 0:
            raise ValueError(f"limit must not be negative, got {self.limit}")
        if self.study_ids and self.subset is Subset.ALL:
            raise ValueError("study_ids cannot be combined with the full subset")


@dataclass(frozen=True)
class ProgressSnapshot:
    """Counts reported to the progress callback."""

    done: int
    quarantined: int
    pending: int
    fetched_bytes: int


@dataclass(frozen=True)
class RunResult:
    """The exit code of a run and the final counts of its subset."""

    exit_code: int
    state_counts: Mapping[StudyState, int]
    quarantine_counts: Mapping[QuarantineReason, int]
    fetched_bytes: int


@dataclass(frozen=True)
class QuarantineRecord:
    """The content of ``quarantine/<study_id>.json``."""

    study_key: str
    study_id: str
    study_index: int
    quarantine_reason: str
    failed_stage: str
    error_type: str
    error_message: str
    study_attempts: int
    run_id: str


ExecutorFactory = Callable[[Callable[..., object], tuple[object, ...]], Executor]


def spawn_executor_factory(
    initializer: Callable[..., object], initargs: tuple[object, ...]
) -> Executor:
    """Return the production executor of one slot: one spawned worker process."""
    return ProcessPoolExecutor(
        max_workers=1,
        mp_context=get_context("spawn"),
        initializer=initializer,
        initargs=initargs,
        max_tasks_per_child=MAX_TASKS_PER_CHILD,
    )


def run_ingestion(
    config: RunConfig,
    *,
    executor_factory: ExecutorFactory,
    clock: Callable[[], float],
    parent_fault: FaultHook | None = None,
    worker_fault: FaultHook | None = None,
    progress: Callable[[ProgressSnapshot], None] | None = None,
    log_queue: LogQueue | None = None,
) -> RunResult:
    """Run one ingestion over ``config.subset`` plus ``config.study_ids`` and return its exit code
    and counts.

    Exit codes follow ADR 0003 decision 9: 0 complete with nothing quarantined, 1 inputs
    invalid, 3 complete with a study quarantined, 4 breaker or contract abort, 5 lock held, disk
    floor or write error, 130 interrupted. ``worker_fault`` is passed to every task and therefore
    requires an executor that runs tasks in this process. ``clock`` is a monotonic clock in
    seconds. SIGINT and SIGTERM handlers are installed for the run and restored on return.
    """
    layout = StoreLayout.at(config.data_dir)
    layout.create()
    lock = acquire_store_lock(layout.lock_path)
    if lock is None:
        logger.error("another runner holds the store lock")
        return RunResult(EXIT_STORAGE, _zero_states(), {}, 0)
    signals = _Signals()
    previous = {
        signum: signal.signal(signum, signals.handle) for signum in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        run = _Run(
            config=config,
            layout=layout,
            factory=executor_factory,
            clock=clock,
            parent_fault=parent_fault,
            worker_fault=worker_fault,
            progress=progress,
            log_queue=log_queue,
            signals=signals,
        )
        return run.execute()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        os.close(lock)


def _free_bytes(path: Path) -> int:
    """Return the free bytes of the filesystem holding ``path``."""
    return shutil.disk_usage(path).free


def _kill_process(pid: int) -> None:
    """Send SIGKILL to a worker process. Pid 0 (never started) and a gone process are skipped."""
    if pid <= 0:
        return
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


def _zero_states() -> dict[StudyState, int]:
    return dict.fromkeys(StudyState, 0)


class _Signals:
    """Counts SIGINT and SIGTERM. A SIGINT after a first signal asks for the kill path."""

    def __init__(self) -> None:
        self.count = 0
        self.kill = False

    def handle(self, signum: int, frame: FrameType | None) -> None:
        if self.count and signum == signal.SIGINT:
            self.kill = True
        self.count += 1


@dataclass(frozen=True)
class _Study:
    """One study of the subset: identity, span and labels."""

    study_id: str
    study_key: str
    study_index: int
    start_offset: int
    end_offset: int
    end_is_upper_bound: bool
    entry_count: int
    compressed_bytes: int
    labels: Mapping[str, object]


@dataclass
class _Attempts:
    attempts: int = 0
    requeues: int = 0
    crashes: int = 0


@dataclass
class _Slot:
    state: SlotState
    executor: Executor
    study: _Study | None = None
    future: "Future[StudyResult] | None" = None


@dataclass
class _Inputs:
    studies: list[_Study]
    entries: pd.DataFrame
    z_flip_ids: frozenset[str]


def _load_inputs(config: RunConfig) -> _Inputs:
    """Load the z-flip and non-chest lists, index, labels and selection, and build the studies.

    Raises:
        ZFlipListMismatchError: the packaged z-flip list is not the one the spec pins.
        InputFileMissingError: an input file does not exist.
        UnknownStudyIdError: a requested study id is not in the archive.
        StudySetMismatchError: the selection disagrees with the computed spans, or a study of
            the subset has no labels.
        IngestError: any planning error of the index or the labels.
    """
    z_flip = load_z_flip_list()
    if z_flip.sha256 != config.preprocess_spec.z_flip_list_sha256:
        raise ZFlipListMismatchError("the z-flip list does not match the preprocessing spec")

    rspect = config.data_dir / "rspect"
    index_path = rspect / "metadata" / "zip_index.parquet"
    labels_path = rspect / "metadata" / "train.csv"
    selection_path = rspect / "derived" / "stage1_selection.parquet"
    for path in (index_path, labels_path, selection_path):
        if not path.is_file():
            raise InputFileMissingError(f"input file not found: {path.name}")

    index = load_zip_index(index_path)
    spans = compute_study_spans(index)
    train = load_train_labels(labels_path)
    groups = derive_study_labels(train).set_index("study_key")["group"].to_dict()
    flags = (
        train.rename(columns={STUDY_COLUMN: "study_key"})
        .drop_duplicates("study_key")
        .set_index("study_key")[LABEL_COLUMNS]
        .to_dict("index")
    )
    terciles = assign_terciles(spans).to_dict()
    selected = _check_selection(pd.read_parquet(selection_path), spans)
    non_chest = load_non_chest_list().ids
    unknown = config.study_ids - {format_study_id(rank) for rank in range(len(spans))}
    if unknown:
        raise UnknownStudyIdError(f"unknown study ids: {', '.join(sorted(unknown))}")

    studies: list[_Study] = []
    unlabelled = 0
    columns = zip(
        spans["study_key"].tolist(),
        spans["start_offset"].tolist(),
        spans["end_offset"].tolist(),
        spans["end_is_upper_bound"].tolist(),
        spans["entry_count"].tolist(),
        spans["compressed_bytes"].tolist(),
        strict=True,
    )
    for rank, (study_key, start, end, upper_bound, count, size) in enumerate(columns):
        key = str(study_key)
        in_stage1 = key in selected
        study_id = format_study_id(rank)
        if config.subset is Subset.STAGE1 and not (in_stage1 or study_id in config.study_ids):
            continue
        if key not in groups:
            unlabelled += 1
            continue
        labels: dict[str, object] = {
            "group": groups[key],
            **{name: bool(flags[key][name]) for name in LABEL_COLUMNS},
            "size_tercile": int(terciles[key]),
            "in_stage1": in_stage1,
            "non_chest": study_id in non_chest,
        }
        studies.append(
            _Study(
                study_id=study_id,
                study_key=key,
                study_index=rank,
                start_offset=int(start),
                end_offset=int(end),
                end_is_upper_bound=bool(upper_bound),
                entry_count=int(count),
                compressed_bytes=int(size),
                labels=labels,
            )
        )
    if unlabelled:
        raise StudySetMismatchError(f"{unlabelled} studies of the run have no labels in train.csv")
    entries = (
        index.loc[~index["filename"].str.endswith("/")]
        .sort_values("header_offset", kind="stable")
        .reset_index(drop=True)
    )
    return _Inputs(studies=studies, entries=entries, z_flip_ids=z_flip.ids)


def _check_selection(selection: pd.DataFrame, spans: pd.DataFrame) -> set[str]:
    """Return the selected study keys after checking them against the computed spans."""
    fields = ["start_offset", "end_offset", "end_is_upper_bound", "compressed_bytes"]
    merged = selection.loc[:, ["study_key", *fields]].merge(
        spans.loc[:, ["study_key", *fields]],
        on="study_key",
        how="left",
        suffixes=("", "_span"),
        indicator=True,
    )
    missing = merged["_merge"] != "both"
    differs = pd.Series(False, index=merged.index)
    for name in fields:
        differs |= merged[name] != merged[f"{name}_span"]
    differs &= ~missing
    if missing.any() or differs.any():
        raise StudySetMismatchError(
            f"{int(missing.sum())} selected studies are absent from the archive index and "
            f"{int(differs.sum())} differ from their computed spans"
        )
    return {str(key) for key in selection["study_key"]}


def _read_json(path: Path) -> dict[str, object] | None:
    """Return a JSON object from ``path``, or None when it is missing or unreadable."""
    try:
        document = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def load_quarantine_record(path: Path) -> dict[str, object] | None:
    """Return a quarantine record with a valid reason and stage, or None."""
    record = _read_json(path)
    if record is None:
        return None
    if record.get("quarantine_reason") not in set(QuarantineReason) or record.get(
        "failed_stage"
    ) not in set(FailedStage):
        return None
    return record


class _Run:
    """The state of one run between taking the lock and releasing it."""

    def __init__(
        self,
        *,
        config: RunConfig,
        layout: StoreLayout,
        factory: ExecutorFactory,
        clock: Callable[[], float],
        parent_fault: FaultHook | None,
        worker_fault: FaultHook | None,
        progress: Callable[[ProgressSnapshot], None] | None,
        log_queue: LogQueue | None,
        signals: _Signals,
    ) -> None:
        self.config = config
        self.layout = layout
        self.factory = factory
        self.clock = clock
        self.parent_fault = parent_fault
        self.progress = progress
        self.log_queue = log_queue
        self.signals = signals
        self.task_function: Callable[[StudyTask], StudyResult] = (
            process_study
            if worker_fault is None
            else functools.partial(process_study, worker_fault=worker_fault)
        )
        self.run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
        self.hashes = (spec_hash(config.preprocess_spec), store_spec_hash(config.store_spec))
        self.breaker: CircuitBreaker[QuarantineRecord] = CircuitBreaker(
            clock, config.max_outage_seconds
        )
        self.studies: list[_Study] = []
        self.entries = pd.DataFrame()
        self.z_flip_ids: frozenset[str] = frozenset()
        self.slots: list[_Slot] = []
        self.queue: deque[_Study] = deque()
        self.held: deque[_Study] = deque()
        self.redo: set[str] = set()
        self.attempts: dict[str, _Attempts] = {}
        self.states: dict[str, StudyState] = {}
        self.held_range: set[str] = set()
        self.probe: str | None = None
        self.pause_until: float | None = None
        self.stop: int | None = None
        self.run_crashes = 0
        self.fetched_bytes = 0
        self.last_progress = 0.0
        self.idle = threading.Event()

    # Startup and exit

    def execute(self) -> RunResult:
        clear_directory(self.layout.tmp_dir)
        try:
            inputs = _load_inputs(self.config)
        except (
            IngestError,
            InputFileMissingError,
            UnknownStudyIdError,
            ZFlipListMismatchError,
        ) as error:
            logger.error("cannot run ingestion: %s", error)
            return RunResult(EXIT_INPUTS, _zero_states(), {}, 0)
        self.studies, self.entries = inputs.studies, inputs.entries
        self.z_flip_ids = inputs.z_flip_ids
        self._resume()
        self._write_manifest()
        if not self._disk_ok():
            return self._finish(EXIT_STORAGE)
        self.last_progress = self.clock()
        self.slots = [self._new_slot() for _ in range(self.config.workers)]
        killed = False
        try:
            code = self._preflight()
            if code is None:
                code = self._schedule()
            killed = self.signals.kill
        finally:
            for slot in self.slots:
                slot.executor.shutdown(wait=not killed, cancel_futures=True)
        return self._finish(code)

    def _resume(self) -> None:
        """Classify every study of the subset from the store and queue the work."""
        published = scan_studies(self.layout.studies_dir)
        work: list[_Study] = []
        for study in self.studies:
            sid = study.study_id
            self.attempts[sid] = _Attempts()
            entry = published.get(sid)
            if entry is not None and (entry.spec_hash, entry.store_spec_hash) == self.hashes:
                self._delete_record(sid)
                self.states[sid] = StudyState.DONE
                continue
            if entry is None and self.layout.study_dir(sid).exists():
                logger.warning("%s: incomplete published directory, will redo", sid)
                self.redo.add(sid)
            elif entry is not None:
                self.redo.add(sid)
            record = load_quarantine_record(self._record_path(sid))
            self.states[sid] = StudyState.PENDING if record is None else StudyState.QUARANTINED
            if record is not None and not retry_policy_allows(
                QuarantineReason(str(record["quarantine_reason"])), self.config.retry_policy
            ):
                continue
            work.append(study)
        limit = self.config.limit
        self.queue = deque(work if limit is None else work[:limit])
        logger.info(
            "run %s: %d studies, %d to process", self.run_id, len(self.studies), len(self.queue)
        )

    def _finish(self, code: int | None) -> RunResult:
        """Rebuild the manifest from disk and return the result with the final counts."""
        rows = self._write_manifest()
        states = _zero_states()
        reasons: Counter[QuarantineReason] = Counter()
        for row in rows:
            states[StudyState(str(row["state"]))] += 1
            if row["state"] == StudyState.QUARANTINED:
                reasons[QuarantineReason(str(row["quarantine_reason"]))] += 1
        if code is None:
            if self.held_range:
                logger.info(
                    "%d studies failed with range_response and no later fetch succeeded; "
                    "they stay pending: %s",
                    len(self.held_range),
                    ", ".join(sorted(self.held_range)),
                )
            code = EXIT_QUARANTINED if states[StudyState.QUARANTINED] else EXIT_OK
        logger.info(
            "run %s finished with exit code %d: %s",
            self.run_id,
            code,
            ", ".join(f"{state} {count}" for state, count in states.items()),
        )
        return RunResult(code, states, dict(reasons), self.fetched_bytes)

    def _disk_ok(self) -> bool:
        if _free_bytes(self.layout.root) >= self.config.min_free_gb * BYTES_PER_GB:
            return True
        logger.error("free disk space is below %s GB", self.config.min_free_gb)
        return False

    def _new_slot(self) -> _Slot:
        state = SlotState.create()
        return _Slot(state=state, executor=self._new_executor(state))

    def _new_executor(self, state: SlotState) -> Executor:
        initargs = (self.config.archive_url.get_secret_value(), self.log_queue, state)
        return self.factory(initialize, initargs)

    def _preflight(self) -> int | None:
        """Run the preflight on slot 0. Return an exit code to stop with, or None to go on."""
        slot = self.slots[0]
        future = slot.executor.submit(preflight)
        while not future.done():
            wait([future], timeout=POLL_SECONDS)
            if self.signals.kill:
                return self._kill()
        try:
            result = future.result()
        except Exception as error:
            logger.error("preflight failed: %s", describe_error(error))
            return EXIT_ABORT
        if not result.ok:
            logger.error("preflight failed: the archive is unusable")
            return EXIT_ABORT
        return None

    def _kill(self) -> int:
        """Kill every worker, cancel its work and stop: the second SIGINT."""
        logger.warning("second interrupt: killing workers and discarding in-flight studies")
        for slot in self.slots:
            _kill_process(slot.state.pid.value)
            slot.future = None
            slot.study = None
        return EXIT_INTERRUPTED

    # Scheduling

    def _halt(self, code: int) -> None:
        """Stop dispatching with ``code``. An abort code replaces an interrupt, not the reverse."""
        if self.stop is None or self.stop == EXIT_INTERRUPTED:
            self.stop = code

    def _schedule(self) -> int | None:
        """Dispatch, wait and handle completions until the work is done or the run stops."""
        while True:
            if self.signals.kill:
                return self._kill()
            if self.signals.count:
                self._halt(EXIT_INTERRUPTED)
            decision = self.breaker.decision()
            if decision in _BREAKER_ABORTS:
                logger.error("circuit breaker: %s", decision)
                self._halt(EXIT_ABORT)
            busy = [slot for slot in self.slots if slot.future is not None]
            if not busy and (self.stop is not None or not (self.queue or self.held)):
                return self.stop
            if self.stop is None:
                self._dispatch(decision)
            self._wait()
            self._report_progress()

    def _dispatch(self, decision: BreakerDecision) -> None:
        if decision is BreakerDecision.PAUSE_AND_PROBE:
            self._dispatch_probe()
            return
        self.pause_until = None
        for slot in self.slots:
            if slot.future is not None or not self.queue:
                continue
            if self.signals.count:
                return
            if not self._disk_ok():
                self._halt(EXIT_STORAGE)
                return
            self._submit(slot, self.queue.popleft())

    def _dispatch_probe(self) -> None:
        """During an outage, submit one probe study once the pause has passed.

        A pause starts at a completion and nothing but the probe is dispatched while it lasts,
        so a slot is free whenever no probe is in flight.
        """
        if self.probe is not None or not (self.held or self.queue):
            return
        now = self.clock()
        if self.pause_until is None:
            logger.warning("source outage: pausing dispatch for %.0f s", PAUSE_SECONDS)
            self.pause_until = now + PAUSE_SECONDS
        if now < self.pause_until:
            return
        slot = next(slot for slot in self.slots if slot.future is None)
        study = self.held.popleft() if self.held else self.queue.popleft()
        self.probe = study.study_id
        logger.info("probing the source with %s", study.study_id)
        self._submit(slot, study)

    def _submit(self, slot: _Slot, study: _Study) -> None:
        sid = study.study_id
        attempts = self.attempts[sid]
        attempts.attempts += 1
        staging = self.layout.staging_dir(sid, self.run_id)
        self._discard(staging)
        task = StudyTask(
            study_id=sid,
            study_key=study.study_key,
            study_index=study.study_index,
            attempt=attempts.attempts,
            run_id=self.run_id,
            staging_dir=staging,
            start_offset=study.start_offset,
            end_offset=study.end_offset,
            end_is_upper_bound=study.end_is_upper_bound,
            compressed_bytes=study.compressed_bytes,
            entry_count=study.entry_count,
            entries=entries_in_span(self.entries, study.start_offset, study.end_offset),
            preprocess_spec=self.config.preprocess_spec,
            store_spec=self.config.store_spec,
            z_flip=sid in self.z_flip_ids,
        )
        slot.study = study
        slot.state.set_stage(FailedStage.FETCH)
        slot.future = slot.executor.submit(self.task_function, task)

    def _wait(self) -> None:
        futures = [slot.future for slot in self.slots if slot.future is not None]
        if futures:
            wait(futures, timeout=POLL_SECONDS, return_when=FIRST_COMPLETED)
        else:
            self.idle.wait(POLL_SECONDS)
        for slot in self.slots:
            if slot.future is not None and slot.future.done():
                self._complete(slot)

    def _report_progress(self) -> None:
        if self.progress is None:
            return
        now = self.clock()
        if now - self.last_progress < PROGRESS_SECONDS:
            return
        self.last_progress = now
        counts = Counter(self.states.values())
        self.progress(
            ProgressSnapshot(
                done=counts[StudyState.DONE],
                quarantined=counts[StudyState.QUARANTINED],
                pending=counts[StudyState.PENDING],
                fetched_bytes=self.fetched_bytes,
            )
        )

    # Completions

    def _complete(self, slot: _Slot) -> None:
        study, future = slot.study, slot.future
        assert study is not None
        assert future is not None
        slot.study, slot.future = None, None
        probe = self.probe == study.study_id
        if probe:
            self.probe = None
            self.pause_until = None
        try:
            try:
                result = future.result()
            except BrokenProcessPool:
                self._crashed(slot, study)
            else:
                self.fetched_bytes += result.fetched_bytes
                if isinstance(result, StudySuccess):
                    self._published(study)
                else:
                    self._failed(study, result, probe)
            self._write_released()
        except OSError as error:
            logger.error("%s: store write failed: %s", study.study_id, describe_error(error))
            self._halt(EXIT_STORAGE)
        if self.held and self.breaker.decision() is BreakerDecision.CONTINUE:
            self.queue.extendleft(reversed(self.held))
            self.held.clear()

    def _published(self, study: _Study) -> None:
        sid = study.study_id
        staged = self.layout.staging_dir(sid, self.run_id)
        final = self.layout.study_dir(sid)
        try:
            if sid in self.redo:
                aside = self.layout.tmp_dir / f"{sid}.{self.run_id}.old"
                replace_study(staged, final, aside, fault=self.parent_fault)
            else:
                publish_study(staged, final, fault=self.parent_fault)
        except StoreError as error:
            logger.error("%s: publish failed: %s", sid, error)
            self._halt(EXIT_ABORT)
            return
        self.redo.discard(sid)
        self._delete_record(sid)
        self.states[sid] = StudyState.DONE
        self.breaker.record_done()
        logger.info("%s published", sid)

    def _failed(self, study: _Study, result: StudyFailure, probe: bool) -> None:
        sid = study.study_id
        outcome = result.outcome
        reason = outcome.reason
        if reason is None:
            logger.error("%s: %s at stage %s", sid, outcome.kind, outcome.stage)
            self._halt(_ABORT_EXIT[outcome.kind])
            return
        record = self._record(study, reason, outcome.stage, result.error_type, result.error_message)
        if reason is QuarantineReason.FETCH_RETRIES_EXHAUSTED:
            attempts = self.attempts[sid]
            if not probe:
                attempts.requeues += 1
            if probe or attempts.requeues <= MAX_REQUEUES:
                self.breaker.record_failure(reason, outcome.stage, final=False)
                paused = self.breaker.decision() is BreakerDecision.PAUSE_AND_PROBE
                (self.held if paused else self.queue).append(study)
                logger.info("%s: fetch retries exhausted, requeued", sid)
                return
            self.breaker.record_failure(reason, outcome.stage, final=True)
            self._quarantine(record)
        elif reason is QuarantineReason.RANGE_RESPONSE:
            self.held_range.add(sid)
            self.breaker.record_failure(reason, outcome.stage, final=True, record=record)
        else:
            self.breaker.record_failure(reason, outcome.stage, final=True)
            self._quarantine(record)

    def _crashed(self, slot: _Slot, study: _Study) -> None:
        sid = study.study_id
        stage = slot.state.current_stage()
        slot.executor.shutdown(wait=False, cancel_futures=True)
        slot.executor = self._new_executor(slot.state)
        self.run_crashes += 1
        logger.warning("%s: the worker process died at stage %s", sid, stage)
        if self.run_crashes > MAX_RUN_CRASHES:
            logger.error("more than %d worker crashes in this run", MAX_RUN_CRASHES)
            self._halt(EXIT_ABORT)
            return
        attempts = self.attempts[sid]
        attempts.crashes += 1
        final = attempts.crashes >= MAX_STUDY_CRASHES
        crash = BrokenProcessPool()
        outcome = classify(crash, stage)
        assert outcome.reason is not None
        self.breaker.record_failure(outcome.reason, stage, final=final)
        if final:
            name = type(crash).__name__
            self._quarantine(self._record(study, outcome.reason, stage, name, name))
        else:
            self.queue.appendleft(study)

    # Records and files

    def _record(
        self,
        study: _Study,
        reason: QuarantineReason,
        stage: FailedStage,
        error_type: str,
        error_message: str,
    ) -> QuarantineRecord:
        return QuarantineRecord(
            study_key=study.study_key,
            study_id=study.study_id,
            study_index=study.study_index,
            quarantine_reason=str(reason),
            failed_stage=str(stage),
            error_type=error_type,
            error_message=error_message,
            study_attempts=self.attempts[study.study_id].attempts,
            run_id=self.run_id,
        )

    def _record_path(self, study_id: str) -> Path:
        return self.layout.quarantine_dir / f"{study_id}.json"

    def _quarantine(self, record: QuarantineRecord) -> None:
        """Write a quarantine record atomically and drop the study's staging directory."""
        sid = record.study_id
        path = self._record_path(sid)
        temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        temp.write_text(json.dumps(dataclasses.asdict(record), sort_keys=True))
        fsync_path(temp)
        temp.replace(path)
        fsync_path(path.parent)
        self.states[sid] = StudyState.QUARANTINED
        self._discard(self.layout.staging_dir(sid, self.run_id))
        logger.warning(
            "%s quarantined: %s at stage %s", sid, record.quarantine_reason, record.failed_stage
        )

    def _write_released(self) -> None:
        for record in self.breaker.take_released():
            self.held_range.discard(record.study_id)
            self._quarantine(record)

    def _delete_record(self, study_id: str) -> None:
        path = self._record_path(study_id)
        if not path.exists():
            return
        if self.parent_fault is not None:
            self.parent_fault("quarantine_record_deleting")
        path.unlink()
        fsync_path(path.parent)

    @staticmethod
    def _discard(staging: Path) -> None:
        """Remove a failed attempt's staging directory, if there is one."""
        with contextlib.suppress(FileNotFoundError):
            shutil.rmtree(staging)

    # Manifest

    def _write_manifest(self) -> list[dict[str, object]]:
        rows = self._manifest_rows()
        write_manifest(build_manifest(rows), self.layout.manifest_path, fault=self.parent_fault)
        return rows

    def _manifest_rows(self) -> list[dict[str, object]]:
        published = scan_studies(self.layout.studies_dir)
        rows: list[dict[str, object]] = []
        for study in self.studies:
            sid = study.study_id
            row: dict[str, object] = {
                "study_key": study.study_key,
                "study_id": sid,
                "study_index": study.study_index,
                **study.labels,
                "entry_count": study.entry_count,
                "compressed_bytes": study.compressed_bytes,
            }
            entry = published.get(sid)
            record = load_quarantine_record(self._record_path(sid))
            if entry is not None and (entry.spec_hash, entry.store_spec_hash) == self.hashes:
                row.update(_done_columns(self.layout.study_dir(sid)))
                row["state"] = StudyState.DONE
            elif record is not None:
                row.update({name: record.get(name) for name in _RECORD_COLUMNS})
                row["state"] = StudyState.QUARANTINED
            else:
                row["state"] = StudyState.PENDING
            rows.append(row)
        return rows


def _done_columns(study_dir: Path) -> dict[str, object]:
    """Return the manifest columns of a done study from its ``zarr.json`` and ``run.json``."""
    volume = study_dir / VOLUME_DIRNAME
    document = json.loads((volume / METADATA_FILENAME).read_bytes())
    attributes: dict[str, object] = document["attributes"]
    store_spec: dict[str, object] = document["attributes"]["store_spec"]
    shape: list[int] = document["shape"]
    dtype = str(store_spec["dtype"])
    columns: dict[str, object] = {name: attributes.get(name) for name in _ATTRIBUTE_COLUMNS}
    columns.update(
        store_dtype=dtype,
        chunk_slices=store_spec["chunk_slices"],
        stored_slices=shape[0],
        stored_rows=shape[1],
        stored_columns=shape[2],
        uncompressed_bytes=int(np.prod(shape)) * np.dtype(dtype).itemsize,
        stored_bytes=volume.joinpath(*SHARD_PATH).stat().st_size,
    )
    columns.update(_run_columns(study_dir / RUN_RECORD_FILENAME))
    return columns


def _run_columns(path: Path) -> dict[str, object]:
    """Return the run columns of ``run.json``; all null when it is missing or unreadable."""
    run = _read_json(path)
    if run is None:
        return {}
    columns: dict[str, object] = {name: run.get(name) for name in _RUN_COLUMNS}
    completed_at = columns["completed_at"]
    columns["completed_at"] = (
        datetime.fromisoformat(completed_at) if isinstance(completed_at, str) else None
    )
    return columns
