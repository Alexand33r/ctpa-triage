"""Outcome taxonomy for ingestion failures (ADR 0003, decisions 3 and 5).

``classify`` maps an exception and the stage it occurred at to one ``Outcome``: quarantine the
study with a reason, or abort the run. The mapping is the ``_OUTCOMES`` table, one row per error
class of decision 5.
"""

from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from enum import StrEnum

from ctpa_triage.ingest.errors import (
    ConflictingLabelsError,
    ContractViolationError,
    CrcMismatchError,
    DicomParseError,
    HuRangeError,
    InconsistentLabelsError,
    InconsistentSliceGeometryError,
    InflatedSizeError,
    InsufficientCandidatesError,
    LocalHeaderError,
    NonContiguousStudyError,
    RangeResponseError,
    RetriesExhaustedError,
    ShortBodyError,
    StudySetMismatchError,
    UnsupportedCompressionError,
    UnsupportedOrientationError,
    UnsupportedPixelEncodingError,
)
from ctpa_triage.store.volume_store import StoreError


class StudyState(StrEnum):
    """State of a study in the store and the manifest."""

    DONE = "done"
    QUARANTINED = "quarantined"
    PENDING = "pending"


class FailedStage(StrEnum):
    """Pipeline stage at which a study failed."""

    FETCH = "fetch"
    UNZIP = "unzip"
    DECODE = "decode"
    PREPROCESS = "preprocess"
    STORE = "store"


class QuarantineReason(StrEnum):
    """Why a study was quarantined."""

    RANGE_RESPONSE = "range_response"
    FETCH_RETRIES_EXHAUSTED = "fetch_retries_exhausted"
    ZIP_LOCAL_HEADER = "zip_local_header"
    ZIP_CRC_MISMATCH = "zip_crc_mismatch"
    ZIP_INFLATE = "zip_inflate"
    DICOM_PARSE = "dicom_parse"
    PIXEL_ENCODING = "pixel_encoding"
    SLICE_GEOMETRY = "slice_geometry"
    UNSUPPORTED_ORIENTATION = "unsupported_orientation"
    HU_RANGE = "hu_range"
    PREPROCESS_ERROR = "preprocess_error"
    WORKER_CRASH = "worker_crash"
    UNEXPECTED_ERROR = "unexpected_error"


class OutcomeKind(StrEnum):
    """What the runner does with a failure."""

    QUARANTINE = "quarantine"
    ABORT_INPUTS = "abort_inputs"
    ABORT_CONTRACT = "abort_contract"
    ABORT_STORAGE = "abort_storage"


class RetryPolicy(StrEnum):
    """Which quarantined studies a rerun retries (``--retry-quarantined``)."""

    TRANSIENT = "transient"
    ALL = "all"
    NONE = "none"


@dataclass(frozen=True)
class Outcome:
    """The classified result of one failure. ``reason`` is set exactly for a quarantine."""

    kind: OutcomeKind
    reason: QuarantineReason | None
    stage: FailedStage

    def __post_init__(self) -> None:
        if (self.kind is OutcomeKind.QUARANTINE) != (self.reason is not None):
            raise ValueError("reason must be set exactly when the outcome is a quarantine")


_Row = tuple[OutcomeKind, QuarantineReason | None]

_ABORT_INPUTS: _Row = (OutcomeKind.ABORT_INPUTS, None)

_OUTCOMES: dict[type[BaseException], _Row] = {
    UnsupportedCompressionError: _ABORT_INPUTS,
    NonContiguousStudyError: _ABORT_INPUTS,
    InconsistentLabelsError: _ABORT_INPUTS,
    ConflictingLabelsError: _ABORT_INPUTS,
    StudySetMismatchError: _ABORT_INPUTS,
    InsufficientCandidatesError: _ABORT_INPUTS,
    ContractViolationError: (OutcomeKind.ABORT_CONTRACT, None),
    # Raised only for runner bugs: blosc threads enabled, missing staging dir, existing volume.
    StoreError: (OutcomeKind.ABORT_CONTRACT, None),
    RangeResponseError: (OutcomeKind.QUARANTINE, QuarantineReason.RANGE_RESPONSE),
    RetriesExhaustedError: (OutcomeKind.QUARANTINE, QuarantineReason.FETCH_RETRIES_EXHAUSTED),
    ShortBodyError: (OutcomeKind.QUARANTINE, QuarantineReason.FETCH_RETRIES_EXHAUSTED),
    LocalHeaderError: (OutcomeKind.QUARANTINE, QuarantineReason.ZIP_LOCAL_HEADER),
    CrcMismatchError: (OutcomeKind.QUARANTINE, QuarantineReason.ZIP_CRC_MISMATCH),
    InflatedSizeError: (OutcomeKind.QUARANTINE, QuarantineReason.ZIP_INFLATE),
    DicomParseError: (OutcomeKind.QUARANTINE, QuarantineReason.DICOM_PARSE),
    UnsupportedPixelEncodingError: (OutcomeKind.QUARANTINE, QuarantineReason.PIXEL_ENCODING),
    InconsistentSliceGeometryError: (OutcomeKind.QUARANTINE, QuarantineReason.SLICE_GEOMETRY),
    UnsupportedOrientationError: (
        OutcomeKind.QUARANTINE,
        QuarantineReason.UNSUPPORTED_ORIENTATION,
    ),
    HuRangeError: (OutcomeKind.QUARANTINE, QuarantineReason.HU_RANGE),
    BrokenProcessPool: (OutcomeKind.QUARANTINE, QuarantineReason.WORKER_CRASH),
}

RETRIED_BY_DEFAULT: frozenset[QuarantineReason] = frozenset(
    {
        QuarantineReason.RANGE_RESPONSE,
        QuarantineReason.FETCH_RETRIES_EXHAUSTED,
        QuarantineReason.ZIP_LOCAL_HEADER,
        QuarantineReason.ZIP_CRC_MISMATCH,
        QuarantineReason.ZIP_INFLATE,
    }
)


def classify(error: Exception, stage: FailedStage) -> Outcome:
    """Return the outcome of ``error`` raised at ``stage``.

    A class in the table decides first (input errors, contract violations and store errors abort
    the run; the others quarantine), and a subclass inherits the row of its nearest mapped
    base. Otherwise an ``OSError`` at the store stage aborts the run, any other exception at the
    preprocess stage is ``preprocess_error``, and everything else is ``unexpected_error``.
    """
    for cls in type(error).__mro__:
        row = _OUTCOMES.get(cls)
        if row is not None:
            return Outcome(row[0], row[1], stage)
    if isinstance(error, OSError) and stage is FailedStage.STORE:
        return Outcome(OutcomeKind.ABORT_STORAGE, None, stage)
    if stage is FailedStage.PREPROCESS:
        return Outcome(OutcomeKind.QUARANTINE, QuarantineReason.PREPROCESS_ERROR, stage)
    return Outcome(OutcomeKind.QUARANTINE, QuarantineReason.UNEXPECTED_ERROR, stage)


def retry_policy_allows(reason: QuarantineReason, policy: RetryPolicy) -> bool:
    """Return whether a rerun under ``policy`` retries a study quarantined for ``reason``."""
    if policy is RetryPolicy.ALL:
        return True
    if policy is RetryPolicy.TRANSIENT:
        return reason in RETRIED_BY_DEFAULT
    return False
