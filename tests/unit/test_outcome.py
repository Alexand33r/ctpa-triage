from concurrent.futures.process import BrokenProcessPool

import pytest

from ctpa_triage.ingest import errors
from ctpa_triage.ingest.outcome import (
    RETRIED_BY_DEFAULT,
    FailedStage,
    Outcome,
    OutcomeKind,
    QuarantineReason,
    RetryPolicy,
    StudyState,
    classify,
    retry_policy_allows,
)
from ctpa_triage.store.volume_store import StoreError

Q = OutcomeKind.QUARANTINE
R = QuarantineReason

# One row per decision 5 error class: (error class, kind, reason).
ROWS: list[tuple[type[Exception], OutcomeKind, QuarantineReason | None]] = [
    (errors.UnsupportedCompressionError, OutcomeKind.ABORT_INPUTS, None),
    (errors.NonContiguousStudyError, OutcomeKind.ABORT_INPUTS, None),
    (errors.InconsistentLabelsError, OutcomeKind.ABORT_INPUTS, None),
    (errors.ConflictingLabelsError, OutcomeKind.ABORT_INPUTS, None),
    (errors.StudySetMismatchError, OutcomeKind.ABORT_INPUTS, None),
    (errors.InsufficientCandidatesError, OutcomeKind.ABORT_INPUTS, None),
    (errors.ContractViolationError, OutcomeKind.ABORT_CONTRACT, None),
    (errors.RangeResponseError, Q, R.RANGE_RESPONSE),
    (errors.RetriesExhaustedError, Q, R.FETCH_RETRIES_EXHAUSTED),
    (errors.ShortBodyError, Q, R.FETCH_RETRIES_EXHAUSTED),
    (errors.LocalHeaderError, Q, R.ZIP_LOCAL_HEADER),
    (errors.CrcMismatchError, Q, R.ZIP_CRC_MISMATCH),
    (errors.InflatedSizeError, Q, R.ZIP_INFLATE),
    (errors.DicomParseError, Q, R.DICOM_PARSE),
    (errors.UnsupportedPixelEncodingError, Q, R.PIXEL_ENCODING),
    (errors.InconsistentSliceGeometryError, Q, R.SLICE_GEOMETRY),
    (errors.UnsupportedOrientationError, Q, R.UNSUPPORTED_ORIENTATION),
    (errors.HuRangeError, Q, R.HU_RANGE),
    (BrokenProcessPool, Q, R.WORKER_CRASH),
]


def _subclasses(cls: type[Exception]) -> list[type[Exception]]:
    found: list[type[Exception]] = []
    for child in cls.__subclasses__():
        found.append(child)
        found.extend(_subclasses(child))
    return found


@pytest.mark.parametrize(("error_type", "kind", "reason"), ROWS)
@pytest.mark.parametrize("stage", list(FailedStage))
def test_classify_table_rows(
    error_type: type[Exception],
    kind: OutcomeKind,
    reason: QuarantineReason | None,
    stage: FailedStage,
) -> None:
    assert classify(error_type(), stage) == Outcome(kind, reason, stage)


def test_every_ingest_error_has_a_specific_outcome() -> None:
    subclasses = _subclasses(errors.IngestError)
    assert errors.ContractViolationError in subclasses
    for error_type in subclasses:
        outcome = classify(error_type(), FailedStage.DECODE)
        assert outcome.reason is not QuarantineReason.UNEXPECTED_ERROR, error_type.__name__


def test_the_rows_cover_every_ingest_error() -> None:
    assert {row[0] for row in ROWS} >= set(_subclasses(errors.IngestError))


def test_subclass_inherits_the_row_of_its_mapped_base() -> None:
    class Custom(errors.CrcMismatchError):
        pass

    assert classify(Custom(), FailedStage.UNZIP) == Outcome(
        Q, R.ZIP_CRC_MISMATCH, FailedStage.UNZIP
    )


@pytest.mark.parametrize("stage", list(FailedStage))
def test_store_error_aborts_as_a_contract_failure(stage: FailedStage) -> None:
    assert classify(StoreError(), stage) == Outcome(OutcomeKind.ABORT_CONTRACT, None, stage)


def test_oserror_at_store_aborts_storage() -> None:
    assert classify(OSError(), FailedStage.STORE) == Outcome(
        OutcomeKind.ABORT_STORAGE, None, FailedStage.STORE
    )


@pytest.mark.parametrize("stage", [FailedStage.FETCH, FailedStage.UNZIP, FailedStage.DECODE])
def test_oserror_outside_store_is_unexpected(stage: FailedStage) -> None:
    assert classify(OSError(), stage) == Outcome(Q, R.UNEXPECTED_ERROR, stage)


def test_oserror_at_preprocess_is_a_preprocess_error() -> None:
    assert classify(OSError(), FailedStage.PREPROCESS).reason is R.PREPROCESS_ERROR


def test_any_exception_at_preprocess_is_a_preprocess_error() -> None:
    assert classify(ValueError(), FailedStage.PREPROCESS) == Outcome(
        Q, R.PREPROCESS_ERROR, FailedStage.PREPROCESS
    )


def test_ingest_error_at_preprocess_keeps_its_own_row() -> None:
    assert classify(errors.HuRangeError(), FailedStage.PREPROCESS).reason is R.HU_RANGE


@pytest.mark.parametrize("error", [ValueError(), RuntimeError(), errors.IngestError()])
def test_other_exceptions_are_unexpected(error: Exception) -> None:
    assert classify(error, FailedStage.DECODE) == Outcome(Q, R.UNEXPECTED_ERROR, FailedStage.DECODE)


def test_broken_pool_at_store_is_a_worker_crash() -> None:
    assert classify(BrokenProcessPool(), FailedStage.STORE).reason is R.WORKER_CRASH


def test_outcome_requires_reason_exactly_for_quarantine() -> None:
    with pytest.raises(ValueError, match="reason"):
        Outcome(Q, None, FailedStage.FETCH)
    with pytest.raises(ValueError, match="reason"):
        Outcome(OutcomeKind.ABORT_STORAGE, R.HU_RANGE, FailedStage.STORE)


def test_enum_members() -> None:
    assert [m.value for m in QuarantineReason] == [
        "range_response",
        "fetch_retries_exhausted",
        "zip_local_header",
        "zip_crc_mismatch",
        "zip_inflate",
        "dicom_parse",
        "pixel_encoding",
        "slice_geometry",
        "unsupported_orientation",
        "hu_range",
        "preprocess_error",
        "worker_crash",
        "unexpected_error",
    ]
    assert [m.value for m in StudyState] == ["done", "quarantined", "pending"]
    assert [m.value for m in FailedStage] == ["fetch", "unzip", "decode", "preprocess", "store"]
    assert [m.value for m in OutcomeKind] == [
        "quarantine",
        "abort_inputs",
        "abort_contract",
        "abort_storage",
    ]
    assert [m.value for m in RetryPolicy] == ["transient", "all", "none"]


def test_retried_by_default_is_the_yes_rows() -> None:
    assert {
        R.RANGE_RESPONSE,
        R.FETCH_RETRIES_EXHAUSTED,
        R.ZIP_LOCAL_HEADER,
        R.ZIP_CRC_MISMATCH,
        R.ZIP_INFLATE,
    } == RETRIED_BY_DEFAULT


@pytest.mark.parametrize("reason", list(QuarantineReason))
@pytest.mark.parametrize("policy", list(RetryPolicy))
def test_retry_policy_truth_table(reason: QuarantineReason, policy: RetryPolicy) -> None:
    expected = {
        RetryPolicy.TRANSIENT: reason in RETRIED_BY_DEFAULT,
        RetryPolicy.ALL: True,
        RetryPolicy.NONE: False,
    }[policy]
    assert retry_policy_allows(reason, policy) is expected
