import pytest

from ctpa_triage.ingest.breaker import (
    OUTAGE_THRESHOLD,
    SOURCE_FATAL_THRESHOLD,
    SYSTEMATIC_CONSECUTIVE_THRESHOLD,
    BreakerDecision,
    CircuitBreaker,
)
from ctpa_triage.ingest.outcome import FailedStage, QuarantineReason

RANGE = QuarantineReason.RANGE_RESPONSE
EXHAUSTED = QuarantineReason.FETCH_RETRIES_EXHAUSTED
BAD_DICOM = QuarantineReason.DICOM_PARSE
FETCH = FailedStage.FETCH
DECODE = FailedStage.DECODE
MAX_OUTAGE = 1800.0


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def breaker(clock: FakeClock) -> CircuitBreaker[str]:
    return CircuitBreaker(clock, MAX_OUTAGE)


def _range(breaker: CircuitBreaker[str], count: int, *, record: str | None = None) -> None:
    for _ in range(count):
        breaker.record_failure(RANGE, FETCH, final=True, record=record)


def _exhausted(breaker: CircuitBreaker[str], count: int) -> None:
    for _ in range(count):
        breaker.record_failure(EXHAUSTED, FETCH, final=False)


def _quarantine(breaker: CircuitBreaker[str], count: int) -> None:
    for _ in range(count):
        breaker.record_failure(BAD_DICOM, DECODE, final=True)


def _done(breaker: CircuitBreaker[str], count: int) -> None:
    for _ in range(count):
        breaker.record_done()


def test_constants() -> None:
    assert (SOURCE_FATAL_THRESHOLD, OUTAGE_THRESHOLD, SYSTEMATIC_CONSECUTIVE_THRESHOLD) == (3, 4, 8)


def test_fresh_breaker_continues(breaker: CircuitBreaker[str]) -> None:
    assert breaker.decision() is BreakerDecision.CONTINUE
    assert breaker.take_released() == []


# Rule 1


def test_two_range_responses_continue_and_three_abort(breaker: CircuitBreaker[str]) -> None:
    _range(breaker, 2)
    assert breaker.decision() is BreakerDecision.CONTINUE
    _range(breaker, 1)
    assert breaker.decision() is BreakerDecision.ABORT_SOURCE_FATAL


def test_post_fetch_failure_between_range_responses_resets(breaker: CircuitBreaker[str]) -> None:
    _range(breaker, 2)
    breaker.record_failure(BAD_DICOM, DECODE, final=True)
    _range(breaker, 2)
    assert breaker.decision() is BreakerDecision.CONTINUE
    _range(breaker, 1)
    assert breaker.decision() is BreakerDecision.ABORT_SOURCE_FATAL


def test_record_done_between_range_responses_resets(breaker: CircuitBreaker[str]) -> None:
    _range(breaker, 2)
    breaker.record_done()
    _range(breaker, 2)
    assert breaker.decision() is BreakerDecision.CONTINUE


def test_other_fetch_failure_does_not_reset_range_count(breaker: CircuitBreaker[str]) -> None:
    _range(breaker, 2)
    breaker.record_failure(QuarantineReason.WORKER_CRASH, FETCH, final=False)
    _range(breaker, 1)
    assert breaker.decision() is BreakerDecision.ABORT_SOURCE_FATAL


def test_held_records_are_released_by_a_successful_fetch(breaker: CircuitBreaker[str]) -> None:
    breaker.record_failure(RANGE, FETCH, final=True, record="a")
    breaker.record_failure(RANGE, FETCH, final=True, record="b")
    assert breaker.take_released() == []
    breaker.record_done()
    assert breaker.take_released() == ["a", "b"]
    assert breaker.take_released() == []


def test_post_fetch_failure_releases_held_records(breaker: CircuitBreaker[str]) -> None:
    breaker.record_failure(RANGE, FETCH, final=True, record="a")
    breaker.record_failure(BAD_DICOM, DECODE, final=True)
    assert breaker.take_released() == ["a"]


def test_range_failure_without_record_holds_nothing(breaker: CircuitBreaker[str]) -> None:
    _range(breaker, 1)
    breaker.record_done()
    assert breaker.take_released() == []


def test_held_records_are_discarded_on_abort(breaker: CircuitBreaker[str]) -> None:
    for name in ("a", "b", "c"):
        breaker.record_failure(RANGE, FETCH, final=True, record=name)
    assert breaker.decision() is BreakerDecision.ABORT_SOURCE_FATAL
    breaker.record_done()
    assert breaker.take_released() == []


def test_released_records_before_an_abort_stay_takeable(breaker: CircuitBreaker[str]) -> None:
    breaker.record_failure(RANGE, FETCH, final=True, record="a")
    breaker.record_done()
    _range(breaker, 3)
    assert breaker.decision() is BreakerDecision.ABORT_SOURCE_FATAL
    assert breaker.take_released() == ["a"]


# Rule 2


def test_three_exhausted_continue_and_four_pause(breaker: CircuitBreaker[str]) -> None:
    _exhausted(breaker, OUTAGE_THRESHOLD - 1)
    assert breaker.decision() is BreakerDecision.CONTINUE
    _exhausted(breaker, 1)
    assert breaker.decision() is BreakerDecision.PAUSE_AND_PROBE


def test_another_reason_resets_the_exhausted_count(breaker: CircuitBreaker[str]) -> None:
    _exhausted(breaker, 3)
    _range(breaker, 1)
    _exhausted(breaker, 3)
    assert breaker.decision() is BreakerDecision.CONTINUE


def test_exhausted_at_another_stage_does_not_count(breaker: CircuitBreaker[str]) -> None:
    for _ in range(OUTAGE_THRESHOLD):
        breaker.record_failure(EXHAUSTED, DECODE, final=False)
    assert breaker.decision() is BreakerDecision.CONTINUE


def test_outage_ends_on_success(breaker: CircuitBreaker[str], clock: FakeClock) -> None:
    _exhausted(breaker, 4)
    breaker.record_done()
    assert breaker.decision() is BreakerDecision.CONTINUE
    clock.now += 10 * MAX_OUTAGE
    assert breaker.decision() is BreakerDecision.CONTINUE


def test_outage_ends_on_post_fetch_failure(breaker: CircuitBreaker[str]) -> None:
    _exhausted(breaker, 4)
    breaker.record_failure(BAD_DICOM, DECODE, final=False)
    assert breaker.decision() is BreakerDecision.CONTINUE


def test_range_failure_does_not_end_an_outage(breaker: CircuitBreaker[str]) -> None:
    _exhausted(breaker, 4)
    _range(breaker, 1)
    assert breaker.decision() is BreakerDecision.PAUSE_AND_PROBE


def test_outage_aborts_at_exactly_max_outage_seconds(
    breaker: CircuitBreaker[str], clock: FakeClock
) -> None:
    _exhausted(breaker, 4)
    clock.now += MAX_OUTAGE - 0.5
    assert breaker.decision() is BreakerDecision.PAUSE_AND_PROBE
    clock.now += 0.5
    assert breaker.decision() is BreakerDecision.ABORT_OUTAGE


def test_further_exhaustion_keeps_the_outage_start(
    breaker: CircuitBreaker[str], clock: FakeClock
) -> None:
    _exhausted(breaker, 4)
    clock.now += MAX_OUTAGE / 2
    _exhausted(breaker, 3)
    assert breaker.decision() is BreakerDecision.PAUSE_AND_PROBE
    clock.now += MAX_OUTAGE / 2
    assert breaker.decision() is BreakerDecision.ABORT_OUTAGE


def test_late_record_done_cannot_end_an_expired_outage(
    breaker: CircuitBreaker[str], clock: FakeClock
) -> None:
    _exhausted(breaker, 4)
    clock.now += MAX_OUTAGE
    breaker.record_done()
    assert breaker.decision() is BreakerDecision.ABORT_OUTAGE


def test_abort_is_sticky(breaker: CircuitBreaker[str]) -> None:
    _range(breaker, 3)
    _done(breaker, 5)
    breaker.record_failure(BAD_DICOM, DECODE, final=True)
    assert breaker.decision() is BreakerDecision.ABORT_SOURCE_FATAL


# Rule 3


def test_seven_consecutive_quarantines_continue_and_eight_abort(
    breaker: CircuitBreaker[str],
) -> None:
    _quarantine(breaker, 7)
    assert breaker.decision() is BreakerDecision.CONTINUE
    _quarantine(breaker, 1)
    assert breaker.decision() is BreakerDecision.ABORT_SYSTEMATIC


def test_record_done_resets_the_consecutive_count(breaker: CircuitBreaker[str]) -> None:
    _quarantine(breaker, 7)
    breaker.record_done()
    _quarantine(breaker, 7)
    assert breaker.decision() is BreakerDecision.CONTINUE


def test_source_quarantines_do_not_count_as_consecutive(breaker: CircuitBreaker[str]) -> None:
    _quarantine(breaker, 7)
    breaker.record_failure(EXHAUSTED, FETCH, final=True)
    assert breaker.decision() is BreakerDecision.CONTINUE


def test_post_fetch_failure_does_not_reset_the_consecutive_count(
    breaker: CircuitBreaker[str],
) -> None:
    _quarantine(breaker, 7)
    breaker.record_failure(BAD_DICOM, DECODE, final=False)
    assert breaker.decision() is BreakerDecision.CONTINUE
    _quarantine(breaker, 1)
    assert breaker.decision() is BreakerDecision.ABORT_SYSTEMATIC


def _interleave(breaker: CircuitBreaker[str], done: int, quarantined: int) -> None:
    """Spread the quarantines evenly between the done studies, so no run of 8 builds up."""
    total = done + quarantined
    for index in range(total):
        if (index + 1) * quarantined // total > index * quarantined // total:
            _quarantine(breaker, 1)
        else:
            breaker.record_done()


def test_fifty_finished_with_ten_quarantined_continues(breaker: CircuitBreaker[str]) -> None:
    _interleave(breaker, done=40, quarantined=10)
    assert breaker.decision() is BreakerDecision.CONTINUE


def test_fifty_finished_with_eleven_quarantined_aborts(breaker: CircuitBreaker[str]) -> None:
    _interleave(breaker, done=39, quarantined=11)
    assert breaker.decision() is BreakerDecision.ABORT_SYSTEMATIC


def test_forty_nine_finished_with_twenty_quarantined_continues(
    breaker: CircuitBreaker[str],
) -> None:
    _interleave(breaker, done=29, quarantined=20)
    assert breaker.decision() is BreakerDecision.CONTINUE


def test_final_source_quarantines_count_toward_the_ratio(breaker: CircuitBreaker[str]) -> None:
    _done(breaker, 39)
    for _ in range(11):
        breaker.record_failure(EXHAUSTED, FETCH, final=True)
    assert breaker.decision() is BreakerDecision.ABORT_SYSTEMATIC


def test_non_final_failures_do_not_count(breaker: CircuitBreaker[str]) -> None:
    _done(breaker, 40)
    for _ in range(30):
        breaker.record_failure(BAD_DICOM, DECODE, final=False)
    assert breaker.decision() is BreakerDecision.CONTINUE
    _done(breaker, 10)
    _quarantine(breaker, 1)
    assert breaker.decision() is BreakerDecision.CONTINUE


# Priority


def test_source_fatal_outranks_systematic_on_the_same_event(
    breaker: CircuitBreaker[str],
) -> None:
    _interleave(breaker, done=40, quarantined=8)
    _range(breaker, 2)
    assert breaker.decision() is BreakerDecision.CONTINUE
    _range(breaker, 1)
    assert breaker.decision() is BreakerDecision.ABORT_SOURCE_FATAL


def test_an_expired_outage_is_latched_by_the_next_event(
    breaker: CircuitBreaker[str], clock: FakeClock
) -> None:
    _exhausted(breaker, 4)
    clock.now += MAX_OUTAGE
    _quarantine(breaker, 8)
    assert breaker.decision() is BreakerDecision.ABORT_OUTAGE
