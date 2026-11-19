"""Circuit breaker state machine (ADR 0003, decision 6).

Pure bookkeeping: no I/O, no sleeping, and time comes from an injected clock. The runner reports
every finished study and every failed attempt, and asks ``decision`` what to do next. Three rules:

1. Source-fatal: consecutive ``range_response`` failures with no successful fetch between them.
   Their records are held until a fetch succeeds, and discarded on abort.
2. Source-transient: consecutive ``fetch_retries_exhausted`` failures start an outage. The runner
   pauses and probes until a study gets past the fetch stage, and the breaker aborts once the
   outage has lasted ``max_outage_seconds``.
3. Systematic: consecutive final quarantines of any other reason, or too large a share of final
   quarantines among the finished studies.

Once an abort decision is reached it is sticky.
"""

from collections.abc import Callable
from enum import StrEnum

from ctpa_triage.ingest.outcome import FailedStage, QuarantineReason

SOURCE_FATAL_THRESHOLD = 3
OUTAGE_THRESHOLD = 4
PAUSE_SECONDS = 60.0
SYSTEMATIC_CONSECUTIVE_THRESHOLD = 8
SYSTEMATIC_RATIO = 0.20
SYSTEMATIC_MIN_FINISHED = 50

_SOURCE_REASONS = frozenset(
    {QuarantineReason.RANGE_RESPONSE, QuarantineReason.FETCH_RETRIES_EXHAUSTED}
)


class BreakerDecision(StrEnum):
    """What the runner should do next."""

    CONTINUE = "continue"
    PAUSE_AND_PROBE = "pause_and_probe"
    ABORT_SOURCE_FATAL = "abort_source_fatal"
    ABORT_OUTAGE = "abort_outage"
    ABORT_SYSTEMATIC = "abort_systematic"


class CircuitBreaker[R]:
    """Tracks failures and decides whether to continue, pause or abort the run.

    ``R`` is the type of the quarantine record held while rule 1 is undecided.
    """

    def __init__(self, clock: Callable[[], float], max_outage_seconds: float) -> None:
        self._clock = clock
        self._max_outage_seconds = max_outage_seconds
        self._range_count = 0
        self._exhausted_count = 0
        self._outage_start: float | None = None
        self._consecutive_quarantines = 0
        self._done = 0
        self._quarantined = 0
        self._held: list[R] = []
        self._released: list[R] = []
        self._aborted: BreakerDecision | None = None

    def record_done(self) -> None:
        """Record a successful fetch and a finished study."""
        if self._latched():
            return
        self._fetch_succeeded()
        self._done += 1
        self._consecutive_quarantines = 0
        self._evaluate()

    def record_failure(
        self,
        reason: QuarantineReason,
        stage: FailedStage,
        *,
        final: bool,
        record: R | None = None,
    ) -> None:
        """Record a failed attempt.

        ``final`` is True when the study is quarantined now, and False when the runner requeues
        or retries it. A failure past the fetch stage implies a successful fetch. ``record`` is
        held while rule 1 is undecided, for a ``range_response`` failure at the fetch stage.
        """
        if self._latched():
            return
        at_fetch = stage is FailedStage.FETCH
        if not at_fetch:
            self._fetch_succeeded()
        if at_fetch and reason is QuarantineReason.RANGE_RESPONSE:
            self._range_count += 1
            self._exhausted_count = 0
            if record is not None:
                self._held.append(record)
        elif at_fetch and reason is QuarantineReason.FETCH_RETRIES_EXHAUSTED:
            self._exhausted_count += 1
            if self._exhausted_count >= OUTAGE_THRESHOLD and self._outage_start is None:
                self._outage_start = self._clock()
        else:
            self._exhausted_count = 0
        if final:
            self._quarantined += 1
            if reason not in _SOURCE_REASONS:
                self._consecutive_quarantines += 1
        self._evaluate()

    def take_released(self) -> list[R]:
        """Return the records released by a successful fetch, and clear them."""
        released, self._released = self._released, []
        return released

    def decision(self) -> BreakerDecision:
        """Return the decision. An abort stays the decision once reached."""
        self._evaluate()
        if self._aborted is not None:
            return self._aborted
        if self._outage_start is not None:
            return BreakerDecision.PAUSE_AND_PROBE
        return BreakerDecision.CONTINUE

    def _fetch_succeeded(self) -> None:
        self._range_count = 0
        self._exhausted_count = 0
        self._outage_start = None
        self._released.extend(self._held)
        self._held.clear()

    def _latched(self) -> bool:
        """Latch a time-based abort at the current clock, then report whether one is latched."""
        self._evaluate()
        return self._aborted is not None

    def _evaluate(self) -> None:
        if self._aborted is not None:
            return
        if self._range_count >= SOURCE_FATAL_THRESHOLD:
            self._aborted = BreakerDecision.ABORT_SOURCE_FATAL
        elif self._systematic():
            self._aborted = BreakerDecision.ABORT_SYSTEMATIC
        elif (
            self._outage_start is not None
            and self._clock() - self._outage_start >= self._max_outage_seconds
        ):
            self._aborted = BreakerDecision.ABORT_OUTAGE
        if self._aborted is not None:
            self._held.clear()

    def _systematic(self) -> bool:
        if self._consecutive_quarantines >= SYSTEMATIC_CONSECUTIVE_THRESHOLD:
            return True
        finished = self._done + self._quarantined
        return (
            finished >= SYSTEMATIC_MIN_FINISHED and self._quarantined / finished > SYSTEMATIC_RATIO
        )
