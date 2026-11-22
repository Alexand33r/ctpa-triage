"""Progress line and final summary of an ingestion run, as text.

ADR 0003 decision 10. ``ProgressReporter`` turns the runner's progress snapshots into one line
each. ``summary_lines`` formats counts from the manifest and reads only the columns ``state``,
``quarantine_reason``, ``group``, ``mask_status`` and ``stored_bytes``, so it can never print a
study key or a study id.
"""

from collections.abc import Callable

import pandas as pd

from ctpa_triage.ingest.outcome import StudyState
from ctpa_triage.ingest.runner import ProgressSnapshot
from ctpa_triage.ingest.subset import GROUPS

SUMMARY_COLUMNS = ("state", "quarantine_reason", "group", "mask_status", "stored_bytes")
FULL_RUN_STUDIES = 7279
BYTES_PER_MB = 1e6
SECONDS_PER_HOUR = 3600
SECONDS_PER_MINUTE = 60


def format_duration(seconds: float) -> str:
    """Format a non-negative duration as H:MM:SS, rounded to the nearest second."""
    minutes, secs = divmod(round(seconds), SECONDS_PER_MINUTE)
    hours, minutes = divmod(minutes, SECONDS_PER_MINUTE)
    return f"{hours}:{minutes:02d}:{secs:02d}"


class ProgressReporter:
    """Write one progress line per runner snapshot.

    Create it right before the run: the start time is taken at construction. The ETA uses only
    studies finished since the first snapshot, because ``done`` also counts studies published by
    earlier runs. It counts every pending study of the subset, so with ``--limit`` it overstates.
    """

    def __init__(self, clock: Callable[[], float], write: Callable[[str], None]) -> None:
        self._clock = clock
        self._write = write
        self._start = clock()
        self._baseline: tuple[float, int] | None = None

    def __call__(self, snapshot: ProgressSnapshot) -> None:
        """Write the progress line for ``snapshot``."""
        now = self._clock()
        if self._baseline is None:
            self._baseline = (now, snapshot.done)
        baseline_time, baseline_done = self._baseline
        elapsed = now - self._start
        mb_per_s = snapshot.fetched_bytes / BYTES_PER_MB / elapsed if elapsed > 0 else 0.0
        interval = now - baseline_time
        rate = (snapshot.done - baseline_done) / interval if interval > 0 else 0.0
        eta = format_duration(snapshot.pending / rate) if rate > 0 else "unknown"
        self._write(
            f"progress: done {snapshot.done} | quarantined {snapshot.quarantined} | "
            f"pending {snapshot.pending} | {mb_per_s:.1f} MB/s | ETA {eta}"
        )


def summary_lines(manifest: pd.DataFrame) -> list[str]:
    """Format the final counts of a manifest: states, quarantine reasons, masks and bytes."""
    states = manifest["state"]
    lines = ["Studies per state:"]
    for state in StudyState:
        lines.append(f"  {state}: {int((states == state).sum()):,}")

    lines.append("Quarantined studies per reason:")
    reasons = manifest.loc[states == StudyState.QUARANTINED, "quarantine_reason"]
    for reason, count in sorted(reasons.value_counts().items()):
        lines.append(f"  {reason}: {int(count):,}")

    done = manifest[states == StudyState.DONE]
    lines.append("Done studies per label group and mask status:")
    for group in GROUPS:
        statuses = done.loc[done["group"] == group, "mask_status"]
        for status, count in sorted(statuses.value_counts().items()):
            lines.append(f"  {group}, {status}: {int(count):,}")

    stored = done["stored_bytes"].dropna()
    lines.append(f"Stored bytes of done studies: {int(stored.sum()):,}")
    projection = "n/a" if stored.empty else f"{round(stored.mean() * FULL_RUN_STUDIES):,}"
    lines.append(f"Projected stored bytes for {FULL_RUN_STUDIES:,} studies: {projection}")
    return lines
