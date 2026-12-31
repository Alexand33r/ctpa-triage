"""Whole-number results for the page and the video, computed from the result files.

Every number shown to the public comes from here: per marked clot found or missed at the
operating point (the threshold of each fold's model comes from that model's own validation
scans), the false alarms actually observed at it, and the sensitivity against false alarms for
every fold (undefined, NaN, beyond the false alarm rate a fold's curve reaches).
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ctpa_triage.clot.froc import CaseResult, froc_curve

OPERATING_FP = 1.0
FOLD_COUNT = 5
GRID = np.linspace(0.0, 4.0, 81)


@dataclass(frozen=True)
class ClotOutcome:
    """One marked clot: its size in mm3, where it sits and whether the model found it."""

    case_id: str
    volume_mm3: float
    central: bool
    found: bool


@dataclass(frozen=True)
class Headline:
    """Pooled outcomes at the operating point plus the FROC curve of each fold."""

    clots: list[ClotOutcome]
    false_alarms: int
    scans: int
    small_below_mm3: float
    large_above_mm3: float
    froc: list[NDArray[np.float64]]

    @property
    def found(self) -> int:
        """Marked clots the model found."""
        return sum(c.found for c in self.clots)

    @property
    def fp_per_scan(self) -> float:
        """False alarms per scan at the operating point."""
        return self.false_alarms / self.scans

    def group_of(self, clot: ClotOutcome) -> str:
        """Size group of one clot: small, medium or large."""
        if clot.volume_mm3 < self.small_below_mm3:
            return "small"
        return "large" if clot.volume_mm3 > self.large_above_mm3 else "medium"

    def group(self, name: str) -> tuple[int, int]:
        """Return (found, total) for a size group or ``central`` / ``peripheral``."""
        tests: dict[str, Callable[[ClotOutcome], bool]] = {
            "small": lambda c: c.volume_mm3 < self.small_below_mm3,
            "large": lambda c: c.volume_mm3 > self.large_above_mm3,
            "medium": lambda c: self.small_below_mm3 <= c.volume_mm3 <= self.large_above_mm3,
            "central": lambda c: c.central,
            "peripheral": lambda c: not c.central,
        }
        chosen = [c for c in self.clots if tests[name](c)]
        return sum(c.found for c in chosen), len(chosen)


def compute(
    results: list[CaseResult], folds: dict[str, int], thresholds: dict[int, float]
) -> Headline:
    """Pool the outcomes of all test scans, each fold at its model's own ``thresholds`` entry."""
    clots: list[ClotOutcome] = []
    false_alarms = 0
    curves = []
    for fold in range(FOLD_COUNT):
        test = [r for r in results if folds[r.case_id] == fold]
        threshold = thresholds[fold]
        for result in test:
            for score, volume, central in zip(
                result.clot_scores, result.clot_volumes_mm3, result.clot_central, strict=True
            ):
                clots.append(
                    ClotOutcome(
                        result.case_id, volume, central, score is not None and score >= threshold
                    )
                )
            false_alarms += sum(s >= threshold for s in result.fp_scores)
        per_scan, sensitivity = froc_curve(test)
        order = np.argsort(per_scan, kind="stable")
        # No extrapolation: beyond the false alarm rates this fold's curve reaches it is undefined.
        curves.append(
            np.interp(GRID, per_scan[order], sensitivity[order], left=np.nan, right=np.nan)
        )
    volumes = [c.volume_mm3 for c in clots]
    low, high = np.percentile(volumes, [100 / 3, 200 / 3])
    return Headline(clots, false_alarms, len(results), float(low), float(high), curves)


def select_cases(head: Headline, minimum_clots: int = 3) -> list[str]:
    """Pick the featured scans by a written rule, not by looks.

    Among scans with at least ``minimum_clots`` marked clots, take the scans whose per-scan
    sensitivity at the operating point is closest to the median, then the 25th and the 75th
    percentile. The first is the film's main scan; the others always include misses.
    """
    per_scan: dict[str, list[bool]] = {}
    for clot in head.clots:
        per_scan.setdefault(clot.case_id, []).append(clot.found)
    scores = {c: sum(f) / len(f) for c, f in per_scan.items() if len(f) >= minimum_clots}
    values = np.array(list(scores.values()))
    chosen: list[str] = []
    for percentile in (50, 25, 75):
        target = np.percentile(values, percentile)
        for case_id, _value in sorted(
            scores.items(), key=lambda item: (abs(item[1] - target), item[0])
        ):
            if case_id not in chosen:
                chosen.append(case_id)
                break
    return chosen


def load_results(results_dir: Path, method: str = "model") -> list[CaseResult]:
    """Read every fold's saved detection results of ``method``."""
    cases = []
    for fold in range(FOLD_COUNT):
        payload = json.loads((results_dir / method / f"fold{fold}.json").read_text())
        cases += [CaseResult(**case) for case in payload["cases"]]
    return cases
