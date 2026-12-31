"""The joining experiment (ADR 0006) in plain words, for the film and the page.

Only the aggregate result file is read: no image, study id or per-study score of RSPECT.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from ctpa_triage.eval.joint import result_path
from ctpa_triage.eval.layout import EvalLayout

CHANCE = 0.5
WEAK_BELOW = 0.7
MODERATE_BELOW = 0.8


@dataclass(frozen=True)
class JointSummary:
    """The aggregates of the one test of the clot model on RSPECT."""

    studies: int
    positives: int
    auroc: float
    low: float
    high: float
    difference_low: float
    difference_high: float
    baseline_auroc: float
    alarms_per_negative_scan: float

    @property
    def score_text(self) -> str:
        """The AUROC with its 95% interval, plain words first."""
        return f"Sorting score (AUROC) {self.auroc:.2f}, range {self.low:.2f} to {self.high:.2f}."

    @property
    def verdict(self) -> str:
        """How good that is, said plainly."""
        if self.low <= CHANCE:
            return "That is not clearly better than chance."
        if self.auroc < WEAK_BELOW:
            return "That is low: too weak to sort patients."
        if self.auroc < MODERATE_BELOW:
            return "That is moderate, not good enough for patients."
        return "A useful signal, not tested for patient care."

    @property
    def comparison(self) -> str:
        """The paired difference to the first RSPECT baseline."""
        baseline = f"the first baseline ({self.baseline_auroc:.2f})"
        if self.difference_low > 0:
            return f"Better than {baseline}."
        if self.difference_high < 0:
            return f"Worse than {baseline}."
        return f"No clear difference from {baseline}."

    @property
    def alarm_text(self) -> str:
        """False alarms on scans without a pulmonary embolism."""
        return f"Scans without a clot: {self.alarms_per_negative_scan:.1f} false alarms each."


def read_joint(data_dir: Path) -> JointSummary | None:
    """Read the aggregate result, or ``None`` while the experiment has not been scored."""
    path = result_path(EvalLayout.at(data_dir))
    if not path.is_file():
        return None
    result = json.loads(path.read_text())
    auroc = result["metrics"]["auroc"]
    difference = result["metrics"]["auroc_minus_baseline"]
    return JointSummary(
        int(result["studies"]),
        int(result["positives"]),
        float(auroc["value"]),
        float(auroc["low"]),
        float(auroc["high"]),
        float(difference["low"]),
        float(difference["high"]),
        float(result["baseline_auroc"]),
        float(result["alarms_per_negative_scan"]),
    )
