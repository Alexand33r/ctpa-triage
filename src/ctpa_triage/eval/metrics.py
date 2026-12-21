"""Test metrics, bootstrap intervals and the failure breakdown (ADR 0004, decision 7)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

TARGET_SENSITIVITY = 0.90
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
THICKNESS_EDGES = (1.0, 2.5)
TOP_KERNELS = 8
OTHER = "other"
UNKNOWN = "unknown"
METRIC_NAMES = ("auroc", "auprc", "specificity_at_90_sensitivity", "brier")

Floats = NDArray[np.float64]
Labels = NDArray[np.int64]


@dataclass(frozen=True)
class Interval:
    """A point estimate with a 95% percentile bootstrap interval."""

    value: float
    low: float
    high: float


def threshold_at_sensitivity(labels: Labels, scores: Floats, sensitivity: float) -> float:
    """Return the highest score threshold whose sensitivity reaches ``sensitivity``."""
    _, tpr, thresholds = roc_curve(labels, scores)
    return float(thresholds[int(np.argmax(tpr >= sensitivity))])


def specificity_at_sensitivity(labels: Labels, scores: Floats, sensitivity: float) -> float:
    """Return the specificity at the first point of the ROC curve that reaches ``sensitivity``."""
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(1.0 - fpr[int(np.argmax(tpr >= sensitivity))])


def point_metrics(labels: Labels, scores: Floats) -> dict[str, float]:
    """Return the four headline metrics."""
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "specificity_at_90_sensitivity": specificity_at_sensitivity(
            labels, scores, TARGET_SENSITIVITY
        ),
        "brier": float(brier_score_loss(labels, scores)),
    }


def bootstrap_metrics(
    labels: Labels,
    scores: Floats,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Interval]:
    """Return each metric with a 95% percentile interval over resampled studies.

    A resample that holds one class only is redrawn.
    """
    rng = np.random.default_rng(seed)
    draws: list[dict[str, float]] = []
    while len(draws) < resamples:
        index = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[index])) == 2:
            draws.append(point_metrics(labels[index], scores[index]))
    estimate = point_metrics(labels, scores)
    result: dict[str, Interval] = {}
    for name in METRIC_NAMES:
        values = np.array([draw[name] for draw in draws])
        low, high = np.percentile(values, [2.5, 97.5])
        result[name] = Interval(estimate[name], float(low), float(high))
    return result


def thickness_bin(thickness_mm: float | None) -> str:
    """Return the slice-thickness bin of ADR 0004."""
    if thickness_mm is None or np.isnan(thickness_mm):
        return UNKNOWN
    if thickness_mm <= THICKNESS_EDGES[0]:
        return "<=1.0 mm"
    if thickness_mm <= THICKNESS_EDGES[1]:
        return ">1.0 to 2.5 mm"
    return ">2.5 mm"


def top_kernels(kernels: pd.Series, count: int = TOP_KERNELS) -> list[str]:
    """Return the ``count`` most common kernels."""
    return [str(name) for name in kernels.dropna().value_counts().index[:count]]


def pooled_kernel(kernels: pd.Series, keep: list[str]) -> pd.Series:
    """Return kernels in ``keep`` unchanged, others as ``other`` and missing as ``unknown``."""
    return kernels.map(lambda name: UNKNOWN if pd.isna(name) else (name if name in keep else OTHER))


def breakdown(frame: pd.DataFrame, by: str, threshold: float) -> pd.DataFrame:
    """Return per-subgroup counts, sensitivity and specificity at ``threshold``, and AUROC.

    ``frame`` needs ``label``, ``score`` and the column ``by``. The AUROC is ``NaN`` when a
    subgroup holds one class only; sensitivity or specificity is ``NaN`` for an empty class.
    """
    rows = []
    for name, part in frame.groupby(by, sort=True):
        positives = part[part["label"] == 1]
        negatives = part[part["label"] == 0]
        both = len(positives) > 0 and len(negatives) > 0
        rows.append(
            {
                "subgroup": str(name),
                "studies": len(part),
                "positives": len(positives),
                "sensitivity": float((positives["score"] >= threshold).mean())
                if len(positives)
                else float("nan"),
                "specificity": float((negatives["score"] < threshold).mean())
                if len(negatives)
                else float("nan"),
                "auroc": float(roc_auc_score(part["label"], part["score"]))
                if both
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)
