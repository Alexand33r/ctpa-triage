"""Clot candidates, the detection rule and the FROC summary (ADR 0005, decisions 4 to 6)."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

# Scores are logits (ADR 0005, third addendum): probability 0.2 is logit -1.386, 0.5 is logit 0.
CANDIDATE_THRESHOLD = float(np.log(0.2 / 0.8))
OPERATING_THRESHOLD = 0.0
MIN_VOXELS = 3
CENTRAL_RADIUS = 0.5
FP_LEVELS = (1, 2, 4)
_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


@dataclass(frozen=True)
class Candidates:
    """Connected components of a logit volume: label image and one score each."""

    labels: NDArray[np.int32]
    scores: NDArray[np.float64]


@dataclass(frozen=True)
class CaseResult:
    """Detection facts of one scan: best candidate score per clot and false positive scores.

    ``clot_scores`` has one entry per reference clot, ``None`` for a missed or lost clot.
    ``dice`` holds the Dice of every clot that is detected at the operating threshold.
    """

    case_id: str
    clot_ids: list[int]
    clot_scores: list[float | None]
    clot_volumes_mm3: list[float]
    clot_central: list[bool]
    fp_scores: list[float]
    dice: list[float]


def find_candidates(
    logits: NDArray[np.float32],
    threshold: float = CANDIDATE_THRESHOLD,
    min_voxels: int = MIN_VOXELS,
) -> Candidates:
    """Group voxels above ``threshold`` into 26-connected components of at least ``min_voxels``.

    The score of a component is its maximum logit. Labels are consecutive from 1.
    """
    labels, count = ndimage.label(logits > threshold, structure=_CONNECTIVITY)
    if count == 0:
        return Candidates(labels.astype(np.int32), np.zeros(0))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = np.flatnonzero(sizes >= min_voxels)
    keep = keep[keep > 0]
    remap = np.zeros(count + 1, dtype=np.int32)
    remap[keep] = np.arange(1, len(keep) + 1, dtype=np.int32)
    maxima = ndimage.maximum(logits, labels, index=keep)
    return Candidates(remap[labels], np.atleast_1d(np.asarray(maxima, dtype=np.float64)))


def evaluate_case(
    case_id: str,
    reference: NDArray[np.uint8],
    candidates: Candidates,
    operating: Candidates,
    lost: list[int],
    volumes_mm3: dict[int, float],
) -> CaseResult:
    """Apply the detection rule to one scan.

    Every reference clot, including ``lost`` ones, is listed. A clot is detected by the highest
    scoring candidate that overlaps it. A candidate overlapping no clot is a false positive. The
    Dice of a clot uses the ``operating`` candidates (logit above ``OPERATING_THRESHOLD``).
    """
    clot_ids = sorted({*(int(v) for v in np.unique(reference) if v), *lost})
    hit_scores: dict[int, float] = {}
    overlapping: set[int] = set()
    for clot in clot_ids:
        touching = np.unique(candidates.labels[reference == clot])
        touching = touching[touching > 0]
        overlapping.update(int(v) for v in touching)
        if len(touching):
            hit_scores[clot] = float(candidates.scores[touching - 1].max())
    fp_scores = [
        float(score)
        for index, score in enumerate(candidates.scores, start=1)
        if index not in overlapping
    ]
    dice = []
    for clot in clot_ids:
        if clot in lost:
            continue
        clot_mask = reference == clot
        touching = np.unique(operating.labels[clot_mask])
        touching = touching[touching > 0]
        if len(touching) == 0:
            continue
        predicted = np.isin(operating.labels, touching)
        dice.append(
            2.0 * float((predicted & clot_mask).sum()) / float(predicted.sum() + clot_mask.sum())
        )
    return CaseResult(
        case_id,
        clot_ids,
        [hit_scores.get(clot) for clot in clot_ids],
        [volumes_mm3.get(clot, 0.0) for clot in clot_ids],
        [is_central(reference, clot) for clot in clot_ids],
        fp_scores,
        dice,
    )


def strict_hits(
    reference: NDArray[np.uint8],
    candidates: Candidates,
    threshold: float,
    min_coverage: float,
) -> dict[int, bool]:
    """For each reference clot, is it covered by one candidate at or above ``threshold``?

    A clot counts when a single candidate scoring at least ``threshold`` contains at least
    ``min_coverage`` of the clot's voxels. This is stricter than the detection rule, which needs
    only one overlapping voxel.
    """
    qualifying = np.flatnonzero(candidates.scores >= threshold) + 1
    outcome: dict[int, bool] = {}
    for clot in (int(v) for v in np.unique(reference) if v):
        mask = reference == clot
        inside = candidates.labels[mask]
        counts = np.bincount(inside[np.isin(inside, qualifying)], minlength=1)
        outcome[clot] = bool(counts.max() / mask.sum() >= min_coverage)
    return outcome


def is_central(reference: NDArray[np.uint8], clot: int) -> bool:
    """True when the clot centroid lies within half of the lung crop's half-extent of its centre.

    A clot that vanished in resampling has no centroid and counts as peripheral.
    """
    mask = reference == clot
    if not mask.any():
        return False
    half = (np.array(reference.shape) - 1) / 2.0
    offset = (np.array(ndimage.center_of_mass(mask)) - half) / half
    return bool(np.linalg.norm(offset) < CENTRAL_RADIUS)


def _threshold_grid(hits: NDArray[np.float64], fps: NDArray[np.float64]) -> NDArray[np.float64]:
    """Every distinct score plus one value above all of them (nothing is called positive there).

    Scores are logits, so they are not bounded by 1. Minus infinity (a filter weight of 0)
    is kept as a threshold but never sets the sentinel.
    """
    scores = np.concatenate([hits, fps])
    finite = scores[np.isfinite(scores)]
    top = float(finite.max()) + 1.0 if len(finite) else 1.0
    return np.unique(np.concatenate([scores, [top]]))


def froc_curve(results: list[CaseResult]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(false positives per scan, sensitivity)`` over every score threshold."""
    total = sum(len(result.clot_ids) for result in results)
    hits = np.array([s for r in results for s in r.clot_scores if s is not None])
    fps = np.array([s for r in results for s in r.fp_scores])
    thresholds = _threshold_grid(hits, fps)[::-1]
    sensitivity = np.array([(hits >= t).sum() / max(total, 1) for t in thresholds])
    per_scan = np.array([(fps >= t).sum() / len(results) for t in thresholds])
    return per_scan, sensitivity


def sensitivity_at(results: list[CaseResult], fp_per_scan: float) -> float:
    """Return the best sensitivity with at most ``fp_per_scan`` false positives per scan."""
    per_scan, sensitivity = froc_curve(results)
    allowed = per_scan <= fp_per_scan
    return float(sensitivity[allowed].max()) if allowed.any() else 0.0


def threshold_at(results: list[CaseResult], fp_per_scan: float) -> float:
    """Return the lowest score threshold that keeps false positives within ``fp_per_scan``."""
    fps = np.array([score for result in results for score in result.fp_scores])
    hits = np.array([s for r in results for s in r.clot_scores if s is not None])
    candidates = _threshold_grid(hits, fps)
    allowed = [t for t in candidates if (fps >= t).sum() / len(results) <= fp_per_scan]
    return float(min(allowed))


def summarize(results: list[CaseResult]) -> dict[str, float]:
    """Return sensitivity at each FP level, the mean Dice of detected clots and the counts."""
    dice = [value for result in results for value in result.dice]
    summary = {f"sensitivity_at_{level}_fp": sensitivity_at(results, level) for level in FP_LEVELS}
    summary["mean_dice"] = float(np.mean(dice)) if dice else 0.0
    summary["clots"] = float(sum(len(result.clot_ids) for result in results))
    summary["scans"] = float(len(results))
    return summary
