"""Anatomy filter: down-weight model candidates far from the lung arteries (ADR 0005 addendum).

A clot can only sit inside a pulmonary artery. The rule, its grid and the way the setting is
chosen (on the other four folds only) are fixed in the ADR before any result was looked at.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import nibabel as nib
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from ctpa_triage.clot.data import MODEL_MM, load_prepared, read_folds
from ctpa_triage.clot.froc import (
    FP_LEVELS,
    OPERATING_THRESHOLD,
    Candidates,
    CaseResult,
    evaluate_case,
    find_candidates,
    sensitivity_at,
    summarize,
)

MARGINS_MM = (0.0, 3.0, 6.0, 9.0, 12.0, 18.0)
WEIGHTS = (0.0, 0.25, 0.5)
FOLD_COUNT = 5
PRIMARY = FP_LEVELS[0]


@dataclass(frozen=True)
class Setting:
    """One filter setting. ``weight`` 1.0 means no filter (the baseline)."""

    margin_mm: float
    weight: float

    @property
    def name(self) -> str:
        """Stable key such as ``m6_w0.25``; the baseline is ``baseline``."""
        return "baseline" if self.weight == 1.0 else f"m{self.margin_mm:g}_w{self.weight:g}"


BASELINE = Setting(0.0, 1.0)
SETTINGS = tuple(Setting(m, w) for m in MARGINS_MM for w in WEIGHTS)


def artery_distance(arteries_path: Path) -> NDArray[np.float32]:
    """Distance in mm from every voxel to the nearest lung-artery voxel, in crop (z, y, x) order.

    An empty mask gives an infinite distance everywhere.
    """
    image = nib.Nifti1Image.from_filename(arteries_path)
    mask = np.transpose(np.asanyarray(image.dataobj) > 0, (2, 1, 0))
    if not mask.any():
        return np.full(mask.shape, np.inf, dtype=np.float32)
    return np.asarray(ndimage.distance_transform_edt(~mask, sampling=MODEL_MM), dtype=np.float32)


def filter_candidates(
    candidates: Candidates,
    distance: NDArray[np.float32],
    setting: Setting,
    floor: float = 0.0,
) -> Candidates:
    """Multiply the score of candidates farther than the margin by the weight.

    A candidate's distance is the smallest distance of any of its voxels to the arteries.
    Components whose weighted score is not above ``floor`` are removed and labels renumbered.
    """
    count = len(candidates.scores)
    if count == 0:
        return candidates
    nearest = np.atleast_1d(
        ndimage.minimum(distance, candidates.labels, index=np.arange(1, count + 1))
    )
    scores = np.where(
        nearest <= setting.margin_mm, candidates.scores, candidates.scores * setting.weight
    )
    keep = np.flatnonzero(scores > floor) + 1
    remap = np.zeros(count + 1, dtype=np.int32)
    remap[keep] = np.arange(1, len(keep) + 1, dtype=np.int32)
    return Candidates(remap[candidates.labels], scores[keep - 1])


def case_results(
    prep_dir: Path, pred_dir: Path, vessels_dir: Path, case_id: str
) -> dict[str, CaseResult]:
    """Return the detection facts of one scan under the baseline and every setting."""
    case = load_prepared(prep_dir, case_id)
    with np.load(pred_dir / f"{case_id}.npz") as archive:
        probability = archive["probability"].astype(np.float32)
    distance = artery_distance(vessels_dir / f"seg_{case_id}" / "lung_arteries.nii.gz")
    candidates = find_candidates(probability)
    operating = find_candidates(probability, OPERATING_THRESHOLD)
    results = {}
    for setting in (BASELINE, *SETTINGS):
        results[setting.name] = evaluate_case(
            case_id,
            case.labels,
            filter_candidates(candidates, distance, setting),
            filter_candidates(operating, distance, setting, OPERATING_THRESHOLD),
            case.lost_clots,
            case.clot_volume_mm3,
        )
    return results


def choose_setting(others: dict[str, list[CaseResult]]) -> Setting:
    """Pick the setting with the best sensitivity at 1 FP per scan on ``others``.

    Ties go to the larger margin, then the larger weight (the weaker filter).
    """
    best = max(
        SETTINGS,
        key=lambda s: (sensitivity_at(others[s.name], PRIMARY), s.margin_mm, s.weight),
    )
    return best


def compare_folds(
    results: dict[str, dict[str, CaseResult]], folds: dict[str, int]
) -> list[dict[str, Any]]:
    """Per test fold: the chosen setting and the old and new summaries.

    ``results[setting_name][case_id]`` holds every scan's facts. The setting for fold k is chosen
    on the scans of the other four folds only.
    """
    rows: list[dict[str, Any]] = []
    for fold in range(FOLD_COUNT):
        others = {
            name: [r for c, r in per.items() if folds[c] != fold] for name, per in results.items()
        }
        test = {
            name: [r for c, r in per.items() if folds[c] == fold] for name, per in results.items()
        }
        chosen = choose_setting(others)
        rows.append(
            {
                "fold": fold,
                "setting": chosen.name,
                "margin_mm": chosen.margin_mm,
                "weight": chosen.weight,
                "old": summarize(test[BASELINE.name]),
                "new": summarize(test[chosen.name]),
            }
        )
    return rows


def run_comparison(derived_root: Path, prep_dir: Path, pred_dir: Path, folds_path: Path) -> Path:
    """Score every scan under every setting, compare per fold and write ``anatomy.json``."""
    folds = read_folds(folds_path)
    vessels = derived_root / "vessels"
    per_setting: dict[str, dict[str, CaseResult]] = {}
    for case_id in sorted(folds):
        for name, result in case_results(prep_dir, pred_dir, vessels, case_id).items():
            per_setting.setdefault(name, {})[case_id] = result
    rows = compare_folds(per_setting, folds)
    path = derived_root / "results" / "anatomy.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return path


def build_report(rows: list[dict[str, Any]]) -> str:
    """Render the paired per-fold comparison as markdown (aggregates only)."""
    lines = [
        "# Results: anatomy filter",
        "",
        "Protocol: `docs/decisions/0005-clot-localization.md`, addendum written before any result.",
        "Each fold's setting was chosen on the other four folds only. Sensitivity per marked clot",
        "at 1, 2 and 4 false positives per scan; old is the unfiltered model.",
        "",
        "| Fold | Setting | Old at 1 FP | New at 1 FP | Difference |",
        "|---|---|---|---|---|",
    ]
    differences = []
    for row in rows:
        old, new = row["old"], row["new"]
        difference = new["sensitivity_at_1_fp"] - old["sensitivity_at_1_fp"]
        differences.append(difference)
        lines.append(
            f"| {row['fold']} | margin {row['margin_mm']:g} mm, weight {row['weight']:g} | "
            f"{old['sensitivity_at_1_fp']:.3f} | {new['sensitivity_at_1_fp']:.3f} | "
            f"{difference:+.3f} |"
        )
    improved = sum(d > 0 for d in differences)
    lines += [
        "",
        f"Mean paired difference at 1 FP per scan: {mean(differences):+.3f}; "
        f"{improved} of {len(differences)} folds improve.",
    ]
    for level in FP_LEVELS:
        key = f"sensitivity_at_{level}_fp"
        old_mean = mean(r["old"][key] for r in rows)
        new_mean = mean(r["new"][key] for r in rows)
        lines.append(f"- At {level} FP per scan: old {old_mean:.3f}, new {new_mean:.3f}.")
    old_dice = mean(r["old"]["mean_dice"] for r in rows)
    new_dice = mean(r["new"]["mean_dice"] for r in rows)
    lines.append(f"- Dice of detected clots: old {old_dice:.3f}, new {new_dice:.3f}.")
    return "\n".join(lines) + "\n"
