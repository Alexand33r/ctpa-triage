"""Anatomy filter: down-weight model candidates far from the lung arteries (ADR 0005 addendum).

A clot can only sit inside a pulmonary artery. The rule, its grid and the way the setting is
chosen (on the model's own validation scans only) are fixed in the ADR before any result.
"""

import json
from dataclasses import asdict, dataclass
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
    strict_hits,
    summarize,
    threshold_at,
)
from ctpa_triage.clot.run import STRICT_COVERAGE, Derived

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


def artery_distance(
    arteries_path: Path, shape: tuple[int, int, int] | None = None
) -> NDArray[np.float32]:
    """Distance in mm from every voxel to the nearest lung-artery voxel, in crop (z, y, x) order.

    The segmentation ran on the 1.5 mm crop written by ``write_hu_crop``, so it must share its
    grid. When ``shape`` (the crop's z, y, x shape) is given it is checked, and so is the voxel
    size of the file.

    An empty mask gives an infinite distance everywhere.

    Raises:
        ValueError: the mask does not have the crop's shape or a 1.5 mm voxel grid.
    """
    image = nib.Nifti1Image.from_filename(arteries_path)
    mask = np.transpose(np.asanyarray(image.dataobj) > 0, (2, 1, 0))
    if shape is not None and mask.shape != shape:
        raise ValueError(f"{arteries_path.parent.name}: artery mask {mask.shape} != crop {shape}")
    if not np.allclose(np.abs(np.diag(image.affine)[:3]), MODEL_MM) or not np.allclose(
        image.affine[:3, :3], np.diag(np.diag(image.affine)[:3])
    ):
        raise ValueError(f"{arteries_path.parent.name}: artery mask is not on the 1.5 mm crop grid")
    if not mask.any():
        return np.full(mask.shape, np.inf, dtype=np.float32)
    return np.asarray(ndimage.distance_transform_edt(~mask, sampling=MODEL_MM), dtype=np.float32)


def filter_candidates(
    candidates: Candidates,
    distance: NDArray[np.float32],
    setting: Setting,
    floor: float = -np.inf,
) -> Candidates:
    """Multiply the odds of candidates farther than the margin by the weight.

    That adds the log of the weight to the logit, so a weight of 0 removes them.

    A candidate's distance is the smallest distance of any of its voxels to the arteries.
    Components whose weighted score is not above ``floor`` are removed and labels renumbered.
    """
    count = len(candidates.scores)
    if count == 0:
        return candidates
    nearest = np.atleast_1d(
        ndimage.minimum(distance, candidates.labels, index=np.arange(1, count + 1))
    )
    penalty = np.log(setting.weight) if setting.weight > 0 else -np.inf
    scores = np.where(nearest <= setting.margin_mm, candidates.scores, candidates.scores + penalty)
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
        logits = archive["logit"].astype(np.float32)
    distance = artery_distance(
        vessels_dir / f"seg_{case_id}" / "lung_arteries.nii.gz", case.image.shape
    )
    candidates = find_candidates(logits)
    operating = find_candidates(logits, OPERATING_THRESHOLD)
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


def choose_setting(validation: dict[str, list[CaseResult]]) -> Setting:
    """Pick the setting with the best sensitivity at 1 FP per scan on a model's validation scans.

    Ties go to the larger margin, then the larger weight (the weaker filter).
    """
    return max(
        SETTINGS,
        key=lambda s: (sensitivity_at(validation[s.name], PRIMARY), s.margin_mm, s.weight),
    )


def operating_point(validation: list[CaseResult], test: list[CaseResult]) -> dict[str, float]:
    """Clots found and false alarms per scan on ``test`` at the threshold set on ``validation``."""
    threshold = threshold_at(validation, PRIMARY)
    scores = [s for r in test for s in r.clot_scores]
    return {
        "threshold": threshold,
        "found": float(sum(s is not None and s >= threshold for s in scores)),
        "clots": float(len(scores)),
        "fp_per_scan": sum(s >= threshold for r in test for s in r.fp_scores) / len(test),
    }


def compare_folds(
    test: dict[str, dict[str, CaseResult]],
    validation: dict[int, dict[str, dict[str, CaseResult]]],
    folds: dict[str, int],
) -> list[dict[str, Any]]:
    """Per test fold: the chosen setting and the old and new results.

    ``test[setting][case_id]`` holds every scan's facts from the model that never saw it;
    ``validation[fold][setting][case_id]`` the facts of the validation scans of fold k's model.
    The setting and the threshold for fold k are chosen on those validation scans only.
    """
    rows: list[dict[str, Any]] = []
    for fold in range(FOLD_COUNT):
        val = {name: list(per.values()) for name, per in validation[fold].items()}
        own = {name: [r for c, r in per.items() if folds[c] == fold] for name, per in test.items()}
        chosen = choose_setting(val)
        rows.append(
            {
                "fold": fold,
                "setting": chosen.name,
                "margin_mm": chosen.margin_mm,
                "weight": chosen.weight,
                "old": summarize(own[BASELINE.name]),
                "new": summarize(own[chosen.name]),
                "old_operating": operating_point(val[BASELINE.name], own[BASELINE.name]),
                "new_operating": operating_point(val[chosen.name], own[chosen.name]),
            }
        )
    return rows


def run_comparison(derived: Derived) -> Path:
    """Score every scan under every setting, compare per fold and write ``anatomy.json``."""
    folds = read_folds(derived.folds)
    vessels = derived.root / "vessels"
    test: dict[str, dict[str, CaseResult]] = {}
    for case_id in sorted(folds):
        for name, result in case_results(derived.prep, derived.pred, vessels, case_id).items():
            test.setdefault(name, {})[case_id] = result
    validation: dict[int, dict[str, dict[str, CaseResult]]] = {}
    for fold in range(FOLD_COUNT):
        directory = derived.pred / "val" / f"fold{fold}"
        for path in sorted(directory.glob("*.npz")):
            for name, result in case_results(derived.prep, directory, vessels, path.stem).items():
                validation.setdefault(fold, {}).setdefault(name, {})[path.stem] = result
    rows = compare_folds(test, validation, folds)
    for row in rows:
        setting = Setting(row["margin_mm"], row["weight"])
        ids = sorted(c for c, f in folds.items() if f == row["fold"])
        row["cases"] = [asdict(test[setting.name][c]) for c in ids]
        row["strict_found"] = sum(
            _strict(derived, vessels, c, setting, row["new_operating"]["threshold"]) for c in ids
        )
    path = derived.results / "anatomy.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows))
    return path


def _strict(
    derived: Derived, vessels: Path, case_id: str, setting: Setting, threshold: float
) -> int:
    """Clots of one test scan covered for at least 10% by one filtered candidate."""
    case = load_prepared(derived.prep, case_id)
    with np.load(derived.pred / f"{case_id}.npz") as archive:
        logits = archive["logit"].astype(np.float32)
    distance = artery_distance(
        vessels / f"seg_{case_id}" / "lung_arteries.nii.gz", case.image.shape
    )
    filtered = filter_candidates(find_candidates(logits), distance, setting)
    return sum(strict_hits(case.labels, filtered, threshold, STRICT_COVERAGE).values())


@dataclass(frozen=True)
class FinalSystem:
    """The model with the anatomy filter, when the written rule kept it."""

    results: list[CaseResult]
    thresholds: dict[int, float]
    settings: dict[int, Setting]


def adopted(rows: list[dict[str, Any]]) -> bool:
    """The filter stays only if the mean paired difference at 1 FP per scan is above 0."""
    gains = [r["new"]["sensitivity_at_1_fp"] - r["old"]["sensitivity_at_1_fp"] for r in rows]
    return bool(mean(gains) > 0)


def final_system(derived: Derived) -> FinalSystem | None:
    """Return the filtered results of ``anatomy.json``, or None when the filter is not used."""
    path = derived.results / "anatomy.json"
    if not path.is_file():
        return None
    rows = json.loads(path.read_text())
    if not adopted(rows) or "cases" not in rows[0]:
        return None
    return FinalSystem(
        [CaseResult(**case) for row in rows for case in row["cases"]],
        {row["fold"]: row["new_operating"]["threshold"] for row in rows},
        {row["fold"]: Setting(row["margin_mm"], row["weight"]) for row in rows},
    )


def build_report(rows: list[dict[str, Any]]) -> str:
    """Render the paired per-fold comparison as markdown (aggregates only)."""
    lines = [
        "# Results: anatomy filter",
        "",
        "Protocol: `docs/decisions/0005-clot-localization.md`, addendum written before any result.",
        "Each fold's setting and threshold were chosen on that model's own validation scans. The",
        "primary metric is the sensitivity per marked clot at 1 false positive per scan read off",
        "the test fold's FROC curve; old is the unfiltered model. The operating point lists clots",
        "found and false alarms per scan actually observed at the validation threshold.",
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
    for tag in ("old", "new"):
        found = sum(r[f"{tag}_operating"]["found"] for r in rows)
        clots = sum(r[f"{tag}_operating"]["clots"] for r in rows)
        alarms = mean(r[f"{tag}_operating"]["fp_per_scan"] for r in rows)
        lines.append(
            f"- Operating point ({tag}): found {found:.0f} of {clots:.0f} clots, "
            f"{alarms:.2f} false alarms per scan on average over folds."
        )
    old_dice = mean(r["old"]["mean_dice"] for r in rows)
    new_dice = mean(r["new"]["mean_dice"] for r in rows)
    lines.append(f"- Dice of detected clots: old {old_dice:.3f}, new {new_dice:.3f}.")
    if all("strict_found" in row for row in rows):
        strict = sum(row["strict_found"] for row in rows)
        lines.append(
            f"- Stricter rule with the filter (one candidate covers at least 10% of the clot): "
            f"{strict} of {int(sum(r['new_operating']['clots'] for r in rows))} clots."
        )
    return "\n".join(lines) + "\n"
