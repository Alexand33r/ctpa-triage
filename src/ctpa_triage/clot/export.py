"""Export held-out scans for the 3D viewer and compute their findings (ADR 0005)."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from ctpa_triage.clot.data import CROP_AFFINE, MODEL_MM, PreparedCase
from ctpa_triage.clot.froc import CANDIDATE_THRESHOLD, Candidates, find_candidates, is_central

OPERATING_FP_PER_SCAN = 1

WINDOW_HU = (-150.0, 450.0)
ML_PER_MM3 = 1e-3


def _save(array: NDArray[np.uint8], path: Path) -> None:
    nib.save(nib.Nifti1Image(np.transpose(array, (2, 1, 0)), CROP_AFFINE), path)


Refine = Callable[[Candidates], Candidates]


def predicted_mask(
    logits: NDArray[np.float32], score_threshold: float, refine: Refine | None = None
) -> NDArray[np.uint8]:
    """Return the regions the model flags: candidates scoring at least ``score_threshold``.

    Regions are numbered 1..n. The threshold is the operating point, chosen on other folds.
    """
    candidates = find_candidates(logits, CANDIDATE_THRESHOLD)
    if refine is not None:
        candidates = refine(candidates)
    keep = np.flatnonzero(candidates.scores >= score_threshold) + 1
    remap = np.zeros(len(candidates.scores) + 1, dtype=np.uint8)
    remap[keep] = np.arange(1, len(keep) + 1, dtype=np.uint8)
    return remap[candidates.labels]


OUTCOME_FILES = ("found", "missed", "false_alarm")
LUNG_AIR_HU = -400
LUNG_MIN_SHARE = 0.25


def lung_outline(image: NDArray[np.int16]) -> NDArray[np.uint8]:
    """Return a display-only lung mask: air in the crop that does not touch its sides.

    The two largest such components are kept, the second only if it is at least a quarter of
    the first, so a loose pocket of air below the lungs is not drawn. It is used to draw the lung
    outline, never to measure anything.
    """
    labels, count = ndimage.label(image < LUNG_AIR_HU)
    if count == 0:
        return np.zeros(image.shape, dtype=np.uint8)
    border = np.unique(
        np.concatenate(
            [
                labels[:, 0].ravel(),
                labels[:, -1].ravel(),
                labels[:, :, 0].ravel(),
                labels[:, :, -1].ravel(),
            ]
        )
    )
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    sizes[border] = 0
    sizes[0] = 0
    keep = np.argsort(sizes)[::-1][:2]
    keep = keep[sizes[keep] >= LUNG_MIN_SHARE * sizes[keep[0]]]
    keep = keep[sizes[keep] > 0]
    return np.isin(labels, keep).astype(np.uint8)


def _centre_xyz(mask: NDArray[np.bool_]) -> list[float]:
    """Centroid of a mask as voxel coordinates in NIfTI (x, y, z) order."""
    z, y, x = ndimage.center_of_mass(mask)
    return [round(float(x), 1), round(float(y), 1), round(float(z), 1)]


def export_case(
    case: PreparedCase,
    logits: NDArray[np.float32],
    directory: Path,
    score_threshold: float,
    refine: Refine | None = None,
) -> dict[str, Any]:
    """Write ``ct``, ``truth`` and ``model`` NIfTI files and return the templated findings.

    The CT is windowed to 8 bits. The findings count reference clots and model clots and give
    their volume in ml and how many reference clots the model overlaps.
    """
    directory.mkdir(parents=True, exist_ok=True)
    low, high = WINDOW_HU
    scaled = (np.clip(case.image.astype(np.float32), low, high) - low) / (high - low) * 255.0
    model = predicted_mask(logits, score_threshold, refine)
    _save(np.rint(scaled).astype(np.uint8), directory / "ct.nii.gz")
    _save((case.labels > 0).astype(np.uint8), directory / "truth.nii.gz")
    _save((model > 0).astype(np.uint8), directory / "model.nii.gz")
    _save(lung_outline(case.image), directory / "lungs.nii.gz")
    _save(case.labels, directory / "clots.nii.gz")
    _save(model, directory / "model_regions.nii.gz")
    reference = sorted(int(v) for v in np.unique(case.labels) if v)
    found = sum(bool(model[case.labels == clot].any()) for clot in reference)
    outcome_masks = {name: np.zeros(case.labels.shape, dtype=np.uint8) for name in OUTCOME_FILES}
    clots: list[dict[str, Any]] = []
    for clot in reference:
        mask = case.labels == clot
        outcome = "found" if model[mask].any() else "missed"
        outcome_masks[outcome][mask] = 1
        clots.append(
            {
                "id": clot,
                "outcome": outcome,
                "volume_ml": round(case.clot_volume_mm3[clot] * ML_PER_MM3, 2),
                "central": is_central(case.labels, clot),
                "centre": _centre_xyz(mask),
            }
        )
    alarms: list[dict[str, Any]] = []
    for region in range(1, int(model.max()) + 1):
        mask = model == region
        if not (mask & (case.labels > 0)).any():
            outcome_masks["false_alarm"][mask] = 1
            alarms.append(
                {
                    "id": region,
                    "volume_ml": round(float(mask.sum()) * MODEL_MM**3 * ML_PER_MM3, 2),
                    "centre": _centre_xyz(mask),
                }
            )
    for name, array in outcome_masks.items():
        _save(array, directory / f"{name}.nii.gz")
    voxel_ml = MODEL_MM**3 * ML_PER_MM3
    return {
        "case_id": case.case_id,
        "reference_clots": len(reference) + len(case.lost_clots),
        "reference_volume_ml": round(sum(case.clot_volume_mm3.values()) * ML_PER_MM3, 1),
        "model_clots": int(model.max()),
        "model_volume_ml": round(float((model > 0).sum()) * voxel_ml, 1),
        "reference_found": found,
        "reference_central": sum(is_central(case.labels, clot) for clot in reference),
        "model_central": sum(
            is_central(model, region) for region in range(1, int(model.max()) + 1)
        ),
        "operating_fp_per_scan": OPERATING_FP_PER_SCAN,
        "score_threshold": round(score_threshold, 3),
        "lost_clots": len(case.lost_clots),
        "clots": clots,
        "false_alarms": alarms,
    }


VESSEL_FILES = ("lung_arteries", "lung_veins", "lung_airways")


def export_vessels(segmentation_dir: Path, directory: Path) -> bool:
    """Copy the TotalSegmentator ``lung_vessels`` arteries and veins as small NIfTI masks.

    Returns False when the segmentation is missing. The masks must share the grid of ``ct``
    (checked) and are written with its orientation.

    Raises:
        ValueError: a mask does not have the shape of the exported CT.
    """
    sources = [segmentation_dir / f"{name}.nii.gz" for name in VESSEL_FILES]
    if not all(source.is_file() for source in sources):
        return False
    shape = nib.Nifti1Image.from_filename(directory / "ct.nii.gz").shape
    for name, source in zip(VESSEL_FILES, sources, strict=True):
        image = nib.Nifti1Image.from_filename(source)
        data = (np.asanyarray(image.dataobj) > 0).astype(np.uint8)
        if data.shape != shape:
            raise ValueError(
                f"{source.parent.name}: {name} shape {data.shape} differs from {shape}"
            )
        nib.save(nib.Nifti1Image(data, CROP_AFFINE), directory / f"{name}.nii.gz")
    return True


def export_cases(
    prepared_dir: Path,
    pred_dir: Path,
    case_ids: list[str],
    out: Path,
    threshold_for: Callable[[str], float],
    vessels_dir: Path | None = None,
    refine_for: Callable[[str, PreparedCase], Refine] | None = None,
) -> list[dict[str, Any]]:
    """Export every case at its operating threshold and write ``findings.json``.

    ``refine_for`` gives the anatomy filter of one case, when the final system uses it.
    """
    from ctpa_triage.clot.data import load_prepared

    findings = []
    for case_id in case_ids:
        case = load_prepared(prepared_dir, case_id)
        with np.load(pred_dir / f"{case_id}.npz") as archive:
            logits = archive["logit"].astype(np.float32)
        refine = None if refine_for is None else refine_for(case_id, case)
        finding = export_case(case, logits, out / case_id, threshold_for(case_id), refine)
        finding["vessels"] = vessels_dir is not None and export_vessels(
            vessels_dir / f"seg_{case_id}", out / case_id
        )
        findings.append(finding)
    (out / "findings.json").write_text(json.dumps(findings, indent=1))
    return findings
