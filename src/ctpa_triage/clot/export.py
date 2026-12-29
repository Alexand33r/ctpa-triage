"""Export held-out scans for the 3D viewer and compute their findings (ADR 0005)."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from numpy.typing import NDArray

from ctpa_triage.clot.data import MODEL_MM, PreparedCase
from ctpa_triage.clot.froc import CANDIDATE_THRESHOLD, find_candidates

OPERATING_FP_PER_SCAN = 1

WINDOW_HU = (-150.0, 450.0)
ML_PER_MM3 = 1e-3


def _save(array: NDArray[np.uint8], path: Path) -> None:
    affine = np.diag([MODEL_MM, MODEL_MM, MODEL_MM, 1.0])
    nib.save(nib.Nifti1Image(np.transpose(array, (2, 1, 0)), affine), path)


def predicted_mask(probability: NDArray[np.float32], score_threshold: float) -> NDArray[np.uint8]:
    """Return the regions the model flags: candidates scoring at least ``score_threshold``.

    Regions are numbered 1..n. The threshold is the operating point, chosen on other folds.
    """
    candidates = find_candidates(probability, CANDIDATE_THRESHOLD)
    keep = np.flatnonzero(candidates.scores >= score_threshold) + 1
    remap = np.zeros(len(candidates.scores) + 1, dtype=np.uint8)
    remap[keep] = np.arange(1, len(keep) + 1, dtype=np.uint8)
    return remap[candidates.labels]


def export_case(
    case: PreparedCase,
    probability: NDArray[np.float32],
    directory: Path,
    score_threshold: float,
) -> dict[str, Any]:
    """Write ``ct``, ``truth`` and ``model`` NIfTI files and return the templated findings.

    The CT is windowed to 8 bits. The findings count reference clots and model clots and give
    their volume in ml and how many reference clots the model overlaps.
    """
    directory.mkdir(parents=True, exist_ok=True)
    low, high = WINDOW_HU
    scaled = (np.clip(case.image.astype(np.float32), low, high) - low) / (high - low) * 255.0
    model = predicted_mask(probability, score_threshold)
    _save(np.rint(scaled).astype(np.uint8), directory / "ct.nii.gz")
    _save((case.labels > 0).astype(np.uint8), directory / "truth.nii.gz")
    _save((model > 0).astype(np.uint8), directory / "model.nii.gz")
    reference = sorted(int(v) for v in np.unique(case.labels) if v)
    found = sum(bool(model[case.labels == clot].any()) for clot in reference)
    voxel_ml = MODEL_MM**3 * ML_PER_MM3
    return {
        "case_id": case.case_id,
        "reference_clots": len(reference) + len(case.lost_clots),
        "reference_volume_ml": round(sum(case.clot_volume_mm3.values()) * ML_PER_MM3, 1),
        "model_clots": int(model.max()),
        "model_volume_ml": round(float((model > 0).sum()) * voxel_ml, 1),
        "reference_found": found,
        "operating_fp_per_scan": OPERATING_FP_PER_SCAN,
        "score_threshold": round(score_threshold, 3),
    }


def export_cases(
    prepared_dir: Path,
    pred_dir: Path,
    case_ids: list[str],
    out: Path,
    threshold_for: Callable[[str], float],
) -> list[dict[str, Any]]:
    """Export every case at its operating threshold and write ``findings.json``."""
    from ctpa_triage.clot.data import load_prepared

    findings = []
    for case_id in case_ids:
        case = load_prepared(prepared_dir, case_id)
        with np.load(pred_dir / f"{case_id}.npz") as archive:
            probability = archive["probability"].astype(np.float32)
        findings.append(export_case(case, probability, out / case_id, threshold_for(case_id)))
    (out / "findings.json").write_text(json.dumps(findings, indent=1))
    return findings
