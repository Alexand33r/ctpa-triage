"""CAD-PE cases, their preparation and the five folds (ADR 0005, decisions 2 and 3).

A case is prepared by the shared spec v3 transform (lung crop, 384 x 384 in-plane). The clot
labels get exactly the same crop and in-plane resize, then image and labels are resampled to an
isotropic model grid of ``MODEL_MM`` millimetres.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from ctpa_triage.demo.nrrd import read_labels, read_nrrd
from ctpa_triage.preprocessing.spec import DEFAULT_SPEC, PreprocessSpec
from ctpa_triage.preprocessing.transform import PreprocessedVolume, preprocess_volume

MODEL_MM = 1.5
# CAD-PE volumes are left-posterior-superior (x to the patient's left, y posterior, z superior;
# `read_nrrd` enforces it). NIfTI affines are right-anterior-superior, so x and y get a minus sign.
# Every NIfTI of the model grid, written for TotalSegmentator or for the viewer, uses this.
CROP_AFFINE = np.diag([-MODEL_MM, -MODEL_MM, MODEL_MM, 1.0])
FOLD_COUNT = 5
FOLD_SEED = 42
PREP_VERSION = "v1"
MAX_LABELS = 255
SPACING_TOLERANCE_MM = 1e-3
LOST_THRESHOLD = 0.5


class ClotDataError(Exception):
    """A CAD-PE case is missing, inconsistent or unsupported."""


@dataclass(frozen=True)
class Case:
    """One scan and its clot mask."""

    case_id: str
    image_path: Path
    mask_path: Path


@dataclass(frozen=True)
class PreparedCase:
    """A case on the model grid: HU image, clot instance labels and what the crop did."""

    case_id: str
    image: NDArray[np.int16]
    labels: NDArray[np.uint8]
    spacing_mm: float
    clot_volume_mm3: dict[int, float]
    lost_clots: list[int]
    status: str


def mask_filename(case_id: str) -> str:
    """Return the mask file of a case: ``001`` pairs with ``0001RefStd``, ``e0032`` with its own."""
    stem = f"0{case_id}" if case_id[0].isdigit() else case_id
    return f"{stem}RefStd.nrrd"


def list_cases(cadpe_dir: Path) -> list[Case]:
    """Return every scan under ``cadpe_dir/images`` with its mask, sorted by case id.

    Raises:
        ClotDataError: no scan was found, or a scan has no mask.
    """
    images = sorted((cadpe_dir / "images").glob("*.nrrd"))
    if not images:
        raise ClotDataError("no CAD-PE scans found")
    cases = []
    for image in images:
        mask = cadpe_dir / "rs" / mask_filename(image.stem)
        if not mask.is_file():
            raise ClotDataError(f"{image.stem}: mask file is missing")
        cases.append(Case(image.stem, image, mask))
    return cases


def crop_labels(
    labels: NDArray[np.uint32], crop: PreprocessedVolume, spec: PreprocessSpec = DEFAULT_SPEC
) -> NDArray[np.uint32]:
    """Apply the transform's z crop, square window and in-plane resize to a label volume."""
    side, size = crop.crop_side_px, spec.output_size
    top, left = crop.crop_y_start, crop.crop_x_start
    rows, columns = labels.shape[1:]
    out = np.zeros((crop.crop_z_stop - crop.crop_z_start, size, size), dtype=np.uint32)
    y0, y1 = max(top, 0), min(top + side, rows)
    x0, x1 = max(left, 0), min(left + side, columns)
    for index, z in enumerate(range(crop.crop_z_start, crop.crop_z_stop)):
        window = np.zeros((side, side), dtype=np.uint32)
        window[y0 - top : y1 - top, x0 - left : x1 - left] = labels[z, y0:y1, x0:x1]
        if side != size:
            window = ndimage.zoom(window, size / side, order=0, mode="nearest", grid_mode=True)
        out[index] = window
    return out


def _resample(
    volume: NDArray[np.float32], factors: tuple[float, float, float], order: Literal[0, 1]
) -> NDArray[np.float32]:
    sizes = tuple(max(1, math.ceil(1.0 / factor)) if factor < 1.0 else 1 for factor in factors)
    smoothed = (
        ndimage.uniform_filter(volume, size=sizes, mode="nearest") if max(sizes) > 1 else volume
    )
    return np.asarray(
        ndimage.zoom(smoothed, factors, order=order, mode="nearest", grid_mode=True),
        dtype=np.float32,
    )


def _resample_labels(
    labels: NDArray[np.uint32], factors: tuple[float, float, float], shape: tuple[int, int, int]
) -> tuple[NDArray[np.uint8], list[int]]:
    threshold = LOST_THRESHOLD * min(1.0, *factors)
    out = np.zeros(shape, dtype=np.uint8)
    lost: list[int] = []
    for label in (int(value) for value in np.unique(labels) if value):
        if label > MAX_LABELS:
            raise ClotDataError("a clot label exceeds 255")
        grid = _resample((labels == label).astype(np.float32), factors, order=1)
        grid = _fit(grid, shape)
        kept = grid >= threshold
        if kept.any():
            out[kept] = label
        else:
            lost.append(label)
    return out, lost


def _fit(grid: NDArray[np.float32], shape: tuple[int, int, int]) -> NDArray[np.float32]:
    fitted = np.zeros(shape, dtype=np.float32)
    common = tuple(slice(0, min(a, b)) for a, b in zip(grid.shape, shape, strict=True))
    fitted[common] = grid[common]
    return fitted


def model_grid(
    voxels: NDArray[np.int16],
    spacing_mm: tuple[float, float, float],
    spec: PreprocessSpec = DEFAULT_SPEC,
) -> tuple[NDArray[np.int16], tuple[float, float, float]]:
    """Resample a spec v3 crop to the model grid; return the image and the zoom factors."""
    factors = (spacing_mm[0] / MODEL_MM, spacing_mm[1] / MODEL_MM, spacing_mm[2] / MODEL_MM)
    grid = _resample(voxels.astype(np.float32), factors, order=1)
    return np.clip(np.rint(grid), spec.hu_min, spec.hu_max).astype(np.int16), factors


def prepare_case(case: Case, spec: PreprocessSpec = DEFAULT_SPEC) -> PreparedCase:
    """Crop with the spec v3 transform and resample image and clots to the model grid.

    Raises:
        ClotDataError: image and mask disagree in shape or spacing.
        NrrdError: a file cannot be read.
    """
    volume = read_nrrd(case.image_path)
    labels, spacings = read_labels(case.mask_path)
    image_spacings = (volume.z_spacing_mm, volume.row_spacing_mm, volume.column_spacing_mm)
    if labels.shape != volume.voxels.shape or any(
        abs(a - b) > SPACING_TOLERANCE_MM for a, b in zip(spacings, image_spacings, strict=True)
    ):
        raise ClotDataError(f"{case.case_id}: image and mask geometry differ")
    crop = preprocess_volume(
        volume.voxels,
        row_spacing_mm=volume.row_spacing_mm,
        column_spacing_mm=volume.column_spacing_mm,
        z_spacing_mm=volume.z_spacing_mm,
        spec=spec,
    )
    cropped = crop_labels(labels, crop, spec)
    spacing = (volume.z_spacing_mm, crop.output_row_spacing_mm, crop.output_column_spacing_mm)
    image, factors = model_grid(crop.voxels, spacing, spec)
    clots, lost = _resample_labels(cropped, factors, image.shape)
    voxel_mm3 = math.prod(image_spacings)
    values, counts = np.unique(labels[labels > 0], return_counts=True)
    volumes = {int(v): float(c) * voxel_mm3 for v, c in zip(values, counts, strict=True)}
    return PreparedCase(case.case_id, image, clots, MODEL_MM, volumes, lost, str(crop.status))


def save_prepared(prepared: PreparedCase, directory: Path) -> None:
    """Write ``<case_id>.npz`` and its metadata into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    meta = {
        "case_id": prepared.case_id,
        "spacing_mm": prepared.spacing_mm,
        "clot_volume_mm3": {str(k): v for k, v in prepared.clot_volume_mm3.items()},
        "lost_clots": prepared.lost_clots,
        "status": prepared.status,
    }
    np.savez_compressed(
        directory / f"{prepared.case_id}.npz",
        image=prepared.image,
        labels=prepared.labels,
        meta=np.array(json.dumps(meta)),
    )


def load_prepared(directory: Path, case_id: str) -> PreparedCase:
    """Read a prepared case.

    Raises:
        ClotDataError: the case was not prepared.
    """
    path = directory / f"{case_id}.npz"
    if not path.is_file():
        raise ClotDataError(f"{case_id}: not prepared; run `clot prepare`")
    with np.load(path) as archive:
        meta = json.loads(str(archive["meta"]))
        return PreparedCase(
            case_id=str(meta["case_id"]),
            image=archive["image"],
            labels=archive["labels"],
            spacing_mm=float(meta["spacing_mm"]),
            clot_volume_mm3={int(k): float(v) for k, v in meta["clot_volume_mm3"].items()},
            lost_clots=[int(v) for v in meta["lost_clots"]],
            status=str(meta["status"]),
        )


def make_folds(
    case_ids: list[str], seed: int = FOLD_SEED, count: int = FOLD_COUNT
) -> dict[str, int]:
    """Assign every case to one of ``count`` folds by a seeded shuffle and round robin."""
    order = np.random.default_rng(seed).permutation(sorted(case_ids))
    return {str(case): index % count for index, case in enumerate(order)}


def write_folds(folds: dict[str, int], path: Path) -> None:
    """Write the folds once.

    Raises:
        ClotDataError: ``path`` already exists.
    """
    if path.exists():
        raise ClotDataError("the folds file already exists and is never recomputed")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(folds.items())), indent=1))


def read_folds(path: Path) -> dict[str, int]:
    """Read the written folds.

    Raises:
        ClotDataError: ``path`` does not exist.
    """
    if not path.is_file():
        raise ClotDataError("the folds file does not exist; run `clot prepare`")
    return {str(k): int(v) for k, v in json.loads(path.read_text()).items()}
