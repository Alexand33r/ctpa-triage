"""Render the stages of preprocessing spec v3 on one slice of a volume (ADR 0002).

The shared ``transform.py`` and ``masks.py`` are used as they are. The intermediate images are
rebuilt from their public pieces and the final image is the transform's own output.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from ctpa_triage.clot.data import crop_labels
from ctpa_triage.demo.nrrd import NrrdVolume
from ctpa_triage.preprocessing.masks import body_mask, lung_mask
from ctpa_triage.preprocessing.spec import DEFAULT_SPEC, PreprocessSpec
from ctpa_triage.preprocessing.transform import _span_fill, preprocess_volume

DISPLAY_SIZE = 384
RAW_WINDOW = (-1024, 3071)
LUNG = np.array([230, 60, 60], dtype=np.float32)
CROP_BOX = (255, 200, 0)
STAGE_KEYS = ("raw", "hu_clip", "lung_mask", "body_fill", "square_crop", "final", "clots")
CLOT_COLOUR = np.array([0, 220, 255], dtype=np.float32)


@dataclass(frozen=True)
class StageResult:
    """Six display images (``DISPLAY_SIZE`` square, RGB uint8) and the facts behind them."""

    images: dict[str, NDArray[np.uint8]]
    status: str
    slice_index: int
    slices: int
    stored_slices: int


def _grey(values: NDArray[np.float32], low: float, high: float) -> NDArray[np.float32]:
    scaled = (np.clip(values, low, high) - low) / (high - low) * 255.0
    return np.repeat(scaled[:, :, None], 3, axis=2)


def _upsample(
    mask: NDArray[np.bool_], shape: tuple[int, int], decimation: int
) -> NDArray[np.bool_]:
    bigger = np.repeat(np.repeat(mask, decimation, axis=0), decimation, axis=1)
    return bigger[: shape[0], : shape[1]]


def _tint(
    rgb: NDArray[np.float32], mask: NDArray[np.bool_], colour: NDArray[np.float32] = LUNG
) -> NDArray[np.float32]:
    tinted = rgb.copy()
    tinted[mask] = 0.45 * rgb[mask] + 0.55 * colour
    return tinted


def _outline(rgb: NDArray[np.float32], top: int, left: int, side: int) -> NDArray[np.float32]:
    rows, columns = rgb.shape[:2]
    drawn = rgb.copy()
    thickness = 3
    for offset in range(thickness):
        for y in (top + offset, top + side - 1 - offset):
            if 0 <= y < rows:
                drawn[y, max(left, 0) : max(min(left + side, columns), 0)] = CROP_BOX
        for x in (left + offset, left + side - 1 - offset):
            if 0 <= x < columns:
                drawn[max(top, 0) : max(min(top + side, rows), 0), x] = CROP_BOX
    return drawn


def _display(rgb: NDArray[np.float32]) -> NDArray[np.uint8]:
    image = Image.fromarray(np.rint(rgb).astype(np.uint8))
    return np.asarray(image.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.Resampling.LANCZOS))


def render_stages(
    volume: NrrdVolume, labels: NDArray[np.uint32], spec: PreprocessSpec = DEFAULT_SPEC
) -> StageResult:
    """Render the stages on one slice of the lung crop, with the radiologist's clot marking.

    The slice is the one with the most marked clot voxels, else the middle slice. The last stage
    overlays the radiologist's mask on the final crop: ground truth, not a model prediction.
    """
    result = preprocess_volume(
        volume.voxels,
        row_spacing_mm=volume.row_spacing_mm,
        column_spacing_mm=volume.column_spacing_mm,
        z_spacing_mm=volume.z_spacing_mm,
        spec=spec,
    )
    cropped = crop_labels(labels, result, spec)
    area = (cropped > 0).sum(axis=(1, 2))
    if area.max() > 0:
        index = result.crop_z_start + int(area.argmax())
    else:
        index = (result.crop_z_start + result.crop_z_stop) // 2
    raw = volume.voxels[index]
    rows, columns = raw.shape
    clipped = np.clip(raw, spec.hu_min, spec.hu_max).astype(np.float32)
    lungs = lung_mask(
        volume.voxels,
        row_spacing_mm=volume.row_spacing_mm,
        column_spacing_mm=volume.column_spacing_mm,
        z_spacing_mm=volume.z_spacing_mm,
        spec=spec,
    )
    lung_plane = (
        np.zeros((rows, columns), dtype=np.bool_)
        if lungs.mask is None
        else _upsample(lungs.mask[index], (rows, columns), spec.mask_decimation)
    )
    body_plane = _upsample(_span_fill(body_mask(raw, spec)), (rows, columns), spec.mask_decimation)
    keep = body_plane | lung_plane
    masked = np.where(keep, clipped, np.float32(spec.fill_hu))

    window = (spec.hu_min, spec.hu_max)
    clip_view = _grey(clipped, *window)
    masked_view = _grey(masked, *window)
    side, top, left = result.crop_side_px, result.crop_y_start, result.crop_x_start
    final = result.voxels[index - result.crop_z_start].astype(np.float32)
    images = {
        "raw": _display(_grey(raw.astype(np.float32), *RAW_WINDOW)),
        "hu_clip": _display(clip_view),
        "lung_mask": _display(_tint(clip_view, lung_plane)),
        "body_fill": _display(masked_view),
        "square_crop": _display(_outline(masked_view, top, left, side)),
        "final": _display(_grey(final, *window)),
        "clots": _display(
            _tint(_grey(final, *window), cropped[index - result.crop_z_start] > 0, CLOT_COLOUR)
        ),
    }
    return StageResult(
        images=images,
        status=str(result.status),
        slice_index=index,
        slices=volume.voxels.shape[0],
        stored_slices=result.crop_z_stop - result.crop_z_start,
    )


def save_stages(result: StageResult, directory: Path) -> None:
    """Write each stage as ``<key>.png`` into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    for key, image in result.images.items():
        Image.fromarray(image).save(directory / f"{key}.png", optimize=True)


_ = ndimage
