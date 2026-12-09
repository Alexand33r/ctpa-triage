"""Preprocessing spec v3: turn a sorted int16 HU volume into the stored model input.

This module is shared by ingestion and inference, so a single implementation defines the model
input (ADR 0002). It assumes an axial acquisition: axis 0 is the slice axis and every slice is a
``(rows, columns)`` image in the patient's transverse plane. The input array is never modified.

The steps are: lung mask; z-crop to the lung extent plus a margin; square in-plane window around
the lungs plus a margin, padded with ``fill_hu`` outside the frame; clip; set voxels outside the
body hull and the lung mask to ``fill_hu``; resize in-plane to ``output_size``. A failed lung mask
falls back to the full z range and a centred full-frame window. There is no z-resampling.
"""

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from ctpa_triage.preprocessing.masks import MaskStatus, body_mask, lung_mask
from ctpa_triage.preprocessing.spec import DEFAULT_SPEC, PreprocessSpec, spec_hash

_SPLINE_ORDERS: tuple[Literal[0, 1, 2, 3, 4, 5], ...] = (0, 1, 2, 3, 4, 5)


@dataclass(frozen=True)
class PreprocessedVolume:
    """The preprocessed volume and the crop that produced it.

    ``voxels`` is read-only, C-contiguous int16 of shape ``(slices, output_size, output_size)``.
    The crop fields are source coordinates: ``crop_z_start`` and ``crop_z_stop`` are slice
    indices (stop exclusive), and the square window starts at pixel ``(crop_y_start,
    crop_x_start)`` with side ``crop_side_px``. The window may extend beyond the frame, where it
    was padded, so its start may be negative. The lung metrics are None when no lung component
    was found.
    """

    voxels: NDArray[np.int16] = field(repr=False)
    spec_hash: str
    status: MaskStatus
    crop_z_start: int
    crop_z_stop: int
    crop_y_start: int
    crop_x_start: int
    crop_side_px: int
    output_row_spacing_mm: float
    output_column_spacing_mm: float
    lung_volume_ml: float | None
    lung_width_mm: float | None
    lung_extent_z_mm: float | None


def _centred_start(low: int, high: int, side: int) -> int:
    """Start of a window of ``side`` pixels centred on the inclusive range ``[low, high]``."""
    return (low + high + 1 - side) // 2


def _span_fill(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return the pixels between the first and last True pixel of their row or of their column.

    The spans are inclusive and the result is the union of the row spans and the column spans.
    The union is used, not the intersection: an opening in the outline on one side of a region
    breaks the span along one axis only, and the intersection would still lose the region there.
    The input is not modified.
    """
    spans = np.zeros_like(mask)
    for axis in (0, 1):
        forward = np.logical_or.accumulate(mask, axis=axis)
        backward = np.flip(np.logical_or.accumulate(np.flip(mask, axis=axis), axis=axis), axis=axis)
        spans |= forward & backward
    return spans


def _window(
    slice_voxels: NDArray[np.int16],
    keep: NDArray[np.bool_],
    y_start: int,
    x_start: int,
    side: int,
    spec: PreprocessSpec,
) -> NDArray[np.float32]:
    """Extract the square window, clipped, with ``fill_hu`` outside the frame and the mask."""
    rows, columns = slice_voxels.shape
    window = np.full((side, side), spec.fill_hu, dtype=np.float32)
    y0, y1 = max(y_start, 0), min(y_start + side, rows)
    x0, x1 = max(x_start, 0), min(x_start + side, columns)
    clipped = np.clip(slice_voxels[y0:y1, x0:x1], spec.hu_min, spec.hu_max)
    window[y0 - y_start : y1 - y_start, x0 - x_start : x1 - x_start] = np.where(
        keep[y0:y1, x0:x1], clipped, spec.fill_hu
    )
    return window


def _check_spacing(name: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be finite and positive, got {value}")


def preprocess_volume(
    voxels: NDArray[np.int16],
    *,
    row_spacing_mm: float,
    column_spacing_mm: float,
    z_spacing_mm: float,
    spec: PreprocessSpec = DEFAULT_SPEC,
) -> PreprocessedVolume:
    """Apply the preprocessing spec to a ``(slices, rows, columns)`` int16 HU volume.

    Raises ValueError for an array that is not 3D, has an empty axis or is not int16, and for a
    spacing that is not finite and positive. The volume is processed slice by slice and never
    copied as a whole.
    """
    if voxels.ndim != 3:
        raise ValueError(f"voxels must be 3D (slices, rows, columns), got {voxels.ndim}D")
    if 0 in voxels.shape:
        raise ValueError(f"voxels must not have an empty axis, got shape {voxels.shape}")
    if voxels.dtype != np.int16:
        raise ValueError(f"voxels must be int16, got {voxels.dtype}")
    _check_spacing("row_spacing_mm", row_spacing_mm)
    _check_spacing("column_spacing_mm", column_spacing_mm)
    _check_spacing("z_spacing_mm", z_spacing_mm)

    slices, rows, columns = voxels.shape
    lungs = lung_mask(
        voxels,
        row_spacing_mm=row_spacing_mm,
        column_spacing_mm=column_spacing_mm,
        z_spacing_mm=z_spacing_mm,
        spec=spec,
    )
    if lungs.box is not None and lungs.status is MaskStatus.OK:
        box = lungs.box
        margin_z = math.ceil(spec.margin_z_mm / z_spacing_mm)
        margin_y = math.ceil(spec.margin_xy_mm / row_spacing_mm)
        margin_x = math.ceil(spec.margin_xy_mm / column_spacing_mm)
        z_start = max(box.z_start - margin_z, 0)
        z_stop = min(box.z_stop + margin_z, slices)
        y_low, y_high, x_low, x_high = box.y_min, box.y_max, box.x_min, box.x_max
        side = max(
            y_high - y_low + 1 + 2 * margin_y,
            x_high - x_low + 1 + 2 * margin_x,
        )
    else:
        z_start, z_stop = 0, slices
        y_low, y_high, x_low, x_high = 0, rows - 1, 0, columns - 1
        side = max(rows, columns)
    y_start = _centred_start(y_low, y_high, side)
    x_start = _centred_start(x_low, x_high, side)

    size = spec.output_size
    decimation = spec.mask_decimation
    output = np.empty((z_stop - z_start, size, size), dtype=np.int16)
    for index, z in enumerate(range(z_start, z_stop)):
        keep = _span_fill(body_mask(voxels[z], spec))
        if lungs.mask is not None:
            keep |= lungs.mask[z]
        keep = np.repeat(np.repeat(keep, decimation, axis=0), decimation, axis=1)[:rows, :columns]
        window = _window(voxels[z], keep, y_start, x_start, side, spec)
        if side != size:
            window = ndimage.zoom(
                window,
                size / side,
                order=_SPLINE_ORDERS[spec.interpolation_order],
                mode="nearest",
                grid_mode=True,
            )
        if window.shape != (size, size):
            raise ValueError(f"resized slice has shape {window.shape}, expected {(size, size)}")
        output[index] = np.clip(np.rint(window), spec.hu_min, spec.hu_max).astype(np.int16)
    output.flags.writeable = False

    return PreprocessedVolume(
        voxels=output,
        spec_hash=spec_hash(spec),
        status=lungs.status,
        crop_z_start=z_start,
        crop_z_stop=z_stop,
        crop_y_start=y_start,
        crop_x_start=x_start,
        crop_side_px=side,
        output_row_spacing_mm=row_spacing_mm * side / size,
        output_column_spacing_mm=column_spacing_mm * side / size,
        lung_volume_ml=lungs.lung_volume_ml,
        lung_width_mm=lungs.lung_width_mm,
        lung_extent_z_mm=lungs.lung_extent_z_mm,
    )
