"""Lung and body masks for preprocessing spec v3.

Both masks are computed on the in-plane decimated grid ``voxels[:, ::d, ::d]`` of the unclipped
input, with ``d = spec.mask_decimation``. Clipping to the spec's HU range cannot change either
threshold decision, so the masks do not depend on it.

A lung mask whose status is not ``ok`` is a mask failure. The caller then falls back to a centred
full-frame crop. A failure never excludes a study (ADR 0002, decision 3).
"""

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from ctpa_triage.preprocessing.spec import DEFAULT_SPEC, PreprocessSpec


class MaskStatus(StrEnum):
    """Outcome of the lung mask. Anything other than ``ok`` triggers the fallback crop."""

    OK = "ok"
    NO_COMPONENT = "no_component"
    NARROW = "narrow"
    SHORT_EXTENT = "short_extent"
    IMPLAUSIBLE_VOLUME = "implausible_volume"


@dataclass(frozen=True)
class LungBox:
    """Extent of the lung mask in source coordinates.

    ``z_start`` and ``z_stop`` are slice indices, stop exclusive. The in-plane bounds are
    full-resolution pixel indices, inclusive, and cover whole decimated cells.
    """

    z_start: int
    z_stop: int
    y_min: int
    y_max: int
    x_min: int
    x_max: int


@dataclass(frozen=True)
class LungMask:
    """Result of ``lung_mask``.

    ``mask`` is the kept air on the decimated grid, of shape ``(slices, ceil(rows / d),
    ceil(columns / d))``. It and every other field except ``status`` are None only when no
    component is kept.
    """

    status: MaskStatus
    mask: NDArray[np.bool_] | None = field(repr=False)
    box: LungBox | None
    lung_volume_ml: float | None
    lung_width_mm: float | None
    lung_extent_z_mm: float | None


def _cell_span(first: int, last: int, decimation: int) -> tuple[int, int]:
    """Map decimated indices to the inclusive full-resolution range of their whole cells.

    The range stays inside the frame: labels in the last decimated row or column touch the border
    and are dropped, so a kept cell is never the last one and never extends past the frame.
    """
    return first * decimation, last * decimation + decimation - 1


def lung_mask(
    voxels: NDArray[np.int16],
    *,
    row_spacing_mm: float,
    column_spacing_mm: float,
    z_spacing_mm: float,
    spec: PreprocessSpec = DEFAULT_SPEC,
) -> LungMask:
    """Compute the 3D lung mask of a ``(slices, rows, columns)`` HU volume.

    Air below ``air_threshold_hu`` is labelled in 3D with 6-connectivity. Labels that touch the
    first or last row or column of any slice are air around the patient and are dropped. The first
    and last slices are not borders, because scans end inside the lungs. Of the rest, labels with
    at least ``min_component_fraction`` of the largest one's voxels are kept, which drops bowel gas
    and keeps the trachea joined to the lungs. The z-range runs from the first to the last slice
    whose mask area is at least ``min_slice_area_fraction`` of the largest slice area, which trims
    the trachea above the apices. The in-plane box is the union of the mask over that z-range.

    The status is ``no_component`` without a kept label, else ``short_extent`` if the z-range is
    shorter than ``min_lung_extent_z_mm``, else ``narrow`` if the box is narrower than
    ``min_lung_width_mm``, else ``implausible_volume`` if the mask volume is below
    ``min_lung_volume_ml`` or above ``max_lung_volume_ml``, else ``ok``.
    """
    decimation = spec.mask_decimation
    air = voxels[:, ::decimation, ::decimation] < spec.air_threshold_hu
    labels, count = ndimage.label(air, structure=ndimage.generate_binary_structure(3, 1))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)

    candidate = np.ones(count + 1, dtype=np.bool_)
    candidate[0] = False
    for edge in (labels[:, 0, :], labels[:, -1, :], labels[:, :, 0], labels[:, :, -1]):
        candidate[edge.ravel()] = False
    if not candidate.any():
        return LungMask(MaskStatus.NO_COMPONENT, None, None, None, None, None)

    largest = sizes[candidate].max()
    keep = candidate & (sizes >= spec.min_component_fraction * largest)
    mask = keep[labels]

    area = mask.sum(axis=(1, 2))
    in_range = np.flatnonzero(area >= spec.min_slice_area_fraction * area.max())
    z_start, z_stop = int(in_range[0]), int(in_range[-1]) + 1
    rows_hit = np.flatnonzero(mask[z_start:z_stop].any(axis=(0, 2)))
    columns_hit = np.flatnonzero(mask[z_start:z_stop].any(axis=(0, 1)))
    y_min, y_max = _cell_span(int(rows_hit[0]), int(rows_hit[-1]), decimation)
    x_min, x_max = _cell_span(int(columns_hit[0]), int(columns_hit[-1]), decimation)
    box = LungBox(z_start, z_stop, y_min, y_max, x_min, x_max)

    voxel_ml = row_spacing_mm * column_spacing_mm * z_spacing_mm * decimation**2 / 1000
    volume_ml = int(mask.sum()) * voxel_ml
    width_mm = (x_max - x_min + 1) * column_spacing_mm
    extent_z_mm = (z_stop - z_start) * z_spacing_mm

    if extent_z_mm < spec.min_lung_extent_z_mm:
        status = MaskStatus.SHORT_EXTENT
    elif width_mm < spec.min_lung_width_mm:
        status = MaskStatus.NARROW
    elif not spec.min_lung_volume_ml <= volume_ml <= spec.max_lung_volume_ml:
        status = MaskStatus.IMPLAUSIBLE_VOLUME
    else:
        status = MaskStatus.OK
    return LungMask(status, mask, box, volume_ml, width_mm, extent_z_mm)


def body_mask(
    slice_voxels: NDArray[np.int16], spec: PreprocessSpec = DEFAULT_SPEC
) -> NDArray[np.bool_]:
    """Return the body mask of one ``(rows, columns)`` HU slice on its decimated grid.

    Tissue above ``body_threshold_hu`` is labelled with 4-connectivity, the largest component is
    kept and its holes are filled. A slice without tissue gives an all-false mask.
    """
    decimation = spec.mask_decimation
    tissue = slice_voxels[::decimation, ::decimation] > spec.body_threshold_hu
    labels, count = ndimage.label(tissue)
    if count == 0:
        return np.zeros(tissue.shape, dtype=np.bool_)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return ndimage.binary_fill_holes(labels == int(sizes.argmax()))
