from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from scipy import ndimage

from ctpa_triage.preprocessing.masks import LungBox, LungMask, MaskStatus, body_mask, lung_mask
from ctpa_triage.preprocessing.spec import DEFAULT_SPEC

if TYPE_CHECKING:
    from conftest import Phantom, PhantomFactory

D = DEFAULT_SPEC.mask_decimation


def _mask(phantom: Phantom) -> LungMask:
    return lung_mask(
        phantom.voxels,
        row_spacing_mm=phantom.row_spacing_mm,
        column_spacing_mm=phantom.column_spacing_mm,
        z_spacing_mm=phantom.z_spacing_mm,
    )


def _box(result: LungMask) -> LungBox:
    assert result.box is not None
    return result.box


def test_mask_status_values() -> None:
    assert [s.value for s in MaskStatus] == [
        "ok",
        "no_component",
        "narrow",
        "short_extent",
        "implausible_volume",
    ]


def test_normal_phantom_matches_ground_truth(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom()
    result = _mask(phantom)
    box = _box(result)
    assert result.status is MaskStatus.OK
    assert (box.z_start, box.z_stop) == (phantom.lung_z_start, phantom.lung_z_stop)
    for found, truth in [
        (box.y_min, phantom.lung_y_min),
        (box.y_max, phantom.lung_y_max),
        (box.x_min, phantom.lung_x_min),
        (box.x_max, phantom.lung_x_max),
    ]:
        assert truth is not None
        assert abs(found - truth) < D
    assert result.mask is not None
    assert result.mask.shape == (40, 64, 64)
    assert result.lung_volume_ml == pytest.approx(phantom.lung_volume_ml, rel=0.05)
    assert result.lung_width_mm == (box.x_max - box.x_min + 1) * phantom.column_spacing_mm
    assert result.lung_extent_z_mm == (box.z_stop - box.z_start) * phantom.z_spacing_mm


def test_trachea_above_the_apex_is_kept_but_outside_the_z_range(
    ct_phantom: PhantomFactory,
) -> None:
    phantom = ct_phantom()
    result = _mask(phantom)
    assert result.mask is not None
    assert phantom.lung_z_stop is not None
    assert phantom.trachea_center_px is not None
    assert phantom.lung_z_stop < phantom.voxels.shape[0]
    y, x = phantom.trachea_center_px
    assert result.mask[phantom.lung_z_stop :, y // D, x // D].all()
    assert _box(result).z_stop == phantom.lung_z_stop


def test_bowel_gas_is_excluded(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom()
    assert phantom.bowel_center_px is not None
    z, y, x = phantom.bowel_center_px
    assert phantom.voxels[z, y, x] < DEFAULT_SPEC.air_threshold_hu
    result = _mask(phantom)
    assert result.mask is not None
    assert not result.mask[: _box(result).z_start].any()


def test_lungs_cut_at_both_z_ends_keep_the_full_z_range(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom(lung_z=(-5, 45))
    result = _mask(phantom)
    box = _box(result)
    assert result.status is MaskStatus.OK
    assert (box.z_start, box.z_stop) == (0, 40)


def test_two_separate_lungs_both_survive(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom(trachea=False, bowel=False)
    result = _mask(phantom)
    assert result.status is MaskStatus.OK
    assert result.mask is not None
    _, count = ndimage.label(result.mask, structure=ndimage.generate_binary_structure(3, 1))
    assert count == 2
    middle = (phantom.lung_z_start or 0) + 12
    for y, x in phantom.lung_centers_px:
        assert result.mask[middle, y // D, x // D]


def test_one_lung_is_narrow(ct_phantom: PhantomFactory) -> None:
    result = _mask(ct_phantom(lungs=["right"]))
    assert result.status is MaskStatus.NARROW
    assert result.lung_width_mm is not None
    assert result.lung_width_mm < DEFAULT_SPEC.min_lung_width_mm


def test_soft_tissue_body_has_no_component(ct_phantom: PhantomFactory) -> None:
    result = _mask(ct_phantom(lungs=(), trachea=False, bowel=False))
    assert result == LungMask(MaskStatus.NO_COMPONENT, None, None, None, None, None)


def test_short_lung_extent(ct_phantom: PhantomFactory) -> None:
    result = _mask(ct_phantom(lung_z=(10, 20)))
    assert result.status is MaskStatus.SHORT_EXTENT
    assert result.lung_extent_z_mm == 50.0


def test_short_extent_takes_precedence_over_narrow(ct_phantom: PhantomFactory) -> None:
    result = _mask(ct_phantom(lung_z=(10, 20), lungs=["left"]))
    assert result.status is MaskStatus.SHORT_EXTENT


@pytest.mark.parametrize("too_large", [False, True], ids=["too_small", "too_large"])
def test_an_implausible_lung_volume(too_large: bool) -> None:
    """A block of air inside tissue, wide and long enough to pass the other checks. At 2.8 x 2.8 x
    5 mm per voxel, 80 x 2 x 12 voxels are 75 ml and 100 x 100 x 40 voxels are 15,680 ml."""
    voxels = np.full((42, 128, 128), 40, dtype=np.int16)
    if too_large:
        voxels[1:41, 14:114, 14:114] = -800
    else:
        voxels[1:13, 60:62, 24:104] = -800

    result = lung_mask(
        voxels,
        row_spacing_mm=2.8,
        column_spacing_mm=2.8,
        z_spacing_mm=5.0,
    )

    assert result.status is MaskStatus.IMPLAUSIBLE_VOLUME
    assert result.box is not None
    assert result.mask is not None
    assert result.lung_volume_ml is not None
    if too_large:
        assert result.lung_volume_ml > DEFAULT_SPEC.max_lung_volume_ml
    else:
        assert result.lung_volume_ml < DEFAULT_SPEC.min_lung_volume_ml


@pytest.mark.parametrize(
    ("bound", "offset", "status"),
    [
        ("min_lung_volume_ml", 0.0, MaskStatus.OK),
        ("min_lung_volume_ml", 0.001, MaskStatus.IMPLAUSIBLE_VOLUME),
        ("max_lung_volume_ml", 0.0, MaskStatus.OK),
        ("max_lung_volume_ml", -0.001, MaskStatus.IMPLAUSIBLE_VOLUME),
    ],
    ids=["at_min", "below_min", "at_max", "above_max"],
)
def test_the_volume_bounds_are_inclusive(
    ct_phantom: PhantomFactory, bound: str, offset: float, status: MaskStatus
) -> None:
    phantom = ct_phantom()
    volume = _mask(phantom).lung_volume_ml
    assert volume is not None
    changes: dict[str, Any] = {bound: volume + offset}

    result = lung_mask(
        phantom.voxels,
        row_spacing_mm=phantom.row_spacing_mm,
        column_spacing_mm=phantom.column_spacing_mm,
        z_spacing_mm=phantom.z_spacing_mm,
        spec=dataclasses.replace(DEFAULT_SPEC, **changes),
    )

    assert result.status is status


@pytest.mark.parametrize(
    ("options", "status"),
    [
        ({"lung_z": (10, 20)}, MaskStatus.SHORT_EXTENT),
        ({"lungs": ("right",)}, MaskStatus.NARROW),
    ],
)
def test_the_geometry_checks_take_precedence_over_the_volume(
    ct_phantom: PhantomFactory, options: dict[str, Any], status: MaskStatus
) -> None:
    phantom = ct_phantom(**options)
    result = lung_mask(
        phantom.voxels,
        row_spacing_mm=phantom.row_spacing_mm,
        column_spacing_mm=phantom.column_spacing_mm,
        z_spacing_mm=phantom.z_spacing_mm,
        spec=dataclasses.replace(DEFAULT_SPEC, min_lung_volume_ml=9000.0),
    )
    assert result.status is status


def test_box_covers_whole_decimated_cells(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom(shape=(40, 127, 127), fov_circle=False)
    spec = dataclasses.replace(DEFAULT_SPEC, mask_decimation=3)
    result = lung_mask(
        phantom.voxels, row_spacing_mm=2.8, column_spacing_mm=2.8, z_spacing_mm=5.0, spec=spec
    )
    box = _box(result)
    assert result.mask is not None
    assert result.mask.shape == (40, 43, 43)
    assert box.y_min % 3 == 0
    assert box.y_max % 3 == 2
    assert box.x_min % 3 == 0
    assert box.x_max % 3 == 2
    assert result.lung_volume_ml == pytest.approx(phantom.lung_volume_ml, rel=0.1)


def test_masks_ignore_values_below_the_clip_range(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom()
    darker = phantom.voxels.copy()
    darker[darker < -700] = -2000
    original, changed = (
        _mask(phantom),
        lung_mask(darker, row_spacing_mm=2.8, column_spacing_mm=2.8, z_spacing_mm=5.0),
    )
    assert original.box == changed.box
    assert original.mask is not None
    assert changed.mask is not None
    np.testing.assert_array_equal(original.mask, changed.mask)


def test_body_mask_fills_lungs_and_excludes_the_table(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom()
    assert phantom.table_center_px is not None
    middle = 20
    body = body_mask(phantom.voxels[middle])
    assert body.shape == (64, 64)
    assert body.dtype == np.bool_
    for y, x in phantom.lung_centers_px:
        assert body[y // D, x // D]
    table_y, table_x = phantom.table_center_px
    assert phantom.voxels[middle, table_y, table_x] > DEFAULT_SPEC.body_threshold_hu
    assert not body[table_y // D, table_x // D]
    assert not body[0, 0]


def test_body_mask_without_tissue_is_empty() -> None:
    air = np.full((10, 9), -1000, dtype=np.int16)
    body = body_mask(air)
    assert body.shape == (5, 5)
    assert not body.any()
