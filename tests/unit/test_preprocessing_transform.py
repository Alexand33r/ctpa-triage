from __future__ import annotations

import dataclasses
import hashlib
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import ndimage

from ctpa_triage.preprocessing.masks import LungBox, MaskStatus, body_mask, lung_mask
from ctpa_triage.preprocessing.spec import DEFAULT_SPEC, PreprocessSpec, spec_hash
from ctpa_triage.preprocessing.transform import PreprocessedVolume, _span_fill, preprocess_volume

if TYPE_CHECKING:
    from collections.abc import Callable

    from conftest import Phantom, PhantomFactory

FILL = DEFAULT_SPEC.fill_hu
GOLDEN_SHA256 = "d3d4813044ff9d692e8553b700bd5acfcd2512acb024be07391814573da4ac99"


def _run(phantom: Phantom, spec: PreprocessSpec = DEFAULT_SPEC) -> PreprocessedVolume:
    return preprocess_volume(
        phantom.voxels,
        row_spacing_mm=phantom.row_spacing_mm,
        column_spacing_mm=phantom.column_spacing_mm,
        z_spacing_mm=phantom.z_spacing_mm,
        spec=spec,
    )


def _box(phantom: Phantom, spec: PreprocessSpec = DEFAULT_SPEC) -> LungBox:
    result = lung_mask(
        phantom.voxels,
        row_spacing_mm=phantom.row_spacing_mm,
        column_spacing_mm=phantom.column_spacing_mm,
        z_spacing_mm=phantom.z_spacing_mm,
        spec=spec,
    )
    assert result.box is not None
    return result.box


def _output_index(source: int, start: int, side: int, size: int) -> int:
    """Output pixel whose centre is nearest to the centre of source pixel ``source``."""
    return math.floor((source - start + 0.5) * size / side)


def test_output_contract(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom()
    before = phantom.voxels.copy()
    result = _run(phantom)
    box = _box(phantom)
    margin_z = math.ceil(DEFAULT_SPEC.margin_z_mm / phantom.z_spacing_mm)
    assert result.status is MaskStatus.OK
    assert result.voxels.shape == (box.z_stop - box.z_start + 2 * margin_z, 384, 384)
    assert result.voxels.dtype == np.int16
    assert result.voxels.flags.c_contiguous
    assert not result.voxels.flags.writeable
    assert result.spec_hash == spec_hash(DEFAULT_SPEC)
    assert (result.crop_z_start, result.crop_z_stop) == (
        box.z_start - margin_z,
        box.z_stop + margin_z,
    )
    assert result.lung_width_mm is not None
    assert result.lung_volume_ml is not None
    assert result.lung_extent_z_mm == (box.z_stop - box.z_start) * phantom.z_spacing_mm
    np.testing.assert_array_equal(phantom.voxels, before)
    assert "voxels" not in repr(result)


def test_window_is_centred_on_the_lungs_with_margin(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom()
    result = _run(phantom)
    box = _box(phantom)
    margin = math.ceil(DEFAULT_SPEC.margin_xy_mm / phantom.row_spacing_mm)
    height, width = box.y_max - box.y_min + 1, box.x_max - box.x_min + 1
    side = max(height, width) + 2 * margin
    assert result.crop_side_px == side
    assert result.crop_y_start == (box.y_min + box.y_max + 1 - side) // 2
    assert result.crop_x_start == (box.x_min + box.x_max + 1 - side) // 2
    assert result.output_row_spacing_mm == pytest.approx(2.8 * side / 384)
    assert result.output_column_spacing_mm == result.output_row_spacing_mm


def test_z_margin_is_clamped_to_the_volume(ct_phantom: PhantomFactory) -> None:
    result = _run(ct_phantom(lung_z=(1, 39)))
    assert (result.crop_z_start, result.crop_z_stop) == (0, 40)


@pytest.mark.parametrize(
    ("voxels", "message"),
    [
        (np.zeros((4, 4), dtype=np.int16), "3D"),
        (np.zeros((0, 4, 4), dtype=np.int16), "empty axis"),
        (np.zeros((2, 4, 4), dtype=np.float32), "int16"),
        (np.zeros((2, 4, 4), dtype=np.uint16), "int16"),
    ],
)
def test_invalid_voxels_raise(voxels: NDArray[Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        preprocess_volume(voxels, row_spacing_mm=1.0, column_spacing_mm=1.0, z_spacing_mm=1.0)


@pytest.mark.parametrize("name", ["row_spacing_mm", "column_spacing_mm", "z_spacing_mm"])
@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf])
def test_invalid_spacing_raises_naming_the_argument(name: str, value: float) -> None:
    spacings = {"row_spacing_mm": 1.0, "column_spacing_mm": 1.0, "z_spacing_mm": 1.0}
    spacings[name] = value
    with pytest.raises(ValueError, match=name):
        preprocess_volume(
            np.zeros((2, 4, 4), dtype=np.int16),
            row_spacing_mm=spacings["row_spacing_mm"],
            column_spacing_mm=spacings["column_spacing_mm"],
            z_spacing_mm=spacings["z_spacing_mm"],
        )


def test_table_is_removed(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom(lungs=(), trachea=False, bowel=False)
    assert phantom.table_center_px is not None
    spec = dataclasses.replace(DEFAULT_SPEC, output_size=128)
    result = _run(phantom, spec)
    assert result.crop_side_px == 128
    assert (result.crop_y_start, result.crop_x_start) == (0, 0)
    y, x = phantom.table_center_px
    assert (phantom.voxels[:, y, x] > 0).all()
    assert (result.voxels[:, y - 2 : y + 3, x - 20 : x + 21] == FILL).all()


def test_values_are_clipped_and_outside_fov_becomes_fill(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom(lungs=(), trachea=False, bowel=False)
    voxels = phantom.voxels.copy()
    voxels[:, 60:70, 60:70] = 3000
    assert voxels[0, 0, 0] == -3024
    spec = dataclasses.replace(DEFAULT_SPEC, output_size=128)
    result = preprocess_volume(
        voxels, row_spacing_mm=2.8, column_spacing_mm=2.8, z_spacing_mm=5.0, spec=spec
    )
    assert result.status is MaskStatus.NO_COMPONENT
    assert (result.voxels[:, 60:70, 60:70] == DEFAULT_SPEC.hu_max).all()
    assert (result.voxels[:, 0, 0] == FILL).all()
    assert result.voxels.min() == FILL
    assert result.voxels.max() == DEFAULT_SPEC.hu_max


def test_clipping_happens_before_resizing(ct_phantom: PhantomFactory) -> None:
    """Output column 192 samples source column 63 + 2/3 between +3000 and -3000 HU. Clipping
    first gives the blend of 1023 and -1024; clipping after resizing would give -1000."""
    phantom = ct_phantom(lungs=(), trachea=False, bowel=False)
    voxels = phantom.voxels.copy()
    voxels[:, 40:88, 40:64] = 3000
    voxels[:, 40:88, 64:88] = -3000
    result = preprocess_volume(voxels, row_spacing_mm=2.8, column_spacing_mm=2.8, z_spacing_mm=5.0)
    assert result.crop_side_px == 128
    expected = round(DEFAULT_SPEC.hu_max / 3 + FILL * 2 / 3)
    assert (result.voxels[:, 192, 192] == expected).all()


def test_lung_voxels_survive_where_the_body_mask_misses_them(ct_phantom: PhantomFactory) -> None:
    """A checkerboard band across the chest wall in one slice: tissue and air touch only
    diagonally, so no 4-connected air path joins lung and outside air (the lung is kept) and no
    4-connected tissue path closes the body ring (hole filling leaks through the band)."""
    spec = dataclasses.replace(DEFAULT_SPEC, mask_decimation=1)
    phantom = ct_phantom(noise_hu=0, trachea=False, bowel=False)
    voxels = phantom.voxels.copy()
    z = 22
    lung_y, lung_x = phantom.lung_centers_px[0]
    rows, columns = np.ogrid[:lung_y, lung_x - 3 : lung_x + 4]
    band = voxels[z, :lung_y, lung_x - 3 : lung_x + 4]
    checker = np.broadcast_to((rows + columns) % 2 == 0, band.shape)
    band[(band > spec.body_threshold_hu) & checker] = -1000

    assert not body_mask(voxels[z], spec)[lung_y, lung_x]
    result = preprocess_volume(
        voxels, row_spacing_mm=2.8, column_spacing_mm=2.8, z_spacing_mm=5.0, spec=spec
    )
    assert result.status is MaskStatus.OK
    out_y = _output_index(lung_y, result.crop_y_start, result.crop_side_px, 384)
    out_x = _output_index(lung_x, result.crop_x_start, result.crop_side_px, 384)
    assert result.voxels[z - result.crop_z_start, out_y, out_x] == -800


def test_lung_near_the_frame_edge_pads_the_window(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom(center_offset_mm=(0.0, -40.0), fov_circle=False)
    box = _box(phantom)
    result = _run(phantom)
    assert result.status is MaskStatus.OK
    margin = math.ceil(DEFAULT_SPEC.margin_xy_mm / phantom.column_spacing_mm)
    side = max(box.y_max - box.y_min + 1, box.x_max - box.x_min + 1) + 2 * margin
    assert result.crop_side_px == side
    assert result.crop_x_start == (box.x_min + box.x_max + 1 - side) // 2
    assert result.crop_x_start < 0
    padded = _output_index(-1, result.crop_x_start, side, 384)
    assert (result.voxels[:, :, : padded + 1] == FILL).all()
    first_column = _output_index(0, result.crop_x_start, side, 384) + 1
    assert (result.voxels[:, :, first_column] > FILL).any()


def test_window_larger_than_the_frame(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom()
    spec = dataclasses.replace(DEFAULT_SPEC, margin_xy_mm=200.0)
    result = _run(phantom, spec)
    assert result.status is MaskStatus.OK
    assert result.crop_side_px > 128
    assert result.crop_y_start < 0
    assert result.crop_x_start < 0
    assert result.crop_y_start + result.crop_side_px > 128
    assert result.crop_x_start + result.crop_side_px > 128
    for edge in (
        result.voxels[:, 0, :],
        result.voxels[:, -1, :],
        result.voxels[:, :, 0],
        result.voxels[:, :, -1],
    ):
        assert (edge == FILL).all()


def test_anisotropic_pixels_give_per_axis_output_spacing(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom(shape=(40, 128, 180), column_spacing_mm=2.0)
    result = _run(phantom)
    box = _box(phantom)
    assert result.status is MaskStatus.OK
    margin_y = math.ceil(DEFAULT_SPEC.margin_xy_mm / 2.8)
    margin_x = math.ceil(DEFAULT_SPEC.margin_xy_mm / 2.0)
    side = max(box.y_max - box.y_min + 1 + 2 * margin_y, box.x_max - box.x_min + 1 + 2 * margin_x)
    assert result.crop_side_px == side
    assert result.output_row_spacing_mm == pytest.approx(2.8 * side / 384)
    assert result.output_column_spacing_mm == pytest.approx(2.0 * side / 384)


@pytest.mark.parametrize(
    ("options", "max_lung_volume_ml", "status"),
    [
        ({"lungs": (), "trachea": False, "bowel": False}, 10000.0, MaskStatus.NO_COMPONENT),
        ({"lungs": ("right",)}, 10000.0, MaskStatus.NARROW),
        ({"lung_z": (10, 20)}, 10000.0, MaskStatus.SHORT_EXTENT),
        ({}, 1000.0, MaskStatus.IMPLAUSIBLE_VOLUME),
    ],
)
def test_mask_failure_falls_back_to_the_centred_full_frame(
    ct_phantom: PhantomFactory,
    options: dict[str, Any],
    max_lung_volume_ml: float,
    status: MaskStatus,
) -> None:
    phantom = ct_phantom(shape=(40, 100, 128), **options)
    result = _run(phantom, dataclasses.replace(DEFAULT_SPEC, max_lung_volume_ml=max_lung_volume_ml))
    assert result.status is status
    assert (result.crop_z_start, result.crop_z_stop) == (0, 40)
    assert result.crop_side_px == 128
    assert (result.crop_y_start, result.crop_x_start) == (-14, 0)
    assert result.voxels.shape == (40, 384, 384)
    assert (result.voxels[:, :30, :] == FILL).all()
    assert result.output_row_spacing_mm == pytest.approx(2.8 * 128 / 384)
    if status is MaskStatus.NO_COMPONENT:
        assert result.lung_volume_ml is None
        assert result.lung_width_mm is None
        assert result.lung_extent_z_mm is None
    else:
        assert result.lung_width_mm is not None


def test_runs_are_deterministic(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom()
    first, second = _run(phantom), _run(phantom)
    assert first == dataclasses.replace(second, voxels=first.voxels)
    np.testing.assert_array_equal(first.voxels, second.voxels)


def test_resize_with_a_wrong_shape_raises(
    ct_phantom: PhantomFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    def wrong_shape(window: NDArray[np.float32], *args: object, **kwargs: object) -> NDArray[Any]:
        return np.zeros((383, 384), dtype=np.float32)

    monkeypatch.setattr(ndimage, "zoom", wrong_shape)
    with pytest.raises(ValueError, match="expected"):
        _run(ct_phantom())


def test_golden_output(ct_phantom: PhantomFactory) -> None:
    """Pins the exact output voxels of a tiny noise-free phantom, so a change in scipy's zoom or
    labelling, or in this transform, shows up as a failure here."""
    phantom = ct_phantom(
        shape=(16, 96, 96),
        row_spacing_mm=3.75,
        column_spacing_mm=3.75,
        z_spacing_mm=10.0,
        lung_z=(3, 13),
        noise_hu=0,
    )
    result = _run(phantom, dataclasses.replace(DEFAULT_SPEC, output_size=32))
    assert result.status is MaskStatus.OK
    assert (
        result.crop_z_start,
        result.crop_z_stop,
        result.crop_y_start,
        result.crop_x_start,
        result.crop_side_px,
    ) == (2, 14, 7, 10, 78)
    assert result.voxels.shape == (12, 32, 32)
    digest = hashlib.sha256(result.voxels.astype("<i2").tobytes()).hexdigest()
    assert digest == GOLDEN_SHA256


@pytest.fixture
def full_size_phantom(ct_phantom: PhantomFactory) -> Phantom:
    return ct_phantom(
        shape=(250, 512, 512),
        row_spacing_mm=0.7,
        column_spacing_mm=0.7,
        z_spacing_mm=1.25,
        lung_z=(40, 210),
    )


def test_full_size_phantom_end_to_end(full_size_phantom: Phantom) -> None:
    result = _run(full_size_phantom)
    assert result.status is MaskStatus.OK
    assert result.voxels.shape == (result.crop_z_stop - result.crop_z_start, 384, 384)
    assert result.crop_z_start == 40 - math.ceil(10.0 / 1.25)
    assert result.crop_z_stop == 210 + math.ceil(10.0 / 1.25)
    assert result.lung_width_mm == pytest.approx(260, abs=2)
    for y, x in full_size_phantom.lung_centers_px:
        out_y = _output_index(y, result.crop_y_start, result.crop_side_px, 384)
        out_x = _output_index(x, result.crop_x_start, result.crop_side_px, 384)
        assert -900 < result.voxels[125 - result.crop_z_start, out_y, out_x] < -700


def _open_anterior_gap(voxels: NDArray[np.int16], lung_y: int, lung_x: int) -> NDArray[np.int16]:
    gap = voxels[:, :lung_y, lung_x - 3 : lung_x + 4]
    gap[gap > DEFAULT_SPEC.body_threshold_hu] = -1000
    return voxels


def _open_lateral_gap(voxels: NDArray[np.int16], lung_y: int, lung_x: int) -> NDArray[np.int16]:
    gap = voxels[:, lung_y - 3 : lung_y + 4, :lung_x]
    gap[gap > DEFAULT_SPEC.body_threshold_hu] = -1000
    return voxels


def _truncate_lung(voxels: NDArray[np.int16], lung_y: int, lung_x: int) -> NDArray[np.int16]:
    return np.ascontiguousarray(voxels[:, :, lung_x:])


@pytest.mark.parametrize(
    "open_outline",
    [_open_anterior_gap, _open_lateral_gap, _truncate_lung],
    ids=["anterior-gap", "lateral-gap", "truncated-lung"],
)
def test_open_outline_does_not_erase_lungs(
    ct_phantom: PhantomFactory,
    open_outline: Callable[[NDArray[np.int16], int, int], NDArray[np.int16]],
) -> None:
    """The lung mask drops a lung whose air reaches the frame border and the body mask cannot
    fill it, so the lung must survive through the body hull instead."""
    phantom = ct_phantom(noise_hu=0, bowel=False)
    lung_y, lung_x = phantom.lung_centers_px[0]
    source = open_outline(phantom.voxels.copy(), lung_y, lung_x)
    spec = dataclasses.replace(DEFAULT_SPEC, output_size=128)
    result = preprocess_volume(
        source,
        row_spacing_mm=phantom.row_spacing_mm,
        column_spacing_mm=phantom.column_spacing_mm,
        z_spacing_mm=phantom.z_spacing_mm,
        spec=spec,
    )
    assert result.status is MaskStatus.NO_COMPONENT
    assert result.crop_side_px == 128
    for value, expected in ((-800, -800), (100, FILL)):
        z, y, x = np.nonzero(source == value)
        assert z.size > 0
        out = result.voxels[
            z - result.crop_z_start, y - result.crop_y_start, x - result.crop_x_start
        ]
        assert (out == expected).all()


def test_closed_outline_is_unchanged_by_the_span_fill(ct_phantom: PhantomFactory) -> None:
    phantom = ct_phantom(noise_hu=0)
    mask = body_mask(phantom.voxels[22])
    np.testing.assert_array_equal(_span_fill(mask), mask)


def test_span_fill_of_an_empty_mask_is_empty() -> None:
    assert not _span_fill(np.zeros((5, 6), dtype=np.bool_)).any()


def test_span_fill_fills_a_ring_with_a_hole() -> None:
    mask = np.zeros((7, 7), dtype=np.bool_)
    mask[1:6, 1:6] = True
    mask[3, 3] = False
    expected = mask.copy()
    expected[3, 3] = True
    np.testing.assert_array_equal(_span_fill(mask), expected)


def test_span_fill_fills_a_c_open_on_one_side() -> None:
    mask = np.zeros((7, 7), dtype=np.bool_)
    mask[1:6, 1:6] = True
    mask[2:5, 2:6] = False
    # Open to the right: the columns still bound the inside from above and below.
    expected = np.zeros((7, 7), dtype=np.bool_)
    expected[1:6, 1:6] = True
    np.testing.assert_array_equal(_span_fill(mask), expected)


def test_span_fill_leaves_an_l_unchanged() -> None:
    mask = np.zeros((6, 6), dtype=np.bool_)
    mask[1:5, 1] = True
    mask[4, 1:5] = True
    np.testing.assert_array_equal(_span_fill(mask), mask)


def test_span_fill_does_not_mutate_its_input() -> None:
    mask = np.zeros((5, 5), dtype=np.bool_)
    mask[0, 0] = mask[0, 4] = mask[4, 0] = mask[4, 4] = True
    before = mask.copy()
    result = _span_fill(mask)
    np.testing.assert_array_equal(mask, before)
    assert result.sum() > mask.sum()


@pytest.mark.parametrize(
    ("lung_z", "status"),
    [((6, 30), MaskStatus.OK), ((6, 14), MaskStatus.SHORT_EXTENT)],
    ids=["ok", "fallback"],
)
def test_the_transform_is_equivariant_to_reversing_z(
    ct_phantom: PhantomFactory, lung_z: tuple[int, int], status: MaskStatus
) -> None:
    """Ingestion reverses the output of listed studies instead of their input, which is only
    valid if both give the same voxels."""
    phantom = ct_phantom(lung_z=lung_z)
    forward = _run(phantom)
    backward = _run(dataclasses.replace(phantom, voxels=phantom.voxels[::-1]))

    assert (forward.status, backward.status) == (status, status)
    np.testing.assert_array_equal(backward.voxels, forward.voxels[::-1])
    slices = phantom.voxels.shape[0]
    assert backward.crop_z_start == slices - forward.crop_z_stop
    assert backward.crop_z_stop == slices - forward.crop_z_start
    for name in (
        "crop_y_start",
        "crop_x_start",
        "crop_side_px",
        "lung_volume_ml",
        "lung_width_mm",
        "lung_extent_z_mm",
    ):
        assert getattr(backward, name) is not None, name
        assert getattr(backward, name) == getattr(forward, name), name
