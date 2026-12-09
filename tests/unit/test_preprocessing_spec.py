import dataclasses
import hashlib
import json
import math
from typing import Any

import pytest

from ctpa_triage.preprocessing.spec import DEFAULT_SPEC, PreprocessSpec, spec_hash

DEFAULT_HASH = "ba37d11de96773f475db0191a8b5354bdbc8abcfe4e091c85022de21ec73492d"

CHANGED_VALUES: dict[str, Any] = {
    "version": "v4",
    "hu_min": -1100,
    "hu_max": 1000,
    "fill_hu": -1000,
    "mask_decimation": 1,
    "air_threshold_hu": -300,
    "body_threshold_hu": -400,
    "min_component_fraction": 0.2,
    "min_slice_area_fraction": 0.1,
    "margin_xy_mm": 10.0,
    "margin_z_mm": 5.0,
    "min_lung_width_mm": 150.0,
    "min_lung_extent_z_mm": 50.0,
    "output_size": 256,
    "interpolation_order": 3,
    "min_lung_volume_ml": 400.0,
    "max_lung_volume_ml": 9000.0,
    "orientation_atol": 0.1,
    "z_flip_list_sha256": "0" * 64,
}


def test_default_spec_hash_is_pinned() -> None:
    """The digest of spec v3. A change here changes every stored array's provenance and needs a
    conscious version decision, not a refreshed literal."""
    assert spec_hash(DEFAULT_SPEC) == DEFAULT_HASH


def test_default_spec_values() -> None:
    assert dataclasses.asdict(DEFAULT_SPEC) == {
        "version": "v3",
        "hu_min": -1024,
        "hu_max": 1023,
        "fill_hu": -1024,
        "mask_decimation": 2,
        "air_threshold_hu": -320,
        "body_threshold_hu": -500,
        "min_component_fraction": 0.10,
        "min_slice_area_fraction": 0.05,
        "margin_xy_mm": 15.0,
        "margin_z_mm": 10.0,
        "min_lung_width_mm": 200.0,
        "min_lung_extent_z_mm": 60.0,
        "output_size": 384,
        "interpolation_order": 1,
        "min_lung_volume_ml": 500.0,
        "max_lung_volume_ml": 10000.0,
        "orientation_atol": 0.05,
        "z_flip_list_sha256": "d775910041f47a98a42e5cf063ece9ca48b2d4dd2b045b7f175717a2e8b1880b",
    }


def test_changed_values_cover_every_field() -> None:
    assert set(CHANGED_VALUES) == {f.name for f in dataclasses.fields(PreprocessSpec)}


@pytest.mark.parametrize(("name", "value"), CHANGED_VALUES.items())
def test_every_field_changes_the_hash(name: str, value: Any) -> None:
    assert getattr(DEFAULT_SPEC, name) != value
    changed = dataclasses.replace(DEFAULT_SPEC, **{name: value})
    assert spec_hash(changed) != DEFAULT_HASH


def test_hash_is_independent_of_field_order() -> None:
    reversed_fields = dict(reversed(dataclasses.asdict(DEFAULT_SPEC).items()))
    canonical = json.dumps(reversed_fields, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(canonical.encode()).hexdigest() == spec_hash(DEFAULT_SPEC)


def test_spec_is_frozen() -> None:
    name = "output_size"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(DEFAULT_SPEC, name, 256)


@pytest.mark.parametrize(
    ("changes", "field_name"),
    [
        ({"hu_min": 0, "hu_max": 0}, "hu_min"),
        ({"hu_min": 10, "hu_max": -10}, "hu_min"),
        ({"hu_min": -32769}, "hu_min"),
        ({"hu_max": 32768}, "hu_max"),
        ({"fill_hu": -1025}, "fill_hu"),
        ({"fill_hu": 1024}, "fill_hu"),
        ({"mask_decimation": 0}, "mask_decimation"),
        ({"output_size": 0}, "output_size"),
        ({"interpolation_order": -1}, "interpolation_order"),
        ({"interpolation_order": 6}, "interpolation_order"),
        ({"min_component_fraction": 0.0}, "min_component_fraction"),
        ({"min_component_fraction": 1.5}, "min_component_fraction"),
        ({"min_component_fraction": math.nan}, "min_component_fraction"),
        ({"min_slice_area_fraction": 0.0}, "min_slice_area_fraction"),
        ({"min_slice_area_fraction": 1.01}, "min_slice_area_fraction"),
        ({"margin_xy_mm": -1.0}, "margin_xy_mm"),
        ({"margin_z_mm": -0.5}, "margin_z_mm"),
        ({"margin_z_mm": math.nan}, "margin_z_mm"),
        ({"min_lung_width_mm": -1.0}, "min_lung_width_mm"),
        ({"min_lung_extent_z_mm": -1.0}, "min_lung_extent_z_mm"),
        ({"min_lung_volume_ml": 0.0}, "min_lung_volume_ml.*max_lung_volume_ml"),
        ({"min_lung_volume_ml": -1.0}, "min_lung_volume_ml.*max_lung_volume_ml"),
        ({"min_lung_volume_ml": math.nan}, "min_lung_volume_ml.*max_lung_volume_ml"),
        ({"min_lung_volume_ml": 10000.0}, "min_lung_volume_ml.*max_lung_volume_ml"),
        ({"max_lung_volume_ml": 499.0}, "min_lung_volume_ml.*max_lung_volume_ml"),
        ({"max_lung_volume_ml": math.nan}, "min_lung_volume_ml.*max_lung_volume_ml"),
        ({"orientation_atol": 0.0}, "orientation_atol"),
        ({"orientation_atol": 1.0}, "orientation_atol"),
        ({"orientation_atol": math.nan}, "orientation_atol"),
        ({"z_flip_list_sha256": ""}, "z_flip_list_sha256"),
        ({"z_flip_list_sha256": "a" * 63}, "z_flip_list_sha256"),
        ({"z_flip_list_sha256": "a" * 65}, "z_flip_list_sha256"),
        ({"z_flip_list_sha256": "A" * 64}, "z_flip_list_sha256"),
        ({"z_flip_list_sha256": "g" * 64}, "z_flip_list_sha256"),
        ({"z_flip_list_sha256": "a" * 64 + "\n"}, "z_flip_list_sha256"),
    ],
)
def test_invalid_values_raise_naming_the_field(changes: dict[str, Any], field_name: str) -> None:
    with pytest.raises(ValueError, match=field_name):
        dataclasses.replace(DEFAULT_SPEC, **changes)


def test_full_int16_range_is_valid() -> None:
    spec = dataclasses.replace(DEFAULT_SPEC, hu_min=-32768, hu_max=32767, fill_hu=-32768)
    assert (spec.hu_min, spec.hu_max, spec.fill_hu) == (-32768, 32767, -32768)


def test_boundary_values_are_valid() -> None:
    spec = dataclasses.replace(
        DEFAULT_SPEC,
        mask_decimation=1,
        output_size=1,
        interpolation_order=0,
        min_component_fraction=1.0,
        min_slice_area_fraction=1.0,
        margin_xy_mm=0.0,
        margin_z_mm=0.0,
        min_lung_width_mm=0.0,
        min_lung_extent_z_mm=0.0,
    )
    assert spec.interpolation_order == 0
    assert dataclasses.replace(DEFAULT_SPEC, interpolation_order=5).interpolation_order == 5
