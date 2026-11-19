import dataclasses
from typing import Any

import pytest

from ctpa_triage.store.spec import INT16_SPEC, StoreSpec, store_spec_hash

INT16_HASH = "f454f5dc3331f903"

CHANGED_VALUES: dict[str, Any] = {
    "version": "v2",
    "dtype": "uint8",
    "chunk_slices": 16,
    "cname": "lz4",
    "clevel": 3,
    "shuffle": "shuffle",
    "blocksize": 65536,
    "window_level": 100.0,
    "window_width": 700.0,
}


def _unvalidated(**changes: Any) -> StoreSpec:
    """Build a spec without running validation, so the hash of every field can be tested."""
    spec = object.__new__(StoreSpec)
    for name, value in {**dataclasses.asdict(INT16_SPEC), **changes}.items():
        object.__setattr__(spec, name, value)
    return spec


def test_int16_spec_hash_is_pinned() -> None:
    """The digest of store spec v1. A change here changes every stored array's provenance and
    needs a conscious version decision, not a refreshed literal."""
    assert store_spec_hash(INT16_SPEC) == INT16_HASH


def test_int16_spec_values() -> None:
    assert dataclasses.asdict(INT16_SPEC) == {
        "version": "v1",
        "dtype": "int16",
        "chunk_slices": 8,
        "cname": "zstd",
        "clevel": 5,
        "shuffle": "bitshuffle",
        "blocksize": 0,
        "window_level": None,
        "window_width": None,
    }


def test_changed_values_cover_every_field() -> None:
    assert set(CHANGED_VALUES) == {f.name for f in dataclasses.fields(StoreSpec)}


@pytest.mark.parametrize(("name", "value"), sorted(CHANGED_VALUES.items()))
def test_every_field_change_changes_the_hash(name: str, value: Any) -> None:
    assert store_spec_hash(_unvalidated(**{name: value})) != INT16_HASH


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("version", "v2"),
        ("chunk_slices", 16),
        ("cname", "lz4"),
        ("clevel", 3),
        ("shuffle", "shuffle"),
        ("blocksize", 65536),
    ],
)
def test_valid_changes_construct_and_change_the_hash(name: str, value: Any) -> None:
    assert store_spec_hash(dataclasses.replace(INT16_SPEC, **{name: value})) != INT16_HASH


def test_unvalidated_helper_reproduces_the_default_hash() -> None:
    assert store_spec_hash(_unvalidated()) == INT16_HASH


def test_hash_is_sixteen_lowercase_hex_characters() -> None:
    digest = store_spec_hash(INT16_SPEC)
    assert len(digest) == 16
    assert all(character in "0123456789abcdef" for character in digest)


@pytest.mark.parametrize(
    ("changes", "field_name"),
    [
        ({"dtype": "uint8"}, "dtype"),
        ({"chunk_slices": 0}, "chunk_slices"),
        ({"chunk_slices": 32768}, "chunk_slices"),
        ({"cname": "gzip"}, "cname"),
        ({"clevel": -1}, "clevel"),
        ({"clevel": 10}, "clevel"),
        ({"shuffle": "byteshuffle"}, "shuffle"),
        ({"blocksize": -1}, "blocksize"),
        ({"window_level": 100.0}, "window_level"),
        ({"window_width": 700.0}, "window_width"),
    ],
)
def test_invalid_values_raise_naming_the_field(changes: dict[str, Any], field_name: str) -> None:
    with pytest.raises(ValueError, match=field_name):
        StoreSpec(**changes)


@pytest.mark.parametrize("chunk_slices", [1, 32767])
def test_chunk_slices_bounds_are_inclusive(chunk_slices: int) -> None:
    assert StoreSpec(chunk_slices=chunk_slices).chunk_slices == chunk_slices


@pytest.mark.parametrize("blocksize", [0, 1, 65536])
def test_blocksize_accepts_zero_and_positive_values(blocksize: int) -> None:
    assert StoreSpec(blocksize=blocksize).blocksize == blocksize


@pytest.mark.parametrize("clevel", [0, 9])
def test_clevel_bounds_are_inclusive(clevel: int) -> None:
    assert StoreSpec(clevel=clevel).clevel == clevel


def test_spec_is_frozen() -> None:
    name = "clevel"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(INT16_SPEC, name, 3)
