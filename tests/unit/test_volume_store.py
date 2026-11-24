import importlib
import json
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import zarr
from numpy.typing import NDArray
from pydantic import JsonValue

from ctpa_triage.store import volume_store
from ctpa_triage.store.spec import INT16_SPEC, store_spec_hash
from ctpa_triage.store.volume_store import (
    SHARD_PATH,
    StoreError,
    StoreLayout,
    StudyEntry,
    acquire_store_lock,
    clear_directory,
    configure_blosc,
    format_study_id,
    publish_study,
    read_volume,
    replace_study,
    scan_studies,
    verify_volume,
    voxels_sha256,
    write_volume,
)

SPEC_HASH = "0123456789abcdef"
ATTRIBUTES: dict[str, JsonValue] = {
    "spec_hash": SPEC_HASH,
    "study_id": "s0001",
    "crop": [1, 2, 3],
    "is_fallback": False,
}

# sha256 of np.arange(6, dtype=int16).reshape(1, 2, 3) - 3 as little-endian bytes
# fd ff fe ff ff ff 00 00 01 00 02 00, computed independently with hashlib over those bytes.
TINY_SHA256 = "075333d8dac8f0d1651c87d837361dab2772ebff470cb41bfaaaf4c839525ccb"

WRITE_STEPS = ["metadata_written", "shard_written", "synced"]
PUBLISH_STEPS = ["renamed", "parent_synced"]
REPLACE_STEPS = ["moved_aside", "renamed", "parents_synced", "aside_removed"]


class _StopError(Exception):
    """Raised by a fault hook to stop a protocol at one step."""


def _stop_at(target: str) -> volume_store.FaultHook:
    def hook(step: str) -> None:
        if step == target:
            raise _StopError(step)

    return hook


# numcodecs ships no type information, so the blosc module is reached through importlib.
_BLOSC = importlib.import_module("numcodecs.blosc")
_USE_THREADS = "use_threads"


@pytest.fixture(autouse=True)
def _blosc_threads_disabled() -> Iterator[None]:
    """Record numcodecs.blosc.use_threads, disable it as production code must, then restore it."""
    recorded = getattr(_BLOSC, _USE_THREADS)
    configure_blosc()
    try:
        yield
    finally:
        setattr(_BLOSC, _USE_THREADS, recorded)


def _volume(slices: int, rows: int = 16, columns: int = 16, seed: int = 0) -> NDArray[np.int16]:
    rng = np.random.default_rng(seed)
    return rng.integers(-1024, 1024, size=(slices, rows, columns), dtype=np.int16)


def _write_study(directory: Path, voxels: NDArray[np.int16]) -> str:
    directory.mkdir(parents=True)
    return write_volume(directory, voxels, INT16_SPEC, ATTRIBUTES)


def _files(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


def _tree_bytes(root: Path) -> dict[str, bytes]:
    return {name: (root / name).read_bytes() for name in _files(root)}


# Study id and layout


@pytest.mark.parametrize(("rank", "expected"), [(0, "s0000"), (42, "s0042"), (9999, "s9999")])
def test_format_study_id(rank: int, expected: str) -> None:
    assert format_study_id(rank) == expected


@pytest.mark.parametrize("rank", [-1, 10000])
def test_format_study_id_rejects_out_of_range(rank: int) -> None:
    with pytest.raises(ValueError, match="rank"):
        format_study_id(rank)


def test_layout_paths(tmp_path: Path) -> None:
    layout = StoreLayout.at(tmp_path)
    root = tmp_path / "rspect" / "derived" / "store"
    assert layout.root == root
    assert layout.studies_dir == root / "studies"
    assert layout.tmp_dir == root / "tmp"
    assert layout.quarantine_dir == root / "quarantine"
    assert layout.logs_dir == root / "logs"
    assert layout.lock_path == root / "LOCK"
    assert layout.manifest_path == root / "manifest.parquet"
    assert layout.study_dir("s0001") == root / "studies" / "s0001"
    assert layout.staging_dir("s0001", "run7") == root / "tmp" / "s0001.run7"


def test_layout_create_is_idempotent(tmp_path: Path) -> None:
    layout = StoreLayout.at(tmp_path)
    layout.create()
    marker = layout.tmp_dir / "keep"
    marker.write_text("x")
    layout.create()
    for directory in (layout.studies_dir, layout.tmp_dir, layout.quarantine_dir, layout.logs_dir):
        assert directory.is_dir()
    assert marker.read_text() == "x"


# Hash


def test_voxels_sha256_is_pinned_little_endian() -> None:
    tiny = np.arange(6, dtype=np.int16).reshape(1, 2, 3) - 3
    assert voxels_sha256(tiny) == TINY_SHA256
    assert voxels_sha256(tiny.astype(">i2")) == TINY_SHA256


def test_voxels_sha256_of_non_contiguous_and_read_only_input() -> None:
    base = _volume(4, 16, 32)
    view = base[:, :, ::2]
    assert voxels_sha256(view) == voxels_sha256(np.ascontiguousarray(view))
    base.flags.writeable = False
    assert voxels_sha256(base) == voxels_sha256(base.copy())


# Write and read


def test_round_trip(tmp_path: Path) -> None:
    voxels = _volume(9)
    digest = _write_study(tmp_path / "s0001", voxels)
    stored = read_volume(tmp_path / "s0001")
    np.testing.assert_array_equal(stored.voxels, voxels)
    assert stored.voxels.dtype == np.int16
    assert digest == voxels_sha256(voxels)
    assert stored.attributes == {
        **ATTRIBUTES,
        "schema_version": 1,
        "store_spec": {
            "blocksize": 0,
            "chunk_slices": 8,
            "clevel": 5,
            "cname": "zstd",
            "dtype": "int16",
            "shuffle": "bitshuffle",
            "version": "v1",
            "window_level": None,
            "window_width": None,
        },
        "store_spec_hash": store_spec_hash(INT16_SPEC),
        "voxels_sha256": digest,
    }
    assert "voxels=" not in repr(stored)


@pytest.mark.parametrize("fill", ["random", "zeros"])
def test_on_disk_layout_is_two_files(tmp_path: Path, fill: str) -> None:
    voxels = _volume(9) if fill == "random" else np.zeros((9, 16, 16), dtype=np.int16)
    _write_study(tmp_path / "s0001", voxels)
    assert _files(tmp_path / "s0001") == ["volume.zarr/c/0/0/0", "volume.zarr/zarr.json"]


@pytest.mark.parametrize(("slices", "shard_slices"), [(1, 8), (7, 8), (8, 8), (9, 16), (250, 256)])
def test_chunk_shard_and_codec_metadata(tmp_path: Path, slices: int, shard_slices: int) -> None:
    voxels = _volume(slices)
    _write_study(tmp_path / "s0001", voxels)
    path = tmp_path / "s0001" / "volume.zarr"
    array = zarr.open_array(store=str(path), mode="r")
    assert array.shape == (slices, 16, 16)
    assert array.chunks == (8, 16, 16)
    assert array.shards == (shard_slices, 16, 16)
    codec = array.compressors[0]
    assert isinstance(codec, zarr.codecs.BloscCodec)
    assert (codec.cname, codec.clevel, codec.shuffle, codec.typesize, codec.blocksize) == (
        "zstd",
        5,
        "bitshuffle",
        2,
        0,
    )
    sharding = json.loads((path / "zarr.json").read_text())["codecs"][0]
    assert sharding["name"] == "sharding_indexed"
    assert sharding["configuration"]["chunk_shape"] == [8, 16, 16]
    assert sharding["configuration"]["codecs"][1] == {
        "name": "blosc",
        "configuration": {
            "typesize": 2,
            "cname": "zstd",
            "clevel": 5,
            "shuffle": "bitshuffle",
            "blocksize": 0,
        },
    }
    np.testing.assert_array_equal(read_volume(tmp_path / "s0001").voxels, voxels)


def test_read_only_input_is_accepted_and_unchanged(tmp_path: Path) -> None:
    voxels = _volume(9)
    voxels.flags.writeable = False
    before = voxels.copy()
    _write_study(tmp_path / "s0001", voxels)
    np.testing.assert_array_equal(voxels, before)
    assert not voxels.flags.writeable
    np.testing.assert_array_equal(read_volume(tmp_path / "s0001").voxels, before)


def test_non_contiguous_input_is_accepted_and_unchanged(tmp_path: Path) -> None:
    base = _volume(9, 16, 32)
    view = base[:, :, ::2]
    before = base.copy()
    digest = _write_study(tmp_path / "s0001", view)
    np.testing.assert_array_equal(base, before)
    assert digest == voxels_sha256(np.ascontiguousarray(view))
    np.testing.assert_array_equal(read_volume(tmp_path / "s0001").voxels, view)
    assert verify_volume(tmp_path / "s0001")


def test_big_endian_input_is_stored_as_the_same_values(tmp_path: Path) -> None:
    voxels = _volume(3)
    _write_study(tmp_path / "s0001", voxels.astype(">i2"))
    np.testing.assert_array_equal(read_volume(tmp_path / "s0001").voxels, voxels)
    assert verify_volume(tmp_path / "s0001")


def test_write_refuses_an_existing_volume(tmp_path: Path) -> None:
    _write_study(tmp_path / "s0001", _volume(2))
    with pytest.raises(StoreError, match=r"s0001: volume\.zarr already exists"):
        write_volume(tmp_path / "s0001", _volume(2), INT16_SPEC, ATTRIBUTES)


def test_write_refuses_a_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="s0001: study directory does not exist"):
        write_volume(tmp_path / "s0001", _volume(2), INT16_SPEC, ATTRIBUTES)


@pytest.mark.parametrize(
    ("voxels", "match"),
    [
        (np.zeros((4, 4), dtype=np.int16), "3D"),
        (np.zeros((0, 4, 4), dtype=np.int16), "empty"),
        (np.zeros((2, 4, 4), dtype=np.float32), "int16"),
        (np.zeros((2, 4, 4), dtype=np.uint16), "int16"),
    ],
)
def test_write_rejects_invalid_voxels(
    tmp_path: Path, voxels: NDArray[np.int16], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        write_volume(tmp_path, voxels, INT16_SPEC, ATTRIBUTES)
    assert not (tmp_path / "volume.zarr").exists()


@pytest.mark.parametrize(
    "key", ["schema_version", "store_spec", "store_spec_hash", "voxels_sha256"]
)
def test_write_rejects_reserved_attribute_keys(tmp_path: Path, key: str) -> None:
    with pytest.raises(ValueError, match=key):
        write_volume(tmp_path, _volume(2), INT16_SPEC, {**ATTRIBUTES, key: "x"})
    assert not (tmp_path / "volume.zarr").exists()


@pytest.mark.parametrize(
    "attributes", [{"study_id": "s0001"}, {"spec_hash": 7}, {"spec_hash": None}]
)
def test_write_requires_a_string_spec_hash(
    tmp_path: Path, attributes: dict[str, JsonValue]
) -> None:
    with pytest.raises(ValueError, match="spec_hash"):
        write_volume(tmp_path, _volume(2), INT16_SPEC, attributes)
    assert not (tmp_path / "volume.zarr").exists()


def test_write_reports_each_durable_step_in_order(tmp_path: Path) -> None:
    steps: list[str] = []
    (tmp_path / "s0001").mkdir()
    write_volume(tmp_path / "s0001", _volume(2), INT16_SPEC, ATTRIBUTES, fault=steps.append)
    assert steps == WRITE_STEPS


def test_write_stopped_after_metadata_has_no_shard(tmp_path: Path) -> None:
    (tmp_path / "s0001").mkdir()
    with pytest.raises(_StopError):
        write_volume(
            tmp_path / "s0001",
            _volume(2),
            INT16_SPEC,
            ATTRIBUTES,
            fault=_stop_at("metadata_written"),
        )
    assert _files(tmp_path / "s0001") == ["volume.zarr/zarr.json"]
    assert not verify_volume(tmp_path / "s0001")


def test_read_rejects_a_missing_volume(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match=r"s0001: volume\.zarr/zarr\.json is missing"):
        read_volume(tmp_path / "s0001")


def test_read_rejects_unreadable_metadata(tmp_path: Path) -> None:
    _write_study(tmp_path / "s0001", _volume(2))
    (tmp_path / "s0001" / "volume.zarr" / "zarr.json").write_text("{not json")
    with pytest.raises(StoreError, match=r"s0001: volume\.zarr is unreadable"):
        read_volume(tmp_path / "s0001")


def test_read_rejects_an_array_that_is_not_3d_int16(tmp_path: Path) -> None:
    path = tmp_path / "s0001" / "volume.zarr"
    path.parent.mkdir()
    array = zarr.create_array(store=str(path), shape=(4, 4), dtype="float32", zarr_format=3)
    array[...] = np.ones((4, 4), dtype=np.float32)
    with pytest.raises(StoreError, match="not a 3D int16 array"):
        read_volume(tmp_path / "s0001")


def test_error_messages_contain_no_full_path(tmp_path: Path) -> None:
    with pytest.raises(StoreError) as caught:
        read_volume(tmp_path / "s0001")
    assert str(tmp_path) not in str(caught.value)


# Determinism and integrity


def test_writing_twice_gives_byte_identical_files(tmp_path: Path) -> None:
    voxels = _volume(20, 32, 32)
    _write_study(tmp_path / "a" / "s0001", voxels)
    _write_study(tmp_path / "b" / "s0001", voxels)
    first = _tree_bytes(tmp_path / "a" / "s0001")
    assert first == _tree_bytes(tmp_path / "b" / "s0001")
    assert list(first) == ["volume.zarr/c/0/0/0", "volume.zarr/zarr.json"]


def _set_nthreads(count: int) -> int:
    """Set the blosc thread count and return the previous one."""
    return int(_BLOSC.set_nthreads(count))


def _set_use_threads(value: bool | None) -> None:
    setattr(_BLOSC, _USE_THREADS, value)


def test_blosc_without_threads_is_byte_identical_for_any_thread_count(tmp_path: Path) -> None:
    """ADR 0003 assumption on blosc byte-determinism across thread counts.

    With ``use_threads`` False, which the autouse fixture sets through ``configure_blosc``, the
    thread count does not change the bytes. The in-plane size is the production 384 x 384:
    smaller chunks fit in one blosc block, where threads have nothing to split and every setting
    looks deterministic.
    """
    voxels = _volume(2, 384, 384)
    previous = _set_nthreads(1)
    try:
        outputs = []
        for threads in (1, 4):
            _set_nthreads(threads)
            directory = tmp_path / f"threads{threads}" / "s0001"
            _write_study(directory, voxels)
            outputs.append(_tree_bytes(directory))
    finally:
        _set_nthreads(previous)
    assert outputs[0] == outputs[1]


def test_threaded_blosc_codec_round_trips_but_is_not_asserted_byte_identical(
    tmp_path: Path,
) -> None:
    """Threaded blosc output was measured to differ between runs on 384 x 384 volumes (zarr
    3.4.2, numcodecs 0.17.1), even at the same thread count, so byte equality is deliberately not
    asserted. This goes around ``write_volume``, which refuses to write with threads on, and
    checks that zarr's blosc codec built from the store spec still decodes to the input."""
    plane = _volume(1, 384, 384)
    _set_use_threads(True)
    for name in ("first", "second"):
        array = zarr.create_array(
            store=str(tmp_path / name),
            shape=plane.shape,
            dtype="int16",
            chunks=plane.shape,
            compressors=volume_store._blosc_codec(INT16_SPEC),
            zarr_format=3,
        )
        array[...] = plane
    for name in ("first", "second"):
        stored = zarr.open_array(store=str(tmp_path / name), mode="r")
        np.testing.assert_array_equal(stored[...], plane)


def test_configure_blosc_disables_threads() -> None:
    for value in (True, None):
        _set_use_threads(value)
        configure_blosc()
        assert getattr(_BLOSC, _USE_THREADS) is False


@pytest.mark.parametrize("use_threads", [True, None])
def test_write_refuses_while_blosc_threads_are_enabled(
    tmp_path: Path, use_threads: bool | None
) -> None:
    _set_use_threads(use_threads)
    directory = tmp_path / "s0001"
    directory.mkdir()
    with pytest.raises(
        StoreError, match=r"^blosc threads must be disabled; call configure_blosc\(\) first$"
    ):
        write_volume(directory, _volume(2), INT16_SPEC, ATTRIBUTES)
    assert not (directory / "volume.zarr").exists()


@pytest.mark.parametrize("use_threads", [True, None])
def test_blosc_check_comes_before_validation_and_file_access(
    tmp_path: Path, use_threads: bool | None
) -> None:
    _set_use_threads(use_threads)
    with pytest.raises(StoreError, match="blosc threads must be disabled"):
        write_volume(tmp_path / "missing", np.zeros((4, 4), dtype=np.int16), INT16_SPEC, {})


@pytest.mark.parametrize("use_threads", [True, None])
def test_read_and_verify_do_not_depend_on_blosc_threads(
    tmp_path: Path, use_threads: bool | None
) -> None:
    voxels = _volume(9)
    _write_study(tmp_path / "s0001", voxels)
    _set_use_threads(use_threads)
    np.testing.assert_array_equal(read_volume(tmp_path / "s0001").voxels, voxels)
    assert verify_volume(tmp_path / "s0001")


def test_untouched_study_verifies(tmp_path: Path) -> None:
    _write_study(tmp_path / "s0001", _volume(9))
    assert verify_volume(tmp_path / "s0001")


def test_flipped_shard_byte_fails_verification(tmp_path: Path) -> None:
    _write_study(tmp_path / "s0001", _volume(9))
    shard = tmp_path / "s0001" / "volume.zarr" / "c" / "0" / "0" / "0"
    content = bytearray(shard.read_bytes())
    content[len(content) // 4] ^= 0xFF
    shard.write_bytes(bytes(content))
    assert not verify_volume(tmp_path / "s0001")


def test_missing_study_fails_verification(tmp_path: Path) -> None:
    assert not verify_volume(tmp_path / "s0001")


# fsync


def test_fsync_order_is_bottom_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    synced: list[Path] = []
    monkeypatch.setattr(volume_store, "_fsync", synced.append)
    directory = tmp_path / "s0001"
    _write_study(directory, _volume(9))
    volume = directory / "volume.zarr"

    expected = {volume, *volume.rglob("*")}
    assert set(synced) == expected | {directory}
    assert len(synced) == len(set(synced))
    position = {path: index for index, path in enumerate(synced)}
    for path in volume.rglob("*"):
        assert position[path] < position[path.parent]
    assert position[volume] < position[directory]
    assert synced[-1] == directory


def test_fsync_flushes_a_real_file_and_directory(tmp_path: Path) -> None:
    file = tmp_path / "f"
    file.write_text("x")
    volume_store._fsync(file)
    volume_store._fsync(tmp_path)


# publish_study


def _staged_and_final(tmp_path: Path, seed: int = 0) -> tuple[Path, Path, str]:
    layout = StoreLayout.at(tmp_path)
    layout.create()
    staged = layout.staging_dir("s0001", "run1")
    digest = _write_study(staged, _volume(9, seed=seed))
    return staged, layout.study_dir("s0001"), digest


def test_publish_moves_the_study(tmp_path: Path) -> None:
    staged, final, digest = _staged_and_final(tmp_path)
    steps: list[str] = []
    publish_study(staged, final, fault=steps.append)
    assert steps == PUBLISH_STEPS
    assert not staged.exists()
    assert verify_volume(final)
    assert read_volume(final).attributes["voxels_sha256"] == digest


@pytest.mark.parametrize("empty", [True, False])
def test_publish_refuses_an_existing_final(tmp_path: Path, empty: bool) -> None:
    staged, final, _ = _staged_and_final(tmp_path)
    if empty:
        final.mkdir()
    else:
        _write_study(final, _volume(3, seed=1))
    with pytest.raises(StoreError, match="s0001: the study is already published"):
        publish_study(staged, final)
    assert verify_volume(staged)


def test_publish_refuses_a_missing_staged_study(tmp_path: Path) -> None:
    layout = StoreLayout.at(tmp_path)
    layout.create()
    with pytest.raises(StoreError, match="the staged study does not exist"):
        publish_study(layout.staging_dir("s0001", "run1"), layout.study_dir("s0001"))


@pytest.mark.parametrize("step", PUBLISH_STEPS)
def test_publish_interrupted_at_any_step_is_never_partial(tmp_path: Path, step: str) -> None:
    staged, final, digest = _staged_and_final(tmp_path)
    with pytest.raises(_StopError):
        publish_study(staged, final, fault=_stop_at(step))
    if final.exists():
        assert not staged.exists()
        assert verify_volume(final)
        assert read_volume(final).attributes["voxels_sha256"] == digest
    else:
        assert verify_volume(staged)


# replace_study


def _published_and_restaged(tmp_path: Path) -> tuple[Path, Path, Path, str, str]:
    staged, final, old_digest = _staged_and_final(tmp_path, seed=0)
    publish_study(staged, final)
    new_digest = _write_study(staged, _volume(9, seed=1))
    aside = StoreLayout.at(tmp_path).tmp_dir / "s0001.run1.aside"
    return staged, final, aside, old_digest, new_digest


def test_replace_swaps_the_study_and_removes_aside(tmp_path: Path) -> None:
    staged, final, aside, old_digest, new_digest = _published_and_restaged(tmp_path)
    assert old_digest != new_digest
    steps: list[str] = []
    replace_study(staged, final, aside, fault=steps.append)
    assert steps == REPLACE_STEPS
    assert not staged.exists()
    assert not aside.exists()
    assert verify_volume(final)
    assert read_volume(final).attributes["voxels_sha256"] == new_digest


@pytest.mark.parametrize("step", REPLACE_STEPS)
def test_replace_interrupted_at_any_step_is_never_partial(tmp_path: Path, step: str) -> None:
    staged, final, aside, old_digest, new_digest = _published_and_restaged(tmp_path)
    with pytest.raises(_StopError):
        replace_study(staged, final, aside, fault=_stop_at(step))
    if final.exists():
        assert verify_volume(final)
        assert read_volume(final).attributes["voxels_sha256"] in {old_digest, new_digest}
    else:
        assert verify_volume(aside)
        assert verify_volume(staged)


def test_replace_syncs_both_parents_when_they_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged, final, aside, _, _ = _published_and_restaged(tmp_path)
    synced: list[Path] = []
    monkeypatch.setattr(volume_store, "_fsync", synced.append)
    replace_study(staged, final, aside)
    assert synced == [final.parent, aside.parent]


def test_replace_syncs_one_parent_when_aside_is_a_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged, final, _, _, _ = _published_and_restaged(tmp_path)
    synced: list[Path] = []
    monkeypatch.setattr(volume_store, "_fsync", synced.append)
    replace_study(staged, final, final.parent / "s0001.aside")
    assert synced == [final.parent]


def test_replace_refuses_a_missing_final(tmp_path: Path) -> None:
    staged, final, _ = _staged_and_final(tmp_path)
    with pytest.raises(StoreError, match="s0001: no published study to replace"):
        replace_study(staged, final, tmp_path / "aside")


def test_replace_refuses_a_missing_staged_study(tmp_path: Path) -> None:
    staged, final, aside, _, _ = _published_and_restaged(tmp_path)
    clear_directory(staged.parent)
    with pytest.raises(StoreError, match="the staged study does not exist"):
        replace_study(staged, final, aside)
    assert verify_volume(final)


def test_replace_refuses_an_existing_aside(tmp_path: Path) -> None:
    staged, final, aside, _, _ = _published_and_restaged(tmp_path)
    aside.mkdir()
    with pytest.raises(StoreError, match="the aside path already exists"):
        replace_study(staged, final, aside)
    assert verify_volume(final)


# scan_studies


def test_scan_lists_done_studies_only(tmp_path: Path) -> None:
    layout = StoreLayout.at(tmp_path)
    layout.create()
    studies = layout.studies_dir
    _write_study(studies / "s0001", _volume(2))
    (studies / "s0002").mkdir()
    _write_study(studies / "s0003", _volume(2))
    (studies / "s0003" / "volume.zarr" / "zarr.json").write_text("{broken")
    (studies / "stray.txt").write_text("x")
    _write_study(studies / "s0004.run1", _volume(2))
    (studies / "s0004.run1" / "volume.zarr" / "zarr.json").write_text(
        json.dumps({"attributes": {"spec_hash": SPEC_HASH}})
    )
    (studies / "s0005" / "volume.zarr").mkdir(parents=True)
    (studies / "s0005" / "volume.zarr" / "zarr.json").write_text("[1, 2]")
    (studies / "s0006" / "volume.zarr").mkdir(parents=True)
    (studies / "s0006" / "volume.zarr" / "zarr.json").write_text(json.dumps({"attributes": 7}))

    assert scan_studies(studies) == {
        "s0001": StudyEntry(
            study_id="s0001", spec_hash=SPEC_HASH, store_spec_hash=store_spec_hash(INT16_SPEC)
        )
    }


def test_scan_reads_only_metadata(tmp_path: Path) -> None:
    _write_study(tmp_path / "s0001", _volume(2))
    shard = tmp_path / "s0001" / "volume.zarr" / "c" / "0" / "0" / "0"
    shard.chmod(0)
    try:
        assert set(scan_studies(tmp_path)) == {"s0001"}
    finally:
        shard.chmod(0o644)


def test_scan_omits_a_study_whose_shard_is_missing(tmp_path: Path) -> None:
    _write_study(tmp_path / "s0001", _volume(2))
    _write_study(tmp_path / "s0002", _volume(2))
    (tmp_path / "s0002" / "volume.zarr").joinpath(*SHARD_PATH).unlink()
    assert set(scan_studies(tmp_path)) == {"s0001"}


def test_scan_of_an_empty_directory(tmp_path: Path) -> None:
    assert scan_studies(tmp_path) == {}


# clear_directory


def test_clear_directory_removes_every_child(tmp_path: Path) -> None:
    target = tmp_path / "tmp"
    (target / "a" / "b").mkdir(parents=True)
    (target / "a" / "b" / "f").write_text("x")
    (target / "file").write_text("x")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "kept").write_text("x")
    (target / "link").symlink_to(outside)
    clear_directory(target)
    assert target.is_dir()
    assert list(target.iterdir()) == []
    assert (outside / "kept").read_text() == "x"


# acquire_store_lock


def test_acquire_store_lock_is_exclusive_until_closed(tmp_path: Path) -> None:
    path = tmp_path / "LOCK"
    held = acquire_store_lock(path)
    assert held is not None
    try:
        assert acquire_store_lock(path) is None
    finally:
        os.close(held)
    again = acquire_store_lock(path)
    assert again is not None
    os.close(again)
