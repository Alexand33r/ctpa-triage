"""Write, read, verify, publish and scan stored study volumes (ADR 0003, decisions 1, 2 and 4).

One study is one Zarr v3 array in ``<study_dir>/volume.zarr``: one shard covering the whole study,
inner chunks of ``chunk_slices`` slices, blosc compression from the store spec. On disk it is
exactly two files, ``zarr.json`` and ``c/0/0/0``.

A study is staged under ``tmp/`` and published by one directory rename, so after a ``kill -9`` or
any other process death every study is fully published or absent. Files and directories are
flushed with ``os.fsync`` only; no power-loss guarantee is claimed and ``F_FULLFSYNC`` is not used.

Functions that change the store take an optional fault hook. It is called with a step name
immediately after each durable step, so tests can stop the protocol at that point:

- ``write_volume``: ``metadata_written`` (``zarr.json`` with all attributes exists),
  ``shard_written`` (the shard file is complete), ``synced`` (every file and directory up to the
  study directory is flushed).
- ``publish_study``: ``renamed`` (the study is at its final path), ``parent_synced``.
- ``replace_study``: ``moved_aside`` (the old study is at ``aside``, the final path is absent),
  ``renamed`` (the new study is at its final path), ``parents_synced``, ``aside_removed``.

Error messages name study directories by their last path component (the study id) only, never by
a full path, which would contain the home directory.
"""

import dataclasses
import fcntl
import hashlib
import importlib
import json
import math
import os
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_args

import numpy as np
import zarr
from numpy.typing import NDArray
from pydantic import JsonValue
from zarr.codecs import BloscCodec
from zarr.codecs.blosc import BloscCnameLiteral, BloscShuffleLiteral

from ctpa_triage.store.spec import StoreSpec, store_spec_hash

FaultHook = Callable[[str], None]

SCHEMA_VERSION = 1
VOLUME_DIRNAME = "volume.zarr"
METADATA_FILENAME = "zarr.json"
SHARD_PATH = ("c", "0", "0", "0")
"""The path of the one shard file inside ``volume.zarr``."""
RESERVED_ATTRIBUTES = frozenset(
    {"schema_version", "store_spec", "store_spec_hash", "voxels_sha256"}
)
MAX_STUDY_RANK = 9999

_STORE_SUBPATH = ("rspect", "derived", "store")
# numcodecs ships no type information, so its blosc module is reached through this adapter.
_NUMCODECS_BLOSC = importlib.import_module("numcodecs.blosc")
_USE_THREADS_ATTRIBUTE = "use_threads"
_BLOSC_CNAMES: dict[str, BloscCnameLiteral] = {name: name for name in get_args(BloscCnameLiteral)}
_BLOSC_SHUFFLES: dict[str, BloscShuffleLiteral] = {
    name: name for name in get_args(BloscShuffleLiteral)
}


class StoreError(Exception):
    """A store operation found the store in a state it cannot proceed from."""


def configure_blosc() -> None:
    """Disable blosc threads by setting ``numcodecs.blosc.use_threads`` to False.

    Threaded blosc output is not byte-deterministic: shard bytes were measured to differ between
    runs, even at the same thread count, so a rerun would not reproduce a stored study. Every
    process that writes volumes must call this once at startup, and ``write_volume`` refuses to
    write otherwise. Reading and verifying do not depend on it.
    """
    setattr(_NUMCODECS_BLOSC, _USE_THREADS_ATTRIBUTE, False)


def format_study_id(rank: int) -> str:
    """Return the study id for a study's rank in archive offset order, for example ``s0042``.

    Raises:
        ValueError: ``rank`` is outside 0..9999.
    """
    if not 0 <= rank <= MAX_STUDY_RANK:
        raise ValueError(f"rank must be in 0..{MAX_STUDY_RANK}, got {rank}")
    return f"s{rank:04d}"


@dataclass(frozen=True)
class StoreLayout:
    """The paths of one store, rooted at ``<data_dir>/rspect/derived/store``."""

    root: Path

    @classmethod
    def at(cls, data_dir: Path) -> "StoreLayout":
        """Return the layout of the store under ``data_dir``."""
        return cls(root=data_dir.joinpath(*_STORE_SUBPATH))

    @property
    def studies_dir(self) -> Path:
        """Published studies, one directory per study id."""
        return self.root / "studies"

    @property
    def tmp_dir(self) -> Path:
        """Staging area on the same filesystem, wiped at startup."""
        return self.root / "tmp"

    @property
    def quarantine_dir(self) -> Path:
        """One JSON record per quarantined study."""
        return self.root / "quarantine"

    @property
    def logs_dir(self) -> Path:
        """One log file per run."""
        return self.root / "logs"

    @property
    def lock_path(self) -> Path:
        """The lock file that allows one runner at a time."""
        return self.root / "LOCK"

    @property
    def manifest_path(self) -> Path:
        """The rebuildable manifest snapshot."""
        return self.root / "manifest.parquet"

    def study_dir(self, study_id: str) -> Path:
        """Return the published directory of a study."""
        return self.studies_dir / study_id

    def staging_dir(self, study_id: str, run_id: str) -> Path:
        """Return the staging directory of a study in one run, ``tmp/<study_id>.<run_id>``."""
        return self.tmp_dir / f"{study_id}.{run_id}"

    def create(self) -> None:
        """Create the store directories. Existing directories are kept."""
        for directory in (self.studies_dir, self.tmp_dir, self.quarantine_dir, self.logs_dir):
            directory.mkdir(parents=True, exist_ok=True)


def voxels_sha256(voxels: NDArray[np.int16]) -> str:
    """Return the sha256 hex digest of the voxels as C-order little-endian int16 bytes.

    A C-contiguous little-endian array is hashed in place without a copy. Any other layout or
    byte order is converted one slice at a time, so the whole array is never copied.
    """
    digest = hashlib.sha256()
    little_endian = np.dtype("<i2")
    if voxels.flags.c_contiguous and voxels.dtype == little_endian:
        digest.update(memoryview(voxels))
    else:
        for plane in voxels:
            digest.update(memoryview(np.ascontiguousarray(plane, dtype=little_endian)))
    return digest.hexdigest()


def write_volume(
    directory: Path,
    voxels: NDArray[np.int16],
    spec: StoreSpec,
    attributes: Mapping[str, JsonValue],
    *,
    fault: FaultHook | None = None,
) -> str:
    """Write ``directory/volume.zarr``, flush it to disk and return the voxels' sha256.

    The array has chunks of ``spec.chunk_slices`` slices and one shard covering the whole study,
    rounded up to a multiple of the chunk. The stored attributes are the caller's plus
    ``schema_version``, ``store_spec``, ``store_spec_hash`` and ``voxels_sha256``, with sorted
    keys. The input array is neither copied nor modified, and read-only arrays are accepted.

    Raises:
        StoreError: blosc threads are not disabled (see ``configure_blosc``), ``directory`` does
            not exist, or it already holds ``volume.zarr``.
        ValueError: the array is not a non-empty 3D int16 array, ``spec_hash`` is missing or not
            a string, or a caller attribute uses a reserved key.
    """
    if _blosc_use_threads() is not False:
        raise StoreError("blosc threads must be disabled; call configure_blosc() first")
    _check_voxels(voxels, spec)
    if not isinstance(attributes.get("spec_hash"), str):
        raise ValueError("attributes must contain spec_hash as a string")
    reserved = sorted(RESERVED_ATTRIBUTES.intersection(attributes))
    if reserved:
        raise ValueError(f"attributes use reserved keys: {', '.join(reserved)}")
    if not directory.is_dir():
        raise StoreError(f"{directory.name}: study directory does not exist")
    path = directory / VOLUME_DIRNAME
    if path.exists():
        raise StoreError(f"{directory.name}: {VOLUME_DIRNAME} already exists")

    digest = voxels_sha256(voxels)
    merged: dict[str, Any] = {
        **attributes,
        "schema_version": SCHEMA_VERSION,
        "store_spec": dict(sorted(dataclasses.asdict(spec).items())),
        "store_spec_hash": store_spec_hash(spec),
        "voxels_sha256": digest,
    }
    array = _create_array(path, voxels.shape, spec, dict(sorted(merged.items())))
    _notify(fault, "metadata_written")
    array[...] = voxels
    _notify(fault, "shard_written")
    _sync_tree(path)
    _fsync(directory)
    _notify(fault, "synced")
    return digest


@dataclass(frozen=True)
class StoredVolume:
    """The voxels and attributes of one stored study."""

    voxels: NDArray[np.int16] = field(repr=False)
    attributes: dict[str, Any]


def read_volume(directory: Path) -> StoredVolume:
    """Read the voxels and attributes of ``directory/volume.zarr``.

    Raises:
        StoreError: ``volume.zarr`` or its ``zarr.json`` is missing, or the array cannot be read.
    """
    path = directory / VOLUME_DIRNAME
    if not (path / METADATA_FILENAME).is_file():
        raise StoreError(f"{directory.name}: {VOLUME_DIRNAME}/{METADATA_FILENAME} is missing")
    try:
        array = zarr.open_array(store=str(path), mode="r")
        attributes = dict(array.attrs)
        voxels = np.asarray(array[...])
    # zarr and the codecs raise many exception types for damaged metadata or chunks.
    except Exception as error:
        raise StoreError(
            f"{directory.name}: {VOLUME_DIRNAME} is unreadable ({type(error).__name__})"
        ) from None
    if voxels.dtype != np.int16 or voxels.ndim != 3:
        raise StoreError(f"{directory.name}: {VOLUME_DIRNAME} is not a 3D int16 array")
    return StoredVolume(voxels=voxels, attributes=attributes)


def verify_volume(directory: Path) -> bool:
    """Return True only if the stored voxels hash to the ``voxels_sha256`` attribute.

    A damaged shard can decode without an error, so this recomputes the hash of the decoded
    voxels. Any read or decode error returns False.
    """
    try:
        stored = read_volume(directory)
    except StoreError:
        return False
    return stored.attributes.get("voxels_sha256") == voxels_sha256(stored.voxels)


def publish_study(staged: Path, final: Path, *, fault: FaultHook | None = None) -> None:
    """Publish a staged study by renaming it to its final path, then flush the parent.

    The existence check is not atomic with the rename; only one runner holds the store lock.

    Raises:
        StoreError: ``final`` already exists, even as an empty directory, or ``staged`` is
            missing.
    """
    if final.exists():
        raise StoreError(f"{final.name}: the study is already published")
    if not staged.is_dir():
        raise StoreError(f"{staged.name}: the staged study does not exist")
    staged.rename(final)
    _notify(fault, "renamed")
    _fsync(final.parent)
    _notify(fault, "parent_synced")


def replace_study(
    staged: Path, final: Path, aside: Path, *, fault: FaultHook | None = None
) -> None:
    """Replace a published study with a staged one: the redo case for a hash mismatch.

    Replacing a non-empty directory is not atomic, so this uses two renames: ``final`` to
    ``aside``, then ``staged`` to ``final``. A crash between them leaves ``final`` absent, which
    counts as not done, never half. ``aside`` is deleted last.

    Raises:
        StoreError: ``final`` or ``staged`` is missing, or ``aside`` exists.
    """
    if not final.is_dir():
        raise StoreError(f"{final.name}: no published study to replace")
    if not staged.is_dir():
        raise StoreError(f"{staged.name}: the staged study does not exist")
    if aside.exists():
        raise StoreError(f"{aside.name}: the aside path already exists")
    final.rename(aside)
    _notify(fault, "moved_aside")
    staged.rename(final)
    _notify(fault, "renamed")
    _fsync(final.parent)
    if aside.parent != final.parent:
        _fsync(aside.parent)
    _notify(fault, "parents_synced")
    shutil.rmtree(aside)
    _notify(fault, "aside_removed")


@dataclass(frozen=True)
class StudyEntry:
    """A published study found by ``scan_studies``."""

    study_id: str
    spec_hash: str
    store_spec_hash: str


def scan_studies(studies_dir: Path) -> dict[str, StudyEntry]:
    """Return the published studies under ``studies_dir``, keyed by study id.

    A study is listed when ``<study_id>/volume.zarr/zarr.json`` parses and carries string
    ``spec_hash`` and ``store_spec_hash`` attributes, and the shard file exists. Only ``zarr.json``
    is read; the shard is checked with a stat and never read. Every other directory, stray file,
    unreadable ``zarr.json`` or missing shard is absent from the result.
    """
    entries: dict[str, StudyEntry] = {}
    for child in sorted(studies_dir.iterdir()):
        if not child.is_dir():
            continue
        try:
            document = json.loads((child / VOLUME_DIRNAME / METADATA_FILENAME).read_bytes())
        except (OSError, ValueError):
            continue
        attributes = document.get("attributes") if isinstance(document, dict) else None
        if not isinstance(attributes, dict):
            continue
        spec_hash = attributes.get("spec_hash")
        layout_hash = attributes.get("store_spec_hash")
        if not (isinstance(spec_hash, str) and isinstance(layout_hash, str)):
            continue
        if child.joinpath(VOLUME_DIRNAME, *SHARD_PATH).is_file():
            entries[child.name] = StudyEntry(
                study_id=child.name, spec_hash=spec_hash, store_spec_hash=layout_hash
            )
    return entries


def acquire_store_lock(path: Path) -> int | None:
    """Return a descriptor holding an exclusive flock on ``path``, or None if it is held.

    The file is created if it does not exist. The caller releases the lock with ``os.close``.
    """
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        return None
    return descriptor


def clear_directory(directory: Path) -> None:
    """Delete every child of ``directory`` and keep ``directory`` itself."""
    for child in directory.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def _check_voxels(voxels: NDArray[np.int16], spec: StoreSpec) -> None:
    """Require a non-empty 3D array whose dtype matches the spec, in either byte order."""
    if voxels.ndim != 3:
        raise ValueError(f"voxels must be 3D, got {voxels.ndim} dimensions")
    if voxels.size == 0:
        raise ValueError(f"voxels must not be empty, got shape {voxels.shape}")
    if voxels.dtype.newbyteorder("=") != np.dtype(spec.dtype):
        raise ValueError(f"voxels must be {spec.dtype}, got {voxels.dtype}")


def _create_array(
    path: Path, shape: tuple[int, ...], spec: StoreSpec, attributes: dict[str, Any]
) -> zarr.Array[Any]:
    """Create the Zarr v3 array with one whole-study shard and the spec's blosc codec.

    Empty chunks are written too, so the shard file always exists.
    """
    slices, rows, columns = shape
    chunk = spec.chunk_slices
    return zarr.create_array(
        store=str(path),
        shape=shape,
        dtype=spec.dtype,
        chunks=(chunk, rows, columns),
        shards=(math.ceil(slices / chunk) * chunk, rows, columns),
        compressors=_blosc_codec(spec),
        fill_value=0,
        attributes=attributes,
        zarr_format=3,
        config={"write_empty_chunks": True},
    )


def _blosc_use_threads() -> bool | None:
    """Return the current value of ``numcodecs.blosc.use_threads``: True, False or None (auto)."""
    value: object = getattr(_NUMCODECS_BLOSC, _USE_THREADS_ATTRIBUTE)
    return value if isinstance(value, bool) else None


def _blosc_codec(spec: StoreSpec) -> BloscCodec:
    """Return the blosc codec of the spec. ``typesize`` is left to zarr, which infers it from the
    dtype; the shuffle is always explicit, because zarr would otherwise choose one."""
    return BloscCodec(
        cname=_BLOSC_CNAMES[spec.cname],
        clevel=spec.clevel,
        shuffle=_BLOSC_SHUFFLES[spec.shuffle],
        blocksize=spec.blocksize,
    )


def _sync_tree(root: Path) -> None:
    """Flush every file and directory under ``root`` bottom-up, ``root`` itself last."""
    for dirpath, _, filenames in os.walk(root, topdown=False):
        current = Path(dirpath)
        for filename in sorted(filenames):
            _fsync(current / filename)
        _fsync(current)


def _fsync(path: Path) -> None:
    """Flush one file or directory with ``os.fsync``. ``F_FULLFSYNC`` is deliberately not used."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _notify(fault: FaultHook | None, step: str) -> None:
    if fault is not None:
        fault(step)
