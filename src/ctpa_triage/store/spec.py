"""The versioned, hashed representation of stored volumes (ADR 0003, decision 1).

The store spec fixes how voxel values are laid out and compressed on disk. It is separate from
the preprocessing spec: chunking and codec are a lossless representation of the same values, so a
layout change changes ``store_spec_hash`` but never ``spec_hash``. Any change to a value must
change the store spec hash.
"""

import dataclasses
import hashlib
import json
from dataclasses import dataclass

STORE_SPEC_HASH_LENGTH = 16

_CNAMES = frozenset({"blosclz", "lz4", "lz4hc", "snappy", "zlib", "zstd"})
_SHUFFLES = frozenset({"noshuffle", "shuffle", "bitshuffle"})
_MAX_CHUNK_SLICES = 32767


@dataclass(frozen=True)
class StoreSpec:
    """Every parameter of the on-disk representation of one stored volume.

    ``chunk_slices`` is the number of slices per Zarr chunk; ``cname``, ``clevel``, ``shuffle``
    and ``blocksize`` (bytes, 0 means automatic) configure the blosc codec, so every codec
    parameter is covered by the hash. ``window_level`` and ``window_width`` are reserved for a
    uint8 spec and are None for int16. Any change to a value must change the hash returned by
    ``store_spec_hash``.
    """

    version: str = "v1"
    dtype: str = "int16"
    chunk_slices: int = 8
    cname: str = "zstd"
    clevel: int = 5
    shuffle: str = "bitshuffle"
    blocksize: int = 0
    window_level: float | None = None
    window_width: float | None = None

    def __post_init__(self) -> None:
        """Reject unsupported values with a ValueError that names the field."""
        if self.dtype != "int16":
            raise ValueError(
                f"dtype must be 'int16', got {self.dtype!r}; the uint8 spec is added only if "
                "the stage-1 dtype rule selects it"
            )
        if not 1 <= self.chunk_slices <= _MAX_CHUNK_SLICES:
            raise ValueError(
                f"chunk_slices must be in 1..{_MAX_CHUNK_SLICES}, got {self.chunk_slices}"
            )
        if self.cname not in _CNAMES:
            raise ValueError(f"cname must be one of {sorted(_CNAMES)}, got {self.cname!r}")
        if not 0 <= self.clevel <= 9:
            raise ValueError(f"clevel must be in 0..9, got {self.clevel}")
        if self.shuffle not in _SHUFFLES:
            raise ValueError(f"shuffle must be one of {sorted(_SHUFFLES)}, got {self.shuffle!r}")
        if self.blocksize < 0:
            raise ValueError(f"blocksize must not be negative, got {self.blocksize}")
        if self.window_level is not None:
            raise ValueError("window_level must be None for an int16 spec")
        if self.window_width is not None:
            raise ValueError("window_width must be None for an int16 spec")


def store_spec_hash(spec: StoreSpec) -> str:
    """Return the first 16 hex characters of the sha256 of the spec's canonical JSON form.

    The JSON has sorted keys and no whitespace, so the digest does not depend on field order.
    Any change to a value changes the digest.
    """
    canonical = json.dumps(dataclasses.asdict(spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:STORE_SPEC_HASH_LENGTH]


INT16_SPEC = StoreSpec()
"""Store spec v1: int16 HU, 8-slice chunks, blosc zstd level 5 with bitshuffle and automatic block
size. Any change to it must change its hash."""
