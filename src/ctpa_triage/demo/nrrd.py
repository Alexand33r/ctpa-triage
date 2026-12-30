"""Minimal reader for the gzip-compressed 3D NRRD files of CAD-PE."""

import gzip
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_VECTOR = re.compile(r"\(([^)]*)\)")
_ENCODINGS = frozenset({"gzip", "raw"})
_INT16_TYPES = frozenset({"short", "int16", "signed short", "int16_t"})
_LABEL_TYPES = {
    "unsigned short": "<u2",
    "uint16": "<u2",
    "ushort": "<u2",
    "unsigned int": "<u4",
    "uint32": "<u4",
    "uint": "<u4",
    "short": "<i2",
    "int16": "<i2",
    "int": "<i4",
    "int32": "<i4",
}


SUPPORTED_SPACE = "left-posterior-superior"


class NrrdError(Exception):
    """The file is not a 3D gzip int16 NRRD with axis-aligned spacing."""


@dataclass(frozen=True)
class NrrdVolume:
    """A volume as ``(slices, rows, columns)`` int16 HU with its spacings in millimetres."""

    voxels: NDArray[np.int16]
    z_spacing_mm: float
    row_spacing_mm: float
    column_spacing_mm: float


def _spacings(value: str) -> tuple[float, float, float]:
    vectors = [[float(part) for part in match.split(",")] for match in _VECTOR.findall(value)]
    if len(vectors) != 3 or any(len(vector) != 3 for vector in vectors):
        raise NrrdError("space directions must hold three 3D vectors")
    lengths = []
    for axis, vector in enumerate(vectors):
        off_axis = [abs(part) for index, part in enumerate(vector) if index != axis]
        if any(part > 1e-6 for part in off_axis):
            raise NrrdError("the volume is not axis-aligned")
        if vector[axis] <= 0:
            raise NrrdError("axis directions must be positive")
        lengths.append(vector[axis])
    return lengths[0], lengths[1], lengths[2]


@dataclass(frozen=True)
class _Parsed:
    fields: dict[str, str]
    payload: bytes
    sizes: list[int]
    spacings: tuple[float, float, float]


def _parse(path: Path) -> _Parsed:
    raw = path.read_bytes()
    split = raw.find(b"\n\n")
    if not raw.startswith(b"NRRD") or split < 0:
        raise NrrdError("not an NRRD file")
    fields: dict[str, str] = {}
    for line in raw[:split].decode("ascii", errors="replace").splitlines()[1:]:
        key, separator, value = line.partition(":")
        if separator and not line.startswith("#"):
            fields[key.strip()] = value.strip()
    if fields.get("space") != SUPPORTED_SPACE:
        raise NrrdError(f"only the {SUPPORTED_SPACE} space is supported")
    if fields.get("dimension") != "3":
        raise NrrdError("only 3D volumes are supported")
    if fields.get("encoding") not in _ENCODINGS:
        raise NrrdError("only gzip and raw encodings are supported")
    if fields.get("endian", "little") != "little":
        raise NrrdError("only little-endian data is supported")
    sizes = [int(part) for part in fields.get("sizes", "").split()]
    if len(sizes) != 3 or min(sizes) < 1:
        raise NrrdError("sizes must hold three positive integers")
    spacing_x, spacing_y, spacing_z = _spacings(fields.get("space directions", ""))
    return _Parsed(fields, raw[split + 2 :], sizes, (spacing_z, spacing_y, spacing_x))


def _decode(parsed: _Parsed, dtype: str) -> NDArray[np.generic]:
    raw = gzip.decompress(parsed.payload) if parsed.fields["encoding"] == "gzip" else parsed.payload
    data = np.frombuffer(raw, dtype=dtype)
    if data.size != parsed.sizes[0] * parsed.sizes[1] * parsed.sizes[2]:
        raise NrrdError("the data does not match the sizes")
    return data.reshape(parsed.sizes[::-1])


def read_nrrd(path: Path) -> NrrdVolume:
    """Read a gzip or raw int16 NRRD whose axes are x, y, z.

    The axes run to the patient's left (x), posterior (y) and superior (z): the header must say
    ``left-posterior-superior`` with positive axis-aligned directions, so no flip is hidden.

    Raises:
        NrrdError: the file is not an NRRD, or its type, encoding or geometry is unsupported.
    """
    parsed = _parse(path)
    if parsed.fields.get("type") not in _INT16_TYPES:
        raise NrrdError("only int16 data is supported")
    voxels = _decode(parsed, "<i2").astype(np.int16, copy=False)
    spacing_z, spacing_y, spacing_x = parsed.spacings
    return NrrdVolume(voxels, spacing_z, spacing_y, spacing_x)


def read_labels(path: Path) -> tuple[NDArray[np.uint32], tuple[float, float, float]]:
    """Read an integer label NRRD as ``(slices, rows, columns)`` and its z, y, x spacing.

    Raises:
        NrrdError: the file is not an NRRD, or its type, encoding or geometry is unsupported.
    """
    parsed = _parse(path)
    dtype = _LABEL_TYPES.get(parsed.fields.get("type", ""))
    if dtype is None:
        raise NrrdError("only 16 or 32 bit integer labels are supported")
    decoded = _decode(parsed, dtype)
    if int(decoded.min()) < 0:
        raise NrrdError("labels must not be negative")
    labels = decoded.astype(np.uint32)
    return labels, parsed.spacings
