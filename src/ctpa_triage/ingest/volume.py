"""Turn the DICOM entries of one study into a sorted int16 Hounsfield volume with its geometry.

A DICOM stream carries no checksum of its own, so corruption inside the stream that still decodes
is caught only by the zip CRC32 that ``fetch.py`` verifies for every entry.

Error messages refer to entries by their position within the study and to tags by keyword. They
never contain entry file names, UIDs other than the transfer syntax or other DICOM identifiers.
"""

import io
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pydicom
from numpy.typing import NDArray
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian, JPEGLosslessSV1

from ctpa_triage.ingest.errors import (
    DicomParseError,
    HuRangeError,
    InconsistentSliceGeometryError,
    UnsupportedOrientationError,
    UnsupportedPixelEncodingError,
)
from ctpa_triage.ingest.fetch import FetchedEntry
from ctpa_triage.preprocessing.spec import DEFAULT_SPEC, PreprocessSpec

ACCEPTED_TRANSFER_SYNTAXES = frozenset(
    {str(ImplicitVRLittleEndian), str(ExplicitVRLittleEndian), str(JPEGLosslessSV1)}
)
ORIENTATION_ATOL = 1e-3
PIXEL_SPACING_ATOL_MM = 1e-4
DUPLICATE_POSITION_MM = 1e-3
MIN_SLICES = 2

_AXIAL = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
_AXIAL_ROT180 = (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0)
_INT16 = np.iinfo(np.int16)


@dataclass(frozen=True)
class StudyGeometry:
    """Source geometry and encoding of one study. All floats are plain Python floats.

    ``image_orientation`` is always the source value. When ``inplane_rot180`` is true, the voxels
    were rotated by 180 degrees in-plane, and the voxels and all downstream in-plane crop
    coordinates are in the rotated frame, not in the source frame.
    """

    slice_count: int
    rows: int
    columns: int
    row_spacing_mm: float
    column_spacing_mm: float
    slice_thickness_mm: float | None
    z_spacing_median_mm: float
    z_spacing_min_mm: float
    z_spacing_max_mm: float
    kvp: float | None
    convolution_kernel: str | None
    bits_stored: int
    pixel_representation: int
    transfer_syntax_uid: str
    image_orientation: tuple[float, float, float, float, float, float]
    patient_position: str | None
    instance_direction: int
    inplane_rot180: bool


@dataclass(frozen=True)
class HuVolume:
    """A read-only, C-contiguous int16 HU volume of shape (slices, rows, columns), sorted
    ascending along the slice normal, with the geometry of its study."""

    voxels: NDArray[np.int16] = field(repr=False)
    geometry: StudyGeometry


@dataclass
class _Slice:
    """The parsed dataset of one entry and the tag values read from it."""

    position: int
    dataset: Dataset | None
    transfer_syntax: str
    rows: int
    columns: int
    bits_stored: int
    pixel_representation: int
    spacing: tuple[float, ...]
    orientation: tuple[float, ...]
    image_position: tuple[float, ...]
    slope: float
    intercept: float
    thickness: float | None
    kvp: float | None
    kernel: str | None
    patient_position: str | None
    instance_number: int | None
    projection: float = 0.0


def build_volume(entries: Iterable[FetchedEntry], spec: PreprocessSpec = DEFAULT_SPEC) -> HuVolume:
    """Parse, check, sort and decode the slices of one study into an int16 HU volume.

    Each entry is parsed as it arrives and only its dataset is kept. Slices are sorted by the
    projection of ImagePositionPatient onto the slice normal, and each slice is converted with
    its own RescaleSlope and RescaleIntercept. Values are not clipped. Slices whose orientation is
    rotated by 180 degrees in-plane are rotated back to the standard axial orientation; both
    orientations are matched within ``spec.orientation_atol`` per component.

    Raises:
        DicomParseError: an entry is not DICOM, or a required tag is missing or invalid.
        UnsupportedPixelEncodingError: the pixel encoding is not supported or does not decode.
        InconsistentSliceGeometryError: the slices do not form one volume.
        UnsupportedOrientationError: the orientation is neither of the two accepted ones.
        HuRangeError: a converted value lies outside the int16 range.
    """
    slices = [_read_slice(entry) for entry in entries]
    _check_consistent(slices)
    rot180 = _is_rotated_180(slices[0].orientation, spec.orientation_atol)
    ordered = _sorted_by_normal(slices)
    voxels = _decode(ordered, rot180)
    return HuVolume(voxels=voxels, geometry=_geometry(ordered, rot180))


def _read_slice(entry: FetchedEntry) -> _Slice:
    """Parse one entry, read its required tags and check its pixel encoding."""
    position = entry.position
    try:
        dataset = pydicom.dcmread(io.BytesIO(entry.data))
    # pydicom raises many exception types for malformed input, and their messages may quote
    # values from the stream, so every failure is mapped to one message without the cause.
    except Exception:
        raise DicomParseError(f"entry {position}: not parseable as DICOM") from None

    transfer_syntax = str(_required(dataset.file_meta, "TransferSyntaxUID", position))
    record = _Slice(
        position=position,
        dataset=dataset,
        transfer_syntax=transfer_syntax,
        rows=_integer(dataset, "Rows", position),
        columns=_integer(dataset, "Columns", position),
        bits_stored=_integer(dataset, "BitsStored", position),
        pixel_representation=_integer(dataset, "PixelRepresentation", position),
        spacing=_spacing(dataset, position),
        orientation=_numbers(dataset, "ImageOrientationPatient", position, 6),
        image_position=_numbers(dataset, "ImagePositionPatient", position, 3),
        slope=_numbers(dataset, "RescaleSlope", position, 1)[0],
        intercept=_numbers(dataset, "RescaleIntercept", position, 1)[0],
        thickness=_optional_number(dataset, "SliceThickness", position),
        kvp=_optional_number(dataset, "KVP", position),
        kernel=_optional_kernel(dataset, position),
        patient_position=_diagnostic_position(dataset),
        instance_number=_diagnostic_instance_number(dataset),
    )
    samples = _integer(dataset, "SamplesPerPixel", position)
    photometric = str(_required(dataset, "PhotometricInterpretation", position)).strip()
    bits_allocated = _integer(dataset, "BitsAllocated", position)
    _required(dataset, "PixelData", position)
    _check_encoding(record, samples, photometric, bits_allocated)
    return record


def _required(dataset: Dataset, keyword: str, position: int) -> Any:
    """Return the value of a required tag, rejecting a missing, empty or unreadable one."""
    value = _value(dataset, keyword, position)
    if value is None:
        raise _invalid(keyword, position)
    return value


def _value(dataset: Dataset, keyword: str, position: int) -> Any:
    """Return the value of a tag, or None when it is missing or empty."""
    try:
        value = dataset.get(keyword)
    # Values are converted lazily on access, and a malformed element can raise many exception
    # types (for example BytesLengthException for a US element of odd length).
    except Exception:
        raise _invalid(keyword, position) from None
    if isinstance(value, str | bytes | MultiValue) and len(value) == 0:
        return None
    return value


def _invalid(keyword: str, position: int) -> DicomParseError:
    return DicomParseError(f"entry {position}: tag {keyword} is missing or invalid")


def _integer(dataset: Dataset, keyword: str, position: int) -> int:
    """Return a single integer tag value."""
    value = _required(dataset, keyword, position)
    if not isinstance(value, int) or isinstance(value, bool):
        raise _invalid(keyword, position)
    return value


def _numbers(dataset: Dataset, keyword: str, position: int, count: int) -> tuple[float, ...]:
    """Return exactly ``count`` finite numbers from a tag."""
    return _parse_numbers(_required(dataset, keyword, position), keyword, position, count)


def _spacing(dataset: Dataset, position: int) -> tuple[float, ...]:
    """Return the two PixelSpacing values, rejecting a non-positive one."""
    spacing = _numbers(dataset, "PixelSpacing", position, 2)
    if not all(value > 0 for value in spacing):
        raise _invalid("PixelSpacing", position)
    return spacing


def _parse_numbers(value: Any, keyword: str, position: int, count: int) -> tuple[float, ...]:
    items = list(value) if isinstance(value, MultiValue | list | tuple) else [value]
    try:
        numbers = tuple(float(item) for item in items)
    except (TypeError, ValueError, OverflowError):
        raise _invalid(keyword, position) from None
    if len(numbers) != count or not all(math.isfinite(number) for number in numbers):
        raise _invalid(keyword, position)
    return numbers


def _optional_number(dataset: Dataset, keyword: str, position: int) -> float | None:
    """Return a single number from an optional tag, or None when it is absent or empty."""
    value = _value(dataset, keyword, position)
    return None if value is None else _parse_numbers(value, keyword, position, 1)[0]


def _optional_kernel(dataset: Dataset, position: int) -> str | None:
    """Return ConvolutionKernel with multiple values joined by "/", or None when absent."""
    value = _value(dataset, "ConvolutionKernel", position)
    if value is None:
        return None
    parts = list(value) if isinstance(value, MultiValue) else [value]
    return "/".join(str(part) for part in parts)


def _diagnostic_position(dataset: Dataset) -> str | None:
    """Return PatientPosition stripped, or None when absent, empty, unreadable or not a string.

    The tag is diagnostic metadata, so a malformed value never raises.
    """
    try:
        value = _value(dataset, "PatientPosition", 0)
    except DicomParseError:
        return None
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _diagnostic_instance_number(dataset: Dataset) -> int | None:
    """Return InstanceNumber, or None when absent, empty, unreadable or not a single integer."""
    try:
        value = _value(dataset, "InstanceNumber", 0)
    except DicomParseError:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        return None
    return value


def _instance_direction(ordered: list[_Slice]) -> int:
    """Return +1 if InstanceNumber strictly rises along the sorted order, -1 if it strictly
    falls and 0 otherwise."""
    numbers = [record.instance_number for record in ordered]
    if any(number is None for number in numbers):
        return 0
    steps = np.diff(np.asarray(numbers, dtype=np.int64))
    if np.all(steps > 0):
        return 1
    if np.all(steps < 0):
        return -1
    return 0


def _check_encoding(record: _Slice, samples: int, photometric: str, bits_allocated: int) -> None:
    """Reject pixel encodings that this module does not decode, before any decoding."""
    position = record.position
    if record.transfer_syntax not in ACCEPTED_TRANSFER_SYNTAXES:
        raise UnsupportedPixelEncodingError(
            f"entry {position}: transfer syntax {record.transfer_syntax} is not supported"
        )
    if samples != 1:
        raise UnsupportedPixelEncodingError(f"entry {position}: SamplesPerPixel must be 1")
    if photometric != "MONOCHROME2":
        raise UnsupportedPixelEncodingError(
            f"entry {position}: PhotometricInterpretation must be MONOCHROME2"
        )
    if bits_allocated != 16:
        raise UnsupportedPixelEncodingError(f"entry {position}: BitsAllocated must be 16")
    if record.pixel_representation == 1:
        if record.bits_stored != 16:
            raise UnsupportedPixelEncodingError(
                f"entry {position}: signed pixel data requires BitsStored 16"
            )
    elif record.pixel_representation == 0:
        if not 1 <= record.bits_stored <= 16:
            raise UnsupportedPixelEncodingError(
                f"entry {position}: unsigned pixel data requires BitsStored 1 to 16"
            )
    else:
        raise UnsupportedPixelEncodingError(f"entry {position}: PixelRepresentation must be 0 or 1")


def _check_consistent(slices: list[_Slice]) -> None:
    """Require at least two slices that agree on shape, orientation, spacing and encoding."""
    if len(slices) < MIN_SLICES:
        raise InconsistentSliceGeometryError(
            f"a study needs at least {MIN_SLICES} slices, got {len(slices)}"
        )
    first = slices[0]
    for record in slices[1:]:
        position = record.position
        if (record.rows, record.columns) != (first.rows, first.columns):
            raise InconsistentSliceGeometryError(f"entry {position}: Rows or Columns differ")
        if not np.allclose(record.orientation, first.orientation, rtol=0, atol=ORIENTATION_ATOL):
            raise InconsistentSliceGeometryError(
                f"entry {position}: ImageOrientationPatient differs"
            )
        difference = float(np.max(np.abs(np.subtract(record.spacing, first.spacing))))
        if difference > PIXEL_SPACING_ATOL_MM:
            raise InconsistentSliceGeometryError(
                f"entry {position}: PixelSpacing differs by {difference:.6f} mm "
                f"(tolerance {PIXEL_SPACING_ATOL_MM} mm)"
            )
        if record.bits_stored != first.bits_stored:
            raise InconsistentSliceGeometryError(f"entry {position}: BitsStored differs")
        if record.pixel_representation != first.pixel_representation:
            raise InconsistentSliceGeometryError(f"entry {position}: PixelRepresentation differs")
        if record.transfer_syntax != first.transfer_syntax:
            raise InconsistentSliceGeometryError(f"entry {position}: transfer syntax differs")


def _is_rotated_180(orientation: tuple[float, ...], atol: float) -> bool:
    """Return False for the standard axial orientation and True for its 180 degree in-plane
    rotation, each matched within ``atol`` per component, inclusive. Reject anything else."""
    for accepted, rotated in ((_AXIAL, False), (_AXIAL_ROT180, True)):
        if all(
            abs(value - target) <= atol for value, target in zip(orientation, accepted, strict=True)
        ):
            return rotated
    raise UnsupportedOrientationError(
        "unsupported slice orientation: neither standard axial nor rotated by 180 degrees in-plane"
    )


def _sorted_by_normal(slices: list[_Slice]) -> list[_Slice]:
    """Sort slices ascending along the slice normal and reject duplicate positions."""
    orientation = np.asarray(slices[0].orientation)
    normal = np.cross(orientation[:3], orientation[3:])
    for record in slices:
        record.projection = float(np.dot(record.image_position, normal))
    ordered = sorted(slices, key=lambda record: record.projection)
    gaps = np.diff([record.projection for record in ordered])
    if np.any(gaps < DUPLICATE_POSITION_MM):
        raise InconsistentSliceGeometryError(
            f"{int(np.sum(gaps < DUPLICATE_POSITION_MM))} slices duplicate another slice position"
        )
    return ordered


def _decode(ordered: list[_Slice], rot180: bool) -> NDArray[np.int16]:
    """Decode each slice in order into HU and release its dataset once it is decoded.

    With ``rot180`` each slice is rotated by 180 degrees in-plane as it is stored.
    """
    first = ordered[0]
    shape = (first.rows, first.columns)
    expected_dtype = np.dtype(np.int16 if first.pixel_representation == 1 else np.uint16)
    voxels = np.empty((len(ordered), *shape), dtype=np.int16)
    for index, record in enumerate(ordered):
        dataset = record.dataset
        record.dataset = None
        assert dataset is not None
        try:
            stored = dataset.pixel_array
        # pydicom and its plugins raise many exception types for undecodable data, and their
        # messages may quote values from the stream, so only the class name is reported.
        except Exception as error:
            raise UnsupportedPixelEncodingError(
                f"entry {record.position}: pixel data could not be decoded ({type(error).__name__})"
            ) from None
        del dataset
        if stored.shape != shape or stored.dtype != expected_dtype:
            raise UnsupportedPixelEncodingError(
                f"entry {record.position}: decoded pixel data has the wrong shape or dtype"
            )
        hu = np.rint(stored.astype(np.float64) * record.slope + record.intercept)
        lowest, highest = float(hu.min()), float(hu.max())
        if lowest < _INT16.min or highest > _INT16.max:
            raise HuRangeError(
                f"slice {index} (entry {record.position}): HU values from {lowest:.0f} to "
                f"{highest:.0f} lie outside the int16 range"
            )
        voxels[index] = (hu[::-1, ::-1] if rot180 else hu).astype(np.int16)
    voxels.flags.writeable = False
    return voxels


def _geometry(ordered: list[_Slice], rot180: bool) -> StudyGeometry:
    """Summarise the source geometry of the sorted slices."""
    first = ordered[0]
    o0, o1, o2, o3, o4, o5 = first.orientation
    gaps = np.diff([record.projection for record in ordered])
    thicknesses = [record.thickness for record in ordered if record.thickness is not None]
    return StudyGeometry(
        slice_count=len(ordered),
        rows=first.rows,
        columns=first.columns,
        row_spacing_mm=float(first.spacing[0]),
        column_spacing_mm=float(first.spacing[1]),
        slice_thickness_mm=float(np.median(thicknesses)) if thicknesses else None,
        z_spacing_median_mm=float(np.median(gaps)),
        z_spacing_min_mm=float(gaps.min()),
        z_spacing_max_mm=float(gaps.max()),
        kvp=first.kvp,
        convolution_kernel=first.kernel,
        bits_stored=first.bits_stored,
        pixel_representation=first.pixel_representation,
        transfer_syntax_uid=first.transfer_syntax,
        image_orientation=(o0, o1, o2, o3, o4, o5),
        patient_position=first.patient_position,
        instance_direction=_instance_direction(ordered),
        inplane_rot180=rot180,
    )
