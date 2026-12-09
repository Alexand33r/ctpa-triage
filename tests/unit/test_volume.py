from __future__ import annotations

import contextlib
import io
import random
import traceback
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pydicom
import pytest
from numpy.typing import NDArray
from pydicom.dataset import Dataset
from pydicom.encaps import encapsulate, generate_frames
from pydicom.errors import InvalidDicomError
from pydicom.uid import JPEGBaseline8Bit, generate_uid

from ctpa_triage.ingest import volume
from ctpa_triage.ingest.errors import (
    DicomParseError,
    HuRangeError,
    InconsistentSliceGeometryError,
    IngestError,
    UnsupportedOrientationError,
    UnsupportedPixelEncodingError,
)
from ctpa_triage.ingest.fetch import FetchedEntry
from ctpa_triage.ingest.volume import HuVolume, StudyGeometry, build_volume
from ctpa_triage.preprocessing.spec import PreprocessSpec

if TYPE_CHECKING:
    from conftest import SliceFactory, TransferSyntaxName

SHAPE = (4, 6)
SYNTAXES: list[TransferSyntaxName] = ["explicit", "implicit", "jpeg_lossless"]
REQUIRED_TAGS = [
    "Rows",
    "Columns",
    "SamplesPerPixel",
    "PhotometricInterpretation",
    "BitsAllocated",
    "BitsStored",
    "PixelRepresentation",
    "PixelSpacing",
    "ImagePositionPatient",
    "ImageOrientationPatient",
    "RescaleIntercept",
    "RescaleSlope",
    "PixelData",
]
IDENTIFYING_TAGS = [
    "PatientName",
    "PatientID",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "SOPInstanceUID",
    "FrameOfReferenceUID",
]


def as_entries(slices: Sequence[bytes]) -> list[FetchedEntry]:
    """Wrap slice bytes as fetched entries with synthetic, identifier-like file names."""
    study = generate_uid()
    return [
        FetchedEntry(position=i, filename=f"train/{study}/series/{generate_uid()}.dcm", data=data)
        for i, data in enumerate(slices)
    ]


def identifiers(entries: Sequence[FetchedEntry]) -> list[str]:
    """Every value that must never appear in output: names, IDs, UIDs and file names."""
    found: list[str] = []
    for entry in entries:
        found.append(entry.filename)
        found.extend(part for part in entry.filename.split("/") if part.startswith("1."))
        with contextlib.suppress(InvalidDicomError):
            dataset = pydicom.dcmread(io.BytesIO(entry.data))
            found.extend(str(dataset.get(tag)) for tag in IDENTIFYING_TAGS if tag in dataset)
            found.append(str(dataset.file_meta.MediaStorageSOPInstanceUID))
    return found


def assert_no_identifiers(text: str, entries: Sequence[FetchedEntry]) -> None:
    for value in identifiers(entries):
        assert value not in text


def assert_rejected(
    entries: Sequence[FetchedEntry], error: type[IngestError], match: str
) -> IngestError:
    """Build the volume, expect ``error`` and check that no identifier leaks into it."""
    with pytest.raises(error, match=match) as caught:
        build_volume(entries)
    text = "".join(traceback.format_exception(caught.value))
    assert_no_identifiers(text, entries)
    return caught.value


def rewrite(data: bytes, **tags: object) -> bytes:
    """Read a synthetic slice, set tags and save it again."""
    dataset = pydicom.dcmread(io.BytesIO(data))
    for keyword, value in tags.items():
        setattr(dataset, keyword, value)
    buffer = io.BytesIO()
    dataset.save_as(buffer, enforce_file_format=True)
    return buffer.getvalue()


def signed_pixels(seed: int) -> NDArray[np.int16]:
    """Signed 16-bit slice values with the -3024 padding floor in one corner."""
    values = np.random.default_rng(seed).integers(-1024, 3072, size=SHAPE).astype(np.int16)
    values[0, :2] = -3024
    return values


def unsigned_pixels(seed: int) -> NDArray[np.uint16]:
    """Unsigned 12-bit slice values."""
    return np.random.default_rng(seed).integers(0, 4096, size=SHAPE).astype(np.uint16)


def stack(
    dicom_slice: SliceFactory,
    count: int = 3,
    *,
    slice_thickness: float | None = 1.25,
    kvp: float | None = 120.0,
    kernel: str | None = "STANDARD",
) -> list[bytes]:
    """Return ``count`` explicit signed slices 1.25 mm apart."""
    return [
        dicom_slice(
            signed_pixels(i),
            position=1.25 * i,
            slice_thickness=slice_thickness,
            kvp=kvp,
            kernel=kernel,
        )
        for i in range(count)
    ]


@pytest.mark.parametrize("syntax", SYNTAXES)
@pytest.mark.parametrize("encoding", ["signed16", "unsigned12"])
def test_round_trip_sorts_by_position_and_converts_to_hu(
    dicom_slice: SliceFactory, encoding: str, syntax: TransferSyntaxName
) -> None:
    positions = [-100.0 + 1.25 * i for i in range(5)]
    expected = []
    slices = []
    for i, z in enumerate(positions):
        if encoding == "signed16":
            stored: NDArray[np.int16] | NDArray[np.uint16] = signed_pixels(i)
            slices.append(dicom_slice(stored, position=z, transfer_syntax=syntax))
            expected.append(stored.astype(np.int16))
        else:
            stored = unsigned_pixels(i)
            slices.append(
                dicom_slice(
                    stored, bits_stored=12, intercept=-1024, position=z, transfer_syntax=syntax
                )
            )
            expected.append((stored.astype(np.int32) - 1024).astype(np.int16))
    entries = as_entries(slices)
    random.Random(3).shuffle(entries)

    volume = build_volume(entries)

    np.testing.assert_array_equal(volume.voxels, np.stack(expected))
    assert volume.voxels.dtype == np.int16
    assert volume.geometry.slice_count == 5


def test_bits_above_bits_stored_do_not_reach_the_output(dicom_slice: SliceFactory) -> None:
    """Pins pydicom's masking of unused high bits for unsigned native data (not repeated here)."""
    values = unsigned_pixels(0)
    noisy = (values | np.uint16(0xF000)).astype(np.uint16)
    slices = [dicom_slice(noisy, bits_stored=12, intercept=-1024, position=z) for z in (0.0, 1.25)]

    volume = build_volume(as_entries(slices))

    expected = (values.astype(np.int32) - 1024).astype(np.int16)
    np.testing.assert_array_equal(volume.voxels[0], expected)


def test_slope_and_per_slice_intercepts_are_applied(dicom_slice: SliceFactory) -> None:
    values = unsigned_pixels(1)
    slices = [
        dicom_slice(values, bits_stored=12, slope=2.0, intercept=-1000.0, position=0.0),
        dicom_slice(values, bits_stored=12, intercept=-1024.0, position=1.25),
        dicom_slice(values, bits_stored=12, intercept=-1000.0, position=2.5),
    ]

    voxels = build_volume(as_entries(slices)).voxels

    wide = values.astype(np.int32)
    np.testing.assert_array_equal(voxels[0], 2 * wide - 1000)
    np.testing.assert_array_equal(voxels[1], wide - 1024)
    np.testing.assert_array_equal(voxels[2], wide - 1000)


def test_hu_values_are_rounded_to_the_nearest_integer(dicom_slice: SliceFactory) -> None:
    values = np.array([[1, 2, 3]], dtype=np.uint16)
    slices = [dicom_slice(values, slope=0.5, intercept=0.25, position=z) for z in (0.0, 1.0)]

    voxels = build_volume(as_entries(slices)).voxels

    assert voxels[0].tolist() == [[1, 1, 2]]


def test_hu_outside_int16_is_rejected(dicom_slice: SliceFactory) -> None:
    values = np.full(SHAPE, 30000, dtype=np.int16)
    slices = [
        dicom_slice(signed_pixels(0), position=0.0),
        dicom_slice(values, slope=2.0, position=1.25),
    ]

    assert_rejected(as_entries(slices), HuRangeError, "slice 1 .*outside the int16 range")


def test_geometry_summarises_spacing_thickness_and_encoding(dicom_slice: SliceFactory) -> None:
    positions = [0.0, 1.25, 2.5, 3.3, 4.1]
    thicknesses = [1.25, 1.25, 1.0, None, 2.0]
    slices = [
        dicom_slice(
            unsigned_pixels(i),
            bits_stored=12,
            intercept=-1024,
            position=z,
            pixel_spacing=(0.61, 0.62),
            slice_thickness=thickness,
            kvp=100.0 if i == 0 else 120.0,
            kernel=["FC08", "LUNG"] if i == 0 else "OTHER",
        )
        for i, (z, thickness) in enumerate(zip(positions, thicknesses, strict=True))
    ]
    entries = as_entries(slices)
    entries.reverse()

    geometry = build_volume(entries).geometry

    assert geometry.slice_count == 5
    assert (geometry.rows, geometry.columns) == SHAPE
    assert geometry.row_spacing_mm == pytest.approx(0.61)
    assert geometry.column_spacing_mm == pytest.approx(0.62)
    assert geometry.slice_thickness_mm == pytest.approx(1.25)
    assert geometry.z_spacing_min_mm == pytest.approx(0.8)
    assert geometry.z_spacing_median_mm == pytest.approx(1.025)
    assert geometry.z_spacing_max_mm == pytest.approx(1.25)
    assert geometry.kvp == pytest.approx(100.0)
    assert geometry.convolution_kernel == "FC08/LUNG"
    assert geometry.bits_stored == 12
    assert geometry.pixel_representation == 0
    assert geometry.transfer_syntax_uid == "1.2.840.10008.1.2.1"
    assert geometry.image_orientation == (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    assert all(type(value) is float for value in geometry.image_orientation)
    for name in (
        "row_spacing_mm",
        "column_spacing_mm",
        "slice_thickness_mm",
        "z_spacing_median_mm",
        "z_spacing_min_mm",
        "z_spacing_max_mm",
        "kvp",
    ):
        assert type(getattr(geometry, name)) is float, name
    for name in ("slice_count", "rows", "columns", "bits_stored", "pixel_representation"):
        assert type(getattr(geometry, name)) is int, name
    assert type(geometry.transfer_syntax_uid) is str


def test_geometry_without_optional_tags(dicom_slice: SliceFactory) -> None:
    slices = stack(dicom_slice, slice_thickness=None, kvp=None, kernel=None)

    geometry = build_volume(as_entries(slices)).geometry

    assert geometry.slice_thickness_mm is None
    assert geometry.kvp is None
    assert geometry.convolution_kernel is None
    assert geometry.pixel_representation == 1
    assert geometry.bits_stored == 16


def test_oblique_slices_are_sorted_along_the_normal(dicom_slice: SliceFactory) -> None:
    """A small tilt about the row axis. The normal is (0, -0.04, 1), so a larger y sorts first."""
    orientation = (1.0, 0.0, 0.0, 0.0, 1.0, 0.04)
    ys = [10.0, -5.0, 3.0]
    slices = [
        dicom_slice(
            np.full(SHAPE, int(y), dtype=np.int16),
            image_position=(0.0, y, 50.0),
            orientation=orientation,
        )
        for y in ys
    ]

    volume = build_volume(as_entries(slices))

    assert volume.voxels[:, 0, 0].tolist() == [10, 3, -5]
    assert volume.geometry.z_spacing_min_mm == pytest.approx(0.28)
    assert volume.geometry.z_spacing_max_mm == pytest.approx(0.32)


def test_spacing_within_tolerance_is_accepted(dicom_slice: SliceFactory) -> None:
    slices = [
        dicom_slice(signed_pixels(0), position=0.0, pixel_spacing=(0.7, 0.7)),
        dicom_slice(signed_pixels(1), position=1.0, pixel_spacing=(0.70005, 0.7)),
    ]

    assert build_volume(as_entries(slices)).geometry.row_spacing_mm == pytest.approx(0.7)


def test_result_is_int16_c_contiguous_and_read_only(dicom_slice: SliceFactory) -> None:
    volume = build_volume(as_entries(stack(dicom_slice)))

    assert volume.voxels.dtype == np.int16
    assert volume.voxels.flags.c_contiguous
    assert not volume.voxels.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        volume.voxels[0, 0, 0] = 1


def test_reprs_carry_no_identifiers(dicom_slice: SliceFactory) -> None:
    entries = as_entries(stack(dicom_slice))

    volume = build_volume(entries)

    assert "voxels" not in repr(volume)
    assert_no_identifiers(repr(volume), entries)
    assert_no_identifiers(repr(volume.geometry), entries)
    assert isinstance(volume, HuVolume)
    assert isinstance(volume.geometry, StudyGeometry)


def test_bytes_that_are_not_dicom_are_rejected(dicom_slice: SliceFactory) -> None:
    slices = [stack(dicom_slice)[0], b"this is not a DICOM stream " * 20]

    assert_rejected(as_entries(slices), DicomParseError, "entry 1: not parseable as DICOM")


@pytest.mark.parametrize("keyword", REQUIRED_TAGS)
def test_each_missing_required_tag_is_named(dicom_slice: SliceFactory, keyword: str) -> None:
    slices = stack(dicom_slice)
    slices[1] = dicom_slice(signed_pixels(1), position=1.25, omit=[keyword])

    assert_rejected(
        as_entries(slices), DicomParseError, f"entry 1: tag {keyword} is missing or invalid"
    )


@pytest.mark.filterwarnings("ignore:Invalid value for VR DS")
@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("PixelSpacing", [0.7]),
        ("PixelSpacing", [0.0, 0.7]),
        ("PixelSpacing", [0.7, -0.7]),
        ("ImagePositionPatient", [0.0, 0.0, "NaN"]),
        ("Rows", [4, 4]),
        ("PhotometricInterpretation", ""),
    ],
)
def test_malformed_tag_values_are_named(
    dicom_slice: SliceFactory, keyword: str, value: object
) -> None:
    slices = stack(dicom_slice)
    slices[2] = dicom_slice(signed_pixels(2), position=2.5, overrides={keyword: value})

    assert_rejected(
        as_entries(slices), DicomParseError, f"entry 2: tag {keyword} is missing or invalid"
    )


def test_an_unreadable_optional_tag_is_named(dicom_slice: SliceFactory) -> None:
    """pydicom refuses to assign a non-numeric DS, so the saved bytes are patched instead."""
    slices = stack(dicom_slice)
    valid = dicom_slice(signed_pixels(2), position=2.5, kvp=987.0)
    assert valid.count(b"987.0 ") == 1
    slices[2] = valid.replace(b"987.0 ", b"abcde ")

    assert_rejected(as_entries(slices), DicomParseError, "entry 2: tag KVP is missing or invalid")


def test_an_element_of_the_wrong_length_is_named(dicom_slice: SliceFactory) -> None:
    """Rows is rewritten in the saved bytes as a US element of 3 bytes."""
    slices = stack(dicom_slice)
    rows = b"\x28\x00\x10\x00US\x02\x00\x04\x00"
    assert slices[1].count(rows) == 1
    slices[1] = slices[1].replace(rows, b"\x28\x00\x10\x00US\x03\x00\x04\x00\x00")

    assert_rejected(as_entries(slices), DicomParseError, "entry 1: tag Rows is missing or invalid")


def test_lossy_transfer_syntax_is_rejected_before_decoding(dicom_slice: SliceFactory) -> None:
    slices = [
        dicom_slice(signed_pixels(i), position=z, transfer_syntax="lossy_placeholder")
        for i, z in enumerate((0.0, 1.25))
    ]

    assert_rejected(as_entries(slices), UnsupportedPixelEncodingError, str(JPEGBaseline8Bit))


@pytest.mark.parametrize(
    ("overrides", "bits_stored", "unsigned", "match"),
    [
        ({"PhotometricInterpretation": "MONOCHROME1"}, None, False, "MONOCHROME2"),
        ({"SamplesPerPixel": 3}, None, False, "SamplesPerPixel"),
        ({"BitsAllocated": 8}, None, False, "BitsAllocated"),
        ({}, 12, False, "signed pixel data requires BitsStored 16"),
        ({"BitsStored": 17}, 12, True, "BitsStored 1 to 16"),
        ({"PixelRepresentation": 2}, None, False, "PixelRepresentation"),
    ],
)
def test_unsupported_pixel_encodings_are_rejected(
    dicom_slice: SliceFactory,
    overrides: dict[str, object],
    bits_stored: int | None,
    unsigned: bool,
    match: str,
) -> None:
    pixels = unsigned_pixels(0) if unsigned else signed_pixels(0)
    slices = [
        dicom_slice(pixels, position=z, bits_stored=bits_stored, overrides=overrides)
        for z in (0.0, 1.25)
    ]

    assert_rejected(as_entries(slices), UnsupportedPixelEncodingError, match)


DISAGREEING_SLICES: list[tuple[Callable[[SliceFactory], bytes], str]] = [
    (lambda make: make(np.zeros((5, 6), dtype=np.int16), position=1.25), "Rows or Columns"),
    (
        lambda make: make(
            signed_pixels(1), position=1.25, orientation=(1.0, 0.0, 0.0, 0.0, 0.998, 0.0632)
        ),
        "ImageOrientationPatient",
    ),
    (
        lambda make: make(signed_pixels(1), position=1.25, pixel_spacing=(0.7, 0.7002)),
        "PixelSpacing",
    ),
    (lambda make: make(unsigned_pixels(1), position=1.25, bits_stored=12), "BitsStored"),
    (lambda make: make(unsigned_pixels(1), position=1.25), "PixelRepresentation"),
    (
        lambda make: make(signed_pixels(1), position=1.25, transfer_syntax="implicit"),
        "transfer syntax",
    ),
]


@pytest.mark.parametrize(("build", "match"), DISAGREEING_SLICES)
def test_slices_that_disagree_are_rejected(
    dicom_slice: SliceFactory, build: Callable[[SliceFactory], bytes], match: str
) -> None:
    slices = stack(dicom_slice)
    slices[1] = build(dicom_slice)

    assert_rejected(as_entries(slices), InconsistentSliceGeometryError, f"entry 1: {match}")


@pytest.mark.parametrize(
    ("spacing", "difference"),
    [((0.7, 0.7002), "0.000200"), ((0.6995, 0.7002), "0.000500")],
    ids=["one_component", "largest_of_both"],
)
def test_a_pixel_spacing_difference_is_reported_with_the_tolerance(
    dicom_slice: SliceFactory, spacing: tuple[float, float], difference: str
) -> None:
    slices = stack(dicom_slice)
    slices[1] = dicom_slice(signed_pixels(1), position=1.25, pixel_spacing=spacing)

    with pytest.raises(InconsistentSliceGeometryError) as caught:
        build_volume(as_entries(slices))

    assert str(caught.value) == (
        f"entry 1: PixelSpacing differs by {difference} mm (tolerance 0.0001 mm)"
    )


def test_duplicate_positions_are_rejected(dicom_slice: SliceFactory) -> None:
    slices = [dicom_slice(signed_pixels(i), position=z) for i, z in enumerate((0.0, 0.0005, 2.0))]

    assert_rejected(as_entries(slices), InconsistentSliceGeometryError, "1 slices duplicate")


@pytest.mark.parametrize("count", [0, 1])
def test_fewer_than_two_slices_are_rejected(dicom_slice: SliceFactory, count: int) -> None:
    slices = stack(dicom_slice)[:count]

    assert_rejected(as_entries(slices), InconsistentSliceGeometryError, "at least 2 slices")


def test_any_decode_exception_is_mapped_without_its_message(
    dicom_slice: SliceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = "SENTINEL-VALUE-FROM-THE-STREAM"

    def failing(self: Dataset) -> NDArray[np.int16]:
        raise KeyError(sentinel)

    monkeypatch.setattr(Dataset, "pixel_array", property(failing))

    error = assert_rejected(
        as_entries(stack(dicom_slice)), UnsupportedPixelEncodingError, "entry 0: .*not be decoded"
    )

    assert "KeyError" in str(error)
    assert sentinel not in str(error)
    assert sentinel not in "".join(traceback.format_exception(error))


def test_truncated_native_pixel_data_is_rejected(dicom_slice: SliceFactory) -> None:
    slices = stack(dicom_slice)
    dataset = pydicom.dcmread(io.BytesIO(slices[1]))
    slices[1] = rewrite(slices[1], PixelData=dataset.PixelData[:-2])

    assert_rejected(as_entries(slices), UnsupportedPixelEncodingError, "entry 1: .*not be decoded")


def test_a_multi_frame_slice_is_rejected_by_its_decoded_shape(dicom_slice: SliceFactory) -> None:
    slices = stack(dicom_slice)
    dataset = pydicom.dcmread(io.BytesIO(slices[0]))
    slices[0] = rewrite(slices[0], NumberOfFrames=2, PixelData=dataset.PixelData * 2)

    assert_rejected(as_entries(slices), UnsupportedPixelEncodingError, "entry 0: .*shape or dtype")


@pytest.mark.parametrize("corruption", ["truncated", "bad_start_of_image"])
def test_corrupted_jpeg_lossless_frames_are_rejected(
    dicom_slice: SliceFactory, corruption: str
) -> None:
    slices = [
        dicom_slice(signed_pixels(i), position=1.25 * i, transfer_syntax="jpeg_lossless")
        for i in range(3)
    ]
    dataset = pydicom.dcmread(io.BytesIO(slices[2]))
    frame = next(generate_frames(dataset.PixelData, number_of_frames=1))
    broken = frame[: len(frame) // 2] if corruption == "truncated" else b"\x00\x00" + frame[2:]
    slices[2] = rewrite(slices[2], PixelData=encapsulate([broken]))

    assert_rejected(as_entries(slices), UnsupportedPixelEncodingError, "entry 2: .*not be decoded")


def _positioned(
    dicom_slice: SliceFactory,
    numbers: Sequence[int | None],
    positions: Sequence[float] | None = None,
    tags: Mapping[str, object] | None = None,
) -> list[bytes]:
    """Slices at ``positions`` (ascending by default) with the given InstanceNumber each."""
    slices = []
    for i, number in enumerate(numbers):
        overrides = dict(tags or {})
        if number is not None:
            overrides["InstanceNumber"] = number
        z = 1.25 * i if positions is None else positions[i]
        slices.append(dicom_slice(signed_pixels(i), position=z, overrides=overrides))
    return slices


@pytest.mark.filterwarnings("ignore:Invalid value for VR CS")
@pytest.mark.parametrize("value", ["HFS", "FFS", "  HFS \t"])
def test_patient_position_is_read_and_stripped(dicom_slice: SliceFactory, value: str) -> None:
    slices = _positioned(dicom_slice, [1, 2, 3], tags={"PatientPosition": value})
    assert build_volume(as_entries(slices)).geometry.patient_position == value.strip()


@pytest.mark.parametrize("omit", [True, False])
def test_patient_position_absent_or_blank_is_none(dicom_slice: SliceFactory, omit: bool) -> None:
    tags: dict[str, object] = {} if omit else {"PatientPosition": "  "}
    slices = _positioned(dicom_slice, [1, 2, 3], tags=tags)
    assert build_volume(as_entries(slices)).geometry.patient_position is None


def test_patient_position_comes_from_the_first_sorted_slice(dicom_slice: SliceFactory) -> None:
    slices = [
        dicom_slice(signed_pixels(i), position=z, overrides={"PatientPosition": p})
        for i, (z, p) in enumerate([(5.0, "FFS"), (0.0, "HFS"), (2.5, "FFS")])
    ]
    assert build_volume(as_entries(slices)).geometry.patient_position == "HFS"


@pytest.mark.parametrize(
    ("numbers", "positions", "expected"),
    [
        ([1, 2, 3], [0.0, 1.25, 2.5], 1),
        ([3, 2, 1], [0.0, 1.25, 2.5], -1),
        ([1, 3, 2], [0.0, 1.25, 2.5], 0),
        ([1, 1, 2], [0.0, 1.25, 2.5], 0),
        ([1, None, 3], [0.0, 1.25, 2.5], 0),
        # Supplied out of spatial order: the sort puts the numbers into 3, 2, 1 order.
        ([1, 2, 3], [2.5, 1.25, 0.0], -1),
        ([2, 3, 1], [1.25, 2.5, 0.0], 1),
    ],
    ids=["rising", "falling", "mixed", "tied", "missing", "reversed", "shuffled"],
)
def test_instance_direction(
    dicom_slice: SliceFactory,
    numbers: list[int | None],
    positions: list[float],
    expected: int,
) -> None:
    slices = _positioned(dicom_slice, numbers, positions)
    assert build_volume(as_entries(slices)).geometry.instance_direction == expected


def test_multi_valued_patient_position_is_none(dicom_slice: SliceFactory) -> None:
    slices = _positioned(dicom_slice, [1, 2, 3], tags={"PatientPosition": ["HFS", "FFS"]})
    assert build_volume(as_entries(slices)).geometry.patient_position is None


def test_unreadable_diagnostic_tags_do_not_fail_the_study(
    dicom_slice: SliceFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_value`` raises DicomParseError for an unreadable element; for these two tags the study
    must still build."""
    real = volume._value

    def unreadable(dataset: Dataset, keyword: str, position: int) -> object:
        if keyword in {"PatientPosition", "InstanceNumber"}:
            raise DicomParseError(f"entry {position}: tag {keyword} is missing or invalid")
        return real(dataset, keyword, position)

    monkeypatch.setattr(volume, "_value", unreadable)
    slices = _positioned(dicom_slice, [1, 2, 3], tags={"PatientPosition": "HFS"})

    geometry = build_volume(as_entries(slices)).geometry

    assert geometry.patient_position is None
    assert geometry.instance_direction == 0


ROTATED = (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0)


def _marked(dicom_slice: SliceFactory, orientation: Sequence[float]) -> list[bytes]:
    """Three slices out of spatial order. The slice at z = i holds 100 + i in its first pixel."""
    slices = []
    for i in (2, 0, 1):
        pixels = np.zeros(SHAPE, dtype=np.int16)
        pixels[0, 0] = 100 + i
        slices.append(dicom_slice(pixels, position=float(i), orientation=orientation))
    return slices


def test_a_rotated_orientation_is_rotated_back(dicom_slice: SliceFactory) -> None:
    result = build_volume(as_entries(_marked(dicom_slice, ROTATED)))

    expected = np.zeros((3, *SHAPE), dtype=np.int16)
    expected[:, -1, -1] = [100, 101, 102]
    np.testing.assert_array_equal(result.voxels, expected)
    assert result.geometry.inplane_rot180 is True
    assert result.geometry.image_orientation == ROTATED
    assert result.voxels.dtype == np.int16
    assert result.voxels.flags.c_contiguous
    assert not result.voxels.flags.writeable


def test_the_standard_orientation_is_not_rotated(dicom_slice: SliceFactory) -> None:
    result = build_volume(as_entries(_marked(dicom_slice, (1.0, 0.0, 0.0, 0.0, 1.0, 0.0))))

    expected = np.zeros((3, *SHAPE), dtype=np.int16)
    expected[:, 0, 0] = [100, 101, 102]
    np.testing.assert_array_equal(result.voxels, expected)
    assert result.geometry.inplane_rot180 is False


@pytest.mark.parametrize(
    "orientation",
    [
        (0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0, 0.984808, 0.173648),
        (-1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    ],
    ids=["transposed", "tilted_10_degrees", "mixed_signs"],
)
def test_other_orientations_are_rejected(
    dicom_slice: SliceFactory, orientation: tuple[float, ...]
) -> None:
    assert_rejected(
        as_entries(_marked(dicom_slice, orientation)),
        UnsupportedOrientationError,
        "unsupported slice orientation",
    )


def test_the_orientation_is_rejected_before_decoding(dicom_slice: SliceFactory) -> None:
    """The truncated pixel data would raise UnsupportedPixelEncodingError when decoded."""
    slices = [rewrite(data, PixelData=b"\x00\x00") for data in _marked(dicom_slice, ROTATED)]
    assert_rejected(as_entries(slices), UnsupportedPixelEncodingError, "could not be decoded")

    transposed = [rewrite(s, ImageOrientationPatient=[0, 1, 0, 1, 0, 0]) for s in slices]
    assert_rejected(as_entries(transposed), UnsupportedOrientationError, "orientation")


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["standard", "rotated"])
def test_the_orientation_tolerance_is_inclusive(dicom_slice: SliceFactory, sign: float) -> None:
    inside = _marked(dicom_slice, (sign, 0.05, 0.0, 0.0, sign, 0.0))
    assert build_volume(as_entries(inside)).geometry.inplane_rot180 is (sign < 0)

    outside = _marked(dicom_slice, (sign, 0.051, 0.0, 0.0, sign, 0.0))
    assert_rejected(as_entries(outside), UnsupportedOrientationError, "orientation")


def test_the_orientation_tolerance_comes_from_the_spec(dicom_slice: SliceFactory) -> None:
    entries = as_entries(_marked(dicom_slice, (1.0, 0.03, 0.0, 0.0, 1.0, 0.0)))

    assert build_volume(entries).geometry.inplane_rot180 is False
    with pytest.raises(UnsupportedOrientationError):
        build_volume(entries, PreprocessSpec(orientation_atol=0.02))
