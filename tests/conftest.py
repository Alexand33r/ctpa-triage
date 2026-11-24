"""Shared fixtures: synthetic zip archives, a local HTTP range server with fault injection,
synthetic DICOM CT slices, synthetic chest CT phantoms, a synthetic train/ store of whole studies,
isolation of the worker module's process state and an ingested store built by an in-process run."""

import importlib
import io
import logging
import random
import re
import signal
import threading
import zipfile
from collections import deque
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import BinaryIO, Literal, ParamSpec, Protocol, TypeVar

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from pydantic import SecretStr
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.encaps import encapsulate
from pydicom.uid import (
    CTImageStorage,
    ExplicitVRLittleEndian,
    ImplicitVRLittleEndian,
    JPEGBaseline8Bit,
    generate_uid,
)

from ctpa_triage.ingest import worker
from ctpa_triage.ingest.index import INDEX_COLUMNS, compute_study_spans
from ctpa_triage.ingest.outcome import RetryPolicy
from ctpa_triage.ingest.runner import RunConfig, Subset, run_ingestion
from ctpa_triage.ingest.subset import (
    LABEL_COLUMNS,
    SELECTION_COLUMNS,
    STUDY_COLUMN,
    assign_terciles,
    derive_study_labels,
)
from ctpa_triage.preprocessing.spec import PreprocessSpec


@dataclass(frozen=True)
class SyntheticArchive:
    """A zip written to tmp_path, its index frame and the original content of every file."""

    path: Path
    index: pd.DataFrame
    contents: dict[str, bytes]


@dataclass(frozen=True)
class Member:
    """One file to write into a synthetic archive."""

    name: str
    compress_type: int
    force_zip64: bool = False


ArchiveFactory = Callable[[bool, bool], SyntheticArchive]

TEST_STUDY = [Member("test/t1/s1/0001.dcm", zipfile.ZIP_DEFLATED)]
SEEKABLE_TRAIN = [
    Member("train/s01/x1/0001.dcm", zipfile.ZIP_DEFLATED),
    Member("train/s01/x1/0002.dcm", zipfile.ZIP_STORED),
    Member("train/s01/x1/0003.dcm", zipfile.ZIP_DEFLATED, force_zip64=True),
    Member("train/s02/x1/é0001.dcm", zipfile.ZIP_DEFLATED),
    Member("train/s02/x1/0002.dcm", zipfile.ZIP_STORED),
]
STREAMED_TRAIN = [
    Member("train/s01/x1/0001.dcm", zipfile.ZIP_DEFLATED),
    Member("train/s01/x1/0002.dcm", zipfile.ZIP_DEFLATED),
    Member("train/s02/x1/0001.dcm", zipfile.ZIP_DEFLATED),
]
DIRECTORY = "train/s02/"


class _WriteOnly:
    """A non-seekable stream without tell(), so zipfile writes data descriptors."""

    def __init__(self, target: BinaryIO) -> None:
        self._target = target

    def write(self, data: bytes) -> int:
        return self._target.write(data)

    def flush(self) -> None:
        self._target.flush()

    def close(self) -> None:
        self._target.close()


def _payload(rng: random.Random, number: int) -> bytes:
    """Return deterministic content that is partly compressible and partly random."""
    text = f"synthetic slice {number}\n".encode() * (50 + number)
    return text + rng.randbytes(200 + 37 * number)


def _write_members(
    archive: zipfile.ZipFile, members: list[Member], rng: random.Random
) -> dict[str, bytes]:
    contents: dict[str, bytes] = {}
    for number, member in enumerate(members):
        data = _payload(rng, number)
        info = zipfile.ZipInfo(member.name, date_time=(2026, 1, 1, 0, 0, 0))
        info.compress_type = member.compress_type
        with archive.open(info, "w", force_zip64=member.force_zip64) as target:
            target.write(data)
        contents[member.name] = data
    return contents


def _index_of(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        rows = [
            (i.filename, i.header_offset, i.compress_type, i.compress_size, i.file_size)
            for i in archive.infolist()
        ]
    return pd.DataFrame(rows, columns=INDEX_COLUMNS)


@pytest.fixture
def zip_archive(tmp_path: Path) -> ArchiveFactory:
    """Build a synthetic archive: ``(test_first, seekable) -> SyntheticArchive``.

    With ``test_first`` the test/ study comes first, so a train/ study holds the globally last
    entry. The seekable variant mixes deflate and stored entries and has a directory entry and a
    forced zip64 entry. The non-seekable variant is deflate only and every entry carries a data
    descriptor.
    """

    def build(test_first: bool, seekable: bool) -> SyntheticArchive:
        rng = random.Random(7)
        path = tmp_path / f"archive-{int(test_first)}-{int(seekable)}.zip"
        train = SEEKABLE_TRAIN if seekable else STREAMED_TRAIN
        groups = [TEST_STUDY, train] if test_first else [train, TEST_STUDY]
        contents: dict[str, bytes] = {}
        with path.open("wb") as raw:
            target: BinaryIO | _WriteOnly = raw if seekable else _WriteOnly(raw)
            with zipfile.ZipFile(target, "w") as archive:
                for group in groups:
                    if seekable and group is train:
                        contents |= _write_members(archive, group[:3], rng)
                        archive.mkdir(DIRECTORY)
                        contents |= _write_members(archive, group[3:], rng)
                    else:
                        contents |= _write_members(archive, group, rng)
        return SyntheticArchive(path=path, index=_index_of(path), contents=contents)

    return build


class RangeServer:
    """State of a local single-file range server; faults apply to the next requests in order."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.url = ""
        self.request_count = 0
        self.range_headers: list[str] = []
        self._faults: deque[str] = deque()
        self._lock = threading.Lock()

    def inject(self, fault: str, times: int = 1) -> None:
        """Apply ``fault`` to the next ``times`` requests.

        Faults: ``status:<code>``, ``status:<code>:retry-after=<value>`` (sends the status with
        a Retry-After header carrying ``<value>`` verbatim), ``close_mid_body``, ``short_body``,
        ``long_body``, ``ignore_range``, ``wrong_content_range`` and ``no_content_range``.
        """
        with self._lock:
            self._faults.extend([fault] * times)

    def next_request(self, range_header: str) -> str | None:
        """Count a request, record its Range header and return the fault to apply, if any."""
        with self._lock:
            self.request_count += 1
            self.range_headers.append(range_header)
            return self._faults.popleft() if self._faults else None


_RANGE = re.compile(r"bytes=(\d+)-(\d+)")


class _Handler(BaseHTTPRequestHandler):
    server: "_Server"

    def log_message(self, format: str, *args: object) -> None:
        """Keep test output quiet."""

    def do_GET(self) -> None:
        state = self.server.state
        fault = state.next_request(self.headers.get("Range", ""))
        try:
            self._respond(state.data, fault)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _respond(self, data: bytes, fault: str | None) -> None:
        if fault is not None and fault.startswith("status:"):
            code, _, retry_after = fault.removeprefix("status:").partition(":retry-after=")
            self.send_response(int(code))
            if retry_after:
                self.send_header("Retry-After", retry_after)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if fault == "ignore_range":
            self._send(200, data, len(data), None)
            return
        match = _RANGE.fullmatch(self.headers.get("Range", ""))
        if match is None:
            self.send_error(416)
            return
        first, last = int(match[1]), min(int(match[2]), len(data) - 1)
        body = data[first : last + 1]
        content_range = f"bytes {first}-{last}/{len(data)}"
        if fault == "wrong_content_range":
            content_range = f"bytes {first + 1}-{last}/{len(data)}"
            body = body[1:]
        if fault == "no_content_range":
            self._send(206, body, len(body), None)
            return
        if fault == "short_body":
            body = body[: len(body) // 2]
        if fault == "long_body":
            body += b"\0" * 16
        if fault == "close_mid_body":
            self._send(206, body[: len(body) // 2], len(body), content_range)
            self.close_connection = True
            return
        self._send(206, body, len(body), content_range)

    def _send(self, status: int, body: bytes, length: int, content_range: str | None) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(length))
        if content_range is not None:
            self.send_header("Content-Range", content_range)
        self.end_headers()
        self.wfile.write(body)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, state: RangeServer) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.state = state


@pytest.fixture
def range_server() -> Iterator[Callable[[Path], RangeServer]]:
    """Serve a file on 127.0.0.1 with single-range support: ``(path) -> RangeServer``.

    A range end beyond the file is clamped to the last byte. Servers stop after the test.
    """
    running: list[tuple[_Server, threading.Thread]] = []

    def serve(path: Path) -> RangeServer:
        state = RangeServer(path.read_bytes())
        server = _Server(state)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        state.url = f"http://127.0.0.1:{server.server_address[1]}/archive.zip"
        running.append((server, thread))
        return state

    yield serve
    for server, thread in running:
        server.shutdown()
        server.server_close()
        thread.join()


SYNTHETIC_PATIENT_NAME = "Synthetic^Patient^Leakcheck"
SYNTHETIC_PATIENT_ID = "SYNTH-PID-4711"
AXIAL = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

TransferSyntaxName = Literal["implicit", "explicit", "jpeg_lossless", "lossy_placeholder"]


class SliceFactory(Protocol):
    """Build one synthetic CT slice and return it as DICOM file bytes."""

    def __call__(
        self,
        pixels: NDArray[np.int16] | NDArray[np.uint16],
        *,
        bits_stored: int | None = None,
        slope: float = 1.0,
        intercept: float = 0.0,
        position: float = 0.0,
        image_position: Sequence[float] | None = None,
        orientation: Sequence[float] = AXIAL,
        pixel_spacing: Sequence[float] = (0.7, 0.7),
        slice_thickness: float | None = 1.25,
        kvp: float | None = 120.0,
        kernel: str | Sequence[str] | None = "STANDARD",
        transfer_syntax: TransferSyntaxName = "explicit",
        omit: Collection[str] = (),
        overrides: Mapping[str, object] | None = None,
    ) -> bytes: ...


def _ct_dataset(
    pixels: NDArray[np.int16] | NDArray[np.uint16],
    bits_stored: int,
    slope: float,
    intercept: float,
    image_position: Sequence[float],
    orientation: Sequence[float],
    pixel_spacing: Sequence[float],
) -> Dataset:
    """Return a CT image dataset with synthetic identifiers and native pixel data."""
    dataset = Dataset()
    dataset.file_meta = FileMetaDataset()
    dataset.file_meta.MediaStorageSOPClassUID = CTImageStorage
    dataset.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    dataset.SOPClassUID = CTImageStorage
    dataset.SOPInstanceUID = dataset.file_meta.MediaStorageSOPInstanceUID
    dataset.StudyInstanceUID = generate_uid()
    dataset.SeriesInstanceUID = generate_uid()
    dataset.FrameOfReferenceUID = generate_uid()
    dataset.PatientName = SYNTHETIC_PATIENT_NAME
    dataset.PatientID = SYNTHETIC_PATIENT_ID
    dataset.Modality = "CT"
    dataset.Rows, dataset.Columns = pixels.shape
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = bits_stored
    dataset.HighBit = bits_stored - 1
    dataset.PixelRepresentation = int(pixels.dtype == np.int16)
    dataset.PixelSpacing = list(pixel_spacing)
    dataset.ImagePositionPatient = list(image_position)
    dataset.ImageOrientationPatient = list(orientation)
    dataset.RescaleSlope = slope
    dataset.RescaleIntercept = intercept
    dataset.PixelData = pixels.astype(pixels.dtype.newbyteorder("<")).tobytes()
    dataset["PixelData"].VR = "OW"
    return dataset


def _saved(dataset: Dataset) -> bytes:
    buffer = io.BytesIO()
    dataset.save_as(buffer, enforce_file_format=True)
    return buffer.getvalue()


def _jpeg_lossless(explicit: bytes, workdir: Path) -> bytes:
    """Re-encode an explicit VR little endian file as JPEG Lossless SV1 with GDCM."""
    import gdcm

    source = workdir / f"slice-{generate_uid()}-explicit.dcm"
    target = source.with_name(source.name.replace("explicit", "jpeg"))
    source.write_bytes(explicit)
    reader = gdcm.ImageReader()
    reader.SetFileName(str(source))
    if not reader.Read():
        raise RuntimeError("GDCM could not read the synthetic slice")
    change = gdcm.ImageChangeTransferSyntax()
    change.SetTransferSyntax(gdcm.TransferSyntax(gdcm.TransferSyntax.JPEGLosslessProcess14_1))
    change.SetInput(reader.GetImage())
    if not change.Change():
        raise RuntimeError("GDCM could not re-encode the synthetic slice")
    writer = gdcm.ImageWriter()
    writer.SetFileName(str(target))
    writer.SetFile(reader.GetFile())
    writer.SetImage(change.GetOutput())
    if not writer.Write():
        raise RuntimeError("GDCM could not write the synthetic slice")
    return target.read_bytes()


@pytest.fixture
def dicom_slice(tmp_path: Path) -> SliceFactory:
    """Build synthetic CT slices as DICOM bytes; see ``SliceFactory`` for the parameters.

    The pixel dtype sets the representation: int16 is signed, uint16 unsigned. ``bits_stored``
    defaults to 16. ``position`` sets z of an axial position unless ``image_position`` is given.
    ``omit`` deletes tags and ``overrides`` sets tag values just before saving. The slice carries
    a synthetic PatientName, PatientID and generated UIDs.
    """

    def build(
        pixels: NDArray[np.int16] | NDArray[np.uint16],
        *,
        bits_stored: int | None = None,
        slope: float = 1.0,
        intercept: float = 0.0,
        position: float = 0.0,
        image_position: Sequence[float] | None = None,
        orientation: Sequence[float] = AXIAL,
        pixel_spacing: Sequence[float] = (0.7, 0.7),
        slice_thickness: float | None = 1.25,
        kvp: float | None = 120.0,
        kernel: str | Sequence[str] | None = "STANDARD",
        transfer_syntax: TransferSyntaxName = "explicit",
        omit: Collection[str] = (),
        overrides: Mapping[str, object] | None = None,
    ) -> bytes:
        dataset = _ct_dataset(
            pixels,
            16 if bits_stored is None else bits_stored,
            slope,
            intercept,
            (-150.0, -160.0, position) if image_position is None else image_position,
            orientation,
            pixel_spacing,
        )
        if slice_thickness is not None:
            dataset.SliceThickness = slice_thickness
        if kvp is not None:
            dataset.KVP = kvp
        if kernel is not None:
            dataset.ConvolutionKernel = kernel if isinstance(kernel, str) else list(kernel)
        syntax = {
            "implicit": ImplicitVRLittleEndian,
            "explicit": ExplicitVRLittleEndian,
            "jpeg_lossless": ExplicitVRLittleEndian,
            "lossy_placeholder": JPEGBaseline8Bit,
        }[transfer_syntax]
        dataset.file_meta.TransferSyntaxUID = syntax
        if transfer_syntax == "lossy_placeholder":
            dataset.PixelData = encapsulate([b"\xff\xd8\xff\xd9"])
            dataset["PixelData"].is_undefined_length = True
        for keyword, value in (overrides or {}).items():
            setattr(dataset, keyword, value)
        for keyword in omit:
            delattr(dataset, keyword)
        data = _saved(dataset)
        return _jpeg_lossless(data, tmp_path) if transfer_syntax == "jpeg_lossless" else data

    return build


LungSide = Literal["right", "left"]

BODY_HU = 40
LUNG_HU = -800
AIR_HU = -1000
TABLE_HU = 100
OUTSIDE_FOV_HU = -3024
BODY_SEMI_AXES_MM = (115.0, 165.0)
LUNG_SEMI_AXES_MM = (80.0, 55.0)
LUNG_CENTER_Y_MM = -10.0
LUNG_CENTER_X_MM = {"right": -75.0, "left": 75.0}
TRACHEA = (-40.0, 0.0, 9.0)
BRONCHUS_HALF_HEIGHT_MM = 6.0
BRONCHUS_THICKNESS_MM = 10.0
BOWEL = (20.0, 40.0, 25.0)
BOWEL_GAP_MM = 40.0
TABLE_GAP_MM = 15.0
TABLE_THICKNESS_MM = 15.0
TABLE_HALF_WIDTH_MM = 200.0


@dataclass(frozen=True)
class Phantom:
    """A synthetic chest CT volume and its ground truth.

    Pixel positions are ``(row, column)`` indices of the full-resolution frame. The lung z-range
    is clamped to the volume, stop exclusive. The lung box is inclusive and taken from the drawn
    lung pixels over all slices.
    """

    voxels: NDArray[np.int16] = field(repr=False)
    row_spacing_mm: float
    column_spacing_mm: float
    z_spacing_mm: float
    lung_z_start: int | None
    lung_z_stop: int | None
    lung_y_min: int | None
    lung_y_max: int | None
    lung_x_min: int | None
    lung_x_max: int | None
    lung_volume_ml: float
    lung_centers_px: tuple[tuple[int, int], ...]
    trachea_center_px: tuple[int, int] | None
    bowel_center_px: tuple[int, int, int] | None
    table_center_px: tuple[int, int] | None


class PhantomFactory(Protocol):
    """Build a synthetic chest CT phantom."""

    def __call__(
        self,
        *,
        shape: tuple[int, int, int] = (40, 128, 128),
        row_spacing_mm: float = 2.8,
        column_spacing_mm: float = 2.8,
        z_spacing_mm: float = 5.0,
        lung_z: tuple[int, int] = (10, 34),
        lungs: Collection[LungSide] = ("right", "left"),
        trachea: bool = True,
        bowel: bool = True,
        table: bool = True,
        fov_circle: bool = True,
        center_offset_mm: tuple[float, float] = (0.0, 0.0),
        noise_hu: float = 20.0,
        seed: int = 0,
    ) -> Phantom: ...


def _to_px(value_mm: float, spacing_mm: float, size: int) -> int:
    return round(value_mm / spacing_mm + (size - 1) / 2)


def build_phantom(
    *,
    shape: tuple[int, int, int] = (40, 128, 128),
    row_spacing_mm: float = 2.8,
    column_spacing_mm: float = 2.8,
    z_spacing_mm: float = 5.0,
    lung_z: tuple[int, int] = (10, 34),
    lungs: Collection[LungSide] = ("right", "left"),
    trachea: bool = True,
    bowel: bool = True,
    table: bool = True,
    fov_circle: bool = True,
    center_offset_mm: tuple[float, float] = (0.0, 0.0),
    noise_hu: float = 20.0,
    seed: int = 0,
) -> Phantom:
    """Build the phantom slice by slice; see ``ct_phantom`` for its contents."""
    slices, rows, columns = shape
    z0, z1 = lung_z
    rng = np.random.default_rng(seed)
    dy, dx = center_offset_mm
    y_grid, x_grid = np.ogrid[:rows, :columns]
    fov_y = (y_grid - (rows - 1) / 2) * row_spacing_mm
    fov_x = (x_grid - (columns - 1) / 2) * column_spacing_mm
    y_mm, x_mm = fov_y - dy, fov_x - dx
    fov_radius = min(rows * row_spacing_mm, columns * column_spacing_mm) / 2
    outside_fov = fov_y**2 + fov_x**2 > fov_radius**2

    body = (y_mm / BODY_SEMI_AXES_MM[0]) ** 2 + (x_mm / BODY_SEMI_AXES_MM[1]) ** 2 <= 1
    table_mask = (
        (y_mm >= BODY_SEMI_AXES_MM[0] + TABLE_GAP_MM)
        & (y_mm <= BODY_SEMI_AXES_MM[0] + TABLE_GAP_MM + TABLE_THICKNESS_MM)
        & (np.abs(x_mm) <= TABLE_HALF_WIDTH_MM)
    )
    trachea_y, trachea_x, trachea_r = TRACHEA
    trachea_disc = (y_mm - trachea_y) ** 2 + (x_mm - trachea_x) ** 2 <= trachea_r**2
    bronchus_bar = (np.abs(y_mm - trachea_y) <= BRONCHUS_HALF_HEIGHT_MM) & (
        np.abs(x_mm) <= LUNG_CENTER_X_MM["left"]
    )
    trachea_start = z0 + int(0.6 * (z1 - z0))
    bronchus_stop = trachea_start + max(1, round(BRONCHUS_THICKNESS_MM / z_spacing_mm))
    bowel_y, bowel_x, bowel_r = BOWEL
    bowel_z_mm = (z0 * z_spacing_mm) - BOWEL_GAP_MM

    voxels = np.empty(shape, dtype=np.int16)
    lung_rows = np.zeros(rows, dtype=np.bool_)
    lung_columns = np.zeros(columns, dtype=np.bool_)
    lung_slices: list[int] = []
    lung_pixels = 0
    for z in range(slices):
        image = np.full((rows, columns), float(AIR_HU))
        image[body] = BODY_HU
        if table:
            image[table_mask] = TABLE_HU
        if bowel:
            dz = z * z_spacing_mm - bowel_z_mm
            ball = (y_mm - bowel_y) ** 2 + (x_mm - bowel_x) ** 2 + dz**2 <= bowel_r**2
            image[ball] = AIR_HU
        lung = np.zeros((rows, columns), dtype=np.bool_)
        if z0 <= z < z1:
            t = (z + 0.5 - (z0 + z1) / 2) / ((z1 - z0) / 2)
            scale = 0.5 + 0.5 * np.sqrt(1 - t**2)
            semi_y, semi_x = LUNG_SEMI_AXES_MM[0] * scale, LUNG_SEMI_AXES_MM[1] * scale
            for side in lungs:
                lung |= ((y_mm - LUNG_CENTER_Y_MM) / semi_y) ** 2 + (
                    (x_mm - LUNG_CENTER_X_MM[side]) / semi_x
                ) ** 2 <= 1
        if lung.any():
            lung_rows |= lung.any(axis=1)
            lung_columns |= lung.any(axis=0)
            lung_slices.append(z)
            lung_pixels += int(lung.sum())
        image[lung] = LUNG_HU
        if trachea and z >= trachea_start:
            image[trachea_disc] = AIR_HU
            if z < bronchus_stop and len(lungs) == 2:
                image[bronchus_bar] = AIR_HU
        if noise_hu > 0:
            image += rng.normal(0.0, noise_hu, size=image.shape)
        if fov_circle:
            image[outside_fov] = OUTSIDE_FOV_HU
        voxels[z] = np.rint(image)

    def center(y: float, x: float) -> tuple[int, int]:
        return (_to_px(y + dy, row_spacing_mm, rows), _to_px(x + dx, column_spacing_mm, columns))

    hit_rows, hit_columns = np.flatnonzero(lung_rows), np.flatnonzero(lung_columns)
    found = bool(lung_slices)
    bowel_slice = round(bowel_z_mm / z_spacing_mm)
    return Phantom(
        voxels=voxels,
        row_spacing_mm=row_spacing_mm,
        column_spacing_mm=column_spacing_mm,
        z_spacing_mm=z_spacing_mm,
        lung_z_start=lung_slices[0] if found else None,
        lung_z_stop=lung_slices[-1] + 1 if found else None,
        lung_y_min=int(hit_rows[0]) if found else None,
        lung_y_max=int(hit_rows[-1]) if found else None,
        lung_x_min=int(hit_columns[0]) if found else None,
        lung_x_max=int(hit_columns[-1]) if found else None,
        lung_volume_ml=lung_pixels * row_spacing_mm * column_spacing_mm * z_spacing_mm / 1000,
        lung_centers_px=tuple(center(LUNG_CENTER_Y_MM, LUNG_CENTER_X_MM[s]) for s in lungs),
        trachea_center_px=center(trachea_y, trachea_x) if trachea else None,
        bowel_center_px=(bowel_slice, *center(bowel_y, bowel_x))
        if bowel and 0 <= bowel_slice < slices
        else None,
        table_center_px=center(BODY_SEMI_AXES_MM[0] + TABLE_GAP_MM + TABLE_THICKNESS_MM / 2, 0.0)
        if table
        else None,
    )


@pytest.fixture
def ct_phantom() -> PhantomFactory:
    """Build synthetic chest CT phantoms; see ``PhantomFactory`` for the options.

    Geometry is in millimetres around the frame centre, shifted by ``center_offset_mm``
    ``(y, x)``. Axis 0 runs from feet to head. Contents: an elliptic body of 40 HU; lungs of
    -800 HU over ``lung_z`` (slice indices, may extend beyond the volume to cut the lungs at the
    z ends), with cross-sections tapering to half size at their ends; a trachea from the upper
    lungs to the last slice, joined to both lungs by a bronchus bar; a bowel gas sphere below the
    lungs; a 100 HU table behind an air gap; -1000 HU air; -3024 HU outside a circular field of
    view; Gaussian noise from a seeded generator. The default frame of 128 x 128 at 2.8 mm has
    the field of view of 512 x 512 at 0.7 mm. The right lung lies at negative x, image left.
    """
    return build_phantom


# numcodecs ships no type information, so the blosc module is reached through importlib.
_BLOSC = importlib.import_module("numcodecs.blosc")
_USE_THREADS = "use_threads"


@pytest.fixture(autouse=True)
def _worker_state() -> Iterator[None]:
    """Undo what ``worker.initialize`` changes in the test process after every test.

    Closes the worker's HTTP client, resets the module slots, and restores the SIGINT handler,
    the httpx and httpcore logger levels and the blosc thread setting.
    """
    sigint = signal.getsignal(signal.SIGINT)
    levels = {name: logging.getLogger(name).level for name in worker.QUIET_LOGGERS}
    threads = getattr(_BLOSC, _USE_THREADS)
    try:
        yield
    finally:
        if worker._CLIENT is not None:
            worker._CLIENT.close()
        worker._CLIENT = None
        worker._URL = None
        worker._SLOT = None
        signal.signal(signal.SIGINT, sigint)
        for name, level in levels.items():
            logging.getLogger(name).setLevel(level)
        setattr(_BLOSC, _USE_THREADS, threads)


PHANTOM_SHAPE = (8, 48, 48)
PHANTOM_SPACING_MM = 7.5
PHANTOM_Z_SPACING_MM = 5.0
TAIL_ENTRY = "test/T1/S1/0000.dcm"
_GROUP_FLAGS = (
    {"negative_exam_for_pe": 1, "indeterminate": 0, "rv_lv_ratio_gte_1": 0, "central_pe": 0},
    {"negative_exam_for_pe": 0, "indeterminate": 1, "rv_lv_ratio_gte_1": 0, "central_pe": 0},
    {"negative_exam_for_pe": 0, "indeterminate": 0, "rv_lv_ratio_gte_1": 0, "central_pe": 0},
    {"negative_exam_for_pe": 0, "indeterminate": 0, "rv_lv_ratio_gte_1": 1, "central_pe": 1},
)


class PhantomStudyFactory(Protocol):
    """Build the DICOM slices of one small synthetic study."""

    def __call__(
        self, seed: int = 0, *, slope: float = 1.0, transfer_syntax: TransferSyntaxName = "explicit"
    ) -> list[bytes]: ...


@pytest.fixture
def phantom_study(dicom_slice: SliceFactory) -> PhantomStudyFactory:
    """Build one study of 8 axial 48 x 48 slices at 7.5 mm from a seeded ``ct_phantom``.

    ``slope`` and ``transfer_syntax`` are passed to every ``dicom_slice`` call.
    """

    def build(
        seed: int = 0, *, slope: float = 1.0, transfer_syntax: TransferSyntaxName = "explicit"
    ) -> list[bytes]:
        phantom = build_phantom(
            shape=PHANTOM_SHAPE,
            row_spacing_mm=PHANTOM_SPACING_MM,
            column_spacing_mm=PHANTOM_SPACING_MM,
            z_spacing_mm=PHANTOM_Z_SPACING_MM,
            lung_z=(1, 7),
            seed=seed,
        )
        return [
            dicom_slice(
                phantom.voxels[z],
                position=z * PHANTOM_Z_SPACING_MM,
                pixel_spacing=(PHANTOM_SPACING_MM, PHANTOM_SPACING_MM),
                slice_thickness=PHANTOM_Z_SPACING_MM,
                slope=slope,
                transfer_syntax=transfer_syntax,
            )
            for z in range(PHANTOM_SHAPE[0])
        ]

    return build


@dataclass(frozen=True)
class TrainStore:
    """A data directory with the inputs of an ingestion run and the archive they describe.

    ``keys`` are the study keys in archive order, so ``keys[rank]`` has study id ``s<rank>``.
    """

    data_dir: Path
    archive_path: Path
    index: pd.DataFrame
    keys: list[str]

    @property
    def index_path(self) -> Path:
        return self.data_dir / "rspect" / "metadata" / "zip_index.parquet"

    @property
    def labels_path(self) -> Path:
        return self.data_dir / "rspect" / "metadata" / "train.csv"

    @property
    def selection_path(self) -> Path:
        return self.data_dir / "rspect" / "derived" / "stage1_selection.parquet"

    def entries_of(self, rank: int) -> pd.DataFrame:
        """Return the index rows of one study in archive order."""
        names = self.index["filename"]
        rows = self.index.loc[names.str.startswith(f"train/{self.keys[rank]}/")]
        return rows.sort_values("header_offset").reset_index(drop=True)

    def clone(self, data_dir: Path) -> "TrainStore":
        """Copy the run inputs to another data directory, for a second independent store."""
        for path in (self.index_path, self.labels_path, self.selection_path):
            target = data_dir / path.relative_to(self.data_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
        return TrainStore(data_dir, self.archive_path, self.index, self.keys)


class TrainStoreFactory(Protocol):
    """Build a synthetic train/ archive of whole studies and the inputs of a run over it."""

    def __call__(
        self,
        studies: Sequence[Sequence[bytes]],
        *,
        compress_type: int = zipfile.ZIP_DEFLATED,
        stage1: Collection[int] | None = None,
    ) -> TrainStore: ...


@pytest.fixture
def train_store(tmp_path: Path) -> TrainStoreFactory:
    """Build ``<tmp>/data`` with ``rspect/metadata/{zip_index.parquet,train.csv}`` and
    ``rspect/derived/stage1_selection.parquet`` for an archive of the given studies.

    Each study is a list of DICOM file bytes stored under ``train/<key>/SERIES/``, in order,
    followed by one ``test/`` entry so no train study holds the globally last entry. Labels cycle
    through negative, indeterminate, positive non-critical and critical. ``stage1`` lists the
    ranks of the selected studies; by default every study is selected.
    """

    def build(
        studies: Sequence[Sequence[bytes]],
        *,
        compress_type: int = zipfile.ZIP_DEFLATED,
        stage1: Collection[int] | None = None,
    ) -> TrainStore:
        data_dir = tmp_path / "data"
        metadata = data_dir / "rspect" / "metadata"
        metadata.mkdir(parents=True)
        archive_path = tmp_path / "archive.zip"
        keys = [f"STUDYKEY{rank:03d}Q" for rank in range(len(studies))]
        with zipfile.ZipFile(archive_path, "w") as archive:
            for key, slices in zip(keys, studies, strict=True):
                for number, data in enumerate(slices):
                    info = zipfile.ZipInfo(
                        f"train/{key}/SERIES/{number:04d}.dcm", date_time=(2026, 1, 1, 0, 0, 0)
                    )
                    info.compress_type = compress_type
                    archive.writestr(info, data)
            archive.writestr(zipfile.ZipInfo(TAIL_ENTRY, date_time=(2026, 1, 1, 0, 0, 0)), b"x")
        index = _index_of(archive_path)
        index.to_parquet(metadata / "zip_index.parquet", index=False)

        rows = [
            {STUDY_COLUMN: key, **_GROUP_FLAGS[rank % len(_GROUP_FLAGS)]}
            for rank, (key, slices) in enumerate(zip(keys, studies, strict=True))
            for _ in slices
        ]
        train = pd.DataFrame(rows, columns=[STUDY_COLUMN, *LABEL_COLUMNS])
        train.to_csv(metadata / "train.csv", index=False)

        spans = compute_study_spans(index)
        selection = spans.merge(derive_study_labels(train), on="study_key")
        selection["tercile"] = selection["study_key"].map(assign_terciles(spans))
        chosen = range(len(studies)) if stage1 is None else stage1
        selection = selection.loc[selection["study_key"].isin([keys[rank] for rank in chosen])]
        selection_path = data_dir / "rspect" / "derived" / "stage1_selection.parquet"
        selection_path.parent.mkdir(parents=True)
        selection.loc[:, SELECTION_COLUMNS].reset_index(drop=True).to_parquet(
            selection_path, index=False
        )
        return TrainStore(data_dir, archive_path, index, keys)

    return build


_P = ParamSpec("_P")
_T = TypeVar("_T")
INGEST_SPEC = PreprocessSpec(output_size=32)
INGEST_OLD_SPEC = PreprocessSpec(version="v0", output_size=32)


class _InlineExecutor(Executor):
    """Mirrors ``InlineExecutor`` in test_runner.py: initializer once, tasks run synchronously."""

    def __init__(self, initializer: Callable[..., object], initargs: tuple[object, ...]) -> None:
        initializer(*initargs)

    def submit(self, fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> Future[_T]:
        future: Future[_T] = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as error:
            future.set_exception(error)
        return future


class _FakeClock:
    """Mirrors ``FakeClock`` in test_runner.py: a monotonic clock advancing 1 s per call."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


@dataclass(frozen=True)
class IngestedStore:
    """A train store after one complete in-process ingestion run.

    ``spec`` is the current preprocessing spec of the tests, whatever spec the run used, and
    ``server`` serves the archive the run read.
    """

    train: TrainStore
    server: RangeServer
    spec: PreprocessSpec


class IngestedStoreFactory(Protocol):
    """Build a store of ``studies`` phantom studies; ``stale`` runs it with an older spec."""

    def __call__(self, *, studies: int = 3, stale: bool = False) -> IngestedStore: ...


@pytest.fixture
def ingested_store(
    train_store: TrainStoreFactory,
    phantom_study: PhantomStudyFactory,
    range_server: Callable[[Path], RangeServer],
) -> IngestedStoreFactory:
    """Build a store with a real in-process run over ``train_store`` and ``range_server``.

    The run covers every study with two inline workers and requires exit code 0. Call it once
    per test: ``train_store`` builds under the test's ``tmp_path``.
    """

    def build(*, studies: int = 3, stale: bool = False) -> IngestedStore:
        train = train_store([phantom_study(seed) for seed in range(studies)])
        server = range_server(train.archive_path)
        config = RunConfig(
            data_dir=train.data_dir,
            archive_url=SecretStr(server.url),
            subset=Subset.STAGE1,
            workers=2,
            retry_policy=RetryPolicy.TRANSIENT,
            limit=None,
            max_outage_seconds=1800.0,
            min_free_gb=0.0,
            preprocess_spec=INGEST_OLD_SPEC if stale else INGEST_SPEC,
        )
        result = run_ingestion(config, executor_factory=_InlineExecutor, clock=_FakeClock())
        assert result.exit_code == 0
        return IngestedStore(train=train, server=server, spec=INGEST_SPEC)

    return build
