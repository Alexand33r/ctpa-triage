"""Shared fixtures: synthetic zip archives and a local HTTP range server with fault injection."""

import random
import re
import threading
import zipfile
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import BinaryIO

import pandas as pd
import pytest

from ctpa_triage.ingest.index import INDEX_COLUMNS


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
        self._faults: deque[str] = deque()
        self._lock = threading.Lock()

    def inject(self, fault: str, times: int = 1) -> None:
        """Apply ``fault`` to the next ``times`` requests.

        Faults: ``status:<code>``, ``close_mid_body``, ``short_body``, ``long_body``,
        ``ignore_range``, ``wrong_content_range`` and ``no_content_range``.
        """
        with self._lock:
            self._faults.extend([fault] * times)

    def next_request(self) -> str | None:
        """Count a request and return the fault to apply to it, if any."""
        with self._lock:
            self.request_count += 1
            return self._faults.popleft() if self._faults else None


_RANGE = re.compile(r"bytes=(\d+)-(\d+)")


class _Handler(BaseHTTPRequestHandler):
    server: "_Server"

    def log_message(self, format: str, *args: object) -> None:
        """Keep test output quiet."""

    def do_GET(self) -> None:
        state = self.server.state
        fault = state.next_request()
        try:
            self._respond(state.data, fault)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _respond(self, data: bytes, fault: str | None) -> None:
        if fault is not None and fault.startswith("status:"):
            self.send_response(int(fault.removeprefix("status:")))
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
