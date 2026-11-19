from __future__ import annotations

import itertools
import random
import struct
import traceback
import zlib
from collections.abc import Callable, Iterator
from dataclasses import astuple, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pandas as pd
import pytest

from ctpa_triage.ingest.errors import (
    CrcMismatchError,
    InflatedSizeError,
    IngestError,
    LocalHeaderError,
    RangeResponseError,
    RetriesExhaustedError,
)
from ctpa_triage.ingest.fetch import (
    BACKOFF_CAP_SECONDS,
    LOCAL_HEADER_SIGNATURE,
    MAX_ATTEMPTS,
    FetchedEntry,
    build_client,
    fetch_span,
    iter_entries,
)
from ctpa_triage.ingest.index import INDEX_COLUMNS, compute_study_spans, entries_by_study

if TYPE_CHECKING:
    from conftest import ArchiveFactory, RangeServer, SyntheticArchive

    ServeFile = Callable[[Path], RangeServer]

LAYOUTS = [
    pytest.param(True, True, id="seekable-test-first"),
    pytest.param(False, True, id="seekable-test-last"),
    pytest.param(True, False, id="streamed-test-first"),
]


@pytest.fixture
def client() -> Iterator[httpx.Client]:
    with build_client() as http:
        yield http


@pytest.fixture
def sleeps() -> list[float]:
    return []


def fetch(
    http: httpx.Client,
    server: RangeServer,
    start: int,
    end: int,
    sleeps: list[float],
    end_is_upper_bound: bool = False,
) -> bytearray:
    return fetch_span(
        http,
        server.url,
        start,
        end,
        end_is_upper_bound,
        sleep=sleeps.append,
        rng=random.Random(0),
    )


def assert_no_leak(error: BaseException, archive: SyntheticArchive, url: str | None = None) -> None:
    rendered = str(error) + "".join(traceback.format_exception(error))
    if url is not None:
        assert url not in rendered
    assert "127.0.0.1" not in rendered
    for name in archive.contents:
        assert name not in rendered
        assert name.rsplit("/", 1)[1] not in rendered


@dataclass(frozen=True)
class Span:
    study_key: str
    start: int
    end: int
    end_is_upper_bound: bool


@dataclass(frozen=True)
class Row:
    filename: str
    header_offset: int
    compress_type: int
    compress_size: int
    file_size: int


def spans_of(archive: SyntheticArchive) -> list[Span]:
    spans = compute_study_spans(archive.index)
    return [
        Span(str(key), int(start), int(end), bool(upper))
        for key, start, end, upper in zip(
            spans["study_key"].tolist(),
            spans["start_offset"].tolist(),
            spans["end_offset"].tolist(),
            spans["end_is_upper_bound"].tolist(),
            strict=True,
        )
    ]


def rows_of(entries: pd.DataFrame) -> list[Row]:
    return [
        Row(str(name), int(offset), int(method), int(compressed), int(size))
        for name, offset, method, compressed, size in zip(
            *(entries[column].tolist() for column in INDEX_COLUMNS), strict=True
        )
    ]


def frame_of(rows: list[Row]) -> pd.DataFrame:
    return pd.DataFrame([astuple(row) for row in rows], columns=INDEX_COLUMNS)


def first_study(archive: SyntheticArchive) -> tuple[Span, list[Row], bytes]:
    span = spans_of(archive)[0]
    rows = rows_of(entries_by_study(archive.index)[span.study_key])
    return span, rows, archive.path.read_bytes()[span.start : span.end]


def parse(data: bytes | bytearray, span: Span, rows: list[Row]) -> list[FetchedEntry]:
    return list(iter_entries(data, span.start, frame_of(rows)))


def parse_with(
    archive: SyntheticArchive,
    damage: Callable[[bytearray, Row, int], None] | None = None,
    row: int = 0,
    changes: dict[str, Any] | None = None,
) -> list[FetchedEntry]:
    span, rows, data = first_study(archive)
    rows[row] = replace(rows[row], **(changes or {}))
    damaged = bytearray(data)
    if damage is not None:
        damage(damaged, rows[row], rows[row].header_offset - span.start)
    return parse(bytes(damaged), span, rows)


def stored_row(archive: SyntheticArchive) -> int:
    _, rows, _ = first_study(archive)
    return next(i for i, row in enumerate(rows) if row.compress_type == 0)


@pytest.mark.parametrize(("test_first", "seekable"), LAYOUTS)
def test_every_train_entry_round_trips_byte_identical(
    zip_archive: ArchiveFactory,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
    test_first: bool,
    seekable: bool,
) -> None:
    archive = zip_archive(test_first, seekable)
    server = range_server(archive.path)
    fetched: dict[str, bytes] = {}

    for span in spans_of(archive):
        entries = entries_by_study(archive.index)[span.study_key]
        data = fetch(client, server, span.start, span.end, sleeps, span.end_is_upper_bound)
        parsed = list(iter_entries(data, span.start, entries))
        assert [entry.position for entry in parsed] == list(range(len(entries)))
        fetched |= {entry.filename: entry.data for entry in parsed}

    train = {name: data for name, data in archive.contents.items() if name.startswith("train/")}
    assert fetched == train
    assert sleeps == []


def test_seekable_archive_contains_every_entry_type(zip_archive: ArchiveFactory) -> None:
    archive = zip_archive(True, True)
    data = archive.path.read_bytes()
    entries = archive.index

    local = [
        struct.unpack_from("<IHHHHHIIIHH", data, offset)
        for offset in entries["header_offset"].tolist()
    ]

    assert set(entries["compress_type"]) == {0, 8}
    assert entries["filename"].str.endswith("/").any()
    assert any(header[7] == 0xFFFFFFFF and header[10] > 0 for header in local)
    assert any(header[2] & 0x0800 for header in local)


def test_streamed_archive_has_a_data_descriptor_on_every_entry(
    zip_archive: ArchiveFactory,
) -> None:
    archive = zip_archive(True, False)
    data = archive.path.read_bytes()

    flags = [
        struct.unpack_from("<IHH", data, offset)[2]
        for offset in archive.index["header_offset"].tolist()
    ]

    assert all(flag & 0x0008 for flag in flags)
    assert set(archive.index["compress_type"]) == {8}


def test_upper_bound_end_is_clamped_by_the_server(
    zip_archive: ArchiveFactory,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
) -> None:
    archive = zip_archive(True, True)
    server = range_server(archive.path)
    span = spans_of(archive)[-1]
    start, end = span.start, span.end
    assert span.end_is_upper_bound
    assert end > archive.path.stat().st_size

    data = fetch(client, server, start, end, sleeps, end_is_upper_bound=True)

    assert data == archive.path.read_bytes()[start:]
    rows = rows_of(entries_by_study(archive.index)[span.study_key])
    assert len(parse(data, span, rows)) == len(rows)

    with pytest.raises(RangeResponseError) as caught:
        fetch(client, server, start, end, sleeps)
    assert server.request_count == 2
    assert_no_leak(caught.value, archive, server.url)


@pytest.mark.parametrize(
    "fault",
    ["ignore_range", "wrong_content_range", "no_content_range", "long_body", "status:404"],
)
def test_hard_errors_are_not_retried(
    zip_archive: ArchiveFactory,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
    fault: str,
) -> None:
    archive = zip_archive(False, True)
    server = range_server(archive.path)
    server.inject(fault, times=3)

    with pytest.raises(RangeResponseError) as caught:
        fetch(client, server, 0, 100, sleeps)

    assert server.request_count == 1
    assert sleeps == []
    assert_no_leak(caught.value, archive, server.url)


def test_an_invalid_url_is_a_hard_error_without_the_url_in_the_chain(
    zip_archive: ArchiveFactory, client: httpx.Client, sleeps: list[float]
) -> None:
    archive = zip_archive(False, True)
    url = "http://127.0.0.1:8a/archive.zip"

    with pytest.raises(RangeResponseError) as caught:
        fetch_span(client, url, 0, 100, False, sleep=sleeps.append)

    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__
    assert sleeps == []
    assert_no_leak(caught.value, archive, url)


@pytest.mark.parametrize("fault", ["status:503", "status:429", "close_mid_body", "short_body"])
def test_retryable_failure_then_success(
    zip_archive: ArchiveFactory,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
    fault: str,
) -> None:
    archive = zip_archive(False, True)
    server = range_server(archive.path)
    server.inject(fault)

    data = fetch(client, server, 10, 2000, sleeps)

    assert data == archive.path.read_bytes()[10:2000]
    assert server.request_count == 2
    assert len(sleeps) == 1
    assert 0 <= sleeps[0] <= 2


@pytest.mark.parametrize("fault", ["status:503", "close_mid_body", "short_body"])
def test_exhausted_retries_raise_after_max_attempts(
    zip_archive: ArchiveFactory,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
    fault: str,
) -> None:
    archive = zip_archive(False, True)
    server = range_server(archive.path)
    server.inject(fault, times=MAX_ATTEMPTS)

    with pytest.raises(RetriesExhaustedError) as caught:
        fetch(client, server, 0, 2000, sleeps)

    assert server.request_count == MAX_ATTEMPTS
    assert len(sleeps) == MAX_ATTEMPTS - 1
    for number, slept in enumerate(sleeps, start=1):
        assert 0 <= slept <= min(BACKOFF_CAP_SECONDS, 2 * 2 ** (number - 1))
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__
    assert_no_leak(caught.value, archive, server.url)


@pytest.mark.parametrize("status", [503, 429])
@pytest.mark.parametrize(
    ("value", "expected"), [("5", 5.0), ("0", 0.0), ("600", BACKOFF_CAP_SECONDS)]
)
def test_retry_after_replaces_the_backoff(
    zip_archive: ArchiveFactory,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
    status: int,
    value: str,
    expected: float,
) -> None:
    server = range_server(zip_archive(False, True).path)
    server.inject(f"status:{status}:retry-after={value}")

    fetch(client, server, 0, 50, sleeps)

    assert sleeps == [expected]


@pytest.mark.parametrize("status", [503, 429])
@pytest.mark.parametrize("value", ["abc", "-1", "1.5"])
def test_unusable_retry_after_falls_back_to_the_jittered_backoff(
    zip_archive: ArchiveFactory,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
    status: int,
    value: str,
) -> None:
    server = range_server(zip_archive(False, True).path)
    server.inject(f"status:{status}:retry-after={value}")

    fetch(client, server, 0, 50, sleeps)

    assert len(sleeps) == 1
    assert sleeps != [0.0]
    assert 0 <= sleeps[0] <= 2


def test_retry_after_is_ignored_on_other_statuses(
    zip_archive: ArchiveFactory,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
) -> None:
    server = range_server(zip_archive(False, True).path)
    server.inject("status:500:retry-after=50")

    fetch(client, server, 0, 50, sleeps)

    assert len(sleeps) == 1
    assert sleeps[0] <= 2


@pytest.mark.parametrize("fault", ["close_mid_body", "short_body"])
def test_a_retry_resumes_after_the_received_bytes(
    zip_archive: ArchiveFactory,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
    fault: str,
) -> None:
    archive = zip_archive(False, True)
    server = range_server(archive.path)
    server.inject(fault)

    data = fetch(client, server, 10, 2000, sleeps)

    half = (2000 - 10) // 2
    assert server.range_headers == ["bytes=10-1999", f"bytes={10 + half}-1999"]
    assert data == archive.path.read_bytes()[10:2000]


def test_a_resumed_upper_bound_span_requests_the_clamped_end(
    zip_archive: ArchiveFactory,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
) -> None:
    archive = zip_archive(True, True)
    server = range_server(archive.path)
    span = spans_of(archive)[-1]
    size = archive.path.stat().st_size
    assert span.end_is_upper_bound
    assert span.end > size
    server.inject("close_mid_body")

    data = fetch(client, server, span.start, span.end, sleeps, end_is_upper_bound=True)

    half = (size - span.start) // 2
    assert server.range_headers[1] == f"bytes={span.start + half}-{size - 1}"
    assert data == archive.path.read_bytes()[span.start :]


def test_a_resumed_response_that_starts_elsewhere_is_rejected(
    zip_archive: ArchiveFactory,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
) -> None:
    archive = zip_archive(False, True)
    server = range_server(archive.path)
    server.inject("close_mid_body")
    server.inject("wrong_content_range")

    with pytest.raises(RangeResponseError) as caught:
        fetch(client, server, 10, 2000, sleeps)

    assert server.request_count == 2
    assert_no_leak(caught.value, archive, server.url)


def test_a_deadline_exceeded_after_a_chunk_is_retried_until_exhausted(
    tmp_path: Path,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
) -> None:
    blob = tmp_path / "blob"
    blob.write_bytes(bytes(1_000_000))
    server = range_server(blob)
    clock = itertools.cycle([0.0, 1e9]).__next__

    with pytest.raises(RetriesExhaustedError, match="deadline") as caught:
        fetch_span(client, server.url, 0, 1_000_000, False, sleep=sleeps.append, clock=clock)

    assert server.request_count == MAX_ATTEMPTS
    assert len(sleeps) == MAX_ATTEMPTS - 1
    assert "127.0.0.1" not in str(caught.value)


def test_a_complete_body_is_kept_even_when_the_deadline_has_passed(
    zip_archive: ArchiveFactory,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
) -> None:
    archive = zip_archive(False, True)
    server = range_server(archive.path)
    clock = itertools.cycle([0.0, 1e9]).__next__

    data = fetch_span(client, server.url, 0, 50, False, sleep=sleeps.append, clock=clock)

    assert data == archive.path.read_bytes()[:50]
    assert server.request_count == 1


@pytest.mark.parametrize("stored", [True, False])
def test_the_span_is_a_bytearray_and_its_entries_hold_bytes(
    zip_archive: ArchiveFactory,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
    stored: bool,
) -> None:
    archive = zip_archive(False, True)
    server = range_server(archive.path)
    span = spans_of(archive)[0]
    entries = entries_by_study(archive.index)[span.study_key]
    wanted = 0 if stored else 8
    chosen = entries[entries["compress_type"] == wanted]
    assert len(chosen) > 0

    data = fetch(client, server, span.start, span.end, sleeps)
    parsed = list(iter_entries(data, span.start, chosen))

    assert type(data) is bytearray
    assert len(data) == span.end - span.start
    assert len(parsed) == len(chosen)
    assert all(type(entry.data) is bytes for entry in parsed)


def test_default_rng_is_used_when_none_is_given(
    zip_archive: ArchiveFactory,
    range_server: ServeFile,
    client: httpx.Client,
    sleeps: list[float],
) -> None:
    archive = zip_archive(False, True)
    server = range_server(archive.path)
    server.inject("status:503")

    data = fetch_span(client, server.url, 0, 50, False, sleep=sleeps.append)

    assert data == archive.path.read_bytes()[:50]
    assert len(sleeps) == 1


def test_corrupted_stored_byte_raises_crc_error(zip_archive: ArchiveFactory) -> None:
    archive = zip_archive(False, True)

    def flip(data: bytearray, row: Row, offset: int) -> None:
        data[offset + 30 + len(row.filename) + 40] ^= 0xFF

    with pytest.raises(CrcMismatchError) as caught:
        parse_with(archive, flip, row=stored_row(archive))
    assert_no_leak(caught.value, archive)


def test_wrong_filename_raises_header_error(zip_archive: ArchiveFactory) -> None:
    archive = zip_archive(False, True)

    with pytest.raises(LocalHeaderError, match="filename") as caught:
        parse_with(archive, changes={"filename": "train/s01/x1/9999.dcm"})
    assert_no_leak(caught.value, archive)
    assert "9999" not in str(caught.value)


def test_wrong_signature_raises_header_error(zip_archive: ArchiveFactory) -> None:
    archive = zip_archive(False, True)

    def smash(data: bytearray, row: Row, offset: int) -> None:
        data[offset] ^= 0xFF

    with pytest.raises(LocalHeaderError, match="signature") as caught:
        parse_with(archive, smash)
    assert_no_leak(caught.value, archive)


def test_wrong_method_raises_header_error(zip_archive: ArchiveFactory) -> None:
    archive = zip_archive(False, True)

    with pytest.raises(LocalHeaderError, match="method"):
        parse_with(archive, changes={"compress_type": 0})


def test_undecodable_filename_raises_header_error(zip_archive: ArchiveFactory) -> None:
    archive = zip_archive(False, True)

    def set_utf8_flag(data: bytearray, row: Row, offset: int) -> None:
        flags = struct.unpack_from("<H", data, offset + 6)[0]
        struct.pack_into("<H", data, offset + 6, flags | 0x0800)
        data[offset + 30] = 0xFF

    with pytest.raises(LocalHeaderError, match="filename"):
        parse_with(archive, set_utf8_flag)


def test_entry_before_the_span_start_raises_header_error(zip_archive: ArchiveFactory) -> None:
    archive = zip_archive(False, True)
    span, rows, data = first_study(archive)
    later = replace(span, start=span.start + 100)

    with pytest.raises(LocalHeaderError, match="outside") as caught:
        parse(data[100:], later, rows)
    assert_no_leak(caught.value, archive)


@pytest.mark.parametrize("cut", [10, 200])
def test_entry_past_the_span_end_raises_header_error(zip_archive: ArchiveFactory, cut: int) -> None:
    archive = zip_archive(False, True)
    span, rows, data = first_study(archive)
    last_header = rows[-1].header_offset - span.start

    with pytest.raises(LocalHeaderError, match="outside"):
        parse(data[: last_header + cut], span, rows)


def test_data_descriptor_past_the_span_end_raises_header_error(
    zip_archive: ArchiveFactory,
) -> None:
    archive = zip_archive(True, False)
    span, rows, data = first_study(archive)
    last = rows[-1]
    data_end = last.header_offset - span.start + 30 + len(last.filename) + last.compress_size

    with pytest.raises(LocalHeaderError, match="descriptor"):
        parse(data[: data_end + 6], span, rows)


@pytest.mark.parametrize(
    "changes",
    [{"file_size": 1}, {"compress_size": 50}],
    ids=["wrong-file-size", "truncated-stream"],
)
def test_size_mismatch_raises_inflated_size_error(
    zip_archive: ArchiveFactory, changes: dict[str, int]
) -> None:
    archive = zip_archive(False, True)

    with pytest.raises(InflatedSizeError) as caught:
        parse_with(archive, changes=changes)
    assert_no_leak(caught.value, archive)


def test_stored_size_mismatch_raises_inflated_size_error(zip_archive: ArchiveFactory) -> None:
    archive = zip_archive(False, True)
    row = stored_row(archive)
    _, rows, _ = first_study(archive)

    with pytest.raises(InflatedSizeError):
        parse_with(archive, row=row, changes={"file_size": rows[row].file_size + 1})


def test_corrupt_deflate_stream_raises_inflated_size_error(zip_archive: ArchiveFactory) -> None:
    archive = zip_archive(False, True)

    def garble(data: bytearray, row: Row, offset: int) -> None:
        data[offset + 30 + len(row.filename)] = 0xFF

    with pytest.raises(InflatedSizeError, match="corrupt"):
        parse_with(archive, garble)


def test_trailing_data_in_a_deflate_entry_raises_inflated_size_error(
    zip_archive: ArchiveFactory,
) -> None:
    archive = zip_archive(False, True)
    _, rows, _ = first_study(archive)

    with pytest.raises(InflatedSizeError, match="does not end"):
        parse_with(archive, changes={"compress_size": rows[0].compress_size + 1})


def test_data_descriptor_without_signature_is_read() -> None:
    name = b"train/s09/x1/0001.dcm"
    content = b"synthetic" * 40
    deflater = zlib.compressobj(level=6, wbits=-15)
    raw = deflater.compress(content) + deflater.flush()
    header = struct.pack(
        "<IHHHHHIIIHH", LOCAL_HEADER_SIGNATURE, 20, 0x0008, 8, 0, 0, 0, 0, 0, len(name), 0
    )
    span = header + name + raw + struct.pack("<III", zlib.crc32(content), len(raw), len(content))
    entries = pd.DataFrame([(name.decode(), 500, 8, len(raw), len(content))], columns=INDEX_COLUMNS)

    (entry,) = iter_entries(span, 500, entries)

    assert entry.data == content
    assert entry.position == 0


def test_fetched_entry_repr_hides_filename_and_data() -> None:
    entry = FetchedEntry(position=4, filename="train/s01/x1/0001.dcm", data=b"secret-bytes")

    assert repr(entry) == "FetchedEntry(position=4)"


def test_errors_are_ingest_errors() -> None:
    for error in (
        RangeResponseError,
        RetriesExhaustedError,
        LocalHeaderError,
        CrcMismatchError,
        InflatedSizeError,
    ):
        assert issubclass(error, IngestError)


def test_client_disables_redirects_and_content_encoding() -> None:
    with build_client() as http:
        assert http.follow_redirects is False
        assert http.headers["Accept-Encoding"] == "identity"
        assert http.timeout.connect == 10.0
        assert http.timeout.read == 60.0
