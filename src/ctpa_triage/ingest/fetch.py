"""Fetch one study's byte span by HTTP range request and parse the zip entries inside it.

Error messages and log output refer to entries by their position within the study and never
contain the archive URL or entry file names.
"""

import logging
import random
import re
import struct
import time
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import httpx
import pandas as pd

from ctpa_triage.ingest.errors import (
    CrcMismatchError,
    InflatedSizeError,
    LocalHeaderError,
    RangeResponseError,
    RetriesExhaustedError,
    ShortBodyError,
)
from ctpa_triage.ingest.index import LOCAL_HEADER_BYTES

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_SECONDS = 10.0
READ_TIMEOUT_SECONDS = 60.0
MAX_ATTEMPTS = 6
BACKOFF_BASE_SECONDS = 2.0
BACKOFF_CAP_SECONDS = 60.0
DEADLINE_BASE_SECONDS = 120.0
DEADLINE_MIN_BYTES_PER_SECOND = 250_000

LOCAL_HEADER_SIGNATURE = 0x04034B50
DATA_DESCRIPTOR_SIGNATURE = 0x08074B50
FLAG_DATA_DESCRIPTOR = 0x0008
FLAG_UTF8_NAME = 0x0800
METHOD_STORED = 0
LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")
UINT32 = struct.Struct("<I")

_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)")
_SECONDS = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class FetchedEntry:
    """One verified, inflated entry of a study, identified by its position within the study."""

    position: int
    filename: str = field(repr=False)
    data: bytes = field(repr=False)


class _RetryableError(Exception):
    """Internal signal that an attempt failed in a way that may succeed on retry.

    ``retry_after`` is the whole number of seconds the server asked to wait, if it did.
    """

    def __init__(self, kind: str, retry_after: int | None = None) -> None:
        super().__init__(kind)
        self.retry_after = retry_after


def build_client() -> httpx.Client:
    """Return an HTTP client for range requests: no redirects, no content encoding."""
    return httpx.Client(
        timeout=httpx.Timeout(READ_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS),
        follow_redirects=False,
        headers={"Accept-Encoding": "identity"},
    )


def fetch_span(
    client: httpx.Client,
    url: str,
    start: int,
    end: int,
    end_is_upper_bound: bool,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> bytearray:
    """Fetch the bytes ``[start, end)`` of ``url``, resuming after each failed attempt.

    When ``end_is_upper_bound`` is true the server may return fewer bytes, ending earlier.
    Transport errors, 429, 5xx, short bodies and attempts that outlast their deadline are
    retried, up to ``MAX_ATTEMPTS`` attempts in total. Bytes received by a failed attempt are
    kept and the next attempt requests only the rest. The wait before a retry is full-jitter
    backoff, or the ``Retry-After`` seconds of a 429 or 503 response, at most
    ``BACKOFF_CAP_SECONDS``. The first response that passes the Content-Range checks fixes the
    end of the span.

    Raises:
        RangeResponseError: a non-retryable status or a mismatching Content-Range.
        RetriesExhaustedError: every attempt failed with a retryable error.
    """
    rng = rng if rng is not None else random.Random()
    progress = _Progress(start, end, end_is_upper_bound)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        retry_after = None
        try:
            _fetch_once(client, url, progress, clock)
            return progress.body
        except _RetryableError as failure:
            kind = str(failure)
            retry_after = failure.retry_after
        except ShortBodyError as failure:
            kind = str(failure)
        if attempt < MAX_ATTEMPTS:
            logger.warning(
                "range request attempt %d of %d failed (%s), retrying", attempt, MAX_ATTEMPTS, kind
            )
            if retry_after is None:
                backoff = min(BACKOFF_CAP_SECONDS, BACKOFF_BASE_SECONDS * 2 ** (attempt - 1))
                sleep(rng.uniform(0, backoff))
            else:
                sleep(float(min(retry_after, BACKOFF_CAP_SECONDS)))
    raise RetriesExhaustedError(
        f"range request failed on all {MAX_ATTEMPTS} attempts, last failure: {kind}"
    ) from None


@dataclass
class _Progress:
    """The span being fetched and the bytes received so far, kept across attempts."""

    start: int
    end: int
    end_is_upper_bound: bool
    body: bytearray = field(default_factory=bytearray)
    received: int = 0
    fixed: bool = False


def _fetch_once(
    client: httpx.Client, url: str, progress: _Progress, clock: Callable[[], float]
) -> None:
    """Run one range GET for the bytes still missing and store its body in ``progress``."""
    remaining = progress.end - progress.start - progress.received
    deadline = clock() + DEADLINE_BASE_SECONDS + remaining / DEADLINE_MIN_BYTES_PER_SECOND
    range_header = f"bytes={progress.start + progress.received}-{progress.end - 1}"
    try:
        with client.stream("GET", url, headers={"Range": range_header}) as response:
            _check_response(response, progress)
            with memoryview(progress.body) as view:
                for chunk in response.iter_raw():
                    received = progress.received
                    if received + len(chunk) > len(progress.body):
                        raise RangeResponseError(
                            "range response body exceeds its Content-Range length"
                        )
                    view[received : received + len(chunk)] = chunk
                    progress.received = received + len(chunk)
                    if progress.received < len(progress.body) and clock() > deadline:
                        raise _RetryableError("deadline")
    except httpx.TransportError as error:
        raise _RetryableError(type(error).__name__) from None
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        raise RangeResponseError(f"range request failed: {type(error).__name__}") from None
    if progress.received < len(progress.body):
        raise ShortBodyError(
            f"range response body has {progress.received} of {len(progress.body)} bytes"
        )


def _check_response(response: httpx.Response, progress: _Progress) -> None:
    """Check the status and Content-Range of a response against the bytes still missing.

    The first response that passes fixes the end of the span and allocates the body.
    """
    status = response.status_code
    if status == 429 or status == 503:
        raise _RetryableError(f"HTTP {status}", _retry_after(response))
    if status >= 500:
        raise _RetryableError(f"HTTP {status}")
    if status != 206:
        raise RangeResponseError(f"range request got HTTP {status} instead of 206")
    match = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
    if match is None:
        raise RangeResponseError("range response has a missing or malformed Content-Range")
    first, last = int(match[1]), int(match[2])
    last_ok = last <= progress.end - 1 if progress.end_is_upper_bound else last == progress.end - 1
    if first != progress.start + progress.received or last < first or not last_ok:
        raise RangeResponseError("range response Content-Range does not match the request")
    if not progress.fixed:
        progress.end = last + 1
        progress.end_is_upper_bound = False
        progress.body = bytearray(last - first + 1)
        progress.fixed = True


def _retry_after(response: httpx.Response) -> int | None:
    """Return the Retry-After header as whole seconds, or None unless it is a plain integer."""
    value = response.headers.get("Retry-After", "")
    return int(value) if _SECONDS.fullmatch(value) else None


def iter_entries(
    span: bytes | bytearray, span_start: int, entries: pd.DataFrame
) -> Iterator[FetchedEntry]:
    """Parse, inflate and CRC-verify each entry of ``entries`` from a fetched span.

    ``entries`` is one value of ``entries_by_study``; its row order gives the positions.
    The index is authoritative for the compressed size.

    Raises:
        LocalHeaderError: a wrong signature, filename or method, or an entry outside the span.
        InflatedSizeError: the data does not inflate to a complete stream of the indexed size.
        CrcMismatchError: the CRC32 of the data does not match the archive.
    """
    rows = zip(
        entries["filename"].tolist(),
        entries["header_offset"].tolist(),
        entries["compress_type"].tolist(),
        entries["compress_size"].tolist(),
        entries["file_size"].tolist(),
        strict=True,
    )
    for position, (filename, header_offset, compress_type, compress_size, file_size) in enumerate(
        rows
    ):
        yield _parse_entry(
            span,
            position,
            str(filename),
            int(header_offset) - span_start,
            int(compress_type),
            int(compress_size),
            int(file_size),
        )


def _parse_entry(
    span: bytes | bytearray,
    position: int,
    filename: str,
    offset: int,
    compress_type: int,
    compress_size: int,
    file_size: int,
) -> FetchedEntry:
    """Parse and verify the entry whose local header starts at ``offset`` in ``span``."""
    if offset < 0 or offset + LOCAL_HEADER_BYTES > len(span):
        raise LocalHeaderError(f"entry {position}: local header lies outside the fetched span")
    signature, _, flags, method, _, _, header_crc, _, _, name_len, extra_len = (
        LOCAL_HEADER.unpack_from(span, offset)
    )
    if signature != LOCAL_HEADER_SIGNATURE:
        raise LocalHeaderError(f"entry {position}: wrong local header signature")
    name_start = offset + LOCAL_HEADER_BYTES
    data_start = name_start + name_len + extra_len
    data_end = data_start + compress_size
    if data_end > len(span):
        raise LocalHeaderError(f"entry {position}: data lies outside the fetched span")
    encoding = "utf-8" if flags & FLAG_UTF8_NAME else "cp437"
    try:
        name = span[name_start : name_start + name_len].decode(encoding)
    except UnicodeDecodeError:
        name = None
    if name != filename:
        raise LocalHeaderError(f"entry {position}: local header filename does not match the index")
    if method != compress_type:
        raise LocalHeaderError(f"entry {position}: local header method does not match the index")

    crc = _descriptor_crc(span, position, data_end) if flags & FLAG_DATA_DESCRIPTOR else header_crc
    raw = span[data_start:data_end]
    data = bytes(raw) if method == METHOD_STORED else _inflate(raw, position, file_size)
    if len(data) != file_size:
        raise InflatedSizeError(
            f"entry {position}: data is {len(data)} bytes, the index records {file_size}"
        )
    if zlib.crc32(data) != crc:
        raise CrcMismatchError(f"entry {position}: CRC32 mismatch")
    return FetchedEntry(position=position, filename=filename, data=data)


def _descriptor_crc(span: bytes | bytearray, position: int, data_end: int) -> int:
    """Return the CRC32 from the data descriptor at ``data_end``, with or without its signature."""
    crc_at = data_end
    if data_end + UINT32.size <= len(span) and (
        UINT32.unpack_from(span, data_end)[0] == DATA_DESCRIPTOR_SIGNATURE
    ):
        crc_at += UINT32.size
    if crc_at + UINT32.size > len(span):
        raise LocalHeaderError(f"entry {position}: data descriptor lies outside the fetched span")
    crc: int = UINT32.unpack_from(span, crc_at)[0]
    return crc


def _inflate(raw: bytes | bytearray, position: int, file_size: int) -> bytes:
    """Inflate raw deflate data, producing at most ``file_size + 1`` bytes."""
    inflater = zlib.decompressobj(-15)
    try:
        data = inflater.decompress(raw, file_size + 1)
    except zlib.error:
        raise InflatedSizeError(f"entry {position}: deflate stream is corrupt") from None
    if not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
        raise InflatedSizeError(
            f"entry {position}: deflate stream does not end exactly at the indexed size"
        )
    return data
