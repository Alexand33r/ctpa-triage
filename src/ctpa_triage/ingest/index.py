"""Byte spans of train/ studies computed from the persisted zip central-directory index."""

from pathlib import Path

import numpy as np
import pandas as pd

from ctpa_triage.ingest.errors import NonContiguousStudyError, UnsupportedCompressionError

INDEX_COLUMNS = ["filename", "header_offset", "compress_type", "compress_size", "file_size"]
SUPPORTED_COMPRESSION = (0, 8)
TRAIN_PREFIX = "train/"
LOCAL_HEADER_BYTES = 30
MAX_EXTRA_FIELD_BYTES = 65535
DATA_DESCRIPTOR_BYTES = 24

SPAN_COLUMNS = [
    "study_key",
    "start_offset",
    "end_offset",
    "entry_count",
    "compressed_bytes",
    "end_is_upper_bound",
]


def load_zip_index(path: Path) -> pd.DataFrame:
    """Load the zip index Parquet file with the five columns used for span computation."""
    return pd.read_parquet(path, columns=INDEX_COLUMNS)


def compute_study_spans(index: pd.DataFrame) -> pd.DataFrame:
    """Compute one byte span per train/ study.

    Directory entries are dropped first. A study spans from the header offset of its first entry
    to the header offset of the next entry in global offset order across all prefixes (exclusive).
    For the study that holds the globally last entry no next offset exists, so the end is an upper
    bound (local header, maximal extra field, data and data descriptor) and ``end_is_upper_bound``
    is true.

    Raises:
        UnsupportedCompressionError: an entry is neither stored (0) nor deflate (8).
        NonContiguousStudyError: a study's entries are not contiguous in global offset order.
    """
    entries = index.loc[~index["filename"].str.endswith("/")]
    unsupported = ~entries["compress_type"].isin(SUPPORTED_COMPRESSION)
    if unsupported.any():
        raise UnsupportedCompressionError(
            f"{int(unsupported.sum())} entries use a compression method that is neither stored "
            "nor deflate"
        )
    entries = entries.sort_values("header_offset", kind="stable").reset_index(drop=True)

    offsets = entries["header_offset"].to_numpy(dtype=np.int64)
    name_bytes = np.fromiter(
        (len(name.encode("utf-8")) for name in entries["filename"]),
        dtype=np.int64,
        count=len(entries),
    )
    upper_bound = (
        offsets
        + LOCAL_HEADER_BYTES
        + name_bytes
        + MAX_EXTRA_FIELD_BYTES
        + entries["compress_size"].to_numpy(dtype=np.int64)
        + DATA_DESCRIPTOR_BYTES
    )
    position = np.arange(len(entries), dtype=np.int64)
    entries = entries.assign(
        position=position,
        end_offset=np.append(offsets[1:], upper_bound[-1:]),
        end_is_upper_bound=position == len(entries) - 1,
    )

    train = entries.loc[entries["filename"].str.startswith(TRAIN_PREFIX)]
    spans = (
        train.assign(study_key=train["filename"].str.split("/").str[1])
        .groupby("study_key", sort=True)
        .agg(
            start_offset=("header_offset", "min"),
            end_offset=("end_offset", "max"),
            entry_count=("position", "size"),
            compressed_bytes=("compress_size", "sum"),
            end_is_upper_bound=("end_is_upper_bound", "any"),
            first_position=("position", "min"),
            last_position=("position", "max"),
        )
    )
    scattered = spans["last_position"] - spans["first_position"] + 1 != spans["entry_count"]
    if scattered.any():
        raise NonContiguousStudyError(
            f"{int(scattered.sum())} studies have entries that are not contiguous in the archive"
        )
    return (
        spans.reset_index().sort_values("start_offset").reset_index(drop=True).loc[:, SPAN_COLUMNS]
    )


def entries_in_span(entries: pd.DataFrame, start_offset: int, end_offset: int) -> pd.DataFrame:
    """Return the rows of ``entries`` whose header offset lies in ``[start_offset, end_offset)``.

    ``entries`` must hold the non-directory entries of the index sorted by header offset (stable),
    so the rows of one span of ``compute_study_spans`` are exactly one study's entries in the
    order ``entries_by_study`` gives them. The bounds are found by binary search, without any
    per-row string work. The result holds ``INDEX_COLUMNS`` with a reset index.
    """
    offsets = entries["header_offset"].to_numpy()
    first = int(np.searchsorted(offsets, start_offset, side="left"))
    stop = int(np.searchsorted(offsets, end_offset, side="left"))
    return entries.iloc[first:stop].loc[:, INDEX_COLUMNS].reset_index(drop=True)


def entries_by_study(index: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Group the non-directory train/ entries of the whole index by study in one pass.

    Directory entries and entries outside the train/ prefix are dropped with the same rules as
    ``compute_study_spans``. Each value holds ``INDEX_COLUMNS`` sorted by header offset (stable)
    with a reset index, so the position of a row is the entry's position within the study. Keys are
    in sorted order. A study absent from the index is absent from the result.
    """
    names = index["filename"]
    entries = index.loc[~names.str.endswith("/") & names.str.startswith(TRAIN_PREFIX)]
    entries = entries.sort_values("header_offset", kind="stable")
    study_keys = entries["filename"].str.split("/").str[1]
    return {
        str(key): group.loc[:, INDEX_COLUMNS].reset_index(drop=True)
        for key, group in entries.groupby(study_keys, sort=True)
    }
