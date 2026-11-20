from collections.abc import Hashable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from ctpa_triage.ingest.errors import (
    IngestError,
    NonContiguousStudyError,
    UnsupportedCompressionError,
)
from ctpa_triage.ingest.index import (
    INDEX_COLUMNS,
    SPAN_COLUMNS,
    compute_study_spans,
    entries_by_study,
    entries_in_span,
    load_zip_index,
)

Row = tuple[str, int, int, int, int]


def make_index(rows: list[Row]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=INDEX_COLUMNS)


def spans_of(rows: list[Row]) -> dict[Hashable, Any]:
    return compute_study_spans(make_index(rows)).to_dict("list")


BASE: list[Row] = [
    ("test/", 0, 0, 0, 0),
    ("test/t1/s/x.dcm", 100, 8, 10, 20),
    ("train/", 200, 0, 0, 0),
    ("train/a/", 210, 0, 0, 0),
    ("train/a/s/1.dcm", 300, 8, 50, 90),
    ("train/a/s/2.dcm", 400, 8, 60, 100),
    ("train/b/", 500, 0, 0, 0),
    ("train/b/s/1.dcm", 600, 8, 70, 120),
    ("train.csv", 700, 8, 5, 9),
]


def test_spans_cover_first_entry_to_next_entry_in_global_order() -> None:
    spans = spans_of(BASE)

    assert list(spans) == SPAN_COLUMNS
    assert spans["study_key"] == ["a", "b"]
    assert spans["start_offset"] == [300, 600]
    assert spans["end_offset"] == [600, 700]
    assert spans["entry_count"] == [2, 1]
    assert spans["compressed_bytes"] == [110, 70]
    assert spans["end_is_upper_bound"] == [False, False]


def test_directory_entries_are_dropped_before_anything_else() -> None:
    rows: list[Row] = [
        ("train/a/s/1.dcm", 300, 8, 50, 90),
        ("train/b/", 350, 99, 0, 0),
        ("train/a/s/2.dcm", 400, 8, 60, 100),
        ("train/b/s/1.dcm", 600, 8, 70, 120),
        ("train/c/s/1.dcm", 700, 0, 5, 5),
    ]

    spans = spans_of(rows)

    assert spans["study_key"] == ["a", "b", "c"]
    assert spans["end_offset"][0] == 600
    assert spans["entry_count"] == [2, 1, 1]


def test_last_study_gets_an_upper_bound_end_offset() -> None:
    rows: list[Row] = [
        ("train/a/s/1.dcm", 300, 8, 50, 90),
        ("train/b/s/é.dcm", 600, 8, 70, 120),
    ]

    spans = spans_of(rows)

    # 600 + 30 (local header) + 16 (UTF-8 name length, 15 characters) + 65535 + 70 + 24
    assert spans["end_offset"] == [600, 600 + 30 + 16 + 65535 + 70 + 24]
    assert spans["end_is_upper_bound"] == [False, True]


def test_no_study_is_flagged_when_the_last_entry_is_not_a_train_entry() -> None:
    spans = spans_of(BASE)

    assert not any(spans["end_is_upper_bound"])


def test_spans_do_not_depend_on_input_row_order() -> None:
    shuffled = make_index(BASE).sample(frac=1, random_state=5)

    expected = compute_study_spans(make_index(BASE))

    pd.testing.assert_frame_equal(compute_study_spans(shuffled), expected)


def test_a_study_interleaved_with_another_prefix_is_rejected() -> None:
    rows: list[Row] = [
        ("train/a/s/1.dcm", 300, 8, 50, 90),
        ("test/t1/s/x.dcm", 350, 8, 10, 20),
        ("train/a/s/2.dcm", 400, 8, 60, 100),
    ]

    with pytest.raises(NonContiguousStudyError, match="1 studies"):
        compute_study_spans(make_index(rows))


def test_interleaved_train_studies_are_rejected_without_naming_them() -> None:
    rows: list[Row] = [
        ("train/a/s/1.dcm", 300, 8, 50, 90),
        ("train/b/s/1.dcm", 400, 8, 60, 100),
        ("train/a/s/2.dcm", 500, 8, 70, 120),
    ]

    with pytest.raises(NonContiguousStudyError) as caught:
        compute_study_spans(make_index(rows))

    assert "train/a" not in str(caught.value)
    assert isinstance(caught.value, IngestError)


@pytest.mark.parametrize("name", ["train/a/s/1.dcm", "test/t1/s/x.dcm"])
def test_unsupported_compression_is_rejected_for_any_entry(name: str) -> None:
    rows: list[Row] = [
        ("train/a/s/0.dcm", 100, 0, 5, 5),
        ("train/a/s/9.dcm", 150, 8, 5, 5),
        (name, 200, 9, 50, 90),
    ]

    with pytest.raises(UnsupportedCompressionError, match="1 entries"):
        compute_study_spans(make_index(rows))


def test_index_without_train_entries_gives_empty_spans() -> None:
    spans = compute_study_spans(make_index([("test/t1/s/x.dcm", 100, 8, 10, 20)]))

    assert spans.empty
    assert list(spans.columns) == SPAN_COLUMNS


def test_load_zip_index_reads_only_the_index_columns(tmp_path: Path) -> None:
    path = tmp_path / "zip_index.parquet"
    make_index(BASE).assign(extra=1).to_parquet(path)

    loaded = load_zip_index(path)

    assert list(loaded.columns) == INDEX_COLUMNS
    assert len(loaded) == len(BASE)


def test_entries_by_study_groups_sorted_by_offset_and_drops_other_entries() -> None:
    rows: list[Row] = [
        ("train/a/s/2.dcm", 400, 8, 60, 100),
        ("test/a/s/1.dcm", 50, 8, 10, 20),
        ("train/a/", 210, 0, 0, 0),
        ("train/b/s/1.dcm", 600, 8, 70, 120),
        ("train/a/s/1.dcm", 300, 0, 50, 50),
        ("train.csv", 700, 8, 5, 9),
    ]

    groups = entries_by_study(make_index(rows))

    assert list(groups) == ["a", "b"]
    assert all(isinstance(key, str) for key in groups)
    assert groups["a"]["filename"].tolist() == ["train/a/s/1.dcm", "train/a/s/2.dcm"]
    assert groups["a"]["header_offset"].tolist() == [300, 400]
    assert groups["b"]["filename"].tolist() == ["train/b/s/1.dcm"]


def test_entries_by_study_returns_index_columns_and_a_reset_index() -> None:
    groups = entries_by_study(make_index(BASE))

    for entries in groups.values():
        assert list(entries.columns) == INDEX_COLUMNS
        assert entries.index.tolist() == list(range(len(entries)))


def test_entries_by_study_keeps_input_order_for_equal_offsets() -> None:
    rows: list[Row] = [
        ("train/a/s/z.dcm", 300, 8, 5, 9),
        ("train/a/s/a.dcm", 300, 8, 5, 9),
    ]

    groups = entries_by_study(make_index(rows))

    assert groups["a"]["filename"].tolist() == ["train/a/s/z.dcm", "train/a/s/a.dcm"]


def test_entries_by_study_matches_the_span_entry_counts() -> None:
    index = make_index(BASE)
    spans = compute_study_spans(index)

    groups = entries_by_study(index)

    assert list(groups) == spans["study_key"].tolist()
    assert [len(groups[key]) for key in groups] == spans["entry_count"].tolist()


def test_a_study_absent_from_the_index_is_absent_from_the_result() -> None:
    groups = entries_by_study(make_index(BASE))

    assert "missing" not in groups
    assert "t1" not in groups


def test_entries_by_study_of_an_index_without_train_entries_is_empty() -> None:
    assert entries_by_study(make_index([("test/t1/s/x.dcm", 100, 8, 10, 20)])) == {}


def _sorted_files(rows: list[Row]) -> pd.DataFrame:
    index = make_index(rows)
    files = index.loc[~index["filename"].str.endswith("/")]
    return files.sort_values("header_offset", kind="stable").reset_index(drop=True)


def test_entries_in_span_matches_entries_by_study_for_every_span() -> None:
    files = _sorted_files(BASE)
    spans = compute_study_spans(make_index(BASE))
    expected = entries_by_study(make_index(BASE))
    for key, start, end in zip(
        spans["study_key"], spans["start_offset"], spans["end_offset"], strict=True
    ):
        pd.testing.assert_frame_equal(entries_in_span(files, start, end), expected[key])


def test_entries_in_span_covers_the_upper_bound_of_the_last_study() -> None:
    rows: list[Row] = [("test/t/s/x.dcm", 0, 8, 10, 20), ("train/a/s/1.dcm", 100, 8, 5, 9)]
    spans = compute_study_spans(make_index(rows))
    result = entries_in_span(_sorted_files(rows), spans["start_offset"][0], spans["end_offset"][0])
    assert result["filename"].tolist() == ["train/a/s/1.dcm"]
    assert list(result.columns) == INDEX_COLUMNS


def test_entries_in_span_is_half_open_and_keeps_order_for_equal_offsets() -> None:
    rows: list[Row] = [
        ("train/a/s/2.dcm", 100, 8, 5, 9),
        ("train/a/s/1.dcm", 100, 8, 5, 9),
        ("train/b/s/1.dcm", 200, 8, 5, 9),
    ]
    result = entries_in_span(_sorted_files(rows), 100, 200)
    assert result["filename"].tolist() == ["train/a/s/2.dcm", "train/a/s/1.dcm"]
    assert result.index.tolist() == [0, 1]
    assert entries_in_span(_sorted_files(rows), 150, 200).empty
