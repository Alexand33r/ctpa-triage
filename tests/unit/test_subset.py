from pathlib import Path

import pandas as pd
import pytest

from ctpa_triage.ingest.errors import (
    ConflictingLabelsError,
    InconsistentLabelsError,
    InsufficientCandidatesError,
    StudySetMismatchError,
)
from ctpa_triage.ingest.subset import (
    GROUPS,
    LABEL_COLUMNS,
    SELECTION_COLUMNS,
    STAGE1_QUOTAS,
    assign_terciles,
    derive_study_labels,
    load_train_labels,
    select_stage1,
    split_evenly,
    write_selection,
)

LabelRow = tuple[str, int, int, int, int]


def image_labels(rows: list[LabelRow]) -> pd.DataFrame:
    """Build image-level train.csv rows: study, negative, indeterminate, rv_lv_gte_1, central."""
    return pd.DataFrame(rows, columns=["StudyInstanceUID", *LABEL_COLUMNS])


def make_spans(sizes: dict[str, int]) -> pd.DataFrame:
    keys = sorted(sizes)
    return pd.DataFrame(
        {
            "study_key": keys,
            "start_offset": [1000 * i for i in range(len(keys))],
            "end_offset": [1000 * i + 900 for i in range(len(keys))],
            "entry_count": 3,
            "compressed_bytes": [sizes[key] for key in keys],
            "end_is_upper_bound": False,
        }
    )


def make_universe() -> tuple[pd.DataFrame, pd.DataFrame]:
    """600 studies: group cycles with the key and size grows with it, so every cell has 50."""
    sizes = {f"s{i:04d}": 1000 + 7 * i for i in range(600)}
    labels = pd.DataFrame(
        {"study_key": sorted(sizes), "group": [GROUPS[i % 4] for i in range(600)]}
    )
    return make_spans(sizes), labels


def test_derive_study_labels_assigns_the_four_groups() -> None:
    train = image_labels(
        [
            ("neg", 1, 0, 0, 0),
            ("neg", 1, 0, 0, 0),
            ("ind", 0, 1, 0, 0),
            ("pos", 0, 0, 0, 0),
            ("rv", 0, 0, 1, 0),
            ("central", 0, 0, 0, 1),
            ("both", 0, 0, 1, 1),
        ]
    )

    labels = derive_study_labels(train)

    assert labels.to_dict("list") == {
        "study_key": ["both", "central", "ind", "neg", "pos", "rv"],
        "group": [
            "critical",
            "critical",
            "indeterminate",
            "negative",
            "positive_non_critical",
            "critical",
        ],
    }


@pytest.mark.parametrize("column", LABEL_COLUMNS)
def test_labels_that_vary_within_a_study_are_rejected(column: str) -> None:
    train = image_labels(
        [("study-777", 0, 0, 0, 0), ("study-777", 0, 0, 0, 0), ("study-888", 0, 0, 0, 0)]
    )
    train.loc[1, column] = 1

    with pytest.raises(InconsistentLabelsError, match="1 studies") as caught:
        derive_study_labels(train)

    assert "study-777" not in str(caught.value)


def test_negative_and_indeterminate_together_are_rejected() -> None:
    train = image_labels([("a", 1, 1, 0, 0), ("b", 1, 0, 0, 0)])

    with pytest.raises(ConflictingLabelsError, match="1 studies"):
        derive_study_labels(train)


def test_load_train_labels_reads_only_the_needed_columns(tmp_path: Path) -> None:
    path = tmp_path / "train.csv"
    image_labels([("a", 1, 0, 0, 0)]).assign(pe_present_on_image=0).to_csv(path, index=False)

    assert list(load_train_labels(path).columns) == ["StudyInstanceUID", *LABEL_COLUMNS]


@pytest.mark.parametrize(
    ("total", "parts", "expected"),
    [(60, 3, [20, 20, 20]), (50, 3, [17, 17, 16]), (11, 3, [4, 4, 3]), (2, 3, [1, 1, 0])],
)
def test_split_evenly_gives_remainders_to_the_lower_parts(
    total: int, parts: int, expected: list[int]
) -> None:
    assert split_evenly(total, parts) == expected


@pytest.mark.parametrize(("count", "sizes"), [(9, [3, 3, 3]), (10, [4, 3, 3]), (11, [4, 4, 3])])
def test_terciles_have_equal_counts_with_remainders_in_the_lower_bins(
    count: int, sizes: list[int]
) -> None:
    spans = make_spans({f"s{i:02d}": 100 + i for i in range(count)})

    terciles = assign_terciles(spans)

    assert terciles.value_counts().sort_index().tolist() == sizes
    assert terciles.index.name is None or terciles.index.name == "study_key"


def test_tercile_ties_in_size_are_broken_by_study_key() -> None:
    spans = make_spans({f"s{i}": 500 for i in range(7)})

    terciles = assign_terciles(spans)

    assert terciles.to_dict() == {"s0": 0, "s1": 0, "s2": 0, "s3": 1, "s4": 1, "s5": 2, "s6": 2}


def test_terciles_rank_by_size_before_key() -> None:
    spans = make_spans({"a": 300, "b": 200, "c": 100})

    assert assign_terciles(spans).to_dict() == {"c": 0, "b": 1, "a": 2}


def test_stage1_selection_meets_every_quota_and_balances_terciles() -> None:
    spans, labels = make_universe()

    selection = select_stage1(spans, labels)

    assert list(selection.columns) == SELECTION_COLUMNS
    assert len(selection) == 200
    assert selection["study_key"].is_unique
    counts = selection.groupby(["group", "tercile"]).size()
    expected = {group: split_evenly(quota, 3) for group, quota in STAGE1_QUOTAS.items()}
    for group, per_tercile in expected.items():
        assert [int(counts[(group, tercile)]) for tercile in range(3)] == per_tercile


def test_stage1_selection_matches_the_golden_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guard against numpy Generator stream changes across numpy versions.

    The expected keys were produced by the implementation with numpy 2.5.4. If a numpy upgrade
    changes them, the stage-1 subset is no longer reproducible and the change needs a decision.
    """
    monkeypatch.setattr("ctpa_triage.ingest.subset.STAGE1_QUOTAS", dict.fromkeys(GROUPS, 3))
    sizes = {f"s{i:02d}": 1000 + i for i in range(60)}
    spans = make_spans(sizes)
    labels = pd.DataFrame({"study_key": sorted(sizes), "group": [GROUPS[i % 4] for i in range(60)]})

    selection = select_stage1(spans, labels)

    assert selection["study_key"].tolist() == [
        "s00",
        "s32",
        "s52",
        "s09",
        "s29",
        "s57",
        "s02",
        "s34",
        "s46",
        "s03",
        "s31",
        "s59",
    ]


def test_stage1_selection_carries_the_span_columns_and_tercile_of_each_study() -> None:
    spans, labels = make_universe()

    selection = select_stage1(spans, labels)

    merged = selection.merge(spans, on="study_key", suffixes=("", "_span"))
    assert (merged["start_offset"] == merged["start_offset_span"]).all()
    assert (merged["end_offset"] == merged["end_offset_span"]).all()
    assert (merged["compressed_bytes"] == merged["compressed_bytes_span"]).all()
    assert (merged["tercile"] == assign_terciles(spans).loc[merged["study_key"]].to_numpy()).all()


def test_stage1_selection_is_identical_across_runs_and_input_row_order() -> None:
    spans, labels = make_universe()

    first = select_stage1(spans, labels)
    second = select_stage1(spans, labels)
    shuffled = select_stage1(
        spans.sample(frac=1, random_state=11), labels.sample(frac=1, random_state=12)
    )

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(first, shuffled)


def test_a_cell_that_cannot_supply_its_quota_is_rejected() -> None:
    spans, labels = make_universe()
    smallest_third = sorted(spans["compressed_bytes"])[200]
    labels = labels.merge(spans[["study_key", "compressed_bytes"]], on="study_key")
    in_top_terciles = labels["compressed_bytes"] >= smallest_third
    labels.loc[in_top_terciles & (labels["group"] == "critical"), "group"] = "negative"

    with pytest.raises(InsufficientCandidatesError, match="group critical tercile 1"):
        select_stage1(spans, labels[["study_key", "group"]])


def test_too_few_studies_for_the_quotas_are_rejected() -> None:
    spans = make_spans({"a": 1, "b": 2, "c": 3})
    labels = pd.DataFrame({"study_key": ["a", "b", "c"], "group": ["negative"] * 3})

    with pytest.raises(InsufficientCandidatesError, match="group negative tercile 0"):
        select_stage1(spans, labels)


def test_differing_study_sets_are_rejected_without_naming_studies() -> None:
    spans = make_spans({"a": 1, "b": 2, "c": 3})
    labels = pd.DataFrame({"study_key": ["b", "c", "d"], "group": ["negative"] * 3})

    with pytest.raises(
        StudySetMismatchError, match="1 studies appear only in the archive"
    ) as caught:
        select_stage1(spans, labels)

    assert "only in train.csv" in str(caught.value)
    assert "'a'" not in str(caught.value)


def test_write_selection_creates_directories_and_leaves_no_temporary_file(
    tmp_path: Path,
) -> None:
    spans, labels = make_universe()
    selection = select_stage1(spans, labels)
    target = tmp_path / "derived" / "stage1_selection.parquet"

    write_selection(selection, target)

    pd.testing.assert_frame_equal(pd.read_parquet(target), selection)
    assert [path.name for path in target.parent.iterdir()] == [target.name]


def test_write_selection_replaces_an_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "stage1_selection.parquet"
    pd.DataFrame({"old": [1]}).to_parquet(target)
    spans, labels = make_universe()
    selection = select_stage1(spans, labels)

    write_selection(selection, target)

    assert list(pd.read_parquet(target).columns) == SELECTION_COLUMNS


def test_a_failed_write_keeps_the_existing_file_and_removes_the_temporary_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "stage1_selection.parquet"
    pd.DataFrame({"old": [1]}).to_parquet(target)

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail)

    with pytest.raises(OSError, match="disk full"):
        write_selection(pd.DataFrame({"new": [2]}), target)

    monkeypatch.undo()
    assert list(pd.read_parquet(target).columns) == ["old"]
    assert [path.name for path in tmp_path.iterdir()] == [target.name]
