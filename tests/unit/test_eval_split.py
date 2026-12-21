import pandas as pd
import pytest
from eval_helpers import synthetic_manifest

from ctpa_triage.eval.split import (
    EXCLUDED,
    SplitError,
    build_split,
    read_split,
    write_split,
)


def test_split_is_stratified_and_deterministic() -> None:
    manifest = synthetic_manifest()
    first = build_split(manifest)
    second = build_split(manifest)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 120
    assert set(first.loc[first["split"] == EXCLUDED, "study_id"]) == {"s0000", "s0001"}
    kept = first[first["split"] != EXCLUDED]
    counts = kept["split"].value_counts()
    assert len(kept) == 118
    assert 80 <= counts["train"] <= 86
    assert counts["val"] >= 15
    assert counts["test"] >= 15
    for _, members in kept.groupby("group"):
        assert set(members["split"]) == {"train", "val", "test"}


def test_label_is_any_pe() -> None:
    frame = build_split(synthetic_manifest())
    positive = frame["group"].isin(["positive_non_critical", "critical"])
    assert (frame["label"] == 1).tolist() == positive.tolist()


def test_quarantined_studies_are_left_out() -> None:
    frame = build_split(synthetic_manifest())
    assert "s0120" not in set(frame["study_id"])


def test_missing_group_is_rejected() -> None:
    manifest = synthetic_manifest()
    manifest.loc[5, "group"] = None
    with pytest.raises(SplitError, match="label group"):
        build_split(manifest)


def test_split_is_written_once(tmp_path: pytest.TempPathFactory) -> None:
    path = tmp_path / "eval" / "split.parquet"  # type: ignore[operator]
    with pytest.raises(SplitError, match="does not exist"):
        read_split(path)
    frame = build_split(synthetic_manifest())
    write_split(frame, path)
    pd.testing.assert_frame_equal(read_split(path), frame)
    with pytest.raises(SplitError, match="already exists"):
        write_split(frame, path)
