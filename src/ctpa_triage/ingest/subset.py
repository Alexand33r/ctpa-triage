"""Study-level labels, size terciles and the deterministic stage-1 subset."""

import tempfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from ctpa_triage.ingest.errors import (
    ConflictingLabelsError,
    InconsistentLabelsError,
    InsufficientCandidatesError,
    StudySetMismatchError,
)

GROUPS = ("negative", "indeterminate", "positive_non_critical", "critical")
STAGE1_QUOTAS: Mapping[str, int] = {
    "negative": 60,
    "indeterminate": 30,
    "positive_non_critical": 50,
    "critical": 60,
}
TERCILES = 3
SEED = 42

STUDY_COLUMN = "StudyInstanceUID"
LABEL_COLUMNS = ["negative_exam_for_pe", "indeterminate", "rv_lv_ratio_gte_1", "central_pe"]
SELECTION_COLUMNS = [
    "study_key",
    "group",
    "tercile",
    "compressed_bytes",
    "start_offset",
    "end_offset",
    "end_is_upper_bound",
]


def load_train_labels(path: Path) -> pd.DataFrame:
    """Load the image-level label columns needed for study-level grouping from train.csv."""
    return pd.read_csv(path, usecols=[STUDY_COLUMN, *LABEL_COLUMNS])


def derive_study_labels(train: pd.DataFrame) -> pd.DataFrame:
    """Reduce image-level labels to one group per study.

    Groups are negative, indeterminate, positive_non_critical and critical, where critical is a
    positive study with ``rv_lv_ratio_gte_1`` or ``central_pe`` set. The result has the columns
    ``study_key`` and ``group``, sorted by study key.

    Raises:
        InconsistentLabelsError: a label varies between the images of one study.
        ConflictingLabelsError: a study is both negative and indeterminate.
    """
    labels = train.rename(columns={STUDY_COLUMN: "study_key"})
    varying = labels.groupby("study_key")[LABEL_COLUMNS].nunique() > 1
    if varying.any(axis=1).any():
        raise InconsistentLabelsError(
            f"{int(varying.any(axis=1).sum())} studies have labels that vary between images"
        )
    studies = labels.drop_duplicates("study_key").sort_values("study_key").reset_index(drop=True)
    negative = studies["negative_exam_for_pe"] == 1
    indeterminate = studies["indeterminate"] == 1
    if (negative & indeterminate).any():
        raise ConflictingLabelsError(
            f"{int((negative & indeterminate).sum())} studies are both negative and indeterminate"
        )
    critical = (studies["rv_lv_ratio_gte_1"] == 1) | (studies["central_pe"] == 1)
    group = np.select(
        [negative, indeterminate, critical],
        ["negative", "indeterminate", "critical"],
        default="positive_non_critical",
    )
    return pd.DataFrame({"study_key": studies["study_key"], "group": group})


def split_evenly(total: int, parts: int) -> list[int]:
    """Split ``total`` into ``parts`` near-equal integers, remainders going to the lower parts."""
    base, remainder = divmod(total, parts)
    return [base + (1 if part < remainder else 0) for part in range(parts)]


def assign_terciles(spans: pd.DataFrame) -> pd.Series:
    """Assign each study to a compressed-size tercile (0 is the smallest) by rank.

    Studies are ordered by compressed bytes, then study key, and cut into three equal-count bins
    with remainders going to the lower terciles. The result is indexed by study key.
    """
    ordered = spans.sort_values(["compressed_bytes", "study_key"], kind="stable")
    terciles = np.repeat(np.arange(TERCILES), split_evenly(len(ordered), TERCILES))
    return pd.Series(terciles, index=ordered["study_key"].to_numpy(), name="tercile")


def select_stage1(spans: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Select the stage-1 subset from archive spans and study-level labels.

    Each group's quota is split as evenly as possible over the terciles, remainders going to the
    lower terciles. One generator seeded with 42 visits the cells in a fixed order (groups as in
    ``GROUPS``, terciles low to high) and samples without replacement from the candidates sorted
    by study key, so the result does not depend on input row order.

    Raises:
        StudySetMismatchError: the two inputs describe different sets of studies.
        InsufficientCandidatesError: a cell has fewer candidates than its quota.
    """
    only_spans = set(spans["study_key"]) - set(labels["study_key"])
    only_labels = set(labels["study_key"]) - set(spans["study_key"])
    if only_spans or only_labels:
        raise StudySetMismatchError(
            f"{len(only_spans)} studies appear only in the archive index and "
            f"{len(only_labels)} only in train.csv"
        )
    frame = spans.merge(labels, on="study_key")
    frame["tercile"] = frame["study_key"].map(assign_terciles(spans))
    frame = frame.sort_values("study_key").reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    chosen: list[np.ndarray] = []
    for group in GROUPS:
        for tercile, quota in enumerate(split_evenly(STAGE1_QUOTAS[group], TERCILES)):
            cell = frame.index[(frame["group"] == group) & (frame["tercile"] == tercile)]
            if len(cell) < quota:
                raise InsufficientCandidatesError(
                    f"group {group} tercile {tercile} has {len(cell)} candidates for a quota "
                    f"of {quota}"
                )
            picks = rng.choice(len(cell), size=quota, replace=False)
            chosen.append(cell.to_numpy()[np.sort(picks)])
    return frame.loc[np.concatenate(chosen), SELECTION_COLUMNS].reset_index(drop=True)


def write_selection(selection: pd.DataFrame, path: Path) -> None:
    """Write the selection as Parquet atomically via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            selection.to_parquet(handle, index=False)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)
