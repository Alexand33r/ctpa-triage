"""Study-level 70/15/15 split stratified by label group (ADR 0004, decision 2)."""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
POSITIVE_GROUPS = frozenset({"positive_non_critical", "critical"})
EXCLUDED = "excluded"


class SplitError(Exception):
    """The split cannot be built or loaded."""


def build_split(manifest: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Return ``study_id``, ``group``, ``label`` and ``split`` for every done study.

    Studies flagged ``non_chest`` get the split ``excluded`` and are left out of the stratified
    draw. Within each label group the studies are shuffled with ``seed`` and cut at 70% and 85%.

    Raises:
        SplitError: a done study has no label group.
    """
    done = manifest[manifest["state"] == "done"]
    if done["group"].isna().any():
        raise SplitError("a done study has no label group")
    frame = pd.DataFrame(
        {
            "study_id": done["study_id"].to_numpy(),
            "group": done["group"].to_numpy(),
            "non_chest": done["non_chest"].fillna(False).to_numpy(dtype=bool),
        }
    ).sort_values("study_id", ignore_index=True)
    frame["label"] = frame["group"].isin(POSITIVE_GROUPS).astype(np.int8)
    frame["split"] = EXCLUDED
    rng = np.random.default_rng(seed)
    for _, members in frame[~frame["non_chest"]].groupby("group", sort=True):
        order = rng.permutation(members.index.to_numpy())
        cut_train = round(len(order) * FRACTIONS["train"])
        cut_val = round(len(order) * (FRACTIONS["train"] + FRACTIONS["val"]))
        frame.loc[order[:cut_train], "split"] = "train"
        frame.loc[order[cut_train:cut_val], "split"] = "val"
        frame.loc[order[cut_val:], "split"] = "test"
    return frame.drop(columns="non_chest")


def write_split(frame: pd.DataFrame, path: Path) -> None:
    """Write the split once.

    Raises:
        SplitError: ``path`` already exists.
    """
    if path.exists():
        raise SplitError("the split file already exists and is never recomputed")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def read_split(path: Path) -> pd.DataFrame:
    """Read the written split.

    Raises:
        SplitError: ``path`` does not exist.
    """
    if not path.is_file():
        raise SplitError("the split file does not exist; run `eval split` first")
    return pd.read_parquet(path)
