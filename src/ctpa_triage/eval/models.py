"""B0 prior, B1 metadata probe and B2 embedding probe (ADR 0004, decision 6)."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ctpa_triage.eval.metrics import UNKNOWN, thickness_bin

C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
METADATA_COLUMNS = ("mask_status", "convolution_kernel", "thickness_bin", "patient_position")
MAX_ITER = 5000

Floats = NDArray[np.float64]
Labels = NDArray[np.int64]


@dataclass(frozen=True)
class Fitted:
    """A fitted probe with its chosen penalty and validation AUROC."""

    pipeline: Pipeline
    c: float
    val_auroc: float

    def score(self, features: Floats | pd.DataFrame) -> Floats:
        """Return the positive-class probability for each row."""
        return np.asarray(self.pipeline.predict_proba(features)[:, 1], dtype=np.float64)


def metadata_frame(manifest: pd.DataFrame) -> pd.DataFrame:
    """Return the B1 features: four categorical columns, missing values as ``unknown``."""
    frame = pd.DataFrame(
        {
            "mask_status": manifest["mask_status"],
            "convolution_kernel": manifest["convolution_kernel"],
            "thickness_bin": manifest["slice_thickness_mm"].map(thickness_bin),
            "patient_position": manifest["patient_position"],
        }
    )
    return frame.fillna(UNKNOWN).astype(str).reset_index(drop=True)


def prior_scores(train_labels: Labels, count: int) -> Floats:
    """Return B0: the training prevalence as a constant score for ``count`` studies."""
    return np.full(count, float(np.mean(train_labels)))


def _fit(
    make: Callable[[], Any],
    train: Floats | pd.DataFrame,
    train_labels: Labels,
    val: Floats | pd.DataFrame,
    val_labels: Labels,
) -> Fitted:
    best: Fitted | None = None
    for c in C_GRID:
        pipeline = Pipeline(
            [
                ("transform", make()),
                ("model", LogisticRegression(C=c, max_iter=MAX_ITER)),
            ]
        )
        pipeline.fit(train, train_labels)
        auroc = float(roc_auc_score(val_labels, pipeline.predict_proba(val)[:, 1]))
        if best is None or auroc > best.val_auroc:
            best = Fitted(pipeline, c, auroc)
    assert best is not None
    return best


def fit_metadata_probe(
    train: pd.DataFrame, train_labels: Labels, val: pd.DataFrame, val_labels: Labels
) -> Fitted:
    """Fit B1 on train, choosing the penalty by validation AUROC."""
    return _fit(
        lambda: OneHotEncoder(handle_unknown="ignore"), train, train_labels, val, val_labels
    )


def fit_embedding_probe(
    train: Floats, train_labels: Labels, val: Floats, val_labels: Labels
) -> Fitted:
    """Fit B2 on train, choosing the penalty by validation AUROC."""
    return _fit(StandardScaler, train, train_labels, val, val_labels)
