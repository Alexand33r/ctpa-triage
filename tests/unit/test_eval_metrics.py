import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from ctpa_triage.eval.metrics import (
    METRIC_NAMES,
    bootstrap_metrics,
    breakdown,
    point_metrics,
    pooled_kernel,
    specificity_at_sensitivity,
    thickness_bin,
    threshold_at_sensitivity,
    top_kernels,
)


def _data() -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    rng = np.random.default_rng(1)
    labels = np.array([0] * 100 + [1] * 60, dtype=np.int64)
    scores = np.concatenate([rng.normal(0.3, 0.15, 100), rng.normal(0.7, 0.15, 60)])
    return labels, np.clip(scores, 0, 1)


def test_perfect_scores() -> None:
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = point_metrics(labels, scores)
    assert metrics["auroc"] == 1.0
    assert metrics["auprc"] == 1.0
    assert metrics["specificity_at_90_sensitivity"] == 1.0
    assert metrics["brier"] == pytest.approx(0.025)


def test_constant_scores_are_chance() -> None:
    labels = np.array([0, 1, 0, 1], dtype=np.int64)
    assert point_metrics(labels, np.full(4, 0.5))["auroc"] == 0.5


def test_threshold_reaches_target_sensitivity() -> None:
    labels, scores = _data()
    threshold = threshold_at_sensitivity(labels, scores, 0.9)
    assert (scores[labels == 1] >= threshold).mean() >= 0.9
    assert 0.0 < specificity_at_sensitivity(labels, scores, 0.9) < 1.0


def test_bootstrap_interval_brackets_the_estimate() -> None:
    labels, scores = _data()
    result = bootstrap_metrics(labels, scores, resamples=200)
    assert set(result) == set(METRIC_NAMES)
    for item in result.values():
        assert item.low <= item.value <= item.high
    assert result == bootstrap_metrics(labels, scores, resamples=200)


def test_bootstrap_redraws_single_class_resamples() -> None:
    labels = np.array([0] * 9 + [1], dtype=np.int64)
    scores = np.linspace(0, 1, 10)
    assert bootstrap_metrics(labels, scores, resamples=20)["auroc"].low >= 0.0


def test_thickness_bins() -> None:
    assert thickness_bin(0.625) == "<=1.0 mm"
    assert thickness_bin(1.0) == "<=1.0 mm"
    assert thickness_bin(1.25) == ">1.0 to 2.5 mm"
    assert thickness_bin(2.5) == ">1.0 to 2.5 mm"
    assert thickness_bin(5.0) == ">2.5 mm"
    assert thickness_bin(float("nan")) == "unknown"
    assert thickness_bin(None) == "unknown"


def test_kernel_pooling() -> None:
    kernels = pd.Series(["a", "a", "a", "b", "b", "c", None])
    keep = top_kernels(kernels, 2)
    assert keep == ["a", "b"]
    assert pooled_kernel(kernels, keep).tolist() == ["a", "a", "a", "b", "b", "other", "unknown"]


def test_breakdown_handles_single_class_groups() -> None:
    frame = pd.DataFrame(
        {
            "group": ["x", "x", "x", "x", "y", "y", "z"],
            "label": [0, 0, 1, 1, 0, 0, 1],
            "score": [0.1, 0.6, 0.9, 0.4, 0.2, 0.3, 0.8],
        }
    )
    table = {row["subgroup"]: row for row in breakdown(frame, "group", 0.5).to_dict("records")}
    assert table["x"]["studies"] == 4
    assert table["x"]["sensitivity"] == 0.5
    assert table["x"]["specificity"] == 0.5
    assert table["x"]["auroc"] == pytest.approx(0.75)
    assert np.isnan(table["y"]["sensitivity"])
    assert table["y"]["specificity"] == 1.0
    assert np.isnan(table["y"]["auroc"])
    assert np.isnan(table["z"]["specificity"])
