from pathlib import Path

import numpy as np
import pytest
from clot_helpers import labels_with_clots

from ctpa_triage.clot.froc import (
    Candidates,
    CaseResult,
    evaluate_case,
    find_candidates,
    froc_curve,
    sensitivity_at,
    strict_hits,
    summarize,
    threshold_at,
)


def probability(shape: tuple[int, int, int] = (20, 20, 20)) -> np.ndarray:
    return np.full(shape, -10.0, dtype=np.float32)


def test_find_candidates_scores_and_size_filter() -> None:
    prob = probability()
    prob[2:5, 2:5, 2:5] = 0.9
    prob[10, 10, 10] = 0.95
    prob[15:18, 15, 15] = 0.3
    found = find_candidates(prob)
    assert found.scores.tolist() == pytest.approx([0.9, 0.3])
    assert set(np.unique(found.labels)) == {0, 1, 2}
    none = find_candidates(probability())
    assert none.scores.size == 0
    assert find_candidates(prob, threshold=0.5).scores.tolist() == pytest.approx([0.9])


def result_for(
    prob: np.ndarray, reference: np.ndarray, lost: list[int] | None = None
) -> CaseResult:
    return evaluate_case(
        "c",
        reference,
        find_candidates(prob),
        find_candidates(prob, 0.5),
        lost or [],
        {1: 50.0, 2: 70.0, 9: 5.0},
    )


def test_evaluate_case_hits_misses_and_false_positives() -> None:
    reference = labels_with_clots(
        (20, 20, 20),
        (1, (slice(2, 6), slice(2, 6), slice(2, 6))),
        (2, (slice(8, 12), slice(8, 12), slice(8, 12))),
    )
    prob = probability()
    prob[3:6, 3:6, 3:6] = 0.8
    prob[0:3, 17:20, 17:20] = 0.6
    result = result_for(prob, reference)
    assert result.clot_ids == [1, 2]
    assert result.clot_scores == [pytest.approx(0.8), None]
    assert result.fp_scores == [pytest.approx(0.6)]
    assert result.clot_volumes_mm3 == [50.0, 70.0]
    assert result.clot_central == [False, True]
    assert 0.0 < result.dice[0] < 1.0
    assert len(result.dice) == 1


def test_two_candidates_on_one_clot_count_once() -> None:
    reference = labels_with_clots((20, 20, 20), (1, (slice(2, 12), slice(2, 4), slice(2, 4))))
    prob = probability()
    prob[2:5, 2:4, 2:4] = 0.9
    prob[9:12, 2:4, 2:4] = 0.7
    result = result_for(prob, reference)
    assert result.fp_scores == []
    assert result.clot_scores == [pytest.approx(0.9)]


def test_lost_clot_is_listed_and_missed() -> None:
    reference = labels_with_clots((20, 20, 20), (1, (slice(2, 6), slice(2, 6), slice(2, 6))))
    result = result_for(probability(), reference, lost=[9])
    assert result.clot_ids == [1, 9]
    assert result.clot_scores == [None, None]
    assert result.clot_central[1] is False
    assert result.dice == []


def test_froc_and_summary() -> None:
    results = [
        CaseResult("a", [1, 2], [0.9, 0.4], [10.0, 20.0], [True, False], [0.7], [0.8]),
        CaseResult("b", [], [], [], [], [0.8, 0.2], []),
    ]
    per_scan, sensitivity = froc_curve(results)
    assert per_scan[0] == 0.0
    assert sensitivity[-1] == 1.0
    assert sensitivity_at(results, 0) == 0.5
    assert sensitivity_at(results, 1) == 1.0
    assert sensitivity_at(results, 0.5) == 0.5
    summary = summarize(results)
    assert summary["sensitivity_at_4_fp"] == 1.0
    assert summary["mean_dice"] == pytest.approx(0.8)
    assert (summary["clots"], summary["scans"]) == (2.0, 2.0)
    assert threshold_at(results, 0.5) == pytest.approx(0.8)
    assert threshold_at(results, 0) == pytest.approx(0.9)
    assert threshold_at(results, 5) == pytest.approx(0.2)


def test_summary_without_dice_and_empty_allowed_set() -> None:
    results = [CaseResult("a", [1], [None], [1.0], [False], [0.9], [])]
    assert summarize(results)["mean_dice"] == 0.0
    assert sensitivity_at(results, 0) == 0.0
    assert Candidates(np.zeros((1, 1, 1), dtype=np.int32), np.zeros(0)).scores.size == 0


def test_saturated_scores_stay_distinct_after_saving(tmp_path: Path) -> None:
    """Logits 12, 15 and 20 are three different scores after a float16 save and load."""
    volume = probability()
    volume[2:5, 2:5, 2:5] = 12.0
    volume[8:11, 8:11, 8:11] = 15.0
    volume[14:17, 14:17, 14:17] = 20.0
    path = tmp_path / "x.npz"
    np.savez_compressed(path, logit=volume.astype(np.float16))
    with np.load(path) as archive:
        scores = find_candidates(archive["logit"].astype(np.float32)).scores
    assert sorted(scores.tolist()) == [12.0, 15.0, 20.0]


def test_scores_above_one_and_minus_infinity_do_not_break_the_curve() -> None:
    """Logits are unbounded: the 'nothing is positive' threshold sits above every score."""
    results = [
        CaseResult("a", [1, 2], [12.0, None], [10.0, 20.0], [True, False], [15.0, 9.0], []),
        CaseResult("b", [], [], [], [], [20.0, -np.inf], []),
    ]
    per_scan, sensitivity = froc_curve(results)
    assert per_scan[0] == 0.0
    assert sensitivity[0] == 0.0
    assert threshold_at(results, 0) > 20.0
    assert threshold_at(results, 0.5) == pytest.approx(20.0)
    assert sensitivity_at(results, 0.5) == 0.0
    assert sensitivity_at(results, 2) == 0.5
    only_negative_infinity = [CaseResult("c", [1], [None], [1.0], [True], [-np.inf], [])]
    assert threshold_at(only_negative_infinity, 0) > -np.inf
    assert threshold_at([CaseResult("d", [], [], [], [], [], [])], 1) == 1.0


def test_strict_hits_need_coverage_by_one_candidate_above_the_threshold() -> None:
    reference = np.zeros((1, 1, 20), np.uint8)
    reference[0, 0, 0:10] = 1
    reference[0, 0, 12:14] = 2
    reference[0, 0, 16:18] = 3
    labels = np.zeros((1, 1, 20), np.int32)
    labels[0, 0, 9] = 1  # covers 1 of 10 voxels of clot 1 (10%)
    labels[0, 0, 12] = 2  # covers 1 of 2 voxels of clot 2 but scores too low
    labels[0, 0, 15:17] = 3  # covers 1 of 2 voxels of clot 3
    candidates = Candidates(labels, np.array([5.0, -1.0, 4.0]))
    assert strict_hits(reference, candidates, 0.0, 0.1) == {1: True, 2: False, 3: True}
    assert strict_hits(reference, candidates, 0.0, 0.6) == {1: False, 2: False, 3: False}
    assert strict_hits(reference, Candidates(np.zeros_like(labels), np.zeros(0)), 0.0, 0.1) == {
        1: False,
        2: False,
        3: False,
    }
