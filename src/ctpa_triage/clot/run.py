"""Orchestration of preparation, training, evaluation and the report (ADR 0005)."""

import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import numpy as np
import torch

from ctpa_triage.clot.data import (
    list_cases,
    load_prepared,
    make_folds,
    prepare_case,
    read_folds,
    save_prepared,
    write_folds,
)
from ctpa_triage.clot.froc import (
    FP_LEVELS,
    OPERATING_THRESHOLD,
    CaseResult,
    evaluate_case,
    find_candidates,
    summarize,
    threshold_at,
)
from ctpa_triage.clot.rule import rule_candidates
from ctpa_triage.clot.train import TrainConfig, load_model, predict, train_fold

METHODS = ("model", "rule")
METRICS = (
    ("sensitivity_at_1_fp", "Sensitivity at 1 FP/scan"),
    ("sensitivity_at_2_fp", "Sensitivity at 2 FP/scan"),
    ("sensitivity_at_4_fp", "Sensitivity at 4 FP/scan"),
    ("mean_dice", "Dice of detected clots"),
)


class Derived:
    """Paths under ``<data_dir>/cadpe/derived``."""

    def __init__(self, data_dir: Path) -> None:
        self.cadpe = data_dir / "cadpe"
        self.root = self.cadpe / "derived"
        self.prep = self.root / "prep-v1"
        self.folds = self.root / "folds.json"
        self.pred = self.root / "pred"

    def model_dir(self, fold: int) -> Path:
        """Checkpoints of one fold."""
        return self.root / "models" / f"fold{fold}"

    def result_path(self, method: str, fold: int) -> Path:
        """Detection results of one method on one fold's test scans."""
        return self.root / "results" / method / f"fold{fold}.json"


def prepare_all(
    derived: Derived, progress: Callable[[str], None] = lambda _line: None
) -> dict[str, Any]:
    """Prepare every scan not yet prepared and write the folds once; return a summary."""
    cases = list_cases(derived.cadpe)
    if not derived.folds.is_file():
        write_folds(make_folds([case.case_id for case in cases]), derived.folds)
    lost_total = 0
    for case in cases:
        if (derived.prep / f"{case.case_id}.npz").is_file():
            continue
        prepared = prepare_case(case)
        save_prepared(prepared, derived.prep)
        lost_total += len(prepared.lost_clots)
        progress(
            f"{case.case_id}: {len(prepared.clot_volume_mm3)} clots, "
            f"{len(prepared.lost_clots)} lost"
        )
    return {"scans": len(cases), "lost_clots": lost_total}


def _split(derived: Derived, fold: int) -> tuple[list[str], list[str], list[str]]:
    folds = read_folds(derived.folds)
    count = max(folds.values()) + 1
    val_fold = (fold + 1) % count
    train = [c for c, f in sorted(folds.items()) if f not in (fold, val_fold)]
    val = [c for c, f in sorted(folds.items()) if f == val_fold]
    test = [c for c, f in sorted(folds.items()) if f == fold]
    return train, val, test


def train_one(
    derived: Derived,
    fold: int,
    config: TrainConfig,
    device: torch.device,
    log: Callable[[str], None] = lambda _line: None,
) -> Path:
    """Train the model of one fold and return its best checkpoint."""
    train, val, _ = _split(derived, fold)
    return train_fold(
        [load_prepared(derived.prep, c) for c in train],
        [load_prepared(derived.prep, c) for c in val],
        config,
        derived.model_dir(fold),
        device,
        log,
        run_name=f"fold{fold}",
    )


def _result_json(result: CaseResult) -> dict[str, Any]:
    return asdict(result)


def evaluate_fold(
    derived: Derived,
    fold: int,
    method: str,
    config: TrainConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Score one fold's test scans with ``model`` or ``rule`` and write the results.

    The model's probability volumes are saved as float16 under ``pred/``.
    """
    _, _, test = _split(derived, fold)
    model = (
        load_model(derived.model_dir(fold) / "best.pt", config, device)
        if method == "model"
        else None
    )
    results: list[CaseResult] = []
    for case_id in test:
        prepared = load_prepared(derived.prep, case_id)
        if model is not None:
            probability = predict(model, prepared.image, device, config.patch, config.overlap)
            derived.pred.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                derived.pred / f"{case_id}.npz", probability=probability.astype(np.float16)
            )
            candidates = find_candidates(probability)
            operating = find_candidates(probability, OPERATING_THRESHOLD)
        else:
            candidates = operating = rule_candidates(prepared.image)
        results.append(
            evaluate_case(
                case_id,
                prepared.labels,
                candidates,
                operating,
                prepared.lost_clots,
                prepared.clot_volume_mm3,
            )
        )
    payload = {
        "method": method,
        "fold": fold,
        "summary": summarize(results),
        "cases": [_result_json(result) for result in results],
    }
    path = derived.result_path(method, fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return payload


def _load_results(derived: Derived, method: str) -> list[dict[str, Any]]:
    folds = []
    for fold in range(5):
        path = derived.result_path(method, fold)
        if path.is_file():
            folds.append(json.loads(path.read_text()))
    return folds


def _cases(folds: list[dict[str, Any]]) -> list[CaseResult]:
    return [CaseResult(**case) for fold in folds for case in fold["cases"]]


def _tertile_edges(results: list[CaseResult]) -> tuple[float, float]:
    volumes = [v for r in results for v in r.clot_volumes_mm3]
    low, high = np.percentile(volumes, [100 / 3, 200 / 3])
    return float(low), float(high)


def _subgroups(results: list[CaseResult], threshold: float) -> list[tuple[str, int, int]]:
    low, high = _tertile_edges(results)
    groups: dict[str, list[bool]] = {
        f"small (below {low:,.0f} mm3)": [],
        f"medium ({low:,.0f} to {high:,.0f} mm3)": [],
        f"large (above {high:,.0f} mm3)": [],
        "central": [],
        "peripheral": [],
    }
    names = list(groups)
    for result in results:
        for score, volume, central in zip(
            result.clot_scores, result.clot_volumes_mm3, result.clot_central, strict=True
        ):
            hit = score is not None and score >= threshold
            groups[names[0] if volume < low else names[1] if volume <= high else names[2]].append(
                hit
            )
            groups[names[3] if central else names[4]].append(hit)
    return [(name, sum(hits), len(hits)) for name, hits in groups.items()]


def build_report(derived: Derived) -> str:
    """Render the aggregate localization results for every method with results on disk."""
    lines = [
        "# Results: clot localization on CAD-PE",
        "",
        "Design: `docs/decisions/0005-clot-localization.md`. This is localization on scans that",
        "almost all contain emboli (89 of 91; two have empty reference masks), not triage.",
        "Values are the mean and standard deviation over the 5 test folds. No scan is shown here.",
        "",
        "| Method | " + " | ".join(label for _, label in METRICS) + " |",
        "|---|" + "---|" * len(METRICS),
    ]
    names = {"model": "3D U-Net", "rule": "Intensity rule"}
    loaded = {method: _load_results(derived, method) for method in METHODS}
    for method, folds in loaded.items():
        if not folds:
            continue
        cells = []
        for key, _ in METRICS:
            values = [fold["summary"][key] for fold in folds]
            cells.append(f"{mean(values):.2f} ± {pstdev(values):.2f}")
        lines.append(f"| {names[method]} ({len(folds)} folds) | " + " | ".join(cells) + " |")
    for method, folds in loaded.items():
        if not folds:
            continue
        results = _cases(folds)
        threshold = threshold_at(results, FP_LEVELS[1])
        lines += [
            "",
            f"## Failure analysis: {names[method]}",
            "",
            f"Clots found at the score threshold that allows {FP_LEVELS[1]} false positives per "
            f"scan (pooled over all folds, {sum(len(r.clot_ids) for r in results)} clots).",
            "",
            "| Group | Found | Clots | Sensitivity |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {name} | {found} | {total} | {found / total:.2f} |"
            for name, found, total in _subgroups(results, threshold)
            if total
        ]
    return "\n".join(lines) + "\n"


def operating_threshold(derived: Derived, case_id: str, fp_per_scan: float) -> float:
    """Score threshold for ``fp_per_scan`` false positives per scan, set without the scan's fold.

    It is read off the pooled model results of every fold except the one holding the scan.
    """
    own = read_folds(derived.folds)[case_id]
    others = [fold for fold in _load_results(derived, "model") if fold["fold"] != own]
    return threshold_at(_cases(others), fp_per_scan)
