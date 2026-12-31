"""Zero-shot triage test of the CAD-PE clot model on RSPECT studies (ADR 0006)."""

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from ctpa_triage.clot.data import model_grid
from ctpa_triage.clot.froc import CANDIDATE_THRESHOLD, find_candidates
from ctpa_triage.clot.train import TrainConfig, predict
from ctpa_triage.eval.layout import EvalLayout
from ctpa_triage.eval.metrics import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    TARGET_SENSITIVITY,
    Floats,
    Labels,
    specificity_at_sensitivity,
    thickness_bin,
    threshold_at_sensitivity,
)
from ctpa_triage.eval.run import EvalError, embedding_baseline
from ctpa_triage.eval.split import EXCLUDED, read_split
from ctpa_triage.preprocessing.spec import DEFAULT_SPEC
from ctpa_triage.store.volume_store import StoredVolume, StoreLayout, read_volume

METRICS = ("auroc", "auprc", "specificity_at_90_sensitivity")
_BASELINE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class StudyScore:
    """What the five fold models said about one study; kept under the data directory only."""

    study_id: str
    max_logits: list[float]
    alarms: list[int]
    seconds: float

    @property
    def score(self) -> float:
        """Study score: the highest candidate logit, averaged over the models."""
        return float(np.mean(self.max_logits))


def scores_path(layout: EvalLayout, split: str) -> Path:
    """The resumable per-study scores of one split."""
    return layout.root / f"joint-{split}-v3.jsonl"


def result_path(layout: EvalLayout) -> Path:
    """The one-time aggregate test result."""
    return layout.root / "joint-result-v3.json"


def study_input(stored: StoredVolume) -> NDArray[np.int16]:
    """Resample a stored spec v3 crop to the clot model's grid.

    Raises:
        EvalError: the stored HU range or spacing is not that of a spec v3 crop.
    """
    voxels = stored.voxels
    if voxels.min() < DEFAULT_SPEC.hu_min or voxels.max() > DEFAULT_SPEC.hu_max:
        raise EvalError("a stored study is outside the HU range of the preprocessing spec")
    spacing = tuple(
        float(stored.attributes[f"output_{axis}_spacing_mm"]) for axis in ("z", "row", "column")
    )
    if min(spacing) <= 0:
        raise EvalError("a stored study has a non-positive spacing")
    image, _ = model_grid(voxels, (spacing[0], spacing[1], spacing[2]))
    return image


def score_image(
    image: NDArray[np.int16],
    models: Sequence[torch.nn.Module],
    thresholds: Sequence[float],
    device: torch.device,
    config: TrainConfig,
) -> tuple[list[float], list[int]]:
    """Highest candidate logit and alarms at the CAD-PE threshold, one entry per model."""
    maxima: list[float] = []
    alarms: list[int] = []
    for model, threshold in zip(models, thresholds, strict=True):
        logits = predict(model, image, device, config.patch, config.overlap)
        candidates = find_candidates(logits.astype(np.float16).astype(np.float32))
        maxima.append(
            float(candidates.scores.max()) if len(candidates.scores) else CANDIDATE_THRESHOLD
        )
        alarms.append(int((candidates.scores >= threshold).sum()))
    return maxima, alarms


def read_scores(path: Path) -> dict[str, StudyScore]:
    """Read saved scores, or nothing when the file does not exist."""
    if not path.is_file():
        return {}
    rows = [StudyScore(**json.loads(line)) for line in path.read_text().splitlines() if line]
    return {row.study_id: row for row in rows}


def split_ids(layout: EvalLayout, split: str) -> list[str]:
    """Study ids of one split, sorted."""
    frame = read_split(layout.split_path)
    return sorted(str(i) for i in frame.loc[frame["split"] == split, "study_id"])


def score_split(
    data_dir: Path,
    split: str,
    models: Sequence[torch.nn.Module],
    thresholds: Sequence[float],
    device: torch.device,
    config: TrainConfig,
    limit: int | None = None,
    log: Callable[[str], None] = lambda _line: None,
) -> int:
    """Score the studies of ``split`` not yet scored (at most ``limit``); return how many ran.

    Every study is appended to the file as soon as it is done, so a stopped run resumes.

    Raises:
        EvalError: ``split`` is excluded or the test result is already written.
    """
    if split == EXCLUDED:
        raise EvalError("excluded studies are never scored")
    layout = EvalLayout.at(data_dir)
    if split == "test" and result_path(layout).exists():
        raise EvalError("the test split was already scored; its result file exists")
    path = scores_path(layout, split)
    done = read_scores(path)
    todo = [i for i in split_ids(layout, split) if i not in done][:limit]
    path.parent.mkdir(parents=True, exist_ok=True)
    studies = StoreLayout.at(data_dir).studies_dir
    for index, study_id in enumerate(todo, start=1):
        began = time.monotonic()
        image = study_input(read_volume(studies / study_id))
        maxima, alarms = score_image(image, models, thresholds, device, config)
        row = StudyScore(study_id, maxima, alarms, time.monotonic() - began)
        with path.open("a") as handle:
            handle.write(json.dumps(asdict(row)) + "\n")
        log(f"{index} of {len(todo)} studies, {row.seconds:.1f} s")
    return len(todo)


def _point(labels: Labels, scores: Floats) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "specificity_at_90_sensitivity": specificity_at_sensitivity(
            labels, scores, TARGET_SENSITIVITY
        ),
    }


def bootstrap(
    labels: Labels, scores: Floats, baseline: Floats, resamples: int = BOOTSTRAP_RESAMPLES
) -> dict[str, dict[str, float]]:
    """Point values and 95% intervals, plus the paired AUROC difference to ``baseline``."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws: list[dict[str, float]] = []
    while len(draws) < resamples:
        index = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[index])) < 2:
            continue
        draw = _point(labels[index], scores[index])
        draw["auroc_minus_baseline"] = (
            draw["auroc"] - _point(labels[index], baseline[index])["auroc"]
        )
        draws.append(draw)
    estimate = _point(labels, scores)
    estimate["auroc_minus_baseline"] = estimate["auroc"] - _point(labels, baseline)["auroc"]
    result = {}
    for name in (*METRICS, "auroc_minus_baseline"):
        low, high = np.percentile([draw[name] for draw in draws], [2.5, 97.5])
        result[name] = {"value": estimate[name], "low": float(low), "high": float(high)}
    return result


def evaluate(data_dir: Path) -> dict[str, Any]:
    """Turn the test scores into the aggregate result and write it once.

    Raises:
        EvalError: not every test study is scored, the result exists, or the baseline cannot
            be reproduced.
    """
    from sklearn.metrics import roc_auc_score

    layout = EvalLayout.at(data_dir)
    if result_path(layout).exists():
        raise EvalError("the test split was already scored; its result file exists")
    ids = split_ids(layout, "test")
    saved = read_scores(scores_path(layout, "test"))
    missing = [i for i in ids if i not in saved]
    if missing:
        raise EvalError(f"{len(missing)} test studies are not scored yet")
    table, baseline = embedding_baseline(data_dir)
    published = json.loads(layout.result_path.read_text())["metrics"]["B2"]["auroc"]["value"]
    labels = table["label"].to_numpy(dtype=np.int64)
    base = np.array([baseline[i] for i in table["study_id"]])
    if abs(float(roc_auc_score(labels, base)) - published) > _BASELINE_TOLERANCE:
        raise EvalError("the baseline scores do not reproduce the published AUROC")
    rows = [saved[str(i)] for i in table["study_id"]]
    scores = np.array([row.score for row in rows])
    threshold = threshold_at_sensitivity(labels, scores, TARGET_SENSITIVITY)
    negatives = labels == 0
    groups: dict[str, Any] = {}
    for group in ("critical", "positive_non_critical"):
        member = (table["group"] == group).to_numpy()
        both = member | negatives
        groups[group] = {
            "studies": int(member.sum()),
            "found": int((scores[member] >= threshold).sum()),
            "auroc": float(roc_auc_score(labels[both], scores[both])) if member.any() else None,
        }
    bins = table["slice_thickness_mm"].map(thickness_bin)
    thickness: dict[str, Any] = {}
    for name in sorted(bins.unique()):
        member = (bins == name).to_numpy()
        mixed = len(np.unique(labels[member])) == 2
        thickness[str(name)] = {
            "studies": int(member.sum()),
            "positives": int(labels[member].sum()),
            "auroc": float(roc_auc_score(labels[member], scores[member])) if mixed else None,
        }
    result: dict[str, Any] = {
        "studies": len(table),
        "positives": int(labels.sum()),
        "negatives": int(negatives.sum()),
        "metrics": bootstrap(labels, scores, base),
        "baseline_auroc": published,
        "alarms_per_negative_scan": float(
            np.mean([np.mean(row.alarms) for row, neg in zip(rows, negatives, strict=True) if neg])
        ),
        "groups": groups,
        "slice_thickness": thickness,
        "median_seconds": float(np.median([row.seconds for row in rows])),
    }
    result_path(layout).write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def render(result: dict[str, Any]) -> str:
    """The aggregate result as markdown; no study id and no per-study score."""
    metrics = result["metrics"]

    def interval(name: str) -> str:
        item = metrics[name]
        return f"{item['value']:.2f} (95% CI {item['low']:.2f} to {item['high']:.2f})"

    difference = metrics["auroc_minus_baseline"]
    lines = [
        "# Results: the clot model as triage on RSPECT (zero-shot)",
        "",
        "Protocol: `docs/decisions/0006-joining-experiment.md`, written before any score. The clot "
        "model learned from 91 CAD-PE scans; nothing was trained or tuned on RSPECT. A study's "
        "score is its highest candidate logit, averaged over the five fold models. "
        f"{result['studies']} test studies, {result['positives']} with PE. The test split had "
        "been scored once before, for the embedding baseline.",
        "",
        "| Metric | Clot model |",
        "|---|---|",
        f"| AUROC | {interval('auroc')} |",
        f"| AUPRC | {interval('auprc')} |",
        f"| Specificity at 0.90 sensitivity | {interval('specificity_at_90_sensitivity')} |",
        "",
        f"Baseline (frozen embeddings) AUROC {result['baseline_auroc']:.2f}. Paired difference, "
        f"clot model minus baseline: {difference['value']:+.2f} "
        f"(95% CI {difference['low']:+.2f} to {difference['high']:+.2f}).",
        "",
        f"False alarms per PE-negative study at the CAD-PE operating threshold: "
        f"{result['alarms_per_negative_scan']:.2f}.",
        "",
        "| Positive group | Studies | Found at 0.90 sensitivity | AUROC vs negatives |",
        "|---|---|---|---|",
    ]
    for name, group in result["groups"].items():
        auroc = "n/a" if group["auroc"] is None else f"{group['auroc']:.2f}"
        lines.append(
            f"| {name.replace('_', ' ')} | {group['studies']} | {group['found']} | {auroc} |"
        )
    lines += ["", "| Slice thickness | Studies | With PE | AUROC |", "|---|---|---|---|"]
    for name, item in result["slice_thickness"].items():
        auroc = "n/a" if item["auroc"] is None else f"{item['auroc']:.2f}"
        lines.append(f"| {name} | {item['studies']} | {item['positives']} | {auroc} |")
    lines += [
        "",
        "The threshold for 0.90 sensitivity is read from the test ROC curve and describes it; "
        "it was not chosen for use. Research only: no clinician reviewed any of this.",
        "",
    ]
    return "\n".join(lines)
