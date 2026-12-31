"""Orchestration: split, embed, and the one-time test scoring (ADR 0004)."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ctpa_triage.eval.features import EMBEDDING_DIM, Encoder, embed_store, load_embeddings
from ctpa_triage.eval.layout import DESIGN_VERSION, EvalLayout
from ctpa_triage.eval.metrics import (
    TARGET_SENSITIVITY,
    Floats,
    Labels,
    bootstrap_metrics,
    breakdown,
    pooled_kernel,
    thickness_bin,
    threshold_at_sensitivity,
    top_kernels,
)
from ctpa_triage.eval.models import (
    fit_embedding_probe,
    fit_metadata_probe,
    metadata_frame,
    prior_scores,
)
from ctpa_triage.eval.split import EXCLUDED, build_split, read_split, write_split
from ctpa_triage.store.volume_store import StoreLayout

MODELS = ("B0", "B1", "B2")


class EvalError(Exception):
    """An evaluation step cannot run in the current state."""


def _manifest(layout: EvalLayout) -> pd.DataFrame:
    if not layout.manifest_path.is_file():
        raise EvalError("the ingestion manifest does not exist")
    return pd.read_parquet(layout.manifest_path)


def create_split(data_dir: Path) -> pd.DataFrame:
    """Build the split from the manifest and write it once."""
    layout = EvalLayout.at(data_dir)
    frame = build_split(_manifest(layout))
    write_split(frame, layout.split_path)
    return frame


def embed_all(
    data_dir: Path, encoder: Encoder, progress: Callable[[int, int], None] | None = None
) -> int:
    """Embed every split study that has no embedding yet and return the new count."""
    layout = EvalLayout.at(data_dir)
    split = read_split(layout.split_path)
    spacing = _manifest(layout).set_index("study_id")["output_z_spacing_mm"].astype(float).to_dict()
    ids = split.loc[split["split"] != EXCLUDED, "study_id"]
    studies = [(str(study_id), spacing[str(study_id)]) for study_id in ids]
    return embed_store(StoreLayout.at(data_dir), studies, encoder, layout.embeddings_path, progress)


def _table(layout: EvalLayout) -> tuple[pd.DataFrame, np.ndarray[Any, Any]]:
    split = read_split(layout.split_path)
    split = split[split["split"] != EXCLUDED]
    embeddings = load_embeddings(layout.embeddings_path)
    missing = set(split["study_id"]) - set(embeddings)
    if missing:
        raise EvalError(f"{len(missing)} split studies have no embedding; run `eval embed`")
    manifest = _manifest(layout).set_index("study_id")
    table = split.reset_index(drop=True)
    meta = manifest.loc[table["study_id"]].reset_index(drop=True)
    table = pd.concat([table, meta.drop(columns=["group"], errors="ignore")], axis=1)
    matrix = np.stack([embeddings[study_id] for study_id in table["study_id"]]).astype(np.float64)
    return table, matrix


def _interval_dict(metrics: dict[str, Any]) -> dict[str, dict[str, float]]:
    return {
        name: {"value": item.value, "low": item.low, "high": item.high}
        for name, item in metrics.items()
    }


def embedding_baseline(data_dir: Path) -> tuple[pd.DataFrame, dict[str, float]]:
    """Refit the B2 probe on the saved embeddings and return the test table and its scores.

    Same data, grid and rule as ``run_test``, so the scores are the ones already published;
    ADR 0006 needs them per study for a paired comparison.
    """
    layout = EvalLayout.at(data_dir)
    table, matrix = _table(layout)
    masks = {name: (table["split"] == name).to_numpy() for name in ("train", "val", "test")}
    labels = {
        name: table.loc[mask, "label"].to_numpy(dtype=np.int64) for name, mask in masks.items()
    }
    probe = fit_embedding_probe(
        matrix[masks["train"]], labels["train"], matrix[masks["val"]], labels["val"]
    )
    test = table[masks["test"]].reset_index(drop=True)
    scores = probe.score(matrix[masks["test"]])
    return test, {str(i): float(s) for i, s in zip(test["study_id"], scores, strict=True)}


def run_test(data_dir: Path) -> dict[str, Any]:
    """Tune on validation, score test once and write the aggregate result.

    Raises:
        EvalError: the result file exists (test is scored once) or inputs are missing.
    """
    layout = EvalLayout.at(data_dir)
    if layout.result_path.exists():
        raise EvalError("the test split was already scored; its result file exists")
    table, matrix = _table(layout)
    names = ("train", "val", "test")
    masks = {name: (table["split"] == name).to_numpy() for name in names}
    parts = {name: table[masks[name]].reset_index(drop=True) for name in names}
    labels: dict[str, Labels] = {
        name: part["label"].to_numpy(dtype=np.int64) for name, part in parts.items()
    }
    vectors = {name: matrix[masks[name]] for name in names}
    meta = {name: metadata_frame(part) for name, part in parts.items()}

    b1 = fit_metadata_probe(meta["train"], labels["train"], meta["val"], labels["val"])
    b2 = fit_embedding_probe(vectors["train"], labels["train"], vectors["val"], labels["val"])
    scores: dict[str, dict[str, Floats]] = {
        "B0": {name: prior_scores(labels["train"], len(labels[name])) for name in ("val", "test")},
        "B1": {"val": b1.score(meta["val"]), "test": b1.score(meta["test"])},
        "B2": {"val": b2.score(vectors["val"]), "test": b2.score(vectors["test"])},
    }
    test = parts["test"]
    kernels = top_kernels(parts["train"]["convolution_kernel"])
    groups = pd.DataFrame(
        {
            "mask_status": test["mask_status"].fillna("unknown"),
            "slice_thickness": test["slice_thickness_mm"].map(thickness_bin),
            "kernel": pooled_kernel(test["convolution_kernel"], kernels),
            "label": labels["test"],
        }
    )
    result: dict[str, Any] = {
        "design_version": DESIGN_VERSION,
        "studies": {name: len(part) for name, part in parts.items()},
        "positives": {name: int(labels[name].sum()) for name in parts},
        "tuning": {
            "B1": {"c": b1.c, "val_auroc": b1.val_auroc},
            "B2": {"c": b2.c, "val_auroc": b2.val_auroc},
        },
        "embedding_dim": 2 * EMBEDDING_DIM,
        "metrics": {},
        "breakdown": {},
    }
    for model in MODELS:
        result["metrics"][model] = _interval_dict(
            bootstrap_metrics(labels["test"], scores[model]["test"])
        )
    threshold = threshold_at_sensitivity(labels["val"], scores["B2"]["val"], TARGET_SENSITIVITY)
    scored = groups.assign(score=scores["B2"]["test"])
    for column in ("mask_status", "slice_thickness", "kernel"):
        table_rows = breakdown(scored, column, threshold)
        result["breakdown"][column] = json.loads(table_rows.to_json(orient="records"))
    result["threshold_source"] = "B2 score at 0.90 sensitivity on validation"
    layout.result_path.write_text(json.dumps(result, indent=2, allow_nan=True))
    return result
