"""Render the aggregate test result as the markdown of ``docs/results.md`` (ADR 0004)."""

import math
from typing import Any

from ctpa_triage.eval.metrics import METRIC_NAMES

LABELS = {
    "auroc": "AUROC",
    "auprc": "AUPRC",
    "specificity_at_90_sensitivity": "Specificity at 0.90 sensitivity",
    "brier": "Brier",
}
MODEL_NAMES = {
    "B0": "B0 prevalence prior",
    "B1": "B1 metadata only",
    "B2": "B2 embeddings, logistic regression",
}
BREAKDOWN_TITLES = {
    "mask_status": "Mask status",
    "slice_thickness": "Slice thickness",
    "kernel": "Convolution kernel",
}


def _number(value: float | None) -> str:
    return "n/a" if value is None or math.isnan(value) else f"{value:.2f}"


def render_results(result: dict[str, Any]) -> str:
    """Return the markdown for ``result``: aggregates only, no study ids."""
    studies, positives = result["studies"], result["positives"]
    lines = [
        "# Results: frozen-embedding baseline",
        "",
        "Design: `docs/decisions/0004-embedding-baseline.md`. Aggregates only; no images,",
        "embeddings, per-study scores or study ids are published.",
        "",
        "## Split",
        "",
        "| Split | Studies | PE-positive |",
        "|---|---|---|",
    ]
    lines += [f"| {name} | {studies[name]} | {positives[name]} |" for name in studies]
    lines += [
        "",
        "## Test metrics",
        "",
        "Point estimate with a 95% bootstrap interval over test studies.",
        "",
        "| Model | " + " | ".join(LABELS[name] for name in METRIC_NAMES) + " |",
        "|---|" + "---|" * len(METRIC_NAMES),
    ]
    for model, metrics in result["metrics"].items():
        cells = [
            f"{item['value']:.2f} ({item['low']:.2f} to {item['high']:.2f})"
            for item in (metrics[name] for name in METRIC_NAMES)
        ]
        lines.append(f"| {MODEL_NAMES[model]} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Failure breakdown (B2)",
        "",
        f"Threshold: {result['threshold_source']}.",
    ]
    for column, rows in result["breakdown"].items():
        lines += [
            "",
            f"### {BREAKDOWN_TITLES[column]}",
            "",
            "| Subgroup | Studies | Positives | Sensitivity | Specificity | AUROC |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {row['subgroup']} | {row['studies']} | {row['positives']} | "
            f"{_number(row['sensitivity'])} | {_number(row['specificity'])} | "
            f"{_number(row['auroc'])} |"
            for row in rows
        ]
    return "\n".join(lines) + "\n"
