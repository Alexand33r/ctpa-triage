"""Build the self-contained static demo page (``docs/demo/index.html``)."""

from dataclasses import dataclass
from html import escape

from ctpa_triage.demo.content import (
    ATTRIBUTION,
    BASELINE_AUROC,
    MASK_STATUS,
    RUN_OUTCOME,
    STAGES,
    TEST_STUDIES,
)

STYLE = """
body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;
color:#1b1f24;line-height:1.5}
h1{margin-bottom:.2rem}h2{margin-top:2.5rem;border-bottom:1px solid #d0d7de;padding-bottom:.3rem}
.lead{color:#57606a}.note{background:#f6f8fa;border-left:4px solid #0969da;padding:.6rem 1rem}
.stages{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1rem}
figure{margin:0}figure img{width:100%;border-radius:4px;background:#000}
figcaption{font-size:.9rem}figcaption b{display:block}
svg text{font-family:system-ui,sans-serif;font-size:13px;fill:#1b1f24}
footer{margin-top:3rem;font-size:.85rem;color:#57606a}
"""

ORDER_NOTE = (
    "Each row is one study. The images are real CT slices run through the same preprocessing "
    "code that prepares the research data."
)


@dataclass(frozen=True)
class StudyEntry:
    """One rendered study: its id, mask status and slice facts."""

    study_id: str
    status: str
    slice_index: int
    slices: int
    stored_slices: int


def _bars(rows: tuple[tuple[str, int], ...], title: str) -> str:
    peak = max(value for _, value in rows)
    height = 28 * len(rows) + 8
    parts = [f'<svg role="img" aria-label="{escape(title)}" width="640" height="{height}">']
    for index, (label, value) in enumerate(rows):
        y = 4 + index * 28
        width = max(2.0, 330 * value / peak)
        parts.append(
            f'<text x="0" y="{y + 16}">{escape(label)}</text>'
            f'<rect x="170" y="{y}" width="{width:.0f}" height="20" fill="#0969da"/>'
            f'<text x="{170 + width + 6:.0f}" y="{y + 16}">{value:,}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _intervals() -> str:
    low_axis, high_axis, left, span = 0.4, 0.8, 300.0, 300.0

    def position(value: float) -> float:
        return left + (value - low_axis) / (high_axis - low_axis) * span

    parts = ['<svg role="img" aria-label="Test AUROC with 95% intervals" width="640" height="150">']
    for tick in (0.4, 0.5, 0.6, 0.7, 0.8):
        x = position(tick)
        parts.append(
            f'<line x1="{x:.0f}" y1="8" x2="{x:.0f}" y2="104" stroke="#d0d7de"/>'
            f'<text x="{x - 10:.0f}" y="124">{tick:.1f}</text>'
        )
    for index, (label, value, low, high) in enumerate(BASELINE_AUROC):
        y = 24 + index * 32
        parts.append(
            f'<text x="0" y="{y + 4}">{escape(label)}</text>'
            f'<line x1="{position(low):.0f}" y1="{y}" x2="{position(high):.0f}" y2="{y}" '
            f'stroke="#0969da" stroke-width="3"/>'
            f'<circle cx="{position(value):.0f}" cy="{y}" r="6" fill="#0969da"/>'
            f'<text x="{position(high) + 10:.0f}" y="{y + 4}">'
            f"{value:.2f} ({low:.2f} to {high:.2f})</text>"
        )
    parts.append('<text x="300" y="144">AUROC</text></svg>')
    return "".join(parts)


def _diagram() -> str:
    boxes = ("Archive", "Preprocess", "Store", "Frozen encoder", "Linear probe")
    parts = ['<svg role="img" aria-label="Pipeline overview" width="900" height="70">']
    for index, name in enumerate(boxes):
        x = index * 180
        parts.append(
            f'<rect x="{x}" y="10" width="140" height="44" rx="6" fill="#f6f8fa" stroke="#57606a"/>'
            f'<text x="{x + 70}" y="37" text-anchor="middle">{escape(name)}</text>'
        )
        if index < len(boxes) - 1:
            parts.append(f'<path d="M{x + 144} 32h32" stroke="#57606a" marker-end="url(#a)"/>')
    parts.append(
        '<defs><marker id="a" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">'
        '<path d="M0 0L6 3L0 6z" fill="#57606a"/></marker></defs></svg>'
    )
    return "".join(parts)


def _study(entry: StudyEntry) -> str:
    figures = "".join(
        f'<figure><img loading="lazy" src="img/{escape(entry.study_id)}/{key}.png" '
        f'alt="{escape(title)} of CAD-PE case {escape(entry.study_id)}">'
        f"<figcaption><b>{escape(title)}</b>{escape(caption)}</figcaption></figure>"
        for key, title, caption in STAGES
    )
    return (
        f"<h3>CAD-PE case {escape(entry.study_id)}</h3>"
        f"<p>Slice {entry.slice_index} of {entry.slices}. The lungs spanned "
        f"{entry.stored_slices} slices; mask status: <code>{escape(entry.status)}</code>.</p>"
        f'<div class="stages">{figures}</div>'
    )


def build_page(studies: list[StudyEntry]) -> str:
    """Return the page: pipeline stages for each study, the diagram, aggregates and attribution."""
    body = "".join(_study(entry) for entry in studies)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CTPA Triage: preprocessing pipeline demo</title><style>{STYLE}</style></head>
<body>
<h1>CTPA Triage pipeline demo</h1>
<p class="lead">How a CT scan of the chest becomes a clean model input, step by step.</p>
<p class="note">Research use only. Not a medical device. {escape(ORDER_NOTE)} No images or
predictions from the RSPECT research data are shown, because its license forbids it.</p>
<h2>Pipeline</h2>{_diagram()}
<h2>From scan to model input</h2>{body}
<h2>Results on the RSPECT research data (aggregates only)</h2>
<h3>Full ingestion run</h3>{_bars(RUN_OUTCOME, "Studies stored and quarantined")}
<h3>Lung mask status of the stored studies</h3>{_bars(MASK_STATUS, "Lung mask status counts")}
<h3>Baseline: any PE or not, {TEST_STUDIES:,} test studies</h3>{_intervals()}
<p>The model is a modest first baseline, not a clinical tool. Details are in the
<a href="https://github.com/Alexand33r/ctpa-triage/blob/main/docs/results.md">results</a>.</p>
<footer>{escape(ATTRIBUTION)}</footer>
</body></html>
"""
