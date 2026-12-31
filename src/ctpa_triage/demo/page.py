"""Build the self-contained static demo page (``docs/demo/index.html``)."""

import json
import math
from dataclasses import dataclass
from html import escape

from ctpa_triage.clot.headline import Headline
from ctpa_triage.demo.charts import (
    chart_key,
    dot_grid,
    froc_chart,
    headline_text,
    outcome_key,
    size_strip,
)
from ctpa_triage.demo.content import (
    ATTRIBUTION,
    BASELINE_AUROC,
    BRANCHES,
    HOW_BUILT,
    LIMIT_AFTER_JOINT,
    LIMITS,
    MASK_STATUS,
    REPO,
    RUN_OUTCOME,
    STAGES,
    TEST_STUDIES,
)
from ctpa_triage.demo.joint import JointSummary
from ctpa_triage.demo.viewer import STYLE as VIEWER_STYLE
from ctpa_triage.demo.viewer import colour_variables, script, viewer_section

STYLE = """
*{box-sizing:border-box}
body{font-family:system-ui,sans-serif;max-width:1180px;margin:0 auto;padding:.8rem;
color:#1b1f24;line-height:1.5}
h1{margin:.3rem 0 .2rem;font-size:1.6rem}h2{margin-top:2.2rem;border-bottom:1px solid #d0d7de;
padding-bottom:.3rem}
a{color:#0b4fa8}
.lead{color:#3d444d;font-size:1.05rem;margin:.2rem 0}
.note{background:#f6f8fa;border-left:4px solid #0b4fa8;padding:.4rem .8rem;margin:.4rem 0;
font-size:.92rem}
.big{font-size:1.35rem;font-weight:600;margin:.5rem 0}
.card{border:1px solid #d0d7de;border-radius:8px;padding:.8rem 1rem;margin:1rem 0}
.card h3{margin:.1rem 0 .3rem}
.card h3{font-size:1.05rem}
.scroll{overflow-x:auto}.scroll .chart{min-width:560px}
.chart{width:100%;height:auto;background:#0d1117;border-radius:6px;display:block}
.chart text{fill:#e6edf3;font:14px system-ui,sans-serif}.chart .sub{fill:#c3ccd6;font-size:13px}
.chart .lab{font-weight:600}.chart .grid{stroke:#3a424d;stroke-width:1}
.chart .cut{stroke:#c3ccd6;stroke-width:1;stroke-dasharray:4 3}
.chart .band{fill:#9fb3c8;fill-opacity:.35}
.chart .mean{fill:none;stroke:#e6edf3;stroke-width:2.2}
.key{width:100%;max-width:400px;min-width:340px;height:24px;margin:.4rem 0;display:block}
.key text{fill:#1b1f24;
font:13px system-ui,sans-serif}
.bad{border-color:#9a3412;background:#fff7ed}
.flow{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center;margin:.5rem 0}
.flow .arrow{color:#57606a}
.branch{margin:.7rem 0 .2rem;font-weight:600}
.how button{background:#fff}
.how .panel{border:1px solid #d0d7de;border-radius:8px;padding:.6rem 1rem;margin:.6rem 0}
.how .panel[hidden]{display:none}
.tag{display:inline-block;background:#e8eef7;border-radius:999px;padding:.05rem .6rem;
font-size:.85rem;margin-right:.3rem}
.slider{width:100%}.slider-img{width:100%;max-width:520px;border-radius:4px;background:#000}
figure{margin:0}figcaption{font-size:.95rem}
footer{margin-top:3rem;font-size:.85rem;color:#4b535c}
.row{display:grid;grid-template-columns:minmax(0,12rem) 1fr;gap:.5rem;align-items:center;
margin:.35rem 0}
.track{position:relative;height:1.3rem;background:#f6f8fa;border-radius:3px}
.fill{position:absolute;left:0;top:0;bottom:0;background:#0b4fa8;border-radius:3px}
.value{position:absolute;left:.4rem;top:0;line-height:1.3rem;font-size:.85rem;color:#fff;
font-weight:600;white-space:nowrap}
.value.out{color:#1b1f24}
.span{position:absolute;top:.55rem;height:3px;background:#0b4fa8}
.dot{position:absolute;top:.3rem;width:.7rem;height:.7rem;margin-left:-.35rem;
border-radius:50%;background:#0b4fa8}
@media(max-width:560px){.row{grid-template-columns:1fr}h1{font-size:1.2rem}
.lead{font-size:.9rem}.note{font-size:.8rem;padding:.2rem .6rem}.big{font-size:1.15rem}
body{padding:.5rem}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important}}
"""

ORDER_NOTE = (
    "The images are real CT slices run through the same preprocessing code that prepares the "
    "research data."
)


def plural(count: int, noun: str) -> str:
    """Return ``count`` with ``noun`` in the right number: ``1 region``, ``2 regions``."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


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
    parts = [f'<div role="img" aria-label="{escape(title)}">']
    for label, value in rows:
        share = max(1.0, 100 * value / peak)
        outside = share < 18
        parts.append(
            f'<div class="row"><span>{escape(label)}</span><div class="track">'
            f'<div class="fill" style="width:{share:.1f}%"></div>'
            f'<span class="value{" out" if outside else ""}" '
            f'style="{f"left:calc({share:.1f}% + .4rem)" if outside else ""}">'
            f"{value:,}</span></div></div>"
        )
    parts.append("</div>")
    return "".join(parts)


def _intervals(joint: JointSummary | None) -> str:
    rows = list(BASELINE_AUROC)
    if joint is not None:
        rows.append(("Clot model, trained on CAD-PE only", joint.auroc, joint.low, joint.high))
    low_axis = min(0.4, math.floor(min(row[2] for row in rows) * 10) / 10)
    high_axis = max(0.8, math.ceil(max(row[3] for row in rows) * 10) / 10)

    def position(value: float) -> float:
        return 100 * (value - low_axis) / (high_axis - low_axis)

    parts = ['<div role="img" aria-label="Test AUROC with 95% intervals">']
    for label, value, low, high in rows:
        parts.append(
            f'<div class="row"><span>{escape(label)}<br>'
            f"<small>{value:.2f} ({low:.2f} to {high:.2f})</small></span>"
            f'<div class="track"><div class="span" style="left:{position(low):.1f}%;'
            f'width:{max(position(high) - position(low), 0.5):.1f}%"></div>'
            f'<div class="dot" style="left:{position(value):.1f}%"></div></div></div>'
        )
    parts.append(
        f"<small>AUROC axis from {low_axis:.1f} to {high_axis:.1f}. 0.5 is chance.</small>"
    )
    parts.append("</div>")
    return "".join(parts)


VIEWER_NOTE = "Pick a clot in the list to fly to it. Research use only."

PAGE_SCRIPT = """
(function(){
var buttons=document.querySelectorAll('.how [data-stage]');
function open(key){buttons.forEach(function(b){
  var on=b.dataset.stage===key;b.setAttribute('aria-expanded',String(on));
  document.getElementById('panel-'+b.dataset.stage).hidden=!on;});}
buttons.forEach(function(b){b.addEventListener('click',function(){open(b.dataset.stage);});});
if(buttons.length){open(buttons[0].dataset.stage);}
var slider=document.getElementById('step-slider');
if(slider){
  var img=document.getElementById('step-img'),cap=document.getElementById('step-cap');
  var steps=JSON.parse(document.getElementById('step-data').textContent);
  slider.hidden=false;
  function show(){var s=steps[slider.value];img.src=s.src;img.alt=s.alt;cap.textContent=s.caption;}
  slider.addEventListener('input',show);show();}
})();
"""


def _flow() -> str:
    arrow = '<span class="arrow" aria-hidden="true">&rarr;</span>'
    titles = {key: title for key, title, *_ in HOW_BUILT}
    rows = []
    for branch, keys in BRANCHES:
        buttons = arrow.join(
            f'<button type="button" data-stage="{key}" aria-expanded="false" '
            f'aria-controls="panel-{key}">{escape(titles[key])}</button>'
            for key in keys
        )
        rows.append(
            f'<p class="branch">{escape(branch)}</p>'
            f'<div class="flow" role="group" aria-label="{escape(branch)}">{buttons}</div>'
        )
    return "".join(rows)


def _panels() -> str:
    return "".join(
        f'<div class="panel" id="panel-{key}"><p><span class="tag">{escape(field)}</span>'
        f'<span class="tag">{escape(data)}</span></p><p>{escape(body)}</p>'
        f"<p><b>{escape(decision)}</b></p>"
        f'<p><a href="{REPO}{path}">{escape(label)}</a></p></div>'
        for key, _title, field, data, body, decision, label, path in HOW_BUILT
    )


def _slider(entry: StudyEntry) -> str:
    steps = [
        {
            "src": f"img/{entry.study_id}/{key}.png",
            "alt": f"{title} of CAD-PE case {entry.study_id}",
            "caption": f"{title}. {caption}",
        }
        for key, title, caption in STAGES
    ]
    final = len(STAGES) - 2
    first = steps[final]
    data = json.dumps(steps).replace("<", "\\u003c")
    return (
        f"<h3>One scan, step by step: CAD-PE case {escape(entry.study_id)}</h3>"
        f"<p>{escape(ORDER_NOTE)} Slice {entry.slice_index} of {entry.slices}; the lungs spanned "
        f"{entry.stored_slices} slices; mask status: <code>{escape(entry.status)}</code>.</p>"
        f'<figure><img id="step-img" class="slider-img" src="{escape(first["src"])}" '
        f'alt="{escape(first["alt"])}"><figcaption id="step-cap">{escape(first["caption"])}'
        f"</figcaption></figure>"
        f'<input id="step-slider" class="slider" type="range" min="0" max="{len(steps) - 1}" '
        f'value="{final}" aria-label="Preprocessing step of the example scan" hidden>'
        f'<script type="application/json" id="step-data">{data}</script>'
    )


def _results(head: Headline, strict: int | None) -> str:
    text = headline_text(head)
    total = len(head.clots)
    return (
        '<h2 id="how-sure">How sure can we be?</h2>'
        f'<p class="big">{escape(text["lead"])}</p>'
        f"{_rules(head, strict)}"
        f"<p>{escape(text['large'])} {escape(text['small'])} These are whole counts of the "
        f"{total} clots marked in CAD-PE, over {head.scans} scans. Each model was judged on "
        "scans it never saw. The false alarm rate is the one actually observed at the setting "
        "used here; the model's threshold was set on its own validation scans, never on the "
        "scans it is judged on.</p>"
        f'<p class="hint">Key to the dots and markers:</p>{chart_key()}'
        f'<div class="card"><h3>{escape(text["dots"])}</h3>'
        f'<div class="scroll">{dot_grid(head)}</div></div>'
        f'<div class="card"><h3>{escape(text["size"])}</h3>'
        f'<div class="scroll">{size_strip(head)}</div></div>'
        f'<div class="card"><h3>{escape(text["froc"])}</h3>'
        f'<div class="scroll">{froc_chart(head)}</div>'
        '<p class="hint">The curve is a different thing from the setting: the line is the mean '
        "over the 5 folds, the band is the spread between the best and worst fold.</p></div>"
        f'<ul class="legend">{outcome_key()}</ul>'
    )


def _rules(head: Headline, strict: int | None) -> str:
    if strict is None:
        return ""
    total = len(head.clots)
    return (
        f"<p><b>Two ways of counting a hit:</b> {head.found} of {total} when the model touches "
        f"the clot at all, {strict} of {total} when one region the model marks must cover at "
        "least a tenth of the clot.</p>"
    )


def _joint(joint: JointSummary | None) -> str:
    if joint is None:
        return ""
    text = (
        f"The clot model, trained on CAD-PE only, was then tried on the same {joint.studies:,} "
        f"studies, {joint.positives:,} of them with a pulmonary embolism. {joint.score_text} "
        f"{joint.verdict} {joint.comparison} {joint.alarm_text}"
    )
    return f"<p><b>Do the two halves meet?</b> {escape(text)}</p>"


def _rspect(joint: JointSummary | None) -> str:
    return (
        '<h2 id="is-there">Is there a clot?</h2>'
        '<div class="card"><h3>Triage on the RSPECT research data</h3>'
        "<p>A different dataset and a different question: does a scan show any pulmonary "
        f"embolism at all? On {TEST_STUDIES:,} test studies a frozen image encoder with a linear "
        "probe reaches an AUROC of 0.65 (0.62 to 0.68), where 0.5 is chance. This is a modest "
        "first baseline, not a clinical tool. Aggregates only; no RSPECT image or prediction is "
        "shown.</p>" + _joint(joint) + _intervals(joint) + "</div>"
    )


def _limits(joint: JointSummary | None) -> str:
    limits = LIMITS if joint is None else (*LIMITS[:-1], LIMIT_AFTER_JOINT)
    items = "".join(f"<li>{escape(item)}</li>" for item in limits)
    return f'<div class="card bad"><h2>What it cannot do</h2><ul>{items}</ul></div>'


def build_page(
    studies: list[StudyEntry],
    findings: list[dict[str, object]] | None = None,
    head: Headline | None = None,
    strict: int | None = None,
    joint: JointSummary | None = None,
) -> str:
    """Return the page: viewer, results, how it was built, limits and the engineer details."""
    viewer = viewer_section(findings, VIEWER_NOTE) if findings else ""
    extra = (
        f'<script src="niivue.umd.js"></script><script>{script(VIEWER_NOTE)}</script>'
        if findings
        else ""
    )
    results = _results(head, strict) if head else ""
    slider = _slider(studies[0]) if studies else ""
    where = '<h2 id="where">Where is it?</h2>' if viewer else ""
    built = (
        '<section class="how"><h2>How it was built</h2>'
        "<p>Two datasets, one preprocessing, and one test where they meet. Each stage is real "
        "code in this repository. Pick one to see what it does and why.</p>"
        f"{_flow()}{_panels()}</section>"
    )
    engineers = (
        "<details><summary><b>For engineers</b>: preprocessing steps, run aggregates, split, "
        "metrics and decisions</summary>"
        f"{slider}"
        "<h3>RSPECT full ingestion run</h3>"
        f"{_bars(RUN_OUTCOME, 'Studies stored and quarantined')}"
        "<h3>Lung mask status of the stored RSPECT studies</h3>"
        f"{_bars(MASK_STATUS, 'Lung mask status counts')}"
        "<p>Split: 5-fold cross-validation at scan level (one scan per patient), seed 42. "
        "Metrics: per-clot sensitivity at set false alarm rates (FROC), as in the CAD-PE "
        "challenge. Decisions: "
        f'<a href="{REPO}docs/decisions/0004-embedding-baseline.md">ADR 0004</a>, '
        f'<a href="{REPO}docs/decisions/0005-clot-localization.md">ADR 0005</a>; '
        f'<a href="{REPO}docs/clot-results.md">results</a>, '
        f'<a href="{REPO}docs/results.md">triage results</a>, '
        f'<a href="{REPO}docs/model-card.md">model card</a>.</p></details>'
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>Is there a clot? Where is it? How sure can we be?</title>
<style>{colour_variables()}{STYLE}{VIEWER_STYLE}</style>
</head>
<body>
<h1>Is there a clot? Where is it? How sure can we be?</h1>
<p class="lead">A pulmonary embolism is a blood clot in the lungs. Spin three CT scans the model
never saw in training and compare its answer with the doctor's marks.</p>
<p class="note">Research use only. Not a medical device. No RSPECT image or prediction is shown
(its license forbids it).</p>
{where}{viewer}
{results}
{_rspect(joint) if head else ""}
{built}
{_limits(joint)}
{engineers}
<footer>{escape(ATTRIBUTION)} 3D viewer: niivue (BSD-2-Clause).
Vessel tree: TotalSegmentator lung_vessels (Apache-2.0; Wasserthal et al., Radiology: AI 2023;
Dataset117 weights from the project's GitHub release).
</footer><script>{PAGE_SCRIPT}</script>{extra}
</body></html>
"""
