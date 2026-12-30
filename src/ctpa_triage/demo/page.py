"""Build the self-contained static demo page (``docs/demo/index.html``)."""

from dataclasses import dataclass
from html import escape

from ctpa_triage.demo.content import (
    ATTRIBUTION,
    BASELINE_AUROC,
    CLOT_GROUPS,
    LOCALIZATION,
    LOCALIZATION_RULE,
    MASK_STATUS,
    RUN_OUTCOME,
    STAGES,
    TEST_STUDIES,
)

STYLE = """
*{box-sizing:border-box}
body{font-family:system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:1rem;
color:#1b1f24;line-height:1.5}
h1{margin:.5rem 0 .2rem;font-size:1.8rem}h2{margin-top:2.5rem;border-bottom:1px solid #d0d7de;
padding-bottom:.3rem}
.lead{color:#57606a;font-size:1.1rem}
.note{background:#f6f8fa;border-left:4px solid #0969da;padding:.6rem 1rem}
.stages{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1rem}
figure{margin:0}figure img{width:100%;border-radius:4px;background:#000}
figcaption{font-size:.9rem}figcaption b{display:block}
footer{margin-top:3rem;font-size:.85rem;color:#57606a}
.row{display:grid;grid-template-columns:minmax(0,12rem) 1fr;gap:.5rem;align-items:center;
margin:.35rem 0}
.track{position:relative;height:1.3rem;background:#f6f8fa;border-radius:3px}
.fill{position:absolute;left:0;top:0;bottom:0;background:#0969da;border-radius:3px}
.fill.alt{background:#8c959f}
.value{position:absolute;left:.4rem;top:0;line-height:1.3rem;font-size:.85rem;color:#fff;
font-weight:600;white-space:nowrap}
.value.out{color:#1b1f24}
.span{position:absolute;top:.55rem;height:3px;background:#0969da}
.dot{position:absolute;top:.3rem;width:.7rem;height:.7rem;margin-left:-.35rem;
border-radius:50%;background:#0969da}
.flow{display:flex;flex-wrap:wrap;gap:.5rem;align-items:center}
.flow span.box{background:#f6f8fa;border:1px solid #57606a;border-radius:6px;padding:.4rem .8rem}
.flow span.arrow{color:#57606a}
@media(max-width:560px){.row{grid-template-columns:1fr}h1{font-size:1.45rem}}
"""

ORDER_NOTE = (
    "The images are real CT slices run through the same preprocessing code that prepares the "
    "research data."
)

DIAGRAM_STEPS = ("Archive", "Preprocess", "Store", "Frozen encoder", "Linear probe")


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


def _fractions(rows: tuple[tuple[str, float], ...], title: str) -> str:
    parts = [f'<div role="img" aria-label="{escape(title)}">']
    for label, value in rows:
        share = max(0.5, 100 * value)
        outside = share < 18
        parts.append(
            f'<div class="row"><span>{escape(label)}</span><div class="track">'
            f'<div class="fill" style="width:{share:.1f}%"></div>'
            f'<span class="value{" out" if outside else ""}" '
            f'style="{f"left:calc({share:.1f}% + .4rem)" if outside else ""}">'
            f"{value:.2f}</span></div></div>"
        )
    parts.append("</div>")
    return "".join(parts)


def _intervals() -> str:
    low_axis, high_axis = 0.4, 0.8

    def position(value: float) -> float:
        return 100 * (value - low_axis) / (high_axis - low_axis)

    parts = ['<div role="img" aria-label="Test AUROC with 95% intervals">']
    for label, value, low, high in BASELINE_AUROC:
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


def _diagram() -> str:
    arrow = '<span class="arrow" aria-hidden="true">&rarr;</span>'
    boxes = arrow.join(f'<span class="box">{escape(name)}</span>' for name in DIAGRAM_STEPS)
    return f'<div class="flow" role="img" aria-label="Pipeline overview">{boxes}</div>'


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


def build_page(studies: list[StudyEntry], findings: list[dict[str, object]] | None = None) -> str:
    """Return the page: the clot viewer first, then results, pipeline stages and attribution."""
    body = "".join(_study(entry) for entry in studies)
    viewer = viewer_section(findings) if findings else ""
    extra = (
        f'<script src="niivue.umd.js"></script><script>{VIEWER_SCRIPT}</script>' if findings else ""
    )
    localization = _fractions(LOCALIZATION, "Sensitivity of the model per clot")
    groups = _fractions(CLOT_GROUPS, "Sensitivity by clot group")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CTPA Triage: finding pulmonary emboli on CT</title><style>{STYLE}{VIEWER_STYLE}</style>
</head>
<body>
<h1>Where is the clot? A model against the radiologist</h1>
<p class="lead">Pulmonary embolism (PE) is a blood clot in the lung arteries. Explore three CT
scans the model never saw in training: the radiologist's markings next to the model's.</p>
<p class="note">Research use only. Not a medical device. No images or predictions from the
RSPECT research data are shown, because its license forbids it.</p>
{viewer}
<h2>How well does it find clots?</h2>
<p>Number of marked clots the model finds, with the false alarms it raised, pooled over the
5 cross-validation folds. Each model's score threshold was set on the other four folds. An
earlier version of this page quoted 0.52 at 1 false alarm per scan; that threshold was set on
the same scans it was scored on and is not honest. A corrected model is being trained. 89 of the 91
scans contain clots (two have empty masks), so this measures localization, not triage.
A simple intensity rule finds {LOCALIZATION_RULE:.2f}.</p>
{localization}
<h3>Which clots are found (same threshold)</h3>{groups}
<p>Large and central clots are found most often. Small and peripheral ones are the weak spot.
Details are in the
<a href="https://github.com/Alexand33r/ctpa-triage/blob/main/docs/clot-results.md">results</a>
and the <a href="https://github.com/Alexand33r/ctpa-triage/blob/main/docs/model-card.md">model
card</a>.</p>
<h2>Pipeline</h2>{_diagram()}
<h2>From scan to model input</h2><p>{escape(ORDER_NOTE)}</p>{body}
<h2>Triage on the RSPECT research data (aggregates only)</h2>
<h3>Full ingestion run</h3>{_bars(RUN_OUTCOME, "Studies stored and quarantined")}
<h3>Lung mask status of the stored studies</h3>{_bars(MASK_STATUS, "Lung mask status counts")}
<h3>Baseline: any PE or not, {TEST_STUDIES:,} test studies</h3>{_intervals()}
<p>The triage model is a modest first baseline, not a clinical tool. Details are in the
<a href="https://github.com/Alexand33r/ctpa-triage/blob/main/docs/results.md">results</a>.</p>
<h2>Limits</h2>
<ul><li>Every localization scan contains clots, so false alarms on healthy scans are unknown.</li>
<li>One dataset, no external validation.</li>
<li>Outlines are loose: the model locates clots, it does not measure them.</li></ul>
<footer>{escape(ATTRIBUTION)} 3D viewer: niivue (BSD-2-Clause).
Vessel tree: TotalSegmentator lung_vessels (Apache-2.0; Wasserthal et al., Radiology: AI 2023;
Dataset117 weights from the project's GitHub release).
</footer>{extra}
</body></html>
"""


VIEWER_STYLE = """
.viewer .bar{display:flex;flex-wrap:wrap;gap:.5rem 1.5rem;align-items:center;margin:.5rem 0}
.viewer .group{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center}
.viewer button{font:inherit;font-size:1rem;padding:.5rem .9rem;border:1px solid #57606a;
background:#fff;color:#1b1f24;border-radius:6px;cursor:pointer;min-height:44px}
.viewer button[aria-pressed=true]{background:#0969da;border-color:#0969da;color:#fff}
.viewer label[hidden]{display:none}
.viewer label{display:inline-flex;gap:.4rem;align-items:center;font-size:1rem;color:#1b1f24;
min-height:44px}
.viewer input{width:1.2rem;height:1.2rem}
.swatch{display:inline-block;width:.9rem;height:.9rem;border-radius:50%}
.stage3d{position:relative;height:70vh;min-height:360px;background:#000;border-radius:6px}
.stage3d canvas{position:absolute;inset:0;width:100%;height:100%}
.hint{font-size:.85rem;color:#57606a}
.findings{background:#f6f8fa;padding:.6rem 1rem;border-radius:4px;font-size:.95rem}
"""

VIEWER_SCRIPT = """
const view=document.getElementById('viewer');
const LAYERS=[
  {key:'ct',file:'ct',color:'gray',opacity:1,vessels:false},
  {key:'arteries',file:'lung_arteries',color:'blue',opacity:0.45,vessels:true},
  {key:'veins',file:'lung_veins',color:'violet',opacity:0.3,vessels:true},
  {key:'truth',file:'truth',color:'green',opacity:0.95,vessels:false},
  {key:'model',file:'model',color:'red',opacity:0.95,vessels:false}];
let nv=null,active=[],hasVessels=false,mode='3d';
function box(key){return view.querySelector('input[data-layer="'+key+'"]');}
function applyLayers(){
  active.forEach(function(layer,index){
    nv.setOpacity(index,box(layer.key).checked?layer.opacity:0);});
}
function setMode(next){
  mode=next;
  view.querySelectorAll('[data-mode]').forEach(function(b){
    b.setAttribute('aria-pressed',String(b.dataset.mode===next));});
  box('ct').checked=!(next==='3d'&&hasVessels);
  applyLayers();
  nv.setSliceType(next==='3d'?nv.sliceTypeRender:nv.sliceTypeMultiplanar);
  if(next==='3d'){nv.setRenderAzimuthElevation(200,15);}
}
async function showCase(id){
  const item=view.querySelector('.findings[data-case="'+id+'"]');
  hasVessels=item.dataset.vessels==='1';
  view.querySelectorAll('[data-case]').forEach(function(b){
    if(b.tagName==='BUTTON')b.setAttribute('aria-pressed',String(b.dataset.case===id));});
  view.querySelectorAll('.findings').forEach(function(p){p.hidden=p.dataset.case!==id;});
  view.querySelectorAll('.vessel-only').forEach(function(l){l.hidden=!hasVessels;});
  active=LAYERS.filter(function(l){return hasVessels||!l.vessels;});
  const volumes=active.map(function(l){
    const v={url:'3d/'+id+'/'+l.file+'.nii.gz',colormap:l.color,opacity:l.opacity};
    if(l.key==='ct'){v.cal_min=60;v.cal_max=200;}
    return v;});
  await nv.loadVolumes(volumes);
  setMode(mode);
}
async function start(){
  nv=new niivue.Niivue({backColor:[0,0,0,1],show3Dcrosshair:false,isOrientCube:true});
  await nv.attachToCanvas(view.querySelector('canvas'));
  view.querySelectorAll('button[data-case]').forEach(function(b){
    b.addEventListener('click',function(){showCase(b.dataset.case);});});
  view.querySelectorAll('[data-mode]').forEach(function(b){
    b.addEventListener('click',function(){setMode(b.dataset.mode);});});
  view.querySelectorAll('input[data-layer]').forEach(function(i){
    i.addEventListener('change',applyLayers);});
  await showCase(view.querySelector('button[data-case]').dataset.case);
}
start();
"""


def viewer_section(findings: list[dict[str, object]]) -> str:
    """Return the interactive viewer: one niivue canvas, a scan picker, layer toggles, legend."""
    picker = "".join(
        f'<button type="button" data-case="{escape(str(item["case_id"]))}" aria-pressed="false">'
        f"Scan {escape(str(item['case_id']))}</button>"
        for item in findings
    )
    panels = "".join(
        f'<p class="findings" data-case="{escape(str(item["case_id"]))}" '
        f'data-vessels="{int(bool(item.get("vessels")))}" hidden>'
        f"<b>Findings (research only, computed from the masks):</b><br>"
        f"Radiologist: {plural(int(str(item['reference_clots'])), 'clot')}, "
        f"{item['reference_volume_ml']} ml in total, {item['reference_central']} central and "
        f"{int(str(item['reference_clots'])) - int(str(item['reference_central']))} "
        f"peripheral.<br>Model at {item['operating_fp_per_scan']} false positive per scan: "
        f"{plural(int(str(item['model_clots'])), 'region')}, {item['model_volume_ml']} ml, "
        f"{item['model_central']} central, overlapping {item['reference_found']} of the "
        f"{item['reference_clots']} marked clots.</p>"
        for item in findings
    )
    return (
        '<section class="viewer" id="viewer">'
        '<div class="bar"><div class="group" role="group" aria-label="Scan">'
        f"{picker}</div>"
        '<div class="group" role="group" aria-label="View">'
        '<button type="button" data-mode="3d" aria-pressed="true">3D view</button>'
        '<button type="button" data-mode="slices" aria-pressed="false">Slices</button></div></div>'
        '<div class="bar"><label><input type="checkbox" data-layer="ct" checked> Scan</label>'
        '<label class="vessel-only"><input type="checkbox" data-layer="arteries" checked>'
        '<span class="swatch" style="background:#0969da"></span> Pulmonary arteries</label>'
        '<label class="vessel-only"><input type="checkbox" data-layer="veins" checked>'
        '<span class="swatch" style="background:#d22ad2"></span> Pulmonary veins</label>'
        '<label><input type="checkbox" data-layer="truth" checked>'
        '<span class="swatch" style="background:#2da44e"></span> Radiologist clots</label>'
        '<label><input type="checkbox" data-layer="model" checked>'
        '<span class="swatch" style="background:#cf222e"></span> Model clots</label></div>'
        '<div class="stage3d"><canvas></canvas></div>'
        '<p class="hint">Drag to rotate, scroll to zoom. Each scan was held out when its model '
        "was trained (5-fold cross-validation). The model is shown at one false positive per "
        "scan, a threshold chosen on the other folds. Vessels: TotalSegmentator (Apache-2.0).</p>"
        f"{panels}</section>"
    )
