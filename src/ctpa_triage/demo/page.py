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


def build_page(studies: list[StudyEntry], findings: list[dict[str, object]] | None = None) -> str:
    """Return the page: pipeline stages for each study, the diagram, aggregates and attribution."""
    body = "".join(_study(entry) for entry in studies)
    viewer = viewer_section(findings) if findings else ""
    extra = (
        f'<script src="niivue.umd.js"></script><script>{VIEWER_SCRIPT}</script>' if findings else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CTPA Triage: preprocessing pipeline demo</title><style>{STYLE}{VIEWER_STYLE}</style></head>
<body>
<h1>CTPA Triage pipeline demo</h1>
<p class="lead">How a CT scan of the chest becomes a clean model input, step by step.</p>
<p class="note">Research use only. Not a medical device. {escape(ORDER_NOTE)} No images or
predictions from the RSPECT research data are shown, because its license forbids it.</p>
{viewer}<h2>Pipeline</h2>{_diagram()}
<h2>From scan to model input</h2>{body}
<h2>Results on the RSPECT research data (aggregates only)</h2>
<h3>Full ingestion run</h3>{_bars(RUN_OUTCOME, "Studies stored and quarantined")}
<h3>Lung mask status of the stored studies</h3>{_bars(MASK_STATUS, "Lung mask status counts")}
<h3>Baseline: any PE or not, {TEST_STUDIES:,} test studies</h3>{_intervals()}
<p>The model is a modest first baseline, not a clinical tool. Details are in the
<a href="https://github.com/Alexand33r/ctpa-triage/blob/main/docs/results.md">results</a>.</p>
<footer>{escape(ATTRIBUTION)} 3D viewer: niivue (BSD-2-Clause).</footer>{extra}
</body></html>
"""


VIEWER_STYLE = """
.viewer canvas{width:100%;height:420px;background:#000;border-radius:4px}
.viewer button{font:inherit;padding:.4rem .8rem;margin:.3rem .3rem .3rem 0}
.viewer label{margin-right:1rem}
.findings{background:#f6f8fa;padding:.6rem 1rem;border-radius:4px;font-size:.95rem}
"""

VIEWER_SCRIPT = """
const loaded={};
async function openViewer(id){
  if(loaded[id])return;
  const box=document.getElementById('v-'+id);
  const nv=new niivue.Niivue({backColor:[0,0,0,1],show3Dcrosshair:true});
  await nv.attachToCanvas(box.querySelector('canvas'));
  await nv.loadVolumes([
    {url:'3d/'+id+'/ct.nii.gz',colormap:'gray',opacity:1},
    {url:'3d/'+id+'/truth.nii.gz',colormap:'green',opacity:0.8},
    {url:'3d/'+id+'/model.nii.gz',colormap:'red',opacity:0.8}]);
  nv.setSliceType(nv.sliceTypeMultiplanar);
  nv.opts.multiplanarForceRender=true;
  loaded[id]=nv;
  box.querySelectorAll('input').forEach(function(input){
    input.addEventListener('change',function(){
      const index=Number(input.dataset.layer);
      nv.setOpacity(index,input.checked?(index===0?1:0.8):0);
    });
  });
  box.querySelector('button').style.display='none';
}
"""


def viewer_section(findings: list[dict[str, object]]) -> str:
    """Return the interactive 3D section: one lazily loaded niivue viewer per held-out scan."""
    parts = [
        "<h2>3D viewer: the model against the radiologist</h2>",
        "<p>Each scan below was held out when its model was trained (5-fold cross-validation). "
        "Green is where the radiologist marked clots, red is what the model found. Drag to rotate "
        "and scroll to move through the slices. Localization on scans that all contain clots: "
        "this is not a diagnosis tool.</p>",
    ]
    for item in findings:
        case = escape(str(item["case_id"]))
        parts.append(
            f'<h3>CAD-PE case {case}</h3><div class="viewer" id="v-{case}">'
            f"<button onclick=\"openViewer('{case}')\">Load 3D viewer</button>"
            '<label><input type="checkbox" data-layer="0" checked> Scan</label>'
            '<label><input type="checkbox" data-layer="1" checked> Radiologist clots</label>'
            '<label><input type="checkbox" data-layer="2" checked> Model clots</label>'
            "<canvas></canvas></div>"
            f'<p class="findings"><b>Findings (research only, computed from the masks):</b> the '
            f"radiologist marked {item['reference_clots']} clots, {item['reference_volume_ml']} ml "
            f"in total. The model outlined {item['model_clots']} regions, "
            f"{item['model_volume_ml']} ml, and overlapped {item['reference_found']} of the "
            f"{item['reference_clots']} marked clots.</p>"
        )
    return "".join(parts)
