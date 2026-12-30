"""The interactive 3D viewer of the demo page: markup, style and script (niivue, BSD-2-Clause)."""

import json
from html import escape

from ctpa_triage.demo.palette import (
    AIRWAYS,
    ARTERIES,
    FALSE_ALARM,
    FOUND,
    LUNGS,
    MISSED,
    VEINS,
    Layer,
    hex_color,
)

# key, file, opacity in 3D, opacity in slices, layer
LAYER_SPECS: tuple[tuple[str, str, float, Layer | None], ...] = (
    ("ct", "ct", 1.0, None),
    ("lungs", "lungs", 0.05, LUNGS),
    ("airways", "lung_airways", 0.30, AIRWAYS),
    ("arteries", "lung_arteries", 0.50, ARTERIES),
    ("veins", "lung_veins", 0.40, VEINS),
    ("found", "found", 1.0, FOUND),
    ("missed", "missed", 1.0, MISSED),
    ("false_alarm", "false_alarm", 1.0, FALSE_ALARM),
)
OUTCOME_ORDER = (FOUND, MISSED, FALSE_ALARM)

# Guided tour: heading, the layers shown, one plain sentence.
TOUR: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("The lungs", ("lungs",), "The two lungs, drawn as a faint outline."),
    ("The airways", ("airways",), AIRWAYS.explanation.capitalize() + "."),
    (
        "Lung arteries",
        ("arteries",),
        "Lung arteries " + ARTERIES.explanation + ". Clots block them.",
    ),
    (
        "Lung veins",
        ("arteries", "veins"),
        "Lung veins " + VEINS.explanation + ".",
    ),
    (
        "The doctor's marks",
        ("lungs", "arteries", "veins", "found", "missed"),
        "Every clot a radiologist marked, shown here by what the model did with it.",
    ),
    (
        "The model's answer",
        ("lungs", "arteries", "veins", "found", "missed", "false_alarm"),
        "Found, missed and false alarms together. Tap a clot in the list to fly to it.",
    ),
)

STYLE = """
.viewer{display:grid;gap:.8rem;margin:.6rem 0}
.viewer .main{min-width:0}
.viewer .bar{display:flex;flex-wrap:wrap;gap:.4rem .8rem;align-items:center;margin:.3rem 0}
.viewer .group{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center}
.viewer button,.how button{font:inherit;font-size:1rem;padding:.4rem .8rem;border:1px solid #57606a;
background:#fff;color:#1b1f24;border-radius:6px;cursor:pointer;min-height:44px}
.viewer button[aria-pressed=true],.how button[aria-expanded=true]{background:#0b4fa8;
border-color:#0b4fa8;color:#fff}
button:disabled{opacity:.45;cursor:default}
button:focus-visible,input:focus-visible,summary:focus-visible,a:focus-visible{outline:3px solid
#f59e0b;outline-offset:2px}
.viewer label{display:inline-flex;gap:.4rem;align-items:center;min-height:44px}
.viewer label[hidden]{display:none}
.viewer input[type=checkbox]{width:1.2rem;height:1.2rem}
.stage3d{position:relative;height:68vh;min-height:300px;background:#000;border-radius:6px}
.stage3d canvas{position:absolute;inset:0;width:100%;height:100%}
.stage3d .status{position:absolute;left:.5rem;bottom:.5rem;right:.5rem;background:#000c;
color:#fff;padding:.3rem .6rem;border-radius:4px;font-size:.95rem;pointer-events:none}
.legend{display:flex;flex-direction:column;gap:.35rem;margin:.4rem 0;padding:0;list-style:none}
.mark{display:inline-block;width:14px;height:14px;border-radius:50%;vertical-align:-2px;
margin-right:.4rem;box-sizing:content-box}
.mark.found{background:var(--found)}
.mark.missed{margin:0 .8rem 0 .3rem;background:var(--missed);
box-shadow:0 0 0 3px #fff,0 0 0 5px var(--missed)}
.mark.false_alarm{margin-right:.5rem;background:transparent;width:8px;height:8px;
border:3px solid var(--false_alarm);
outline:1px solid #57606a}
.swatch{display:inline-block;width:.9rem;height:.9rem;border-radius:50%;margin-right:.2rem}
.tour{background:#f6f8fa;border-radius:6px;padding:.6rem .8rem}
.tour p{margin:.3rem 0}
.cliplist{list-style:none;margin:0;padding:0;max-height:16rem;overflow:auto;display:grid;gap:.3rem}
.cliplist button{width:100%;text-align:left;font-size:.95rem}
.cliplist button[aria-pressed=true]{background:#0b4fa8;color:#fff}
.hint{font-size:.9rem;color:#4b535c}
.findings{background:#f6f8fa;padding:.6rem 1rem;border-radius:4px;font-size:.95rem}
@media(min-width:900px){.viewer{grid-template-columns:minmax(0,1fr) 340px;align-items:start}
.stage3d{height:72vh}}
@media(max-width:560px){.stage3d{height:52vh}}
"""

SCRIPT = """
const LAYERS=__LAYERS__, TOUR=__TOUR__, NOTE=__NOTE__;
const view=document.getElementById('viewer');
const still=matchMedia('(prefers-reduced-motion: reduce)').matches;
const HOME={az:200,el:15,zoom:1};
let nv=null,active=[],mode='3d',caseId=null,tourStep=-1,findings={},anim=0;
function byKey(k){return active.findIndex(function(l){return l.key===k;});}
function box(k){return view.querySelector('input[data-layer="'+k+'"]');}
function show(k,on){const i=byKey(k);if(i>=0)nv.setOpacity(i,on?(mode==='3d'?LAYERS.find(
  function(l){return l.key===k;}).opacity:Math.min(1,LAYERS.find(function(l){return l.key===k;})
  .opacity+0.3)):0);}
function applyLayers(){
  active.forEach(function(l){const b=box(l.key);show(l.key,b&&b.checked);});
}
function setChecked(keys){
  view.querySelectorAll('input[data-layer]').forEach(function(i){
    i.checked=keys.indexOf(i.dataset.layer)>=0;});
  applyLayers();
}
function status(text){view.querySelector('.status').textContent=text;}
function camera(az,el,zoom){nv.setRenderAzimuthElevation(az,el);nv.scene.volScaleMultiplier=zoom;
  nv.drawScene();}
function fly(az,el,zoom){
  if(still||mode!=='3d'){camera(az,el,zoom);return;}
  const from={az:nv.scene.renderAzimuth,el:nv.scene.renderElevation,
    zoom:nv.scene.volScaleMultiplier};
  const t0=performance.now();const id=++anim;
  (function step(now){
    if(id!==anim)return;
    const t=Math.min(1,(now-t0)/700),e=t*t*(3-2*t);
    camera(from.az+(az-from.az)*e,from.el+(el-from.el)*e,from.zoom+(zoom-from.zoom)*e);
    if(t<1)requestAnimationFrame(step);})(t0);
}
function setMode(next){
  mode=next;
  view.querySelectorAll('[data-mode]').forEach(function(b){
    b.setAttribute('aria-pressed',String(b.dataset.mode===next));});
  box('ct').checked=next==='slices';
  applyLayers();
  nv.setSliceType(next==='3d'?nv.sliceTypeRender:nv.sliceTypeMultiplanar);
  if(next==='3d'){camera(HOME.az,HOME.el,HOME.zoom);}
}
function resetView(){
  anim++;tourStep=-1;renderTour();
  view.querySelectorAll('[data-clot]').forEach(function(b){b.setAttribute('aria-pressed','false');});
  nv.opts.show3Dcrosshair=false;
  setChecked(['lungs','arteries','veins','found','missed','false_alarm']);
  setMode('3d');camera(HOME.az,HOME.el,HOME.zoom);status(NOTE);
}
function renderTour(){
  const box_=view.querySelector('.tour');
  const text=box_.querySelector('[data-tour-text]');
  box_.querySelector('[data-tour-back]').disabled=tourStep<=0;
  box_.querySelector('[data-tour-next]').disabled=tourStep>=TOUR.length-1;
  text.textContent=tourStep<0?'Start the tour to see each layer on its own.'
    :'Step '+(tourStep+1)+' of '+TOUR.length+'. '+TOUR[tourStep][0]+': '+TOUR[tourStep][2];
}
function goTour(step){
  tourStep=Math.max(0,Math.min(TOUR.length-1,step));
  nv.opts.show3Dcrosshair=false;status(NOTE);
  view.querySelectorAll('[data-clot]').forEach(function(b){b.setAttribute('aria-pressed','false');});
  setMode('3d');setChecked(TOUR[tourStep][1]);renderTour();
  fly(HOME.az+(tourStep%2?25:-25),HOME.el,1);
}
function flyToClot(item){
  const frac=nv.vox2frac(item.centre);
  nv.scene.crosshairPos=frac;nv.opts.show3Dcrosshair=true;nv.updateGLVolume();
  setMode('3d');setChecked(['lungs','arteries','veins','found','missed','false_alarm']);
  view.querySelector('.stage3d').scrollIntoView({block:'nearest'});
  fly(frac[0]<0.5?150:250,10,1.6);
  status(item.text);
}
function buildList(id){
  const list=view.querySelector('.cliplist');list.textContent='';
  const data=findings[id];
  data.clots.map(function(c){return {key:'clot',cls:c.outcome,centre:c.centre,
    label:'Clot '+c.id+', '+c.volume_ml+' ml, '
      +(c.central?'near the chest centre':'far from the chest centre'),
    text:c.outcome==='found'?'The model found it':'The model missed it'};})
  .concat((data.false_alarms||[]).map(function(a,i){return {key:'alarm',cls:'false_alarm',
    centre:a.centre,label:'False alarm '+(i+1)+', '+a.volume_ml+' ml',
    text:'The doctor did not mark it'};}))
  .forEach(function(item){
    const li=document.createElement('li'),b=document.createElement('button');
    b.type='button';b.dataset.clot='1';b.setAttribute('aria-pressed','false');
    const dot=document.createElement('span');dot.className='mark '+item.cls;
    dot.setAttribute('aria-hidden','true');b.appendChild(dot);
    const word=item.cls==='found'?'Doctor marked it and the model found it'
      :item.cls==='missed'?'Doctor marked it, the model missed it':'False alarm';
    b.appendChild(document.createTextNode(item.label+': '+word));
    item.text=item.label+': '+word;
    b.addEventListener('click',function(){
      view.querySelectorAll('[data-clot]').forEach(function(o){o.setAttribute('aria-pressed','false');});
      b.setAttribute('aria-pressed','true');flyToClot(item);});
    li.appendChild(b);list.appendChild(li);});
}
async function showCase(id){
  caseId=id;
  const item=view.querySelector('.findings[data-case="'+id+'"]');
  const vessels=item.dataset.vessels==='1';
  view.querySelectorAll('button[data-case]').forEach(function(b){
    b.setAttribute('aria-pressed',String(b.dataset.case===id));});
  view.querySelectorAll('.findings').forEach(function(p){p.hidden=p.dataset.case!==id;});
  view.querySelectorAll('.vessel-only').forEach(function(l){l.hidden=!vessels;});
  active=LAYERS.filter(function(l){return vessels||!l.vessel;});
  status('Loading scan '+id+'...');
  nv.opts.show3Dcrosshair=false;
  await nv.loadVolumes(active.map(function(l){
    const v={url:'3d/'+id+'/'+l.file+'.nii.gz',colormap:l.key==='ct'?'gray':l.key,opacity:0};
    if(l.key==='ct'){v.cal_min=60;v.cal_max=200;}
    return v;}));
  buildList(id);
  resetView();
}
async function start(){
  nv=new niivue.Niivue({backColor:[0,0,0,1],show3Dcrosshair:false,isOrientCube:true});
  nv.setCrosshairColor([1,1,1,1]);
  LAYERS.forEach(function(l){if(l.rgb){nv.addColormap(l.key,{R:[0,l.rgb[0]],G:[0,l.rgb[1]],
    B:[0,l.rgb[2]],A:[0,255],I:[0,255]});}});
  await nv.attachToCanvas(view.querySelector('canvas'));
  JSON.parse(view.querySelector('script[type="application/json"]').textContent)
    .forEach(function(f){findings[f.case_id]=f;});
  view.querySelectorAll('button[data-case]').forEach(function(b){
    b.addEventListener('click',function(){showCase(b.dataset.case);});});
  view.querySelectorAll('[data-mode]').forEach(function(b){
    b.addEventListener('click',function(){setMode(b.dataset.mode);});});
  view.querySelectorAll('input[data-layer]').forEach(function(i){
    i.addEventListener('change',applyLayers);});
  view.querySelector('[data-tour-next]').addEventListener('click',function(){goTour(tourStep+1);});
  view.querySelector('[data-tour-back]').addEventListener('click',function(){goTour(tourStep-1);});
  view.querySelector('[data-reset]').addEventListener('click',resetView);
  await showCase(view.querySelector('button[data-case]').dataset.case);
}
start();
"""


def script(note: str) -> str:
    """Return the viewer script with the layer table, the tour and the default note filled in."""
    layers = [
        {
            "key": key,
            "file": file,
            "opacity": opacity,
            "vessel": file.startswith("lung_"),
            "rgb": list(layer.color) if layer else None,
        }
        for key, file, opacity, layer in LAYER_SPECS
    ]
    return (
        SCRIPT.replace("__LAYERS__", json.dumps(layers))
        .replace("__TOUR__", json.dumps(TOUR))
        .replace("__NOTE__", json.dumps(note))
    )


def colour_variables() -> str:
    """Return CSS custom properties of the outcome colours, from the palette."""
    return (
        ":root{"
        + "".join(f"--{layer.key}:{hex_color(layer.color)};" for layer in OUTCOME_ORDER)
        + "}"
    )


def _toggle(key: str, layer: Layer | None, label: str, checked: bool, vessel: bool) -> str:
    swatch = (
        f'<span class="swatch" style="background:{hex_color(layer.color)}"></span>' if layer else ""
    )
    return (
        f'<label{" class=vessel-only" if vessel else ""}><input type="checkbox" '
        f'data-layer="{key}"{" checked" if checked else ""}>{swatch}{escape(label)}</label>'
    )


def _alarms(item: dict[str, object]) -> int:
    alarms = item.get("false_alarms")
    return len(alarms) if isinstance(alarms, list) else 0


def viewer_section(findings: list[dict[str, object]], note: str) -> str:
    """Return the viewer: scan picker, mode, canvas, legend, toggles, tour and clot list."""
    picker = "".join(
        f'<button type="button" data-case="{escape(str(item["case_id"]))}" aria-pressed="false">'
        f"Scan {escape(str(item['case_id']))}</button>"
        for item in findings
    )
    panels = "".join(
        f'<p class="findings" data-case="{escape(str(item["case_id"]))}" '
        f'data-vessels="{int(bool(item.get("vessels")))}" hidden>'
        f"<b>Findings (research only, computed from the masks):</b><br>"
        f"Doctor: {item['reference_clots']} marked clots, {item['reference_volume_ml']} ml "
        f"in total, {item['reference_central']} near the chest centre.<br>"
        f"Model: found {item['reference_found']} of them and raised "
        f"{_alarms(item)} false alarms.</p>"
        for item in findings
    )
    legend = "".join(
        f'<li><span class="mark {layer.key}" aria-hidden="true"></span>{escape(layer.label)} '
        f"<small>({layer.cue})</small></li>"
        for layer in OUTCOME_ORDER
    )
    toggles = "".join(
        (
            _toggle("lungs", LUNGS, "Lungs", True, False),
            _toggle("airways", AIRWAYS, "Airways", False, True),
            _toggle("arteries", ARTERIES, "Lung arteries", True, True),
            _toggle("veins", VEINS, "Lung veins", True, True),
            _toggle("found", None, "Found", True, False),
            _toggle("missed", None, "Missed", True, False),
            _toggle("false_alarm", None, "False alarms", True, False),
            _toggle("ct", None, "CT slices", False, False),
        )
    )
    data = json.dumps(findings).replace("<", "\\u003c")
    return (
        '<section class="viewer" id="viewer" aria-label="3D viewer">'
        '<div class="main"><div class="bar"><div class="group" role="group" aria-label="Scan">'
        f"{picker}</div>"
        '<div class="group" role="group" aria-label="View">'
        '<button type="button" data-mode="3d" aria-pressed="true">3D view</button>'
        '<button type="button" data-mode="slices" aria-pressed="false">Slices</button>'
        '<button type="button" data-reset>Reset view</button></div></div>'
        '<div class="stage3d"><canvas aria-label="3D view of the lungs, vessels and clots">'
        '</canvas><div class="status" aria-live="polite"></div></div>'
        '<p class="hint">Drag to rotate, scroll or pinch to zoom. Each scan was held out when '
        "its model was trained.</p>"
        f"{panels}</div>"
        '<div class="side"><h3>What the colours mean</h3>'
        f'<ul class="legend">{legend}</ul>'
        '<p class="hint">Lungs and airways are faint grey, lung arteries blue, lung veins '
        "mauve. Clots are the only bright things.</p>"
        f'<div class="bar" role="group" aria-label="Layers">{toggles}</div>'
        '<div class="tour"><b>Guided tour</b><p data-tour-text></p>'
        '<div class="group"><button type="button" data-tour-back>Back</button>'
        '<button type="button" data-tour-next>Next</button></div></div>'
        '<h3>Clots in this scan</h3><ul class="cliplist"></ul></div>'
        f'<script type="application/json">{data}</script></section>'
    )
