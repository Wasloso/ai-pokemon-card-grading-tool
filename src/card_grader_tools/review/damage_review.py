"""Offline inspection of measured regions, mask boundaries and back candidates."""
import hashlib
import json

import numpy as np
from PIL import Image

from card_grader.damage.damage_regions import extract_damage_regions
from card_grader.damage.edge_regions import extract_edge_regions
from card_grader_tools.review.front_review import _png, review_items
from card_grader.vision.images import load_image


def audit_items(card, source, directory, report, *, boundary=False):
    side = report["card_side"]
    if side == "back" and not boundary:
        for item in review_items(card, source, directory, report):
            yield dict(side="back", **item)
        return
    image = load_image(source)
    matrix = np.asarray(report["homography"])
    for kind, key, extract in (("corners", "whitening", extract_damage_regions),
                               ("edges", "edge_whitening", extract_edge_regions)):
        entries = report[key]["regions"]
        if not entries:
            continue
        kwargs = {}
        if kind == "corners" and side == "back":
            kwargs["blue_slab"] = (report.get("capture_type") == "slab"
                                   and report["layout_assessment"]["candidate"] == "blue")
        for name, region in extract(image, matrix, **kwargs).items():
            entry = entries.get(name, {})
            if entry.get("status") != "measured":
                continue
            band = region.analysis_mask
            if boundary and side == "front":
                if int(band.sum()) != entry["analysis_pixels"]:
                    raise ValueError(f"{side} mask mismatch for {card} {name}")
                # Keep the uncertainty strip separate from automatic detections.
                strip = region.boundary_mask & ~band
                if not strip.any():
                    continue
                codes = np.where(strip, 64, np.where(band, 128, 0)).astype(np.uint8)
                pixels = int(strip.sum())
            else:
                if not entry.get("mask"):
                    if boundary:
                        raise ValueError(f"Missing back mask for {card} {name}")
                    continue
                with Image.open(directory / entry["mask"]) as file:
                    found = np.asarray(file.convert("L")) > 0
                if (band.shape != found.shape or np.any(found & ~band)
                        or int(band.sum()) != entry["analysis_pixels"]
                        or int(found.sum()) != entry["candidate_pixels"]):
                    raise ValueError(f"{side} mask mismatch for {card} {name}")
                codes = np.where(found, 255, np.where(band, 128, 0)).astype(np.uint8)
                pixels = int(found.sum())
                if boundary:
                    codes[region.boundary_mask & ~band] = 64
            turns = int(name in ("left", "right"))
            yield dict(card=card, side=side, kind=kind, region=name,
                       layout=report["layout_assessment"]["candidate"],
                       box=region.crop.bounds, rotated=bool(turns),
                       original=_png(np.rot90(region.crop.image, turns)),
                       band=_png(np.rot90(codes, turns)), pixels=pixels,
                       **({"scope": "back_coverage" if side == "back" else "outer_boundary"} if boundary else {}))


def write_audit(path, items, total, *, boundary=False):
    payload = json.dumps(items, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    fingerprint = hashlib.sha256(payload.encode()).hexdigest()
    with path.open("x", encoding="utf-8") as out:
        out.write(_PAGE)
        out.write("const boundary=" + json.dumps(boundary) + ";\n")
        out.write("const batch=" + json.dumps(fingerprint) + ", total=" + str(total) + ";\n")
        out.write("const rows=" + payload.replace("<", r"\u003c") + ";\n")
        out.write(_JS)


_PAGE = """<!doctype html><html lang="pl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kontrola wybieleń · BGS</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:24px;max-width:1220px;background:#0d141a;color:#ecf2f5;font:15px/1.5 system-ui}
header,nav,footer,.line{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.line{justify-content:space-between}h1,h2,p{margin:5px 0}h1{font-size:24px}h2{font-size:20px}
p,small{color:#b0c1cf}small{font-size:14px}button,select,.file{background:#1b2a34;color:#edf6fb;border:1px solid #39505e;border-radius:8px;font:inherit;padding:8px 13px;cursor:pointer}
button:hover,.file:hover,button.active{border-color:#4fe1c0;color:#66ebcb}button:disabled{opacity:.42;cursor:default}
.primary{background:#67e7c9;color:#082620;font-weight:650}.primary:hover{color:#082620;background:#98ffe3}
nav,footer{margin:16px 0}main{border:1px solid #354450;background:#15212b;border-radius:14px;padding:18px}
#view{margin:15px 0;overflow:auto;max-height:58vh;background:#080e13;border-radius:8px;display:flex}
canvas{margin:auto;image-rendering:pixelated;flex:none;display:block}progress{width:100%;height:7px;accent-color:#58d6bc}
#state{color:#70edcd}#note{color:#ffcf80}#choices{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}
[hidden]{display:none!important}@media(max-width:600px){body{padding:10px}main{padding:10px}button,select{padding:7px}}
</style><body>
<header><h1>Kontrola wybieleń</h1><div><label class="file">Wczytaj JSON<input hidden id="load" type="file" accept=".json"></label>
<button id="save" class="primary">Pobierz JSON</button></div></header>
<p id="summary"></p><progress id="bar"></progress><p id="note"></p>
<nav><select id="side" aria-label="Strona"><option value="front">Front · pominięcia</option><option value="back">Rewers · wykrycia</option></select>
<select id="type" aria-label="Typ"><option value="">Wszystkie regiony</option><option value="corners">Narożniki</option><option value="edges">Krawędzie</option></select>
<select id="card" aria-label="Karta"></select><button id="pending">Pierwsze bez oceny</button></nav>
<main><div class="line"><h2 id="title"></h2><span id="index"></span></div>
<p id="guide"></p>
<nav hidden id="tools">
<button id="brush" class="active">Pędzel</button><button id="eraser">Gumka</button>
<label>Grubość <select id="size"><option value="1">1 px</option><option value="3">3 px</option><option value="5">5 px</option><option value="9">9 px</option></select></label>
<button id="undo" disabled>Cofnij ruch · Ctrl+Z</button>
<label><input id="visible" type="checkbox" checked> Pokaż moją maskę</label>
</nav><div id="view"><canvas id="photo"></canvas></div>
<div class="line"><div><label><input id="overlay" type="checkbox" checked> Pokaż wykrycia</label>
<label id="shade"><input id="dim" type="checkbox" checked> Przyciemnij poza pomiarem</label></div>
<label>Skala <select id="zoom"><option value="0">Dopasuj</option><option>1</option><option>2</option><option>4</option><option>8</option></select></label></div>
<div id="choices"></div><p id="state"></p></main>
<footer><button id="prev">← Wstecz</button><button id="next">Dalej →</button><button id="clear">Cofnij ocenę</button>
<small>Przed zamknięciem pobierz JSON. Możesz wznowić pracę z częściowego pliku.</small></footer>
<script>
"""

_JS = r"""
const $=id=>document.getElementById(id), canvas=$('photo'), ctx=canvas.getContext('2d');
const words={top:'Góra',bottom:'Dół',left:'Lewa',right:'Prawa',top_left:'Lewy górny',top_right:'Prawy górny',
bottom_left:'Lewy dolny',bottom_right:'Prawy dolny'};
const labels={clear:'Brak pominięć',missed:'Pominięte zużycie',wear:'Widoczne zużycie',reflection:'Odblask lub slab',
other:'Inny artefakt',uncertain:'Niepewne'};
const options={front:['clear','uncertain'],back:['wear','reflection','other','uncertain']};
const backReview=boundary&&rows[0]?.side==='back';
const pointLabel=backReview?'missed':boundary?'outside_mask':'missed';
if(boundary){
 document.title=document.querySelector('h1').textContent=backReview?'Rewers · kontrola wybieleń':'Awers · kontrola granicy maski';
 if(backReview){
  $('side').value='back';
  options.back=options.front;
  $('tools').hidden=false;
  canvas.style.touchAction='none';
 }
 $('side').hidden=true;
 $('overlay').parentNode.lastChild.textContent=backReview?' Pokaż pas i wykrycia':' Pokaż pomarańczowy pas';
 labels.outside_mask='Wybielenie poza maską';
 if(!backReview)labels.clear='Brak wybieleń poza maską';
}
const key='whitening:'+batch, fronts=rows.filter(r=>r.side==='front').length;
let answers=rows.map(()=>null), list=[], pos=0, token=0, active=null, original, marked, codes;
function source(r,x,y){return r.rotated?[r.box[2]-1-y,r.box[1]+x]:[r.box[0]+x,r.box[1]+y]}
function local(r,p){return r.rotated?[p[1]-r.box[1],r.box[2]-1-p[0]]:[p[0]-r.box[0],p[1]-r.box[1]]}
function check(a,i){
 if(a===null)return true;
 const r=rows[i];
 if(!a||!Array.isArray(a.points))return false;
 if(a.label===pointLabel)return (boundary||r.side==='front')&&
 (!backReview||(Array.isArray(a.zones)&&a.zones.length===a.points.length&&a.zones.every(z=>['inside','outside'].includes(z))))&&a.points.length>0&&a.points.every(p=>Array.isArray(p)&&p.length===2&&
 p.every(Number.isInteger)&&p[0]>=r.box[0]&&p[0]<r.box[2]&&p[1]>=r.box[1]&&p[1]<r.box[3]);
 return options[r.side].includes(a.label)&&!a.points.length;
}
function valid(a){return Array.isArray(a)&&a.length===rows.length&&a.every(check)}
try{const a=JSON.parse(localStorage.getItem(key));if(valid(a))answers=a}catch{}
function progress(){
 const done=answers.filter(Boolean).length;
 $('summary').textContent=boundary?total+' kart · oceniono '+done+' / '+rows.length+(backReview?' regionów rewersu':' regionów awersu'):total+' kart · '+fronts+' z '+(8*total)+' regionów frontu z pomiarem · '+(rows.length-fronts)+' wykryć na rewersie · oceniono '+done+' / '+rows.length;
 $('bar').max=rows.length||1;$('bar').value=done;
}
function store(){
 try{localStorage.setItem(key,JSON.stringify(answers))}catch{$('note').textContent='Brak lokalnego zapisu. Pobierz JSON przed zamknięciem.'}
 progress()
}
function draw(){
 if(active===null)return;
 const r=rows[active], a=answers[active], interactive=boundary||r.side==='front';
 ctx.drawImage(!interactive&&$('overlay').checked?marked:original,0,0);
 if(interactive){
  const im=ctx.getImageData(0,0,canvas.width,canvas.height), d=im.data;
  for(let i=0;i<d.length;i+=4){
   if(boundary&&codes[i]===64&&$('overlay').checked){d[i]=.55*d[i]+115;d[i+1]=.55*d[i+1]+68;d[i+2]*=.55}
   if(codes[i]===255&&$('overlay').checked){d[i]=255;d[i+1]=0;d[i+2]=98}
   if(!codes[i]&&$('dim').checked){d[i]*=.34;d[i+1]*=.34;d[i+2]*=.34}
  }
  ctx.putImageData(im,0,0);
  for(const p of a?.points||[]){
   const [x,y]=local(r,p);
   if(backReview){
    if($('visible').checked){ctx.fillStyle='#26ffcd';ctx.fillRect(x,y,1,1)}
    continue
   }
   ctx.beginPath();ctx.arc(x+.5,y+.5,3,0,2*Math.PI);
   ctx.strokeStyle='#02262d';ctx.lineWidth=2;ctx.stroke();ctx.strokeStyle='#51ffe6';ctx.lineWidth=1;ctx.stroke()
  }
 }
 const scale=Number($('zoom').value)||Math.min(6,($('view').clientWidth-2)/canvas.width,innerHeight*.54/canvas.height);
 canvas.style.width=canvas.width*scale+'px';canvas.style.height=canvas.height*scale+'px';
 $('state').textContent=a?labels[a.label]+(a.points.length?' · '+a.points.length+' pkt':''):'Bez oceny';
 if(backReview&&a?.zones?.length){
  const outside=a.zones.filter(z=>z==='outside').length;
  $('state').textContent='W masce · '+(a.points.length-outside)+' px   /   Poza maską · '+outside+' px';
 }
 $('choices').replaceChildren();
 for(const label of options[r.side]){
  const b=document.createElement('button');b.textContent=labels[label];b.classList.toggle('active',a?.label===label);
  b.onclick=()=>{if(a?.points.length&&!confirm('Usunąć oznaczenia w tym regionie?'))return;
   remember();answers[active]={label,points:[]};store();draw()};$('choices').append(b)
 }
 if(!backReview&&a?.points.length){
  const b=document.createElement('button');b.textContent='Cofnij punkt';
  b.onclick=()=>{a.points.pop();if(!a.points.length)answers[active]=null;store();draw()};$('choices').append(b)
 }
}
async function load(src){const img=new Image();img.src=src;await img.decode();return img}
async function show(){
 finishStroke();historyStack=[];$('undo').disabled=true;
 const version=++token;active=null;const i=list[pos],r=rows[i];
 $('prev').disabled=pos===0;$('next').disabled=pos>=list.length-1;
 $('choices').replaceChildren();$('state').textContent='';$('index').textContent=list.length?(pos+1)+' / '+list.length:'';
 canvas.hidden=true;$('guide').textContent='';
 if(!r){$('title').textContent='Brak pozycji dla tego filtra';return}
 const interactive=boundary||r.side==='front';
 $('title').textContent=r.card+' · '+words[r.region]+(interactive?'':' #'+r.component)+' · '+(backReview?'Wykryto ':'')+r.pixels+' px';
 $('shade').hidden=!interactive;
 $('guide').textContent=backReview?'Przeciągnij pędzel po pominiętych wybieleniach w jasnym lub pomarańczowym pasie. Turkus oznacza Twoją maskę, różowy wykrycia. Prawy przycisk myszy działa jak gumka.'+(r.rotated?' Krawędź obrócona o 90° w lewo.':''):boundary?'Klikaj tylko wybielenia karty w pomarańczowym pasie poza pomiarem. Pomiń plastik i odblaski. Wyłącz kolor, aby sprawdzić szczegóły.'+(r.rotated?' Krawędź obrócona o 90° w lewo.':''):interactive?'Kliknij pominięte wybielenie w jasnym pasie. Różowy oznacza wykrycie, turkusowy okrąg oznacza Twój punkt.'+(r.rotated?' Krawędź obrócona o 90° w lewo.':''):
 'Oceń jedno wykrycie zaznaczone na różowo. Wyłącz maskę, aby zobaczyć oryginał.';
 const [base,mask]=await Promise.all([load(r.original),load(interactive?r.band:r.marked)]);
 if(token!==version)return;
 original=base;marked=mask;canvas.width=base.width;canvas.height=base.height;
 if(interactive){ctx.drawImage(mask,0,0);codes=ctx.getImageData(0,0,base.width,base.height).data}
 canvas.style.cursor=interactive?'crosshair':'default';canvas.hidden=false;active=i;draw();
 $('view').scrollTo(0,0)
}
let historyStack=[],stroke=null,erase=false;
function remember(){
 if(!backReview)return;
 historyStack.push(answers[active]);
 if(historyStack.length>40)historyStack.shift();
 $('undo').disabled=false
}
function undo(){
 if(active===null)return;
 finishStroke();
 if(!historyStack.length)return;
 answers[active]=historyStack.pop();$('undo').disabled=!historyStack.length;store();draw()
}
function tool(remove){
 erase=remove;
 $('brush').classList.toggle('active',!erase);
 $('eraser').classList.toggle('active',erase)
}
function paint(e){
 if(!stroke||stroke.id!==e.pointerId)return;
 const b=canvas.getBoundingClientRect(),w=canvas.width,h=canvas.height;
 const x=Math.floor((e.clientX-b.left)*w/b.width),y=Math.floor((e.clientY-b.top)*h/b.height);
 if(x<0||x>=w||y<0||y>=h){stroke.last=null;return}
 const [sx,sy]=stroke.last||[x,y],n=Math.max(1,Math.abs(x-sx),Math.abs(y-sy));
 stroke.last=[x,y];
 const radius=stroke.radius;
 let changed=false;
 for(let j=1;j<=n;j++){
  const cx=Math.round(sx+(x-sx)*j/n),cy=Math.round(sy+(y-sy)*j/n);
  for(let dy=-radius;dy<=radius;dy++)for(let dx=-radius;dx<=radius;dx++){
   const u=cx+dx,v=cy+dy;
   if(dx*dx+dy*dy>radius*radius||u<0||v<0||u>=w||v>=h)continue;
   const k=v*w+u,c=codes[4*k];
   if(c!==64&&c!==128)continue;
   if(stroke.remove){if(stroke.pixels.delete(k))changed=true}
   else if(!stroke.pixels.has(k)){stroke.pixels.add(k);changed=true}
  }
 }
 if(!changed)return;
 if(!stroke.changed){remember();stroke.changed=true}
 const points=[],zones=[];
 for(const k of stroke.pixels){
  points.push(source(rows[active],k%w,Math.floor(k/w)));
  zones.push(codes[4*k]===64?'outside':'inside')
 }
 answers[active]=points.length?{label:pointLabel,points,zones}:null;
 if(!stroke.frame)stroke.frame=requestAnimationFrame(()=>{if(stroke){stroke.frame=0;draw()}})
}
function finishStroke(e){
 if(!stroke||(e&&stroke.id!==e.pointerId))return;
 if(e?.type==='pointerup')paint(e);
 const last=stroke;stroke=null;
 if(last.frame)cancelAnimationFrame(last.frame);
 if(last.changed){store();draw()}
 else if(!last.remove)$('state').textContent='Maluj w jasnym lub pomarańczowym pasie, poza różowymi wykryciami.'
}
if(backReview){
 $('brush').onclick=()=>tool(false);$('eraser').onclick=()=>tool(true);
 $('visible').onchange=draw;$('undo').onclick=undo;
 window.addEventListener('keydown',e=>{
  if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'){e.preventDefault();undo()}
 });
 canvas.oncontextmenu=e=>e.preventDefault();
 canvas.onpointerdown=e=>{
  if(active===null||stroke||![0,2].includes(e.button))return;
  e.preventDefault();canvas.setPointerCapture(e.pointerId);
  if(!$('visible').checked){$('visible').checked=true;draw()}
  const pixels=new Set();
  for(const p of answers[active]?.points||[]){
   const [x,y]=local(rows[active],p);pixels.add(y*canvas.width+x)
  }
  stroke={id:e.pointerId,pixels,remove:erase||e.button===2,radius:(Number($('size').value)-1)/2};
  paint(e)
 };
 canvas.onpointermove=paint;
 canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=finishStroke
}
canvas.onclick=e=>{
 if(backReview)return;
 if(active===null||(!boundary&&rows[active].side!=='front'))return;
 const b=canvas.getBoundingClientRect(),x=Math.floor((e.clientX-b.left)*canvas.width/b.width),y=Math.floor((e.clientY-b.top)*canvas.height/b.height);
 const v=codes[4*(y*canvas.width+x)];
 if(boundary&&!backReview&&v!==64){$('state').textContent=v===128?'Ten piksel jest już w obszarze pomiaru.':'Punkt poza pasem kontrolnym.';return}
 if(!boundary&&v!==128){$('state').textContent=v===255?'Ten piksel jest już wykryty.':'Punkt poza obszarem pomiaru.';return}
 const points=answers[active]?.points||[];
 const p=source(rows[active],x,y);
 if(points.some(q=>q[0]===p[0]&&q[1]===p[1]))return;
 points.push(p);
 const answer={label:pointLabel,points};
 answers[active]=answer;store();draw()
};
function filter(){
 list=rows.map((r,i)=>i).filter(i=>rows[i].side===$('side').value&&(!$('type').value||rows[i].kind===$('type').value)&&(!$('card').value||rows[i].card===$('card').value));
 pos=0;show()
}
function resetCards(){
 $('card').replaceChildren(new Option('Wszystkie karty',''));
 for(const c of new Set(rows.filter(r=>r.side===$('side').value).map(r=>r.card)))$('card').add(new Option(c,c));
 filter()
}
$('side').onchange=resetCards;$('card').onchange=$('type').onchange=filter;
$('zoom').onchange=$('overlay').onchange=$('dim').onchange=window.onresize=draw;
$('prev').onclick=()=>{if(pos>0){pos--;show()}};
$('next').onclick=()=>{if(pos+1<list.length){pos++;show()}};
$('pending').onclick=()=>{const p=list.findIndex(i=>!answers[i]);if(p<0)return alert('Brak zaległych ocen dla tych filtrów.');pos=p;show()};
$('clear').onclick=()=>{if(active!==null){remember();answers[active]=null;store();draw()}};
$('save').onclick=()=>{
 finishStroke();
 const data={version:1,batch,items:rows.map(({original,marked,band,...meta},i)=>({...meta,answer:answers[i]}))};
 const a=document.createElement('a');a.download=backReview?'back_boundary_labels.json':boundary?'boundary_labels.json':'damage_labels.json';
 a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
};
$('load').onchange=async e=>{
 const file=e.target.files[0];if(!file)return;
 try{
  const data=JSON.parse(await file.text());
  if(data.version!==1||data.batch!==batch||!Array.isArray(data.items))throw Error();
  const a=data.items.map((v,i)=>{
   const {original,marked,band,...meta}=rows[i];
   if(!Object.keys(meta).every(k=>JSON.stringify(v[k])===JSON.stringify(meta[k])))throw Error();
   return v.answer
  });
  if(!valid(a))throw Error();
  if(answers.some(Boolean)&&!confirm('Zastąpić bieżące oceny zawartością pliku?'))return;
  finishStroke();answers=a;store();show()
 }catch{alert('Nieprawidłowy plik lub inna wersja raportu.')}finally{e.target.value=''}
};
progress();resetCards();
</script></body></html>"""


def _native_png(uri, rotated, mode):
    from base64 import b64decode
    from io import BytesIO

    prefix = "data:image/png;base64,"
    if not uri.startswith(prefix):
        raise ValueError("Expected embedded PNG")
    with Image.open(BytesIO(b64decode(uri[len(prefix):], validate=True))) as image:
        if image.format != "PNG" or image.mode != mode:
            raise ValueError("Wrong boundary image format")
        return np.rot90(np.asarray(image), -int(rotated))


def _painted_mask(item, answer, band):
    """Sparse positive annotations, never infer negatives from unpainted pixels."""
    x0, y0, x1, y1 = item["box"]
    mask = np.full(band.shape, 255, dtype=np.uint8)
    if answer is None:
        return "unanswered", mask
    label, points, zones = answer["label"], answer["points"], answer.get("zones", [])
    if (label not in ("clear", "uncertain", "missed") or not isinstance(points, list)
            or not isinstance(zones, list) or len(points) != len(zones)
            or (label == "missed") != bool(points)):
        raise ValueError("Invalid boundary answer")
    for (x, y), zone in zip(points, zones):
        if type(x) is not int or type(y) is not int or not (x0 <= x < x1 and y0 <= y < y1):
            raise ValueError("Point outside source crop")
        pos = y - y0, x - x0
        if mask[pos] != 255 or zone not in ("inside", "outside") or band[pos] != (
                128 if zone == "inside" else 64):
            raise ValueError("Duplicate point or zone mismatch")
        mask[pos] = 1 if zone == "inside" else 2
    return label, mask


def export_back_masks(review, labels, output, *, hold_out=(), seed=42):
    """Reconstruct native crops from the exact offline batch without running its JS."""
    import csv
    from random import Random
    from tempfile import TemporaryDirectory
    import cv2
    from card_grader.grading.grading_engine import REGIONS

    if output.exists():
        raise ValueError("Choose a new output directory")
    html = review.read_text(encoding="utf-8")
    rows, _ = json.JSONDecoder().raw_decode(html.partition("const rows=")[2])
    data = json.loads(labels.read_text(encoding="utf-8-sig"))
    batch = hashlib.sha256(json.dumps(rows, ensure_ascii=True, separators=(",", ":"),
                                      allow_nan=False).encode()).hexdigest()
    if (not rows or data.get("version") != 1 or data.get("batch") != batch
            or len(data["items"]) != len(rows)):
        raise ValueError("Labels and review batch do not match")
    cards = sorted({r["card"] for r in rows})
    reserved = set(hold_out)
    if not reserved.issubset(cards):
        raise ValueError("Unknown hold-out card")
    pool = sorted(set(cards) - reserved)
    Random(seed).shuffle(pool)
    folds = {card: i % 5 for i, card in enumerate(pool)}
    records, seen = [], set()
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        from pathlib import Path
        root = Path(tmp) / "dataset"
        for folder in ("images", "zones", "annotations"):
            (root / folder).mkdir(parents=True)
        for i, (row, item) in enumerate(zip(rows, data["items"])):
            card, kind, name = row["card"], row["kind"], row["region"]
            meta = {k: v for k, v in row.items() if k not in ("original", "band")}
            if (meta != {k: v for k, v in item.items() if k != "answer"}
                    or row["scope"] != "back_coverage" or row["side"] != "back"
                    or name not in REGIONS.get(kind, ()) or (card, name) in seen):
                raise ValueError(f"Invalid or duplicate region at index {i}")
            seen.add((card, name))
            image = _native_png(row["original"], row["rotated"], "RGB")
            band = _native_png(row["band"], row["rotated"], "L")
            x0, y0, x1, y1 = row["box"]
            if (band.shape != (y1-y0, x1-x0) or image.shape[:2] != band.shape
                    or not np.isin(band, (0, 64, 128, 255)).all()
                    or int((band == 255).sum()) != row["pixels"]):
                raise ValueError(f"Invalid crop or band at index {i}")
            label, mask = _painted_mask(item, item["answer"], band)
            # Contact is a diagnostic only. Connected brush marks are not verified defects.
            near = cv2.dilate((band == 255).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            record = dict(card_id=card, kind=kind, region=name, x0=x0, y0=y0, x1=x1, y1=y1,
                          fold=folds.get(card, ""), reserved=card in reserved, label=label,
                          detected_px=row["pixels"], inside_px=int((mask == 1).sum()),
                          outside_px=int((mask == 2).sum()),
                          touching_px=int(((mask != 255) & near).sum()))
            for folder, array in (("images", image), ("zones", band), ("annotations", mask)):
                record[folder] = f"{folder}/{i:05d}.png"
                Image.fromarray(array).save(root / record[folder])
            records.append(record)
        with (root / "regions.csv").open("x", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        summary = dict(batch=batch, seed=seed, cards=len(cards), reserved=sorted(reserved),
                       folds=min(5, len(pool)), regions=len(records),
                       annotations={"1": "marked_inside", "2": "marked_outside_needs_review",
                                    "255": "ignore_unlabeled_including_detector_hits"},
                       zones={"0": "excluded", "64": "outer_strip", "128": "measured",
                              "255": "unverified_detection"},
                       task="sparse_missed_whitening_review", negative_labels=False)
        (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        root.rename(output)
    return summary


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path

    parser = ArgumentParser(description="Export sparse back whitening annotations")
    for arg in ("review", "labels", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--hold-out", nargs="+", default=[])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        print(json.dumps(export_back_masks(**vars(args)), indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
