"""Offline inspection of front whitening candidates in source pixel coordinates."""
from base64 import b64encode
from html import escape
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from card_grader.vision.images import load_image


def _png(image):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def review_items(card_id, source, directory, report):
    image = None
    for kind, key in (("corners", "whitening"), ("edges", "edge_whitening")):
        for name, entry in report.get(key, {}).get("regions", {}).items():
            components = entry.get("damage_metrics", {}).get("components") or []
            if not components:
                continue
            if image is None:
                image = load_image(source)
            with Image.open(directory / entry["mask"]) as file:
                mask = np.asarray(file.convert("L")) > 0
            _, labels, _, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            bounds = entry["bounds"] if kind == "edges" else report["regions"][name]["bounds"]
            left, top, right, bottom = bounds
            if labels.shape != (bottom - top, right - left):
                raise ValueError("Mask dimensions do not match the source crop")
            for component in components:
                ident = component["id"]
                y, x = np.where(labels == ident)
                x, y = x + left, y + top
                box = component["source_bounds"]
                if (len(x) != component["candidate_pixels"] or not len(x)
                        or [x.min(), y.min(), x.max()+1, y.max()+1] != list(box)):
                    raise ValueError("Mask and component coordinates disagree")
                # Keep enough context outside the card to see plastic and glare.
                size = max(96, box[2]-box[0]+40, box[3]-box[1]+40)
                x0 = max(0, min((box[0]+box[2]-size)//2, image.shape[1]-size))
                y0 = max(0, min((box[1]+box[3]-size)//2, image.shape[0]-size))
                crop = image[y0:y0+size, x0:x0+size]
                marked = crop.copy()
                marked[y-y0, x-x0] = (255, 0, 100)
                yield dict(card=card_id, kind=kind, region=name, component=ident,
                           layout=report["layout_assessment"]["candidate"], box=box,
                           pixels=len(x), area=component["area_mm2"],
                           original=_png(crop), marked=_png(marked))


def write_review(path, items, total):
    with path.open("x", encoding="utf-8") as out:
        out.write(_HEADER)
        out.write(f'<p>{total} frontów · {len(set(i["card"] for i in items))} ze wskazaniami'
                  f' · {len(items)} obszarów</p><main>')
        for row in items:
            card = escape(row["card"], quote=True)
            kind = row["kind"]
            region = escape(row["region"])
            layout = escape(str(row["layout"]))
            out.write(f'''<article data-card="{card}" data-kind="{kind}" data-region="{region}"
 data-id="{row['component']}" data-box="{','.join(map(str, row['box']))}">
<h2>{card} · {region} #{row['component']}</h2>
<p>{layout} · {row['pixels']} px · {row['area']:.4f} mm²</p>
<div><figure><img alt="Oryginał" src="{row['original']}"><figcaption>Oryginał</figcaption></figure>
<figure><img alt="Maska" src="{row['marked']}"><figcaption>Maska detektora</figcaption></figure></div>
<label>Ocena <select><option value="">Do sprawdzenia</option>
<option value="wear">Widoczne zużycie</option><option value="foil">Wzór lub folia</option>
<option value="reflection">Odblask lub slab</option><option value="uncertain">Niepewne</option>
<option value="other">Inny artefakt</option></select></label></article>''')
        out.write(_FOOTER)


_HEADER = """<!doctype html><html lang="pl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>BGS · Fronty</title>
<style>
body{background:#10181d;color:#eef6fa;font:16px system-ui;margin:3vw auto;width:94%;max-width:1450px}
h1{font-size:27px}h2{font-size:17px;margin:0}p,figcaption{color:#bad0d8;font-size:14px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,510px),1fr));gap:16px}
article{background:#19262d;padding:18px;border:1px solid #34454f;border-radius:12px}
div{display:flex;gap:8px}figure{margin:0;flex:1;min-width:0}img{width:100%;image-rendering:pixelated}
select,button{padding:9px;background:#23363d;color:white;border:1px solid #55727d;border-radius:6px;margin:5px}
button{color:#7aefcf;cursor:pointer}nav{background:#10181d;position:sticky;top:0;padding:6px 0}
</style><body><h1>BGS · Wybielenia na froncie</h1>
<p>Różowy kolor wskazuje piksele jednego wykrycia. Widok obejmuje tylko wykryte obszary.
Oceny znikną po odświeżeniu strony. Przed zamknięciem pobierz je jako JSON.</p>
<nav><select id="filter" aria-label="Rodzaj"><option value="">Wszystkie</option>
<option value="edges">Krawędzie</option><option value="corners">Narożniki</option></select>
<button id="save">Pobierz oceny</button> <span id="progress"></span></nav>"""

_FOOTER = """</main><script>
const cards = [...document.querySelectorAll('article')];
const filter = document.querySelector('#filter');
function update(){
  cards.forEach(c=>c.hidden=!!filter.value && filter.value!==c.dataset.kind);
  document.querySelector('#progress').textContent =
    cards.filter(c=>c.querySelector('select').value).length+' / '+cards.length+' ocenionych';
}
document.addEventListener('change', update);
update();
document.querySelector('#save').onclick = () => {
  const data = cards.map(c=>({...c.dataset,box:c.dataset.box.split(',').map(Number),
    side:'front',label:c.querySelector('select').value || null}));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.download = 'front_labels.json'; a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
</script></body></html>"""
