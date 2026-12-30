import argparse
import base64
import csv
import html
import json
import math
from collections import defaultdict
from pathlib import Path

SCORES = ("original", "missed_only_grayscale", "missed_only_rgb")
CORNERS = ("top_left", "top_right", "bottom_left", "bottom_right")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def candidates(scores, dataset):
    info, batch = [json.loads((root / "summary.json").read_text(encoding="utf-8"))
                   for root in (scores, dataset)]
    if info["batch"] != batch["batch"] or info["reserved"] != batch["reserved"]:
        raise ValueError("Wrong batch or exclusions")
    source = {}
    for r in read_csv(dataset / "regions.csv"):
        if r["kind"] != "corners" or r["card_id"] in batch["reserved"]:
            continue
        key = r["card_id"], r["region"]
        if key in source or r["reserved"] != "False" or key[1] not in CORNERS:
            raise ValueError("Invalid source corner")
        source[key] = r
    rows = read_csv(scores / "corners_oof.csv")
    if len(rows) != info["corners"] or len(rows) != 4 * info["cards"]:
        raise ValueError("Incomplete scores")
    cards, folds = defaultdict(list), {}
    for row in rows:
        c = row["card_id"]
        src = source.pop((c, row["region"]), None)
        if src is None or any(row[k] != src[k if k != "image" else "images"]
                              for k in ("fold", "image", "detected_px")):
            raise ValueError("Inconsistent OOF row")
        if folds.setdefault(c, row["fold"]) != row["fold"]:
            raise ValueError("Card crosses folds")
        if int(row["detected_px"]) > 0:
            continue
        if row["group"] != {"missed": "missed", "clear": "control"}.get(src["label"]):
            raise ValueError("Inconsistent no-hit label")
        item = {k: row[k] for k in ("card_id", "region", "fold", "group", "image")}
        for name in SCORES:
            item[name] = float(row[name])
            if not 0 <= item[name] <= 1:
                raise ValueError("Invalid OOF probability")
        cards[c].append(item)
    if source or len(folds) != info["cards"] or not cards:
        raise ValueError("Incomplete batch")
    return info, cards


def evaluate(cards, chosen):
    # Uniform sampling without replacement, matching the exact workload per card.
    expected = 0.
    distribution = [1.]
    hits = count = mixed = mixed_hits = 0
    for card, rows in cards.items():
        n = len(rows)
        m = sum(r["group"] == "missed" for r in rows)
        picked = [r for r in rows if (card, r["region"]) in chosen]
        k = len(picked)
        h = sum(r["group"] == "missed" for r in picked)
        count += k
        hits += h
        expected += k*m/n
        if 0 < m < n:
            mixed += k
            mixed_hits += h
        probs = [math.comb(m, j)*math.comb(n-m, k-j)/math.comb(n, k) for j in range(k+1)]
        updated = [0.] * (len(distribution)+k)
        for i, p in enumerate(distribution):
            for j, q in enumerate(probs):
                updated[i+j] += p*q
        distribution = updated
    return dict(selected=count, missed_hits=hits, control_alerts=count-hits,
                matched_random_expected=expected, gain=hits-expected,
                random_probability_at_least_as_many=min(1., sum(distribution[hits:])),
                mixed_selected=mixed, mixed_hits=mixed_hits)


def compare(cards):
    # A position-only reference learned without the held-out fold.
    for rows in cards.values():
        for r in rows:
            other = [x for group in cards.values() for x in group
                     if x["fold"] != r["fold"] and x["region"] == r["region"]]
            r["position"] = (1 + sum(x["group"] == "missed" for x in other))/(2+len(other))
    result = {}
    for field in (*SCORES, "position"):
        for limit in (1, 2):
            chosen = set()
            for card, rows in cards.items():
                ordered = sorted(rows, key=lambda x: (-x[field], x["region"]))
                for r in ordered[:limit]:
                    chosen.add((card, r["region"]))
            result[f"{field}_top{limit}"] = evaluate(cards, chosen)
    for cutoff in (.50, .60, .70, .75):
        chosen = {(card, r["region"]) for card, rows in cards.items()
                  for r in rows if r["missed_only_rgb"] >= cutoff}
        result[f"rgb_ge_{cutoff:.2f}"] = evaluate(cards, chosen)
    return result


def gallery(dataset, rows):
    regions = dict(top_left="górny lewy", top_right="górny prawy",
                   bottom_left="dolny lewy", bottom_right="dolny prawy")
    tiles = []
    for r in rows:
        path = (dataset / r["image"]).resolve()
        if not path.is_relative_to(dataset.resolve()) or path.suffix.lower() != ".png":
            raise ValueError("Invalid image reference")
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        tag = "Zgłoszone pominięcie" if r["group"] == "missed" else "Kontrola"
        tiles.append(f"""<article data-score="{r['missed_only_rgb']}" data-group="{r['group']}" data-rgb="{r['rank_rgb']}" data-gray="{r['rank_gray']}" data-position="{r['rank_position']}">
        <b>{html.escape(r['card_id'])}</b> · {regions[r['region']]}
        <img alt="Narożnik karty" src="data:image/png;base64,{data}">
        <div>RGB {r['missed_only_rgb']:.3f} · szarość {r['missed_only_grayscale']:.3f}</div>
        <div>Pozycja w rankingu<br>RGB #{r['rank_rgb']} · szarość #{r['rank_gray']} · miejsce #{r['rank_position']}</div>
        <small>{tag}</small></article>""")
    return """<!doctype html><html lang="pl"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>BGS · Ponowna kontrola</title>
    <style>body{background:#101718;color:#f6faf8;font:16px system-ui;margin:4vw}
    main{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:16px}
    article{padding:16px;border:1px solid #405352;border-radius:12px;background:#1a2526}
    img{display:block;width:100%;height:230px;object-fit:contain;margin:12px auto}
    small,b{color:#7fe8c4}article[data-group=control] small{color:#ffd194}
    label{display:inline-block;margin:8px 18px 20px 0}p{max-width:76ch;color:#bed1cf}
    </style><h1>Rewersy BGS · Ponowna kontrola</h1>
    <p>Wycinki bez trafienia detektora. Wynik RGB służy do ustalenia kolejności.
    Kontrola oznacza brak zgłoszenia, a stan narożnika pozostaje niepotwierdzony.
    Zdjęcia są powiększone.</p>
    <label>Pierwsze wskazanie na karcie <select id="method">
    <option value="rgb">RGB</option><option value="gray">Skala szarości</option>
    <option value="position">Położenie narożnika</option><option value="">Wszystkie wycinki</option>
    </select></label>
    <label><input id="control" type="checkbox"> Tylko kontrolne</label>
    <label><input id="high" type="checkbox"> RGB ≥ 0,70</label>
    <strong id="count"></strong><main>""" + "".join(tiles) + """</main>
    <script>function update(){let n=0; const on=id=>document.getElementById(id).checked;
    for(const a of document.querySelectorAll('article')){
    const method=document.getElementById('method').value;
    a.hidden=(method!==''&&a.dataset[method]!=='1')||(on('control')&&a.dataset.group!=='control')
    ||(on('high')&&Number(a.dataset.score)<.7);
    if(!a.hidden)n++} document.getElementById('count').textContent='Widoczne wycinki · '+n}
    document.addEventListener('change',update);update()</script></html>"""


def run(scores, dataset, output):
    info, cards = candidates(scores, dataset)
    policies = compare(cards)
    table = []
    for card, rows in sorted(cards.items()):
        for name, field in (("gray", "missed_only_grayscale"), ("position", "position")):
            for rank, item in enumerate(sorted(rows, key=lambda x: (-x[field], x["region"])), 1):
                item["rank_" + name] = rank
        for i, r in enumerate(sorted(rows, key=lambda x: (-x["missed_only_rgb"], x["region"])), 1):
            table.append(dict(**r, rank_rgb=i))
    summary = dict(batch=info["batch"], reserved=info["reserved"], cards=len(cards),
                   candidates=len(table), controls_verified=False,
                   missed=sum(r["group"] == "missed" for r in table),
                   mixed_cards=sum(len({r["group"] for r in rows}) == 2 for rows in cards.values()),
                   exploratory=True, policies=policies)
    page = gallery(dataset, table)
    output.mkdir(parents=True, exist_ok=False)
    (output / "review.html").write_text(page, encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "queue.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "dataset", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
