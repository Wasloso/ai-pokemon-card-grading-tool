"""Offline BGS corner analysis. Human review flags are partial evidence, not ground truth."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image

from card_grader.calibration_dataset import _spearman
from card_grader.edge_calibration import _metrics, _models, _predict
from card_grader.grading_engine import REGIONS
from card_grader.regions import CornerRegion


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _compare(cards):
    # Exclude reserved cards before fitting thresholds. Both predictors see
    # identical training cards, never the subgrade of the held-out card.
    keys = ("damage_ratio", "mean_worn")
    if len(cards) < 5 or len({c["card_id"] for c in cards}) != len(cards):
        raise ValueError("Need at least five distinct eligible cards")
    folds = []
    for i, card in enumerate(cards):
        model = _models(cards[:i] + cards[i+1:], keys)
        _, grades = _predict(model, card, keys)
        cv, ai = grades.values()
        folds.append(dict(**card, whitening=cv, wear=ai, average=(cv + ai) / 2))
    return folds, {k: _metrics(folds, k) for k in ("whitening", "wear", "average")}


def _reviews(path):
    labels = {}
    for r in json.loads(path.read_text(encoding="utf-8-sig"))["items"]:
        if r["side"] == "back" and r["kind"] == "corners":
            key = r["card"], r["region"], tuple(r["box"]), r["pixels"]
            if key in labels:
                raise ValueError("Ambiguous reviewed component")
            labels[key] = (r["answer"] or {}).get("label")
    return labels


def _load(root, rel):
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Invalid crop path")
    with Image.open(path) as im:
        return np.asarray(im)


def audit(dataset, damage, reviews, output, predictor):
    if output.exists():
        raise ValueError("Choose a new output directory")
    info = json.loads((dataset / "summary.json").read_text(encoding="utf-8"))
    labels = _reviews(reviews)
    ref = {}
    for r in _read(damage):
        if r["kind"] == "corners":
            if r["card_id"] in ref:
                raise ValueError("Duplicate BGS card")
            ref[r["card_id"]] = r
    grouped = {}
    for row in _read(dataset / "regions.csv"):
        if row["kind"] != "corners":
            continue
        card, name = row["card_id"], row["region"]
        group = grouped.setdefault(card, {})
        if name in group or row["reserved"] != str(card in info["reserved"]):
            raise ValueError("Duplicate region or inconsistent hold-out flag")
        group[name] = row
    if len(grouped) != info["cards"]:
        raise ValueError("Missing card crops")
    corners, cards = [], []
    for card, rows in sorted(grouped.items()):
        if set(rows) != set(REGIONS["corners"]):
            raise ValueError(f"Incomplete corner set for {card}")
        crops, evidence = {}, {}
        reserved = card in info["reserved"]
        for name, row in rows.items():
            box = tuple(int(row[k]) for k in ("x0", "y0", "x1", "y1"))
            x0, y0, x1, y1 = box
            rgb = _load(dataset, row["images"])
            hits = _load(dataset, row["zones"]) == 255
            if (rgb.shape != (y1-y0, x1-x0, 3) or hits.shape != rgb.shape[:2]
                    or int(hits.sum()) != int(row["detected_px"])):
                raise ValueError(f"Invalid crop for {card} {name}")
            # Only the RGB crop is used for model input. Clipping and geometry
            # metadata affect warning text only, not the classifier.
            crops[name] = CornerRegion(rgb, box, False)
            matched = []
            for x, y, w, h, n in cv2.connectedComponentsWithStats(
                    hits.astype(np.uint8), connectivity=8)[2][1:]:
                bbox = (x0+x, y0+y, x0+x+w, y0+y+h)
                matched.append(labels.get((card, name, bbox, n)))
            evidence[name] = matched
        result = predictor.predict(crops, geometry_status="needs_review")
        probs = []
        for name, row in rows.items():
            p = float(result["regions"][name]["worn_probability"])
            if not 0 <= p <= 1:
                raise ValueError("Invalid wear score")
            probs.append(p)
            corners.append(dict(card_id=card, region=name, reserved=reserved,
                worn_probability=p, worn=p > .5, detected=int(row["detected_px"]) > 0,
                reviewed_wear="wear" in evidence[name], unmatched=evidence[name].count(None),
                inside_px=int(row["inside_px"]), outside_px=int(row["outside_px"]),
                review=row["label"]))
        r = ref[card]
        if not reserved and r["metrics_complete"] == "True" and r["estimate_status"] == "estimated":
            ratio, grade = float(r["damage_ratio"]), float(r["subgrade_actual"])
            if not 0 <= ratio <= 1 or not 1 <= grade <= 10 or r["complete_regions"] != "8":
                raise ValueError("Invalid paired measurements")
            cards.append(dict(card_id=card, actual=grade, damage_ratio=ratio,
                              mean_worn=mean(probs), max_worn=max(probs)))
    folds, metrics = _compare(cards)
    summary = dict(batch=info["batch"], model=result["model"], color_mode=result["color_mode"],
                   threshold=.5, calibrated=False, reserved=info["reserved"], loo=metrics,
                   rho_vs_subgrade={k: _spearman([c[k] for c in cards], [c["actual"] for c in cards])
                                    for k in ("damage_ratio", "mean_worn", "max_worn")})
    for key, held in (("main", False), ("held_out", True)):
        subset = [r for r in corners if r["reserved"] == held]
        summary[key] = {}
        for label, group in (
                ("all", subset),
                ("reviewed_detection", [r for r in subset if r["reviewed_wear"]]),
                ("missed_only", [r for r in subset if not r["detected"] and r["review"] == "missed"]),
                ("missed_inside", [r for r in subset if not r["detected"] and r["inside_px"]]),
                ("no_evidence", [r for r in subset if not r["detected"] and r["review"] == "clear"])):
            summary[key][label] = dict(n=len(group), worn=sum(r["worn"] for r in group))
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("corners.csv", corners), ("cards_loo.csv", folds)):
        with (output / name).open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    from card_grader.wear_inference import CornerWearPredictor
    parser = ArgumentParser(description=__doc__)
    for key in ("dataset", "damage", "reviews", "model", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    predictor = CornerWearPredictor(args.model, device=args.device)
    print(json.dumps(audit(args.dataset, args.damage, args.reviews, args.output, predictor), indent=2))
