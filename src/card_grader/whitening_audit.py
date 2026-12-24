"""Replay v2 against a sparse 38.25 review. No annotation changes detection."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from card_grader.analysis import analyze_card
from card_grader.damage_regions import extract_damage_regions
from card_grader.edge_regions import extract_edge_regions
from card_grader.edge_whitening import detect_edge_whitening
from card_grader.whitening import detect_corner_whitening
from card_grader.images import load_image


def _stage(trace, pos):
    # Check late filters first: local V2 additions can bypass the baseline gate.
    for key in ("reflection", "slab_contrast", "slab_size", "slab_filter"):
        if key in trace and trace[key][pos]:
            return key
    if trace["raw"][pos]:
        return "baseline_size"
    if not trace["eligible"][pos]:
        return "local_rim_guard"
    if not trace["supported"][pos]:
        return "local_reference"
    if trace["micro_raw"][pos]:
        return "micro_size_or_join"
    if trace["weak"][pos]:
        return "weak_without_growth"
    return "local_colour"


def _png(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Invalid dataset path")
    with Image.open(path) as im:
        return np.asarray(im)


def _inspect(root, row, region, detected, trace):
    crop = region.crop
    zones = _png(root, row["zones"])
    labels = _png(root, row["annotations"])
    expected = np.where(detected, 255, np.where(region.analysis_mask, 128,
                        np.where(region.boundary_mask, 64, 0)))
    if (tuple(crop.bounds) != tuple(int(row[k]) for k in ("x0", "y0", "x1", "y1"))
            or not np.array_equal(crop.image, _png(root, row["images"]))
            or not np.array_equal(zones, expected)
            or labels.shape != zones.shape or not np.isin(labels, (1, 2, 255)).all()
            or np.any((labels == 1) & (zones != 128)) or np.any((labels == 2) & (zones != 64))
            or int((labels == 1).sum()) != int(row["inside_px"])
            or int((labels == 2).sum()) != int(row["outside_px"])
            or int(detected.sum()) != int(row["detected_px"])):
        raise ValueError(f"Replay mismatch: {row['card_id']} {row['region']}")
    for y, x in np.argwhere((labels != 255) | detected):
        pos = y, x
        group = "detected" if detected[pos] else "inside" if labels[pos] == 1 else "outside"
        record = dict(card_id=row["card_id"], kind=row["kind"], region=row["region"],
                      reserved=row["reserved"], fold=row["fold"], x=int(x+crop.bounds[0]),
                      y=int(y+crop.bounds[1]), group=group, stage=group,
                      baseline_gate=None, lightness_gain=None, saturation_drop=None)
        if group != "outside":
            low, sat = trace["low_light"][pos], trace["saturated"][pos]
            gate = ("both" if sat else "lightness") if low else ("saturation" if sat else "pass")
            if bool(trace["raw"][pos]) != (gate == "pass"):
                raise ValueError("Baseline trace mismatch")
            record.update(baseline_gate=gate, lightness_gain=round(float(trace["delta_l"][pos]), 3),
                          saturation_drop=round(float(trace["delta_s"][pos]), 3))
            if group == "inside":
                record["stage"] = _stage(trace, pos)
        yield record


def _summary(records):
    inside = [r for r in records if r["group"] == "inside"]
    result = dict(counts=Counter(r["group"] for r in records),
                  stages=Counter(r["stage"] for r in inside),
                  baseline_gates=Counter(r["baseline_gate"] for r in inside))
    for group in ("inside", "detected"):
        rows = [r for r in records if r["group"] == group]
        if rows:
            result[group] = {key: median(r[key] for r in rows)
                             for key in ("lightness_gain", "saturation_drop")}
    return result


def audit(dataset, metadata, images_root, output):
    if output.exists():
        raise ValueError("Choose a new output directory")
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        paths = {}
        for r in csv.DictReader(stream):
            if r["card_id"] in paths:
                raise ValueError("Duplicate card in metadata")
            paths[r["card_id"]] = images_root / r["back_path"]
    with (dataset / "regions.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    info = json.loads((dataset / "summary.json").read_text(encoding="utf-8"))
    cards = sorted({r["card_id"] for r in rows})
    if (len(rows) != info["regions"] or len(cards) != info["cards"] or not cards
            or len({(r["card_id"], r["region"]) for r in rows}) != len(rows)):
        raise ValueError("Missing or repeated regions")
    records, filters = [], []
    for card in cards:
        path = paths[card]
        report = analyze_card(path, None, side="back", whitening_enabled=True, edge_whitening=True)
        matrix = np.asarray(report["homography"])
        image = load_image(path)
        slab = report["capture_type"] == "slab"
        regions = dict(corners=extract_damage_regions(image, matrix, blue_slab=slab),
                       edges=extract_edge_regions(image, matrix))
        for row in rows:
            if row["card_id"] != card:
                continue
            if row["reserved"] != str(card in info["reserved"]):
                raise ValueError("Inconsistent hold-out group")
            name = row["region"]
            region = regions[row["kind"]][name]
            trace = {}
            options = dict(version="v2", slab=slab, layout="blue", trace=trace)
            if row["kind"] == "edges":
                result = detect_edge_whitening(region, matrix, name,
                                               geometry_status=report["geometry_status"], **options)
            else:
                result = detect_corner_whitening(region, **options)
            if result.metrics["status"] != "measured":
                raise ValueError(f"Unmeasured region: {card} {name}")
            pixels = list(_inspect(dataset, row, region, result.mask, trace))
            records.extend(pixels)
            counts = dict(card_id=card, kind=row["kind"], region=name, reserved=row["reserved"],
                          label=row["label"], detected_px=int(result.mask.sum()))
            for key in ("slab_contrast", "slab_size", "reflection"):
                counts[key + "_px"] = int(trace[key].sum()) if key in trace else 0
                counts[key + "_marked_px"] = sum(r["stage"] == key for r in pixels)
            filters.append(counts)
    summary = dict(batch=info["batch"], verified_regions=len(rows))
    for group, reserved in (("main", "False"), ("reserved", "True")):
        subset = [r for r in records if r["reserved"] == reserved]
        summary[group] = {kind: _summary([r for r in subset if r["kind"] == kind])
                          for kind in ("edges", "corners")}
        summary[group]["both"] = _summary(subset)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "filters.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(filters[0]))
        writer.writeheader()
        writer.writerows(filters)
    with (output / "pixels.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["card_id", "kind", "region", "reserved",
            "fold", "x", "y", "group", "stage", "baseline_gate", "lightness_gain", "saturation_drop"])
        writer.writeheader()
        writer.writerows(records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("dataset", "metadata", "images-root", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    try:
        print(json.dumps(audit(**vars(parser.parse_args()))["main"]["both"], indent=2))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
