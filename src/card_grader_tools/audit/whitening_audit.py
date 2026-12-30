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
from card_grader.damage.damage_regions import extract_damage_regions
from card_grader.damage.edge_regions import extract_edge_regions
from card_grader.damage.edge_whitening import detect_edge_whitening
from card_grader.damage.whitening import detect_corner_whitening
from card_grader.vision.images import load_image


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


def _recovery_masks(rgb, detected, trace):
    """Offline blue-slab experiment. Only reconsider the contrast gate."""
    import cv2
    from card_grader.damage.whitening import _components

    rejected = trace.get("slab_contrast", np.zeros_like(detected))
    # Evaluate geometry before clipping a streak to its bright tip.
    full = detected | trace["slab_filter"] | trace["reflection"]
    _, labels, stats, _ = cv2.connectedComponentsWithStats(full.astype(np.uint8), connectivity=8)
    width, height, area = stats[:, 2:].T
    span = np.maximum(width, height)
    thin = (span >= 8) & ((area <= 2 * span) | (span > 3 * np.minimum(width, height)))
    compact = (~thin & (area >= 2) & (span <= 8) & (area >= .45 * width * height)
               & (span <= 2.5 * np.minimum(width, height)))
    white = rgb.min(axis=2).astype(np.float32)
    value = rgb.max(axis=2).astype(np.float32)
    eligible = (rejected & ~thin[labels] & ~trace["reflection"] & ~detected
                & (white >= .72 * value) & (trace["delta_l"] >= 14))
    neighbor = cv2.dilate(detected.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    adjacent = eligible & neighbor
    # Require a neutral peak and two connected pixels for an isolated chip.
    peak = eligible & compact[labels] & (white >= .82 * value) & (trace["delta_l"] >= 20)
    isolated = _components(peak, 2)
    return dict(adjacent=adjacent, compact=isolated, combined=adjacent | isolated)


def _experiment(rows, damage, reserved):
    from card_grader_tools.calibration.edge_calibration import FEATURES, _models, _predict, _metrics
    from card_grader.grading.grading_engine import REGIONS
    from card_grader_tools.calibration.bgs_validation import _EDGE_LIMITS, _CORNER_RATIO

    reference = {}
    with damage.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            key = r["card_id"], r["kind"]
            if key in reference:
                raise ValueError("Duplicate BGS measurement")
            reference[key] = r
    variants = ("baseline", "adjacent", "compact", "combined")
    report, predictions = {}, []
    for group, held in (("main", False), ("reserved", True)):
        report[group] = {}
        for variant in variants:
            subset = [r for r in rows if r["variant"] == variant and (r["card_id"] in reserved) == held]
            report[group][variant] = dict(
                added=sum(r["added"] for r in subset),
                marked=sum(r["marked"] for r in subset),
                marked_cards=len({r["card_id"] for r in subset if r["marked"]}),
                clear_px=sum(r["added"] for r in subset if r["label"] == "clear"),
                clear_regions=sum(r["added"] > 0 and r["label"] == "clear" for r in subset))
    report["subgrades"] = {}
    for kind in REGIONS:
        features = FEATURES if kind == "edges" else ("damage_ratio",)
        grouped = {}
        for row in rows:
            if row["kind"] == kind:
                grouped.setdefault((row["card_id"], row["variant"]), []).append(row)
        scores = []
        for card in sorted({k[0] for k in grouped}):
            ref = reference[card, kind]
            if card in reserved or ref["metrics_complete"] != "True" or ref["estimate_status"] != "estimated":
                continue
            entry = dict(card_id=card, kind=kind, actual=float(ref["subgrade_actual"]))
            for variant in variants:
                parts = grouped[card, variant]
                if {p["region"] for p in parts} != set(REGIONS[kind]):
                    raise ValueError("Incomplete back regions")
                values = {}
                for key in ("damage_area_mm2", "evaluated_area_mm2", "component_count", "damaged_length_mm"):
                    if kind == "corners" and key == "damaged_length_mm":
                        continue
                    back = sum(p[key] for p in parts)
                    if variant == "baseline" and not np.isclose(back, float(ref["back_" + key]), atol=1e-8):
                        raise ValueError(f"Stale BGS export for {card} {kind} {key}")
                    values[key] = float(ref["front_" + key]) + back
                values["damage_ratio"] = values["damage_area_mm2"] / values["evaluated_area_mm2"]
                entry[variant] = dict(actual=entry["actual"], **values)
            scores.append(entry)
        if len(scores) < 5:
            raise ValueError("Need five eligible non-reserved cards per criterion")
        outcomes = [dict(card_id=r["card_id"], kind=kind, actual=r["actual"]) for r in scores]
        for variant in variants:
            cards = [r[variant] for r in scores]
            for i, card in enumerate(cards):
                model = _models(cards[:i] + cards[i+1:], features)
                outcomes[i][variant] = _predict(model, card, features)[0]
                outcomes[i]["fixed_" + variant] = (
                    median(9 if card[k] <= v else 8 for k, v in _EDGE_LIMITS.items())
                    if kind == "edges" else 9 if card["damage_ratio"] <= _CORNER_RATIO else 8)
        report["subgrades"][kind] = {key: _metrics(outcomes, key)
                                     for v in variants for key in (v, "fixed_" + v)}
        predictions.extend(outcomes)
    return report, predictions


def audit(dataset, metadata, images_root, output, *, compare_slab=None):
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
    records, filters, experiments = [], [], []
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
            if compare_slab:
                from card_grader.damage.damage_metrics import measure_damage
                if not slab:
                    raise ValueError("Slab comparison requires slab captures")
                painted = _png(dataset, row["annotations"]) == 1
                variants = dict(baseline=np.zeros_like(result.mask),
                                **_recovery_masks(region.crop.image, result.mask, trace))
                for variant, added in variants.items():
                    metrics = measure_damage(region, result.mask | added, region.analysis_mask, matrix, name)
                    if metrics["status"] != "measured":
                        raise ValueError(f"Missing damage metrics for {card} {name}")
                    experiments.append(dict(card_id=card, kind=row["kind"], region=name,
                        variant=variant, label=row["label"], reserved=row["reserved"],
                        added=int(added.sum()), marked=int((added & painted).sum()),
                        **{k: metrics[k] for k in ("damage_area_mm2", "evaluated_area_mm2",
                                                   "component_count", "damaged_length_mm")}))
    summary = dict(batch=info["batch"], verified_regions=len(rows))
    for group, reserved in (("main", "False"), ("reserved", "True")):
        subset = [r for r in records if r["reserved"] == reserved]
        summary[group] = {kind: _summary([r for r in subset if r["kind"] == kind])
                          for kind in ("edges", "corners")}
        summary[group]["both"] = _summary(subset)
    if compare_slab:
        summary["experiment"], predictions = _experiment(experiments, compare_slab, set(info["reserved"]))
    output.mkdir(parents=True, exist_ok=False)
    if compare_slab:
        for name, table in (("slab_regions.csv", experiments), ("slab_loo.csv", predictions)):
            with (output / name).open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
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
    parser.add_argument("--compare-slab", type=Path, help="Paired bgs_damage.csv for offline recovery trials")
    for key in ("dataset", "metadata", "images-root", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    try:
        print(json.dumps(audit(**vars(parser.parse_args()))["main"]["both"], indent=2))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
