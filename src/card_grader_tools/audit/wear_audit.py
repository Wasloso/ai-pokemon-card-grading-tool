"""Offline BGS corner analysis. Human review flags are partial evidence, not ground truth."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image

from card_grader_tools.calibration.calibration_dataset import _spearman
from card_grader_tools.calibration.edge_calibration import _metrics, _models, _predict
from card_grader.grading.grading_engine import REGIONS
from card_grader.vision.regions import CornerRegion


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


# Exploratory cutoffs only. "Clear" means no reported omission and no
# detection; it is not a verified clean corner.
_CUTOFFS = tuple(i / 20 for i in range(1, 20))


def _evidence(row):
    if row["reviewed_wear"] == "True":
        return "reviewed"
    if row["detected"] == "False":
        return {"missed": "missed", "clear": "control"}.get(row["review"], "unknown")
    return "unknown"


def _rates(rows, decision):
    positives = [r for r in rows if r["group"] in ("reviewed", "missed")]
    controls = [r for r in rows if r["group"] == "control"]
    if not positives or not controls:
        raise ValueError("Both reported wear and control corners are needed")
    hits = sum(decision(r) for r in positives)
    alerts = sum(decision(r) for r in controls)
    return dict(reported_total=len(positives), reported_worn=hits, control_total=len(controls),
                control_worn=alerts, rate_gap=hits/len(positives) - alerts/len(controls))


def _select(rows, held_out):
    train = [r for r in rows if r["card_id"] != held_out]
    def objective(t):
        gap = _rates(train, lambda r: r["score"] > t)["rate_gap"]
        return round(gap, 12), -round(abs(t-.5), 10), t
    return max(_CUTOFFS, key=objective)


def _auc(rows):
    pos = np.array([r["score"] for r in rows if r["group"] in ("reviewed", "missed")])
    neg = np.array([r["score"] for r in rows if r["group"] == "control"])
    if not pos.size or not neg.size:
        return None
    diff = pos[:, None] - neg
    return float((np.count_nonzero(diff > 0) + .5*np.count_nonzero(diff == 0)) / diff.size)


def threshold_audit(scores, output):
    """Reuse the frozen 38.28 scores, excluding reserved cards before selection."""
    if output.exists():
        raise ValueError("Choose a new output directory")
    info = json.loads((scores / "summary.json").read_text(encoding="utf-8"))
    rows, seen = [], set()
    for row in _read(scores / "corners.csv"):
        key = row["card_id"], row["region"]
        score = float(row["worn_probability"])
        if (not key[0] or key in seen or key[1] not in REGIONS["corners"] or not 0 <= score <= 1
                or row["reserved"] != str(key[0] in info["reserved"])
                or row["worn"] != str(score > info["threshold"])
                or any(row[k] not in ("True", "False") for k in ("detected", "reviewed_wear"))):
            raise ValueError(f"Invalid corner score: {key}")
        seen.add(key)
        if row["reserved"] == "False":
            rows.append(dict(card_id=key[0], region=key[1], score=score,
                             group=_evidence(row), original_worn=row["worn"] == "True"))
    cards = sorted({r["card_id"] for r in rows})
    if len(cards) < 3 or len(rows) != len(cards)*4:
        raise ValueError("Expected complete four-corner groups")
    sweep = []
    for t in _CUTOFFS:
        record = dict(threshold=t, **_rates(rows, lambda r: r["score"] > t))
        for group in ("reviewed", "missed", "unknown"):
            subset = [r for r in rows if r["group"] == group]
            record[group + "_total"] = len(subset)
            record[group + "_worn"] = sum(r["score"] > t for r in subset)
        sweep.append(record)
    by_card = {c: [r for r in rows if r["card_id"] == c] for c in cards}
    thresholds = {c: _select(rows, c) for c in cards}
    for r in rows:
        r["held_out_threshold"] = thresholds[r["card_id"]]
        r["held_out_worn"] = r["score"] > r["held_out_threshold"]
    # Preserve within-card dependence in the uncertainty estimate.
    rng = np.random.default_rng(42)
    draws = [_auc([r for c in rng.choice(cards, len(cards)) for r in by_card[c]])
             for _ in range(2000)]
    valid = [a for a in draws if a is not None]
    summary = dict(batch=info["batch"], model=info["model"], color_mode=info["color_mode"],
                   cards=len(cards), corners=len(rows), excluded_cards=info["reserved"],
                   proxy_labels_only=True, proxy_auc=_auc(rows), bootstrap_valid=len(valid),
                   proxy_auc_ci95=np.quantile(valid, [.025, .975]).tolist() if len(valid) >= 1900 else None,
                   original_threshold=info["threshold"], original=_rates(rows, lambda r: r["original_worn"]),
                   held_out=_rates(rows, lambda r: r["held_out_worn"]),
                   position={k: sum(r["original_worn"] for r in rows if r["region"] == k)
                             for k in REGIONS["corners"]})
    output.mkdir(parents=True, exist_ok=False)
    for name, table in (("thresholds.csv", sweep), ("corner_decisions.csv", rows)):
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


# Number of counterclockwise turns needed to put the physical corner at upper left.
_TURNS = {"top_left": 0, "top_right": 1, "bottom_right": 2, "bottom_left": 3}
_VIEWS = ("original", "rotate90", "rotate180", "rotate270",
          "mirror", "mirror90", "mirror180", "mirror270", "neutral_margin")


def _views(rgb, zones, region):
    if (rgb.shape != (*zones.shape, 3) or zones.ndim != 2 or not (zones >= 128).any()
            or not np.isin(zones, [0, 64, 128, 255]).all()):
        raise ValueError("Invalid crop or measurement zones")
    # Change only the exterior visible before the first tagged pixel, retaining
    # the complete uncertain rim (64) and the original card interior.
    turns = _TURNS[region]
    z = np.rot90(zones, turns)
    outside = np.zeros_like(z, dtype=bool)
    for axis in (0, 1):
        outside |= (~np.logical_or.accumulate(z != 0, axis=axis)
                    & np.any(z != 0, axis=axis, keepdims=True))
    neutral = rgb.copy()
    neutral[np.rot90(outside, -turns)] = 127
    return [np.ascontiguousarray(np.rot90(base, k))
            for base in (rgb, np.fliplr(rgb)) for k in range(4)] + [neutral]


_INPUTS = ("original", "normalize", "clahe", "histogram", "resolution")


def _training_profile(manifest, model):
    import hashlib
    metrics = json.loads((model / "metrics.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if digest != metrics["manifest_sha256"] or digest != metrics["feature_metadata"]["manifest_sha256"]:
        raise ValueError("Wrong training manifest")
    stats = []
    hist = np.zeros(256)
    for r in _read(manifest):
        if r["split"] != "train":
            continue
        x = cv2.cvtColor(_load(manifest.parent, r["crop_path"]), cv2.COLOR_RGB2GRAY)
        stats.append((x.mean(), x.std(), max(x.shape)))
        hist += np.bincount(x.ravel(), minlength=256) / x.size
    if len(stats) != metrics["feature_metadata"]["splits"]["train"]:
        raise ValueError("Incomplete training split")
    brightness, contrast, side = np.median(stats, axis=0)
    return dict(manifest_sha256=digest, training_crops=len(stats), brightness=float(brightness),
                contrast=float(contrast), long_side=int(round(side)), cdf=(hist / len(stats)).cumsum().tolist(),
                clahe_clip=2.0, clahe_grid=4)


def _input_views(rgb, profile):
    # Transform native luminance before the standard aspect-preserving model resize.
    x = np.asarray(Image.fromarray(rgb).convert("L"))
    if x.std() > 0:
        norm = (x.astype(float) - x.mean()) * profile["contrast"] / x.std() + profile["brightness"]
        norm = np.clip(np.rint(norm), 0, 255).astype(np.uint8)
        hist = np.bincount(x.ravel(), minlength=256)
        mid = (hist.cumsum() - hist * .5) / x.size
        lut = np.searchsorted(profile["cdf"], mid).clip(0, 255).astype(np.uint8)
        matched = lut[x]
    else:
        norm = matched = x
    grid = profile["clahe_grid"]
    local = cv2.createCLAHE(profile["clahe_clip"], (grid, grid)).apply(x)
    ratio = profile["long_side"] / max(x.shape)
    size = tuple(max(1, round(d * ratio)) for d in x.shape[::-1])
    scaled = cv2.resize(x, size, interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_CUBIC)
    return [rgb, norm, local, matched, scaled]


def _predict_views(dataset, predictor, batch_size=16, *, profile=None):
    import torch
    from card_grader_tools.training.wear_classifier import worn_probability

    tensors, keys, predictions = [], [], {}

    def flush():
        features = predictor.encoder.encode(torch.stack(tensors)).numpy()
        scores = worn_probability(predictor.classifier, features)
        for (key, name), score in zip(keys, scores, strict=True):
            if not 0 <= score <= 1:
                raise ValueError("Invalid prediction")
            predictions[key][name] = float(score)
        tensors.clear()
        keys.clear()

    for row in _read(dataset / "regions.csv"):
        if row["kind"] != "corners":
            continue
        key = (row["card_id"], row["region"])
        if key in predictions:
            raise ValueError("Duplicate crop")
        predictions[key] = {}
        rgb = _load(dataset, row["images"])
        if profile is None:
            names, views = _VIEWS, _views(rgb, _load(dataset, row["zones"]), key[1])
        else:
            names, views = _INPUTS, _input_views(rgb, profile)
        for name, view in zip(names, views, strict=True):
            tensors.append(predictor.encoder.preprocess(Image.fromarray(view)))
            keys.append((key, name))
            if len(keys) >= batch_size:
                flush()
    if keys:
        flush()
    return predictions


def _paired_auc_intervals(rows, variants, draws=2000):
    """Descriptive 95% intervals for differences from original, resampling whole cards."""
    cards = {card: i for i, card in enumerate(sorted({r["card_id"] for r in rows}))}
    pos = [r for r in rows if r["group"] in ("reviewed", "missed")]
    neg = [r for r in rows if r["group"] == "control"]
    n = len(cards)
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws)
    left = counts[:, [cards[r["card_id"]] for r in pos]].astype(float)
    right = counts[:, [cards[r["card_id"]] for r in neg]].astype(float)
    denom = left.sum(axis=1) * right.sum(axis=1)
    valid = denom > 0

    def samples(key):
        diff = np.subtract.outer([r[key] for r in pos], [r[key] for r in neg])
        wins = (diff > 0) + .5 * (diff == 0)
        return ((left @ wins) * right).sum(axis=1)[valid] / denom[valid]

    original = samples("original")
    return {key: np.quantile(samples(key) - original, [.025, .975]).tolist()
            for key in variants}


def _variant_report(scores, predictions, output, profile=None):
    info = json.loads((scores / "summary.json").read_text(encoding="utf-8"))
    corners = _read(scores / "corners.csv")
    threshold = info["threshold"]
    data, errors = [], []
    seen = set()
    for r in corners:
        card, name = key = r["card_id"], r["region"]
        if (key in seen or key not in predictions or name not in _TURNS
                or str(card in info["reserved"]) != r["reserved"]):
            raise ValueError(f"Inconsistent corner: {key}")
        seen.add(key)
        p = predictions[key]
        error = abs(p["original"] - float(r["worn_probability"]))
        if error > 1e-4 or (p["original"] > threshold) != (r["worn"] == "True"):
            raise ValueError(f"Original prediction mismatch: {key}")
        errors.append(error)
        if profile is not None:
            data.append(dict(card_id=card, region=name, reserved=card in info["reserved"],
                             group=_evidence(r), **p))
            continue
        rotations = [p[v] for v in _VIEWS[:4]]
        all_views = [p[v] for v in _VIEWS[:8]]
        data.append(dict(card_id=card, region=name, reserved=card in info["reserved"],
                         group=_evidence(r), **p, canonical=rotations[_TURNS[name]],
                         mean_four=mean(rotations), mean_eight=mean(all_views),
                         orientation_range=max(all_views)-min(all_views),
                         switched=min(all_views) <= threshold < max(all_views)))
    main = [r for r in data if not r["reserved"]]
    groups = {r["card_id"]: {} for r in main}
    for r in main:
        groups[r["card_id"]][r["region"]] = r
    if (len(predictions) != len(data) or not main or any(set(g) != set(_TURNS) for g in groups.values())):
        raise ValueError("Missing or repeated corners")
    refs = _read(scores / "cards_loo.csv")
    if any(c["card_id"] not in groups for c in refs):
        raise ValueError("Unexpected card in subgrade comparison")
    summary = dict(batch=info["batch"], model=info["model"], color_mode=info["color_mode"],
                   threshold=threshold, max_replay_error=max(errors), total_crops=len(data),
                   main_crops=len(main), reserved=info["reserved"], proxy_labels_only=True, variants={})
    if profile is None:
        variants = (*_VIEWS, "canonical", "mean_four", "mean_eight")
        files = ("orientations.csv", "orientation_loo.csv")
        summary.update(switches=sum(r["switched"] for r in main),
                       mean_range=mean(r["orientation_range"] for r in main))
        summary["destination_worn"] = {
            target: sum(r[_VIEWS[(_TURNS[r["region"]] - turn) % 4]] > threshold for r in main)
            for target, turn in _TURNS.items()}
    else:
        variants = _INPUTS
        files = ("preprocessing.csv", "preprocessing_loo.csv")
        summary["training_profile"] = profile
    predictions_loo = []
    for variant in variants:
        observations = [dict(group=r["group"], score=r[variant]) for r in main]
        cards = [dict(card_id=c["card_id"], actual=float(c["actual"]),
                      damage_ratio=float(c["damage_ratio"]),
                      mean_worn=mean(r[variant] for r in groups[c["card_id"]].values())) for c in refs]
        folds, metrics = _compare(cards)
        predictions_loo.extend(dict(variant=variant, **fold) for fold in folds)
        summary["variants"][variant] = dict(
            worn=sum(r[variant] > threshold for r in main),
            changed=sum((r[variant] > threshold) != (r["original"] > threshold) for r in main),
            mean_abs_shift=mean(abs(r[variant] - r["original"]) for r in main),
            missed_worn=sum(r[variant] > threshold and r["group"] == "missed" for r in main),
            **_rates(observations, lambda x: x["score"] > threshold), proxy_auc=_auc(observations),
            rho=_spearman([c["mean_worn"] for c in cards], [c["actual"] for c in cards]),
            loo=metrics)
        if profile is not None:
            errors_by_card = np.array([abs(f["wear"] - f["actual"]) for f in folds])
            if variant == "original":
                baseline = errors_by_card
            delta = errors_by_card - baseline
            summary["variants"][variant]["wear_vs_original"] = dict(
                improved=int((delta < 0).sum()), unchanged=int((delta == 0).sum()),
                worse=int((delta > 0).sum()), mae_delta=float(delta.mean()))
    summary["proxy_auc_delta_vs_original_card_bootstrap_95"] = _paired_auc_intervals(
        main, summary["variants"])
    output.mkdir(parents=True, exist_ok=False)
    for name, table in ((files[0], data), (files[1], predictions_loo)):
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def _orientation_report(scores, predictions, output):
    return _variant_report(scores, predictions, output)


def orientation_audit(scores, dataset, model, output, device, *, training_manifest=None):
    from card_grader.ml.wear_inference import CornerWearPredictor
    if output.exists():
        raise ValueError("Choose a new output directory")
    info = json.loads((scores / "summary.json").read_text(encoding="utf-8"))
    if info["batch"] != json.loads((dataset / "summary.json").read_text(encoding="utf-8"))["batch"]:
        raise ValueError("Wrong annotation batch")
    predictor = CornerWearPredictor(model, device=device)
    if predictor.color_mode != info["color_mode"]:
        raise ValueError("Wrong preprocessing mode")
    profile = None
    if training_manifest is not None:
        if predictor.color_mode != "grayscale":
            raise ValueError("This input comparison requires a grayscale model")
        profile = _training_profile(training_manifest, model)
    return _variant_report(scores, _predict_views(dataset, predictor, profile=profile), output, profile)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preprocessing", type=Path, metavar="TRAINING_MANIFEST",
                      help="Compare native grayscale transforms using only the training split")
    mode.add_argument("--orientation", action="store_true", help="Compare corner poses and exterior masking")
    parser.add_argument("--scores", type=Path, help="Reuse 38.28 scores for threshold, orientation or input analysis")
    parser.add_argument("--output", type=Path, required=True)
    for key in ("dataset", "damage", "reviews", "model"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    inputs = (args.dataset, args.damage, args.reviews, args.model)
    if args.orientation or args.preprocessing:
        if not (args.scores and args.model and args.dataset) or args.reviews or args.damage:
            parser.error("View comparison requires --scores, --model and --dataset")
        result = orientation_audit(args.scores, args.dataset, args.model, args.output, args.device,
                                   training_manifest=args.preprocessing)
    elif args.scores:
        if any(inputs):
            parser.error("--scores cannot be combined with inference inputs")
        result = threshold_audit(args.scores, args.output)
    else:
        if not all(inputs):
            parser.error("Provide --scores or all of --dataset, --damage, --reviews, --model")
        from card_grader.ml.wear_inference import CornerWearPredictor
        predictor = CornerWearPredictor(args.model, device=args.device)
        result = audit(args.dataset, args.damage, args.reviews, args.output, predictor)
    print(json.dumps(result, indent=2))
