import csv
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from card_grader_tools.calibration.edge_calibration import _models, _predict
from card_grader_tools.audit.wear_audit import _read, _evidence, _load, _TURNS, _paired_auc_intervals


def inputs(dataset, scores):
    info, ref = [json.loads((root / "summary.json").read_text(encoding="utf-8"))
                 for root in (dataset, scores)]
    if info["batch"] != ref["batch"] or info["reserved"] != ref["reserved"]:
        raise ValueError("Inconsistent batch")
    def index(rows):
        result = {}
        for r in rows:
            key = r["card_id"], r["region"]
            if key in result or (r["reserved"] != str(key[0] in info["reserved"])):
                raise ValueError("Invalid or repeated crop")
            result[key] = r
        return result
    labels = index(_read(scores / "corners.csv"))
    crops = index(r for r in _read(dataset / "regions.csv") if r["kind"] == "corners")
    cards = {c for c, k in crops}
    if (len(cards) != info["cards"] or set(crops) != set(labels) or
            set(crops) != {(c, k) for c in cards for k in _TURNS}):
        raise ValueError("Incomplete corner batch")
    rows = []
    for key, r in sorted(crops.items()):
        if r["reserved"] == "True":
            continue
        label = labels[key]
        hits = int(r["detected_px"])
        if label["review"] != r["label"] or str(hits > 0) != label["detected"]:
            raise ValueError("Mismatched review")
        rows.append(dict(card_id=key[0], region=key[1], fold=int(r["fold"]),
                         group=_evidence(label), image=r["images"], detected_px=hits,
                         original=float(label["worn_probability"])))
    if any(len({r["fold"] for r in rows if r["card_id"] == c}) != 1
           for c in cards - set(info["reserved"])):
        raise ValueError("Card crosses folds")
    if set(r["fold"] for r in rows) != set(range(info["folds"])):
        raise ValueError("Missing or unexpected fold")
    return rows


def extract(dataset, model, rows, device):
    import torch
    from card_grader.ml.features import prepare_corner
    from card_grader.ml.wear_inference import CornerWearPredictor
    from card_grader_tools.training.wear_classifier import worn_probability

    predictor = CornerWearPredictor(model, device=device)
    encoder = predictor.encoder
    if predictor.color_mode != "grayscale":
        raise ValueError("Expected grayscale reference")
    images = [Image.fromarray(_load(dataset, r["image"])) for r in rows]
    features = {}
    for mode in ("grayscale", "rgb"):
        chunks = []
        for start in range(0, len(images), 16):
            batch = torch.stack([encoder.transform(prepare_corner(im, color_mode=mode))
                                 for im in images[start:start+16]])
            chunks.append(encoder.encode(batch).numpy())
        features[mode] = np.concatenate(chunks)
        print(mode, features[mode].shape, flush=True)
    actual = worn_probability(predictor.classifier, features["grayscale"])
    if not np.allclose(actual, [r["original"] for r in rows], atol=1e-4, rtol=0):
        raise ValueError("Frozen model did not reproduce 38.28 scores")
    return features


def _scores(rows, features, train, test, missed_only=False):
    """Fit transforms and classifier exclusively on labeled training cards."""
    y = np.array([{"missed": 1, "reviewed": 1, "control": 0, "unknown": -1}[r["group"]]
                  for r in rows])
    hits = np.array([r["detected_px"] for r in rows])
    if set(r["card_id"] for r, keep in zip(rows, train) if keep) & {
            r["card_id"] for r, keep in zip(rows, test) if keep}:
        raise ValueError("Shared training and validation card")
    train = train & (y >= 0)
    if missed_only:
        train &= hits == 0
    if len(set(y[train])) != 2:
        raise ValueError("Both classes required")
    result = {"original": np.array([r["original"] for r in rows])[test]}
    damage = np.log1p(hits[:, None])
    if not missed_only:
        result["whitening_px"] = hits[test]
    for name in ("grayscale", "rgb"):
        x = features[name].astype(float)
        # Equalize block size so a scalar hit count can compete with 768 channels.
        z = StandardScaler().fit(x[train]).transform(x) / np.sqrt(x.shape[1])
        variants = {name: z}
        if not missed_only:
            w = StandardScaler().fit(damage[train]).transform(damage)
            variants[name + "_plus_whitening"] = np.column_stack((z, w))
        for key, matrix in variants.items():
            clf = LogisticRegression(C=1., class_weight="balanced", max_iter=1000)
            clf.fit(matrix[train], y[train])
            result[key] = clf.predict_proba(matrix[test])[:, 1]
    return result


def _oof(rows, features, exclude=None, missed_only=False):
    folds = np.array([r["fold"] for r in rows])
    out = {}
    for fold in sorted(set(folds)):
        if fold == exclude:
            continue
        test = folds == fold
        train = ~test
        if exclude is not None:
            train &= folds != exclude
        for key, values in _scores(rows, features, train, test, missed_only).items():
            out.setdefault(key, np.full(len(rows), np.nan))[test] = values
    return out


def _evaluate(rows, predictions, missed_only=False):
    mask = np.array([r["group"] in ("control", "missed") if missed_only
                     else r["group"] != "unknown" for r in rows])
    y = np.array([r["group"] != "control" for r in rows])
    folds = np.array([r["fold"] for r in rows])
    result = {}
    for key, p in predictions.items():
        by_fold = [float(roc_auc_score(y[m], p[m])) for m in
                   (mask & (folds == k) for k in sorted(set(folds)))]
        result[key] = dict(auc=float(roc_auc_score(y[mask], p[mask])),
                           fold_auc=by_fold, mean_fold_auc=float(np.mean(by_fold)))
    return dict(positive=int(sum(mask & y)), controls=int(sum(mask & ~y)), models=result)


def _grades(rows, features, outer, references):
    # Rebuild calibration scores inside each outer split. Otherwise training
    # scores could depend on annotations from the card being graded.
    from card_grader_tools.calibration.edge_calibration import _metrics
    indices = {}
    for i, r in enumerate(rows):
        indices.setdefault(r["card_id"], []).append(i)
    keys = (*outer, "paired_whitening")
    if len(set(c["card_id"] for c in references)) != len(references):
        raise ValueError("Duplicate grade")
    predictions = []
    for fold in sorted({r["fold"] for r in rows}):
        inner = _oof(rows, features, exclude=fold)
        train, test = [], []
        for c in references:
            ids = indices[c["card_id"]]
            held = rows[ids[0]]["fold"] == fold
            values = outer if held else inner
            record = {k: float(v[ids].mean()) for k, v in values.items()}
            if not all(np.isfinite(list(record.values()))):
                raise ValueError("Missing card prediction")
            record.update(card_id=c["card_id"], actual=float(c["actual"]),
                          paired_whitening=float(c["damage_ratio"]))
            (test if held else train).append(record)
        thresholds = _models(train, keys)
        for card in test:
            _, grades = _predict(thresholds, card, keys)
            predictions.append(dict(card_id=card["card_id"], fold=fold, actual=card["actual"], **grades))
    return predictions, {k: _metrics(predictions, k) for k in keys}


def report(rows, features, scores, output):
    outer = _oof(rows, features)
    missed = _oof(rows, features, missed_only=True)
    corners = []
    for i, r in enumerate(rows):
        item = dict(r)
        item.update({k: float(v[i]) for k, v in outer.items()})
        for key in ("grayscale", "rgb"):
            item["missed_only_" + key] = (float(missed[key][i])
                                         if r["group"] in ("control", "missed") else "")
        corners.append(item)
    grades, errors = _grades(rows, features, outer, _read(scores / "cards_loo.csv"))
    info = json.loads((scores / "summary.json").read_text(encoding="utf-8"))
    summary = dict(batch=info["batch"], encoder=info["model"], reserved=info["reserved"],
                   cards=len({r["card_id"] for r in rows}), corners=len(rows),
                   proxy_labels_only=True, controls_verified=False,
                   whitening_feature_overlaps_label_selection=True,
                   main=_evaluate(rows, outer), no_detection=_evaluate(rows, missed, True),
                   nested_grouped_grades=errors)
    # Conditional uncertainty for fixed OOF predictions, not a retraining interval.
    subset = [r for r in corners if r["group"] in ("control", "missed")]
    summary["no_detection"]["fixed_oof_auc_delta_vs_original_card_bootstrap_95"] = (
        _paired_auc_intervals(subset, ["missed_only_grayscale", "missed_only_rgb"]))
    output.mkdir(parents=True, exist_ok=False)
    for name, table in (("corners_oof.csv", corners), ("grades_oof.csv", grades)):
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    (output / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("dataset", "scores", "model", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    data = inputs(args.dataset, args.scores)
    embeddings = extract(args.dataset, args.model, data, args.device)
    print(json.dumps(report(data, embeddings, args.scores, args.output), indent=2))
