import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

STYLE = ("brightness", "contrast", "dark_fraction", "bright_fraction", "gradient")
GEOMETRY = ("width", "height", "pad_fraction")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def measure(root, rel):
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Invalid image path")
    with Image.open(path) as source:
        rgb = source.convert("RGB")
    pixels = np.asarray(rgb)
    # Mirror prepare_corner immediately before channel normalization.
    gray = ImageOps.grayscale(rgb).convert("RGB")
    padded = ImageOps.pad(gray, (224, 224), method=Image.Resampling.BICUBIC,
                          color=(127,) * 3)
    x = np.asarray(padded)[:, :, 0].astype(np.float32)
    w, h = rgb.size
    short = round(224 * min(w, h) / max(w, h))
    grad = sum(np.abs(np.diff(x, axis=i)).mean() for i in (0, 1)) / 2
    return dict(width=w, height=h, pad_fraction=1-short/224,
                exact_gray=bool(np.all(pixels == pixels[:, :, :1])),
                brightness=float(x.mean()), contrast=float(x.std()),
                dark_fraction=float((x < 32).mean()), bright_fraction=float((x > 223).mean()),
                gradient=float(grad))


def describe(data):
    return dict(crops=len(data), groups=len({r["group"] for r in data}),
                exact_gray=sum(r["exact_gray"] for r in data),
                **{k: np.percentile([r[k] for r in data], [5, 50, 95]).tolist()
                   for k in GEOMETRY + STYLE})


def domain_auc(data, keys):
    # Hold out source groups and BGS cards independently. No wear labels as inputs.
    x = np.array([[r[k] for k in keys] for r in data])
    y = np.array([r["set"] == "bgs" for r in data])
    groups = np.array([r["group"] for r in data])
    fold = np.full(len(data), -1)
    for indices in (np.flatnonzero(y), np.flatnonzero(~y)):
        for i, (_, val) in enumerate(GroupKFold(5).split(indices, groups=groups[indices])):
            fold[indices[val]] = i
    scores = []
    for i in range(5):
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
        model.fit(x[fold != i], y[fold != i])
        scores.append(float(roc_auc_score(y[fold == i], model.predict_proba(x[fold == i])[:, 1])))
    return dict(folds=scores, mean=float(np.mean(scores)))


def run(manifest, metrics, bgs, output):
    if output.exists():
        raise ValueError("Use a new output directory")
    info = json.loads(metrics.read_text(encoding="utf-8"))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    meta = info["feature_metadata"]
    if digest != info["manifest_sha256"] or digest != meta["manifest_sha256"]:
        raise ValueError("Manifest differs from the frozen classifier")
    prep = meta["preprocessing"]
    expected = dict(color_mode="grayscale", image_size=224, pad_value=127,
                    resize="aspect_ratio_preserving_bicubic_pad")
    if any(prep[k] != v for k, v in expected.items()):
        raise ValueError("Unsupported preprocessing")
    source = rows(manifest)
    training = [r for r in source if r["split"] == "train"]
    batch = json.loads((bgs / "summary.json").read_text(encoding="utf-8"))
    held = set(batch["reserved"])
    targets = {}
    for r in rows(bgs / "regions.csv"):
        if r["kind"] != "corners":
            continue
        card = r["card_id"]
        key = card, r["region"]
        if key in targets or r["reserved"] != str(card in held):
            raise ValueError("Duplicate or inconsistent BGS crop")
        targets[key] = r
    cards = {c for c, _ in targets}
    corners = {"top_left", "top_right", "bottom_left", "bottom_right"}
    if (len(cards) != batch["cards"] or not held <= cards or
            set(targets) != {(c, k) for c in cards for k in corners}):
        raise ValueError("Incomplete BGS dataset")
    train = [dict(set="train", group=r["group_id"], sample=r["sample_id"],
                  label=r["suggested_label"], **measure(manifest.parent, r["crop_path"]))
             for r in training]
    back = [dict(set="bgs", group=c, sample=f"{c}_{k}", label="",
                 **measure(bgs, r["images"])) for (c, k), r in targets.items() if c not in held]
    data = train + back
    summary = dict(manifest_sha256=digest, batch=batch["batch"], reserved=sorted(held),
                   manifest_rows=len(source), manifest_groups=len({r["group_id"] for r in source}),
                   source_images=len({r["source_path"] for r in source}),
                   near_gray_sources=len({r["source_path"] for r in source if r["near_grayscale"] == "True"}),
                   clipped_train=sum(r["crop_clipped"] == "True" for r in training),
                   percentiles=[5, 50, 95], train=describe(train), bgs=describe(back),
                   train_by_suggested_label={k: describe([r for r in train if r["label"] == k])
                                             for k in ("clean", "worn")},
                   source_auc_by_features={name: domain_auc(data, keys) for name, keys in
                       (("post_pad_pixels", STYLE), ("geometry", GEOMETRY), ("combined", STYLE + GEOMETRY))})
    output.mkdir(parents=True)
    with (output / "inputs.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(summary["source_auc_by_features"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "metrics", "bgs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
