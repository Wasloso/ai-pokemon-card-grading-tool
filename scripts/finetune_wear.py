import argparse
import copy
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from card_grader.ml.features import MODEL_NAME, build_transform, prepare_corner
from PIL import Image
from prepare_dataset import build_plan, crop_bounds
from safetensors.torch import load_file, save_file
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch import nn

V4 = {"perfect_corners": 0, "damaged_corners": 1, "rounded_soft_corners": 1}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def sources(args, rejected):
    groups = defaultdict(list)
    for r in build_plan(args.v2)[0]:
        if not r["overlapping_corner_annotation"]:
            key = ("v2", r["split"], r["source_key"], r["source_path"])
            box = tuple(r["crop_" + k] for k in ("left", "top", "right", "bottom"))
            groups[key].append((box, int(r["suggested_label"] == "worn")))
    for split in ("train", "valid", "test"):
        data = json.loads((args.v4 / split / "_annotations.coco.json").read_text())
        cats = {c["id"]: c["name"] for c in data["categories"]}
        images = {i["id"]: i for i in data["images"]}
        for a in data["annotations"]:
            name = cats[a["category_id"]]
            if name not in V4 or a.get("iscrowd"):
                continue
            im = images[a["image_id"]]
            file = im["file_name"]
            if not file.startswith(name + "_"):
                rejected["v4_conflicting_annotation"] += 1
                continue
            if Path(file).name != file:
                raise ValueError(file)
            group = file[len(name) + 1 :].split("_png.rf.")[0].casefold()
            box = crop_bounds(a["bbox"], im["width"], im["height"])[0]
            groups["v4", split, group, split + "/" + file].append((box, V4[name]))
    return groups


def phash(image):
    small = cv2.resize(
        np.asarray(image.convert("L")), (32, 32), interpolation=cv2.INTER_AREA
    )
    block = cv2.dct(small.astype(np.float32))[:8, :8]
    return int.from_bytes(np.packbits(block > np.median(block)).tobytes(), "big")


def fixed_corner(box, size):
    """Use only the quadrant of a V4 annotation, never its size or inset."""
    w, h = size
    side = round(min(w, h) / 8)
    x0, y0, x1, y1 = box
    if side < 1 or x0 + x1 == w or y0 + y1 == h:
        raise ValueError(f"Ambiguous corner: {box}")
    x = w - side if x0 + x1 > w else 0
    y = h - side if y0 + y1 > h else 0
    return (x, y, x + side, y + side)


def prepare(args):
    fixed_digests = {}
    conflicts = set()
    rejected = Counter()
    groups = sources(args, rejected)
    seen, hashes, crops, rows = set(), [], set(), []
    # Preserve V2 priority. Within each dataset retain test, then validation, then train.
    order = sorted(
        groups, key=lambda x: (x[0], ("test", "valid", "train").index(x[1]), x[2], x[3])
    )
    for dataset, split, group, file in order:
        if (dataset, group) in seen:
            rejected["repeat_source"] += 1
            continue
        seen.add((dataset, group))
        with Image.open(getattr(args, dataset) / file) as image:
            h = phash(image)
            if any((h ^ prev).bit_count() <= 6 for prev in hashes):
                rejected["similar_image"] += 1
                continue
            hashes.append(h)
            for box, label in groups[dataset, split, group, file]:
                digest = hashlib.sha256(image.crop(box).convert("L").tobytes()).digest()
                if digest in crops:
                    rejected["duplicate_crop"] += 1
                    continue
                crops.add(digest)
                # Select the 38.44 cohort before changing crop geometry.
                if dataset == "v4" and not args.legacy_v4:
                    box = fixed_corner(box, image.size)
                    digest = hashlib.sha256(
                        image.crop(box).convert("L").tobytes()
                    ).digest()
                if digest in fixed_digests:
                    prior = fixed_digests[digest]
                    if rows[prior]["label"] != label:
                        conflicts.add(prior)
                    rejected["duplicate_fixed_crop"] += 1
                    continue
                fixed_digests[digest] = len(rows)
                rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "group": group,
                        "file": file,
                        "box": ",".join(map(str, box)),
                        "label": label,
                    }
                )
    if conflicts:
        rejected["removed_conflicting_original"] = len(conflicts)
        rows = [r for i, r in enumerate(rows) if i not in conflicts]
    print("Excluded", dict(rejected))
    (args.output / "excluded.json").write_text(json.dumps(dict(rejected)))
    return rows


def bgs(args):
    index = {
        (r["card_id"], r["region"]): r
        for r in read(args.bgs / "regions.csv")
        if r["kind"] == "corners"
    }
    rows = []
    seen = set()
    for r in read(args.ratings):
        key = r["card_id"], r["region"]
        if key in seen or r["label"] not in {"clean", "minor", "moderate", "severe"}:
            raise ValueError(f"Invalid rating {key}")
        seen.add(key)
        src = index[key]
        if not (args.bgs / src["images"]).resolve().is_relative_to(args.bgs.resolve()):
            raise ValueError("Image outside dataset")
        if src["reserved"].lower() == "true" or int(src["detected_px"]) != int(
            r["pixels"]
        ):
            raise ValueError(key)
        rows.append(
            {
                "dataset": "bgs",
                "split": "external",
                "group": key[0],
                "file": src["images"],
                "box": "",
                "label": int(r["label"] != "clean"),
            }
        )
    return rows


def build(args):
    model = timm.create_model(MODEL_NAME, pretrained=args.weights is None)
    if args.weights:
        model.load_state_dict(load_file(args.weights))
    model.reset_classifier(0)
    config = timm.data.resolve_model_data_config(model)
    tail = nn.Sequential(model.stages[-1].blocks[-1], model.norm_pre, model.head)
    model.stages[-1].blocks[-1] = nn.Identity()
    model.norm_pre = nn.Identity()
    return model.eval(), tail, build_transform(config["mean"], config["std"])


def encode(args, rows, model, transform):
    model.to(args.device, memory_format=torch.channels_last)
    cache = torch.empty((len(rows), 768, 7, 7), dtype=torch.float16)
    last = None
    for start in range(0, len(rows), args.batch):
        batch = []
        for r in rows[start : start + args.batch]:
            path = getattr(args, r["dataset"]) / r["file"]
            if path != last:
                with Image.open(path) as im:
                    image = im.convert("RGB")
                last = path
            crop = (
                image.crop(tuple(map(int, r["box"].split(",")))) if r["box"] else image
            )
            batch.append(transform(prepare_corner(crop)))
        x = torch.stack(batch).to(args.device, memory_format=torch.channels_last)
        with torch.no_grad():
            cache[start : start + len(x)] = model.forward_features(x).cpu()
        if start % (args.batch * 20) == 0:
            print("Encoded", start + len(x), "/", len(rows))
    if not torch.isfinite(cache).all():
        raise ValueError("Invalid feature cache")
    return cache


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("v2", "v4", "bgs", "ratings", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--legacy-v4", action="store_true", help="Replay 38.44 annotation-sized crops"
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    return args


def batch_input(x, idx, device):
    return x[idx].to(
        device=device, dtype=torch.float32, memory_format=torch.channels_last
    )


@torch.no_grad()
def forward(net, x, ids, args):
    net.eval()
    return torch.cat(
        [net(batch_input(x, idx, args.device)).cpu() for idx in ids.split(args.batch)]
    )


def fit(args, x, tail, y, train, valid, tune, name):
    torch.manual_seed(44)
    body = copy.deepcopy(tail).requires_grad_(tune)
    head = nn.Linear(768, 1)
    net = nn.Sequential(body, head).to(args.device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        [
            {"params": head.parameters(), "lr": 0.001},
            {"params": body.parameters(), "lr": 0.00002},
        ],
        weight_decay=0.01,
    )
    pos = y[train].sum()
    loss = nn.BCEWithLogitsLoss(pos_weight=((len(train) - pos) / pos).to(args.device))
    history = []
    best = -1
    for epoch in range(1, 4):
        net.train()
        body.train(tune)
        for ids in train[torch.randperm(len(train))].split(args.batch):
            opt.zero_grad(set_to_none=True)
            logits = net(batch_input(x, ids, args.device)).flatten()
            error = loss(logits, y[ids].to(args.device))
            error.backward()
            opt.step()
        prob = forward(net, x, valid, args).flatten().sigmoid().numpy()
        auc = float(roc_auc_score(y[valid], prob))
        history.append({"model": name, "epoch": epoch, "validation_auc": auc})
        print(history[-1], flush=True)
        if auc > best:
            best, epoch_best = auc, epoch
            state = {
                k: v.detach().cpu().contiguous().clone()
                for k, v in net.state_dict().items()
            }
    net.load_state_dict(state)
    assert (
        any(
            not torch.equal(p.cpu(), q.cpu())
            for p, q in zip(body.parameters(), tail.parameters())
        )
        == tune
    )
    # Export an offline tail only. This is not a replacement for classifier.joblib.
    save_file(
        state,
        str(args.output / (name + ".safetensors")),
        metadata={
            "model": MODEL_NAME,
            "epoch": str(epoch_best),
            "input": "before last ConvNeXt block",
        },
    )
    return net, history


def metrics(name, subset, labels, score, threshold=0.5):
    pred = score > threshold
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {
        "model": name,
        "subset": subset,
        "n": len(labels),
        "auc": float(roc_auc_score(labels, score)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "f1_macro": float(f1_score(labels, pred, average="macro")),
    }


def experiment(args, rows, tail, x):
    source = np.array([r["dataset"] for r in rows])
    split = np.array([r["split"] for r in rows])
    y = torch.tensor([int(r["label"]) for r in rows], dtype=torch.float32)
    valid = torch.from_numpy(np.flatnonzero((source == "v2") & (split == "valid")))
    nets, history = {}, []
    for data in ("v2", "mixed"):
        train = torch.from_numpy(
            np.flatnonzero(
                (split == "train")
                & np.isin(source, ["v2"] if data == "v2" else ["v2", "v4"])
            )
        )
        for tune in (False, True):
            name = data + ("_tuned" if tune else "_frozen")
            nets[name], log = fit(args, x, tail, y, train, valid, tune, name)
            history.extend(log)
            write(args.output / "epochs.csv", history)
    ratings = read(args.ratings)
    preds = [
        {
            "card_id": r["card_id"],
            "region": r["region"],
            "label": r["label"],
            "cv": float(r["pixels"]),
            "original": float(r["conv"]),
        }
        for r in ratings
    ]
    scores = []
    for subset in ("v2", "v4", "bgs"):
        ids = torch.from_numpy(
            np.flatnonzero((source == subset) & np.isin(split, ["test", "external"]))
        )
        labels = y[ids].numpy()
        for name, net in nets.items():
            p = forward(net, x, ids, args).flatten().sigmoid().numpy()
            scores.append(metrics(name, subset, labels, p))
            if subset == "bgs":
                for r, prob in zip(preds, p, strict=True):
                    r[name] = float(prob)
    for name in ("cv", "original"):
        scores.append(metrics(name, "bgs", labels, np.array([r[name] for r in preds])))
    negative = np.array([r["cv"] == 0 for r in preds])
    for name in ["original", *nets]:
        scores.append(
            metrics(
                name,
                "bgs_cv_negative",
                labels[negative],
                np.array([r[name] for r in preds])[negative],
            )
        )
    write(args.output / "bgs.csv", preds)
    write(args.output / "metrics.csv", scores)
    uncertainty(args, preds)


def uncertainty(args, preds):
    """Paired card bootstrap. Never split the four corners of a sampled card."""
    cards, groups = np.unique([r["card_id"] for r in preds], return_inverse=True)
    pos = np.array([r["label"] != "clean" for r in preds])
    n = len(cards)
    w = np.random.default_rng(44).multinomial(n, np.ones(n) / n, size=5000)
    left, right = w[:, groups[pos]], w[:, groups[~pos]]
    denom = left.sum(1) * right.sum(1)
    valid = denom > 0
    draws = {}
    for model in (
        "cv",
        "original",
        "v2_frozen",
        "v2_tuned",
        "mixed_frozen",
        "mixed_tuned",
    ):
        score = np.array([float(r[model]) for r in preds])
        diff = score[pos, None] - score[~pos]
        wins = (diff > 0) + 0.5 * (diff == 0)
        draws[model] = ((left @ wins) * right).sum(1)[valid] / denom[valid]
    intervals = []
    for model, values in draws.items():
        bases = ["absolute", "cv", "original"]
        if model.endswith("tuned"):
            bases.append(model.replace("tuned", "frozen"))
        if model.startswith("mixed"):
            bases.append(model.replace("mixed", "v2"))
        for base in bases:
            if model == base:
                continue
            low, high = np.quantile(values - draws.get(base, 0), [0.025, 0.975])
            intervals.append(
                {"model": model, "reference": base, "low": low, "high": high}
            )
    write(args.output / "bgs_intervals.csv", intervals)


def main():
    args = arguments()
    rows = prepare(args) + bgs(args)
    if args.batch < 1:
        raise ValueError("Batch size must be positive")
    write(args.output / "manifest.csv", rows)
    model, tail, transform = build(args)
    x = encode(args, rows, model, transform)
    experiment(args, rows, tail, x)


if __name__ == "__main__":
    main()
