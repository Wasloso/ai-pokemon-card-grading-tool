import argparse
import csv
import hashlib
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from card_grader.wear_classifier import LABELS, fit_candidates, worn_probability

INPUT_KEYS = ("sample_id", "crop_path", "split", "group_id", "source_key")
MODEL_NAME = "convnextv2_tiny.fcmae_ft_in22k_in1k"
FEATURE_DIM = 768
SPLITS = ("train", "valid", "test")


def load_training_data(manifest: Path, feature_dir: Path):
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = set(INPUT_KEYS) | {"suggested_label", "wear_label", "review_status"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Manifest missing required columns")
        rows = list(reader)
    by_id = {}
    groups, sources = {}, {}
    for row in rows:
        if any(not row[key].strip() for key in INPUT_KEYS):
            raise ValueError("Empty input field")
        sid, split = row["sample_id"], row["split"]
        if sid in by_id or split not in SPLITS:
            raise ValueError("Duplicate sample ID or invalid split")
        by_id[sid] = row
        for key, mapping in (("group_id", groups), ("source_key", sources)):
            if mapping.setdefault(row[key], split) != split:
                raise ValueError(f"Split leakage in {key}")
    features = np.load(feature_dir / "features.npy", allow_pickle=False)
    ids = np.load(feature_dir / "sample_ids.npy", allow_pickle=False)
    meta = json.loads((feature_dir / "metadata.json").read_text(encoding="utf-8"))
    if ids.ndim != 1 or ids.dtype.kind != "U" or len(set(ids.tolist())) != len(ids):
        raise ValueError("Invalid or duplicated feature IDs")
    if features.dtype != np.float32 or features.shape != (len(ids), FEATURE_DIM):
        raise ValueError("Invalid feature shape or dtype")
    if not np.isfinite(features).all():
        raise ValueError("Non-finite features")
    if set(ids.tolist()) != set(by_id):
        raise ValueError("Feature IDs do not match the complete manifest")
    ordered = [by_id[sid] for sid in ids.tolist()]
    digest = hashlib.sha256(json.dumps(
        [[row[key] for key in INPUT_KEYS] for row in ordered], separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    if digest != meta.get("input_rows_sha256"):
        raise ValueError("Feature input hash mismatch; check dataset and split")
    counts = dict(Counter(row["split"] for row in ordered))
    if (meta.get("model") != MODEL_NAME or meta.get("feature_dim") != FEATURE_DIM
        or meta.get("samples") != len(ids) or meta.get("splits") != counts
        or meta.get("labels_used") is not False):
        raise ValueError("Feature metadata mismatch")
    return features, ordered, meta

def select_labeled(features, rows, split, label_mode):
    if split not in ("train", "valid"):
        raise ValueError("Test split is held out in this script")
    if label_mode not in ("suggested", "verified"):
        raise ValueError("Invalid label mode")
    indices, labels = [], []
    for i, row in enumerate(rows):
        if row["split"] != split or row["review_status"] == "excluded":
            continue
        if label_mode == "verified" and row["review_status"] != "verified":
            continue
        label = row["wear_label"] if row["review_status"] == "verified" else row["suggested_label"]
        if label == "uncertain":
            continue
        if label not in LABELS:
            raise ValueError(f"Invalid label for {row['sample_id']}: {label}")
        indices.append(i)
        labels.append(label)
    return features[indices], np.asarray(labels, dtype=str), [rows[i]["sample_id"] for i in indices]

def train(manifest: Path, feature_dir: Path, output: Path, *, label_mode="suggested", threads=4):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if threads < 1:
        raise ValueError("Threads must be positive")
    features, rows, meta = load_training_data(manifest, feature_dir)
    x_train, y_train, _ = select_labeled(features, rows, "train", label_mode)
    x_valid, y_valid, valid_ids = select_labeled(features, rows, "valid", label_mode)
    start = time.perf_counter()
    with threadpool_limits(limits=threads):
        model, best, candidates, baseline = fit_candidates(x_train, y_train, x_valid, y_valid)
        predictions = model.predict(x_valid)
        probabilities = worn_probability(model, x_valid)
    report = {
        "task": "binary_corner_wear_not_whitening",
        "label_mode": label_mode,
        "selection_metric": "validation_macro_f1",
        "test_evaluated": False,
        "labels": list(LABELS),
        "train_counts": dict(Counter(y_train.tolist())),
        "valid_counts": dict(Counter(y_valid.tolist())),
        "baseline": baseline,
        "candidates": candidates,
        "selected": best,
        "feature_metadata": meta,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
        "threads": threads,
        "elapsed_seconds": time.perf_counter() - start,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "classifier"
        stage.mkdir()
        joblib.dump(model, stage / "classifier.joblib")
        (stage / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        with (stage / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sample_id", "label", "prediction", "worn_probability"])
            writer.writerows(zip(valid_ids, y_valid, predictions, probabilities, strict=True))
        stage.rename(output)
    return report

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("features", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label-mode", choices=("suggested", "verified"), default="suggested")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    result = train(args.manifest, args.features, args.output, label_mode=args.label_mode, threads=args.threads)
    best = result["selected"]
    print(f"Selected C={best['C']}, class_weight={best['class_weight']}")
    print(f"Validation macro-F1: {best['validation']['macro_f1']:.4f}")
    print(f"Saved to {args.output}; test set not evaluated")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
