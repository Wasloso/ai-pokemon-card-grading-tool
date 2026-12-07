import argparse
import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

LABELS = ("clean", "worn")
THRESHOLDS = tuple(i / 100 for i in range(10, 91, 5))


def load_validation(manifest: Path, model_dir: Path):
    report = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    if report["task"] != "binary_corner_wear_not_whitening":
        raise ValueError("Unexpected task")
    if report["test_evaluated"] is not False:
        raise ValueError("Expected a validation-only training report")
    if report["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("Manifest changed since training")
    mode = report["label_mode"]
    if mode not in ("suggested", "verified"):
        raise ValueError("Invalid label mode")
    expected, all_ids, groups, sources = {}, set(), {}, {}
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            sid, split = row["sample_id"], row["split"]
            if not sid or sid in all_ids or split not in ("train", "valid", "test"):
                raise ValueError("Duplicate ID or invalid split in manifest")
            all_ids.add(sid)
            for key, mapping in (("group_id", groups), ("source_key", sources)):
                if not row[key] or mapping.setdefault(row[key], split) != split:
                    raise ValueError(f"Split leakage or empty {key}")
            if split != "valid" or row["review_status"] == "excluded":
                continue
            verified = row["review_status"] == "verified"
            if mode == "verified" and not verified:
                continue
            label = row["wear_label"] if verified else row["suggested_label"]
            if label == "uncertain":
                continue
            if label not in LABELS:
                raise ValueError(f"Invalid label: {sid}")
            expected[sid] = (label, row)
    results, seen = [], set()
    with (model_dir / "validation_predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            sid = row["sample_id"]
            if sid in seen or sid not in expected:
                raise ValueError(f"Unexpected or duplicate validation ID: {sid}")
            seen.add(sid)
            label, original = expected[sid]
            probability = float(row["worn_probability"])
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError(f"Invalid probability: {sid}")
            prediction = row["prediction"]
            if row["label"] != label or prediction not in LABELS:
                raise ValueError(f"Inconsistent label or prediction: {sid}")
            # sklearn chooses the first class at an exact 0.5 tie.
            if prediction != ("worn" if probability > 0.5 else "clean") and abs(probability - 0.5) > 1e-7:
                raise ValueError(f"Inconsistent probability and prediction: {sid}")
            results.append({**row, "worn_probability": probability,
                            "crop_path": original["crop_path"], "group_id": original["group_id"],
                            "review_status": original["review_status"]})
    if seen != set(expected) or {r["label"] for r in results} != set(LABELS):
        raise ValueError("Incomplete validation predictions or missing class")
    return report, results


def scores(labels, predictions, probabilities):
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=LABELS, average="macro", zero_division=0)),
        "worn_precision": float(precision_score(labels, predictions, pos_label="worn", zero_division=0)),
        "worn_recall": float(recall_score(labels, predictions, pos_label="worn", zero_division=0)),
        "worn_f1": float(f1_score(labels, predictions, pos_label="worn", zero_division=0)),
        "roc_auc": float(roc_auc_score(labels == "worn", probabilities)),
        "average_precision": float(average_precision_score(labels == "worn", probabilities)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=LABELS).tolist(),
    }


def sweep_thresholds(labels, probabilities):
    results = []
    for threshold in THRESHOLDS:
        predicted = np.where(probabilities > threshold, "worn", "clean")
        results.append({"threshold": threshold, **scores(labels, predicted, probabilities)})
    return results


def rank_errors(rows):
    errors = []
    for row in rows:
        if row["label"] == row["prediction"]:
            continue
        p = row["worn_probability"]
        errors.append({**row, "error_type": "FN" if row["label"] == "worn" else "FP",
                       "predicted_class_probability": p if row["prediction"] == "worn" else 1 - p})
    return sorted(errors, key=lambda row: (-row["predicted_class_probability"], row["sample_id"]))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_plots(output, labels, probabilities, observed, sweep, report):
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(np.asarray(observed["confusion_matrix"]), display_labels=LABELS).plot(ax=ax, colorbar=False)
    ax.set_title("Validation confusion matrix (threshold 0.5)")
    save(fig, "confusion_matrix")

    fpr, tpr, _ = roc_curve(labels == "worn", probabilities)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(fpr, tpr, label=f"ROC AUC = {observed['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random ranking")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend()
    save(fig, "roc_curve")

    precision, recall, _ = precision_recall_curve(labels == "worn", probabilities)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.step(recall, precision, where="post", label=f"AP = {observed['average_precision']:.4f}")
    ax.axhline(np.mean(labels == "worn"), linestyle="--", label="Positive prevalence")
    ax.set(xlabel="Recall (worn)", ylabel="Precision (worn)", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend()
    save(fig, "precision_recall_curve")

    fig, ax = plt.subplots(figsize=(7, 4))
    for metric, label in (("macro_f1", "Macro F1"), ("worn_precision", "Precision worn"), ("worn_recall", "Recall worn")):
        ax.plot([r["threshold"] for r in sweep], [r[metric] for r in sweep], marker=".", label=label)
    ax.axvline(0.5, linestyle="--", label="Default threshold")
    ax.set(xlabel="Decision threshold", ylabel="Score", ylim=(0, 1.02))
    ax.legend()
    save(fig, "threshold_analysis")

    fig, ax = plt.subplots(figsize=(6, 4))
    for weight in (None, "balanced"):
        candidates = sorted((r for r in report["candidates"] if r["class_weight"] == weight), key=lambda r: r["C"])
        ax.semilogx([r["C"] for r in candidates], [r["validation"]["macro_f1"] for r in candidates], marker="o", label=str(weight))
    ax.axhline(report["baseline"]["macro_f1"], linestyle="--", label="Dummy baseline")
    ax.set(xlabel="C", ylabel="Validation macro F1", ylim=(0, 1.02))
    ax.legend()
    save(fig, "candidate_comparison")


def evaluate(manifest: Path, model_dir: Path, output: Path):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    report, rows = load_validation(manifest, model_dir)
    labels = np.asarray([r["label"] for r in rows])
    predictions = np.asarray([r["prediction"] for r in rows])
    probabilities = np.asarray([r["worn_probability"] for r in rows])
    observed = scores(labels, predictions, probabilities)
    for key, value in observed.items():
        expected = report["selected"]["validation"][key]
        if not np.allclose(value, expected, rtol=0, atol=1e-5):
            raise ValueError(f"Saved metrics disagree with predictions: {key}")
    sweep = sweep_thresholds(labels, probabilities)
    best = max(sweep, key=lambda r: (r["macro_f1"], -abs(r["threshold"] - 0.5)))
    errors = rank_errors(rows)
    summary = {"task": report["task"], "label_mode": report["label_mode"], "split": "valid",
               "samples": len(rows), "test_evaluated": False, "default_threshold": 0.5,
               "default_metrics": observed, "best_grid_threshold": best,
               "threshold_grid": list(THRESHOLDS), "threshold_changed": False,
               "false_positives": sum(r["error_type"] == "FP" for r in errors),
               "false_negatives": sum(r["error_type"] == "FN" for r in errors),
               "manifest_sha256": report["manifest_sha256"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "evaluation"
        stage.mkdir()
        (stage / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        write_csv(stage / "thresholds.csv", sweep, ["threshold", *observed])
        write_csv(stage / "errors.csv", errors, ["sample_id", "label", "prediction", "worn_probability",
                  "error_type", "predicted_class_probability", "crop_path", "group_id", "review_status"])
        save_plots(stage, labels, probabilities, observed, sweep, report)
        stage.rename(output)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = evaluate(args.manifest, args.model_dir, args.output)
    best = result["best_grid_threshold"]
    print(f"Validation: {result['samples']} corners; macro-F1={result['default_metrics']['macro_f1']:.4f}")
    print(f"Best validation grid threshold={best['threshold']:.2f}; macro-F1={best['macro_f1']:.4f}")
    print(f"Saved to {args.output}; test not evaluated, model unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
