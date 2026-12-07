import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_models import (
    evaluate,
    load_validation,
    rank_errors,
    scores,
    sweep_thresholds,
)


@pytest.fixture
def dataset(tmp_path):
    manifest = tmp_path / "manifest.csv"
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    rows = [dict(sample_id=f"s{i}", split=split, group_id=f"g{i}", source_key=f"src{i}",
                 crop_path=f"corners/s{i}.png", suggested_label=label, wear_label="", review_status="pending")
            for i, (split, label) in enumerate([("valid", "clean"), ("valid", "clean"),
                 ("valid", "worn"), ("valid", "worn"), ("test", "worn")])]
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = np.array(["clean", "clean", "worn", "worn"])
    probs = np.array([.1, .9, .2, .8])
    pred = np.where(probs > .5, "worn", "clean")
    metrics = scores(labels, pred, probs)
    report = dict(task="binary_corner_wear_not_whitening", label_mode="suggested", test_evaluated=False,
                  manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  selected={"validation": metrics}, baseline=metrics,
                  candidates=[dict(C=.01, class_weight=w, validation=metrics) for w in (None, "balanced")])
    (model_dir / "metrics.json").write_text(json.dumps(report))
    predictions = model_dir / "validation_predictions.csv"
    with predictions.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "label", "prediction", "worn_probability"])
        writer.writerows(zip(["s0", "s1", "s2", "s3"], labels, pred, probs, strict=True))
    return manifest, model_dir, predictions


def test_threshold_tie_and_counts():
    y = np.array(["clean", "worn"])
    p = np.array([.5, .8])
    r = next(r for r in sweep_thresholds(y, p) if r["threshold"] == .5)
    assert r["confusion_matrix"] == [[1, 0], [0, 1]]


def test_error_ranking(dataset):
    manifest, model, _ = dataset
    _, rows = load_validation(manifest, model)
    errors = rank_errors(rows)
    assert [r["error_type"] for r in errors] == ["FP", "FN"]
    assert errors[0]["sample_id"] == "s1"


def test_reject_test_prediction(dataset):
    manifest, model, predictions = dataset
    with predictions.open("a") as f:
        f.write("s4,worn,worn,0.9\n")
    with pytest.raises(ValueError, match="Unexpected"):
        load_validation(manifest, model)


def test_reject_changed_manifest(dataset):
    manifest, model, _ = dataset
    with manifest.open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="Manifest changed"):
        load_validation(manifest, model)


@pytest.mark.parametrize("bad", ["nan", "1.5", "-0.1"])
def test_reject_invalid_probability(dataset, bad):
    manifest, model, predictions = dataset
    predictions.write_text(predictions.read_text().replace("s0,clean,clean,0.1", f"s0,clean,clean,{bad}"))
    with pytest.raises(ValueError, match="Invalid probability"):
        load_validation(manifest, model)


def test_evaluation_outputs(dataset, tmp_path):
    manifest, model, _ = dataset
    output = tmp_path / "evaluation"
    result = evaluate(manifest, model, output)
    assert result["test_evaluated"] is False
    assert result["threshold_changed"] is False
    assert result["false_positives"] == result["false_negatives"] == 1
    assert len(list(output.glob("*.png"))) == 5
    assert (output / "errors.csv").exists()
    with pytest.raises(FileExistsError):
        evaluate(manifest, model, output)
