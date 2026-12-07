import csv
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

from card_grader.wear_classifier import build_classifier, fit_candidates

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_classifier import (  # noqa: E402
    FEATURE_DIM, INPUT_KEYS, MODEL_NAME, load_training_data, select_labeled, train,
)


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(42)
    rows = []
    features = rng.normal(size=(24, FEATURE_DIM)).astype(np.float32)
    for i, split in enumerate(["train"] * 12 + ["valid"] * 8 + ["test"] * 4):
        label = "worn" if i % 2 else "clean"
        features[i, :10] += 5 if label == "worn" else -5
        rows.append(dict(sample_id=f"sample_{i}", crop_path=f"{i}.png", split=split,
                         group_id=f"g{i}", source_key=f"s{i}", suggested_label=label,
                         wear_label="", review_status="pending"))
    manifest = tmp_path / "manifest.csv"
    def write_rows():
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_rows()
    digest = hashlib.sha256(json.dumps(
        [[row[key] for key in INPUT_KEYS] for row in rows], separators=(",", ":")
    ).encode()).hexdigest()
    np.save(tmp_path / "features.npy", features)
    np.save(tmp_path / "sample_ids.npy", np.array([r["sample_id"] for r in rows]))
    (tmp_path / "metadata.json").write_text(json.dumps({
        "model": MODEL_NAME, "feature_dim": FEATURE_DIM, "samples": len(rows),
        "splits": {"train": 12, "valid": 8, "test": 4}, "labels_used": False,
        "input_rows_sha256": digest,
    }))
    return manifest, rows, features, write_rows


def test_scaler_fits_only_training():
    x = np.array([[0., 1.], [1., 2.], [8., 9.], [9., 10.]])
    y = np.array(["clean", "clean", "worn", "worn"])
    model, _, _, _ = fit_candidates(x, y, x + 100, y)
    assert np.allclose(model.named_steps["scaler"].mean_, x.mean(axis=0))


def test_class_weights():
    assert build_classifier(.1, True).named_steps["classifier"].class_weight == "balanced"


def test_id_alignment_after_reordering(dataset):
    manifest, rows, x, write = dataset
    rows.reverse()
    write()
    loaded, ordered, _ = load_training_data(manifest, manifest.parent)
    assert ordered[0]["sample_id"] == "sample_0"
    assert np.array_equal(loaded, x)


def test_review_changes_do_not_invalidate_features(dataset):
    manifest, rows, _, write = dataset
    rows[0].update(wear_label="worn", review_status="verified")
    rows[1]["review_status"] = "excluded"
    write()
    x, ordered, _ = load_training_data(manifest, manifest.parent)
    _, y, ids = select_labeled(x, ordered, "train", "verified")
    assert ids == ["sample_0"] and y.tolist() == ["worn"]
    _, y, ids = select_labeled(x, ordered, "train", "suggested")
    assert len(y) == 11 and y[0] == "worn" and "sample_1" not in ids


def test_test_split_held_out(dataset):
    _, rows, x, _ = dataset
    with pytest.raises(ValueError, match="held out"):
        select_labeled(x, rows, "test", "suggested")


def test_group_leakage(dataset):
    manifest, rows, _, write = dataset
    rows[-1]["group_id"] = rows[0]["group_id"]
    write()
    with pytest.raises(ValueError, match="leakage"):
        load_training_data(manifest, manifest.parent)


def test_input_hash_mismatch(dataset):
    manifest, rows, _, write = dataset
    rows[0]["crop_path"] = "other.png"
    write()
    with pytest.raises(ValueError, match="hash mismatch"):
        load_training_data(manifest, manifest.parent)


def test_nonfinite_features(dataset):
    manifest, _, x, _ = dataset
    x[0, 0] = np.nan
    np.save(manifest.parent / "features.npy", x)
    with pytest.raises(ValueError, match="Non-finite"):
        load_training_data(manifest, manifest.parent)


def test_end_to_end(dataset):
    manifest, _, _, _ = dataset
    output = manifest.parent / "model"
    report = train(manifest, manifest.parent, output, threads=1)
    assert report["test_evaluated"] is False
    assert len(report["candidates"]) == 8
    assert report["selected"]["validation"]["macro_f1"] == max(
        r["validation"]["macro_f1"] for r in report["candidates"]
    )
    model = joblib.load(output / "classifier.joblib")
    assert model.n_features_in_ == FEATURE_DIM
    with (output / "validation_predictions.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8 and {r["sample_id"] for r in rows} == {f"sample_{i}" for i in range(12, 20)}
    with pytest.raises(FileExistsError):
        train(manifest, manifest.parent, output)
