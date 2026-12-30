import json

import joblib
import numpy as np
import pytest
import sklearn
import torch
from PIL import Image

from card_grader import wear_inference
from card_grader.cli import main
from card_grader.features import FEATURE_DIM, MODEL_NAME, prepare_corner
from card_grader.regions import CornerRegion
from card_grader.wear_classifier import build_classifier


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    class FakeEncoder:
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)

        def __init__(self, *, device, color_mode):
            self.device = torch.device("cpu")
            self.color_mode = color_mode
            self.calls = 0

        def preprocess(self, image):
            array = np.asarray(prepare_corner(image, color_mode=self.color_mode))
            return torch.from_numpy(array.copy()).permute(2, 0, 1).float() / 255

        def encode(self, batch):
            self.calls += 1
            assert batch.shape == (4, 3, 224, 224)
            return batch.mean(dim=(1, 2, 3))[:, None].repeat(1, FEATURE_DIM)

    monkeypatch.setattr(wear_inference, "CornerFeatureExtractor", FakeEncoder)
    directory = tmp_path / "model"
    directory.mkdir()
    x = np.repeat(np.array([[0.1], [0.2], [0.8], [0.9]]), FEATURE_DIM, axis=1)
    classifier = build_classifier(c=0.01).fit(x, ["clean", "clean", "worn", "worn"])
    joblib.dump(classifier, directory / "classifier.joblib")
    meta = {
        "task": "binary_corner_wear_not_whitening",
        "label_mode": "suggested",
        "labels": ["clean", "worn"],
        "versions": {"scikit-learn": sklearn.__version__},
        "feature_metadata": {
            "model": MODEL_NAME,
            "feature_dim": FEATURE_DIM,
            "preprocessing": {
                "color_mode": "grayscale",
                "image_size": 224,
                "pad_value": 127,
                "resize": "aspect_ratio_preserving_bicubic_pad",
                "mean": list(FakeEncoder.mean),
                "std": list(FakeEncoder.std),
            },
        },
    }
    (directory / "metrics.json").write_text(json.dumps(meta), encoding="utf-8")
    return directory


def sample_regions():
    return {
        name: CornerRegion(np.full((40, 40, 3), value, np.uint8), (0, 0, 40, 40), i == 2)
        for i, (name, value) in enumerate(zip(wear_inference.CORNER_NAMES, (20, 230, 230, 20), strict=True))
    }


def test_predict_all_corners_and_reuse(model_dir):
    predictor = wear_inference.CornerWearPredictor(model_dir, device="cpu")
    regions = dict(reversed(list(sample_regions().items())))
    report = predictor.predict(regions, geometry_status="needs_review")
    assert predictor.encoder.calls == 1
    assert report["color_mode"] == "grayscale"
    assert report["threshold"] == 0.5
    assert report["calibrated"] is False
    assert report["provisional"] is True
    assert [r["prediction"] for r in report["regions"].values()] == ["clean", "worn", "worn", "clean"]
    assert all("outer_geometry_needs_review" in r["review_reasons"] for r in report["regions"].values())
    assert "crop_clipped" in report["regions"]["bottom_right"]["review_reasons"]
    assert "crop_clipped" not in report["regions"]["top_left"]["review_reasons"]
    assert predictor.predict(regions, geometry_status="needs_review") == report
    assert predictor.encoder.calls == 2


@pytest.mark.parametrize("field,value", [("image_size", 256), ("color_mode", "invalid"), ("mean", [0, 0, 0])])
def test_incompatible_preprocessing(model_dir, field, value):
    path = model_dir / "metrics.json"
    meta = json.loads(path.read_text())
    meta["feature_metadata"]["preprocessing"][field] = value
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        wear_inference.CornerWearPredictor(model_dir)


def test_version_mismatch(model_dir):
    path = model_dir / "metrics.json"
    meta = json.loads(path.read_text())
    meta["versions"]["scikit-learn"] = "0.0"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="version differs"):
        wear_inference.CornerWearPredictor(model_dir)


def test_threshold_and_invalid_probabilities(model_dir, monkeypatch):
    predictor = wear_inference.CornerWearPredictor(model_dir)
    monkeypatch.setattr(wear_inference, "worn_probability", lambda *_: [0.5, 0.51, 0.49, 1.0])
    result = predictor.predict(sample_regions(), geometry_status="supported")
    assert result["regions"]["top_left"]["prediction"] == "clean"
    monkeypatch.setattr(wear_inference, "worn_probability", lambda *_: [0.5, 0.51, np.nan, 1.0])
    with pytest.raises(RuntimeError, match="probabilities"):
        predictor.predict(sample_regions(), geometry_status="supported")


def make_image(tmp_path):
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[60:940, 80:710] = (40, 65, 110)
    image[92:908, 112:678] = (170, 160, 140)
    path = tmp_path / "card.png"
    Image.fromarray(image).save(path)
    return path


@pytest.mark.parametrize("side", ["front", "back"])
def test_cli_integration(model_dir, tmp_path, side):
    image = make_image(tmp_path)
    args = [str(image), "--side", side, "--corners", "80", "60", "709", "60", "709", "939", "80", "939", "--whitening"]
    baseline = tmp_path / "baseline"
    output = tmp_path / "with_ai"
    assert main(args + ["--output", str(baseline)]) == 0
    assert main(args + ["--output", str(output), "--wear-model", str(model_dir), "--wear-device", "cpu"]) == 0
    original = json.loads((baseline / "report.json").read_text())
    actual = json.loads((output / "report.json").read_text())
    wear = actual.pop("corner_wear")
    # AI evidence is separate and must not change the whitening severity.
    ai_comparison = actual["damage_severity"].pop("ai_comparison")
    original["damage_severity"].pop("ai_comparison")
    assert ai_comparison["changes_severity"] is False
    assert actual == original
    assert set(wear["regions"]) == set(wear_inference.CORNER_NAMES)
    assert wear["geometry_status"] == original["edge_quality"]["status"]
    for name in wear["regions"]:
        assert (baseline / f"{name}.png").read_bytes() == (output / f"{name}.png").read_bytes()


def test_cli_missing_model(tmp_path):
    image = make_image(tmp_path)
    output = tmp_path / "result"
    assert main([str(image), "--output", str(output), "--corners", "80", "60", "709", "60", "709", "939", "80", "939", "--wear-model", str(tmp_path / "missing")]) == 1
    assert not output.exists()


def test_wear_comparison_holds_out_card_grade():
    from card_grader.wear_audit import _compare
    cards = [dict(card_id=str(i), actual=9 if i < 5 else 8,
                  damage_ratio=(i if i < 5 else i + 10)/1000, mean_worn=(9-i)/10) for i in range(10)]
    rows, scores = _compare(cards)
    assert scores["whitening"]["mae"] == 0
    assert rows[0]["average"] == (rows[0]["whitening"] + rows[0]["wear"]) / 2
    cards[0]["actual"] = 7
    changed, _ = _compare(cards)
    for k in ("wear", "whitening", "average"):
        assert changed[0][k] == rows[0][k]
    with pytest.raises(ValueError, match="distinct"):
        _compare(cards + [cards[0]])


def test_corner_views_preserve_rim_and_align_asymmetric_crops():
    from card_grader.wear_audit import _views, _TURNS

    rgb = np.arange(6*9*3, dtype=np.uint8).reshape(6, 9, 3)
    zones = np.zeros((6, 9), dtype=np.uint8)
    zones[1:, 1:] = 64
    zones[2:, 2:] = 128
    zones[4:, 4:] = 0
    original = rgb.copy()
    for name, k in _TURNS.items():
        crop, band = np.rot90(rgb, -k), np.rot90(zones, -k)
        views = _views(crop, band, name)
        np.testing.assert_array_equal(views[k], original)
        np.testing.assert_array_equal(views[4], np.fliplr(crop))
        neutral = np.rot90(views[-1], k)
        np.testing.assert_array_equal(neutral[1:, 1:], original[1:, 1:])
        assert np.all(neutral[0, 1:] == 127)
        assert np.all(neutral[1:, 0] == 127)
        assert all(v.flags.c_contiguous for v in views)
    np.testing.assert_array_equal(rgb, original)


def test_paired_auc_resamples_both_groups_of_each_card_together():
    from card_grader.wear_audit import _paired_auc_intervals

    rows = [dict(card_id=i, group=group, original=.5, fixed=score)
            for i in range(5) for group, score in (("missed", .8), ("control", .2))]
    intervals = _paired_auc_intervals(rows, ["original", "fixed"], draws=100)
    assert intervals == {"original": [0., 0.], "fixed": [.5, .5]}


def test_native_input_views_keep_original_and_preserve_aspect():
    from card_grader.wear_audit import _input_views

    profile = dict(brightness=110, contrast=24, clahe_clip=2., clahe_grid=4,
                   cdf=np.arange(1, 257) / 256, long_side=32)
    rgb = np.repeat(np.arange(128, dtype=np.uint8).reshape(8, 16, 1), 3, axis=2)
    before = rgb.copy()
    original, norm, local, matched, scaled = _input_views(rgb, profile)
    np.testing.assert_array_equal(original, before)
    assert norm.shape == local.shape == matched.shape == (8, 16)
    assert abs(norm.mean() - 110) < .5 and abs(norm.std() - 24) < .5
    assert np.all(np.diff(matched.ravel().astype(int)) >= 0)
    assert scaled.shape == (16, 32)
    flat = _input_views(np.full_like(rgb, 52), profile)
    assert np.all(flat[1] == 52) and np.all(flat[3] == 52)


def test_input_profile_excludes_validation_and_test(tmp_path):
    import hashlib
    from card_grader.wear_audit import _training_profile

    manifest = tmp_path / "manifest.csv"
    manifest.write_bytes(b"split,crop_path\ntrain,a.png\nvalid,b.png\ntest,c.png\n")
    Image.new("RGB", (20, 15), (50, 50, 50)).save(tmp_path / "a.png")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    meta = dict(manifest_sha256=digest, splits={"train": 1})
    (tmp_path / "metrics.json").write_text(json.dumps(dict(manifest_sha256=digest, feature_metadata=meta)))
    result = _training_profile(manifest, tmp_path)
    assert result["brightness"] == 50 and result["long_side"] == 20
    assert result["cdf"][49:51] == [0, 1]
    manifest.write_bytes(b"split,crop_path\ntrain,a.png\n")
    with pytest.raises(ValueError, match="manifest"):
        _training_profile(manifest, tmp_path)


def test_transfer_keeps_held_card_out_of_fit():
    from card_grader.wear_transfer import _oof, _scores

    rows = [dict(card_id=str(i), fold=i, original=.2, detected_px=0, group=group)
            for i in range(4) for group in ("control", "missed")]
    features = {mode: np.random.default_rng(seed).normal(size=(8, 6))
                for seed, mode in enumerate(("grayscale", "rgb"))}
    before = _oof(rows, features)
    rows[0]["group"] = "missed"
    after = _oof(rows, features)
    for key in before:
        np.testing.assert_array_equal(before[key][:2], after[key][:2])
    with pytest.raises(ValueError, match="Shared"):
        _scores(rows, features, np.arange(8) % 2 == 0, np.arange(8) % 2 == 1)


def test_transfer_nested_calibration_excludes_outer_fold():
    from card_grader.wear_transfer import _oof

    rows = [dict(card_id=str(i), fold=i, original=.2, detected_px=0, group=group)
            for i in range(4) for group in ("control", "missed")]
    features = {mode: np.random.default_rng(seed).normal(size=(8, 4))
                for seed, mode in enumerate(("grayscale", "rgb"))}
    before = _oof(rows, features, exclude=0)
    for x in features.values():
        x[:2] += 1000
    rows[0]["group"] = "missed"
    after = _oof(rows, features, exclude=0)
    for key in before:
        assert np.isnan(after[key][:2]).all()
        np.testing.assert_array_equal(before[key][2:], after[key][2:])


def test_triage_random_workload_matches_each_card():
    from card_grader.wear_triage import evaluate
    cards = {"a": [dict(group="missed", region="left"), dict(group="control", region="right")],
             "b": [dict(group="missed", region="left")]}
    result = evaluate(cards, {("a", "left"), ("b", "left")})
    assert result["matched_random_expected"] == 1.5
    assert result["random_probability_at_least_as_many"] == .5
    assert result["mixed_hits"] == result["mixed_selected"] == 1
    assert result["missed_hits"] == 2


def test_triage_empty_and_full_workload():
    from card_grader.wear_triage import evaluate
    cards = {"a": [dict(group="missed", region="left"), dict(group="control", region="right")]}
    for chosen in (set(), {("a", "left"), ("a", "right")}):
        result = evaluate(cards, chosen)
        assert result["random_probability_at_least_as_many"] == 1
        assert result["gain"] == 0
