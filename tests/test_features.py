import csv
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
from PIL import Image

from card_grader.features import (
    FEATURE_DIM,
    MODEL_NAME,
    CornerFeatureExtractor,
    prepare_corner,
    resolve_device,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extract_features import extract_dataset, load_manifest  # noqa: E402


@pytest.fixture
def encoder(monkeypatch):
    class FakeModel(torch.nn.Module):
        num_features = FEATURE_DIM

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, batch):
            assert not torch.is_grad_enabled()
            return batch.mean(dim=(1, 2, 3))[:, None].repeat(1, FEATURE_DIM)

    def create_model(name, *, pretrained, num_classes):
        assert name == MODEL_NAME
        assert pretrained is True
        assert num_classes == 0
        return FakeModel()

    timm = ModuleType("timm")
    timm.create_model = create_model
    data = ModuleType("timm.data")
    data.resolve_model_data_config = lambda model: {
        "input_size": (3, 224, 224),
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
    }
    monkeypatch.setitem(sys.modules, "timm", timm)
    monkeypatch.setitem(sys.modules, "timm.data", data)
    return CornerFeatureExtractor(device="cpu")


@pytest.fixture
def manifest(tmp_path):
    rows = [
        {"sample_id": "test_1", "crop_path": "a.png", "split": "train", "group_id": "g1", "source_key": "s1"},
        {"sample_id": "train_2", "crop_path": "b.png", "split": "valid", "group_id": "g2", "source_key": "s2"},
        {"sample_id": "train_3", "crop_path": "c.png", "split": "train", "group_id": "g1", "source_key": "s1"},
    ]
    for i, row in enumerate(rows):
        Image.new("RGB", (40, 20), (i * 80,) * 3).save(tmp_path / row["crop_path"])
    path = tmp_path / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_padding_preserves_full_crop():
    image = Image.new("RGB", (100, 50), (255, 0, 0))
    result = np.asarray(prepare_corner(image, color_mode="rgb"))
    assert result.shape == (224, 224, 3)
    assert np.all(result[:56] == 127)
    assert np.all(result[-56:] == 127)
    assert np.all(result[56:168] == (255, 0, 0))


def test_grayscale_conversion():
    result = np.asarray(prepare_corner(Image.new("RGB", (12, 12), "red")))
    assert np.array_equal(result[..., 0], result[..., 1])
    assert np.array_equal(result[..., 1], result[..., 2])
    with pytest.raises(ValueError):
        prepare_corner(Image.new("RGB", (12, 12)), color_mode="invalid")


def test_frozen_encoder(encoder):
    assert not encoder.model.training
    assert not any(p.requires_grad for p in encoder.model.parameters())
    tensor = encoder.preprocess(Image.new("RGB", (60, 40)))
    assert tensor.shape == (3, 224, 224)
    result = encoder.encode(tensor.unsqueeze(0))
    assert result.shape == (1, 768)
    assert result.dtype == torch.float32
    assert not result.requires_grad
    with pytest.raises(ValueError):
        encoder.encode(tensor)


def test_feature_cache_order_and_split(manifest, encoder, tmp_path):
    out = tmp_path / "features"
    result = extract_dataset(manifest, out, encoder, split="train", batch_size=1)
    assert result["samples"] == 2
    assert np.load(out / "sample_ids.npy", allow_pickle=False).tolist() == ["test_1", "train_3"]
    features = np.load(out / "features.npy", allow_pickle=False)
    assert features.shape == (2, 768)
    assert not np.array_equal(features[0], features[1])
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["labels_used"] is False
    assert meta["preprocessing"]["color_mode"] == "grayscale"
    with pytest.raises(FileExistsError):
        extract_dataset(manifest, out, encoder)


def test_limit_and_partial_batch(manifest, encoder, tmp_path):
    out = tmp_path / "limited"
    extract_dataset(manifest, out, encoder, limit=3, batch_size=2)
    assert np.load(out / "features.npy").shape == (3, 768)
    out = tmp_path / "one"
    extract_dataset(manifest, out, encoder, split="train", limit=1)
    assert np.load(out / "sample_ids.npy").tolist() == ["test_1"]


@pytest.mark.parametrize("field,value", [("group_id", "g1"), ("source_key", "s1"), ("sample_id", "test_1")])
def test_manifest_rejects_leakage_and_duplicates(manifest, field, value):
    rows = load_manifest(manifest)
    rows[1][field] = value
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        load_manifest(manifest)


def test_missing_crop(manifest, encoder, tmp_path):
    (tmp_path / "a.png").unlink()
    with pytest.raises(FileNotFoundError):
        extract_dataset(manifest, tmp_path / "out", encoder)
    assert not (tmp_path / "out").exists()


def test_cpu_device():
    assert resolve_device("cpu").type == "cpu"
