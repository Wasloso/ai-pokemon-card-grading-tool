"""Extract and cache corner features without using any class labels."""

import argparse
import csv
import hashlib
import importlib.metadata as metadata
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from card_grader.features import (
    FEATURE_DIM,
    IMAGE_SIZE,
    MODEL_NAME,
    PAD_VALUE,
    CornerFeatureExtractor,
)

SPLITS = ("train", "valid", "test")


def load_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"sample_id", "crop_path", "split", "group_id", "source_key"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Manifest is missing required columns")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest is empty")
    ids = set()
    paths = set()
    group_splits = {}
    source_splits = {}
    for row in rows:
        if any(not row[key].strip() for key in required):
            raise ValueError("Empty required manifest field")
        sample_id = row["sample_id"]
        split = row["split"]
        if sample_id in ids or row["crop_path"] in paths or split not in SPLITS:
            raise ValueError(f"Duplicate ID/path or invalid split: {sample_id}")
        ids.add(sample_id)
        paths.add(row["crop_path"])
        for mapping, key in ((group_splits, "group_id"), (source_splits, "source_key")):
            if mapping.setdefault(row[key], split) != split:
                raise ValueError(f"Split leakage in {key}: {row[key]}")
    return rows


class CornerDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict], preprocess):
        self.root = root.resolve()
        self.rows = rows
        self.preprocess = preprocess
        self.paths = []
        for row in rows:
            relative = Path(row["crop_path"])
            path = (self.root / relative).resolve()
            if relative.is_absolute() or not path.is_relative_to(self.root):
                raise ValueError(f"Crop path outside dataset: {relative}")
            if not path.is_file():
                raise FileNotFoundError(path)
            self.paths.append(path)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            row = self.rows[index]
            if row.get("crop_width") and row.get("crop_height"):
                expected = (int(row["crop_width"]), int(row["crop_height"]))
                if image.size != expected:
                    raise ValueError(f"Crop size mismatch: {self.paths[index]}")
            return self.preprocess(image), row["sample_id"]


def extract_dataset(
    manifest: Path,
    output: Path,
    encoder,
    *,
    split: str = "all",
    limit: int | None = None,
    batch_size: int = 16,
) -> dict:
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError("Batch size and limit must be positive")
    if split not in (*SPLITS, "all"):
        raise ValueError(f"Invalid split: {split}")
    rows = load_manifest(manifest)
    rows = [row for row in rows if split == "all" or row["split"] == split]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("No samples selected")
    dataset = CornerDataset(manifest.parent, rows, encoder.preprocess)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    features = np.empty((len(rows), FEATURE_DIM), dtype=np.float32)
    sample_ids = []
    start = time.perf_counter()
    for batch, ids in loader:
        values = encoder.encode(batch).numpy()
        if values.shape != (len(ids), FEATURE_DIM) or not np.isfinite(values).all():
            raise RuntimeError("Invalid feature batch")
        offset = len(sample_ids)
        features[offset:offset + len(ids)] = values
        sample_ids.extend(ids)
        if len(sample_ids) == len(rows) or len(sample_ids) % (batch_size * 20) == 0:
            print(f"Extracted {len(sample_ids)}/{len(rows)} corners", flush=True)
    if sample_ids != [row["sample_id"] for row in rows]:
        raise RuntimeError("Feature order does not match manifest")
    versions = {}
    for name in ("torch", "torchvision", "timm", "numpy", "Pillow"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    summary = {
        "model": MODEL_NAME,
        "feature_dim": FEATURE_DIM,
        "samples": len(rows),
        "splits": {key: sum(row["split"] == key for row in rows) for key in SPLITS},
        "selection": {"split": split, "limit": limit},
        "batch_size": batch_size,
        "device": str(encoder.device),
        "preprocessing": {
            "color_mode": encoder.color_mode,
            "image_size": IMAGE_SIZE,
            "resize": "aspect_ratio_preserving_bicubic_pad",
            "pad_value": PAD_VALUE,
            "mean": encoder.mean,
            "std": encoder.std,
        },
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "input_rows_sha256": hashlib.sha256(
            json.dumps([
                [row[key] for key in ("sample_id", "crop_path", "split", "group_id", "source_key")]
                for row in rows
            ], separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "versions": versions,
        "elapsed_seconds": time.perf_counter() - start,
        "labels_used": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "features"
        stage.mkdir()
        np.save(stage / "features.npy", features, allow_pickle=False)
        np.save(stage / "sample_ids.npy", np.asarray(sample_ids, dtype=str), allow_pickle=False)
        (stage / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        stage.rename(output)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("all", *SPLITS), default="all")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--color-mode", choices=("grayscale", "rgb"), default="grayscale")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive")
    encoder = CornerFeatureExtractor(device=args.device, color_mode=args.color_mode)
    result = extract_dataset(
        args.manifest, args.output, encoder,
        split=args.split, limit=args.limit, batch_size=args.batch_size,
    )
    print(f"Saved {result['samples']} x {FEATURE_DIM} features to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
