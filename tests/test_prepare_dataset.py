import csv
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_dataset import assign_splits, crop_bounds, prepare_dataset  # noqa: E402


def _dataset(root):
    for split, names in {
        "train": ["A.rf.1.png", "B.rf.1.png"],
        "valid": ["A.rf.2.png", "C.rf.1.png"],
        "test": ["D.rf.1.png", "E.rf.1.png"],
    }.items():
        folder = root / split
        folder.mkdir(parents=True)
        images, annotations = [], []
        for i, name in enumerate(names):
            image = Image.new("RGB", (100, 80), (50, 80, 120))
            image.putpixel((5, 6), (255, 255, 255))
            image.save(folder / name)
            images.append({"id": i, "file_name": name, "width": 100, "height": 80})
            for j, (category, box) in enumerate([
                (1, [5, 6, 10, 14]), (4, [90, 70, 10, 10]), (8, [30, 30, 5, 5]),
            ]):
                annotations.append({"id": 3 * i + j, "image_id": i,
                                    "category_id": category, "bbox": box})
        data = {"images": images, "annotations": annotations, "categories": [
            {"id": 1, "name": "Corner"}, {"id": 4, "name": "Damaged Corner"},
            {"id": 8, "name": "Scratch"},
        ]}
        (folder / "_annotations.coco.json").write_text(json.dumps(data))


def _rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_group_split_reproducible():
    groups = {str(i) for i in range(100)}
    first = assign_splits(groups)
    assert first == assign_splits(set(reversed(sorted(groups))))
    assert list(first.values()).count("train") == 70
    assert list(first.values()).count("valid") == 20
    assert list(first.values()).count("test") == 10
    assert set(assign_splits({"a", "b", "c"}).values()) == {"train", "valid", "test"}
    with pytest.raises(ValueError):
        assign_splits({"a", "b"})


def test_crop_bounds_preserves_annotation_and_clips():
    bounds, clipped, touches = crop_bounds([20.2, 30.5, 10, 20], 100, 100)
    assert bounds == (12, 27, 39, 54)
    assert not clipped and not touches
    bounds, clipped, touches = crop_bounds([95, 95, 5.2, 5.2], 100, 100)
    assert bounds[2:] == (100, 100)
    assert clipped and touches


@pytest.mark.parametrize("bbox", [[0, 0, 0, 3], [110, 0, 3, 3], [float("nan"), 0, 3, 3]])
def test_invalid_bbox(bbox):
    with pytest.raises(ValueError):
        crop_bounds(bbox, 100, 100)


def test_full_dataset_and_pending_labels(tmp_path):
    root, out = tmp_path / "raw", tmp_path / "out"
    _dataset(root)
    summary = prepare_dataset(root, out)
    rows = _rows(out / "manifest.csv")
    assert summary["crops"] == len(rows) == 12
    assert summary["groups"] == 5
    assert len({r["split"] for r in rows if r["source_key"] == "a"}) == 1
    assert {r["suggested_label"] for r in rows} == {"clean", "worn"}
    assert all(r["review_status"] == "pending" and not r["wear_label"] and
               not r["whitening_label"] and r["side"] == "unknown" for r in rows)
    assert len(list((out / "corners").glob("*.png"))) == 12
    for row in rows:
        with Image.open(root / row["source_path"]) as source, Image.open(out / row["crop_path"]) as crop:
            bounds = tuple(int(row[f"crop_{name}"]) for name in ("left", "top", "right", "bottom"))
            assert crop.tobytes() == source.crop(bounds).tobytes()
    with pytest.raises(FileExistsError):
        prepare_dataset(root, out)


def test_physical_group_override(tmp_path):
    root = tmp_path / "raw"
    _dataset(root)
    mapping = tmp_path / "groups.csv"
    mapping.write_text("source_key,card_id\na,card_001\nb,card_001\n")
    out = tmp_path / "plan"
    prepare_dataset(root, out, groups_csv=mapping, plan_only=True)
    rows = _rows(out / "plan.csv")
    group = [r for r in rows if r["source_key"] in {"a", "b"}]
    assert {r["group_id"] for r in group} == {"card:card_001"}
    assert len({r["split"] for r in group}) == 1
    assert not (out / "corners").exists()
    assert not (out / "manifest.csv").exists()


def test_missing_image_fails_without_partial_output(tmp_path):
    root, out = tmp_path / "raw", tmp_path / "out"
    _dataset(root)
    (root / "train" / "A.rf.1.png").unlink()
    with pytest.raises(FileNotFoundError):
        prepare_dataset(root, out)
    assert not out.exists()
    prepare_dataset(root, out, plan_only=True)
    assert (out / "plan.csv").exists()


def test_dimension_mismatch_fails_without_partial_output(tmp_path):
    root, out = tmp_path / "raw", tmp_path / "out"
    _dataset(root)
    Image.new("RGB", (40, 40)).save(root / "train" / "A.rf.1.png")
    with pytest.raises(ValueError, match="dimension mismatch"):
        prepare_dataset(root, out)
    assert not out.exists()


def test_overlap_and_grayscale(tmp_path):
    root, out = tmp_path / "raw", tmp_path / "out"
    _dataset(root)
    path = root / "train" / "_annotations.coco.json"
    data = json.loads(path.read_text())
    data["annotations"][1]["bbox"] = data["annotations"][0]["bbox"]
    path.write_text(json.dumps(data))
    Image.new("RGB", (100, 80), (120, 120, 120)).save(root / "train" / "A.rf.1.png")
    prepare_dataset(root, out)
    rows = _rows(out / "manifest.csv")
    subset = [r for r in rows if r["source_path"] == "train/A.rf.1.png"]
    assert len(subset) == 2
    assert all(r["overlapping_corner_annotation"] == "True" and r["near_grayscale"] == "True" for r in subset)
