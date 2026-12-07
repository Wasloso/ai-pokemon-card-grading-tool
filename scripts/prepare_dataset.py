"""Prepare native-resolution corner crops and a review manifest from COCO."""

import argparse
import csv
import json
import math
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageChops

from audit_dataset import source_key

SPLITS = ("train", "valid", "test")
RATIOS = (0.7, 0.2, 0.1)
SUGGESTED_LABELS = {"Corner": "clean", "Damaged Corner": "worn"}
FIELDS = (
    "sample_id", "crop_path", "source_path", "original_split", "split",
    "source_key", "group_id", "image_id", "annotation_id", "coco_category",
    "suggested_label", "wear_label", "whitening_label", "side", "layout",
    "review_status", "review_notes", "bbox_x", "bbox_y", "bbox_width",
    "bbox_height", "crop_left", "crop_top", "crop_right", "crop_bottom",
    "crop_width", "crop_height", "bbox_touches_image", "crop_clipped",
    "overlapping_corner_annotation", "near_grayscale",
)


def assign_splits(groups: set[str], seed: int = 42) -> dict[str, str]:
    """Split source groups, never individual photos or corner crops."""
    if len(groups) < 3:
        raise ValueError("At least three independent groups are required")
    ordered = sorted(groups)
    random.Random(seed).shuffle(ordered)
    targets = [len(ordered) * ratio for ratio in RATIOS]
    counts = [math.floor(target) for target in targets]
    remainder = len(ordered) - sum(counts)
    order = sorted(range(3), key=lambda i: (-(targets[i] - counts[i]), i))
    for i in order[:remainder]:
        counts[i] += 1
    for i in range(3):
        if counts[i] == 0:
            donor = max(range(3), key=lambda j: counts[j])
            counts[donor] -= 1
            counts[i] += 1
    result = {}
    start = 0
    for split, count in zip(SPLITS, counts):
        result.update(dict.fromkeys(ordered[start:start + count], split))
        start += count
    return result


def crop_bounds(bbox, width: int, height: int, padding: float = 0.15):
    """Square crop around a COCO box; clip to image without interpolation."""
    x, y, w, h = map(float, bbox)
    if not all(map(math.isfinite, (x, y, w, h, padding))):
        raise ValueError("Non-finite crop parameters")
    if w <= 0 or h <= 0 or width <= 0 or height <= 0 or padding < 0:
        raise ValueError("Invalid crop parameters")
    if x + w <= 0 or y + h <= 0 or x >= width or y >= height:
        raise ValueError("Bounding box outside image")
    cx, cy = x + w / 2, y + h / 2
    half = max(w, h) * (0.5 + padding)
    raw = (math.floor(cx - half), math.floor(cy - half),
           math.ceil(cx + half), math.ceil(cy + half))
    bounds = (max(0, raw[0]), max(0, raw[1]),
              min(width, raw[2]), min(height, raw[3]))
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        raise ValueError("Empty crop")
    touches = x <= 0 or y <= 0 or x + w >= width or y + h >= height
    return bounds, raw != bounds, touches


def _overlap(a, b) -> float:
    x, y, w, h = a
    u, v, p, q = b
    intersection = max(0, min(x + w, u + p) - max(x, u)) * max(
        0, min(y + h, v + q) - max(y, v)
    )
    return intersection / min(w * h, p * q)


def _read_group_map(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"source_key", "card_id"}.issubset(reader.fieldnames or []):
            raise ValueError("Group CSV requires source_key and card_id columns")
        for row in reader:
            key = row["source_key"].strip().casefold()
            card = row["card_id"].strip().casefold()
            if not key or not card or (key in result and result[key] != card):
                raise ValueError("Empty or conflicting physical-card mapping")
            result[key] = card
    return result


def build_plan(root: Path, *, padding: float = 0.15, seed: int = 42,
               groups_csv: Path | None = None):
    """Read annotations, preserve provenance and allocate whole groups."""
    if not math.isfinite(padding) or padding < 0:
        raise ValueError("Padding must be finite and non-negative")
    mapping = _read_group_map(groups_csv)
    rows = []
    seen_keys = set()
    seen_ids = set()
    image_sizes = {}
    for original_split in SPLITS:
        folder = root / original_split
        data = json.loads((folder / "_annotations.coco.json").read_text(encoding="utf-8"))
        images = {item["id"]: item for item in data["images"]}
        categories = {item["id"]: item["name"] for item in data["categories"]}
        if len(images) != len(data["images"]) or len(categories) != len(data["categories"]):
            raise ValueError(f"Duplicate image or category ID in {original_split}")
        annotations = defaultdict(list)
        for ann in data["annotations"]:
            if ann["image_id"] not in images or ann["category_id"] not in categories:
                raise ValueError(f"Dangling annotation in {original_split}")
            category = categories[ann["category_id"]]
            if category in SUGGESTED_LABELS and not ann.get("iscrowd", 0):
                annotations[ann["image_id"]].append((ann, category))
        for image_id, image in sorted(images.items()):
            filename = image["file_name"]
            if Path(filename).name != filename or "/" in filename or "\\" in filename or filename in {"", ".", ".."}:
                raise ValueError(f"Expected a plain COCO filename: {filename}")
            key = source_key(filename)
            seen_keys.add(key)
            if image_id not in annotations:
                continue
            group = f"card:{mapping[key]}" if key in mapping else f"source:{key}"
            source = (Path(original_split) / filename).as_posix()
            size = (image["width"], image["height"])
            if source in image_sizes and image_sizes[source] != size:
                raise ValueError(f"Conflicting dimensions: {source}")
            image_sizes[source] = size
            corners = sorted(annotations[image_id], key=lambda entry: entry[0]["id"])
            boxes = [tuple(map(float, ann["bbox"])) for ann, _ in corners]
            bounds_list = [crop_bounds(box, *size, padding) for box in boxes]
            for i, ((ann, category), box) in enumerate(zip(corners, boxes)):
                bounds, clipped, touches = bounds_list[i]
                overlap = any(_overlap(box, other) >= 0.5 for j, other in enumerate(boxes) if j != i)
                sample = f"{original_split}_{image_id}_{ann['id']}"
                if sample in seen_ids:
                    raise ValueError(f"Duplicate sample ID: {sample}")
                seen_ids.add(sample)
                left, top, right, bottom = bounds
                rows.append(dict(zip(FIELDS, (
                    sample, f"corners/{sample}.png", source, original_split, "",
                    key, group, image_id, ann["id"], category, SUGGESTED_LABELS[category],
                    "", "", "unknown", "unknown", "pending", "", *box,
                    *bounds, right - left, bottom - top, touches, clipped, overlap, "",
                ))))
    unknown = set(mapping) - seen_keys
    if unknown:
        raise ValueError(f"Unknown source keys in group CSV: {sorted(unknown)[:5]}")
    assignment = assign_splits({row["group_id"] for row in rows}, seed)
    for row in rows:
        row["split"] = assignment[row["group_id"]]
    return rows, image_sizes


def _near_grayscale(image: Image.Image) -> bool:
    r, g, b = image.split()
    spread = ImageChops.lighter(
        ImageChops.lighter(ImageChops.difference(r, g), ImageChops.difference(r, b)),
        ImageChops.difference(g, b),
    )
    return sum(spread.histogram()[:3]) >= 0.98 * image.width * image.height


def _summary(rows, *, seed, padding, plan_only, groups_csv):
    per_split = {}
    for split in SPLITS:
        subset = [row for row in rows if row["split"] == split]
        per_split[split] = {
            "groups": len({row["group_id"] for row in subset}),
            "source_keys": len({row["source_key"] for row in subset}),
            "images": len({row["source_path"] for row in subset}),
            "crops": len(subset),
            "suggested_labels": dict(Counter(row["suggested_label"] for row in subset)),
            "bbox_touches_image": sum(row["bbox_touches_image"] for row in subset),
            "crop_clipped": sum(row["crop_clipped"] for row in subset),
            "overlapping_corner_annotations": sum(row["overlapping_corner_annotation"] for row in subset),
        }
        if not plan_only:
            per_split[split]["near_grayscale_images"] = len({
                row["source_path"] for row in subset if row["near_grayscale"]
            })
    return {
        "method": "coco_corner_crops_v1", "plan_only": plan_only,
        "seed": seed, "padding": padding, "split_target_unit": "groups",
        "grouping": "source_key_with_optional_card_id" if groups_csv else "source_key_only",
        "groups": len({row["group_id"] for row in rows}), "crops": len(rows),
        "images_with_corner_annotations": len({row["source_path"] for row in rows}),
        "verified_labels": 0, "splits": per_split,
        "limitations": ["COCO classes are unverified suggestions, not whitening labels",
                        "Source keys do not establish physical-card identity",
                        "No perceptual or exact-image duplicate detection across different source keys",
                        "Group split is not class-stratified"],
    }


def prepare_dataset(root: Path, output: Path, *, padding: float = 0.15,
                    seed: int = 42, plan_only: bool = False,
                    groups_csv: Path | None = None) -> dict:
    """Write plan or crops atomically; never overwrite a reviewed manifest."""
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}; choose a new directory")
    rows, sizes = build_plan(root, padding=padding, seed=seed, groups_csv=groups_csv)
    by_image = defaultdict(list)
    for row in rows:
        by_image[row["source_path"]].append(row)
    if not plan_only:
        missing = [source for source in by_image if not (root / source).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing source images, e.g. {missing[0]}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        if not plan_only:
            (stage / "corners").mkdir()
            for source, entries in by_image.items():
                with Image.open(root / source) as original:
                    if original.size != sizes[source]:
                        raise ValueError(f"COCO/image dimension mismatch: {source}")
                    # COCO coordinates refer to the stored pixels; do not rotate using EXIF.
                    image = original.convert("RGB")
                gray = _near_grayscale(image)
                for row in entries:
                    bounds = tuple(row[f"crop_{name}"] for name in ("left", "top", "right", "bottom"))
                    image.crop(bounds).save(stage / row["crop_path"])
                    row["near_grayscale"] = gray
        with (stage / ("plan.csv" if plan_only else "manifest.csv")).open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        report = _summary(rows, seed=seed, padding=padding, plan_only=plan_only, groups_csv=groups_csv)
        (stage / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        stage.rename(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed/corners_v1"))
    parser.add_argument("--padding", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--groups-csv", type=Path)
    args = parser.parse_args()
    try:
        report = prepare_dataset(args.root, args.output, padding=args.padding,
                                 seed=args.seed, plan_only=args.plan_only,
                                 groups_csv=args.groups_csv)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Dataset preparation failed: {exc}\n")
    print(f"{'Planned' if args.plan_only else 'Prepared'} {report['crops']} crops in {report['groups']} groups")
    for split, stats in report["splits"].items():
        print(f"{split}: {stats['groups']} groups, {stats['crops']} crops, {stats['suggested_labels']}")
    print(f"Saved to {args.output}; labels pending review")


if __name__ == "__main__":
    main()
