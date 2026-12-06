# Audit COCO annotations and source-name leakage before training
import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageChops


def source_key(filename: str) -> str:
    return Path(filename).stem.split('.rf.', 1)[0].casefold()


def audit_dataset(root: Path, *, check_images: bool = False) -> dict:
    splits = {}
    groups = {}
    filenames = {}
    categories = Counter()
    for split in ('train', 'valid', 'test'):
        folder = root / split
        data = json.loads((folder / '_annotations.coco.json').read_text(encoding='utf-8'))
        images = {item['id']: item for item in data['images']}
        classes = {item['id']: item['name'] for item in data['categories']}
        counts = Counter({name: 0 for name in classes.values()})
        groups[split] = {source_key(item['file_name']) for item in images.values()}
        filenames[split] = {item['file_name'] for item in images.values()}
        invalid = outside = 0
        corner_counts = Counter()
        for ann in data['annotations']:
            image = images.get(ann['image_id'])
            name = classes.get(ann['category_id'])
            box = ann.get('bbox', [])
            if image is None or name is None or len(box) != 4:
                invalid += 1
                continue
            x, y, w, h = box
            counts[name] += 1
            if name in ('Corner', 'Damaged Corner'):
                corner_counts[ann['image_id']] += 1
            if w <= 0 or h <= 0:
                invalid += 1
            if x < -1e-6 or y < -1e-6 or x+w > image['width']+1e-6 or y+h > image['height']+1e-6:
                outside += 1
        categories.update(counts)
        stats = {
            'images': len(data['images']),
            'annotations': len(data['annotations']),
            'class_counts': dict(counts),
            'source_names': len(groups[split]),
            'invalid_annotations': invalid,
            'out_of_bounds_boxes': outside,
            'declared_sizes': dict(Counter(f"{i['width']}x{i['height']}" for i in images.values())),
            'corners_per_image': dict(Counter(corner_counts[i] for i in images)),
        }
        if check_images:
            checked = near_gray = failed = mismatch = 0
            for image in images.values():
                try:
                    with Image.open(folder / image['file_name']) as im:
                        if im.size != (image['width'], image['height']):
                            mismatch += 1
                        r, g, b = im.convert('RGB').split()
                        spread = ImageChops.lighter(ImageChops.lighter(ImageChops.difference(r, g), ImageChops.difference(r, b)), ImageChops.difference(g, b))
                        # At least 98% of pixels differ by <= 2 RGB levels.
                        near_gray += sum(spread.histogram()[:3]) / (im.width * im.height) >= 0.98
                        checked += 1
                except (OSError, ValueError):
                    failed += 1
            stats['image_checks'] = {'checked': checked, 'near_grayscale': near_gray, 'unreadable_or_missing': failed, 'size_mismatch': mismatch}
        splits[split] = stats
    shared = {f'{a}_{b}': sorted(groups[a] & groups[b]) for a, b in combinations(groups, 2)}
    all_groups = set.union(*groups.values())
    return {
        'splits': splits,
        'total_images': sum(s['images'] for s in splits.values()),
        'total_annotations': sum(s['annotations'] for s in splits.values()),
        'class_counts': dict(categories),
        'unique_source_names': len(all_groups),
        'cross_split_source_names': sorted(k for k in all_groups if sum(k in g for g in groups.values()) > 1),
        'shared_source_names': shared,
        'exact_filename_overlap': {f'{a}_{b}': len(filenames[a] & filenames[b]) for a, b in combinations(filenames, 2)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, default=Path('runs/dataset_audit.json'))
    parser.add_argument('--check-images', action='store_true')
    args = parser.parse_args()
    report = audit_dataset(args.root, check_images=args.check_images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f"Images: {report['total_images']}; annotations: {report['total_annotations']}")
    print(f"Cross-split source names: {len(report['cross_split_source_names'])}")
    print(f'Report saved to {args.output}')


if __name__ == '__main__':
    main()
