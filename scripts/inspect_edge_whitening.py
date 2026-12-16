import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from card_grader.edge_regions import extract_edge_regions
from card_grader.edge_whitening import detect_edge_whitening
from card_grader.images import load_image
from card_grader.whitening import WHITENING_PROFILES, draw_whitening, is_near_grayscale


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segment-length", type=float, default=80.0)
    parser.add_argument("--version", choices=("v1", "v2"), default="v2")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output already exists; choose a new directory")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    image = load_image(args.image)
    matrix = np.asarray(report["homography"], dtype=np.float64)
    layout = report.get("layout_assessment", {}).get("candidate")
    side = report.get("card_side")
    if layout not in WHITENING_PROFILES or (side, layout) not in {
        ("back", "blue"), ("front", "yellow"), ("front", "silver")
    }:
        parser.error("A supported card-side and border layout are required")
    if layout == "silver":
        rectified = cv2.warpPerspective(image, matrix, (630, 880))
        if is_near_grayscale(rectified):
            parser.error("Cannot analyze silver borders in monochrome card images")
    status = report["edge_quality"]["status"]
    regions = extract_edge_regions(image, matrix)
    results = {name: detect_edge_whitening(region, matrix, name, layout=layout,
                                           geometry_status=status, segment_length=args.segment_length, version=args.version)
               for name, region in regions.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"image": str(args.image), "geometry_status": status, "layout": layout,
               "method": f"local_edge_whitening_{args.version}", "segment_length": args.segment_length,
               "provisional": True, "regions": {}}
    for name, result in results.items():
        region = regions[name]
        entry = dict(result.metrics)
        Image.fromarray(region.crop.image).save(args.output / f"{name}.png")
        if entry["status"] != "unavailable":
            mask_path = f"{name}_mask.png"
            preview_path = f"{name}_preview.png"
            Image.fromarray(result.mask.astype(np.uint8) * 255).save(args.output / mask_path)
            Image.fromarray(draw_whitening(region.crop.image, result.mask)).save(args.output / preview_path)
            entry.update(mask=mask_path, preview=preview_path)
        summary["regions"][name] = entry
    statuses = [r.metrics["status"] for r in results.values()]
    summary["status"] = ("measured" if all(s == "measured" for s in statuses)
                         else "unavailable" if all(s == "unavailable" for s in statuses) else "partial")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved edge whitening candidates to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
