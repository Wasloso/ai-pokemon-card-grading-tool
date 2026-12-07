import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from card_grader.edge_regions import extract_edge_regions
from card_grader.images import load_image


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.output.exists():
        parser.error("Output already exists; choose a new directory")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    image = load_image(args.image)
    matrix = np.asarray(report["homography"], dtype=np.float64)
    regions = extract_edge_regions(image, matrix)
    args.output.mkdir(parents=True, exist_ok=False)

    summary = {
        "method": "nominal_straight_edge_v1",
        "distance_units": "normalized_card_pixels",
        "area_units": "native_crop_pixels",
        "geometry_status": report["edge_quality"]["status"],
        "image": str(args.image),
        "regions": {},
    }
    for name, region in regions.items():
        Image.fromarray(region.crop.image).save(args.output / f"{name}.png")
        entry = {
            "bounds": region.crop.bounds,
            "clipped": region.crop.clipped,
            "masks": {},
        }
        preview = region.crop.image.copy()
        for kind in ("roi", "card", "analysis", "reference", "boundary"):
            mask = getattr(region, f"{kind}_mask")
            filename = f"{name}_{kind}.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(args.output / filename)
            entry["masks"][kind] = {"file": filename, "pixels": int(mask.sum())}

        for mask, color in ((region.analysis_mask, (255, 170, 0)),
                            (region.reference_mask, (0, 200, 255))):
            preview[mask] = np.rint(0.55 * preview[mask] + 0.45 * np.array(color)).astype(np.uint8)
        Image.fromarray(preview).save(args.output / f"{name}_preview.png")
        summary["regions"][name] = entry

    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {len(regions)} edge regions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
