import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from card_grader.geometry import detect_card_corners, rectify_card
from card_grader.images import load_image
from card_grader.regions import extract_corner_regions

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze card geometry")
    
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    
    args = parser.parse_args(argv)

    try:
        image = load_image(args.image)
        corners = detect_card_corners(image)
        rectified, matrix = rectify_card(image, corners)
        regions = extract_corner_regions(image, matrix)

        args.output.mkdir(parents=True, exist_ok=False)

        overlay = image.copy()
        points = np.rint(corners).astype(np.int32)

        cv2.polylines(
            overlay,
            [points],
            True,
            (0, 255, 0),
            3,
        )

        for point in points:
            cv2.circle(
                overlay,
                tuple(point),
                6,
                (255, 0, 0),
                -1,
            )

        Image.fromarray(overlay).save(args.output / "outline.png")
        Image.fromarray(rectified).save(args.output / "rectified.png")

        report = {
            "scope": "geometry_and_corner_regions",
            "corners": corners.tolist(),
            "homography": matrix.tolist(),
            "regions": {},
        }

        for name, region in regions.items():
            filename = f"{name}.png"

            Image.fromarray(region.image).save(args.output / filename)

            report["regions"][name] = {
                "file": filename,
                "bounds": region.bounds,
                "clipped": region.clipped
            }

        (args.output / "report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )
    
    except (ValueError, OSError, cv2.error) as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return 1

    print(f"Geometry results saved to {args.output}")

    return 0

if __name__ == "__main__":
    raise SystemExit(main())