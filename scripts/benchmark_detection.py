import argparse
import csv
import glob
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from card_grader.edge_quality import assess_edge_quality
from card_grader.geometry import detect_card_corners, rectify_card
from card_grader.images import load_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--side", choices=("front", "back"), default="front")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("benchmark.csv"))
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error("repeats and threads must be positive")

    files = sorted({Path(p) for pattern in args.images for p in glob.glob(pattern)})
    if not files:
        parser.error("No matching images")

    cv2.setNumThreads(args.threads)
    rows = []
    for path in files:
        image = load_image(path)
        back = args.side == "back"
        times = {False: [], True: []}
        deltas = []
        paths = []
        quality = {False: set(), True: set()}
        try:
            # Warm up both strategies; do not time the warm-up.
            for adaptive in (False, True):
                cv2.setRNGSeed(42)
                detect_card_corners(image, back=back, adaptive=adaptive)

            for i in range(args.repeats):
                corners = {}
                # Alternate execution order to limit ordering bias.
                order = (False, True) if i % 2 == 0 else (True, False)
                for adaptive in order:
                    cv2.setRNGSeed(42)
                    diagnostics = {}
                    start = perf_counter()
                    corners[adaptive] = detect_card_corners(
                        image, back=back, adaptive=adaptive, diagnostics=diagnostics
                    )
                    times[adaptive].append(1000 * (perf_counter() - start))
                    if adaptive:
                        paths.append(diagnostics["path"])
                    _, matrix = rectify_card(image, corners[adaptive])
                    quality[adaptive].add(assess_edge_quality(image, matrix)["status"])
                deltas.append(float(np.max(np.linalg.norm(corners[True] - corners[False], axis=1))))

            full_ms = median(times[False])
            adaptive_ms = median(times[True])
            row = {
                "image": str(path),
                "full_ms": round(full_ms, 3),
                "adaptive_ms": round(adaptive_ms, 3),
                "speedup": round(full_ms / adaptive_ms, 3),
                "canny_only_runs": paths.count("canny_only"),
                "repeats": args.repeats,
                "max_corner_delta_px": round(max(deltas), 3),
                "full_quality": ";".join(sorted(quality[False])),
                "adaptive_quality": ";".join(sorted(quality[True])),
                "error": "",
            }
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            row = {"image": str(path), "error": str(exc), "repeats": args.repeats}
        rows.append(row)
        print(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["image", "full_ms", "adaptive_ms", "speedup", "canny_only_runs",
              "repeats", "max_corner_delta_px", "full_quality", "adaptive_quality", "error"]
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
