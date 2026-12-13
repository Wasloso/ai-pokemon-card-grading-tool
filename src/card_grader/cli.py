import argparse
import json
import sys
import cv2
from pathlib import Path

from card_grader.analysis import WearAnalysisError, analyze_card

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze card geometry")

    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)

    corner_args = parser.add_mutually_exclusive_group()
    corner_args.add_argument("--corners", type=float, nargs=8, metavar="N", help="Manual TL TR BR BL coordinates x y x y x y x y")
    corner_args.add_argument("--preview-corners", type=float, nargs=8, metavar="N", help="Manual TL TR BR BL coordinates on the padded rectified preview")
    parser.add_argument("--geometry-report", type=Path, help="Existing report for the same source image (with --preview-corners)")
    parser.add_argument("--rotate-180", action="store_true", help="Reverse card orientation")
    parser.add_argument("--side", choices=("front", "back"), default=None)
    parser.add_argument("--full-detection", action="store_true", help="Always run the full outline cadidate search")
    parser.add_argument("--no-inner-guide", action="store_true", help="Disable inner-edge guided recovery")
    parser.add_argument("--damage-regions", action="store_true", help="Export nominal corner damage masks")
    parser.add_argument("--whitening", action="store_true", help="Analyze experimental whitening candidates on supported card borders")
    parser.add_argument("--wear-model", type=Path, help="Trusted local classifier directory for experimental AI corner wear analysis")
    parser.add_argument("--wear-device", choices=("auto", "cpu", "cuda", "mps"), default="auto", help="Device for AI corner wear inference")
    parser.add_argument("--edge-whitening", action="store_true", help="Analyze experimental whitening candidates on straight card edges")

    args = parser.parse_args(argv)

    if (args.preview_corners is None) != (args.geometry_report is None):
        parser.error("--preview-corners and --geometry-report must be used together")

    if args.preview_corners is not None and args.rotate_180:
        parser.error("Preview coordinates already include the report orientation")

    try:
        previous = (
            json.loads(args.geometry_report.read_text(encoding="utf-8"))
            if args.geometry_report is not None else None
        )

        report = analyze_card(
            args.image,
            args.output,
            side=args.side,
            source_corners=args.corners,
            preview_corners=args.preview_corners,
            geometry_report=previous,
            rotate_180=args.rotate_180,
            full_detection=args.full_detection,
            no_inner_guide=args.no_inner_guide,
            export_damage_regions=args.damage_regions,
            whitening_enabled=args.whitening,
            edge_whitening=args.edge_whitening,
            wear_model=args.wear_model,
            wear_device=args.wear_device,
        )
    except WearAnalysisError as exc:
        print(f"Corner wear analysis failed: {exc}", file=sys.stderr)
        return 1
    except (ValueError, OSError, cv2.error) as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return 1

    edge_quality = report["edge_quality"]
    print(f"Geometry results saved to {args.output}")

    for issue in report["capture_quality"]["issues"]:
        print(f"Photo quality: {issue['message']}")

    if edge_quality["status"] == "need_review":
        for name, side in edge_quality["sides"].items():
            if side["reasons"]:
                print(f"Edge review({name}): "
                f"{', '.join(side['reasons'])}"          
            )

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
