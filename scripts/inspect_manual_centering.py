# Inspect manual inner border correction without rerunning card analysis
import argparse
import json
from pathlib import Path

from PIL import Image

from card_grader.centering import draw_centering
from card_grader.images import load_image
from card_grader.manual_centering import centering_from_preview
from card_grader.manual_geometry import CARD_HEIGHT, CARD_WIDTH


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--preview-lines", type=float, nargs=4, required=True,
        metavar=("LEFT", "RIGHT", "TOP", "BOTTOM"),
        help="Inner border positions in the padded preview's pixel coordinates",
    )
    args = parser.parse_args(argv)
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        centering = centering_from_preview(args.preview_lines, report)
        padding = report["preview_padding"]
        rectified = load_image(args.report.parent / "rectified.png")
        preview = load_image(args.report.parent / "rectified_preview.png")
        if rectified.shape != (CARD_HEIGHT, CARD_WIDTH, 3):
            raise ValueError("Invalid rectified image dimensions")
        if preview.shape != (CARD_HEIGHT + 2 * padding, CARD_WIDTH + 2 * padding, 3):
            raise ValueError("Preview dimensions do not match report padding")

        # Never overwrite the original analysis or an earlier correction.
        args.output.mkdir(parents=True, exist_ok=False)
        Image.fromarray(draw_centering(rectified, centering)).save(
            args.output / "centering.png"
        )
        Image.fromarray(draw_centering(preview, centering, padding=padding)).save(
            args.output / "centering_preview.png"
        )
        (args.output / "centering.json").write_text(
            json.dumps(centering, indent=2), encoding="utf-8"
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Manual centering failed: {exc}\n")
    print(f"Manual centering results saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
