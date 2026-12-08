import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from card_grader.geometry import detect_card_corners, rectify_card
from card_grader.inner_guidance import recover_back_outline
from card_grader.front_guidance import recover_front_outline
from card_grader.images import load_image
from card_grader.regions import extract_corner_regions
from card_grader.edge_quality import assess_edge_quality
from card_grader.centering import draw_centering, measure_centering, measure_front_centering
from card_grader.card_layout import classify_layout
from card_grader.damage_regions import extract_damage_regions
from card_grader.edge_regions import extract_edge_regions
from card_grader.edge_whitening import detect_edge_whitening
from card_grader.whitening import WHITENING_PROFILES, detect_corner_whitening, draw_whitening, is_near_grayscale
from card_grader.manual_geometry import corners_from_preview


def _edge_whitening_report(image, rectified, matrix, layout, side, geometry_status, output):
    report = {
        "method": "local_edge_whitening_v1",
        "reference_layout": layout,
        "calibrated": False,
        "provisional": True,
        "status": "unsupported_layout",
        "reason": "supported_border_required",
        "geometry_status": geometry_status,
        "area_units": "native_crop_pixels",
        "distance_units": "normalized_card_pixels",
        "segment_length": 80.0,
        "regions": {},
    }

    if (side, layout) not in {
        ("back", "blue"),
        ("front", "yellow"),
        ("front", "silver"),
    }:
        return report

    if layout == "silver" and is_near_grayscale(rectified):
        report.update(status="unavailable", reason="monochrome_card_image")
        return report

    regions = extract_edge_regions(image, matrix)

    directory = output / "edge_whitening"
    directory.mkdir()

    for name, region in regions.items():
        result = detect_edge_whitening(region, matrix, name, layout=layout,
            geometry_status=geometry_status, segment_length=report["segment_length"],
        )

        entry = dict(result.metrics)

        crop_path = directory / f"{name}.png"

        Image.fromarray(region.crop.image).save(crop_path)

        entry.update(
            file=crop_path.relative_to(output).as_posix(),
            bounds=region.crop.bounds,
            clipped=region.crop.clipped,
        )

        if entry["status"] != "unavailable":
            mask_path = directory / f"{name}_mask.png"
            preview_path = directory / f"{name}_preview.png"

            Image.fromarray(result.mask.astype(np.uint8) * 255).save(mask_path)
            Image.fromarray(draw_whitening(region.crop.image, result.mask)).save(preview_path)

            entry["mask"] = mask_path.relative_to(output).as_posix()
            entry["preview"] = preview_path.relative_to(output).as_posix()

        report["regions"][name] = entry

    entries = report["regions"].values()

    area = sum(entry["analysis_pixels"] for entry in entries)

    evaluated = sum(entry["evaluated_pixels"] for entry in entries)

    candidates = sum(entry["candidate_pixels"] or 0 for entry in entries)

    status = (
        "unavailable"
        if not evaluated
        else "measured"
        if evaluated == area
        and all(e["status"] == "measured" for e in entries)
        else "partial"
    )

    report.update(
        status=status,
        reason=("no_evaluable_segments" if status == "unavailable" else None),
        analysis_pixels=area,
        evaluated_pixels=evaluated,
        coverage=evaluated / area if area else 0.0,
        candidate_pixels=candidates if evaluated else None,
        whitening_ratio=(candidates / evaluated if evaluated else None),
        segment_count=sum(e["segment_count"] for e in entries),
        measured_segments=sum(e["measured_segments"] for e in entries)
    )

    return report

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
        image = load_image(args.image)
        detection = {"path": ("manual" if args.corners is not None else "unknown")}

        rotation_180 = args.rotate_180
        
        if args.preview_corners is not None:
            previous = json.loads(args.geometry_report.read_text(encoding="utf-8"))
            corners = corners_from_preview(np.asarray(args.preview_corners).reshape(4, 2), previous, image.shape)
            previous_side = previous.get("card_side")
            
            if previous_side not in (None, "front", "back"):
                raise ValueError("Invalid card side in geometry report")
            
            if args.side is None:
                args.side = previous_side
            elif previous_side is not None and args.side != previous_side:
                raise ValueError("Card side differs from geometry report")
            
            rotation_180 = previous.get("rotation_180", False)
            
            if not isinstance(rotation_180, bool):
                raise ValueError("Invalid report rotation")
            
            geometry_source = "manual"
            detection["path"] = "manual_preview"
        elif args.corners is None:
            corners = detect_card_corners(image, back=args.side == "back", adaptive=not args.full_detection, diagnostics=detection)
            geometry_source = "automatic"
        else:
            corners = np.asarray(args.corners, dtype=np.float32).reshape(4, 2)
            geometry_source = "manual"
        if args.rotate_180:
            corners = np.roll(corners, -2, axis=0)
        
        rectified, matrix = rectify_card(image, corners)
        edge_quality = assess_edge_quality(image, matrix)

        geometry_corrections = []

        if args.side == "back" and geometry_source == "automatic":
            corners, rectified, matrix, edge_quality, geometry_corrections = (
                recover_back_outline(image, corners, rectified, matrix, edge_quality,
                    use_inner_guide=not args.no_inner_guide,
                )
            )
        elif (args.side == "front" and geometry_source == "automatic" and not args.no_inner_guide):
            corners, rectified, matrix, edge_quality, geometry_corrections = (
                recover_front_outline(image, corners, rectified, matrix, edge_quality)
            )

        damage_regions = None

        if args.damage_regions or args.whitening:
            damage_regions = extract_damage_regions(image, matrix)

            regions = {
                name: region.crop
                for name, region in damage_regions.items()
            }
        else:
            regions = extract_corner_regions(image, matrix)
        
        centering = {
            "status": ("unsupported_layout" if args.side == "front" else "not_requested"),
            "horizontal": None,
            "vertical": None
        }

        if args.side in {"back", "front"}:
            centering = (
                measure_centering(rectified)
                if args.side == "back"
                else measure_front_centering(rectified)
            )

            centering["outer_edge_status"] = edge_quality["status"]

            if centering["status"] in {"measured", "partial"}:
                centering["provisional"] = (
                    centering.get("provisional", False)
                    or edge_quality["status"] != "supported"
                )

        layout_assessment = classify_layout(
            rectified, args.side
        )

        show_centering = args.side == "back" or (
            args.side == "front"
            and centering["status"] != "unsupported_layout"
        )

        corner_wear = None

        if args.wear_model is not None:
            try:
                from card_grader.wear_inference import (
                    CornerWearPredictor,
                )

                predictor = CornerWearPredictor(
                    args.wear_model,
                    device=args.wear_device,
                )

                corner_wear = predictor.predict(
                    regions,
                    geometry_status=edge_quality["status"],
                )

            except Exception as exc:
                print(
                    f"Corner wear analysis failed: {exc}",
                    file=sys.stderr,
                )
                return 1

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

        # Include original pixels outside the estimated outline for inspection
        # This is only a preview, never the image used for centering
        padding = 24
        translation = np.array([
            [1, 0, padding], [0, 1, padding], [0, 0, 1]
        ], dtype=float)
        height, width = rectified.shape[:2]
        preview = cv2.warpPerspective(
            image, translation @ matrix, (width + 2 * padding, height + 2 * padding)
        )

        if show_centering:
            Image.fromarray(
                draw_centering(preview, centering, padding=padding)).save(args.output / "centering_preview.png"
            )

        cv2.rectangle(preview, (padding, padding),
                      (padding + width - 1, padding + height - 1), (0, 255, 0), 1)
        Image.fromarray(preview).save(args.output / "rectified_preview.png")

        if show_centering:
            Image.fromarray(draw_centering(rectified, centering)).save(args.output / "centering.png")

        report = {
                    "scope": "geometry_and_corner_regions",
                    "geometry_source": geometry_source,
                    "detection_path": detection["path"],
                    "geometry_corrections": geometry_corrections,
                    "geometry_status": edge_quality["status"],
                    "edge_quality": edge_quality,
                    "card_side": args.side,
                    "layout_assessment": layout_assessment,
                    "centering": centering,
                    "rotation_180": rotation_180,
                    "preview_padding": padding,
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

        if args.damage_regions and damage_regions is not None:
            mask_dir = args.output / "damage_masks"
            mask_dir.mkdir()

            report["damage_regions"] = {
                "method": "nominal_rounded_corner_v1",
                "distance_units": "normalized_card_pixels",
                "geometry_status": edge_quality["status"],
                "radius": 25.0,
                "edge_band": 12.0,
                "reference_depth": 20.0,
                "uncertainty": 4.0,
                "regions": {},
            }

            for name, region in damage_regions.items():
                files = {}

                for kind in ("roi", "card", "analysis", "reference", "boundary"):
                    mask = getattr(region, f"{kind}_mask")

                    path = mask_dir / f"{name}_{kind}.png"

                    Image.fromarray(mask.astype(np.uint8) * 255).save(path)

                    files[kind] = path.relative_to(args.output).as_posix()

                report["damage_regions"]["regions"][name] = { "masks": files } 

        if args.whitening:
            layout = layout_assessment["candidate"]
            profile = WHITENING_PROFILES.get(layout)

            whitening = {
                "method": (
                    profile.method
                    if profile
                    else "corner_whitening_v1"
                ),
                "calibrated": False,
                "status": "unsupported_layout",
                "reason": "supported_border_required",
                "geometry_status": edge_quality["status"],
                "area_units": "native_crop_pixels",
                "regions": {},
            }

            if layout == "silver" and is_near_grayscale(rectified):
                whitening["status"] = "unavailable"
                whitening["reason"] = "monochrome_card_image"
            elif profile is not None:
                assert damage_regions is not None
                whitening["reason"] = None

                output_dir = args.output / "whitening"
                output_dir.mkdir()

                for name, region in damage_regions.items():
                    result = detect_corner_whitening(region, layout=layout)

                    entry = dict(result.metrics)

                    reasons = list(entry.get("review_reasons", []))

                    if edge_quality["status"] != "supported":
                        reasons.append("outer_geometry_needs_review")
                    if region.crop.clipped:
                        reasons.append("crop_clipped")
                    if entry.get("boundary_candidate_pixels", 0) > 0:
                        reasons.append("candidates_near_nominal_boundary")
                    if (entry.get("whitening_ratio") or 0) > 0.25:
                        reasons.append("large_bright_region_possible_reflection")
                    entry["review_reasons"] = reasons
                    entry["provisional"] = bool(reasons)
                    if entry["status"] == "measured":
                        mask_path = output_dir / f"{name}_mask.png"
                        preview_path = output_dir / f"{name}_preview.png"
                        Image.fromarray(result.mask.astype(np.uint8) * 255).save(mask_path)
                        Image.fromarray(draw_whitening(region.crop.image, result.mask)).save(preview_path)
                        entry["mask"] = mask_path.relative_to(args.output).as_posix()
                        entry["preview"] = preview_path.relative_to(args.output).as_posix()
                    whitening["regions"][name] = entry
                measured = sum(entry["status"] == "measured" for entry in whitening["regions"].values())
                whitening["status"] = "measured" if measured == 4 else "partial" if measured else "unavailable"
            report["whitening"] = whitening

        if args.edge_whitening:
            report["edge_whitening"] = _edge_whitening_report(
                image,
                rectified,
                matrix,
                layout_assessment["candidate"],
                args.side,
                edge_quality["status"],
                args.output,
            )

        if corner_wear is not None:
            report["corner_wear"] = corner_wear

        (args.output / "report.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8"
        )
    
    except (ValueError, OSError, cv2.error) as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return 1


    print(f"Geometry results saved to {args.output}")

    if edge_quality["status"] == "needs_review":
        for name, side in edge_quality["sides"].items():
            if side["reasons"]:
                print(
                    f"Edge review ({name}): "
                    f"{', '.join(side['reasons'])}"
                )

    return 0

if __name__ == "__main__":
    raise SystemExit(main())