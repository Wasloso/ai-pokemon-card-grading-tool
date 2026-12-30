# Shared card analysis pipeline for CLI and future API callers
import json
from pathlib import Path
from typing import Protocol, Sequence

import cv2
import numpy as np
from PIL import Image

from card_grader.vision.geometry import detect_card_corners, rectify_card
from card_grader.vision.inner_guidance import recover_back_outline
from card_grader.vision.front_guidance import recover_front_outline
from card_grader.vision.images import load_image
from card_grader.vision.regions import extract_corner_regions
from card_grader.vision.edge_quality import assess_edge_quality
from card_grader.vision.centering import draw_centering, measure_centering, measure_front_centering, recover_slab_centering
from card_grader.vision.card_layout import classify_layout
from card_grader.vision.capture_quality import assess_capture_quality
from card_grader.damage.damage_regions import extract_damage_regions
from card_grader.damage.damage_metrics import measure_damage, summarize_damage
from card_grader.damage.damage_severity import assess_damage_severity
from card_grader.damage.edge_regions import extract_edge_regions
from card_grader.damage.edge_whitening import EdgeWhiteningVersion, detect_edge_whitening
from card_grader.damage.whitening import (
    WHITENING_PROFILES,
    CornerWhiteningVersion,
    corner_whitening_method,
    detect_corner_whitening,
    draw_whitening,
    is_near_grayscale,
)
from card_grader.manual.manual_geometry import corners_from_preview

# The optional corner wear predictor could not load or predict
class WearAnalysisError(RuntimeError):
    pass

# A preloaded predictor; importing this module does not load PyTorch
class WearPredictor(Protocol):
    def predict(self, regions, *, geometry_status: str) -> dict: ...

def _edge_whitening_report(image, rectified, matrix, layout, side, geometry_status, output, version, slab=False):
    report = {
        "method": f"local_edge_whitening_{version}",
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

    report["damage_metrics"] = summarize_damage(report["regions"], kind="edge")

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

    if output is not None:
        directory = output / "edge_whitening"
        directory.mkdir()

    for name, region in regions.items():
        result = detect_edge_whitening(region, matrix, name, layout=layout,
            geometry_status=geometry_status, segment_length=report["segment_length"], version=version, slab=slab,
        )

        entry = dict(result.metrics)
        assert result.evaluated_mask is not None
        entry["damage_metrics"] = measure_damage(
            region, result.mask, result.evaluated_mask, matrix, name,
            geometry_status=geometry_status,
        )

        if output is not None:
            crop_path = directory / f"{name}.png"
            Image.fromarray(region.crop.image).save(crop_path)
            entry["file"] = crop_path.relative_to(output).as_posix()
        entry.update(
            bounds=region.crop.bounds,
            clipped=region.crop.clipped,
            boundary_fit=region.boundary_fit,
        )

        if output is not None and entry["status"] != "unavailable":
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

    report["damage_metrics"] = summarize_damage(report["regions"], kind="edge")
    return report

# Pass output=None for in-memory measurements without artifact paths.
def analyze_card(
    image_path: Path,
    output: Path | None,
    *,
    side: str | None = None,
    source_corners: Sequence[float] | np.ndarray | None = None,
    preview_corners: Sequence[float] | np.ndarray | None = None,
    geometry_report: dict | None = None,
    rotate_180: bool = False,
    full_detection: bool = False,
    no_inner_guide: bool = False,
    export_damage_regions: bool = False,
    whitening_enabled: bool = False,
    edge_whitening: bool = False,
    wear_model: Path | None = None,
    wear_device: str = "auto",
    predictor: WearPredictor | None = None,
    corner_whitening_version: CornerWhiteningVersion = "v2",
    edge_whitening_version: EdgeWhiteningVersion = "v2",
) -> dict:
    if corner_whitening_version not in ("v1", "v2"):
        raise ValueError("Unsupported corner whitening version")
    if edge_whitening_version not in ("v1", "v2"):
        raise ValueError("Unsupported edge whitening version")
    if side not in (None, "front", "back"):
        raise ValueError("Invalid card side")
    if (preview_corners is None) != (geometry_report is None):
        raise ValueError("Preview corners and geometry report must be used together")
    if preview_corners is not None and (source_corners is not None or rotate_180):
        raise ValueError("Conflicting preview geometry options")
    if geometry_report is not None and not isinstance(geometry_report, dict):
        raise ValueError("Invalid geometry report")
    if predictor is not None and wear_model is not None:
        raise ValueError("Supply either a predictor or a model path, not both")

    image_path = Path(image_path)
    if output is not None:
        output = Path(output)
    elif export_damage_regions:
        raise ValueError("An output directory is required to export damage masks")
    image = load_image(image_path)
    detection = {"path": ("manual" if source_corners is not None else "unknown")}

    rotation_180 = rotate_180

    if preview_corners is not None:
        previous = geometry_report
        corners = corners_from_preview(np.asarray(preview_corners).reshape(4, 2), previous, image.shape)
        previous_side = previous.get("card_side")

        if previous_side not in (None, "front", "back"):
            raise ValueError("Invalid card side in geometry report")

        if side is None:
            side = previous_side
        elif previous_side is not None and side != previous_side:
            raise ValueError("Card side differs from geometry report")

        rotation_180 = previous.get("rotation_180", False)

        if not isinstance(rotation_180, bool):
            raise ValueError("Invalid report rotation")

        geometry_source = "manual"
        detection["path"] = "manual_preview"
    elif source_corners is None:
        corners = detect_card_corners(image, back=side == "back", adaptive=not full_detection, diagnostics=detection)
        geometry_source = "automatic"
    else:
        corners = np.asarray(source_corners, dtype=np.float32).reshape(4, 2)
        geometry_source = "manual"
    
    if rotate_180:
        corners = np.roll(corners, -2, axis=0)

    rectified, matrix = rectify_card(image, corners)
    edge_quality = assess_edge_quality(image, matrix)

    geometry_corrections = []

    if side == "back" and geometry_source == "automatic":
        corners, rectified, matrix, edge_quality, geometry_corrections = (
            recover_back_outline(image, corners, rectified, matrix, edge_quality,
                use_inner_guide=not no_inner_guide,
            )
        )
    elif (side == "front" and geometry_source == "automatic" and not no_inner_guide):
        corners, rectified, matrix, edge_quality, geometry_corrections = (
            recover_front_outline(image, corners, rectified, matrix, edge_quality)
        )

    capture_quality = assess_capture_quality(image.shape, corners, rectified)
    slab = detection["path"] == "slab_nested" or (
        preview_corners is not None and previous.get("capture_type") == "slab"
    )
    layout_assessment = classify_layout(rectified, side)
    damage_regions = None

    if export_damage_regions or whitening_enabled:
        damage_regions = extract_damage_regions(
            image, matrix, blue_slab=slab and side == "back" and layout_assessment["candidate"] == "blue",
        )

        regions = { name: region.crop for name, region in damage_regions.items() }
    else:
        regions = extract_corner_regions(image, matrix)

    # Recover faded yellow on slab fronts only.
    front_image = rectified
    if slab and side == "front" and layout_assessment["candidate"] in (None, "yellow"):
        hsv = cv2.cvtColor(rectified, cv2.COLOR_RGB2HSV)
        hue, sat, value = cv2.split(hsv)
        faded = (hue >= 17) & (hue <= 35) & (sat >= 75) & (sat < 115) & (value >= 100)
        strips = (faded[4:13,114:516], faded[158:722,-13:-4],
                  faded[-13:-4,114:516], faded[158:722,4:13])
        if sum(part.mean() > .015 for part in strips) >= 2:
            hsv[:, :, 1][faded] = 120
            candidate = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
            recovered = classify_layout(candidate, side)
            if recovered["candidate"] == "yellow":
                recovered["method"] = "slab_yellow_hue_recovery"
                layout_assessment = recovered
                front_image = candidate
    centering = {
        "status": ("unsupported_layout" if side == "front" else "not_requested"),
        "horizontal": None, "vertical": None
    }

    if side in {"back", "front"}:
        centering = (
            measure_centering(rectified)
            if side == "back"
            else measure_front_centering(front_image)
        )

        if slab:
            centering = recover_slab_centering(rectified, centering, layout_assessment["candidate"])
        centering["outer_edge_status"] = edge_quality["status"]

        if centering["status"] in {"measured", "partial"}:
            centering["provisional"] = (
                centering.get("provisional", False)
                or edge_quality["status"] != "supported"
            )

    if slab and centering["status"] in {"measured", "partial"}:
        centering["provisional"] = True
        centering.setdefault("review_reasons", []).append("slab_frame_requires_review")

    show_centering = side == "back" or (
        side == "front"
        and centering["status"] != "unsupported_layout"
    )

    corner_wear = None

    if wear_model is not None or predictor is not None:
        try:
            if predictor is None:
                from card_grader.ml.wear_inference import CornerWearPredictor

                predictor = CornerWearPredictor(wear_model, device=wear_device)

            corner_wear = predictor.predict(regions, geometry_status=edge_quality["status"])
        except Exception as exc:
            raise WearAnalysisError(str(exc)) from exc

    # Batch comparisons need the same measurements without image exports.
    padding = 24
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)

        overlay = image.copy()
        points = np.rint(corners).astype(np.int32)

        cv2.polylines(
            overlay,
            [points],
            True,
            (255, 0, 0),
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

        Image.fromarray(overlay).save(output / "outline.png")
        Image.fromarray(rectified).save(output / "rectified.png")

        # Include original pixels outside the estimated outline for inspection
        # This is only a preview, never the image used for centering
        translation = np.array([[1, 0, padding], [0, 1, padding], [0, 0, 1]], dtype=float)
        height, width = rectified.shape[:2]
        preview = cv2.warpPerspective(
            image, translation @ matrix, (width + 2 * padding, height + 2 * padding)
        )

        Image.fromarray(preview).save(output / "rectified_clean_preview.png")

        if show_centering:
            Image.fromarray(
                draw_centering(preview, centering, padding=padding)).save(output / "centering_preview.png"
            )

        cv2.rectangle(preview, (padding, padding),
                      (padding + width - 1, padding + height - 1), (255, 0, 0), 2)
        Image.fromarray(preview).save(output / "rectified_preview.png")

        if show_centering:
            Image.fromarray(draw_centering(rectified, centering)).save(output / "centering.png")

    report = {
        "scope": "geometry_and_corner_regions",
        "geometry_source": geometry_source,
        "detection_path": detection["path"],
        "capture_type": "slab" if slab else "unclassified",
        "geometry_corrections": geometry_corrections,
        "geometry_status": edge_quality["status"],
        "edge_quality": edge_quality,
        "capture_quality": capture_quality,
        "card_side": side,
        "layout_assessment": layout_assessment,
        "centering": centering,
        "rotation_180": rotation_180,
        "preview_padding": padding,
        "corners": corners.tolist(),
        "homography": matrix.tolist(),
        "regions": {},
    }

    for name, region in regions.items():
        report["regions"][name] = {"bounds": region.bounds, "clipped": region.clipped}
        if output is not None:
            filename = f"{name}.png"
            Image.fromarray(region.image).save(output / filename)
            report["regions"][name]["file"] = filename

    if export_damage_regions and damage_regions is not None:
        mask_dir = output / "damage_masks"
        mask_dir.mkdir()

        report["damage_regions"] = {
            "method": "adaptive_rounded_corner_v2",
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

                files[kind] = path.relative_to(output).as_posix()

            report["damage_regions"]["regions"][name] = { "masks": files, "boundary_fit": region.boundary_fit }

    if whitening_enabled:
        layout = layout_assessment["candidate"]
        profile = WHITENING_PROFILES.get(layout)

        whitening = {
            "method": corner_whitening_method(layout, corner_whitening_version),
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

            if output is not None:
                output_dir = output / "whitening"
                output_dir.mkdir()

            for name, region in damage_regions.items():
                result = detect_corner_whitening(region, layout=layout, version=corner_whitening_version, slab=slab)

                entry = dict(result.metrics)

                entry["damage_metrics"] = measure_damage(
                    region, result.mask,
                    region.analysis_mask if entry["status"] == "measured" else np.zeros_like(region.analysis_mask),
                    matrix, name, geometry_status=edge_quality["status"],
                )
                entry["boundary_fit"] = region.boundary_fit
                reasons = list(entry.get("review_reasons", []))

                if region.boundary_fit.get("method") == "blue_slab_arc_v1":
                    reasons.append("slab_corner_arc_requires_review")
                if region.boundary_fit["status"] != "fitted":
                    reasons.append("card_boundary_fit_unverified")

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
                if output is not None and entry["status"] == "measured":
                    mask_path = output_dir / f"{name}_mask.png"
                    preview_path = output_dir / f"{name}_preview.png"
                    Image.fromarray(result.mask.astype(np.uint8) * 255).save(mask_path)
                    Image.fromarray(draw_whitening(region.crop.image, result.mask)).save(preview_path)
                    entry["mask"] = mask_path.relative_to(output).as_posix()
                    entry["preview"] = preview_path.relative_to(output).as_posix()
                whitening["regions"][name] = entry
            measured = sum(entry["status"] == "measured" for entry in whitening["regions"].values())
            whitening["status"] = "measured" if measured == 4 else "partial" if measured else "unavailable"
        whitening["damage_metrics"] = summarize_damage(whitening["regions"], kind="corner")
        report["whitening"] = whitening

    if edge_whitening:
        report["edge_whitening"] = _edge_whitening_report(
            image,
            rectified,
            matrix,
            layout_assessment["candidate"],
            side,
            edge_quality["status"],
            output,
            edge_whitening_version, slab=slab,
        )

    if corner_wear is not None:
        report["corner_wear"] = corner_wear

    # Interpret candidate measurements separately from detection and AI
    if whitening_enabled or edge_whitening or corner_wear is not None:
        report["damage_severity"] = assess_damage_severity(report)

    serialized = json.dumps(report, indent=2)
    if output is not None:
        (output / "report.json").write_text(serialized, encoding="utf-8")
    return json.loads(serialized)
