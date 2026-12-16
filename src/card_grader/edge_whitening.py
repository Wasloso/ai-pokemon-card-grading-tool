import math

import cv2
import numpy as np

from card_grader.damage_regions import DamageRegion
from card_grader.edge_regions import EDGE_NAMES
from card_grader.regions import CornerRegion
from card_grader.whitening import (
    WHITENING_PROFILES,
    WhiteningResult,
    detect_corner_whitening,
)


def detect_edge_whitening(
    region: DamageRegion,
    matrix: np.ndarray,
    name: str,
    *,
    layout: str = "blue",
    geometry_status: str = "needs_review",
    width: int = 630,
    height: int = 880,
    size: int = 100,
    segment_length: float = 80.0,
) -> WhiteningResult:
    if name not in EDGE_NAMES or layout not in WHITENING_PROFILES:
        raise ValueError("Unsupported edge or border layout")
    if not np.isfinite([width, height, size, segment_length]).all() or not (
        1 <= size and 2 * size < min(width, height) - 1 and segment_length >= 1
    ):
        raise ValueError("Invalid segment parameters")
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Invalid homography")
    scale = np.max(np.abs(matrix))
    if scale == 0:
        raise ValueError("Invalid homography")
    matrix = matrix / scale
    if np.linalg.matrix_rank(matrix) != 3:
        raise ValueError("Invalid homography")

    left, top, right, bottom = region.crop.bounds
    y, x = np.ogrid[top:bottom, left:right]
    z = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
    horizontal = name in ("top", "bottom")
    axis = 0 if horizontal else 1
    length = (width if horizontal else height) - 1
    valid = np.abs(z) > 1e-12
    s = (matrix[axis, 0] * x + matrix[axis, 1] * y + matrix[axis, 2]) / np.where(valid, z, 1.0)
    active = region.analysis_mask | region.reference_mask
    if np.any(active & (~valid | ~np.isfinite(s) | (s < size - 1e-7) | (s > length - size + 1e-7))):
        raise ValueError("Region and homography do not agree")

    count = math.ceil((length - 2 * size) / segment_length)
    breaks = np.linspace(size, length - size, count + 1)
    indices = np.searchsorted(breaks[1:-1], s, side="right")
    raw = np.zeros(region.analysis_mask.shape, dtype=bool)
    measured = np.zeros_like(raw)
    segments = []
    measured_areas = []

    for i in range(count):
        owned = indices == i
        yy, xx = np.nonzero(active & owned)
        entry = {
            "index": i,
            "start": float(breaks[i]),
            "end": float(breaks[i + 1]),
        }
        if not yy.size:
            segments.append({**entry, "status": "unavailable", "reason": "empty_segment",
                             "analysis_pixels": 0, "reference_pixels": 0, "candidate_pixels": None})
            continue
        # Crop each segment locally to avoid repeated conversions of the full edge.
        y0, y1 = int(yy.min()), int(yy.max()) + 1
        x0, x1 = int(xx.min()), int(xx.max()) + 1
        sl = np.s_[y0:y1, x0:x1]
        local = owned[sl]
        crop = CornerRegion(
            region.crop.image[sl],
            (left + x0, top + y0, left + x1, top + y1),
            region.crop.clipped,
        )
        masks = [getattr(region, f"{kind}_mask")[sl] & local
                 for kind in ("roi", "card", "analysis", "reference", "boundary")]
        segment = DamageRegion(crop, *masks)
        # Delay component filtering until the masks of all segments are joined.
        result = detect_corner_whitening(segment, layout=layout, min_component_area=1)
        keys = ("status", "reason", "analysis_pixels", "reference_pixels",
                "reference_lightness", "reference_saturation", "min_lightness_increase",
                "min_saturation_drop", f"{layout}_reference_fraction")
        entry.update({key: result.metrics[key] for key in keys if key in result.metrics})
        entry["candidate_pixels"] = None
        if result.metrics["status"] == "measured":
            raw[sl] |= result.mask
            measured[sl] |= segment.analysis_mask
            measured_areas.append(result.metrics["analysis_pixels"])
        segments.append(entry)

    # A threshold based on a typical segment rather than the entire edge
    min_area = max(2, math.ceil(0.001 * float(np.median(measured_areas)))) if measured_areas else 2
    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
    sizes = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, dtype=bool)
    keep[1:] = sizes >= min_area
    mask = keep[labels]
    selected = sizes[keep[1:]]
    for entry in segments:
        if entry["status"] == "measured":
            entry["candidate_pixels"] = int(np.count_nonzero(mask & (indices == entry["index"])))
            entry["whitening_ratio"] = entry["candidate_pixels"] / entry["analysis_pixels"]
        else:
            entry["whitening_ratio"] = None

    area = int(region.analysis_mask.sum())
    evaluated = int(measured.sum())
    pixels = int(mask.sum())
    coverage = evaluated / area if area else 0.0
    status = "unavailable" if not evaluated else "measured" if evaluated == area else "partial"
    reasons = ["edge_detector_not_validated"]
    if region.boundary_fit is not None and region.boundary_fit["status"] != "fitted":
        reasons.append("card_boundary_fit_unverified")
    if geometry_status != "supported":
        reasons.append("outer_geometry_needs_review")
    if region.crop.clipped:
        reasons.append("crop_clipped")
    if status != "measured":
        reasons.append("incomplete_analysis_coverage")
    if layout == "silver":
        reasons.append("silver_reflection_ambiguity")
    boundary_pixels = int((mask & region.boundary_mask).sum())
    if boundary_pixels:
        reasons.append("candidates_near_nominal_boundary")
    if evaluated and pixels / evaluated > 0.25:
        reasons.append("large_bright_region_possible_reflection")
    metrics = {
        "method": "local_edge_whitening_v1",
        "reference_layout": layout,
        "status": status,
        "provisional": True,
        "review_reasons": reasons,
        "geometry_status": geometry_status,
        "area_units": "native_crop_pixels",
        "distance_units": "normalized_card_pixels",
        "analysis_pixels": area,
        "evaluated_pixels": evaluated,
        "coverage": coverage,
        "candidate_pixels": pixels if evaluated else None,
        "whitening_ratio": pixels / evaluated if evaluated else None,
        "component_count": int(selected.size) if evaluated else None,
        "largest_component_area": int(selected.max()) if selected.size else (0 if evaluated else None),
        "boundary_candidate_pixels": boundary_pixels if evaluated else None,
        "min_component_area": min_area,
        "segment_count": count,
        "measured_segments": len(measured_areas),
        "segments": segments,
    }
    return WhiteningResult(mask, metrics)