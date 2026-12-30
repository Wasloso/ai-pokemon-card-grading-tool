import math
from typing import Literal

import cv2
import numpy as np

from card_grader.damage.damage_regions import DamageRegion
from card_grader.damage.edge_regions import EDGE_NAMES
from card_grader.vision.regions import CornerRegion
from card_grader.damage.whitening import (
    WHITENING_PROFILES,
    WhiteningResult,
    detect_corner_whitening,
    _filter_candidates,
    _reference_mask,
    _sensitive_candidates,
)


EdgeWhiteningVersion = Literal["v1", "v2"]


def _source_scale(inverse, name, center, width, height):
    """Approximate native pixels per canonical pixel at a segment centre."""
    u, v = {
        "top": (center, 10.), "bottom": (center, height - 11.),
        "left": (10., center), "right": (width - 11., center),
    }[name]
    points = np.array([[u, v, 1.], [u + 1., v, 1.], [u, v + 1., 1.]])
    mapped = points @ inverse.T
    if not np.isfinite(mapped).all() or np.any(np.abs(mapped[:, 2]) < 1e-12):
        return None
    xy = mapped[:, :2] / mapped[:, 2:]
    scale = float(np.max(np.linalg.norm(xy[1:] - xy[0], axis=1)))
    return scale if np.isfinite(scale) and scale > 0 else None


def _edge_sensitive_masks(region, matrix, name, width, height, profile,
                          s, indices, breaks, segments, measured, raw, base, trace=None):
    """Use overlapping local context, but count pixels only in their owner segment."""
    expanded = np.zeros_like(base)
    micro = np.zeros_like(base)
    policies = {}
    if profile.layout == "silver":
        return expanded, micro, {e["index"]: "legacy_silver" for e in segments
                                 if e["status"] == "measured"}
    inverse = np.linalg.inv(matrix)
    measured_segments = np.array([e["status"] == "measured" for e in segments])
    reference = region.reference_mask & measured_segments[indices]
    left, top, _, _ = region.crop.bounds
    for entry in segments:
        if entry["status"] != "measured":
            continue
        i = entry["index"]
        start, end = breaks[i:i+2]
        scale = _source_scale(inverse, name, (start + end) / 2., width, height)
        if scale is None:
            policies[i] = "unavailable"
            continue
        # Include the exterior and adjacent segments to avoid cutting defects at seams.
        context = region.roi_mask & (s >= start - 24.) & (s <= end + 24.)
        yy, xx = np.nonzero(context)
        if not yy.size:
            policies[i] = "unavailable"
            continue
        y0, y1 = int(yy.min()), int(yy.max()) + 1
        x0, x1 = int(xx.min()), int(xx.max()) + 1
        sl = np.s_[y0:y1, x0:x1]
        local = context[sl]
        crop = CornerRegion(region.crop.image[sl],
                            (left + x0, top + y0, left + x1, top + y1),
                            region.crop.clipped)
        window = DamageRegion(crop, local, region.card_mask[sl] & local,
                              measured[sl] & local, reference[sl] & local,
                              region.boundary_mask[sl] & local, region.boundary_fit)
        hsv = cv2.cvtColor(crop.image, cv2.COLOR_RGB2HSV)
        saturation = hsv[..., 1].astype(np.float32)
        usable = window.reference_mask & _reference_mask(hsv, profile)
        lightness = cv2.cvtColor(crop.image.astype(np.float32) / 255., cv2.COLOR_RGB2LAB)[..., 0]
        # Cap the radius to the actual window extent for extreme homographies.
        scale = min(scale, max(local.shape) / 20.)
        detail = {} if trace is not None else None
        addition, tiny, policy = _sensitive_candidates(
            window, profile, lightness, saturation, usable,
            raw[sl] & local, base[sl] & local, 2, source_scale=scale, trace=detail,
        )
        owner = (indices[sl] == i) & measured[sl]
        if trace is not None:
            _copy_trace(trace, detail, measured.shape, sl, owner)
        expanded[sl] |= addition & owner
        micro[sl] |= tiny & owner
        policies[i] = policy
    # Keep expanded components connected to an accepted baseline seed.
    count, labels = cv2.connectedComponents((base | expanded).astype(np.uint8), connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[labels[base]] = True
    keep[0] = False
    expanded = keep[labels] & ~base
    micro &= ~(base | expanded)
    # Filter after joining ownership masks; never count a lone residual pixel.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(micro.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 2
    return expanded, keep[labels], policies


def _copy_trace(trace, detail, shape, sl, owner):
    # Neighbouring windows overlap, only the owning segment supplies diagnostics.
    for key, values in detail.items():
        if key not in trace:
            trace[key] = np.zeros(shape, dtype=values.dtype)
        trace[key][sl][owner] = values[owner]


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
    version: EdgeWhiteningVersion = "v1", slab: bool = False, trace=None,
) -> WhiteningResult:
    if version not in ("v1", "v2"):
        raise ValueError("Unsupported edge whitening version")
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
        detail = {} if trace is not None else None
        result = detect_corner_whitening(
            segment, layout=layout, min_component_area=1, slab=slab, edge_segment=True, trace=detail
        )
        keys = ("status", "reason", "slab_reference_recovered", "slab_lighting_recovered", "analysis_pixels", "reference_pixels",
                "reference_lightness", "reference_saturation", "min_lightness_increase",
                "min_saturation_drop", f"{layout}_reference_fraction")
        entry.update({key: result.metrics[key] for key in keys if key in result.metrics})
        entry["candidate_pixels"] = None
        if result.metrics["status"] == "measured":
            if trace is not None:
                _copy_trace(trace, detail, measured.shape, sl, segment.analysis_mask)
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
    if version == "v2":
        baseline = mask.copy()
        expanded, micro, policies = _edge_sensitive_masks(
            region, matrix, name, width, height, WHITENING_PROFILES[layout],
            s, indices, breaks, segments, measured, raw, baseline, trace=trace,
        )
        baseline, expanded, micro, reflections, artifacts = _filter_candidates(
            region, layout, slab, measured, baseline, expanded, micro, trace=trace,
        )
        mask = baseline | expanded | micro
        _, _, final_stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        selected = final_stats[1:, cv2.CC_STAT_AREA]
    for entry in segments:
        if entry["status"] == "measured":
            entry["candidate_pixels"] = int(np.count_nonzero(mask & (indices == entry["index"])))
            entry["whitening_ratio"] = entry["candidate_pixels"] / entry["analysis_pixels"]
            if version == "v2":
                owned = indices == entry["index"]
                entry.update(
                    baseline_candidate_pixels=int(np.count_nonzero(baseline & owned)),
                    expanded_candidate_pixels=int(np.count_nonzero(expanded & owned)),
                    micro_candidate_pixels=int(np.count_nonzero(micro & owned)),
                    sensitive_boundary_policy=policies[entry["index"]],
                )
        else:
            entry["whitening_ratio"] = None

    area = int(region.analysis_mask.sum())
    evaluated = int(measured.sum())
    pixels = int(mask.sum())
    coverage = evaluated / area if area else 0.0
    status = "unavailable" if not evaluated else "measured" if evaluated == area else "partial"
    reasons = ["edge_detector_not_validated"]
    if any(segment.get("slab_reference_recovered") for segment in segments):
        reasons.append("slab_low_saturation_reference")
    if any(segment.get("slab_lighting_recovered") for segment in segments):
        reasons.append("slab_variable_lighting")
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
        "method": f"local_edge_whitening_{version}",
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
    if version == "v2":
        metrics.update(
            detector_version=version,
            sensitivity_mode="conservative_silver" if layout == "silver" else "local_hysteresis_micro",
            baseline_candidate_pixels=int(baseline.sum()) if evaluated else None,
            expanded_candidate_pixels=int(expanded.sum()) if evaluated else None,
            micro_candidate_pixels=int(micro.sum()) if evaluated else None,
            micro_min_component_area=None if layout == "silver" else 2,
        )
        if slab:
            metrics["slab_artifact_excluded_pixels"] = artifacts
            if artifacts:
                reasons.append("possible_slab_artifacts_excluded")
        metrics["reflection_excluded_pixels"] = reflections
        if reflections:
            reasons.append("possible_exterior_reflection_excluded")
        if expanded.any() or micro.any():
            reasons.append("experimental_sensitive_candidates")
        if any(p == "interior_only" for p in policies.values()):
            reasons.append("sensitive_boundary_limited")
        if any(p == "unavailable" for p in policies.values()):
            reasons.append("sensitive_context_unavailable")
    return WhiteningResult(mask, metrics, measured)
