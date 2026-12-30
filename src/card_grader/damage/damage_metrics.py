import cv2
import numpy as np

from card_grader.damage.damage_regions import DamageRegion

CARD_WIDTH_MM = 63.0
CARD_HEIGHT_MM = 88.0
CORNER_NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")
EDGE_NAMES = ("top", "right", "bottom", "left")
METHOD = "projected_native_pixels_v1"


def _project(matrix, x, y):
    z = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
    if np.any(np.abs(z) <= 1e-12):
        raise ValueError("Invalid pixel projection")
    u = (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]) / z
    v = (matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) / z
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ValueError("Invalid pixel projection")
    return u, v, z


def _footprints(matrix, x, y, sx, sy):
    # Project all four half-pixel corners instead of assuming constant scale.
    points = [_project(matrix, x + dx, y + dy) for dx, dy in
              ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]
    z = np.stack([p[2] for p in points])
    if not np.all(np.all(z > 0, axis=0) | np.all(z < 0, axis=0)):
        raise ValueError("Pixel crosses projective horizon")
    u = np.stack([p[0] * sx for p in points])
    v = np.stack([p[1] * sy for p in points])
    a, b = u - u[0], v - v[0]
    area = .5 * np.abs(np.sum(a * np.roll(b, -1, axis=0) - b * np.roll(a, -1, axis=0), axis=0))
    if not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("Invalid projected pixel area")
    return area, u.min(axis=0), u.max(axis=0), v.min(axis=0), v.max(axis=0)


def _mask_area(matrix, mask, left, top, sx, sy):
    y, x = np.nonzero(mask)
    total = 0.
    minimum, maximum = float("inf"), 0.
    for i in range(0, len(x), 65536):
        sl = slice(i, i + 65536)
        areas = _footprints(matrix, x[sl] + left, y[sl] + top, sx, sy)[0]
        total += float(areas.sum())
        minimum = min(minimum, float(areas.min()))
        maximum = max(maximum, float(areas.max()))
    return total, [minimum, maximum] if len(x) else None


def _union_length(starts, ends):
    if not len(starts):
        return 0.
    order = np.argsort(starts)
    starts, ends = starts[order], ends[order]
    previous_end = np.maximum.accumulate(ends)
    return float((ends[0] - starts[0]) + np.maximum(0., ends[1:] - np.maximum(starts[1:], previous_end[:-1])).sum())


def _depth(u, v, name, fit, width, height, sx, sy):
    # Same fitted boundary as the detector; measure depth at pixel centres.
    if name in CORNER_NAMES:
        if name.endswith("right"):
            u = width - 1 - u
        if name.startswith("bottom"):
            v = height - 1 - v
        r = fit.get("radius", 25.)
        qx = r - (u - fit.get("offset_u", 0.))
        qy = r - (v - fit.get("offset_v", 0.))
        distance = r - (np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
                        + np.minimum(np.maximum(qx, qy), 0))
        return np.maximum(distance, 0.) * ((sx + sy) / 2.)
    offset = fit.get("offset", 0.)
    distance = {"top": v, "bottom": height - 1 - v,
                "left": u, "right": width - 1 - u}[name] - offset
    return np.maximum(distance, 0.) * (sy if name in ("top", "bottom") else sx)

# Measure only evaluated candidate pixels, with per-region 8-connectivity
def measure_damage(region: DamageRegion, mask: np.ndarray, evaluated: np.ndarray,
                   matrix: np.ndarray, name: str, *, width: int = 630,
                   height: int = 880, geometry_status: str = "needs_review") -> dict:
    if name not in CORNER_NAMES + EDGE_NAMES or width < 2 or height < 2:
        raise ValueError("Invalid damage metric region")
    analysis = region.analysis_mask
    mask, evaluated = np.asarray(mask, dtype=bool), np.asarray(evaluated, dtype=bool)
    if (mask.shape != analysis.shape or evaluated.shape != analysis.shape
            or np.any(mask & ~evaluated) or np.any(evaluated & ~analysis)):
        raise ValueError("Damage masks do not agree")
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not np.max(np.abs(matrix)):
        raise ValueError("Invalid homography")
    matrix = matrix / np.max(np.abs(matrix))
    if np.linalg.matrix_rank(matrix) != 3:
        raise ValueError("Invalid homography")
    sx, sy = CARD_WIDTH_MM / (width - 1), CARD_HEIGHT_MM / (height - 1)
    left, top, _, _ = region.crop.bounds
    is_edge = name in EDGE_NAMES
    fit = region.boundary_fit or {}
    reasons = ["candidate_masks_not_validated", "nominal_card_dimensions"]
    if geometry_status != "supported":
        reasons.append("outer_geometry_needs_review")
    if fit.get("status") != "fitted":
        reasons.append("card_boundary_fit_unverified")
    if region.crop.clipped:
        reasons.append("crop_clipped")
    status = "unavailable" if not evaluated.any() else "partial" if np.any(analysis & ~evaluated) else "measured"
    if status != "measured":
        reasons.append("incomplete_analysis_coverage")
    result = dict(method=METHOD, status=status, provisional=True, review_reasons=reasons,
                  analysis_area_mm2=None, evaluated_area_mm2=None, coverage=None,
                  damage_area_mm2=None, largest_component_mm2=None, damage_ratio=None,
                  damaged_length_mm=None, max_damage_depth_mm=None, component_count=None,
                  components=None, evaluated_pixel_area_mm2_range=None)
    try:
        area, area_range = _mask_area(matrix, analysis, left, top, sx, sy)
        observed, observed_range = ((area, area_range) if status == "measured"
                                    else _mask_area(matrix, evaluated, left, top, sx, sy))
        result.update(analysis_area_mm2=area, evaluated_area_mm2=observed,
                      coverage=observed / area if area else None,
                      evaluated_pixel_area_mm2_range=observed_range)
        if not observed:
            return result
        result.update(damage_area_mm2=0., largest_component_mm2=0., damage_ratio=0.,
                      damaged_length_mm=0. if is_edge else None, max_damage_depth_mm=0.,
                      component_count=0, components=[])
        if not mask.any():
            return result
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        y, x = np.nonzero(mask)
        ids = labels[y, x]
        native_x, native_y = x + left, y + top
        pixel_area, x0, x1, y0, y1 = _footprints(matrix, native_x, native_y, sx, sy)
        u, v, _ = _project(matrix, native_x, native_y)
        depth = _depth(u, v, name, fit, width, height, sx, sy)
        starts, ends = (x0, x1) if name in ("top", "bottom") else (y0, y1)
        order = np.argsort(ids, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(ids[order])) + 1)
        components = []
        for group in groups:
            i = int(ids[group[0]])
            bx, by, bw, bh, count = map(int, stats[i])
            weights = pixel_area[group]
            components.append(dict(
                id=i, candidate_pixels=count, area_mm2=float(weights.sum()),
                source_bounds=[left + bx, top + by, left + bx + bw, top + by + bh],
                card_bounds_mm=[float(x0[group].min()), float(y0[group].min()),
                                float(x1[group].max()), float(y1[group].max())],
                centroid_mm=[float(np.average(u[group] * sx, weights=weights)),
                             float(np.average(v[group] * sy, weights=weights))],
                max_depth_mm=float(depth[group].max()),
                length_mm=_union_length(starts[group], ends[group]) if is_edge else None,
            ))
        total = float(pixel_area.sum())
        result.update(damage_area_mm2=total, damage_ratio=total / observed,
                      largest_component_mm2=max(c["area_mm2"] for c in components),
                      damaged_length_mm=_union_length(starts, ends) if is_edge else None,
                      max_damage_depth_mm=float(depth.max()), component_count=n - 1,
                      components=components)
        return result
    except ValueError:
        # Never turn invalid physical projections into zero damage.
        return dict(method=METHOD, status="unavailable", provisional=True,
                    review_reasons=reasons + ["physical_projection_invalid"],
                    **{key: None for key in result if key not in
                       ("method", "status", "provisional", "review_reasons")})


def summarize_damage(entries: dict, *, kind: str) -> dict:
    names = CORNER_NAMES if kind == "corner" else EDGE_NAMES if kind == "edge" else ()
    if not names:
        raise ValueError("Invalid damage group")
    metrics = [entries.get(name, {}).get("damage_metrics") for name in names]
    available = [m for m in metrics if m and m["status"] in ("measured", "partial")]
    complete = len(available) == len(names) and all(m["status"] == "measured" for m in available)
    known_areas = [m for m in metrics if m and m["analysis_area_mm2"] is not None]
    area = sum(m["analysis_area_mm2"] for m in known_areas) if len(known_areas) == len(names) else None
    observed = sum(m["evaluated_area_mm2"] for m in known_areas) if known_areas else None
    total = sum(m["damage_area_mm2"] for m in available) if available else None
    return dict(method=METHOD, status="measured" if complete else "partial" if available else "unavailable",
                provisional=True, nominal_card_size_mm=[CARD_WIDTH_MM, CARD_HEIGHT_MM],
                expected_regions=len(names), evaluated_regions=len(available),
                affected_regions=sum(m["component_count"] > 0 for m in available) if available else None,
                analysis_area_mm2=area, evaluated_area_mm2=observed,
                coverage=observed / area if area and observed is not None else None,
                damage_area_mm2=total, damage_ratio=total / observed if observed and total is not None else None,
                largest_component_mm2=max(m["largest_component_mm2"] for m in available) if available else None,
                max_damage_depth_mm=max(m["max_damage_depth_mm"] for m in available) if available else None,
                damaged_length_mm=sum(m["damaged_length_mm"] for m in available) if available and kind == "edge" else None,
                component_count=sum(m["component_count"] for m in available) if available else None,
                component_count_scope="sum_of_region_components",
                coverage_scope="available_analysis_band_only",
                review_reasons=sorted({reason for m in metrics if m for reason in m["review_reasons"]}
                                      | ({"incomplete_analysis_coverage"} if not complete else set())))
