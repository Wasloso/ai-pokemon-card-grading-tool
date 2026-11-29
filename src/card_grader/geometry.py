import cv2
import numpy as np


# Rectify a card from TL, TR, BR, BL corner points
def rectify_card(
    image: np.ndarray, corners: np.ndarray, width: int = 630, height: int = 880
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(corners, dtype=np.float32)

    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Expected four finite corner points")

    if width < 2 or height < 2:
        raise ValueError("Invalid output dimensions")

    h, w = image.shape[:2]

    if ((points < 0) | (points >= [w, h])).any():
        raise ValueError("Corners outside image")

    if not cv2.isContourConvex(points) or cv2.contourArea(points, oriented=True) < 1:
        raise ValueError("Expected an ordered convex quadrilateral")

    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(points, target)
    rectified = cv2.warpPerspective(image, matrix, (width, height))

    return rectified, matrix

# Return clockwise corners, beginning at the upper short edge
def order_corners(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)

    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Expected four finite corner points")

    center = points.mean(axis=0)
    angles = np.arctan2(
        points[:, 1] - center[1],
        points[:, 0] - center[0]
    )

    ordered = points[np.argsort(angles)]

    if not cv2.isContourConvex(ordered) or cv2.contourArea(ordered) < 1:
        raise ValueError("Expected a convex quadrilateral")

    lengths = np.linalg.norm(
        np.roll(ordered, -1, axis=0) - ordered,
        axis=1
    )

    first = (
        0 if lengths[0] + lengths[2] <= lengths[1] + lengths[3]
        else 1
    )

    candidates = (first, first + 2)
    midpoints = (ordered + np.roll(ordered, -1, axis=0)) / 2

    start = min(candidates, key=lambda i: (midpoints[i, 1], midpoints[i, 0]))

    return np.roll(ordered, -start, axis=0)

# Candidate detection works on a reduced image
DETECTION_SIZE = 800
CARD_RATIO = 63 / 88

# Use luminance and colour differences, with several smoothing scales
def _edge_maps(lab: np.ndarray):
    for blur in (5, 11):
        smooth = cv2.GaussianBlur(lab, (blur, blur), 0)
        
        for low, high in ((12, 35), (25, 70)):
            edges = np.maximum.reduce([
                cv2.Canny(smooth[:, :, channel], low, high)
                for channel in range(3)
            ])

            for kernel in (3, 11):
                yield cv2.morphologyEx(
                    edges, cv2.MORPH_CLOSE,
                    np.ones((kernel, kernel), dtype=np.uint8)
                )

def _foreground_mask(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    x, y = max(1, round(w * 0.06)), max(1, round(h * 0.06))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.grabCut(image, mask, (x, y, w - 2*x, h - 2*y),
                None, None, 2, cv2.GC_INIT_WITH_RECT)
    foreground = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD))

    return cv2.morphologyEx(
        foreground.astype(np.uint8) * 255, cv2.MORPH_CLOSE,
        np.ones((13, 13), dtype=np.uint8)
    )

def _sample(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    return cv2.remap(
        image, points[:, 0].astype(np.float32)[None, :],
        points[:, 1].astype(np.float32)[None, :], cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )[0].astype(np.float32)

# Heuristic geometric and boundary score
def _score_candidate(points: np.ndarray, lab: np.ndarray) -> float | None:
    h, w = lab.shape[:2]

    if ((points < 3) | (points >= [w - 3, h - 3])).any():
        return None
    
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)

    if min(lengths) < 10:
        return None

    ratio = (lengths[0] + lengths[2]) / (lengths[1] + lengths[3])

    if not 0.48 <= ratio <= 0.93:
        return None

    if min(lengths[0] / lengths[2], lengths[2] / lengths[0],
           lengths[1] / lengths[3], lengths[3] / lengths[1]) < 0.55:
        return None

    medians, coverage = [], []

    for i in range(4):
        a, b = points[i], points[(i + 1) % 4]
        edge = b - a
        inward = np.array([-edge[1], edge[0]]) / lengths[i]
        locations = a + np.linspace(0.12, 0.88, 60)[:, None] * edge
        # Rounded tips in cards are excluded, compare the two sides of each straight edge
        inside = _sample(lab, locations + 9 * inward)
        outside = _sample(lab, locations - 9 * inward)
        
        contrast = np.linalg.norm(inside - outside, axis=1)
        
        medians.append(float(np.median(contrast)))
        coverage.append(float(np.mean(contrast > 12)))

    #A candidate needs visible evidence on most sides
    if min(medians) < 5 or sum(value >= 12 for value in medians) < 3:
        return None

    area_fraction = cv2.contourArea(points) / (w * h)
    center_offset = np.linalg.norm(points.mean(axis=0) / [w, h] - 0.5)

    return float(
        np.mean(np.minimum(medians, 35)) + 0.4 * min(min(medians), 35)
        + 12 * min(coverage) + 8 * np.mean(coverage)
        - 40 * abs(ratio - CARD_RATIO) + 250 * area_fraction
        - 35 * center_offset
    )

def _find_candidates(mask: np.ndarray, lab: np.ndarray):
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
        area = cv2.contourArea(contour)

        if not 0.04 * w * h < area < 0.85 * w * h:
            continue

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)

        if hull_area <= 0 or area / hull_area < 0.8:
            continue

        perimeter = cv2.arcLength(hull, True)

        for epsilon in (0.008, 0.012, 0.018, 0.025, 0.035):
            approx = cv2.approxPolyDP(hull, epsilon * perimeter, True)

            if len(approx) != 4:
                continue
            
            try:
                points = order_corners(approx.reshape(4, 2))
            except ValueError:
                continue

            score = _score_candidate(points, lab)

            if score is not None:
                yield score, points
                break

# Find continuous straight boundaries near a coarse quadrilateral
def _fit_outline(image: np.ndarray, points: np.ndarray, radius: int | None = None) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (5, 5), 0)
    
    short_side = min(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1))

    if radius is None:
        radius = int(np.clip(short_side * 0.065, 9, 24))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    
    lines = []
    for i in range(4):
        a, b = points[i], points[(i + 1) % 4]
        direction = (b - a) / np.linalg.norm(b - a)
        inward = np.array([-direction[1], direction[0]])
        base = a + (b - a) * np.linspace(0.15, 0.85, 80, dtype=np.float32)[:, None]
        positions = base[:, None, :] + offsets[None, :, None] * inward

        def sample_grid(grid: np.ndarray) -> np.ndarray:
            return cv2.remap(
                lab, grid[..., 0].astype(np.float32), grid[..., 1].astype(np.float32),
                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )

        contrast = np.linalg.norm(
            sample_grid(positions + 2 * inward) - sample_grid(positions - 2 * inward),
            axis=-1
        )

        # Search endpoint offsets, so the fitted line can also change angle
        u, v = np.meshgrid(np.arange(len(offsets)), np.arange(len(offsets)))
        u, v = u.ravel(), v.ravel()
        t = np.linspace(0, 1, len(base))

        indices = np.rint(u[:, None] * (1 - t) + v[:, None] * t).astype(int)
        values = contrast[np.arange(len(base))[None, :], indices]
        lower_quartile = np.quantile(values, 0.25, axis=1)
        scores = np.median(values, axis=1) + 0.5 * lower_quartile
        grid = scores.reshape(len(offsets), len(offsets)).astype(np.float32)
        peaks = grid >= cv2.dilate(grid, np.ones((5, 5), np.uint8)) - 1e-4

        eligible = (
            peaks.ravel() & (scores >= max(4, 0.25 * scores.max()))
            & (lower_quartile >= 2) & (np.abs(u - v) <= radius)
        )

        if not eligible.any():
            return points
        
        # Prefer a coherent exernal boundary rather than a stronger printed line
        utility = (
            -(u + v) / (2 * (len(offsets) - 1))
            + 0.13 * scores / (scores.max() + 1e-6)
            - 0.13 * np.abs(u - v) / (len(offsets) - 1)
        )

        j = np.argmax(np.where(eligible, utility, -np.inf))
        q1 = base[0] + offsets[u[j]] * inward
        q2 = base[-1] + offsets[v[j]] * inward
        lines.append((q1, q2 - q1))

    # Intersections are virtual sharp corners, not the rounded tips
    refined = []
    for i in range(4):
        q1, v1 = lines[ i -1]
        q2, v2 = lines[i]

        try:
            t = np.linalg.solve(np.column_stack([v1, -v2]), q2 - q1)[0]
        except np.linalg.LinAlgError:
            return points

        refined.append(q1 + t * v1)
    
    result = np.array(refined, dtype=np.float32)
    h, w = image.shape[:2]

    if (not np.isfinite(result).all() or not cv2.isContourConvex(result)
            or cv2.contourArea(result, oriented=True) <= 0
            or ((result < 0) | (result >= [w, h])).any()
            or np.max(np.linalg.norm(result - points, axis=1)) > 2 * radius):
        return points

    return result

# Refine the outline on original pixels in a narrow search band
def _refine_native_outline(image: np.ndarray, points: np.ndarray, radius: int) -> np.ndarray:
    h, w = image.shape[:2]
    padding = radius + 8

    left, top = np.maximum(np.floor(points.min(axis=0)).astype(int) - padding, 0)
    right, bottom = np.minimum(np.ceil(points.max(axis=0)).astype(int) + padding + 1, [w, h])

    origin = np.array([left, top], dtype=np.float32)
    roi = image[top:bottom, left:right]

    return _fit_outline(roi, points - origin, radius=radius) + origin

# Return the best provisional outline for a single, fully visible card
def detect_card_corners(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 image")
    
    h, w = image.shape[:2]
    
    if min(h, w) < 20:
        raise ValueError("Image is too small")
    
    scale = min(1.0, DETECTION_SIZE / max(h, w))
    
    sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    score_image = cv2.GaussianBlur(lab, (9, 9), 0)
    candidates = []
    
    for edges in _edge_maps(lab):
        candidates.extend(_find_candidates(edges, score_image))
    
    try:
        candidates.extend(_find_candidates(_foreground_mask(small), score_image))
    except cv2.error:
        pass
    
    if not candidates:
        raise ValueError("No plausible card outline found")
    
    _, best = max(candidates, key=lambda item: item[0])
    best = _fit_outline(small, best)

    factors = np.array([w / sw, h / sh], dtype=np.float32)

    if (sw, sh) == (w, h):
        return best

    best = (best + 0.5) * factors - 0.5
    radius = int(np.clip(np.ceil(4 * factors.max()), 4, 16))

    return _refine_native_outline(image, best, radius)