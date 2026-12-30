import cv2
import numpy as np
from card_grader.vision.edge_quality import assess_edge_quality


class CardOutlineNotFoundError(ValueError):
    """The photograph did not yield a card outline to analyze."""


# Compute the homography without resampling the image
def _card_homography(
    image: np.ndarray, corners: np.ndarray, width: int = 630, height: int = 880
) -> np.ndarray:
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

    return cv2.getPerspectiveTransform(points, target)


# Rectify a card from TL, TR, BR, BL corner points
def rectify_card(
    image: np.ndarray, corners: np.ndarray, width: int = 630, height: int = 880
) -> tuple[np.ndarray, np.ndarray]:
    matrix = _card_homography(image, corners, width, height)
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
def _score_candidate(points: np.ndarray, lab: np.ndarray, *, tight: bool = False) -> float | None:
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
        distance = 3 if tight else 9
        inner = locations + distance * inward
        outer = locations - distance * inward
        inside = _sample(lab, inner)
        outside = _sample(lab, outer)

        contrast = np.linalg.norm(inside - outside, axis=1)
        if tight:
            valid = ((inner >= 0) & (inner <= [w - 1, h - 1])
                     & (outer >= 0) & (outer <= [w - 1, h - 1])).all(axis=1)
            if valid.mean() < 0.70:
                return None
            medians.append(float(np.median(contrast[valid])))
            coverage.append(float(np.mean(valid & (contrast > 12))))
        else:
            medians.append(float(np.median(contrast)))
            coverage.append(float(np.mean(contrast > 12)))

    #A candidate needs visible evidence on most sides
    if min(medians) < 5 or sum(value >= 12 for value in medians) < 3:
        return None

    area_fraction = cv2.contourArea(points) / (w * h)
    center_offset = np.linalg.norm(points.mean(axis=0) / [w, h] - 0.5)

    if tight:
        # Prioritize the weakest real edge and its coverage, not just area.
        return float(min(medians) + np.mean(medians) + 35 * min(coverage)
                     + 10 * area_fraction - 40 * abs(ratio - CARD_RATIO))

    return float(
        np.mean(np.minimum(medians, 35)) + 0.4 * min(min(medians), 35)
        + 12 * min(coverage) + 8 * np.mean(coverage)
        - 40 * abs(ratio - CARD_RATIO) + 250 * area_fraction
        - 35 * center_offset
    )

def _fit_contour_sides(contour: np.ndarray, points: np.ndarray) -> np.ndarray | None:
    # Fit the straight portions of the actual contour, not the rounded tips.
    samples = contour.reshape(-1, 2).astype(np.float32)
    lines = []
    for i in range(4):
        a, b = points[i], points[(i + 1) % 4]
        edge = b - a
        length = np.linalg.norm(edge)
        direction = edge / length
        inward = np.array([-direction[1], direction[0]])
        t = (samples - a) @ direction / length
        offset = (samples - a) @ inward
        keep = (t >= 0.15) & (t <= 0.85) & (np.abs(offset) <= 24)
        if keep.sum() < 12 or np.ptp(t[keep]) < 0.5:
            return None
        vx, vy, x, y = cv2.fitLine(samples[keep], cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x, y]), np.array([vx, vy])))

    corners = []
    for i in range(4):
        q1, v1 = lines[i - 1]
        q2, v2 = lines[i]
        try:
            k = np.linalg.solve(np.column_stack([v1, -v2]), q2 - q1)[0]
        except np.linalg.LinAlgError:
            return None
        corners.append(q1 + k * v1)
    result = np.asarray(corners, dtype=np.float32)
    if not np.isfinite(result).all() or not cv2.isContourConvex(result) or cv2.contourArea(result, oriented=True) <= 0:
        return None
    if np.max(np.linalg.norm(result - points, axis=1)) > 30:
        return None
    return result


def _find_candidates(mask: np.ndarray, lab: np.ndarray, *, min_area: float = 0.04, max_area: float = 0.85, tight: bool = False):
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE if tight else cv2.CHAIN_APPROX_SIMPLE)

    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
        area = cv2.contourArea(contour)

        if not min_area * w * h < area < max_area * w * h:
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

            if tight:
                fitted = _fit_contour_sides(contour, points)
                if fitted is None:
                    continue
                points = fitted

            score = _score_candidate(points, lab, tight=tight)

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

# Refine each straight side using multiscale colour gradient
def _fit_gradient_outline(image: np.ndarray, points: np.ndarray, radius: int, *, back: bool = False, tight: bool = False) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    t = np.linspace(0.12, 0.88, 100, dtype=np.float32)
    h, w = image.shape[:2]
    lines = []

    for i in range(4):
        a, b = points[i], points[(i + 1) % 4]
        edge = b - a
        direction = edge / np.linalg.norm(edge)
        inward = np.array([-direction[1], direction[0]])
        base = a + t[:, None] * edge
        grid = base[:, None, :] + offsets[None, :, None] * inward
        profile = cv2.remap(
            lab, grid[..., 0].astype(np.float32), grid[..., 1].astype(np.float32),
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        gradients = []

        for sigma in (1.0, 3.0):
            smooth = cv2.GaussianBlur(profile, (0, 1), sigmaX=sigma)
            gradients.append(np.gradient(smooth, axis=1) * sigma)

        gradient = np.mean(gradients, axis=0)
        strength = np.linalg.norm(gradient, axis=2)

        # Search straight lines with independently shifted endpoints
        u, v = np.meshgrid(np.arange(len(offsets)), np.arange(len(offsets)))
        u, v = u.ravel(), v.ravel()
        alpha = (t - t[0]) / (t[-1] - t[0])
        indices = np.rint(u[:, None] * (1 - alpha) + v[:, None] * alpha).astype(int)
        rows = np.arange(len(t))[None, :]
        values = strength[rows, indices]
        vectors = gradient[rows, indices]
        median = np.median(values, axis=1)
        lower = np.quantile(values, 0.25, axis=1)
        coherence = np.linalg.norm(np.mean(vectors, axis=1), axis=1) / (
            np.mean(values, axis=1) + 1e-6
        )
        scores = (median + lower) * (0.5 + 0.5 * coherence)
        surface = scores.reshape(len(offsets), -1).astype(np.float32)
        peaks = surface >= cv2.dilate(surface, np.ones((5, 5), np.uint8)) - 1e-5
        shift = (offsets[u] + offsets[v]) / 2
        eligible = (
            peaks.ravel() & (scores >= max(2.0, 0.20 * scores.max()))
            & (lower >= 0.8) & (coherence >= 0.40)
            & (np.abs(u - v) <= radius // 2)
            & (offsets[u] <= 6) & (offsets[v] <= 6)
            & (u > 1) & (v > 1)
            & (u < len(offsets) - 2) & (v < len(offsets) - 2)
        )

        # For tight scans, require real pixels on both sides of the transition.
        # Prefer the coherent strong card boundary over faint sleeve seams.
        if tight:
            valid_grid = ((grid >= 0) & (grid <= [w - 1, h - 1])).all(axis=-1)
            valid_band = np.zeros_like(valid_grid)
            valid_band[:, 3:-3] = valid_grid[:, :-6] & valid_grid[:, 6:]
            eligible = (
                peaks.ravel() & (scores >= max(2.0, 0.45 * scores.max()))
                & (lower >= 0.8) & (coherence >= 0.40)
                & (np.abs(u - v) <= radius)
                & (valid_band[rows, indices].mean(axis=1) >= 0.95)
                & (u > 2) & (v > 2)
                & (u < len(offsets) - 3) & (v < len(offsets) - 3)
            )

        expanded = False

        if not tight and back and (not eligible.any() or scores[eligible].max() < 0.8 * scores.max()):
            wider = (
                peaks.ravel()
                & (scores >= max(10.0, 0.8 * scores.max()))
                & (lower >= 4.0)
                & (coherence >= 0.65)
                & (np.abs(u - v) <= 1.5 * radius)
                & (offsets[u] <= radius // 2)
                & (offsets[v] <= radius // 2)
                & (u > 1)
                & (v > 1)
                & (u < len(offsets) - 2)
                & (v < len(offsets) - 2)
            )

            if wider.any():
                eligible = wider
                expanded = True

        if not eligible.any():
            lines.append((a, edge))
            continue

        # Prefer an outward transition only if it has consistent evidence
        utility = (scores / (scores.max() + 1e-6) - (0.25 if expanded else 1.05) * shift / radius)
        if tight:
            utility = scores / (scores.max() + 1e-6) - 0.15 * np.abs(shift) / radius
        j = np.argmax(np.where(eligible, utility, -np.inf))

        # Follow the selected line locally; do not jump to another printed edge
        chosen = indices[j]
        nearby = np.clip(chosen[:, None] + np.arange(-2, 3), 1, len(offsets) - 2)
        peak = nearby[np.arange(len(t)), np.argmax(strength[rows.T, nearby], axis=1)]
        row = np.arange(len(t))
        left = strength[row, peak - 1]
        middle = strength[row, peak]
        right = strength[row, peak + 1]
        denominator = left - 2 * middle + right
        delta = np.zeros_like(middle)
        valid = denominator < -1e-5
        delta[valid] = np.clip(0.5 * (left[valid] - right[valid]) / denominator[valid], -0.5, 0.5)
        good = middle >= max(0.75, 0.35 * np.median(middle))
        if tight:
            good &= valid_band[row, peak]
        if good.sum() < 60:
            lines.append((a, edge))
            continue
        samples = base + (offsets[peak] + delta)[:, None] * inward
        vx, vy, x, y = cv2.fitLine(samples[good].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x, y]), np.array([vx, vy])))

    corners = []

    for i in range(4):
        q1, v1 = lines[i - 1]
        q2, v2 = lines[i]

        try:
            k = np.linalg.solve(np.column_stack([v1, -v2]), q2 - q1)[0]
        except np.linalg.LinAlgError:
            return points
        
        corners.append(q1 + k * v1)

    result = np.asarray(corners, dtype=np.float32)
    if (not np.isfinite(result).all() or not cv2.isContourConvex(result)
            or cv2.contourArea(result, oriented=True) <= 0
            or ((result < 0) | (result >= [w, h])).any()
            or np.max(np.linalg.norm(result - points, axis=1)) > 2 * radius):
        return points
    return result 

# Refine the outline on original pixels in a narrow search band
def _refine_native_outline(image: np.ndarray, points: np.ndarray, radius: int, *, back: bool = False, tight: bool = False) -> np.ndarray:
    h, w = image.shape[:2]
    padding = radius + 8

    left, top = np.maximum(np.floor(points.min(axis=0)).astype(int) - padding, 0)
    right, bottom = np.minimum(np.ceil(points.max(axis=0)).astype(int) + padding + 1, [w, h])

    origin = np.array([left, top], dtype=np.float32)
    roi = image[top:bottom, left:right]

    return _fit_gradient_outline(roi, points - origin, radius=radius, back=back, tight=tight) + origin


def _colour_outline(image: np.ndarray, points: np.ndarray, back: bool) -> np.ndarray:
    # Fit the half-height of the local chroma step. Edge highlights on the
    # transparent holder can be much brighter than the actual printed edge.
    lines = []
    t = np.linspace(0.13, 0.87, 120, dtype=np.float32)
    for a, b in zip(points, np.roll(points, -1, axis=0), strict=True):
        edge = b - a
        normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
        radius = int(np.clip(np.linalg.norm(edge) * 0.018, 6, 32))
        offsets = np.arange(-radius, radius+1, dtype=np.float32)
        grid = a + t[:, None, None] * edge + offsets[None, :, None] * normal
        pixels = cv2.remap(image, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR).astype(np.float32)
        signal = (pixels[:, :, 2] - pixels[:, :, 0]) * (1 if back else -1)
        low = np.median(signal[:, :4], axis=1)
        high = np.median(signal[:, -4:], axis=1)
        above = signal > ((low + high) / 2)[:, None]
        crossings = ~above[:, :-1] & above[:, 1:]
        ok = (high - low > 22) & (crossings.sum(axis=1) == 1)
        if ok.sum() < 70:
            return points
        indices = crossings.argmax(axis=1)
        pos = offsets[indices] + 0.5
        for _ in range(3):
            slope, intercept = np.polyfit(t[ok], pos[ok], 1)
            ok &= np.abs(pos - (slope * t + intercept)) <= 2.5
            if ok.sum() < 60 or np.ptp(t[ok]) < 0.45:
                return points
        lines.append((a + intercept * normal, edge + slope * normal))
    result = []
    for i, (a, v) in enumerate(lines):
        b, w = lines[i-1]
        try:
            k = np.linalg.solve(np.column_stack([v, -w]), b-a)[0]
        except np.linalg.LinAlgError:
            return points
        result.append(a + k*v)
    fitted = np.float32(result)
    if not cv2.isContourConvex(fitted) or np.max(np.linalg.norm(fitted-points, axis=1)) > 32:
        return points
    return fitted


def _labelled_frame(small: np.ndarray, back: bool) -> np.ndarray | None:
    # A stand or reflections may break the case contour. Check for a separate
    # bright label in card coordinates, without reading its grade.
    from card_grader.vision.card_layout import border_mask
    from card_grader.vision.centering import measure_centering, measure_front_centering

    mask = border_mask(small, "blue" if back else "yellow").astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
        if not 0.08 < cv2.contourArea(c) / mask.size < 0.65:
            continue
        hull = cv2.convexHull(c)
        approx = cv2.approxPolyDP(hull, 0.025 * cv2.arcLength(hull, True), True)
        if len(approx) != 4:
            continue
        try:
            q = order_corners(approx.reshape(4, 2))
        except ValueError:
            continue
        fitted = _fit_contour_sides(c, q)
        if fitted is None:
            continue
        lengths = np.linalg.norm(np.roll(fitted, -1, axis=0) - fitted, axis=1)
        if not 0.64 < (lengths[0] + lengths[2]) / (lengths[1] + lengths[3]) < 0.8:
            continue
        for rotation in (0, 2):
            target = np.float32([[30, 180], [345, 180], [345, 620], [30, 620]])
            matrix = cv2.getPerspectiveTransform(np.roll(fitted, rotation, axis=0), target)
            strip = cv2.warpPerspective(small, matrix, (375, 160))
            bright = (cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY) > 168).astype(np.uint8)
            bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((6, 6), np.uint8))
            bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((13, 17), np.uint8))
            labels, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for label in labels:
                x, y, w, h = cv2.boundingRect(label)
                if (165 < w < 370 and 35 < h < 115 and 0 < y and y+h < 158
                        and abs(x+w/2-187) < 70 and cv2.contourArea(label) > w*h*0.68):
                    card, _ = rectify_card(small, fitted)
                    result = measure_centering(card) if back else measure_front_centering(card)
                    if result["status"] == "measured":
                        return fitted
    return None


def _faint_back(image, points):
    if np.any(points < 0) or np.any(points > np.array(image.shape[1::-1]) - 1):
        return False
    card, _ = rectify_card(image, points, width=126, height=176)
    return np.median(cv2.cvtColor(card[1:5, 25:100], cv2.COLOR_RGB2HSV)[:, :, 1]) < 45


def _align_slab_frame(image, points, back, *, neutral=False, wide=False):
    # Refit each colour transition independently. A bright rail can move
    # one endpoint far enough that a single threshold no longer crosses it.
    t = np.linspace(0.12, 0.88, 100, dtype=np.float32)
    width = np.linalg.norm(points[1] - points[0])
    radius = int(np.clip((0.105 if wide else 0.055) * width, 8, 100 if wide else 70))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    lines = []
    accepted = 0
    for a, b in zip(points, np.roll(points, -1, axis=0), strict=True):
        edge = b - a
        normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
        grid = a + t[:, None, None] * edge + offsets[None, :, None] * normal
        pixels = cv2.remap(image, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR).astype(
            np.float32
        )
        signal = (pixels[..., 2] - pixels[..., 0]) * (1 if back else -1)
        if neutral:
            signal = pixels.mean(axis=2)
        signal = cv2.GaussianBlur(signal, (5, 1), 1)
        gain = signal[:, 4:] - signal[:, :-4]
        score = gain * np.exp(-0.65 * (offsets[2:-2] / radius) ** 2)
        peaks = score.argmax(axis=1)
        pos = offsets[peaks + 2]
        ok = (gain[np.arange(len(t)), peaks] > (6 if wide else 8 if back else 12)) & (
            signal[np.arange(len(t)), peaks + 4] > (3 if back else 12)
        )
        fallback = (a, edge)
        if ok.sum() >= (45 if wide else 55):
            # Robust initial slope from widely separated samples.
            dx = t[:, None] - t
            valid = (dx > 0.25) & ok[:, None] & ok
            if valid.any():
                slope = np.median((pos[:, None] - pos)[valid] / dx[valid])
                intercept = np.median((pos - t * slope)[ok])
                ok &= np.abs(pos - t * slope - intercept) <= max(2.0, width * 0.004)
                if ok.sum() >= (40 if wide else 48) and np.ptp(t[ok]) > 0.45:
                    slope, intercept = np.polyfit(t[ok], pos[ok], 1)
                    if max(abs(intercept), abs(intercept + slope)) <= radius * 1.35:
                        fallback = (a + intercept * normal, edge + slope * normal)
                        accepted += 1
        lines.append(fallback)
    if accepted < 3:
        return points
    result = []
    for i, (a, v) in enumerate(lines):
        b, w = lines[i - 1]
        try:
            k = np.linalg.solve(np.column_stack([v, -w]), b - a)[0]
        except np.linalg.LinAlgError:
            return points
        result.append(a + k * v)
    result = np.float32(result)
    if (
        not cv2.isContourConvex(result)
        or np.any(result < 0)
        or np.any(result >= image.shape[1::-1])
        or np.max(np.linalg.norm(result - points, axis=1)) > 1.8 * radius
    ):
        return points
    return result


def _printed_slab_frame(small: np.ndarray, back: bool) -> np.ndarray | None:
    """Locate a printed frame below a textured label, even on a dark slab."""
    from card_grader.vision.card_layout import border_mask

    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hue, sat, _ = cv2.split(hsv)
    band = (hue >= 92) & (hue <= 151) if back else (hue >= 12) & (hue <= 40)
    delta = small[:, :, 2].astype(np.int16) - small[:, :, 0]
    masks = [band & (sat > t) for t in (65, 110, 35, 155)]
    masks.extend((delta if back else -delta) > t for t in (30, 55, 16))
    smooth = cv2.GaussianBlur(small, (5, 5), 0)
    target = np.float32([[30, 180], [345, 180], [345, 620], [30, 620]])
    seen = []
    best = None
    best_score = 0.0
    for index in range(len(masks) + 4):
        if index < len(masks):
            mask = cv2.morphologyEx(
                masks[index].astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
            )
            kernel = 5
        else:
            low = (35, 12, 70, 35)[index - len(masks)]
            mask = cv2.Canny(smooth, low, 2 * low)
            kernel = 1 if index == len(masks) + 3 else 3
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8)
        )
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
            if not 0.06 < cv2.contourArea(c) / mask.size < 0.65:
                continue
            hull = cv2.convexHull(c)
            approx = cv2.approxPolyDP(hull, cv2.arcLength(hull, True) * 0.025, True)
            if len(approx) != 4:
                continue
            try:
                points = order_corners(approx.reshape(4, 2))
            except ValueError:
                continue
            q = _fit_contour_sides(c, points)
            if q is None or any(np.max(np.abs(q - other)) < 2 for other in seen):
                continue
            seen.append(q)
            lengths = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
            ratio = sum(lengths[1::2]) / sum(lengths[::2])
            if not 0.65 < ratio < 0.79:
                continue
            for rotation in (0, 2):
                matrix = cv2.getPerspectiveTransform(
                    np.roll(q, rotation, axis=0), target
                )
                image = cv2.warpPerspective(small, matrix, (375, 640))
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                label = cv2.Canny(gray[:160], 35, 90)
                # Text across a separate label and a horizontal separator.
                if (
                    np.mean(label[45:123, 35:340] > 0) < 0.075
                    or np.max(np.mean(label[115:159, 50:325] > 0, axis=1)) < 0.22
                ):
                    continue
                # A nested plastic pocket has a label immediately above it
                # and a second horizontal rail just inside its upper edge.
                # Use its inset as a seed only, then require visible transitions.
                if index >= len(masks) and 0.69 < ratio < 0.76:
                    row_edges = np.mean(cv2.Canny(gray, 35, 90)[:, 50:325] > 0, axis=1)
                    if (
                        row_edges[146:158].max() > 0.43
                        and row_edges[181:194].max() > 0.32
                        and np.mean(label[75:142, 35:340] > 0) > 0.085
                    ):
                        inset = np.float32(
                            [[44, 199], [331, 199], [331, 603], [44, 603]]
                        )
                        seed = cv2.perspectiveTransform(
                            inset[None], np.linalg.inv(matrix)
                        )[0]
                        seed = np.roll(seed, rotation, axis=0)
                        refined = _align_slab_frame(small, seed, back, neutral=not back)
                        if refined is not seed and best_score < 0.62:
                            best, best_score = refined, 0.62

                def strips(arr, offset):
                    return (
                        arr[180 + offset : 186 + offset, 75:300],
                        arr[614 - offset : 620 - offset, 75:300],
                        arr[245:555, 30 + offset : 36 + offset],
                        arr[245:555, 339 - offset : 345 - offset],
                    )

                colour = border_mask(image, "blue" if back else "yellow")
                inside = [s.mean() for s in strips(colour, 3)]
                outside = [s.mean() for s in strips(colour, -10)]
                coverage = np.mean(inside)
                contrast = coverage - np.mean(outside)
                chroma = image[:, :, 2].astype(np.float32) - image[:, :, 0]
                if not back:
                    chroma = -chroma
                gain = np.array(
                    [
                        np.median(x) - np.median(y)
                        for x, y in zip(
                            strips(chroma, 3), strips(chroma, -10), strict=True
                        )
                    ]
                )
                if (
                    coverage > 0.54
                    and min(inside) > 0.12
                    and (contrast > 0.24 or np.median(gain) > 18)
                ):
                    score = coverage + max(
                        contrast, min(float(np.median(gain)) / 85, 1.0)
                    )
                elif (
                    back and coverage > 0.60 and np.median(gain) > 6 and contrast > 0.10
                ):
                    score = 0.5
                elif not back:
                    silver = border_mask(image, "silver")
                    support = np.mean([s.mean() for s in strips(silver, 3)])
                    step = [
                        np.median(x) - np.median(y)
                        for x, y in zip(strips(gray, 3), strips(gray, -10), strict=True)
                    ]
                    if support + coverage >= 0.58 and np.median(step) >= 20:
                        score = 0.5 + support * 0.5 + coverage * 0.5
                    elif (
                        index >= len(masks)
                        and np.median(step) > 5
                        and np.mean(label[45:123, 35:340] > 0) > 0.115
                        and np.max(np.mean(label[115:159, 50:325] > 0, axis=1)) > 0.29
                        and 0.69 < ratio < 0.745
                    ):
                        score = 0.45
                    else:
                        continue
                else:
                    continue
                score -= 3 * abs(ratio - CARD_RATIO)
                if np.any(q < 0) or np.any(q >= small.shape[1::-1]):
                    continue
                if score > best_score:
                    best_score, best = score, q
                if score > 1.8:
                    return q
    return best


def _slab_card(edges: np.ndarray, small: np.ndarray, back: bool) -> np.ndarray | None:
    """Require a tall case, separate label, and a supported printed card frame."""
    from card_grader.vision.centering import measure_centering, measure_front_centering

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    quads = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:32]:
        area = cv2.contourArea(c)
        if area < 0.016 * edges.size:
            break
        hull = cv2.convexHull(c)
        if area < 0.87 * cv2.contourArea(hull):
            continue
        approx = cv2.approxPolyDP(hull, 0.022 * cv2.arcLength(hull, True), True)
        if len(approx) != 4:
            continue
        try:
            q = order_corners(approx.reshape(4, 2))
        except ValueError:
            continue
        if not any(np.max(np.linalg.norm(q - old, axis=1)) < 4 for old, _ in quads):
            quads.append((q, c))

    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    suspected = False
    for outer, _ in quads:
        if cv2.contourArea(outer) < edges.size * 0.18:
            continue
        lengths = np.linalg.norm(np.roll(outer, -1, axis=0) - outer, axis=1)
        ratio = (lengths[0] + lengths[2]) / (lengths[1] + lengths[3])
        if not 0.52 < ratio < 0.675:
            continue
        transform = cv2.getPerspectiveTransform(outer, unit)
        for flipped in (False, True):
            labels, cards = [], []
            for q, contour in quads:
                coords = cv2.perspectiveTransform(q[None], transform)[0]
                if flipped:
                    coords = 1 - coords
                x, y = coords.mean(axis=0)
                w, h = np.ptp(coords, axis=0)
                if abs(x - 0.5) > 0.07 or coords.min() < 0.005 or coords.max() > 0.995:
                    continue
                if 0.55 < w < 0.98 and 0.055 < h < 0.23 and 0.04 < y < 0.2:
                    labels.append(coords[:, 1].max())
                if (0.66 < w < 0.94 and 0.55 < h < 0.78 and 0.54 < y < 0.67
                        and 0.64 < ratio * w / h < 0.79):
                    cards.append((q, contour, coords[:, 1].min()))
            if not labels:
                continue
            suspected = True
            for q, contour, top in cards:
                if min(labels) >= top:
                    continue
                fitted = _fit_contour_sides(contour, q)
                if fitted is None:
                    continue
                card, _ = rectify_card(small, fitted)
                result = measure_centering(card) if back else measure_front_centering(card)
                if result["status"] == "measured" and all(
                    12 <= s["margin_px"] <= 60 for s in result["sides"].values()
                ):
                    return fitted
    if suspected:
        raise CardOutlineNotFoundError(
            "Possible slab detected. Cannot verify the card frame. "
            "Crop the photo around the card, leaving a narrow margin."
        )
    return None


# Return the best provisional outline for a single, fully visible card
def detect_card_corners(image: np.ndarray, *, back: bool = False, adaptive: bool = True, diagnostics: dict | None = None) -> np.ndarray:
    if (image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8):
        raise ValueError("Expected an RGB uint8 image")

    h, w = image.shape[:2]

    if min(h, w) < 20:
        raise CardOutlineNotFoundError("Image is too small. Upload a higher-resolution photo of the whole card.")

    scale = min(1.0, DETECTION_SIZE / max(h, w))

    sw, sh = (
        max(1, round(w * scale)),
        max(1, round(h * scale)),
    )

    small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    score_image = cv2.GaussianBlur(lab, (9, 9), 0)

    factors = np.array([w / sw, h / sh], dtype=np.float32)

    candidates = []

    def refine(points: np.ndarray) -> np.ndarray:
        best = _fit_outline(small, points)
        best = (best + 0.5) * factors - 0.5

        short_side = min(
            np.linalg.norm(
                np.roll(best, -1, axis=0) - best,
                axis=1,
            )
        )

        radius = int(np.clip(np.ceil(0.05 * short_side), 12, 40))

        return _refine_native_outline(image, best, radius, back=back)

    tight_candidates = []
    for index, edges in enumerate(_edge_maps(lab)):
        if index == 0:
            inside = _labelled_frame(small, back)
            extra = inside is None
            if extra:
                inside = _printed_slab_frame(small, back)
            colour_frame = inside is not None
            if inside is None:
                inside = _slab_card(edges, small, back)
            if inside is not None:
                native = (inside + 0.5) * factors - 0.5
                radius = int(np.clip(np.ceil(6 * max(factors)), 9, 22))
                if diagnostics is not None:
                    diagnostics["path"] = "slab_nested"
                if colour_frame and extra:
                    if back:
                        # If one side follows a holder rail, start again at
                        # preview scale and validate the lines on native pixels.
                        spans = np.linalg.norm(np.roll(inside, -1, axis=0) - inside, axis=1)
                        if abs(spans[1] - spans[3]) > .055 * max(spans[1], spans[3]) or _faint_back(small, inside):
                            seed = _align_slab_frame(small, inside, True, wide=True)
                            if seed is not inside:
                                native = (seed + .5) * factors - .5
                    aligned = _align_slab_frame(image, native, back)
                    if aligned is native and not back:
                        aligned = _align_slab_frame(image, native, back, neutral=True)
                    if aligned is not native:
                        return aligned
                if colour_frame:
                    fitted = _colour_outline(image, native, back)
                    if fitted is not native:
                        return fitted
                return _refine_native_outline(image, native, radius, back=back, tight=True)
        candidates.extend(_find_candidates(edges, score_image))
        tight_candidates.extend(_find_candidates(edges, lab, min_area=0.85, max_area=0.98, tight=True))

    # Evaluate near-full-frame contours before GrabCut, whose background margin
    # would cut into a tightly framed card. No padding enters the analysis.
    if tight_candidates:
        _, coarse = max(tight_candidates, key=lambda item: item[0])
        best = (coarse + 0.5) * factors - 0.5
        radius = int(np.clip(np.ceil(4 * max(factors)), 6, 24))
        best = _refine_native_outline(image, best, radius=radius, tight=True)
        # A large closed contour can also be formed by background texture.
        # Do not replace the ordinary detector without strong native evidence.
        if cv2.contourArea(best) >= 0.85 * w * h and _strong_outline(image, best):
            if diagnostics is not None:
                diagnostics["path"] = "tight_framing"
            return best

    canny_best = canny_refined = None

    if adaptive and candidates:
        _, canny_best = max(candidates, key=lambda item: item[0])

        canny_refined = refine(canny_best)

        if _strong_outline(image, canny_refined):

            if diagnostics is not None:
                diagnostics["path"] = "canny_only"

            return canny_refined

    try:
        candidates.extend(
            _find_candidates(
                _foreground_mask(small),
                score_image,
            )
        )

    except cv2.error:
        pass

    if not candidates:
        raise CardOutlineNotFoundError(
            "No plausible card outline found. Retake the photo with all four edges visible "
            "and some background around the card."
        )

    if diagnostics is not None:
        diagnostics["path"] = "full_search"

    _, best = max(candidates, key=lambda item: item[0])

    if (canny_best is not None and np.array_equal(best, canny_best)):
        return canny_refined

    return refine(best)

# Require stronger evidence than the usual diagnostic thresholds
def _strong_outline(image: np.ndarray, points: np.ndarray) -> bool:
    try:
        matrix = _card_homography(image, points)
        quality = assess_edge_quality(image, matrix)
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        return False

    return all(
        side["status"] == "supported"
        and side["coverage"] >= 0.95
        and side["median_contrast_lab"] >= 20.0
        and side["max_fitted_offset_px"] <= 1.5
        and side["median_fit_residual_px"] <= 1.0
        for side in quality["sides"].values()
    )

# Recover a strongly supported dark-blue outer edge on a lighter background
def refine_back_edge(image: np.ndarray, points: np.ndarray, side: int,) -> np.ndarray:
    a, b = points[side], points[(side + 1) % 4]
    edge = b - a
    length = float(np.linalg.norm(edge))

    inward = np.array([-edge[1], edge[0]], dtype=np.float32) / length

    short_side = min(
        np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1,)
    )

    radius = int(
        np.clip(np.ceil(0.10 * short_side), 20, 80)
    )

    t = np.linspace(0.12, 0.88, 100, dtype=np.float32)
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)

    base = a + t[:, None] * edge
    grid = (base[:, None, :] + offsets[None, :, None] * inward)

    h, w = image.shape[:2]

    inside = (
        (grid >= 0) & (grid <= [w - 1, h - 1])
    ).all(axis=(1, 2))

    rgb = cv2.remap(
        image,
        grid[..., 0],
        grid[..., 1],
        cv2.INTER_LINEAR,
    )

    lab = cv2.cvtColor(
        rgb.astype(np.float32) / 255,
        cv2.COLOR_RGB2LAB,
    )

    light = cv2.GaussianBlur(
        lab[..., 0], (0, 1), sigmaX=1.0
    )

    # Detect a transition from a light background to a dark card
    contrast = light[:, :-8] - light[:, 8:]
    peaks = np.argmax(contrast[:, 2:-8], axis=1) + 2

    rows = np.arange(len(t))
    positions = offsets[peaks + 4]
    strength = contrast[rows, peaks]

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    inner = hsv[rows, peaks + 12]

    good = (
        inside
        & (strength >= 18)
        & (inner[:, 0] >= 90)
        & (inner[:, 0] <= 150)
        & (inner[:, 1] >= 25)
        & (inner[:, 2] >= 20)
    )

    if good.mean() < 0.70:
        return points

    x, y = t[good] * length, positions[good]

    i, j = np.triu_indices(len(x), k=1)

    keep = x[j] - x[i] >= 0.30 * length
    i, j = i[keep], j[keep]

    if not len(i):
        return points

    slopes = (y[j] - y[i]) / (x[j] - x[i])
    intercepts = y[i] - slopes * x[i]

    errors = np.abs(
        y[None, :]
        - (
            intercepts[:, None]
            + slopes[:, None] * x
        )
    )

    best = np.argmax((errors <= 3).sum(axis=1))
    inliers = errors[best] <= 3

    supported = np.zeros(len(t), dtype=bool)
    supported[np.flatnonzero(good)[inliers]] = True

    if supported.mean() < 0.70 or any(
        part.mean() < 0.5
        for part in np.array_split(supported, 3)
    ):
        return points

    # Refine the selected line using Huber loss.
    vx, vy, px, py = cv2.fitLine(
        np.column_stack(
            (x[inliers], y[inliers])
        ).astype(np.float32),
        cv2.DIST_HUBER,
        0,
        0.01,
        0.01,
    ).ravel()

    if abs(vx) < 1e-6:
        return points

    ends = py + (np.array([0.0, length]) - px) * vy / vx

    if (np.max(np.abs(ends)) > radius or np.max(np.abs(ends)) < 3):
        return points

    # Intersect the new line with unchanged adjacent sides
    q = a + ends[0] * inward
    direction = b + ends[1] * inward - q

    result = points.copy()

    for index, neighbor in (
        (side, (side - 1) % 4),
        ((side + 1) % 4, (side + 2) % 4),
    ):
        start = points[index]
        v = points[neighbor] - start

        try:
            k = np.linalg.solve(
                np.column_stack((direction, -v)),
                start - q,
            )[0]

        except np.linalg.LinAlgError:
            return points

        result[index] = q + k * direction

    if (
        not np.isfinite(result).all()
        or not cv2.isContourConvex(result)
        or cv2.contourArea(result, oriented=True) <= 0
        or ((result < 0) | (result >= [w, h])).any()
        or np.max(
            np.linalg.norm(result - points, axis=1)
        ) > 1.5 * radius
    ):
        return points

    return result
