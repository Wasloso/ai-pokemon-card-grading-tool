import cv2
import numpy as np

from card_grader.vision.centering import measure_centering
from card_grader.vision.edge_quality import assess_edge_quality
from card_grader.vision.geometry import rectify_card, refine_back_edge

SIDE_NAMES = ("top", "right", "bottom", "left")

def refine_with_inner_edge(image: np.ndarray, corners: np.ndarray, matrix: np.ndarray, side: int, inner: dict) -> np.ndarray:
    if inner.get("status") != "measured" or inner["coverage"] < 0.75:
        return corners
    if inner["median_fit_residual_px"] > 1.5:
        return corners

    target = np.array(
        [[0, 0], [629, 0], [629, 879], [0, 879]], dtype=np.float32
    )

    a, b = target[side], target[(side + 1) % 4]
    edge = b - a
    length = float(np.linalg.norm(edge))
    inward = np.array([-edge[1], edge[0]]) / length
    distance = float((target[(side + 2) % 4] - a) @ inward)

    line = np.asarray(inner["line"], dtype=np.float32)
    if line.shape != (2, 2) or not np.isfinite(line).all():
        return corners

    d0, d1 = (line - a) @ inward
    middle = float((d0 + d1) / 2)
    slope = float((d1 - d0) / length)

    if not 10 <= middle <= 55 or abs(d1 - d0) > 12:
        return corners

    t = np.linspace(0.12, 0.88, 100, dtype=np.float32)
    s = t * length
    shifts = np.arange(-24, 17, dtype=np.float32)
    proposed = shifts[None, :] + (
        (distance - shifts[None, :]) / (distance - middle) * slope * (s[:, None] - length / 2)
    )

    offsets = np.arange(-40, 41, dtype=np.float32)
    grid = (a + t[:, None, None] * edge + offsets[None, :, None] * inward)
    source = cv2.perspectiveTransform(
        grid.reshape(-1, 1, 2), np.linalg.inv(matrix)
    ).reshape(grid.shape)

    h, w = image.shape[:2]
    inside = ((source >= 0) & (source <= [w - 1, h - 1])).all(axis=2)
    rgb = cv2.remap(image, source[..., 0], source[..., 1], cv2.INTER_LINEAR)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    light = cv2.GaussianBlur(lab[..., 0], (0, 1), sigmaX=0.8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    contrast = np.zeros(light.shape, dtype=np.float32)
    contrast[:, 3:-3] = light[:, :-6] - light[:, 6:]
    rows = np.arange(len(t))[:, None]
    indices = np.rint(proposed - offsets[0]).astype(int)
    valid = (indices >= 3) & (indices < len(offsets) - 6)
    indices = np.clip(indices, 3, len(offsets) - 7)
    colors = hsv[rows, indices + 6]
    strength = contrast[rows, indices]
    inner_distance = middle + slope * (s - length / 2)
    good = (
        valid & inside[rows, indices - 3] & inside[rows, indices + 6]
        & (proposed + 8 < inner_distance[:, None])
        & (strength >= 18)
        & (colors[..., 0] >= 90) & (colors[..., 0] <= 150)
        & (colors[..., 1] >= 25) & (colors[..., 2] >= 20)
    )
    coverage = good.mean(axis=0)
    score = np.median(np.where(good, strength, 0), axis=0)
    eligible = coverage >= 0.80
    for part in np.array_split(good, 3, axis=0):
        eligible &= part.mean(axis=0) >= 0.65
    if not eligible.any():
        return corners
    best = int(np.argmax(np.where(eligible, score, -np.inf)))

    if np.any(eligible & (score >= 0.85 * score[best])
              & (np.abs(shifts - shifts[best]) >= 5)):
        return corners

    nearby = indices[:, best, None] + np.arange(-2, 3)
    nearby = np.clip(nearby, 3, len(offsets) - 7)
    row = np.arange(len(t))
    peaks = nearby[row, np.argmax(contrast[rows, nearby], axis=1)]
    peak_colors = hsv[row, peaks + 6]
    mask = (
        good[:, best] & (contrast[row, peaks] >= 18)
        & inside[row, peaks - 3] & inside[row, peaks + 6]
        & (offsets[peaks] + 8 < inner_distance)
        & (peak_colors[:, 0] >= 90) & (peak_colors[:, 0] <= 150)
        & (peak_colors[:, 1] >= 25) & (peak_colors[:, 2] >= 20)
    )
    if mask.mean() < 0.75 or any(
        part.mean() < 0.60 for part in np.array_split(mask, 3)
    ):
        return corners
    samples = np.column_stack((s[mask], offsets[peaks[mask]]))
    vx, vy, x, y = cv2.fitLine(
        samples.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01
    ).ravel()
    if abs(vx) < 1e-6:
        return corners
    fitted = y + (samples[:, 0] - x) * vy / vx
    ends = y + (np.array([0.0, length]) - x) * vy / vx
    prior_ends = shifts[best] + (
        (distance - shifts[best]) / (distance - middle)
        * slope * np.array([-length / 2, length / 2])
    )
    if (np.median(np.abs(samples[:, 1] - fitted)) > 1.5
            or np.max(np.abs(ends - prior_ends)) > 3
            or np.max(np.abs(ends)) > 32
            or np.max(np.abs(ends)) < 2):
        return corners

    normalized = np.array([a + ends[0] * inward, b + ends[1] * inward],
                          dtype=np.float32)
    mapped = cv2.perspectiveTransform(
        normalized.reshape(-1, 1, 2), np.linalg.inv(matrix)
    ).reshape(2, 2)
    result = corners.copy()
    result[[side, (side + 1) % 4]] = mapped
    if (not np.isfinite(result).all() or not cv2.isContourConvex(result)
            or cv2.contourArea(result, oriented=True) <= 0
            or ((result < 0) | (result >= [w, h])).any()):
        return corners
    return result

def recover_back_outline(
    image: np.ndarray,
    corners: np.ndarray,
    rectified: np.ndarray,
    matrix: np.ndarray,
    quality: dict,
    *,
    use_inner_guide: bool = True,
) -> tuple:
    corrections = []
    for i, name in enumerate(SIDE_NAMES):
        reasons = quality["sides"][name]["reasons"]
        if not {"edge_offset", "inconsistent_edge"}.intersection(reasons):
            continue
        opposite = SIDE_NAMES[(i + 2) % 4]
        guided = use_inner_guide and quality["sides"][opposite]["status"] == "supported"
        methods = ("inner_guided", "back_edge") if guided else ("back_edge",)
        for method in methods:
            if method == "inner_guided":
                inner = measure_centering(rectified)["sides"][name]
                candidate = refine_with_inner_edge(image, corners, matrix, i, inner)
            else:
                candidate = refine_back_edge(image, corners, i)
            if np.array_equal(candidate, corners):
                continue
            new_rectified, new_matrix = rectify_card(image, candidate)
            new_quality = assess_edge_quality(image, new_matrix)
            if new_quality["sides"][name]["status"] != "supported":
                continue
            if any(old["status"] == "supported"
                   and new_quality["sides"][key]["status"] != "supported"
                   for key, old in quality["sides"].items()):
                continue
            corners, rectified, matrix, quality = (
                candidate, new_rectified, new_matrix, new_quality
            )
            corrections.append({"side": name, "method": method})
            break
    return corners, rectified, matrix, quality, corrections
