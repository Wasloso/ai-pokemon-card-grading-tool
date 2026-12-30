import cv2
import numpy as np

from card_grader.vision.centering import measure_front_centering
from card_grader.vision.edge_quality import assess_edge_quality
from card_grader.vision.geometry import rectify_card

SIDE_NAMES = ("top", "right", "bottom", "left")
TARGET = np.array([[0, 0], [629, 0], [629, 879], [0, 879]], dtype=np.float32)

# Use a relaxed printed-edge search only as a directional prior
def _guided_candidate(
    image: np.ndarray,
    corners: np.ndarray,
    matrix: np.ndarray,
    side: int,
    layout: str,
) -> np.ndarray:
    a, b = TARGET[side], TARGET[(side + 1) % 4]
    edge = b - a
    length = float(np.linalg.norm(edge))
    inward = np.array([-edge[1], edge[0]], dtype=np.float32) / length
    distance = float((TARGET[(side + 2) % 4] - a) @ inward)
    t = np.linspace(0.18, 0.82, 100, dtype=np.float32)
    offsets = np.arange(-48, 73, dtype=np.float32)
    grid = a + t[:, None, None] * edge + offsets[None, :, None] * inward
    inverse = np.linalg.inv(matrix)
    source = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), inverse).reshape(grid.shape)
    h, w = image.shape[:2]

    if not ((source >= 0) & (source <= [w - 1, h - 1])).all():
        return corners

    rgb = cv2.remap(image, source[..., 0], source[..., 1], cv2.INTER_LINEAR)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lab = cv2.GaussianBlur(lab, (0, 1), sigmaX=1.0)
    delta = np.zeros_like(lab)
    delta[:, 3:-3] = lab[:, 6:] - lab[:, :-6]
    strength = np.linalg.norm(delta, axis=2)
    rows = np.arange(len(t))[:, None]

    mids, skews = np.meshgrid(np.arange(8, 51), np.arange(-36, 37, 2))
    mids, skews = mids.ravel(), skews.ravel()
    indices = np.rint(mids + (t[:, None] - 0.5) * skews - offsets[0]).astype(int)
    vectors = delta[rows, indices]
    magnitude = strength[rows, indices]
    coherence = np.linalg.norm(vectors.mean(axis=0), axis=1) / (magnitude.mean(axis=0) + 1e-6)

    good = magnitude >= 6
    eligible = (good.mean(axis=0) >= 0.80) & (coherence >= 0.55)

    for part in np.array_split(good, 3, axis=0):
        eligible &= part.mean(axis=0) >= 0.65

    score = np.median(magnitude, axis=0) * coherence

    if not eligible.any():
        return corners

    best = int(np.argmax(np.where(eligible, score, -np.inf)))

    if np.any(eligible & (score >= 0.85 * score[best]) & (np.abs(mids - mids[best]) >= 6)):
        return corners

    middle, skew = float(mids[best]), float(skews[best])
    inner = middle + (t - 0.5) * skew

    shifts = np.arange(-24, 17, dtype=np.float32)
    predicted = shifts + (distance - shifts) / (distance - middle) * skew * (t[:, None] - 0.5)
    indices = np.rint(predicted - offsets[0]).astype(int)
    magnitude = strength[rows, indices]
    widths = inner[:, None] - predicted

    inside_rgb = rgb[rows, indices + 5]
    hsv = cv2.cvtColor(inside_rgb, cv2.COLOR_RGB2HSV)
    hue, sat, value = cv2.split(hsv)
    
    if layout == "yellow":
        border = (hue >= 12) & (hue <= 40) & (sat >= 100) & (value >= 80)
    else:
        border = (sat <= 120) & (value >= 65)
    
    good = (magnitude >= 3) & border & (widths >= 9) & (widths <= 48)
    eligible = good.mean(axis=0) >= 0.75
    
    for part in np.array_split(good, 3, axis=0):
        eligible &= part.mean(axis=0) >= 0.60
    
    score = np.median(magnitude, axis=0)
    eligible &= score >= 4.5
    old_score = np.median(strength[:, int(-offsets[0])])
    eligible &= score >= 1.20 * old_score
    
    if not eligible.any():
        return corners
    
    best = int(np.argmax(np.where(eligible, score, -np.inf)))
    
    if np.any(eligible & (score >= 0.85 * score[best]) & (np.abs(shifts - shifts[best]) >= 5)):
        return corners

    nearby = indices[:, best, None] + np.arange(-2, 3)
    row = np.arange(len(t))
    peaks = nearby[row, np.argmax(strength[rows, nearby], axis=1)]
    mask = good[:, best]
    samples = np.column_stack((t[mask] * length, offsets[peaks[mask]]))
    vx, vy, x, y = cv2.fitLine(samples.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    
    if abs(vx) < 1e-6:
        return corners
    
    fitted = y + (samples[:, 0] - x) * vy / vx
    ends = y + (np.array([0.0, length]) - x) * vy / vx
    prior = shifts[best] + (distance - shifts[best]) / (distance - middle) * skew * np.array([-0.5, 0.5])
    
    if (np.median(np.abs(samples[:, 1] - fitted)) > 1.5
            or np.max(np.abs(ends - prior)) > 4
            or np.max(np.abs(ends)) > 32
            or np.max(np.abs(ends)) < 2):
        return corners
    
    normalized = np.array([a + ends[0] * inward, b + ends[1] * inward], dtype=np.float32)
    mapped = cv2.perspectiveTransform(normalized.reshape(-1, 1, 2), inverse).reshape(2, 2)
    candidate = corners.copy()
    candidate[[side, (side + 1) % 4]] = mapped
    
    if (not np.isfinite(candidate).all() or not cv2.isContourConvex(candidate)
            or cv2.contourArea(candidate, oriented=True) <= 0
            or ((candidate < 0) | (candidate >= [w, h])).any()):
        return corners
    return candidate

# Recover a single uncertain edge, preserving other supported sides
def recover_front_outline(
    image: np.ndarray,
    corners: np.ndarray,
    rectified: np.ndarray,
    matrix: np.ndarray,
    quality: dict,
) -> tuple:
    uncertain = [name for name in SIDE_NAMES if quality["sides"][name]["status"] != "supported"]
    
    if len(uncertain) != 1:
        return corners, rectified, matrix, quality, []
    
    name = uncertain[0]
    old = quality["sides"][name]
    
    if not {"edge_offset", "inconsistent_edge"}.intersection(old["reasons"]):
        return corners, rectified, matrix, quality, []
    
    before = measure_front_centering(rectified, recover_weak=False)
    layout = before.get("layout")
    
    if layout not in {"yellow", "silver"}:
        return corners, rectified, matrix, quality, []
    
    candidate = _guided_candidate(image, corners, matrix, SIDE_NAMES.index(name), layout)
    
    if np.array_equal(candidate, corners):
        return corners, rectified, matrix, quality, []
    
    new_rectified, new_matrix = rectify_card(image, candidate)
    new_quality = assess_edge_quality(image, new_matrix)
    new = new_quality["sides"][name]
    
    if any(new_quality["sides"][key]["status"] != "supported" for key in SIDE_NAMES if key != name):
        return corners, rectified, matrix, quality, []
    after = measure_front_centering(new_rectified, recover_weak=False)
    
    if after.get("layout") != layout or after["sides"][name]["status"] != "measured":
        return corners, rectified, matrix, quality, []
    
    if any(side["status"] == "measured" and after["sides"][key]["status"] != "measured" for key, side in before["sides"].items()):
        return corners, rectified, matrix, quality, []
    
    if new["status"] != "supported":
        old_offset, new_offset = old["max_fitted_offset_px"], new["max_fitted_offset_px"]
        if (after["status"] != "measured" or before["status"] == "measured"
                or old_offset is None or new_offset is None
                or new_offset > min(4.5, 0.6 * old_offset)
                or new["coverage"] < old["coverage"] - 0.05
                or set(new["reasons"]) - set(old["reasons"])):
            return corners, rectified, matrix, quality, []
    
    return candidate, new_rectified, new_matrix, new_quality, [
        {"side": name, "method": "front_inner_guided"}
    ]
