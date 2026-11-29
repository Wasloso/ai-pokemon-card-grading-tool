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

# Detect a plausible single-card outline in an RGB photograph
def detect_card_corners(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 image")

    h, w = image.shape[:2]

    if min(h, w) < 20:
        raise ValueError("Image is too small")

    scale = min(1.0, 1200 / max(h, w))
    sw = max(1, round(w * scale))
    sh = max(1, round(h * scale))

    small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour)

        if not 0.05 * sw * sh <= area <= 0.95 * sw * sh:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        points = approx.reshape(4, 2).astype(np.float32)

        if ((points < 2) | (points >= [sw - 2, sh - 2])).any():
            continue

        points = order_corners(points)
        lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
        ratio = (lengths[0] + lengths[2]) / (lengths[1] + lengths[3])

        if not 0.45 <= ratio <= 0.95:
            continue

        points *= np.array([w / sw, h / sh], dtype=np.float32)

        return points

    raise ValueError("No plausible card outline found") 