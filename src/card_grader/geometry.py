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
