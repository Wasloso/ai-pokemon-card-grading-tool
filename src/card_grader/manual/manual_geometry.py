# Map manual edits on a padded rectified preview to original image pixels
import cv2
import numpy as np

CARD_WIDTH = 630
CARD_HEIGHT = 880


def _project(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    z = homogeneous[:, 2]
    if not np.isfinite(homogeneous).all() or not (
        np.all(z > 0) or np.all(z < 0)
    ):
        raise ValueError("Invalid projective mapping")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mapped = homogeneous[:, :2] / z[:, None]
    if not np.isfinite(mapped).all():
        raise ValueError("Invalid projective mapping")
    return mapped


def _quad(points) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Expected four finite corner points")
    
    contour = points.astype(np.float32)
    
    if not np.isfinite(contour).all() or not cv2.isContourConvex(contour) or (
        cv2.contourArea(contour, oriented=True) < 1
    ):
        raise ValueError("Expected an ordered convex quadrilateral")
    return points


def corners_from_preview(points: np.ndarray, report: dict, image_shape: tuple[int, ...]) -> np.ndarray:
    if not isinstance(report, dict):
        raise ValueError("Invalid geometry report")
    try:
        matrix = np.asarray(report["homography"], dtype=np.float64)
        original = _quad(report["corners"])
        padding = report["preview_padding"]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid geometry report") from exc
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Invalid report homography")
    if type(padding) is not int or padding < 0 or padding > 10000:
        raise ValueError("Invalid preview padding")
    scale = np.max(np.abs(matrix))
    if scale == 0:
        raise ValueError("Singular report homography")
    matrix = matrix / scale
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Singular report homography") from exc
    target = np.array(
        [[0, 0], [CARD_WIDTH - 1, 0], [CARD_WIDTH - 1, CARD_HEIGHT - 1],
         [0, CARD_HEIGHT - 1]], dtype=np.float64
    )
    if not np.allclose(_project(original, matrix), target, atol=0.01, rtol=0):
        raise ValueError("Report corners and homography disagree")

    height, width = image_shape[:2]
    limit = np.array([width, height])
    if ((original < 0) | (original >= limit)).any():
        raise ValueError("Report corners outside image")
    points = _quad(points)
    preview_limit = np.array([CARD_WIDTH, CARD_HEIGHT]) + 2 * padding
    if ((points < 0) | (points >= preview_limit)).any():
        raise ValueError("Corners outside preview")
    corrected = _quad(_project(points - padding, inverse)).astype(np.float32)
    if ((corrected < 0) | (corrected >= limit)).any():
        raise ValueError("Corrected corners outside image")
    return corrected
