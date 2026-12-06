from dataclasses import dataclass

import numpy as np

from card_grader.regions import CornerRegion, extract_corner_regions

@dataclass(frozen=True)
class DamageRegion:
    crop: CornerRegion
    roi_mask: np.ndarray
    card_mask: np.ndarray
    analysis_mask: np.ndarray
    reference_mask: np.ndarray
    boundary_mask: np.ndarray

def _corner_mask(crop: CornerRegion, matrix: np.ndarray, name: str, width: int, height: int,
                 size: int, margin: int, radius: float, edge_band: float, reference_depth: float,
                 uncertainty: float) -> DamageRegion:
    left, top, right, bottom = crop.bounds
    y, x = np.ogrid[top:bottom, left:right]
    denominator = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
    valid = np.abs(denominator) > 1e-12
    safe = np.where(valid, denominator, 1.0)
    u = (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]) / safe
    v = (matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) / safe

    if name.endswith("right"):
        u = width - 1 - u
    if name.startswith("bottom"):
        v = height - 1 - v

    eps = 1e-8
    roi = (
        valid & np.isfinite(u) & np.isfinite(v)
        & (u >= -margin - eps) & (u <= size + eps)
        & (v >= -margin - eps) & (v <= size + eps)
    )

    qx, qy = radius - u, radius - v
    distance = radius - (
        np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
    )

    card = roi & (distance >= -eps)
    analysis = card & (distance <= edge_band + eps)
    reference = card & (distance > edge_band + eps) & (distance <= reference_depth + eps)
    boundary = roi & (np.abs(distance) <= uncertainty + eps)

    return DamageRegion(crop, roi, card, analysis, reference, boundary)

def extract_damage_regions(image: np.ndarray, matrix: np.ndarray, width: int = 630, height: int = 880,
                           size: int = 100, margin: int = 12, *, radius: float = 25.0, edge_band: float = 12.0,
                           reference_depth: float = 20.0, uncertainty: float = 4.0) -> dict[str, DamageRegion]:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 image")
    if not np.isfinite([radius, edge_band, reference_depth, uncertainty]).all():
        raise ValueError("Non-finite damage region parameters")
    if not (0 <= radius < size and 0 < uncertainty <= min(edge_band, margin)
            and edge_band < reference_depth < size):
        raise ValueError("Invalid damage region parameters")

    matrix = np.asarray(matrix, dtype=np.float64)

    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Invalid homography")

    scale = np.max(np.abs(matrix))

    if scale == 0:
        raise ValueError("Invalid homography")

    crops = extract_corner_regions(image, matrix, width, height, size, margin)
    matrix = matrix / scale

    # Keep the existing crop rounding and bounds exactly unchanged
    return {
        name: _corner_mask(
            crop, matrix, name, width, height, size, margin,
            radius, edge_band, reference_depth, uncertainty
        )

        for name, crop in crops.items()
    }