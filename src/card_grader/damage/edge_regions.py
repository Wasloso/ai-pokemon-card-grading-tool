import math

import numpy as np

from card_grader.vision.card_boundary import fit_edge_boundary
from card_grader.damage.damage_regions import DamageRegion
from card_grader.vision.regions import CornerRegion

EDGE_NAMES = ("top", "right", "bottom", "left")
_EPS = 1e-8

# Project a canonical rectangle and clip its native bounding box
def _project_bounds(inverse, box, image_shape):
    x1, y1, x2, y2 = box
    points = np.array(
        [[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]],
        dtype=np.float64,
    )
    mapped = points @ inverse.T
    z = mapped[:, 2]
    if not np.isfinite(mapped).all() or not (np.all(z > 0) or np.all(z < 0)):
        raise ValueError("Invalid edge projection: projective horizon")
    xy = mapped[:, :2] / z[:, None]
    if not np.isfinite(xy).all():
        raise ValueError("Invalid edge projection")

    left, top = map(math.floor, xy.min(axis=0))
    right, bottom = (math.ceil(value) + 1 for value in xy.max(axis=0))
    h, w = image_shape[:2]
    clipped = left < 0 or top < 0 or right > w or bottom > h
    bounds = (max(0, left), max(0, top), min(w, right), min(h, bottom))
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        raise ValueError("Edge region outside image")
    return bounds, clipped


def _edge_mask(crop, matrix, name, width, height, size, margin,
               edge_band, reference_depth, uncertainty, fit=None):
    left, top, right, bottom = crop.bounds
    y, x = np.ogrid[top:bottom, left:right]
    denominator = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
    valid = np.abs(denominator) > 1e-12
    safe = np.where(valid, denominator, 1.0)
    u = (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]) / safe
    v = (matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]) / safe

    if name == "top":
        s, d, length = u, v, width - 1
    elif name == "right":
        s, d, length = v, width - 1 - u, height - 1
    elif name == "bottom":
        s, d, length = u, height - 1 - v, width - 1
    else:
        s, d, length = v, u, height - 1

    # Corner masks include the endpoints, straight edges exclude them
    roi = (
        valid & np.isfinite(u) & np.isfinite(v)
        & (s > size + _EPS) & (s < length - size - _EPS)
        & (d >= -margin - _EPS) & (d <= reference_depth + _EPS)
    )
    offset = fit.offset if fit is not None else 0.
    # Keep nominal region partition, shift only the signed boundary distance
    d = d - offset
    card = roi & (d >= -_EPS)
    analysis = card & (d <= edge_band + _EPS)
    reference = card & (d > edge_band + _EPS) & (d <= reference_depth + _EPS)
    boundary = roi & (np.abs(d) <= uncertainty + _EPS)

    return DamageRegion(crop, roi, card, analysis, reference, boundary, {
        "status": "fitted" if fit is not None else "nominal_fallback",
        "offset": float(offset), "coverage": fit.coverage if fit is not None else 0.,
    })


def extract_edge_regions(image: np.ndarray, matrix: np.ndarray, width: int = 630, height: int = 880, size: int = 100,
                         margin: int = 12, *, edge_band: float = 12.0, reference_depth: float = 20.0, uncertainty: float = 4.0,
) -> dict[str, DamageRegion]:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
        raise ValueError("Expected a non-empty RGB uint8 image")
    if not np.isfinite([width, height, size, margin, edge_band, reference_depth, uncertainty]).all():
        raise ValueError("Non-finite edge region parameters")
    if not (
        1 <= size and 2 * size < min(width, height) - 1
        and 0 < uncertainty <= min(edge_band, margin)
        and edge_band < reference_depth < size
    ):
        raise ValueError("Invalid edge region parameters")

    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Invalid homography")
    scale = np.max(np.abs(matrix))
    if scale == 0:
        raise ValueError("Invalid homography")
    matrix = matrix / scale
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Invalid homography") from exc

    w, h = width - 1, height - 1
    boxes = {
        "top": (size, -margin, w - size, reference_depth),
        "right": (w - reference_depth, size, w + margin, h - size),
        "bottom": (size, h - reference_depth, w - size, h + margin),
        "left": (-margin, size, reference_depth, h - size),
    }
    regions = {}
    for name in EDGE_NAMES:
        bounds, clipped = _project_bounds(inverse, boxes[name], image.shape)
        left, top, right, bottom = bounds
        crop = CornerRegion(
            image=image[top:bottom, left:right].copy(),
            bounds=bounds,
            clipped=clipped,
        )
        regions[name] = _edge_mask(
            crop, matrix, name, width, height, size, margin,
            edge_band, reference_depth, uncertainty,
            fit_edge_boundary(image, matrix, name, width, height, size),
        )
    return regions
