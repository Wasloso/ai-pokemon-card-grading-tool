from dataclasses import dataclass

import cv2
import numpy as np

@dataclass(frozen=True)
class CornerRegion:
    image: np.ndarray
    bounds: tuple[int, int, int, int]
    clipped: bool

# Extract native-resolution corner crops using inverse homography
def extract_corner_regions(
    image: np.ndarray,
    matrix: np.ndarray,
    width: int = 630,
    height: int = 880,
    size: int = 100,
    margin: int = 12
) -> dict[str, CornerRegion]:
    if not 1 <= size <= min(width, height) // 2 or margin < 0:
        raise ValueError("Invalid region dimensions")

    matrix = np.asarray(matrix, dtype=np.float64)

    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Invalid homography")

    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Invalid homography") from exc

    h, w = image.shape[:2]

    boxes = {
        "top_left": (
            -margin, -margin, size, size
        ),
        "top_right": (
            width - 1 - size,
            -margin,
            width - 1 + margin,
            size,
        ),
        "bottom_right": (
            width - 1 - size,
            height - 1 - size,
            width - 1 + margin,
            height - 1 + margin,
        ),
        "bottom_left": (
            -margin,
            height - 1 - size,
            size,
            height - 1 + margin,
        ),
    }

    regions = {}

    for name, (x1, y1, x2, y2) in boxes.items():
        points = np.array(
            [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]],
            dtype=np.float64
        )

        mapped = cv2.perspectiveTransform(points, inverse)[0]

        if not np.isfinite(mapped).all():
            raise ValueError("Invalid corner projection")

        left, top = np.floor(mapped.min(axis=0)).astype(int)
        right, bottom = np.ceil(mapped.max(axis=0)).astype(int) + 1

        clipped = bool(left < 0 or top < 0 or right > w or bottom > h)

        left, top = max(0, int(left)), max(0, int(top))
        right, bottom = min(w, int(right)), min(h, int(bottom))

        if left >= right or top >= bottom:
            raise ValueError(f"Corner region outside image: {name}")

        regions[name] = CornerRegion(
            image=image[top:bottom, left:right].copy(),
            bounds=(left, top, right, bottom),
            clipped=clipped
        )

    return regions
