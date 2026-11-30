import cv2
import numpy as np

from card_grader.border_measurement import BorderProfile, measure_borders

BACK_PROFILE = BorderProfile(
    min_margin=10,
    max_margin=55,
    min_contrast=4.0,
    min_coverage=0.65,
)

def _blue_fraction(rgb: np.ndarray) -> float:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blue = (
        (hsv[..., 0] >= 90) & (hsv[..., 0] <= 150)
        & (hsv[..., 1] >= 25) & (hsv[..., 2] >= 20)
    )

    return float(blue.mean())


# Validate the layout of a standard card back
def _back_layout_supported(image: np.ndarray) -> bool:
    strips = (
        image[4:13, 114:516],
        image[158:722, -13:-4],
        image[-13:-4, 114:516],
        image[158:722, 4:13],
    )

    return sum(
        _blue_fraction(strip) >= 0.5
        for strip in strips
    ) >= 2

# Validate the border colour of an individual side
def _back_side_supported(rgb: np.ndarray) -> bool:
    return _blue_fraction(rgb[:, 1:10]) >= 0.20

# Estimate centering for a declared standard blue-bordered card back
def measure_centering(image: np.ndarray) -> dict:
    return measure_borders(
        image,
        profile=BACK_PROFILE,
        method="blue_back_profiles_v2",
        layout_check=_back_layout_supported,
        side_check=_back_side_supported,
        rejection_reason="blue_border_not_supported",
    )

def draw_centering(image: np.ndarray, result: dict, *, padding: int = 0) -> np.ndarray:
    overlay = image.copy()
    height, width = overlay.shape[:2]

    if padding < 0 or 2 * padding >= min(height, width):
        raise ValueError("Invalid preview padding")

    cv2.rectangle(overlay, (padding, padding),
        (width - 1 - padding, height - 1 - padding),
        (255, 165, 0), 1)

    for side in result.get("sides", {}).values():
        if side["status"] == "measured":

            a, b = np.rint(np.asarray(side["line"]) + padding).astype(int)

            cv2.line(overlay, tuple(a), tuple(b), (0, 255, 0), 2)

    return overlay
