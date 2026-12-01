import cv2
import numpy as np

from dataclasses import replace
from card_grader.border_measurement import BorderProfile, measure_borders

BACK_PROFILE = BorderProfile(
    min_margin=10,
    max_margin=55,
    min_contrast=4.0,
    min_coverage=0.65,
)

YELLOW_FRONT_PROFILE = BorderProfile(
    max_margin=45,
    min_contrast=5.0,
)

SILVER_FRONT_PROFILE = BorderProfile(
    max_margin=40,
    min_contrast=3.0,
    min_coverage=0.60,
    min_coherence=0.40,
)

def _blue_fraction(rgb: np.ndarray) -> float:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blue = (
        (hsv[..., 0] >= 90) & (hsv[..., 0] <= 150)
        & (hsv[..., 1] >= 25) & (hsv[..., 2] >= 20)
    )

    return float(blue.mean())


def _front_border_mask(rgb: np.ndarray, layout: str) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)

    if layout == "yellow":
        return ((h >= 12) & (h <= 40) & (s >= 115) & (v >= 100))

    return (s <= 110) & (v >= 100)

def _front_layout(image: np.ndarray) -> str | None:
    strips = (
        image[4:13, 114:516],
        image[158:722, -13:-4],
        image[-13:-4, 114:516],
        image[158:722, 4:13],
    )

    supported = [
        layout
        for layout in ("yellow", "silver")
        if sum(
            float(_front_border_mask(strip, layout).mean()) >= 0.65
            for strip in strips
        ) >= 3
    ]

    return supported[0] if len(supported) == 1 else None


def _front_candidate_check(rgb: np.ndarray, peaks: np.ndarray, layout: str) -> np.ndarray:
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)

    valid = ((peaks >= 5) & (peaks + 5 < rgb.shape[1]))
    peaks = np.clip(peaks, 5, rgb.shape[1] - 6)
    rows = np.arange(len(peaks))[:, None]

    reference = np.median(lab[:, 1:6], axis=1)

    before = np.median(
        lab[rows, peaks[:, None] + np.arange(-5, -2)],
        axis=1,
    )

    after = np.median(
        lab[rows, peaks[:, None] + np.arange(3, 6)],
        axis=1,
    )

    before_error = np.linalg.norm(
        before[:, 1:] - reference[:, 1:],
        axis=1,
    )

    after_error = np.linalg.norm(
        after[:, 1:] - reference[:, 1:],
        axis=1,
    )

    if layout == "yellow":
        mask = _front_border_mask(rgb, layout)

        yellow_before = mask[rows, peaks[:, None] + np.arange(-5, -2)]

        return (
            valid
            & (yellow_before.mean(axis=1) >= 2 / 3)
            & (before_error <= 22)
            & (after_error >= before_error + 3)
        )

    return (valid & (before_error <= 18) & (after_error >= before_error - 4))

# Estimate centering for conventional yellow/silver-bordered fronts
def measure_front_centering(image: np.ndarray, *, recover_weak: bool = True) -> dict:
    if image.shape != (880, 630, 3) or image.dtype != np.uint8:
        raise ValueError(
            "Expected a 630 x 880 RGB uint8 rectified card"
        )

    layout = _front_layout(image)

    if layout is None:
        return {
            "status": "unsupported_layout",
            "layout": None,
            "horizontal": None,
            "vertical": None,
            "sides": {},
        }

    profile = (
        YELLOW_FRONT_PROFILE
        if layout == "yellow"
        else SILVER_FRONT_PROFILE
    )

    weak_enabled = layout == "silver" and recover_weak

    if weak_enabled:
        profile = replace(
            profile,
            recover_weak_edges=True,
        )

    version = "v2" if weak_enabled else "v1"

    result = measure_borders(
        image,
        profile=profile,
        method=f"{layout}_front_profiles_{version}",
        candidate_check=lambda rgb, peaks: _front_candidate_check(
            rgb, peaks, layout
        ),
    )

    result["layout"] = layout

    if any(
        side.get("measurement_source") == "weak_edge_recovery"
        for side in result["sides"].values()
    ):
        result["provisional"] = True

    return result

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
