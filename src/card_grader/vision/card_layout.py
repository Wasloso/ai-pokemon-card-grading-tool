import cv2
import numpy as np

from card_grader.vision.border_measurement import SIDE_NAMES

LAYOUT_RULES = {
    "blue": (0.50, 2),
    "yellow": (0.65, 3),
    "silver": (0.65, 3),
}

def border_mask(rgb: np.ndarray, layout: str) -> np.ndarray:
    return _border_mask_hsv(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), layout)

# Reuse an already converted HSV image.
def _border_mask_hsv(hsv: np.ndarray, layout: str) -> np.ndarray:
    h, s, v = cv2.split(hsv)

    if layout == "blue":
        return ((h >= 90) & (h <= 150) & (s >= 25) & (v >= 20))

    if layout == "yellow":
        return ((h >= 12) & (h <= 40) & (s >= 115) & (v >= 100))

    if layout == "silver":
        return (s <= 110) & (v >= 100)

    raise ValueError(f"Unknown border layout: {layout}")

def classify_layout(image: np.ndarray, side: str | None) -> dict:
    if image.shape != (880, 630, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a 630 x 880 RGB uint8 rectified card")
    if side not in (None, "front", "back"):
        raise ValueError("Expected front, back or None")

    result = {
        "method": "border_colour_v1",
        "declared_side": side,
        "status": "not_requested",
        "candidate": None,
        "reason": "side_not_declared",
        "evidence": {}
    }

    if side is None:
        return result

    strips = (
        image[4:13, 114:516],
        image[158:722, -13:-4],
        image[-13:-4, 114:516],
        image[158:722, 4:13]
    )
    
    layouts = (("blue",) if side == "back" else ("yellow", "silver"))
    hsv_strips = [cv2.cvtColor(strip, cv2.COLOR_RGB2HSV) for strip in strips]

    supported = []

    for layout in layouts:
        threshold, required = LAYOUT_RULES[layout]

        fractions = [
            float(_border_mask_hsv(hsv, layout).mean())
            for hsv in hsv_strips
        ]

        matching = sum(fraction >= threshold for fraction in fractions)
        result["evidence"][layout] = {
            "fractions": dict(zip(SIDE_NAMES, fractions, strict=True)),
            "min_fraction": threshold,
            "matching_sides": matching,
            "required_sides": required,
        }
        
        if matching >= required:
            supported.append(layout)

    if len(supported) == 1:
        result.update(status="candidate", candidate=supported[0], reason=None)
    elif supported:
        result.update(status="ambiguous", reason="multiple_border_candidates")
    else:
        result.update(status="unrecognized", reason="insufficient_border_evidence")
    return result
