from dataclasses import dataclass
import math

import cv2
import numpy as np

from card_grader.damage_regions import DamageRegion

@dataclass(frozen=True)
class WhiteningProfile:
    layout: str
    method: str
    hue_range: tuple[int, int] | None
    reference_min_saturation: int
    reference_max_saturation: int
    reference_min_value: int
    min_lightness_increase: float
    min_saturation_drop: float | None
    max_candidate_saturation: int
    always_provisional: bool = False


WHITENING_PROFILES = {
    "blue": WhiteningProfile(
        "blue", "blue_back_whitening_v1", (90, 150),
        45, 255, 20, 14.0, 35.0, 115,
    ),
    "yellow": WhiteningProfile(
        "yellow", "yellow_front_whitening_v1", (12, 40),
        115, 255, 100, 5.0, 55.0, 115,
    ),
    "silver": WhiteningProfile(
        "silver", "silver_front_whitening_v1", None,
        0, 110, 100, 18.0, None, 65, always_provisional=True,
    ),
}


def _reference_mask(hsv: np.ndarray, profile: WhiteningProfile) -> np.ndarray:
    hue, saturation, value = cv2.split(hsv)
    mask = (
        (saturation >= profile.reference_min_saturation)
        & (saturation <= profile.reference_max_saturation)
        & (value >= profile.reference_min_value)
    )
    if profile.hue_range is not None:
        lower, upper = profile.hue_range
        mask &= (hue >= lower) & (hue <= upper)
    return mask


def is_near_grayscale(image: np.ndarray) -> bool:
    return bool(np.mean(np.ptp(image, axis=2) <= 2) >= 0.98)


@dataclass(frozen=True)
class WhiteningResult:
    mask: np.ndarray
    metrics: dict


def _mad(values: np.ndarray) -> float:
    return float(np.median(np.abs(values - np.median(values))))


def detect_corner_whitening(
    region: DamageRegion, *, layout: str = "blue", min_component_area: int | None = None
) -> WhiteningResult:
    if min_component_area is not None and min_component_area < 1:
        raise ValueError("Minimium component area must be positive")

    if layout not in WHITENING_PROFILES:
        raise ValueError(f"Unsupported whitening layout: {layout}")
    profile = WHITENING_PROFILES[layout]
    image = region.crop.image
    analysis = region.analysis_mask
    reference = region.reference_mask
    empty = np.zeros(analysis.shape, dtype=bool)
    area = int(analysis.sum())
    ref_area = int(reference.sum())

    def unavailable(reason: str) -> WhiteningResult:
        metrics = {
            "status": "unavailable", "reason": reason,
            "analysis_pixels": area, "reference_pixels": ref_area,
            "whitening_ratio": None, "candidate_pixels": None,
            "component_count": None, "largest_component_area": None,
            "boundary_candidate_ratio": None,
        }
        if layout != "blue":
            metrics["reference_layout"] = layout
        if profile.always_provisional:
            metrics["review_reasons"] = ["silver_reflection_ambiguity"]
            metrics["provisional"] = True
        return WhiteningResult(empty, metrics)

    if min(area, ref_area) < 64:
        return unavailable("insufficient_region_pixels")

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    saturation = hsv[..., 1].astype(np.float32)

    usable = reference & _reference_mask(hsv, profile)
    fraction = float(usable.sum() / ref_area)
    if fraction < 0.60 or usable.sum() < 32:
        return unavailable(f"insufficient_{layout}_reference")

    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    lightness = lab[..., 0]
    ref_l = float(np.median(lightness[usable]))
    ref_s = float(np.median(saturation[usable]))
    delta_l = max(profile.min_lightness_increase, 3.0 * 1.4826 * _mad(lightness[usable]))
    delta_s = (
        None if profile.min_saturation_drop is None
        else max(profile.min_saturation_drop, 3.0 * 1.4826 * _mad(saturation[usable]))
    )

    if layout != "blue" and ref_l + delta_l > 100.0:
        return unavailable("insufficient_lightness_headroom")
    if layout != "blue" and delta_s is not None and ref_s - delta_s < 0:
        return unavailable("insufficient_saturation_headroom")

    raw = (
        analysis
        & (lightness >= ref_l + delta_l)
        & (saturation <= profile.max_candidate_saturation)
    )
    if delta_s is not None:
        raw &= saturation <= ref_s - delta_s

    # Do not erode the mask: tiny defects along the border matter
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw.astype(np.uint8), connectivity=8
    )

    min_area = (max(2, math.ceil(0.001 * area))
        if min_component_area is None
        else min_component_area
    )
    
    sizes = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(count, dtype=bool)
    keep[1:] = sizes >= min_area
    mask = keep[labels]
    selected = sizes[keep[1:]]
    pixels = int(mask.sum())
    boundary_pixels = int((mask & region.boundary_mask).sum())
    metrics = {
        "status": "measured",
        "reason": None,
        "analysis_pixels": area,
        "reference_pixels": ref_area,
        f"{layout}_reference_fraction": fraction,
        "reference_lightness": ref_l,
        "reference_saturation": ref_s,
        "min_lightness_increase": delta_l,
        "min_saturation_drop": delta_s,
        "min_component_area": min_area,
        "candidate_pixels": pixels,
        "whitening_ratio": pixels / area,
        "component_count": int(selected.size),
        "largest_component_area": int(selected.max()) if selected.size else 0,
        "boundary_candidate_pixels": boundary_pixels,
        "boundary_candidate_ratio": boundary_pixels / pixels if pixels else 0.0,
        "mean_lightness_difference": float(np.mean(lightness[mask] - ref_l)) if pixels else None,
        "mean_saturation_difference": float(np.mean(ref_s - saturation[mask])) if pixels else None,
    }

    # Keep the existing blue report schema, front results carry their profile
    if layout != "blue":
        metrics["reference_layout"] = layout
    if profile.always_provisional:
        metrics["review_reasons"] = ["silver_reflection_ambiguity"]
        metrics["provisional"] = True
    return WhiteningResult(mask, metrics)


def draw_whitening(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = image.copy()
    overlay[mask] = np.rint(0.35 * image[mask] + 0.65 * np.array([255, 0, 0])).astype(np.uint8)
    return overlay
