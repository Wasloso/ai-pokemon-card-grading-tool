from dataclasses import dataclass
import math

import cv2
import numpy as np

from card_grader.damage_regions import DamageRegion


@dataclass(frozen=True)
class WhiteningResult:
    mask: np.ndarray
    metrics: dict


def _mad(values: np.ndarray) -> float:
    return float(np.median(np.abs(values - np.median(values))))


def detect_corner_whitening(region: DamageRegion) -> WhiteningResult:
    image = region.crop.image
    analysis = region.analysis_mask
    reference = region.reference_mask
    empty = np.zeros(analysis.shape, dtype=bool)
    area = int(analysis.sum())
    ref_area = int(reference.sum())

    def unavailable(reason: str) -> WhiteningResult:
        return WhiteningResult(empty, {
            "status": "unavailable", "reason": reason,
            "analysis_pixels": area, "reference_pixels": ref_area,
            "whitening_ratio": None, "candidate_pixels": None,
            "component_count": None, "largest_component_area": None,
            "boundary_candidate_ratio": None,
        })

    if min(area, ref_area) < 64:
        return unavailable("insufficient_region_pixels")

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)
    saturation = saturation.astype(np.float32)

    # Use only blue reference pixels, not white defects or printed artwork
    blue = (hue >= 90) & (hue <= 150) & (saturation >= 45) & (value >= 20)
    usable = reference & blue
    fraction = float(usable.sum() / ref_area)
    if fraction < 0.60 or usable.sum() < 32:
        return unavailable("insufficient_blue_reference")

    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    lightness = lab[..., 0]
    ref_l = float(np.median(lightness[usable]))
    ref_s = float(np.median(saturation[usable]))
    delta_l = max(14.0, 3.0 * 1.4826 * _mad(lightness[usable]))
    delta_s = max(35.0, 3.0 * 1.4826 * _mad(saturation[usable]))

    raw = (
        analysis
        & (lightness >= ref_l + delta_l)
        & (saturation <= ref_s - delta_s)
        & (saturation <= 115)
    )

    # Do not erode the mask: tiny defects along the border matter
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw.astype(np.uint8), connectivity=8
    )
    min_area = max(2, math.ceil(0.001 * area))
    sizes = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(count, dtype=bool)
    keep[1:] = sizes >= min_area
    mask = keep[labels]
    selected = sizes[keep[1:]]
    pixels = int(mask.sum())
    boundary_pixels = int((mask & region.boundary_mask).sum())

    return WhiteningResult(mask, {
        "status": "measured",
        "reason": None,
        "analysis_pixels": area,
        "reference_pixels": ref_area,
        "blue_reference_fraction": fraction,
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
    })


def draw_whitening(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = image.copy()
    overlay[mask] = np.rint(0.35 * image[mask] + 0.65 * np.array([255, 0, 0])).astype(np.uint8)
    return overlay
