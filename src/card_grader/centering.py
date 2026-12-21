import cv2
import numpy as np

from dataclasses import replace
from card_grader.border_measurement import BorderProfile, measure_borders, summarize_borders
from card_grader.card_layout import border_mask, classify_layout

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
    return float(border_mask(rgb, "blue").mean())

def _front_layout(image: np.ndarray) -> str | None:
    return classify_layout(image, "front")["candidate"]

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
        mask = border_mask(rgb, layout)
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

    # Wide printed borders are accepted only if we can trace the border
    # colour continuously and all four sides agree on a complete frame.
    if result["status"] != "measured" and all(
        s.get("reason") != "ambiguous_inner_edge" for s in result["sides"].values()
    ):
        def wide_check(rgb, peaks):
            valid = _front_candidate_check(rgb, peaks, layout)
            indices = np.arange(rgb.shape[1])[None, :]
            band = indices < peaks[:, None] - 4
            support = (border_mask(rgb, layout) & band).sum(axis=1)
            return valid & (support >= 0.9 * band.sum(axis=1))

        wide = measure_borders(
            image, profile=replace(profile, max_margin=56, min_coverage=0.8,
                                   recover_weak_edges=False),
            method=result["method"], candidate_check=wide_check,
        )
        if wide["status"] == "measured" and all(
            (profile.max_margin < wide["sides"][name]["margin_px"] <= 55
             if old["status"] != "measured"
             else abs(old["margin_px"] - wide["sides"][name]["margin_px"]) < 1)
            for name, old in result["sides"].items()
        ):
            result = wide
            result["provisional"] = True
            result.setdefault("review_reasons", []).append("extended_front_border")

    result["layout"] = layout

    if any(
        side.get("measurement_source") == "weak_edge_recovery"
        for side in result["sides"].values()
    ):
        result["provisional"] = True

    return result

# Validate the layout of a standard card back
def _back_layout_supported(image: np.ndarray) -> bool:
    return classify_layout(image, "back")["candidate"] == "blue"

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

def recover_slab_centering(image: np.ndarray, result: dict, layout: str | None) -> dict:
    """Retry missing lines on the original, unenhanced slab image."""
    if (result["status"] not in {"partial", "unavailable"}
            or layout not in {"yellow", "silver"} or not result.get("sides")):
        return result

    def first_transition(rgb, peaks):
        # Trace the border colour up to the transition, excluding its blur.
        hue, sat, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        band = np.arange(rgb.shape[1])[None, :] < peaks[:, None] - 3
        if layout == "yellow":
            mask = (hue >= 15) & (hue <= 35) & (sat >= 30) & (value >= 90)
        else:
            mask = (sat <= 30) & (value >= 110)
        continuous = (mask & band).sum(axis=1) >= .9 * band.sum(axis=1)
        if layout == "silver":
            # A reflection within a neutral border is not an artwork edge.
            rows = np.arange(len(peaks))[:, None]
            after = sat[rows, peaks[:, None] + np.arange(3, 7)]
            if np.mean(np.median(after, axis=1) > 30) < .60:
                return np.zeros_like(continuous)

        # Ignore later print/text peaks even if they have higher contrast.
        lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        strength = np.median(np.linalg.norm(lab[:, 4:] - lab[:, :-4], axis=2), axis=0)
        threshold = max(6.0, 2 * np.median(strength[2:10]))
        onset = np.flatnonzero(strength[10:] >= threshold)
        if not onset.size:
            return np.zeros_like(continuous)
        # Difference spans four pixels, starting ten samples into the strip.
        first = 10 + onset[0] + 2
        return continuous & (peaks >= first - 2) & (peaks <= first + 6)

    trial = measure_borders(
        image, profile=BorderProfile(min_coverage=.75, min_contrast=3,
                                    min_coherence=.25, max_margin=45, narrow_peaks=True),
        method=result["method"], candidate_check=first_transition,
    )
    sides = dict(result["sides"])
    recovered = False
    for name, old in sides.items():
        new = trial["sides"][name]
        if old["status"] == "measured" or new["status"] != "measured":
            continue
        if old.get("reason") == "ambiguous_inner_edge" and layout != "silver":
            continue
        if new["median_fit_residual_px"] > 1 or abs(new["skew_px"]) > 6:
            continue
        sides[name] = dict(new, measurement_source="slab_first_transition",
                           initial_reason=old.get("reason"))
        recovered = True
    if not recovered:
        return result

    updated = summarize_borders(sides, result["method"])
    updated["provisional"] = True
    updated.setdefault("review_reasons", []).append("slab_inner_edge_recovery")
    return {**result, **updated}


def draw_centering(image: np.ndarray, result: dict, *, padding: int = 0) -> np.ndarray:
    overlay = image.copy()
    height, width = overlay.shape[:2]

    if padding < 0 or 2 * padding >= min(height, width):
        raise ValueError("Invalid preview padding")

    cv2.rectangle(overlay, (padding, padding),
        (width - 1 - padding, height - 1 - padding),
        (255, 0, 0), 2)

    for side in result.get("sides", {}).values():
        if side["status"] == "measured":

            a, b = np.rint(np.asarray(side["line"]) + padding).astype(int)

            cv2.line(overlay, tuple(a), tuple(b), (0, 255, 0), 2)

    return overlay
