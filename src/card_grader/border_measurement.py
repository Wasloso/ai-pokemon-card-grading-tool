# Shared measurement of printed borders on rectified RGB cards
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

SIDE_NAMES = ("top", "right", "bottom", "left")
BorderCheck = Callable[[np.ndarray], bool]

CandidateCheck = Callable[
    [np.ndarray, np.ndarray], np.ndarray
]

@dataclass(frozen=True)
class BorderProfile:
    min_margin: int = 10
    max_margin: int = 55
    min_contrast: float = 4.0
    min_coverage: float = 0.65
    min_coherence: float = 0.50

    def __post_init__(self) -> None:
        if not 10 <= self.min_margin <= self.max_margin <= 314:
            raise ValueError("Invalid border margin range")
        if not np.isfinite(self.min_contrast) or self.min_contrast <= 0:
            raise ValueError("Contrast must be positive and finite")
        if not 0 < self.min_coverage <= 1:
            raise ValueError("Coverage must be in (0, 1]")
        if not 0 <= self.min_coherence <= 1:
            raise ValueError("Coherence must be in [0, 1]")


def _measure_side(image: np.ndarray, a: np.ndarray, b: np.ndarray,
    profile: BorderProfile, side_check: BorderCheck | None, rejection_reason: str, candidate_check: CandidateCheck | None
) -> dict:
    edge = b - a
    length = float(np.linalg.norm(edge))
    inward = np.array([-edge[1], edge[0]]) / length
    t = np.linspace(0.18, 0.82, 100, dtype=np.float32)
    offsets = np.arange(3, profile.max_margin + 9, dtype=np.float32)
    grid = a + t[:, None, None] * edge + offsets[None, :, None] * inward

    rgb = cv2.remap(image, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR)

    if side_check is not None and not side_check(rgb):
        return {"status": "unavailable", "reason": rejection_reason}

    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lab = cv2.GaussianBlur(lab, (0, 1), sigmaX=1.0)

    contrast = np.zeros(lab.shape[:2], dtype=np.float32)
    difference = lab[:, 6:] - lab[:, :-6]
    contrast[:, 3:-3] = np.linalg.norm(difference, axis=2)
    strength = np.median(contrast, axis=0)
    allowed = np.flatnonzero((offsets >= profile.min_margin) & (offsets <= profile.max_margin))
    candidates = []

    for p in allowed:
        if (strength[p] < profile.min_contrast or strength[p] < max(strength[p - 2:p + 3])):
            continue

        nearby = np.arange(p - 4, p + 5)
        peaks = nearby[np.argmax(contrast[:, nearby], axis=1)]
        good = contrast[np.arange(len(t)), peaks] >= profile.min_contrast

        if candidate_check is not None:
            good &= candidate_check(rgb, peaks)

        vectors = difference[np.arange(len(t)), peaks - 3]

        if good.any():
            v = vectors[good]
            coherence = np.linalg.norm(v.mean(axis=0)) / (
                np.linalg.norm(v, axis=1).mean() + 1e-6
            )

            if coherence < profile.min_coherence:
                continue

        if good.mean() < profile.min_coverage or any(
            part.mean() < 0.5 for part in np.array_split(good, 3)
        ):
            continue

        samples = np.column_stack((t[good] * length, offsets[peaks[good]]))
        vx, vy, x, y = cv2.fitLine(
            samples.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01
        ).ravel()

        if abs(vx) < 1e-6:
            continue

        slope = float(vy / vx)
        middle = float(y + (length / 2 - x) * slope)
        ends = np.array([middle - length * slope / 2, middle + length * slope / 2])
        residual = float(np.median(np.abs(samples[:, 1] - (y + (samples[:, 0] - x) * slope))))

        if (
            residual > 2.0
            or abs(ends[1] - ends[0]) > 12
            or ((ends < profile.min_margin) | (ends > profile.max_margin)).any()
        ):
            continue

        candidates.append(
            (float(strength[p]), middle, ends, float(good.mean()), residual)
        )

    if not candidates:
        return {"status": "unavailable", "reason": "no_consistent_inner_edge"}

    candidates.sort(key=lambda c: c[0], reverse=True)
    score, margin, ends, coverage, residual = candidates[0]

    if any(
        c[0] >= 0.8 * score and abs(c[1] - margin) >= 6
        for c in candidates[1:]
    ):
        return {"status": "unavailable", "reason": "ambiguous_inner_edge"}

    line = np.array([a + ends[0] * inward, b + ends[1] * inward])
    return {
        "status": "measured",
        "margin_px": margin,
        "coverage": coverage,
        "median_fit_residual_px": residual,
        "skew_px": float(ends[1] - ends[0]),
        "line": line.tolist(),
    }

# Measure borders using optional layout and sampled-profile validators
def measure_borders(
    image: np.ndarray,
    *,
    profile: BorderProfile,
    method: str,
    layout_check: BorderCheck | None = None,
    side_check: BorderCheck | None = None,
    candidate_check: CandidateCheck | None = None,
    rejection_reason: str = "border_not_supported",
) -> dict:
    if image.shape != (880, 630, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a 630 x 880 RGB uint8 rectified card")

    corners = np.array([[0, 0], [629, 0], [629, 879], [0, 879]], dtype=np.float32)
    if layout_check is not None and not layout_check(image):
        sides = {
            name: {"status": "unavailable", "reason": rejection_reason}
            for name in SIDE_NAMES
        }
    else:
        sides = {
            name: _measure_side(
                image, corners[i], corners[(i + 1) % 4],
                profile, side_check, rejection_reason, candidate_check
            )
            for i, name in enumerate(SIDE_NAMES)
        }

    def ratio(first: str, second: str) -> list[float] | None:
        a, b = sides[first], sides[second]
        if a["status"] != "measured" or b["status"] != "measured":
            return None

        left, right = a["margin_px"], b["margin_px"]
        share = 100 * left / (left + right)
        return [round(share, 2), round(100 - share, 2)]

    horizontal = ratio("left", "right")
    vertical = ratio("top", "bottom")

    return {
        "method": method,
        "status": "measured" if horizontal is not None and vertical is not None else (
            "partial" if horizontal is not None or vertical is not None else "unavailable"
        ),
        "horizontal": horizontal,
        "vertical": vertical,
        "sides": sides,
        "units": "normalized_card_pixels",
    }
