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
    recover_weak_edges: bool = False
    narrow_peaks: bool = False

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
    radius = 2 if profile.narrow_peaks else 3
    window = 2 if profile.narrow_peaks else 4
    difference = lab[:, 2 * radius:] - lab[:, :-2 * radius]
    contrast[:, radius:-radius] = np.linalg.norm(difference, axis=2)
    strength = np.median(contrast, axis=0)
    allowed = np.flatnonzero((offsets >= profile.min_margin) & (offsets <= profile.max_margin))
    candidates = []

    for p in allowed:
        if (strength[p] < profile.min_contrast or strength[p] < max(strength[p - 2:p + 3])):
            continue

        nearby = np.arange(p - window, p + window + 1)
        peaks = nearby[np.argmax(contrast[:, nearby], axis=1)]
        good = contrast[np.arange(len(t)), peaks] >= profile.min_contrast

        if candidate_check is not None:
            good &= candidate_check(rgb, peaks)

        vectors = difference[np.arange(len(t)), peaks - radius]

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

        # Interpolate each contrast peak independently. Flat peaks carry no
        # subpixel information, so retain their original location.
        rows = np.arange(len(t))
        lo, mid, hi = (contrast[rows, peaks + d] for d in (-1, 0, 1))
        curvature = 2 * mid - lo - hi
        shift = np.divide(0.5 * (hi - lo), curvature, out=np.zeros_like(mid),
                          where=(curvature > 1e-5) & (mid >= lo) & (mid >= hi))
        positions = offsets[peaks] + np.clip(shift, -0.5, 0.5)
        samples = np.column_stack((t[good] * length, positions[good]))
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
        if profile.recover_weak_edges and candidate_check is not None:
            recovered = _recover_weak_side(rgb, a, b, t, offsets, profile, candidate_check)

            if recovered is not None:
                return recovered
            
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

def _recover_weak_side(rgb: np.ndarray, a: np.ndarray, b: np.ndarray, t: np.ndarray,
                       offsets: np.ndarray, profile: BorderProfile, candidate_check: CandidateCheck) -> dict | None:
    edge = b - a
    length = float(np.linalg.norm(edge))
    inward = np.array([-edge[1], edge[0]]) / length

    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lab = cv2.GaussianBlur(lab, (0, 0), sigmaX=1.0, sigmaY=2.0)
    
    narrow = np.zeros(lab.shape[:2], dtype=np.float32)
    wide = np.zeros_like(narrow)
    delta = lab[:, 6:] - lab[:, :-6]
    narrow[:, 3:-3] = np.linalg.norm(delta, axis=2)
    wide[:, 5:-5] = np.linalg.norm(lab[:, 10:] - lab[:, :-10], axis=2)
    strength = np.median(wide, axis=0)
    rows = np.arange(len(t))
    candidates = []
    
    for p in np.flatnonzero(
        (offsets >= profile.min_margin) & (offsets <= profile.max_margin)
    ):
        if strength[p] < 3.0 or strength[p] < max(strength[p - 2:p + 3]):
            continue
        nearby = np.arange(p - 4, p + 5)
        peaks = nearby[np.argmax(narrow[:, nearby], axis=1)]
        good = (
            (narrow[rows, peaks] >= 2.0)
            & (wide[rows, peaks] >= 3.0)
            & candidate_check(rgb, peaks)
        )

        if good.mean() < 0.65:
            continue
        
        x = t * length
        y = offsets[peaks]
        samples = np.column_stack((x[good], y[good])).astype(np.float32)
        vx, vy, px, py = cv2.fitLine(samples, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        
        if abs(vx) < 1e-6:
            continue

        fitted = py + (x - px) * vy / vx
        inliers = good & (np.abs(y - fitted) <= 2.5)
        
        if inliers.mean() < 0.65 or any(
            part.mean() < 0.50 for part in np.array_split(inliers, 3)
        ):
            continue

        vectors = delta[rows[inliers], peaks[inliers] - 3]
        coherence = np.linalg.norm(vectors.mean(axis=0)) / (
            np.linalg.norm(vectors, axis=1).mean() + 1e-6
        )
        if coherence < profile.min_coherence:
            continue
        samples = np.column_stack((x[inliers], y[inliers])).astype(np.float32)
        vx, vy, px, py = cv2.fitLine(
            samples, cv2.DIST_HUBER, 0, 0.01, 0.01
        ).ravel()
        if abs(vx) < 1e-6:
            continue
        ends = py + (np.array([0.0, length]) - px) * vy / vx
        residuals = np.abs(y - (py + (x - px) * vy / vx))
        inliers &= residuals <= 2.5
        if inliers.mean() < 0.65 or any(
            part.mean() < 0.50 for part in np.array_split(inliers, 3)
        ):
            continue
        residual = float(np.median(residuals[inliers]))
        if (
            residual > 1.5
            or abs(ends[1] - ends[0]) > 12
            or ((ends < profile.min_margin) | (ends > profile.max_margin)).any()
        ):
            continue
        score = float(strength[p]) * float(inliers.mean())
        candidates.append((score, ends, float(inliers.mean()), residual))

    if not candidates:
        return None
    
    candidates.sort(key=lambda c: c[0], reverse=True)
    score, ends, coverage, residual = candidates[0]
    
    if any(c[0] >= 0.8 * score and abs(c[1].mean() - ends.mean()) >= 6
           for c in candidates[1:]):
        return None
    
    return {
        "status": "measured",
        "margin_px": float(ends.mean()),
        "coverage": coverage,
        "median_fit_residual_px": residual,
        "skew_px": float(ends[1] - ends[0]),
        "line": [
            (a + ends[0] * inward).tolist(),
            (b + ends[1] * inward).tolist(),
        ],
        "measurement_source": "weak_edge_recovery",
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

    return summarize_borders(sides, method)


def summarize_borders(sides: dict, method: str) -> dict:
    def ratio(first: str, second: str) -> list[float] | None:
        a, b = sides[first], sides[second]
        if a["status"] != "measured" or b["status"] != "measured":
            return None

        left, right = a["margin_px"], b["margin_px"]
        share = 100 * left / (left + right)
        return [round(share, 2), round(100 - share, 2)]

    horizontal = ratio("left", "right")
    vertical = ratio("top", "bottom")

    reasons = []
    for name, side in sides.items():
        if side.get("reason") == "ambiguous_inner_edge":
            reasons.append(f"{name}_ambiguous_edge")
        if side["status"] != "measured":
            continue
        if abs(side.get("skew_px", 0)) > 6 or side.get("median_fit_residual_px", 0) > 1.25:
            reasons.append(f"{name}_unstable_fit")
        if side.get("coverage", 1) < 0.75:
            reasons.append(f"{name}_limited_support")

    return {
        **({"review_reasons": reasons, "provisional": True} if reasons else {}),
        "method": method,
        "status": "measured" if horizontal is not None and vertical is not None else (
            "partial" if horizontal is not None or vertical is not None else "unavailable"
        ),
        "horizontal": horizontal,
        "vertical": vertical,
        "sides": sides,
        "units": "normalized_card_pixels",
    }
