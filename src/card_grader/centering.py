import cv2
import numpy as np


# Initial parameters for the standard blue-bordered reverse, 630 x 880 px
MIN_MARGIN = 10
MAX_MARGIN = 55
MIN_CONTRAST = 4.0
MIN_COVERAGE = 0.65

def _blue_fraction(rgb: np.ndarray) -> float:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blue = (
        (hsv[..., 0] >= 90) & (hsv[..., 0] <= 150)
        & (hsv[..., 1] >= 25) & (hsv[..., 2] >= 20)
    )

    return float(blue.mean())

def _measure_side(image: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    edge = b - a
    length = float(np.linalg.norm(edge))
    inward = np.array([-edge[1], edge[0]]) / length
    t = np.linspace(0.18, 0.82, 100, dtype=np.float32)
    offsets = np.arange(3, MAX_MARGIN + 9, dtype=np.float32)
    grid = a + t[:, None, None] * edge + offsets[None, :, None] * inward

    rgb = cv2.remap(
        image, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR
    )

    blue_fraction = _blue_fraction(rgb[:, 1:10])
    if blue_fraction < 0.20:
        return {"status": "unavailable", "reason": "blue_border_not_supported"}

    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lab = cv2.GaussianBlur(lab, (0, 1), sigmaX=1.0)

    contrast = np.zeros(lab.shape[:2], dtype=np.float32)
    difference = lab[:, 6:] - lab[:, :-6]
    contrast[:, 3:-3] = np.linalg.norm(difference, axis=2)
    strength = np.median(contrast, axis=0)
    allowed = np.flatnonzero((offsets >= MIN_MARGIN) & (offsets <= MAX_MARGIN))
    candidates = []

    for p in allowed:
        if strength[p] < MIN_CONTRAST or strength[p] < max(strength[p-2:p+3]):
            continue
        nearby = np.arange(p - 4, p + 5)
        peaks = nearby[np.argmax(contrast[:, nearby], axis=1)]
        good = contrast[np.arange(len(t)), peaks] >= MIN_CONTRAST
        vectors = difference[np.arange(len(t)), peaks - 3]

        if good.any():
            v = vectors[good]
            coherence = np.linalg.norm(v.mean(axis=0)) / (np.linalg.norm(v, axis=1).mean() + 1e-6)
            if coherence < 0.50:
                continue

        if good.mean() < MIN_COVERAGE or any(
            part.mean() < 0.5 for part in np.array_split(good, 3)
        ):
            continue

        samples = np.column_stack((t[good] * length, offsets[peaks[good]]))
        vx, vy, x, y = cv2.fitLine(samples.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()

        if abs(vx) < 1e-6:
            continue

        slope = float(vy / vx)
        middle = float(y + (length / 2 - x) * slope)
        ends = np.array([middle - length * slope / 2, middle + length * slope / 2])
        residual = float(np.median(np.abs(samples[:, 1] - (y + (samples[:, 0] - x) * slope))))
        
        if residual > 2.0 or abs(ends[1] - ends[0]) > 12 or ((ends < MIN_MARGIN) | (ends > MAX_MARGIN)).any():
            continue

        candidates.append((float(strength[p]), middle, ends, float(good.mean()), residual))

    if not candidates:
        return {"status": "unavailable", "reason": "no_consistent_inner_edge"}

    candidates.sort(key=lambda c: c[0], reverse=True)
    score, margin, ends, coverage, residual = candidates[0]

    if any(c[0] >= 0.8 * score and abs(c[1] - margin) >= 6 for c in candidates[1:]):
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

# Estimate centering for a declared standard blue-bordered card back
def measure_centering(image: np.ndarray) -> dict:
    if image.shape != (880, 630, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a 630 x 880 RGB uint8 rectified card")

    corners = np.array([[0, 0], [629, 0], [629, 879], [0, 879]], dtype=np.float32)
    strips = (image[4:13, 114:516], image[158:722, -13:-4],
              image[-13:-4, 114:516], image[158:722, 4:13])

    if sum(_blue_fraction(strip) >= 0.5 for strip in strips) < 2:
        sides = {name: {"status": "unavailable", "reason": "blue_border_not_supported"}
                 for name in ("top", "right", "bottom", "left")}
    else:
        sides = {
            name: _measure_side(image, corners[i], corners[(i + 1) % 4])
            for i, name in enumerate(("top", "right", "bottom", "left"))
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
        "method": "blue_back_profiles_v2",
        "status": "measured" if horizontal is not None and vertical is not None else (
            "partial" if horizontal is not None or vertical is not None else "unavailable"
        ),
        "horizontal": horizontal,
        "vertical": vertical,
        "sides": sides,
        "units": "normalized_card_pixels",
    }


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
