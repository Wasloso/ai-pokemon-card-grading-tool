
import cv2
import numpy as np


# Provisional thresholds for edge quality assessment
SEARCH_RADIUS = 12
MIN_CONTRAST = 8.0
MIN_COVERAGE = 0.70
MAX_OFFSET = 2.5
MAX_RESIDUAL = 1.5
MAX_WIDTH = 8.0
MAX_AMBIGUITY = 0.30


# Vectorized transition width and ambiguity evaluation
def _transition_metrics(strength: np.ndarray, peak: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    columns = np.arange(strength.shape[1])[None, :]
    peak = peak[:, None]
    height = np.take_along_axis(strength, peak, axis=1)
    below_half = strength < height / 2

    left = np.max(
        np.where(
            below_half & (columns < peak),
            columns,
            -1,
        ),
        axis=1,
    )

    right = np.min(
        np.where(
            below_half & (columns > peak),
            columns,
            strength.shape[1],
        ),
        axis=1,
    )

    widths = right - left - 1

    # Detect competing transitions outside the main peak
    other = (
        (np.abs(columns - peak) >= 5)
        & (columns >= 3)
        & (columns < strength.shape[1] - 3)
    )

    competing = np.any(
        other & (strength >= 0.8 * height),
        axis=1,
    )

    return widths, competing

def assess_edge_quality(
    image: np.ndarray,
    matrix: np.ndarray,
    width: int = 630,
    height: int = 880,
) -> dict:
    inverse = np.linalg.inv(matrix)

    t = np.linspace(
        0.12, 0.88, 100, dtype=np.float32
    )

    offsets = np.arange(
        -SEARCH_RADIUS,
        SEARCH_RADIUS + 1,
        dtype=np.float32,
    )

    corners = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ],
        dtype=np.float32,
    )

    h, w = image.shape[:2]
    sides = {}

    for i, name in enumerate(
        ("top", "right", "bottom", "left")
    ):
        a, b = corners[i], corners[(i + 1) % 4]
        edge = b - a
        direction = edge / np.linalg.norm(edge)
        inward = np.array([-direction[1], direction[0]])

        base = a + t[:, None] * edge

        grid = (
            base[:, None, :]
            + offsets[None, :, None] * inward
        )

        # Map normalized coordinates to the original image
        source = cv2.perspectiveTransform(
            grid.reshape(-1, 1, 2),
            inverse,
        )

        source = source.reshape(grid.shape)

        inside = (
            (source[..., 0] >= 0)
            & (source[..., 0] <= w - 1)
            & (source[..., 1] >= 0)
            & (source[..., 1] <= h - 1)
        ).all(axis=1)

        rgb = cv2.remap(
            image,
            source[..., 0],
            source[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        lab = cv2.cvtColor(
            rgb.astype(np.float32) / 255,
            cv2.COLOR_RGB2LAB,
        )

        smooth = cv2.GaussianBlur(
            lab, (0, 1), sigmaX=0.8
        )

        strength = np.linalg.norm(
            np.gradient(smooth, axis=1),
            axis=2,
        )

        # Find the strongest local transition
        row = np.arange(len(t))

        peak = np.argmax(
            strength[:, 3:-3], axis=1
        ) + 3

        contrast = np.linalg.norm(
            smooth[row, peak + 3]
            - smooth[row, peak - 3],
            axis=1,
        )

        good = inside & (contrast >= MIN_CONTRAST)
        coverage = float(good.mean())
        reasons = []

        if coverage < MIN_COVERAGE:
            reasons.append("low_edge_coverage")

        offset = residual = span = ambiguity = max_offset = None

        if good.sum() >= 10:
            positions = offsets[peak[good]]

            # Fit signed displacement along the side
            samples = np.column_stack(
                (
                    t[good] * np.linalg.norm(edge),
                    positions,
                )
            )

            vx, vy, x, y = cv2.fitLine(
                samples.astype(np.float32),
                cv2.DIST_HUBER,
                0,
                0.01,
                0.01,
            ).ravel()

            if abs(vx) > 1e-6:
                fitted = (
                    y + (samples[:, 0] - x) * vy / vx
                )

                ends = y + (
                    np.array([0.0, np.linalg.norm(edge)]) - x
                ) * vy / vx

                offset = float(np.median(positions))
                max_offset = float(np.max(np.abs(ends)))

                residual = float(
                    np.median(np.abs(positions - fitted))
                )

                if max_offset > MAX_OFFSET:
                    reasons.append("edge_offset")

                if residual > MAX_RESIDUAL:
                    reasons.append("inconsistent_edge")
            else:
                reasons.append("unstable_fit")
            
            widths, competing = _transition_metrics(
                strength[good],
                peak[good],
            )

            span = float(np.median(widths))
            ambiguity = float(np.mean(competing))

            if span > MAX_WIDTH:
                reasons.append("broad_transition")

            if ambiguity > MAX_AMBIGUITY:
                reasons.append("competing_edges")

        else:
            reasons.append("insufficient_samples")

        sides[name] = {
            "status": "needs_review" if reasons else "supported",
            "coverage": coverage,
            "median_contrast_lab": (
                float(np.median(contrast[inside]))
                if inside.any()
                else None
            ),
            "median_offset_px": offset,
            "max_fitted_offset_px": max_offset,
            "median_fit_residual_px": residual,
            "median_transition_width_px": span,
            "ambiguity_fraction": ambiguity,
            "reasons": reasons,
        }

    return {
        "method": "edge_profiles_v1",
        "units": "normalized_card_pixels",
        "status": (
            "supported"
            if all(
                side["status"] == "supported"
                for side in sides.values()
            )
            else "needs_review"
        ),
        "sides": sides,
    }
