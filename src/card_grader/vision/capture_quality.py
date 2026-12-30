import cv2
import numpy as np


# Initial heuristics to validate on real phone captures. Measure native coverage
# before rectification and use a fixed sampling scale for sharpness and exposure.
MIN_CARD_WIDTH = 315
MIN_CARD_HEIGHT = 440
MIN_FRAME_MARGIN_FRACTION = 0.02
MIN_FOCUS_VARIANCE = 35.0
DARK_LUMA_LIMIT = 50
MAX_DARK_CONTRAST = 30
CLIPPED_CHANNEL_MIN = 250
LARGE_HIGHLIGHT_FRACTION = 0.035


def assess_capture_quality(
    image_shape: tuple[int, ...], corners: np.ndarray, rectified: np.ndarray
) -> dict:
    """Return retake advice and measurements for an already located card."""
    height, width = image_shape[:2]
    x, y = corners.T
    frame_margin = float(min(x.min(), y.min(), width - 1 - x.max(), height - 1 - y.max()))

    top, right, bottom, left = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    card_width = float(min(top, bottom))
    card_height = float(min(left, right))
    low_resolution = card_width < MIN_CARD_WIDTH or card_height < MIN_CARD_HEIGHT
    issues = []

    if frame_margin < max(2, card_width * MIN_FRAME_MARGIN_FRACTION):
        issues.append({
            "code": "tight_framing",
            "message": "The card is close to the image boundary. Keep all four edges visible "
            "and leave some background around the card.",
        })
    if low_resolution:
        issues.append({
            "code": "low_card_resolution",
            "message": "The card occupies too few pixels. Move closer and keep every edge in frame.",
        })

    sample = cv2.resize(rectified, (MIN_CARD_WIDTH, MIN_CARD_HEIGHT), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    inner_gray = gray[9:-9, 6:-6]
    dark, bright = np.percentile(inner_gray, [5, 95])
    underexposed = bright < DARK_LUMA_LIMIT and bright - dark < MAX_DARK_CONTRAST
    focus = None
    if not low_resolution and not underexposed and dark < CLIPPED_CHANNEL_MIN:
        focus = float(cv2.Laplacian(inner_gray, cv2.CV_32F).var())
        if focus < MIN_FOCUS_VARIANCE:
            issues.append({
                "code": "possible_blur",
                "message": "Card details look soft or faint. Tap to focus on the card "
                "and hold the camera steady.",
            })
    if underexposed:
        issues.append({
            "code": "low_exposure",
            "message": "Most card details are dark. Retake the photo under brighter, even lighting.",
        })

    clipped = (sample.min(axis=2) >= CLIPPED_CHANNEL_MIN).astype(np.uint8)
    _, _, components, _ = cv2.connectedComponentsWithStats(clipped)
    highlight = float(components[1:, cv2.CC_STAT_AREA].max(initial=0) / clipped.size)
    if highlight >= LARGE_HIGHLIGHT_FRACTION:
        issues.append({
            "code": "possible_glare",
            "message": "A large area is nearly white. If glare hides detail, turn off the flash "
            "and use diffuse lighting.",
        })

    return {
        "method": "capture_quality_v1",
        "issues": issues,
        "metrics": {
            "native_card_width_px": round(card_width, 1),
            "native_card_height_px": round(card_height, 1),
            "frame_margin_px": round(frame_margin, 1),
            "focus_laplacian_variance": round(focus, 2) if focus is not None else None,
            "luma_p05": round(float(dark), 1),
            "luma_p95": round(float(bright), 1),
            "largest_clipped_highlight_fraction": round(highlight, 4),
        },
    }
