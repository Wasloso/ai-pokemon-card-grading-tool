# Recalculate centering from manually positioned inner border lines
import math
from collections.abc import Sequence

from card_grader.manual.manual_geometry import CARD_HEIGHT, CARD_WIDTH

def measure_manual_centering(margins: Sequence[float], *, geometry_status: str) -> dict:
    try:
        left, right, top, bottom = map(float, margins)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Expected four numeric margins: L R T B") from exc
    if not all(math.isfinite(v) and v > 0 for v in (left, right, top, bottom)):
        raise ValueError("Margins must be positive and finite")
    w, h = CARD_WIDTH - 1, CARD_HEIGHT - 1
    if left + right >= w or top + bottom >= h:
        raise ValueError("Inner border lines must not cross or touch")
    if geometry_status not in {"supported", "needs_review"}:
        raise ValueError("Invalid outer geometry status")

    def side(margin, line):
        return {
            "status": "measured",
            "measurement_source": "manual",
            "margin_px": margin,
            "line": line,
            "skew_px": 0.0,
        }

    def ratio(a, b):
        share = 100 * a / (a + b)
        return [round(share, 2), round(100 - share, 2)]

    reasons = ["manual_inner_edges_not_verified"]
    if geometry_status != "supported":
        reasons.append("outer_geometry_needs_review")

    return {
        "method": "manual_inner_borders_v1",
        "status": "measured",
        "horizontal": ratio(left, right),
        "vertical": ratio(top, bottom),
        "sides": {
            "top": side(top, [[0, top], [w, top]]),
            "right": side(right, [[w - right, 0], [w - right, h]]),
            "bottom": side(bottom, [[w, h - bottom], [0, h - bottom]]),
            "left": side(left, [[left, h], [left, 0]]),
        },
        "units": "normalized_card_pixels",
        "outer_edge_status": geometry_status,
        "provisional": True,
        "review_reasons": reasons,
    }

def centering_from_preview(lines: Sequence[float], report: dict) -> dict:
    if not isinstance(report, dict):
        raise ValueError("Invalid geometry report")
    padding = report.get("preview_padding")
    if type(padding) is not int or not 0 <= padding <= 10000:
        raise ValueError("Invalid preview padding")
    if report.get("card_side") not in {"front", "back"}:
        raise ValueError("Card side must be front or back")
    status = report.get("geometry_status")
    if status != report.get("edge_quality", {}).get("status"):
        raise ValueError("Inconsistent geometry status in report")
    try:
        left, right, top, bottom = map(float, lines)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Expected four preview line positions: L R T B") from exc
    return measure_manual_centering(
        (
            left - padding,
            CARD_WIDTH - 1 + padding - right,
            top - padding,
            CARD_HEIGHT - 1 + padding - bottom,
        ),
        geometry_status=status,
    )
