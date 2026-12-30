import base64
import binascii
from copy import deepcopy

import cv2
import numpy as np

from card_grader.vision.card_boundary import BoundaryFit
from card_grader.damage.damage_regions import _corner_mask
from card_grader.damage.edge_regions import _edge_mask
from card_grader.damage.damage_metrics import CORNER_NAMES, EDGE_NAMES, measure_damage, summarize_damage
from card_grader.damage.damage_severity import assess_damage_severity
from card_grader.vision.regions import CornerRegion
from card_grader.grading.severity_config import DEFAULT_SEVERITY_CONFIG, SeverityConfig, SeverityLimits

MAX_EDIT_PIXELS = 4_000_000
MAX_MASK_TEXT = 4 * ((MAX_EDIT_PIXELS + 23) // 24)
REGIONS = CORNER_NAMES + EDGE_NAMES


def pack_mask(mask):
    return base64.b64encode(np.packbits(mask.ravel(), bitorder="little").tobytes()).decode("ascii")


def unpack_mask(value, shape):
    count = int(np.prod(shape))
    if not 0 < count <= MAX_EDIT_PIXELS or len(value) > MAX_MASK_TEXT:
        raise ValueError("Invalid mask size")
    try:
        data = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Invalid mask encoding") from exc
    if len(data) != (count + 7) // 8:
        raise ValueError("Invalid mask length")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    if bits[count:].any():
        raise ValueError("Nonzero padding bits")
    return bits[:count].reshape(shape).astype(bool)


def section_name(name):
    if name not in REGIONS:
        raise ValueError("Invalid region")
    return "whitening" if name in CORNER_NAMES else "edge_whitening"


def restore_region(report, name, image, mask):
    section = report.get(section_name(name), {})
    entry = section.get("regions", {}).get(name, {})
    metrics = entry.get("damage_metrics", {})
    if (entry.get("status") != "measured" or metrics.get("status") != "measured"
            or metrics.get("coverage") != 1 or report.get("geometry_status") != "supported"):
        raise ValueError("A complete measurement and supported geometry are required")
    if image.shape[:2] != mask.shape or mask.size > MAX_EDIT_PIXELS:
        raise ValueError("Unsupported crop dimensions")
    saved_crop = report["regions"][name] if name in CORNER_NAMES else entry
    bounds = tuple(saved_crop["bounds"])
    if len(bounds) != 4 or (bounds[3] - bounds[1], bounds[2] - bounds[0]) != mask.shape or saved_crop.get("clipped"):
        raise ValueError("Invalid or clipped crop")
    crop = CornerRegion(image=image, bounds=bounds, clipped=False)
    matrix = np.asarray(report["homography"], dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not np.max(np.abs(matrix)):
        raise ValueError("Invalid homography")
    matrix = matrix / np.max(np.abs(matrix))
    fit = entry.get("boundary_fit", {})
    if fit.get("status") not in ("fitted", "nominal_fallback"):
        raise ValueError("Saved boundary fit required")
    if name in CORNER_NAMES:
        params = (fit["offset_u"], fit["offset_v"], fit["radius"], fit["coverage"]) if fit["status"] == "fitted" else None
        region = _corner_mask(crop, matrix, name, 630, 880, 100, 12, 25., 12., 20., 4., params)
    else:
        params = BoundaryFit(fit["offset"], fit["coverage"]) if fit["status"] == "fitted" else None
        region = _edge_mask(crop, matrix, name, 630, 880, 100, 12, 12., 20., 4., params)
    if (int(region.analysis_mask.sum()) != entry.get("analysis_pixels")
            or np.any(mask & ~region.analysis_mask) or int(mask.sum()) != entry.get("candidate_pixels")):
        raise ValueError("Saved mask does not match reconstructed analysis band")
    return region


def compare_components(automatic, reviewed):
    """Match 8-connected defects once per mask, with IoU >= 0.5."""
    if automatic.shape != reviewed.shape or automatic.ndim != 2:
        raise ValueError("Incompatible mask dimensions")
    n, left, stats_a, _ = cv2.connectedComponentsWithStats(automatic.astype(np.uint8))
    m, right, stats_b, _ = cv2.connectedComponentsWithStats(reviewed.astype(np.uint8))
    overlap = automatic & reviewed
    pairs, counts = np.unique(left[overlap].astype(np.int64) * m + right[overlap],
                              return_counts=True)
    a, b = np.divmod(pairs, m)
    union = stats_a[a, cv2.CC_STAT_AREA] + stats_b[b, cv2.CC_STAT_AREA] - counts
    iou = counts / union
    used_a, used_b = set(), set()
    for i in np.argsort(-iou):
        if iou[i] < 0.5:
            break
        if a[i] not in used_a and b[i] not in used_b:
            used_a.add(a[i])
            used_b.add(b[i])
    matched = len(used_a)
    return {"minimum_iou": 0.5, "matched": matched,
            "automatic_only": n - 1 - matched, "reviewed_only": m - 1 - matched,
            "precision": matched / (n - 1) if n > 1 else None,
            "recall": matched / (m - 1) if m > 1 else None}


def corrected_report(report, name, region, old_mask, new_mask):
    if new_mask.shape != old_mask.shape or np.any(new_mask & ~region.analysis_mask):
        raise ValueError("Edits must stay inside the evaluated analysis band")
    updated = deepcopy(report)
    section = updated[section_name(name)]
    entry = section["regions"][name]
    automatic = entry.get("automatic_measurement", deepcopy(entry))
    metrics = measure_damage(region, new_mask, region.analysis_mask, np.asarray(report["homography"]), name,
                             geometry_status=report["geometry_status"])
    if metrics["status"] != "measured":
        raise ValueError("Could not measure corrected mask")
    count = int(new_mask.sum())
    # Keep automatic diagnostics in a separate snapshot, not as active metrics.
    effective = {key: entry[key] for key in ("status", "reason", "analysis_pixels", "evaluated_pixels", "coverage",
                "file", "bounds", "clipped", "boundary_fit", "mask", "preview", "segment_count", "measured_segments") if key in entry}
    effective.update(method="manual_mask_v1", measurement_source="manual", provisional=True,
                     candidate_pixels=count, whitening_ratio=count / entry["analysis_pixels"],
                     component_count=metrics["component_count"],
                     largest_component_area=max((c["candidate_pixels"] for c in metrics["components"]), default=0),
                     boundary_candidate_pixels=int((new_mask & region.boundary_mask).sum()),
                     damage_metrics=metrics, automatic_measurement=automatic,
                     review_reasons=["user_edited_mask_not_independently_validated"],
                     manual_edit={"added_pixels_since_previous": int((new_mask & ~old_mask).sum()),
                                  "removed_pixels_since_previous": int((old_mask & ~new_mask).sum()),
                                  "automatic_mask": f"{section_name(name)}/{name}_automatic_mask.png"})
    section["regions"][name] = effective
    section["measurement_source"] = "mixed_manual_automatic"
    section["damage_metrics"] = summarize_damage(section["regions"], kind="corner" if name in CORNER_NAMES else "edge")
    if name in EDGE_NAMES:
        section["candidate_pixels"] = sum(e.get("candidate_pixels") or 0 for e in section["regions"].values())
        section["whitening_ratio"] = section["candidate_pixels"] / section["evaluated_pixels"]
    saved_config = report.get("damage_severity", {}).get("config")
    config = DEFAULT_SEVERITY_CONFIG
    if saved_config is not None:
        try:
            config = SeverityConfig(version=saved_config["version"],
                                    corner=SeverityLimits(**saved_config["corner"]),
                                    edge=SeverityLimits(**saved_config["edge"]),
                                    edge_length_model=saved_config.get("edge_length_model", "union"),
                                    minimum_candidate_pixels=saved_config["minimum_candidate_pixels"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid saved severity configuration") from exc
    updated["damage_severity"] = assess_damage_severity(updated, config)
    return updated
