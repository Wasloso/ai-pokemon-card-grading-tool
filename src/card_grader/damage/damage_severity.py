# Interpret candidate measurements without assigning a professional grade
from dataclasses import asdict
from math import isfinite, isclose

from card_grader.damage.damage_metrics import CORNER_NAMES, EDGE_NAMES, METHOD
from card_grader.grading.severity_config import DEFAULT_SEVERITY_CONFIG, SeverityConfig, SeverityLimits

LEVELS = ("no_damage_detected", "micro", "trace", "minor", "moderate", "major", "severe")
METHOD_VERSION = "candidate_severity_v1"


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _number(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _reasons(value):
    return {reason for reason in value if isinstance(reason, str)} if isinstance(value, list) else set()


def _level(value, bounds):
    if value == 0:
        return 0
    # Tolerate floating-point error at inclusive physical thresholds.
    for i, bound in enumerate(bounds, start=1):
        if value <= bound or isclose(value, bound, rel_tol=1e-12, abs_tol=0.):
            return i
    return len(bounds) + 1


def _edge_length_evidence(metrics, name, limits):
    """Return a scoring proxy only for complete, consistent component data."""
    components = metrics.get("components")
    count = metrics["component_count"]
    total = metrics["damaged_length_mm"]
    if not isinstance(components, list) or len(components) != count:
        return None

    lengths, areas, depths = [], [], []
    across = 1 if name in ("top", "bottom") else 0
    for component in components:
        c = _mapping(component)
        length, area = c.get("length_mm"), c.get("area_mm2")
        box = c.get("card_bounds_mm")
        depth = c.get("max_depth_mm")
        if (not _number(length) or length <= 0 or not _number(area) or area <= 0
                or not _number(depth) or not isinstance(box, (list, tuple)) or len(box) != 4
                or not all(type(v) in (float, int) and isfinite(v) for v in box)
                or box[2] <= box[0] or box[3] <= box[1]):
            return None
        lengths.append(length)
        areas.append(area)
        # Distance from the rim alone overstates the depth of isolated spots.
        depths.append(min(depth, box[across + 2] - box[across]))

    longest = max(lengths)
    if (longest > total + 1e-8 or sum(lengths) < total - 1e-8
            or not isclose(sum(areas), metrics["damage_area_mm2"], abs_tol=1e-8)
            or not isclose(max(areas), metrics["largest_component_mm2"], abs_tol=1e-8)
            or not isclose(max(c["max_depth_mm"] for c in components),
                           metrics["max_damage_depth_mm"], abs_tol=1e-8)):
        return None

    # Experimental dispersed_v1: keep the longest mark, count a quarter of
    # the remaining union and allow at least one micro unit per component.
    # This score never replaces the measured union in the report.
    weighted = longest + .25 * (total - longest)
    score = min(total, max(weighted, count * limits.damaged_length_mm[0], max(depths)))
    return dict(longest_component_mm=longest, component_depth_span_mm=max(depths),
                effective_length_mm=score)


def _region(name, entry, limits: SeverityLimits, config: SeverityConfig, common_reasons, widespread):
    metrics = _mapping(entry.get("damage_metrics"))
    reasons = (set(common_reasons) | _reasons(entry.get("review_reasons"))
               | _reasons(metrics.get("review_reasons")))
    result = dict(status="unavailable", observed_level=None, observed_label=None,
                  provisional=True, candidate_presence="unknown", limiting_metrics=[],
                  metric_levels={}, measurements=None, micro_sampling_supported=None,
                  review_reasons=[])

    def finish():
        result["review_reasons"] = sorted(reasons)
        return result

    if not metrics or metrics.get("status") not in ("measured", "partial"):
        reasons.add("damage_metrics_unavailable")
        return finish()
    if metrics.get("method") != METHOD:
        reasons.add("unsupported_damage_metrics_method")
        return finish()

    bounds = {"largest_component_mm2": limits.largest_component_mm2,
              "damage_area_mm2": limits.total_area_mm2}
    if limits.damaged_length_mm is not None:
        bounds["damaged_length_mm"] = limits.damaged_length_mm
    values = {key: metrics.get(key) for key in bounds}
    count = metrics.get("component_count")
    coverage = metrics.get("coverage")
    depth = metrics.get("max_damage_depth_mm")
    if (not all(_number(v) for v in values.values()) or not _number(depth)
            or type(count) is not int or count < 0 or not _number(coverage)
            or not 0 < coverage <= 1 + 1e-9
            or values["largest_component_mm2"] > values["damage_area_mm2"] + 1e-12
            or (count == 0) != (values["damage_area_mm2"] == 0)
            or (count == 0) != (values["largest_component_mm2"] == 0)
            or (limits.damaged_length_mm is not None
                and (count == 0) != (values["damaged_length_mm"] == 0))
            or (count == 0 and depth != 0)):
        reasons.add("invalid_damage_metrics")
        return finish()

    levels = {key: _level(value, bounds[key]) for key, value in values.items()}
    if (limits.damaged_length_mm is not None and config.edge_length_model == "dispersed_v1"
            and count > 1 and metrics["status"] == "measured" and coverage >= 1 - 1e-9):
        evidence = _edge_length_evidence(metrics, name, limits)
        if widespread:
            reasons.add("all_edges_affected_using_union")
        elif evidence is None:
            reasons.add("edge_components_unverified_using_union")
        else:
            values.update(evidence)
            raw = levels.pop("damaged_length_mm")
            # Fragmentation alone can lower the length penalty by one tier.
            adjusted = max(raw - 1, _level(evidence["effective_length_mm"], limits.damaged_length_mm))
            levels["effective_length_mm"] = adjusted
            result["union_length_level"] = raw
            if adjusted < raw:
                reasons.add("experimental_dispersed_edge_adjustment")
    level = max(levels.values())
    pixel_range = metrics.get("evaluated_pixel_area_mm2_range")
    sampling = None
    if (isinstance(pixel_range, (list, tuple)) and len(pixel_range) == 2
            and all(_number(p) and p > 0 for p in pixel_range)
            and pixel_range[0] <= pixel_range[1]):
        sampling = config.minimum_candidate_pixels * pixel_range[1] <= limits.largest_component_mm2[0]
    if sampling is not True:
        reasons.add("micro_sampling_limited" if sampling is False else "micro_sampling_unknown")
    status = "measured" if metrics["status"] == "measured" and coverage >= 1 - 1e-9 else "partial"
    if status == "partial":
        reasons.add("incomplete_analysis_coverage")
    if level:
        reasons.add("whitening_candidates_not_confirmed")
    result.update(status=status, observed_level=level, observed_label=LEVELS[level],
                  candidate_presence="detected" if level else "not_detected" if status == "measured" else "unknown",
                  limiting_metrics=[key for key, v in levels.items() if v == level] if level else [],
                  metric_levels=levels,
                  measurements={**values, "max_damage_depth_mm": depth,
                                "component_count": count, "coverage": min(1., coverage)},
                  micro_sampling_supported=sampling)
    return finish()


def _group(entries, names, limits, config, common_reasons):
    # Do not discount fragmentation when wear spans the entire perimeter.
    areas = (_mapping(_mapping(entries.get(name)).get("damage_metrics")).get("damage_area_mm2")
             for name in names)
    widespread = limits.damaged_length_mm is not None and all(_number(a) and a > 0 for a in areas)
    regions = {name: _region(name, _mapping(entries.get(name)), limits, config, common_reasons, widespread)
               for name in names}
    available = [r for r in regions.values() if r["status"] != "unavailable"]
    complete = len(available) == len(names) and all(r["status"] == "measured" for r in available)
    worst = max((r["observed_level"] for r in available), default=None)
    return dict(status="measured" if complete else "partial" if available else "unavailable",
                provisional=True, expected_regions=len(names), evaluated_regions=len(available),
                affected_regions=sum(r["observed_level"] > 0 for r in available) if available else None,
                candidate_presence="detected" if worst else "not_detected" if complete else "unknown",
                worst_observed_level=worst, worst_observed_label=LEVELS[worst] if worst is not None else None,
                limiting_regions=[name for name, r in regions.items() if r["observed_level"] == worst]
                if worst else [],
                review_reasons=sorted({reason for r in regions.values() for reason in r["review_reasons"]}),
                regions=regions)


def _compare_ai(wear, corners):
    # AI predicts general wear, not whitening or a quantitative severity.
    entries = _mapping(wear.get("regions"))
    compatible = wear.get("task") == "binary_corner_wear_not_whitening" and wear.get("status") == "predicted"
    comparisons = {}
    for name in CORNER_NAMES:
        ai = _mapping(entries.get(name)) if compatible else {}
        region = corners["regions"][name]
        label, probability = ai.get("prediction"), ai.get("worn_probability")
        valid = (ai.get("status") == "predicted" and label in ("clean", "worn")
                 and _number(probability) and probability <= 1.)
        reasons = _reasons(ai.get("review_reasons"))
        if not valid:
            relation = "ai_unavailable"
            label, probability = None, None
        elif region["candidate_presence"] == "unknown":
            relation = "whitening_incomplete_or_unavailable"
        elif region["candidate_presence"] == "detected":
            relation = "both_indicate_possible_wear" if label == "worn" else "whitening_only"
        else:
            relation = "ai_only" if label == "worn" else "neither_indicates_wear"
        if relation in ("whitening_only", "ai_only"):
            reasons.add("wear_whitening_disagreement")
        comparisons[name] = dict(relation=relation, prediction=label, worn_probability=probability,
                                 provisional=True, review_reasons=sorted(reasons))
    valid_count = sum(r["prediction"] is not None for r in comparisons.values())
    return dict(status="available" if valid_count == len(CORNER_NAMES) else "partial" if valid_count else "unavailable", calibrated=False,
                changes_severity=False, regions=comparisons)


def assess_damage_severity(report: dict, config: SeverityConfig = DEFAULT_SEVERITY_CONFIG) -> dict:
    reasons = {"experimental_severity_thresholds", "candidate_masks_not_validated"}
    if report.get("geometry_status") != "supported":
        reasons.add("outer_geometry_needs_review")
    issues = _mapping(report.get("capture_quality")).get("issues")
    if isinstance(issues, list):
        reasons.update("capture_" + issue["code"] for issue in issues
                       if isinstance(issue, dict) and isinstance(issue.get("code"), str))
    else:
        reasons.add("capture_quality_unknown")
    corners = _group(_mapping(_mapping(report.get("whitening")).get("regions")),
                     CORNER_NAMES, config.corner, config, reasons)
    edges = _group(_mapping(_mapping(report.get("edge_whitening")).get("regions")),
                   EDGE_NAMES, config.edge, config, reasons)
    return dict(method=METHOD_VERSION, config=asdict(config), calibrated=False,
                provisional=True, scope="observed_whitening_candidates_only",
                corners=corners, edges=edges,
                ai_comparison=_compare_ai(_mapping(report.get("corner_wear")), corners))
