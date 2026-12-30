"""Shared measurement aggregation for grading and offline calibration."""
import json
from math import isfinite

METRICS = (
    "analysis_area_mm2", "evaluated_area_mm2", "coverage", "damage_area_mm2",
    "damage_ratio", "largest_component_mm2", "damaged_length_mm",
    "max_damage_depth_mm", "component_count",
)


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":"))


def _number(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _region_row(sample, side, kind, name, section, entry, severity, variant):
    metrics = _mapping(entry.get("damage_metrics"))
    values = {key: metrics.get(key) if _number(metrics.get(key)) else None for key in METRICS}
    required = ("analysis_area_mm2", "evaluated_area_mm2", "coverage",
                "damage_area_mm2", "damage_ratio", "largest_component_mm2",
                "max_damage_depth_mm", "component_count")
    if kind == "edges":
        required += ("damaged_length_mm",)
    complete = (metrics.get("method") == "projected_native_pixels_v1"
                and metrics.get("status") == "measured"
                and all(values[k] is not None for k in required)
                and 1 - 1e-9 <= values["coverage"] <= 1 + 1e-9
                and values["analysis_area_mm2"] > 0
                and values["evaluated_area_mm2"] > 0
                and values["largest_component_mm2"] <= values["damage_area_mm2"] + 1e-12
                and values["damage_area_mm2"] <= values["evaluated_area_mm2"] + 1e-12
                and values["damage_ratio"] <= 1 + 1e-9
                and type(values["component_count"]) is int
                and (values["component_count"] == 0) == (values["damage_area_mm2"] == 0))
    return dict(sample_id=sample, side=side, kind=kind, region=name,
                measurement_variant=variant,
                measurement_source=entry.get("measurement_source", "automatic_or_unspecified")
                if entry else "unknown",
                detector_method=entry.get("method", section.get("method")),
                detector_status=entry.get("status", "unavailable"),
                metrics_method=metrics.get("method"),
                metrics_status=metrics.get("status", "unavailable"),
                metrics_complete=complete,
                severity_status=severity.get("status"),
                observed_level=severity.get("observed_level"),
                micro_sampling_supported=severity.get("micro_sampling_supported"),
                candidate_pixels=entry.get("candidate_pixels"),
                whitening_ratio=entry.get("whitening_ratio"),
                boundary_fit_status=_mapping(entry.get("boundary_fit")).get("status"),
                pixel_area_range_json=_json(metrics.get("evaluated_pixel_area_mm2_range")),
                components_json=_json(metrics.get("components")),
                review_reasons_json=_json({
                    "detector": entry.get("review_reasons", []),
                    "metrics": metrics.get("review_reasons", []),
                    "severity": severity.get("review_reasons", []),
                }), **values)


def _damage_totals(rows):
    """Aggregate only complete regions. Count components within their own ROI."""
    complete = sum(row["metrics_complete"] for row in rows)
    totals = dict(complete_regions=complete, metrics_complete=complete == len(rows))
    totals.update(dict.fromkeys((*METRICS, "affected_regions", "longest_component_mm")))
    if complete != len(rows):
        return totals
    for key in ("analysis_area_mm2", "evaluated_area_mm2", "damage_area_mm2", "component_count"):
        totals[key] = sum(row[key] for row in rows)
    totals["coverage"] = totals["evaluated_area_mm2"] / totals["analysis_area_mm2"]
    totals["damage_ratio"] = totals["damage_area_mm2"] / totals["evaluated_area_mm2"]
    totals["affected_regions"] = sum(row["component_count"] > 0 for row in rows)
    for key in ("largest_component_mm2", "max_damage_depth_mm"):
        totals[key] = max(row[key] for row in rows)
    if rows[0]["kind"] == "edges":
        totals["damaged_length_mm"] = sum(row["damaged_length_mm"] for row in rows)
        if all(row["longest_component_mm"] is not None for row in rows):
            totals["longest_component_mm"] = max(row["longest_component_mm"] for row in rows)
    return totals
