"""Frozen BGS comparison used by the API."""
from statistics import median


def _combine(grades):
    low, middle, _ = sorted(grades)
    return dict(minimum=low, limited_uplift=min(middle, low + .5), middle=middle)


# Frozen 38.19 / 38.18 full fits, 32 eligible pairs per criterion.
# Both models have two bins (9 and 8). Do not use the training labels at runtime.
_EDGE_LIMITS = {"component_count": 7.0, "damaged_length_mm": 2.0604508121689236,
                "damage_area_mm2": 0.2882700616022562}
_CORNER_RATIO = 0.0011555028920792027


def paired_preview(reports, grades):
    """Separate experimental comparison. Never substitute for a missing grade."""
    from card_grader.grading.measurements import _damage_totals, _region_row
    from card_grader.grading.grading_engine import REGIONS

    if grades["missing_sides"] or grades["severity_version"] != "experimental_v2":
        return None
    strict = grades["graders"]["BGS"]["card"]
    estimate = strict.get("review_preview", strict)
    if estimate["status"] != "estimated":
        return None
    totals = {}
    faces = {r["card_side"]: r for r in reports}
    if set(faces) != {"front", "back"}:
        return None
    for kind, names in REGIONS.items():
        rows = []
        for side in ("front", "back"):
            section = faces[side].get("whitening" if kind == "corners" else "edge_whitening")
            if not isinstance(section, dict) or not isinstance(section.get("regions"), dict):
                return None
            for name in names:
                entry = section["regions"].get(name)
                if not isinstance(entry, dict) or entry.get("status") != "measured":
                    return None
                row = _region_row("", side, kind, name, section, entry, {}, "effective")
                if not row["metrics_complete"]:
                    return None
                row["longest_component_mm"] = None  # Not used by this model.
                rows.append(row)
        totals[kind] = _damage_totals(rows)
    edges = totals["edges"]
    if (edges["component_count"] == 0) != (edges["damaged_length_mm"] == 0):
        return None
    edge_grade = median(9 if edges[k] <= limit else 8 for k, limit in _EDGE_LIMITS.items())
    corner_grade = 9 if totals["corners"]["damage_ratio"] <= _CORNER_RATIO else 8
    centering = estimate["criteria"]["centering"]["grade"]
    return dict(method="fixed_centering_v1", centering=centering, corners=corner_grade,
                edges=edge_grade, grade=_combine([centering, corner_grade, edge_grade])["limited_uplift"])
