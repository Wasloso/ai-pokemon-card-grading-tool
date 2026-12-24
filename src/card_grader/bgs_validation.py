"""Joint BGS preview validation on card-level out-of-fold predictions."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from card_grader.centering_calibration import calibrate_centering
from card_grader.edge_calibration import _metrics, calibrate_corners, calibrate_edges

CRITERIA = ("centering", "corners", "edges")
METHODS = ("baseline", "median_loo", "minimum", "limited_uplift", "middle",
           "fixed_minimum", "fixed_limited_uplift", "fixed_middle")


def _rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not {"card_id", *required} <= set(fields) or len(fields) != len(set(fields)):
            raise ValueError(f"Invalid columns in {path.name}")
        seen = set()
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed row in {path.name}")
            row["card_id"] = row["card_id"].strip()
            key = row["card_id"].casefold(), row.get("kind")
            if not key[0] or key in seen:
                raise ValueError(f"Missing or duplicate card in {path.name}")
            seen.add(key)
            yield row


def _check_damage(source, cards):
    fields = ("kind", "subgrade_actual", "estimate_status", "subgrade_estimate")
    seen = set()
    for r in _rows(source, fields):
        key, kind = r["card_id"], r["kind"]
        if key not in cards or kind not in ("corners", "edges"):
            raise ValueError(f"Unexpected damage row for {key}")
        card = cards[key]
        if (float(r["subgrade_actual"]) != float(card[kind + "_actual"])
                or r["estimate_status"] != card[kind + "_status"]
                or r["subgrade_estimate"] != card[kind + "_estimate"]):
            raise ValueError(f"Inconsistent {kind} results for {key}")
        seen.add((key, kind))
    if len(seen) != 2 * len(cards):
        raise ValueError("Missing card or criterion in bgs_damage.csv")


def _predictions(comparison, damage):
    # Refit from this run to prevent stale or in-sample predictions entering the join.
    with TemporaryDirectory() as tmp:
        tables = {}
        for kind, fit, source, field in (
            ("centering", calibrate_centering, comparison, "loo_front_worst"),
            ("corners", calibrate_corners, damage, "vote_damage_ratio"),
            ("edges", calibrate_edges, damage, "loo"),
        ):
            directory = Path(tmp) / kind
            fit(source, directory)
            tables[kind] = {r["card_id"]: float(r[field]) for r in
                            _rows(directory / f"{kind}_loo.csv", (field,))}
        return tables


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
    from card_grader.calibration_dataset import _damage_totals, _region_row
    from card_grader.grading_engine import REGIONS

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


def _grade(value):
    grade = float(value)
    if not 1 <= grade <= 10 or grade * 2 % 1:
        raise ValueError("Invalid BGS grade")
    return grade


def _audit(cards, tables):
    rows = []
    for key, card in cards.items():
        status = card["card_status"]
        if status not in {"estimated", "below_modeled_range", "incomplete"}:
            raise ValueError(f"Invalid card status for {key}")
        row = dict(card_id=key, actual=_grade(card["card_actual"]), status=status,
                   strict_status=card["strict_status"], used_review_preview=card["used_review_preview"],
                   baseline=None, median_loo=None, minimum=None, limited_uplift=None, middle=None,
                   centering_fixed=None, fixed_minimum=None, fixed_limited_uplift=None, fixed_middle=None,
                   below_range_causes=card["below_range_causes"])
        for kind in CRITERIA:
            row[kind + "_actual"] = _grade(card[kind + "_actual"])
            row[kind + "_status"] = card[kind + "_status"]
            row[kind + "_loo"] = tables[kind].get(key)
        if status == "estimated":
            predictions = [row[k + "_loo"] for k in CRITERIA]
            if None in predictions:
                raise ValueError(f"Missing held-out prediction for {key}")
            row["baseline"] = _grade(card["card_estimate"])
            row.update(_combine(predictions))
            # Hold centering at the application's estimate for a paired comparison.
            row["centering_fixed"] = _grade(card["centering_estimate"])
            fixed = _combine([row["centering_fixed"], row["corners_loo"], row["edges_loo"]])
            row.update({"fixed_" + name: grade for name, grade in fixed.items()})
        rows.append(row)
    numeric = [r for r in rows if r["status"] == "estimated"]
    if len(numeric) < 2:
        raise ValueError("Need at least two jointly estimated cards")
    for row in numeric:
        row["median_loo"] = median(r["actual"] for r in numeric if r is not row)
    return rows, numeric


def validate_bgs(source, output, *, metadata=None):
    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError("Choose a new output directory")
    comparison, damage = source / "bgs_comparison.csv", source / "bgs_damage.csv"
    required = {"card_actual", "card_status", "card_estimate", "strict_status",
                "used_review_preview", "below_range_causes"}
    required.update(k + suffix for k in CRITERIA for suffix in ("_actual", "_estimate", "_status"))
    cards = {r["card_id"]: r for r in _rows(comparison, required)}
    _check_damage(damage, cards)
    rows, numeric = _audit(cards, _predictions(comparison, damage))
    metrics = {m: _metrics(numeric, m) for m in METHODS}
    for method in METHODS[2:]:
        delta = [abs(r[method]-r["actual"]) - abs(r["baseline"]-r["actual"]) for r in numeric]
        metrics[method].update(improved=sum(d < 0 for d in delta), tied=delta.count(0),
                               worse=sum(d > 0 for d in delta))
    below = {}
    for kind in ("card", *CRITERIA):
        prefix = "" if kind == "card" else kind + "_"
        group = [r for r in rows if r[prefix + "status"] == "below_modeled_range"]
        below[kind] = dict(total=len(group), actual_ge_7=[
            r["card_id"] for r in group if r[prefix + "actual"] >= 7])
    report = dict(method="bgs_joint_loo_v1", experimental=True, surface_in_prediction=False,
                  features=dict(centering="front_worst", centering_fixed="centering_estimate",
                                corners="damage_ratio",
                                edges="median_of_three_edge_votes"),
                  counts=dict(Counter(r["status"] for r in rows)),
                  strict_counts=dict(Counter(r["strict_status"] for r in rows)),
                  validation=metrics, below_range=below)
    # Optional reference-only diagnostic, after every prediction is frozen.
    if metadata is not None:
        refs = {r["card_id"]: r for r in _rows(Path(metadata), ("grade", "surface", *CRITERIA))}
        for row in rows:
            ref = refs.get(row["card_id"])
            if (not ref or _grade(ref["grade"]) != row["actual"]
                    or any(_grade(ref[k]) != row[k+"_actual"] for k in CRITERIA)):
                raise ValueError(f"Metadata mismatch for {row['card_id']}")
            row["surface_reference"] = _grade(ref["surface"]) if ref["surface"].strip() else None
        known = [r for r in numeric if r["surface_reference"] is not None]
        report["surface_diagnostic"] = dict(known=len(known), lower_than_minimum=[
            r["card_id"] for r in known if r["surface_reference"] < r["minimum"]])
    output.mkdir(parents=True, exist_ok=False)
    with (output / "joint_loo.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "joint_validation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report
