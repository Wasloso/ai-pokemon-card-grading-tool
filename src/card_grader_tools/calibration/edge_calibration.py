"""Experimental BGS edge and corner thresholds. Does not modify the grading engine."""
from collections import Counter
import csv
from math import isfinite
from pathlib import Path
import json
from statistics import mean, median

from card_grader.grading.grading_standards import DEFAULT_GRADING_STANDARDS

GRADES = tuple(rule.grade for rule in DEFAULT_GRADING_STANDARDS.for_grader("BGS").rules)
FEATURES = ("component_count", "damaged_length_mm", "damage_area_mm2")
# Front and back contribute four corner regions each.
CORNER_FEATURES = ("affected_regions", "damage_ratio", "component_count")
MIN_SUPPORT = 4


def _fit(pairs):
    """Minimum absolute loss, non-increasing grades, never split tied measurements."""
    ordered = sorted(pairs)
    n = len(ordered)
    if n < MIN_SUPPORT:
        raise ValueError("Too few training cards")
    # DP state is indexed by the end of the last bin and its grade.
    # Among equal losses prefer fewer bins, then the lower grade.
    previous = {}
    for grade in GRADES:
        costs = [0.]
        for _, actual in ordered:
            costs.append(costs[-1] + abs(grade - actual))
        current = {}
        for end in range(MIN_SUPPORT, n + 1):
            if end < n and ordered[end - 1][0] == ordered[end][0]:
                continue
            best = (costs[end], 1, ((grade, end),))
            for start, (loss, bins, path) in previous.items():
                if end - start >= MIN_SUPPORT:
                    best = min(best, (loss + costs[end] - costs[start],
                                      bins + 1, path + ((grade, end),)))
            current[end] = min(best, previous.get(end, best))
        previous = current
    result, start = [], 0
    for grade, end in previous[n][2]:
        high = ordered[end-1][0]
        limit = high + (ordered[end][0] - high) / 2 if end < n else None
        result.append(dict(grade=grade, max_inclusive=limit, support=end-start))
        start = end
    return result


def _models(cards, features):
    return {key: _fit([(card[key], card["actual"]) for card in cards]) for key in features}


def _predict(models, measurements, features):
    """Median vote on a complete, in-range BGS preview."""
    votes = {key: next(b["grade"] for b in models[key]
                       if b["max_inclusive"] is None or measurements[key] <= b["max_inclusive"])
             for key in features}
    return median(votes.values()), votes


def predict_edges(models, measurements):
    return _predict(models, measurements, FEATURES)


def predict_corners(models, measurements):
    return _predict(models, measurements, CORNER_FEATURES)


def _read(source, kind, features):
    cards, seen, excluded = [], set(), []
    with Path(source).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        required = {"card_id", "kind", "metrics_complete", "complete_regions",
                    "subgrade_actual", "estimate_status", "subgrade_estimate", *features}
        if not required.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError("Expected bgs_damage.csv from the paired BGS export")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed row on line {reader.line_num}")
            if row["kind"] in {"edges", "corners"} and row["kind"] != kind:
                continue
            card = row["card_id"].strip()
            if row["kind"] != kind or not card or card.casefold() in seen:
                raise ValueError(f"Invalid or duplicate {kind} row on line {reader.line_num}")
            seen.add(card.casefold())
            actual = float(row["subgrade_actual"])
            if not 1 <= actual <= 10 or actual * 2 % 1:
                raise ValueError(f"Invalid subgrade for {card}")
            status = row["estimate_status"]
            if row["metrics_complete"] not in ("True", "False"):
                raise ValueError(f"Invalid completeness flag for {card}")
            if row["metrics_complete"] == "False" or status in ("incomplete", "below_modeled_range"):
                reason = "incomplete" if row["metrics_complete"] == "False" else status
                excluded.append(dict(card_id=card, reason=reason, actual=actual))
                continue
            if status != "estimated" or row["complete_regions"] != "8":
                raise ValueError(f"Invalid paired evaluation for {card}")
            baseline = float(row["subgrade_estimate"])
            values = {k: float(row[k]) for k in features}
            count = values["component_count"]
            if (baseline not in GRADES or not count.is_integer()
                    or any(not isfinite(v) or v < 0 for v in values.values())
                    or any((count == 0) != (v == 0) for v in values.values())):
                raise ValueError(f"Inconsistent {kind} measurements for {card}")
            if kind == "corners":
                affected = values["affected_regions"]
                if (not affected.is_integer() or affected > min(8, count)
                        or values["damage_ratio"] > 1):
                    raise ValueError(f"Inconsistent corner measurements for {card}")
            cards.append(dict(card_id=card, baseline=baseline, actual=actual, **values))
    if len(cards) <= MIN_SUPPORT:
        raise ValueError("Need at least five complete numeric estimates for leave-one-out")
    return cards, excluded


def _metrics(rows, field):
    errors = [r[field] - r["actual"] for r in rows]
    return dict(n=len(rows), mae=mean(map(abs, errors)), bias=mean(errors),
                exact=errors.count(0), within_half=sum(abs(e) <= .5 for e in errors),
                within_one=sum(abs(e) <= 1 for e in errors))


def compare_measurements(cards, columns, reference):
    """Leave a whole card out, including during selection of the single best feature.

    Columns must be complete on a common cohort. The reference reproduces
    the 38.23 recipe, refitting its thresholds inside each outer split.
    """
    if len(cards) < MIN_SUPPORT + 2 or not set(reference).issubset(columns):
        raise ValueError("Need six paired cards and the reference features")
    if len({c["card_id"].casefold() for c in cards}) != len(cards):
        raise ValueError("Duplicate card in damage comparison")
    for c in cards:
        if any(not isfinite(c[k]) or c[k] < 0 for k in columns):
            raise ValueError("Invalid damage measurement")
    n = len(cards)
    losses = [{key: 0. for key in columns} for _ in cards]
    # One fit per unordered pair suffices for both possible inner/outer orders.
    for i in range(n):
        for j in range(i):
            train = [c for k, c in enumerate(cards) if k != i and k != j]
            models = _models(train, columns)
            for outer, inner in ((i, j), (j, i)):
                _, votes = _predict(models, cards[inner], columns)
                for key, vote in votes.items():
                    losses[outer][key] += abs(vote - cards[inner]["actual"])
    folds = []
    for i, card in enumerate(cards):
        models = _models(cards[:i] + cards[i+1:], columns)
        _, votes = _predict(models, card, columns)
        # Stable tie break by declared column order, never by held-out error.
        selected = min(columns, key=losses[i].get)
        folds.append(dict(card_id=card["card_id"], actual=card["actual"],
                          reference=median(votes[key] for key in reference),
                          selected=selected, nested=votes[selected], **votes))
    scores = {}
    for key in ("reference", "nested", *columns):
        delta = [abs(r[key] - r["actual"]) - abs(r["reference"] - r["actual"]) for r in folds]
        scores[key] = dict(**_metrics(folds, key), improved=sum(d < 0 for d in delta),
                           tied=delta.count(0), worse=sum(d > 0 for d in delta))
    return dict(scores=scores, folds=folds)


def calibrate_edges(source, output):
    return _calibrate(source, output, "edges", FEATURES)


def calibrate_corners(source, output):
    return _calibrate(source, output, "corners", CORNER_FEATURES)


def _calibrate(source, output, kind, features):
    output = Path(output)
    if output.exists():
        raise ValueError("Choose a new output directory")
    cards, excluded = _read(source, kind, features)
    rows = []
    folds = []
    for i, card in enumerate(cards):
        training = cards[:i] + cards[i+1:]
        model = _models(training, features)
        folds.append(dict(held_out=card["card_id"], thresholds=model))
        predicted, votes = _predict(model, card, features)
        center = median(c["actual"] for c in training)
        constant = min(GRADES, key=lambda g: (abs(g - center), g))
        actual = card["actual"]
        rows.append(dict(**card, loo=predicted, median_loo=constant,
                         baseline_abs_error=abs(card["baseline"] - actual),
                         loo_abs_error=abs(predicted - actual),
                         **{"vote_" + k: v for k, v in votes.items()}))
        if kind == "corners":
            rows[-1]["raw_median_loo"] = center
    summary = {k: _metrics(rows, k) for k in ("baseline", "median_loo", "loo")}
    summary["excluded"] = dict(Counter(r["reason"] for r in excluded))
    summary["paired"] = dict(improved=sum(r["loo_abs_error"] < r["baseline_abs_error"] for r in rows),
                             tied=sum(r["loo_abs_error"] == r["baseline_abs_error"] for r in rows),
                             worse=sum(r["loo_abs_error"] > r["baseline_abs_error"] for r in rows))
    if kind == "corners":
        # The project scale skips 8.5. Also show the unconstrained median
        # so a forced tie break cannot artificially favour fitted thresholds.
        summary["raw_median_loo"] = _metrics(rows, "raw_median_loo")
        summary["by_feature"] = {k: _metrics(rows, "vote_" + k) for k in features}
        summary["below_range_actual_ge_7"] = sum(
            r["actual"] >= 7 and r["reason"] == "below_modeled_range" for r in excluded)
    full = _models(cards, features)
    # Compare grading functions without counting changes to bin sizes.
    def signature(model):
        return tuple((b["grade"], b["max_inclusive"]) for b in model)

    summary["folds_differing_from_full_fit"] = {
        k: sum(signature(f["thresholds"][k]) != signature(full[k]) for f in folds)
        for k in features
    }
    summary["loo_grade_counts"] = dict(Counter(r["loo"] for r in rows))
    report = dict(method=f"bgs_{kind}_monotone_median_v1", experimental=True,
                  scope=f"complete_paired_numeric_{kind[:-1]}_previews_only", grades=GRADES,
                  min_bin_support=MIN_SUPPORT, validation=summary, excluded_cards=excluded,
                  full_fit=full, folds=folds)
    output.mkdir(parents=True, exist_ok=False)
    with (output / f"{kind}_loo.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / f"{kind}_thresholds.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                                  encoding="utf-8")
    return summary
