"""Experimental, paired BGS centering calibration. No changes to grading rules."""
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import correlation, median

from card_grader_tools.calibration.edge_calibration import GRADES, MIN_SUPPORT, _fit, _metrics

SIDES = ("front", "back")
AXES = {"horizontal": ("left", "right"), "vertical": ("top", "bottom")}
RATIOS = tuple(f"{s}_{name}_pct" for s in SIDES for pair in AXES.values() for name in pair)
FEATURES = tuple(f"{s}_{axis}" for s in SIDES for axis in (*AXES, "worst")) + (
    "both_worst", "mean_of_worst",
)


def _read(source):
    cards, excluded, seen = [], [], set()
    with Path(source).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        required = {"card_id", "centering_actual", "centering_estimate", "centering_status",
                    "front_centering_status", "back_centering_status", "used_review_preview", *RATIOS}
        if len(set(fields)) != len(fields) or not required.issubset(fields):
            raise ValueError("Regenerate bgs_comparison.csv using --bgs-metadata (38.20 or newer)")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed row on line {reader.line_num}")
            key = row["card_id"].strip()
            if not key or key.casefold() in seen:
                raise ValueError(f"Missing or duplicate card on line {reader.line_num}")
            seen.add(key.casefold())
            actual = float(row["centering_actual"])
            if not 1 <= actual <= 10 or actual * 2 % 1:
                raise ValueError(f"Invalid BGS centering label for {key}")
            status = row["centering_status"]
            if status not in {"estimated", "incomplete", "below_modeled_range"}:
                raise ValueError(f"Invalid centering status for {key}")
            faces = {s: row[s + "_centering_status"] for s in SIDES}
            if status != "estimated" or any(v != "measured" for v in faces.values()):
                excluded.append(dict(card_id=key, actual=actual, status=status, faces=faces))
                continue
            baseline = float(row["centering_estimate"])
            if baseline not in GRADES or row["used_review_preview"] not in ("True", "False"):
                raise ValueError(f"Invalid centering preview for {key}")
            card = dict(card_id=key, actual=actual, baseline=baseline,
                        used_review_preview=row["used_review_preview"] == "True")
            for side in SIDES:
                for axis, pair in AXES.items():
                    names = [f"{side}_{name}_pct" for name in pair]
                    values = [float(row[name]) for name in names]
                    if (not all(isfinite(x) and 0 <= x <= 100 for x in values)
                            or not isclose(sum(values), 100, abs_tol=.021)):
                        raise ValueError(f"Invalid {side} {axis} ratio for {key}")
                    card.update(zip(names, values))
                    card[f"{side}_{axis}"] = max(values)
                card[f"{side}_worst"] = max(card[f"{side}_{axis}"] for axis in AXES)
            front, back = card["front_worst"], card["back_worst"]
            card.update(both_worst=max(front, back), mean_of_worst=(front + back) / 2)
            cards.append(card)
    if len(cards) <= MIN_SUPPORT:
        raise ValueError("Need at least five cards with complete paired ratios and numeric estimates")
    return cards, excluded


def _fit_all(cards):
    return {key: _fit([(c[key], c["actual"]) for c in cards]) for key in FEATURES}


def calibrate_centering(source, output):
    """Compare fixed axis and face summaries without choosing a winner on test data."""
    output = Path(output)
    if output.exists():
        raise ValueError("Choose a new output directory")
    cards, excluded = _read(source)
    rows, folds = [], []
    for i, card in enumerate(cards):
        training = cards[:i] + cards[i+1:]
        models = _fit_all(training)
        folds.append(dict(held_out=card["card_id"], thresholds=models))
        row = dict(card, median_loo=median(c["actual"] for c in training))
        for key, bins in models.items():
            row["loo_" + key] = next(b["grade"] for b in bins
                                     if b["max_inclusive"] is None or card[key] <= b["max_inclusive"])
        rows.append(row)
    summary = {k: _metrics(rows, k) for k in ("baseline", "median_loo")}
    grades = [r["actual"] for r in rows]
    for key in FEATURES:
        values = [r[key] for r in rows]
        rho = (correlation(values, grades, method="ranked")
               if len(set(values)) > 1 and len(set(grades)) > 1 else None)
        summary[key] = dict(**_metrics(rows, "loo_" + key), spearman_rho=rho)
    report = dict(method="bgs_centering_monotone_v1", experimental=True,
                  scope="complete_paired_numeric_centering_previews_only",
                  units="larger share of each border pair in percent",
                  grades=GRADES, min_bin_support=MIN_SUPPORT,
                  preview_count=sum(c["used_review_preview"] for c in cards),
                  validation=summary, excluded_cards=excluded, full_fit=_fit_all(cards), folds=folds)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "centering_loo.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "centering_thresholds.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return summary
