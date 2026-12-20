"""Prepare labeled measurements for future calibration; never change the grade rules.

Input: CSV manifest with one row per capture/session and real numeric grade.
Report paths are resolved relative to the manifest. A paired export or two
single-side exports are supported. Output is a new directory of CSV tables.
Labels and physical-card group IDs are supplied by the dataset curator, not
inferred or verified by this tool.
"""
from argparse import ArgumentParser
from collections import Counter
import csv
import hashlib
import json
from math import isfinite
from pathlib import Path

from card_grader.grading_engine import REGIONS, estimate_grades, reports_from_payload
from card_grader.grading_standards import DEFAULT_GRADING_STANDARDS

VERSION = "grading_calibration_dataset_v1"
MANIFEST_COLUMNS = (
    "sample_id", "card_id", "grader", "actual_grade", "grade_reference",
    "report_path", "second_report_path", "capture_source", "split", "grade_label",
)
REQUIRED_COLUMNS = ("sample_id", "card_id", "grader", "actual_grade",
                    "grade_reference", "report_path", "capture_source")
SPLITS = ("train", "valid", "test")
CAPTURE_SOURCES = ("raw", "slab", "unknown")
METRICS = (
    "analysis_area_mm2", "evaluated_area_mm2", "coverage", "damage_area_mm2",
    "damage_ratio", "largest_component_mm2", "damaged_length_mm",
    "max_damage_depth_mm", "component_count",
)
IDENTITY = ("sample_id", "card_id", "split", "grader", "actual_grade", "capture_source")
CARD_FIELDS = IDENTITY + (
    "grade_reference", "grade_label", "actual_grade_in_project_scale",
    "report_path", "second_report_path", "face_count", "missing_sides",
    "measurements_complete", "edited_measurements", "baseline_status",
    "baseline_grade", "baseline_minus_actual", "baseline_centering_grade",
    "baseline_corners_grade", "baseline_edges_grade", "baseline_blockers",
    "engine_method", "standards_version",
)
FACE_FIELDS = ("sample_id", "side", "report_sha256", "geometry_status", "geometry_source",
               "centering_status", "centering_method", "centering_source",
               "horizontal_worst_pct", "vertical_worst_pct", "centering_worst_pct",
               "horizontal_ratio_json", "vertical_ratio_json",
               "capture_issues_json", "capture_metrics_json", "severity_method",
               "severity_config_json", "review_reasons_json",
               "baseline_status", "baseline_grade", "baseline_centering_grade",
               "baseline_corners_grade", "baseline_edges_grade")
REGION_FIELDS = ("sample_id", "side", "kind", "region", "measurement_variant",
                 "measurement_source", "detector_method", "detector_status",
                 "metrics_method", "metrics_status", "metrics_complete",
                 "severity_status", "observed_level", "micro_sampling_supported",
                 "candidate_pixels", "whitening_ratio", "boundary_fit_status",
                 "pixel_area_range_json", "components_json", "review_reasons_json") + METRICS


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":"))


def _hash(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _number(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _split(card_id, seed):
    # Stable across platforms, input order and future additions. Never split
    # captures of the same physical card independently.
    value = int(_hash([seed, card_id.casefold()])[:16], 16) / 2**64
    return "train" if value < .70 else "valid" if value < .85 else "test"


def _rows(manifest, seed):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if (not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames)
                or not set(REQUIRED_COLUMNS) <= set(reader.fieldnames)):
            raise ValueError("Manifest is missing required columns or has duplicate headers: "
                             + ", ".join(REQUIRED_COLUMNS))
        rows, samples, groups, labels = [], set(), {}, {}
        for raw in reader:
            line = reader.line_num
            try:
                if None in raw or any(v is None for v in raw.values()):
                    raise ValueError("Wrong number of CSV fields")
                row = {key: raw.get(key, "").strip() for key in MANIFEST_COLUMNS}
                if not any(row.values()):
                    continue
                if any(not row[key] for key in REQUIRED_COLUMNS):
                    raise ValueError("Required fields must not be empty")
                if row["sample_id"] in samples:
                    raise ValueError("Duplicate sample_id")
                samples.add(row["sample_id"])
                row["grader"] = row["grader"].upper()
                if row["grader"] not in ("PSA", "BGS", "CGC"):
                    raise ValueError("grader must be PSA, BGS or CGC")
                grade = float(row["actual_grade"])
                if not isfinite(grade) or not 1 <= grade <= 10 or grade * 2 % 1:
                    raise ValueError("actual_grade must be numeric, between 1 and 10 in half steps")
                # Preserve dataset ground truth independently of the project's
                # intentionally restricted output grid.
                row["actual_grade"] = grade
                if row["capture_source"] not in CAPTURE_SOURCES:
                    raise ValueError("capture_source must be raw, slab or unknown")
                group = row["card_id"].casefold()
                if row["split"] and row["split"] not in SPLITS:
                    raise ValueError("split must be train, valid, test or empty")
                if row["split"]:
                    previous = groups.setdefault(group, row["split"])
                    if previous != row["split"]:
                        raise ValueError("Physical card assigned to multiple splits")
                label_key = (group, row["grader"])
                previous = labels.setdefault(label_key, grade)
                if previous != grade:
                    raise ValueError("Conflicting grades for the same card and grader")
                rows.append((line, row))
            except ValueError as exc:
                raise ValueError(f"Manifest line {line}: {exc}") from exc
    if not rows:
        raise ValueError("Manifest contains no samples")
    for _, row in rows:
        group = row["card_id"].casefold()
        row["split"] = groups.get(group, _split(group, seed))
    return rows


def _load_reports(manifest, row):
    reports = []
    for field in ("report_path", "second_report_path"):
        if not row[field]:
            continue
        path = manifest.parent / row[field]
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        reports.extend(reports_from_payload(payload))
    # estimate_grades performs duplicate-side and side-name validation.
    return reports


def _grade_fields(result):
    fields = {"baseline_status": result["status"], "baseline_grade": result["grade"]}
    for kind in ("centering", "corners", "edges"):
        fields[f"baseline_{kind}_grade"] = result.get("criteria", {}).get(kind, {}).get("grade")
    return fields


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


def _face_rows(sample, report, observation, grade):
    side = report["card_side"]
    severity = _mapping(report.get("damage_severity"))
    centering = _mapping(report.get("centering"))
    measured = observation["observations"]["centering"]
    quality = _mapping(report.get("capture_quality"))
    face = dict(sample_id=sample, side=side, report_sha256=_hash(report),
                geometry_status=report.get("geometry_status"),
                geometry_source=report.get("geometry_source"),
                centering_status=measured["status"],
                centering_method=centering.get("method"),
                centering_source=measured["measurement_source"],
                horizontal_worst_pct=measured["horizontal"],
                vertical_worst_pct=measured["vertical"],
                centering_worst_pct=measured["worst"],
                horizontal_ratio_json=_json(centering.get("horizontal")),
                vertical_ratio_json=_json(centering.get("vertical")),
                capture_issues_json=_json(quality.get("issues")),
                capture_metrics_json=_json(quality.get("metrics")),
                severity_method=severity.get("method"),
                severity_config_json=_json(severity.get("config")),
                review_reasons_json=_json(observation["review_reasons"]),
                **_grade_fields(grade))
    regions = []
    for kind, names in REGIONS.items():
        section = _mapping(report.get("whitening" if kind == "corners" else "edge_whitening"))
        severities = _mapping(_mapping(severity.get(kind)).get("regions"))
        for name in names:
            entry = _mapping(_mapping(section.get("regions")).get(name))
            regions.append(_region_row(sample, side, kind, name, section, entry,
                                       _mapping(severities.get(name)), "effective"))
            # The original automatic measurements are separate from the
            # effective mask. Never attach the revised severity to them.
            automatic = _mapping(entry.get("automatic_measurement"))
            if automatic:
                regions.append(_region_row(sample, side, kind, name, section,
                                           automatic, {}, "automatic_snapshot"))
    return face, regions


def prepare_dataset(manifest: Path, output: Path, *, seed: int = 42):
    """Write joined tables. Incomplete readings remain explicit, never zero."""
    manifest, output = Path(manifest), Path(output)
    if output.exists():
        raise ValueError("Output directory already exists; choose a fresh directory")
    rows = _rows(manifest, seed)
    cards, faces, regions = [], [], []
    report_groups = {}
    supported = {g.grader: {rule.grade for rule in g.rules}
                 for g in DEFAULT_GRADING_STANDARDS.graders}
    for line, row in rows:
        try:
            reports = _load_reports(manifest, row)
            estimate = estimate_grades(*reports)
            grader = estimate["graders"][row["grader"]]
            result = grader["card"]
            local_faces, local_regions = [], []
            for report in sorted(reports, key=lambda report: report["card_side"] != "front"):
                side = report["card_side"]
                face, entries = _face_rows(row["sample_id"], report,
                                           estimate["observations"][side], grader["faces"][side])
                digest = face["report_sha256"]
                group = row["card_id"].casefold()
                if report_groups.setdefault(digest, group) != group:
                    raise ValueError("Identical face report assigned to different physical cards")
                local_faces.append(face)
                local_regions.extend(entries)
            effective = [r for r in local_regions if r["measurement_variant"] == "effective"]
            complete = (len(local_faces) == 2
                        and all(f["centering_status"] == "measured" for f in local_faces)
                        and len(effective) == 16
                        and all(r["metrics_complete"] for r in effective))
            edited = (any(f["centering_source"] == "manual" or f["geometry_source"] == "manual"
                          for f in local_faces)
                      or any(r["measurement_source"] == "manual" for r in effective))
            card = {key: row[key] for key in IDENTITY + (
                "grade_reference", "grade_label", "report_path", "second_report_path")}
            card.update(actual_grade_in_project_scale=row["actual_grade"] in supported[row["grader"]],
                        face_count=len(local_faces), missing_sides=_json(estimate["missing_sides"]),
                        measurements_complete=complete, edited_measurements=edited,
                        baseline_minus_actual=(result["grade"] - row["actual_grade"]
                                               if result["grade"] is not None else None),
                        baseline_blockers=_json(result["blockers"]),
                        engine_method=estimate["method"], standards_version=estimate["standards_version"],
                        **_grade_fields(result))
            cards.append(card)
            faces.extend(local_faces)
            regions.extend(local_regions)
        except (ValueError, OSError) as exc:
            raise ValueError(f"Manifest line {line}, sample {row['sample_id']}: {exc}") from exc

    summary = dict(version=VERSION, seed=seed, calibrated=False,
                   label_verification="provided_by_manifest_not_verified",
                   surface_evaluated=False,
                   samples=len(cards), physical_cards=len({c["card_id"].casefold() for c in cards}),
                   faces=len(faces), region_rows=len(regions),
                   measurements_complete=sum(c["measurements_complete"] for c in cards),
                   edited_samples=sum(c["edited_measurements"] for c in cards),
                   out_of_project_scale=sum(not c["actual_grade_in_project_scale"] for c in cards),
                   samples_by_split=dict(Counter(c["split"] for c in cards)),
                   samples_by_capture_source=dict(Counter(c["capture_source"] for c in cards)),
                   baseline_status_counts=dict(Counter(c["baseline_status"] for c in cards)),
                   labels_by_grader={g: dict(Counter(format(c["actual_grade"], "g")
                                                    for c in cards if c["grader"] == g))
                                     for g in supported})
    # Validate all inputs before creating any files. Exclusive creation also
    # prevents accidentally overwriting prior experiments or source reports.
    output.mkdir(parents=True, exist_ok=False)
    for name, fields, table in (("cards.csv", CARD_FIELDS, cards),
                                ("faces.csv", FACE_FIELDS, faces),
                                ("regions.csv", REGION_FIELDS, regions)):
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(table)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        summary = prepare_dataset(args.manifest, args.output, seed=args.seed)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
