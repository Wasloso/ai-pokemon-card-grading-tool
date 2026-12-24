"""Prepare labeled measurements for future calibration; never change the grade rules.

With --bgs-metadata, compare paired photos and labels in bgs_comparison.csv.
With --bgs-damage, compute rank correlations from existing measurements.
Otherwise use a CSV manifest with one row per capture/session and real numeric grade.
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
from random import Random
from statistics import correlation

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


def _bgs_blocker(blocker, reports):
    """Attach the physical measurements behind a failed rule, if available."""
    name, kind = blocker.get("region"), blocker.get("criterion")
    if not name or kind not in REGIONS:
        return blocker
    face = reports[blocker["side"]]
    detail = face["damage_severity"][kind]["regions"][name]
    section = "edge_whitening" if kind == "edges" else "whitening"
    region = _mapping(_mapping(face.get(section)).get("regions")).get(name, {})
    components = _mapping(region.get("damage_metrics")).get("components") or []
    lengths = [c["length_mm"] for c in components if _number(c.get("length_mm"))]
    return dict(blocker, limiting_metrics=detail.get("limiting_metrics"),
                measurements=detail.get("measurements"),
                longest_component_mm=max(lengths, default=None),
                boundary_fit=_mapping(region.get("boundary_fit")).get("status"),
                slab_excluded_pixels=region.get("slab_artifact_excluded_pixels"))


def _bgs_label(value, kind):
    grade = float(value)
    if not 1 <= grade <= 10 or grade * 2 % 1:
        raise ValueError(f"Invalid BGS {kind} label")
    return grade


def compare_bgs_reports(reports, labels):
    """Join labels only after inference. Keep strict and preview results distinct."""
    strict = (estimate_grades(*reports)["graders"]["BGS"]["card"] if reports else
              dict(status="incomplete", grade=None, blockers=[
                  dict(code="missing_card_side", side=s) for s in ("front", "back")]))
    preview = strict.get("review_preview", strict)
    faces = {report["card_side"]: report for report in reports}
    result = dict(card_id=labels["card_id"], strict_status=strict["status"],
                  strict_grade=strict["grade"], used_review_preview=preview is not strict,
                  waived_flags=_json(preview.get("waived", [])))
    for kind in ("card", "centering", "corners", "edges"):
        actual = _bgs_label(labels["grade" if kind == "card" else kind], kind)
        prediction = preview if kind == "card" else preview.get("criteria", {}).get(kind, {})
        grade = prediction.get("grade")
        result[kind + "_actual"] = actual
        result[kind + "_status"] = prediction.get("status", "incomplete")
        result[kind + "_estimate"] = grade
        result[kind + "_delta"] = grade - actual if grade is not None else None
    # Preserve the measured ratios, including any available axis of a partial face.
    for side in ("front", "back"):
        centering = _mapping(faces.get(side, {}).get("centering"))
        result[side + "_centering_status"] = centering.get("status", "missing")
        for axis, names in (("horizontal", ("left", "right")), ("vertical", ("top", "bottom"))):
            pair = centering.get(axis)
            for i, name in enumerate(names):
                result[f"{side}_{name}_pct"] = (
                    pair[i] if isinstance(pair, (list, tuple)) and len(pair) == 2 else None
                )
    # For a numeric estimate blockers describe the next higher grade.
    failures = [_bgs_blocker(b, faces) for b in preview["blockers"]]
    result["below_range_causes"] = " | ".join(
        " ".join((b["side"], b["criterion"], b.get("region", ""),
                  ",".join(b.get("limiting_metrics") or [b["code"]])))
        for b in failures if preview["status"] == "below_modeled_range"
    )
    result["blockers"] = _json(failures)
    return result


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


def _bgs_damage_rows(reports, comparison):
    """One paired observation per criterion, plus all expected front/back regions."""
    faces = {report["card_side"]: report for report in reports}
    summaries, regions = [], []
    for kind, names in REGIONS.items():
        identity = dict(card_id=comparison["card_id"], kind=kind)
        summary = dict(**identity, subgrade_actual=comparison[kind + "_actual"],
                       estimate_status=comparison[kind + "_status"],
                       subgrade_estimate=comparison[kind + "_estimate"],
                       strict_card_status=comparison["strict_status"],
                       used_review_preview=comparison["used_review_preview"])
        paired = []
        for side in ("front", "back"):
            face = faces.get(side, {})
            section = _mapping(face.get("whitening" if kind == "corners" else "edge_whitening"))
            severity = _mapping(_mapping(face.get("damage_severity")).get(kind))
            current = []
            for name in names:
                entry = _mapping(_mapping(section.get("regions")).get(name))
                row = _region_row(identity["card_id"], side, kind, name, section, entry,
                                  _mapping(_mapping(severity.get("regions")).get(name)), "effective")
                row["card_id"] = row.pop("sample_id")
                row["geometry_status"] = face.get("geometry_status")
                row["layout"] = _mapping(face.get("layout_assessment")).get("candidate")
                row["reason"] = (entry.get("reason") or section.get("reason")
                                 if face else "outline_missing")
                row["longest_component_mm"] = None
                if kind == "edges" and row["metrics_complete"]:
                    components = _mapping(entry.get("damage_metrics")).get("components")
                    if isinstance(components, list) and len(components) == row["component_count"]:
                        lengths = [_mapping(c).get("length_mm") for c in components]
                        if all(_number(length) for length in lengths):
                            row["longest_component_mm"] = max(lengths, default=0.)
                current.append(row)
            summary.update({side + "_" + key: value
                            for key, value in _damage_totals(current).items()})
            paired.extend(current)
        summary.update(_damage_totals(paired))
        summaries.append(summary)
        regions.extend(paired)
    return summaries, regions


def compare_bgs(metadata, images_root, output, *, review_front=False, review_damage=False, review_boundary=False,
                review_back_boundary=False):
    """Evaluate the paired photo layout of metadata.csv without training on labels."""
    from card_grader.analysis import analyze_card
    from card_grader.geometry import CardOutlineNotFoundError

    if output.exists():
        raise ValueError("Choose a new output directory")
    root = images_root.resolve()
    required = {"card_id", "grade", "centering", "corners", "edges", "front_path", "back_path"}
    rows, seen, certificates, paths = [], set(), set(), set()
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not required <= set(fields) or len(fields) != len(set(fields)):
            raise ValueError("Invalid BGS metadata columns")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Wrong number of fields on line {reader.line_num}")
            row = {k: v.strip() for k, v in row.items()}
            key, cert = row["card_id"].casefold(), row.get("cert_number", "")
            if not key or key in seen or (cert and cert in certificates):
                raise ValueError(f"Missing ID or duplicate BGS card on line {reader.line_num}")
            for kind in ("grade", "centering", "corners", "edges"):
                try:
                    _bgs_label(row[kind], kind)
                except ValueError as exc:
                    raise ValueError(f"Invalid BGS {kind} on line {reader.line_num}") from exc
            seen.add(key)
            certificates.add(cert)
            images = {}
            for side in ("front", "back"):
                path = (root / row[side + "_path"].replace("\\", "/")).resolve()
                if not path.is_relative_to(root) or not path.is_file() or path in paths:
                    raise ValueError(f"Invalid or reused {side} image on line {reader.line_num}")
                paths.add(path)
                images[side] = path
            rows.append((row, images))
    if not rows:
        raise ValueError("No BGS samples")

    if review_front or review_damage or review_back_boundary:
        from tempfile import TemporaryDirectory
    if review_damage or review_boundary or review_back_boundary:
        from card_grader.damage_review import audit_items, write_audit
    audit, boundary, back_boundary = [], [], []
    if review_front:
        from card_grader.front_review import review_items, write_review
    items = []
    comparisons, damage, regions = [], [], []
    for row, images in rows:
        reports, missing = [], []
        for side, path in images.items():
            try:
                options = dict(side=side, whitening_enabled=True, edge_whitening=True)
                if (review_damage or (review_front and side == "front")
                        or (review_back_boundary and side == "back")):
                    with TemporaryDirectory() as tmp:
                        directory = Path(tmp) / side
                        report = analyze_card(path, directory, **options)
                        if review_front and side == "front":
                            items.extend(review_items(row["card_id"], path, directory, report))
                        if review_damage:
                            audit.extend(audit_items(row["card_id"], path, directory, report))
                        if review_back_boundary and side == "back":
                            back_boundary.extend(audit_items(row["card_id"], path, directory, report, boundary=True))
                        reports.append(report)
                else:
                    reports.append(analyze_card(path, None, **options))
                if review_boundary and side == "front":
                    boundary.extend(audit_items(row["card_id"], path, None, reports[-1], boundary=True))
            except CardOutlineNotFoundError:
                missing.append(side)
        try:
            comparison = compare_bgs_reports(reports, row)
        except ValueError as exc:
            raise ValueError(f"Card {row['card_id']}: {exc}") from exc
        comparison["outline_missing"] = ",".join(missing)
        comparisons.append(comparison)
        summaries, entries = _bgs_damage_rows(reports, comparison)
        damage.extend(summaries)
        regions.extend(entries)

    output.mkdir(parents=True, exist_ok=False)
    if review_back_boundary:
        write_audit(output / "back_boundary_review.html", back_boundary, len(rows), boundary=True)
    if review_boundary:
        write_audit(output / "boundary_review.html", boundary, len(rows), boundary=True)
    if review_damage:
        write_audit(output / "damage_review.html", audit, len(rows))
    if review_front:
        write_review(output / "front_review.html", items, len(rows))
    for filename, table in (("bgs_comparison.csv", comparisons), ("bgs_damage.csv", damage),
                            ("bgs_regions.csv", regions)):
        with (output / filename).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return {kind: dict(Counter(r[kind + "_status"] for r in comparisons))
            for kind in ("card", "centering", "corners", "edges")}


_DAMAGE_FEATURES = ("component_count", "affected_regions", "damage_area_mm2",
                    "damage_ratio", "largest_component_mm2", "max_damage_depth_mm")


def _spearman(values, grades):
    # Python 3.12 assigns average ranks to ties, including clean regions.
    if len(values) < 3 or len(set(values)) < 2 or len(set(grades)) < 2:
        return None
    return correlation(values, grades, method="ranked")


def _rank_summary(pairs, seed, draws=2000):
    values = [x for x, _ in pairs]
    grades = [y for _, y in pairs]
    rho = _spearman(values, grades)
    samples = []
    if rho is not None:
        # Resample whole cards, keeping a subgrade paired with its measurements.
        rng = Random(seed)
        for _ in range(draws):
            x, y = zip(*rng.choices(pairs, k=len(pairs)))
            estimate = _spearman(x, y)
            if estimate is not None:
                samples.append(estimate)
    low = high = None
    if len(samples) >= .95 * draws:
        samples.sort()
        low, high = (samples[round(q * (len(samples) - 1))] for q in (.025, .975))
    high_grades = [(x, y) for x, y in pairs if y >= 8.5]
    return dict(n=len(pairs), nonzero=sum(x > 0 for x in values),
                distinct_grades=len(set(grades)), spearman_rho=rho,
                bootstrap_valid=len(samples), bootstrap_draws=draws,
                ci95_low=low, ci95_high=high, n_grade_ge_8_5=len(high_grades),
                rho_grade_ge_8_5=_spearman([x for x, _ in high_grades],
                                          [y for _, y in high_grades]))


def analyze_bgs_damage(source: Path, output: Path, *, seed=42, compare=False):
    """Compare measured damage with BGS subgrades on the same cards across sides."""
    if output.exists():
        raise ValueError("Choose a new output directory")
    groups = {kind: {} for kind in REGIONS}
    seen = set()
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        required = {"card_id", "kind", "metrics_complete", "subgrade_actual"}
        if not required <= set(fields) or len(set(fields)) != len(fields):
            raise ValueError("Invalid BGS damage columns")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed row on line {reader.line_num}")
            card, kind = row["card_id"].strip().casefold(), row["kind"]
            if not card or kind not in groups or (card, kind) in seen:
                raise ValueError(f"Invalid or duplicate card/criterion on line {reader.line_num}")
            seen.add((card, kind))
            if row["metrics_complete"] == "False":
                continue
            if row["metrics_complete"] != "True":
                raise ValueError(f"Invalid completeness flag on line {reader.line_num}")
            grade = _bgs_label(row["subgrade_actual"], kind)
            groups[kind][card] = (row, grade)
    if not seen:
        raise ValueError("No BGS samples")
    results = []
    for kind, cards in groups.items():
        metrics = _DAMAGE_FEATURES
        if kind == "edges":
            metrics += ("damaged_length_mm", "longest_component_mm")
        for side, prefix in (("both", ""), ("front", "front_"), ("back", "back_")):
            for metric in metrics:
                pairs = []
                column = prefix + metric
                for card in sorted(cards):
                    row, grade = cards[card]
                    if column not in row:
                        raise ValueError(f"Missing column {column}")
                    if not row[column].strip():
                        continue
                    value = float(row[column])
                    if not _number(value):
                        raise ValueError(f"Invalid {column} for {card}")
                    pairs.append((value, grade))
                results.append(dict(kind=kind, side=side, metric=metric,
                                    complete_cards=len(cards), seed=seed,
                                    **_rank_summary(pairs, seed)))
    if compare:
        from card_grader.edge_calibration import CORNER_FEATURES, FEATURES, _read, compare_measurements
        comparisons = {}
        for kind, features in (("corners", CORNER_FEATURES), ("edges", FEATURES)):
            eligible, _ = _read(source, kind, features)
            cards = sorted(eligible, key=lambda c: c["card_id"].casefold())
            candidates = [r for r in results if r["kind"] == kind]
            columns = []
            for result in candidates:
                prefix = "" if result["side"] == "both" else result["side"] + "_"
                column = prefix + result["metric"]
                values = [groups[kind][c["card_id"].casefold()][0][column] for c in cards]
                # Drop an optional feature rather than comparing unequal cohorts.
                if all(v.strip() for v in values):
                    columns.append(column)
                    for card, value in zip(cards, values):
                        card[column] = float(value)
            reference = ("damage_ratio",) if kind == "corners" else FEATURES
            comparison = compare_measurements(cards, columns, reference)
            comparisons[kind] = comparison
            for result in candidates:
                prefix = "" if result["side"] == "both" else result["side"] + "_"
                key = prefix + result["metric"]
                scores = comparison["scores"]
                for field in scores["reference"]:
                    result["loo_" + field] = scores.get(key, {}).get(field)
                result["reference_mae"] = scores["reference"]["mae"]
                result["nested_selections"] = sum(f["selected"] == key for f in comparison["folds"])
    output.mkdir(parents=True, exist_ok=False)
    if compare:
        (output / "damage_loo.json").write_text(
            json.dumps(comparisons, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "bgs_correlations.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    return {kind: {"complete": len(cards), "excluded": sum(k == kind for _, k in seen) - len(cards)}
            for kind, cards in groups.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--bgs-metadata", type=Path, help="Compare paired photos against BGS labels")
    source.add_argument("--validate-bgs", type=Path,
                        help="Evaluate a directory with paired BGS comparison and damage CSVs")
    parser.add_argument("--surface-metadata", type=Path,
                        help="Optional BGS metadata for post-prediction diagnostics only")
    source.add_argument("--calibrate-centering", type=Path,
                        help="Cross-validate paired ratios from bgs_comparison.csv")
    source.add_argument("--calibrate-corners", type=Path,
                        help="Fit and cross-validate BGS corner thresholds from bgs_damage.csv")
    source.add_argument("--calibrate-edges", type=Path, help="Fit and cross-validate BGS edge thresholds from bgs_damage.csv")
    source.add_argument("--bgs-damage", type=Path, help="Analyze exported bgs_damage.csv")
    parser.add_argument("--compare-measurements", action="store_true",
                        help="Include nested card-level validation with --bgs-damage")
    parser.add_argument("--review-back-boundary", action="store_true",
                        help="Review missed back whitening inside and just outside the measurement mask")
    parser.add_argument("--review-boundary", action="store_true",
                        help="Review unmeasured pixels along the front boundary separately")
    parser.add_argument("--review-damage", action="store_true",
                        help="Review front regions and back detections offline")
    parser.add_argument("--review-front", action="store_true", help="Export offline front mask review")
    parser.add_argument("--images-root", type=Path, help="Base directory for BGS front_path and back_path")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.compare_measurements and not args.bgs_damage:
        parser.error("--compare-measurements requires --bgs-damage")
    if args.surface_metadata and not args.validate_bgs:
        parser.error("--surface-metadata requires --validate-bgs")
    try:
        if args.bgs_metadata:
            summary = compare_bgs(args.bgs_metadata, args.images_root or args.bgs_metadata.parent,
                                  args.output, review_front=args.review_front,
                                  review_damage=args.review_damage, review_boundary=args.review_boundary,
                                  review_back_boundary=args.review_back_boundary)
        else:
            if args.review_back_boundary:
                parser.error("--review-back-boundary requires --bgs-metadata")
            if args.review_boundary:
                parser.error("--review-boundary requires --bgs-metadata")
            if args.review_damage:
                parser.error("--review-damage requires --bgs-metadata")
            if args.review_front:
                parser.error("--review-front requires --bgs-metadata")
            if args.images_root:
                parser.error("--images-root requires --bgs-metadata")
            if args.validate_bgs:
                from card_grader.bgs_validation import validate_bgs
                summary = validate_bgs(args.validate_bgs, args.output, metadata=args.surface_metadata)
            elif args.calibrate_edges:
                from card_grader.edge_calibration import calibrate_edges
                summary = calibrate_edges(args.calibrate_edges, args.output)
            elif args.calibrate_centering:
                from card_grader.centering_calibration import calibrate_centering
                summary = calibrate_centering(args.calibrate_centering, args.output)
            elif args.calibrate_corners:
                from card_grader.edge_calibration import calibrate_corners
                summary = calibrate_corners(args.calibrate_corners, args.output)
            elif args.bgs_damage:
                summary = analyze_bgs_damage(args.bgs_damage, args.output, seed=args.seed,
                                             compare=args.compare_measurements)
            else:
                summary = prepare_dataset(args.manifest, args.output, seed=args.seed)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
