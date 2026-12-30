from argparse import ArgumentParser
from dataclasses import asdict
import json
from math import isclose, isfinite
from pathlib import Path

from card_grader.grading.grading_standards import DEFAULT_GRADING_STANDARDS, GradingStandards

METHOD = "experimental_grade_engine_v2"
CRITERIA = ("centering", "corners", "edges")
REGIONS = {
    "corners": ("top_left", "top_right", "bottom_right", "bottom_left"),
    "edges": ("top", "right", "bottom", "left"),
}


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _reasons(value):
    return {v for v in value if isinstance(v, str)} if isinstance(value, list) else set()


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def _ratio(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or not all(_number(v) and 0 <= v <= 100 for v in value)
            or not isclose(sum(value), 100., rel_tol=0., abs_tol=.021)):
        return None
    return max(value)


def _centering(report):
    data = _mapping(report.get("centering"))
    h, v = _ratio(data.get("horizontal")), _ratio(data.get("vertical"))
    blockers = set()
    reasons = _reasons(data.get("review_reasons"))
    if data.get("status") != "measured" or h is None or v is None:
        blockers.add("centering_missing_or_incomplete")
    manual = data.get("method") == "manual_inner_borders_v1"
    if manual:
        # Manual centering is intentionally provisional (not independently
        # verified), but is a usable saved measurement on supported geometry.
        sides = _mapping(data.get("sides"))
        if (data.get("outer_edge_status") != report.get("geometry_status")
                or data.get("outer_edge_status") not in ("supported", "needs_review")
                or any(_mapping(sides.get(name)).get("status") != "measured"
                       or _mapping(sides.get(name)).get("measurement_source") != "manual"
                       for name in REGIONS["edges"])):
            blockers.add("manual_centering_missing_or_incomplete")
        reasons.add("manual_inner_edges_not_verified")
    elif data.get("provisional") is not False:
        blockers.add("centering_requires_review")
    if report.get("geometry_status") != "supported":
        blockers.add("outer_geometry_needs_review")
    return dict(status="unavailable" if blockers else "measured",
                horizontal=h, vertical=v, worst=max(h, v) if h is not None and v is not None else None,
                measurement_source="manual" if manual else "automatic_or_unspecified",
                blockers=sorted(blockers),
                review_reasons=sorted(reasons | blockers))


def _normalize(value):
    # Saved JSON uses arrays; Python dataclasses use tuples.
    return json.loads(json.dumps(value, allow_nan=False))


def _damage(report, kind, expected_config):
    severity = _mapping(report.get("damage_severity"))
    group = _mapping(severity.get(kind))
    entries = _mapping(group.get("regions"))
    source = _mapping(_mapping(report.get("whitening" if kind == "corners"
                                       else "edge_whitening")).get("regions"))
    reasons = _reasons(group.get("review_reasons"))
    blockers = set()
    if report.get("geometry_status") != "supported":
        blockers.add("outer_geometry_needs_review")
    if severity.get("method") != "candidate_severity_v1":
        blockers.add("missing_or_unsupported_severity")
    try:
        if _normalize(_saved_config(severity)) != _normalize(expected_config):
            blockers.add("severity_config_mismatch")
    except (ValueError, TypeError):
        blockers.add("severity_config_mismatch")
    if group.get("status") != "measured":
        blockers.add("damage_coverage_incomplete")
    observed = {}
    missing = []
    for name in REGIONS[kind]:
        entry = _mapping(entries.get(name))
        level = entry.get("observed_level")
        reasons.update(_reasons(entry.get("review_reasons")))
        if entry.get("micro_sampling_supported") is not True:
            reasons.add("micro_sampling_limited_or_unknown")
        if (entry.get("status") != "measured" or type(level) is not int
                or not 0 <= level <= 6):
            missing.append(name)
        else:
            observed[name] = dict(level=level, label=entry.get("observed_label"),
                                  measurement_source=_mapping(source.get(name)).get(
                                      "measurement_source", "automatic_or_unspecified"))
    if missing:
        blockers.add("damage_regions_missing_or_incomplete")
    worst = max((x["level"] for x in observed.values()), default=None)
    affected = [name for name, x in observed.items() if x["level"] > 0]
    return dict(status="unavailable" if blockers else "measured",
                worst_level=worst, affected_regions=affected, regions=observed,
                missing_regions=missing, blockers=sorted(blockers),
                review_reasons=sorted(reasons | blockers))


def _saved_config(severity):
    config = severity.get("config")
    if isinstance(config, dict) and config.get("version") == "experimental_v1":
        # Reports saved before the model selector always used union length.
        return {"edge_length_model": "union", **config}
    return config


def _face(report, config):
    side = report.get("card_side")
    if side not in ("front", "back"):
        raise ValueError("Report must identify its card_side as front or back")
    observations = dict(centering=_centering(report),
                        corners=_damage(report, "corners", config),
                        edges=_damage(report, "edges", config))
    warnings = {"surface_not_evaluated", "authenticity_not_evaluated",
                "whitening_candidates_not_confirmed", "experimental_grading_limits"}
    issues = _mapping(report.get("capture_quality")).get("issues")
    if isinstance(issues, list):
        warnings.update("capture_" + issue["code"] for issue in issues
                        if isinstance(issue, dict) and isinstance(issue.get("code"), str))
    else:
        warnings.add("capture_quality_unknown")
    ai = _mapping(_mapping(report.get("damage_severity")).get("ai_comparison"))
    for entry in _mapping(ai.get("regions")).values():
        warnings.update(_reasons(_mapping(entry).get("review_reasons")))
        if _mapping(entry).get("relation") in ("ai_only", "whitening_only"):
            warnings.add("wear_whitening_disagreement")
    for item in observations.values():
        warnings.update(item["review_reasons"])
    flags = []
    if report.get("geometry_status") == "needs_review":
        flags.append("outer_geometry_needs_review")
    if (report.get("geometry_status") in ("supported", "needs_review")
            and _mapping(report.get("centering")).get("provisional") is True):
        flags.append("centering_requires_review")
    return dict(side=side, observations=observations, review_reasons=sorted(warnings),
                preview_flags=flags)


def _checks(face, rule, criteria):
    side = face["side"]
    observations = face["observations"]
    failures = []
    missing = []
    for kind in criteria:
        data = observations[kind]
        if data["status"] != "measured":
            missing.append(dict(side=side, criterion=kind, code="measurement_unavailable",
                                reasons=data.get("blockers", data["review_reasons"])))
            continue
        if kind == "centering":
            limit = rule.front if side == "front" else rule.back
            for axis in ("horizontal", "vertical"):
                if data[axis] > limit + 1e-9:
                    failures.append(dict(side=side, criterion=kind, code="centering_limit",
                                         axis=axis, observed=data[axis], allowed=limit,
                                         centering_basis=rule.centering_basis))
        else:
            limit = getattr(rule, kind)
            for name, region in data["regions"].items():
                if region["level"] > limit.max_level:
                    failures.append(dict(side=side, criterion=kind, code="severity_limit",
                                         region=name, observed=region["level"],
                                         allowed=limit.max_level))
            count = len(data["affected_regions"])
            if count > limit.max_affected_regions:
                failures.append(dict(side=side, criterion=kind, code="affected_region_limit",
                                     regions=data["affected_regions"], observed=count,
                                     allowed=limit.max_affected_regions))
    return failures, missing


def _evaluate(faces, rules, criteria=CRITERIA):
    # CGC's ordinary 10 already covers the numeric 10 tier. BGS has only a
    # special 10 row: apply its limits without assigning either designation.
    numeric_rules = [r for r in rules if not r.special_designation or
                     not any(other.grade == r.grade and not other.special_designation
                             for other in rules)]
    trials = []
    for rule in numeric_rules:
        failures, missing = [], []
        for face in faces:
            f, m = _checks(face, rule, criteria)
            failures.extend(f)
            missing.extend(m)
        trials.append(dict(grade=rule.grade, failures=failures, missing=missing,
                           eligible=not failures and not missing))
    chosen = next((t for t in trials if t["eligible"]), None)
    if trials[-1]["missing"]:
        status, blockers = "incomplete", trials[-1]["missing"] + trials[-1]["failures"]
    elif chosen is None:
        status, blockers = "below_modeled_range", trials[-1]["failures"]
    else:
        status = "estimated"
        index = trials.index(chosen)
        blockers = trials[index - 1]["failures"] if index else []
    return dict(status=status, grade=chosen["grade"] if status == "estimated" else None,
                blockers=blockers, rule_evaluations=trials)


def _strict_result(faces, rules):
    result = _evaluate(faces, rules)
    result["criteria"] = {name: _evaluate(faces, rules, (name,)) for name in CRITERIA}
    # These are numeric eligibility ceilings, not professional subgrades.
    result["special_designation"] = None
    return result


def _result(faces, rules):
    result = _strict_result(faces, rules)
    # Keep the saved estimate and all quality gates intact. Re-evaluate only
    # complete observations whose sole blockers are explicit review flags.
    if result["status"] != "incomplete":
        return result
    preview_faces = []
    waived = []
    for face in faces:
        observations = dict(face["observations"])
        for kind, item in observations.items():
            blockers = set(item["blockers"])
            if blockers and blockers <= set(face.get("preview_flags", [])):
                observations[kind] = dict(item, status="measured")
                waived.append(dict(side=face["side"], criterion=kind, reasons=sorted(blockers)))
        preview_faces.append(dict(face, observations=observations))
    if waived:
        result["review_preview"] = _strict_result(preview_faces, rules)
        result["review_preview"]["waived"] = waived
    return result


def estimate_grades(*reports: dict, standards: GradingStandards = DEFAULT_GRADING_STANDARDS) -> dict:
    """Accept one or two current face reports (front/back in either order).

    Single face estimates never stand in for a whole-card estimate.
    """
    if not 1 <= len(reports) <= 2 or not all(isinstance(r, dict) for r in reports):
        raise ValueError("Provide one or two face report dictionaries")
    config = asdict(standards.severity_config)
    # Archived pairs keep their saved interpretation. Mixed versions and
    # altered thresholds must still fail the strict configuration check.
    if standards is DEFAULT_GRADING_STANDARDS and config["version"] == "experimental_v2":
        legacy = dict(config, version="experimental_v1", edge_length_model="union")
        if all(_mapping(_saved_config(_mapping(r.get("damage_severity")))).get("version")
               == legacy["version"] for r in reports):
            config = legacy
    faces = {}
    for report in reports:
        face = _face(report, config)
        if face["side"] in faces:
            raise ValueError("Duplicate card side")
        faces[face["side"]] = face
    faces = {side: faces[side] for side in ("front", "back") if side in faces}
    missing_sides = [side for side in ("front", "back") if side not in faces]
    estimates = {}
    for entry in standards.graders:
        estimates[entry.grader] = dict(
            faces={side: _result([face], entry.rules) for side, face in faces.items()},
            card=_result(list(faces.values()), entry.rules) if not missing_sides else
            dict(status="incomplete", grade=None, blockers=[
                dict(code="missing_card_side", side=side) for side in missing_sides],
                special_designation=None))
    return dict(method=METHOD, standards_version=standards.version, calibrated=False,
                severity_version=config["version"],
                provisional=True, scope="observed_centering_and_whitening_candidates",
                surface_evaluated=False, authenticity_evaluated=False,
                missing_sides=missing_sides, observations=faces, graders=estimates)


def reports_from_payload(payload):
    """Support bare reports and the application's single/paired JSON exports."""
    data = _mapping(payload)
    if "card_side" in data:
        return [data]
    if "report" in data and isinstance(data["report"], dict):
        return [data["report"]]
    if all(isinstance(data.get(side), dict) for side in ("front", "back")):
        if any(data[side].get("card_side") != side for side in ("front", "back")):
            raise ValueError("Paired export contains mismatched card sides")
        return [data["front"], data["back"]]
    raise ValueError("Unrecognized analysis JSON format")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path, help="Single or paired report JSON")
    parser.add_argument("--output", type=Path, help="Write estimates to a separate JSON file")
    args = parser.parse_args()
    try:
        reports = [report for path in args.reports
                   for report in reports_from_payload(json.loads(path.read_text(encoding="utf-8-sig")))]
        result = estimate_grades(*reports)
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            if any(args.output.resolve() == path.resolve() for path in args.reports):
                raise ValueError("Output must not overwrite an analysis report")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
