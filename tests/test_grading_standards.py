import json
from dataclasses import FrozenInstanceError, replace

import pytest

from card_grader.grading_standards import (
    DEFAULT_GRADING_STANDARDS,
    DamageLimit,
)
from card_grader.severity_config import DEFAULT_SEVERITY_CONFIG


@pytest.mark.parametrize("grader,grades", [
    ("PSA", [10, 9, 8, 7]),
    ("CGC", [10, 10, 9.5, 9, 8.5, 8, 7.5, 7]),
    ("BGS", [10, 9.5, 9, 8, 7]),
])
def test_grade_range_and_order(grader, grades):
    rules = DEFAULT_GRADING_STANDARDS.for_grader(grader).rules
    assert [r.grade for r in rules] == grades
    assert all(all(a <= b for a, b in zip(higher.limits(), lower.limits()))
               for higher, lower in zip(rules, rules[1:]))


def test_psa_integer_centering_from_supplied_standard():
    rules = DEFAULT_GRADING_STANDARDS.for_grader("PSA").rules
    assert {r.grade: (r.front, r.back) for r in rules} == {
        10: (55, 75), 9: (60, 90), 8: (65, 90), 7: (70, 90),
    }
    assert all(r.grade % 1 == 0 for r in rules)


def test_cgc_distinguishes_current_10_labels_and_marks_tcg_assumptions():
    rules = DEFAULT_GRADING_STANDARDS.for_grader("CGC").rules
    assert rules[0].labels == ("Pristine 10",)
    assert rules[0].special_designation
    assert rules[1].labels == ("Gem Mint 10",)
    assert (rules[1].front, rules[1].back) == (55, 75)
    assert rules[1].centering_basis == "published"
    assert all(r.centering_basis != "published" for r in rules if r.grade < 10)


def test_bgs_top_labels_not_distinguished_by_observed_criteria():
    top = DEFAULT_GRADING_STANDARDS.for_grader("BGS").rules[0]
    assert top.labels == ("Black Label 10", "Pristine 10")
    assert top.special_designation
    assert (top.front, top.back) == (50, 55)


@pytest.mark.parametrize("level,count", [(-1, 1), (7, 1), (1, 5), (1, -1), (0, 1), (1, 0), (True, 1), (1, 1.5)])
def test_invalid_damage_limits(level, count):
    with pytest.raises(ValueError):
        DamageLimit(level, count)


@pytest.mark.parametrize("field,value", [("front", 49), ("back", float("nan")),
                                        ("grade", 8.25), ("centering_basis", "official_guess"),
                                        ("labels", ())])
def test_invalid_rule(field, value):
    rule = DEFAULT_GRADING_STANDARDS.for_grader("PSA").rules[0]
    with pytest.raises(ValueError):
        replace(rule, **{field: value})


def test_reject_nonmonotonic_rules():
    psa = DEFAULT_GRADING_STANDARDS.for_grader("PSA")
    rules = list(psa.rules)
    rules[1] = replace(rules[1], front=54)
    with pytest.raises(ValueError, match="relax"):
        replace(psa, rules=tuple(rules))


@pytest.mark.parametrize("grader,grade,error", [
    ("PSA", 9.5, "whole grades only"),
    ("PSA", 8.5, "whole grades only"),
    ("PSA", 7.5, "whole grades only"),
    ("BGS", 8.5, "only the 9.5 half grade"),
    ("BGS", 7.5, "only the 9.5 half grade"),
])
def test_reject_half_grades_outside_project_scope(grader, grade, error):
    standards = DEFAULT_GRADING_STANDARDS.for_grader(grader)
    rules = list(standards.rules)
    # Insert an otherwise valid monotonic rule, so only the grade scope
    # (not ordering or limits) can cause the validation failure.
    index = next(i for i, rule in enumerate(rules) if rule.grade < grade)
    rules.insert(index, replace(rules[index], grade=grade, labels=(str(grade),)))
    with pytest.raises(ValueError, match=error):
        replace(standards, rules=tuple(rules))


def test_serialized_config_includes_exact_severity_thresholds_and_scope():
    config = DEFAULT_GRADING_STANDARDS
    payload = json.loads(json.dumps(config.to_dict(), allow_nan=False))
    assert payload["version"] == "experimental_grading_v2"
    assert payload["severity_config"]["version"] == DEFAULT_SEVERITY_CONFIG.version
    assert payload["severity_config"]["edge"]["damaged_length_mm"] == list(
        DEFAULT_SEVERITY_CONFIG.edge.damaged_length_mm)
    assert payload["calibrated"] is False
    assert payload["surface_evaluated"] is False
    assert payload["authenticity_evaluated"] is False
    assert payload["damage_count_scope"] == "per_face_regions"
    assert payload["below_range_policy"] == "below_7_no_numeric_estimate"
    assert payload["damage_basis"] == "experimental_whitening_candidate_limits"


def test_config_is_immutable_and_replaceable_for_later_calibration():
    config = DEFAULT_GRADING_STANDARDS
    with pytest.raises(FrozenInstanceError):
        config.version = "other"
    updated = replace(config, version="pilot_v2")
    assert updated.version == "pilot_v2"
    assert config.version == "experimental_grading_v2"


def test_reject_missing_grader_and_unknown_lookup():
    config = DEFAULT_GRADING_STANDARDS
    with pytest.raises(ValueError):
        replace(config, graders=config.graders[:2])
    with pytest.raises(ValueError, match="Unsupported grader"):
        config.for_grader("unknown")
