"""
Versioned project rules for the high-grade TCG pre-grading range.

These are experimental eligibility limits, not company grading algorithms.
No report is graded by this module; the engine will consume these rules.
"""

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Literal

from card_grader.grading.severity_config import DEFAULT_SEVERITY_CONFIG, SeverityConfig

Grader = Literal["PSA", "CGC", "BGS"]
CenteringBasis = Literal["published", "supplied_standard", "legacy_project", "project_interpolation"]


@dataclass(frozen=True)
class DamageLimit:
    # Limits apply independently to the four regions of EACH photographed face.
    max_level: int
    max_affected_regions: int

    def __post_init__(self):
        if (type(self.max_level) is not int or not 0 <= self.max_level <= 6
                or type(self.max_affected_regions) is not int
                or not 0 <= self.max_affected_regions <= 4
                or (self.max_level == 0) != (self.max_affected_regions == 0)):
            raise ValueError("Invalid damage limit")


@dataclass(frozen=True)
class GradeRule:
    grade: float
    labels: tuple[str, ...]
    front: float
    back: float
    centering_basis: CenteringBasis
    corners: DamageLimit
    edges: DamageLimit
    # A special top designation cannot be established from our three criteria.
    special_designation: bool = False

    def __post_init__(self):
        if (type(self.grade) not in (int, float) or not isfinite(self.grade)
                or not 7 <= self.grade <= 10 or self.grade * 2 % 1
                or not self.labels or len(set(self.labels)) != len(self.labels)
                or any(not isinstance(label, str) or not label for label in self.labels)
                or any(type(v) not in (int, float) or not isfinite(v) or not 50 <= v <= 100
                       for v in (self.front, self.back))
                or self.centering_basis not in ("published", "supplied_standard",
                                                "legacy_project", "project_interpolation")
                or type(self.special_designation) is not bool
                or (self.special_designation and self.grade != 10)):
            raise ValueError("Invalid grade rule")

    def limits(self) -> tuple[float, ...]:
        return (self.front, self.back, self.corners.max_level,
                self.corners.max_affected_regions, self.edges.max_level,
                self.edges.max_affected_regions)


@dataclass(frozen=True)
class GraderRules:
    grader: Grader
    source_url: str
    rules: tuple[GradeRule, ...]

    def __post_init__(self):
        if (self.grader not in ("PSA", "CGC", "BGS") or not self.source_url
                or not self.rules or self.rules[0].grade != 10 or self.rules[-1].grade != 7):
            raise ValueError("Invalid grader rules")
        # Our pre-grading scope intentionally omits some official half grades.
        if self.grader == "PSA" and any(r.grade % 1 for r in self.rules):
            raise ValueError("PSA project estimates use whole grades only")
        if self.grader == "BGS" and any(r.grade % 1 and r.grade != 9.5 for r in self.rules):
            raise ValueError("BGS project estimates allow only the 9.5 half grade")
        labels = [label for rule in self.rules for label in rule.labels]
        if len(set(labels)) != len(labels):
            raise ValueError("Grade labels must be unique")
        for higher, lower in zip(self.rules, self.rules[1:]):
            if (higher.grade < lower.grade
                    or (higher.grade == lower.grade and
                        not (higher.special_designation and not lower.special_designation))
                    or any(a > b for a, b in zip(higher.limits(), lower.limits()))):
                raise ValueError("Grade limits must relax from highest to lowest")


@dataclass(frozen=True)
class GradingStandards:
    version: str
    severity_config: SeverityConfig
    graders: tuple[GraderRules, ...]
    calibrated: bool = False

    def __post_init__(self):
        if (not self.version or type(self.calibrated) is not bool
                or len(self.graders) != 3
                or {g.grader for g in self.graders} != {"PSA", "CGC", "BGS"}):
            raise ValueError("Invalid grading standards")

    def for_grader(self, grader: Grader) -> GraderRules:
        for entry in self.graders:
            if entry.grader == grader:
                return entry
        raise ValueError(f"Unsupported grader: {grader}")

    def to_dict(self) -> dict:
        return {**asdict(self), "scope": "high_grade_tcg_pregrading",
                "damage_basis": "experimental_whitening_candidate_limits",
                "damage_count_scope": "per_face_regions",
                "surface_evaluated": False, "authenticity_evaluated": False,
                "below_range_policy": "below_7_no_numeric_estimate"}


def _rule(grade, front, back, basis, corners, edges, *, labels=None, special=False):
    return GradeRule(grade, labels or (str(grade),), front, back, basis,
                     DamageLimit(*corners), DamageLimit(*edges), special)


# Tuple order: grade, larger front/back percentage, centering provenance,
# (maximum severity, maximum affected regions per face) for corners and edges.
# Damage limits in ALL rows are project hypotheses, never official tolerances.
DEFAULT_GRADING_STANDARDS = GradingStandards(
    version="experimental_grading_v2",
    severity_config=DEFAULT_SEVERITY_CONFIG,
    graders=(
        GraderRules("PSA", "https://www.psacard.com/gradingstandards", (
            _rule(10, 55, 75, "published", (0, 0), (0, 0)),
            _rule(9, 60, 90, "supplied_standard", (1, 1), (1, 1)),
            _rule(8, 65, 90, "supplied_standard", (2, 2), (2, 2)),
            _rule(7, 70, 90, "supplied_standard", (3, 4), (3, 4)),
        )),
        GraderRules("CGC", "https://www.cgccards.com/card-grading/grading-scale/", (
            # The published 50/50 wording does not specify a separate reverse tolerance.
            _rule(10, 50, 50, "legacy_project", (0, 0), (0, 0),
                  labels=("Pristine 10",), special=True),
            _rule(10, 55, 75, "published", (1, 1), (1, 1), labels=("Gem Mint 10",)),
            _rule(9.5, 55, 75, "project_interpolation", (1, 2), (1, 2)),
            # Lower numeric centering tolerances are project assumptions for TCG.
            _rule(9, 60, 90, "legacy_project", (2, 2), (2, 2)),
            _rule(8.5, 62.5, 90, "project_interpolation", (2, 3), (2, 3)),
            _rule(8, 65, 90, "legacy_project", (3, 3), (3, 3)),
            _rule(7.5, 65, 90, "project_interpolation", (3, 3), (3, 4)),
            _rule(7, 70, 90, "legacy_project", (3, 4), (3, 4)),
        )),
        GraderRules("BGS", "https://www.beckett.com/grading", (
            # Same project limits; surface and full subgrades are necessary to distinguish labels.
            _rule(10, 50, 55, "legacy_project", (0, 0), (0, 0),
                  labels=("Black Label 10", "Pristine 10"), special=True),
            _rule(9.5, 55, 60, "legacy_project", (1, 2), (1, 2)),
            _rule(9, 55, 70, "legacy_project", (2, 2), (2, 2)),
            _rule(8, 60, 80, "legacy_project", (3, 3), (3, 3)),
            _rule(7, 65, 90, "legacy_project", (3, 3), (3, 4)),
        )),
    ),
)
