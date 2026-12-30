# Experimental project thresholds, not grading-company tolerances
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class SeverityLimits:
    # Inclusive upper bounds for micro, trace, minor, moderate and major.
    # Zero is handled separately; above the last bound is severe.
    largest_component_mm2: tuple[float, ...]
    total_area_mm2: tuple[float, ...]
    damaged_length_mm: tuple[float, ...] | None = None

    def __post_init__(self):
        for bounds in (self.largest_component_mm2, self.total_area_mm2,
                       self.damaged_length_mm):
            if bounds is None:
                continue
            if (len(bounds) != 5 or any(not isfinite(x) or x <= 0 for x in bounds)
                    or any(a >= b for a, b in zip(bounds, bounds[1:]))):
                raise ValueError("Severity bounds must be five increasing positive values")


@dataclass(frozen=True)
class SeverityConfig:
    version: str
    corner: SeverityLimits
    edge: SeverityLimits
    # The detectors reject isolated pixels. This is a sampling warning,
    # not a calibrated optical resolution or a detection guarantee.
    minimum_candidate_pixels: int = 2
    edge_length_model: str = "union"

    def __post_init__(self):
        if (not self.version or self.corner.damaged_length_mm is not None
                or self.edge.damaged_length_mm is None
                or self.edge_length_model not in ("union", "dispersed_v1")
                or type(self.minimum_candidate_pixels) is not int
                or self.minimum_candidate_pixels < 1):
            raise ValueError("Invalid severity configuration")


# Starting hypotheses for calibration. Change the version when changing bounds.
DEFAULT_SEVERITY_CONFIG = SeverityConfig(
    version="experimental_v2",
    edge_length_model="dispersed_v1",
    corner=SeverityLimits(
        largest_component_mm2=(.01, .05, .20, .75, 2.),
        total_area_mm2=(.02, .10, .40, 1.50, 4.),
    ),
    edge=SeverityLimits(
        largest_component_mm2=(.01, .05, .20, .75, 2.),
        total_area_mm2=(.02, .10, .40, 1.50, 4.),
        damaged_length_mm=(.10, .30, 1., 3., 8.),
    ),
)
