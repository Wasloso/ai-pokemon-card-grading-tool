# Experimental grading engine (37.9.2)

The engine consumes existing saved analysis reports, using
`experimental_grading_v2` and the matching severity configuration.
It is independent of image processing, the AI wear classifier, the web API
and its storage layer. The next step will connect it to the Grades UI/API
using the current reports (including saved manual corrections).

## Numeric eligibility

For each company, evaluate supported grades from highest to lowest:

- PSA: 10, 9, 8, 7.
- BGS: 10, 9.5, 9, 8, 7.
- CGC: 10, 9.5, 9, 8.5, 8, 7.5, 7.

Try centering on both axes against the side-specific percentage limit.
For each face independently, compare the severity of every corner/edge
and the number of affected regions to the appropriate limits. The highest
rule passing every measured criterion is selected. We do not average
criteria or add penalties. For paired reports all criteria on both faces
must pass; region counts are not added across faces.
Criterion-only ceilings use the same rule search, not official subgrades.

For CGC, ordinary Gem Mint 10 defines numeric eligibility; the Pristine 10
row is not needed to estimate numeric 10. For BGS we test the 10 row without
claiming Black Label or Pristine. Special designations are never assigned.

## Output and uncertainty

The output always indicates provisional, uncalibrated estimates, without
surface or authenticity assessment. It contains:

- `observations`: face-specific ratios, severity levels, region names,
  measurement sources, missing data and review reasons.
- `graders.<company>.faces.<side>`: candidate grade for that face alone.
- `graders.<company>.card`: both-face estimate; incomplete if one side is missing.
- Each result includes criterion ceilings, evaluated rules and reasons the
  nearest higher grade was rejected (or why the lowest modeled grade fails).

A grade is returned only when all required measurements for the scope
are available, geometry is supported, centering is measured and not
provisional, and all four regions of each damage class have measured severity
under the matching configuration. Missing/partial data is not clean damage.
The status is `estimated`, `incomplete` or `below_modeled_range`; the latter
two have a null grade. If missing data and known failures coexist, overall
status is incomplete and the known failures remain visible in the trace.
Poor sampling, detector uncertainty, capture warnings and AI disagreement
are exposed as review reasons, not an additional numeric penalty.
Manual mask edits are not independent validation; recompute from the latest
saved face report after each correction. Report pairs must represent the same
physical card (the caller is responsible for matching them).

The thresholds are experimental: a high numeric eligibility does not assert
that the card will receive that grade, and a failure can reflect false-positive
whitening candidates. Calibration requires real graded cards and cannot
infer official subgrades from overall labels alone.

## Local use

Run from the root of the project after applying 37.9.1:

```bash
uv run python -m card_grader.grading_engine path/to/report.json --output runs/grading/estimate.json
uv run python -m card_grader.grading_engine path/to/front/report.json path/to/back/report.json --output runs/grading/paired.json
uv run pytest tests/test_grading_engine.py -v
```

Bare reports, single-analysis JSON exports and paired exports with top-level
`front` and `back` report objects are supported. Output is separate from the
original analysis. No frontend or API files are changed by this commit.
