# Experimental grading standards v2

Scope: Pokémon TCG pre-grading, grades 7–10. This is a versioned project
configuration, not a reconstruction of any company's proprietary grading
procedure. It does not change the existing frontend centering-only estimates.
The subsequent grading engine will consume these rules.

## Supported estimate grades

| Grader | Numeric grades supported by this project |
| --- | --- |
| PSA | 10, 9, 8, 7 |
| BGS | 10, 9.5, 9, 8, 7 |
| CGC | 10, 9.5, 9, 8.5, 8, 7.5, 7 |

This is a deliberate simplification of the official scales, not a claim that
other half grades do not exist. PSA uses whole grades only in our estimates;
BGS retains the 9.5 tier but omits lower half grades; CGC is unchanged.
The engine must evaluate only the supported rules, in descending order,
rather than round a hypothetical fractional grade upward. The limits of all
retained rules are unchanged from v1.

## Sources and interpretation (checked 2026-12-16)

- PSA: https://www.psacard.com/gradingstandards — 10 centering confirmed;
  9–7 centering and qualitative descriptions from the project's supplied
  `CornersEdgesPSA_BGS.txt`. The official half-grade explanation
  (https://www.psacard.com/articles/articleview/5212/introducing-psa-half-grades-more-precise-grading-for-your-cards)
  excludes 9.5 and treats half grades as premium examples, not simple midpoints.
  PSA half grades are deliberately excluded from the project estimate scope.
- CGC: https://www.cgccards.com/card-grading/grading-scale/ — current standard
  card scale, including Mint+ 9.5 and Gem Mint 10 (not the old Gem Mint 9.5).
  Several centering limits below 10 are explicitly for sports/non-sports cards;
  these are legacy project assumptions for TCG, not verified TCG cutoffs.
  Pristine 10's separate back limit is also a project assumption. Gem Mint 10
  uses published centering, but the project's whitening rules cannot establish
  the official overall 10 condition. Full surface and other criteria are absent.
- BGS: https://www.beckett.com/grading — qualitative subgrade descriptions
  from the project-supplied text; Black Label 10 centering confirmed on site.
  Other centering values carry over from `frontend/src/gradingStandards.ts`.
  BGS also awards lower half grades, but the project deliberately omits them.
  Black Label and Pristine 10 are grouped because our measured criteria do
  not distinguish them.

## Rule semantics

`front` and `back` refer to the larger percentage on the worse of the two axes.
`corners` and `edges` each store maximum observed severity (0–6) and maximum
number of affected regions (0–4) **per photographed face**. Both faces must be
assessed independently for a full-card estimate; counts do not represent unique
physical corners across two faces. All damage limits are hypotheses, even in
rows with published centering. The severity configuration is embedded so later
calibration can distinguish rule versions. Use a new version when thresholds or supported grades change.

All rows describe candidate-whitening eligibility, not proven card condition.
Do not treat missing or incomplete measurements as level zero. Unsupported
geometry, low sampling resolution, provisional detections, and AI disagreement
must remain visible as uncertainty. A candidate-only severity is not equivalent
to the grader's corner or edge subgrade. AI clean/worn is not a numeric grade.
The full grading engine must keep unmeasured surface/authenticity explicit and
must not claim any special designation. If no rule is met, report below the
modeled range (7) instead of inventing a grade 1–6.5.

Calibration must use appropriate held-out graded examples; a final PSA grade
alone cannot isolate corner and edge condition. Keep auto and manual masks
separate in evaluation and document any slab/image-domain shift.
