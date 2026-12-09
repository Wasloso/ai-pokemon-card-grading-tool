import type { CardSide } from './api'
import { estimateCenteringGrades, worstCentering, STANDARDS_VERSION, type Ratio } from './gradingStandards'

interface Props {
  side: CardSide
  horizontal: Ratio | null
  vertical: Ratio | null
  dirty: boolean
  provisional: boolean
}

export default function GradeEstimates({ side, horizontal, vertical, dirty, provisional }: Props) {
  const estimates = estimateCenteringGrades(side, horizontal, vertical)
  const worst = worstCentering(horizontal, vertical)

  return (
    <section className="result-section grade-estimates">
      <h3>Centering grade estimates</h3>
      <p className="footnote">{side === 'front' ? 'Front' : 'Back'} only · {dirty ? 'Live preview · Unsaved' : 'Saved measurement'}</p>
      {worst !== null && <p className="footnote">Limiting ratio: {worst.toFixed(2)} / {(100 - worst).toFixed(2)}</p>}
      {provisional && <p className="review-note">Centering requires verification; estimates are provisional.</p>}
      <div className="grade-list">
        {estimates.map((estimate) => (
          <div className="grade-row" key={estimate.grader}>
            <span className="grade-company">{estimate.grader}</span>
            <div className="grade-result">
              {estimate.status === 'matched' ? <>
                <strong>{estimate.grades.join(' / ')}</strong>
                <small>Limit: {estimate.limit}/{100 - estimate.limit} or better</small>
              </> : estimate.status === 'below_listed' ? <>
                <strong>Below {estimate.lowest}</strong>
                <small>Lower grades have no listed centering cutoff.</small>
              </> : <strong>Not measured</strong>}
            </div>
          </div>
        ))}
      </div>
      <p className="footnote">Centering only, not a final card grade. The opposite side, corners, edges and surface are not considered. Live estimates use unrounded ratios; saved ratios use the report precision.</p>
      <details className="grade-standard-info">
        <summary>About these thresholds</summary>
        <p className="footnote">Project-supplied standards: {STANDARDS_VERSION}. These are configurable thresholds, not a guarantee of any grading company's decision.</p>
      </details>
    </section>
  )
}
