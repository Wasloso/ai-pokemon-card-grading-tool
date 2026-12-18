import { useEffect, useState } from 'react'
import type { CardSide } from './api'
import { CRITERIA, GRADERS, getGrades, type CriterionEstimate, type GradeBlocker, type GradeResponse } from './gradeApi'

const LABELS = { centering: 'Centering', corners: 'Corners', edges: 'Edges', front: 'Front', back: 'Back', card: 'Both sides' } as const
const LEVELS = ['none', 'micro', 'trace', 'minor', 'moderate', 'major', 'severe']
const humanize = (value: string) => value.replaceAll('_', ' ')
type Scope = CardSide | 'card'

function gradeLabel(value: CriterionEstimate): string {
  if (value.status === 'estimated') return String(value.grade)
  return value.status === 'below_modeled_range' ? 'Below 7' : 'Not available'
}

function explain(b: GradeBlocker): string {
  const prefix = `${LABELS[b.side]}${b.criterion ? ' · ' + LABELS[b.criterion] : ''}`
  switch (b.code) {
    case 'centering_limit':
      return `${prefix}: ${b.axis} ratio ${b.observed}% exceeds ${b.allowed}%.`
    case 'severity_limit':
      return `${prefix}: ${humanize(b.region ?? 'region')} — ${LEVELS[b.observed ?? -1] ?? b.observed} (level ${b.observed}); allowed ${LEVELS[b.allowed ?? -1] ?? b.allowed} (level ${b.allowed}).`
    case 'affected_region_limit':
      return `${prefix}: ${b.observed} affected regions, maximum ${b.allowed} (${b.regions?.map(humanize).join(', ') ?? ''}).`
    case 'measurement_unavailable':
      return `${prefix}: measurement unavailable${b.reasons?.length ? ' (' + b.reasons.map(humanize).join('; ') + ')' : ''}.`
    case 'missing_card_side':
      return `${prefix}: photo not analyzed.`
    default:
      return `${prefix}: ${humanize(b.code)}.`
  }
}

export default function GradesPanel({ analysisId, paired, singleSide }: {
  analysisId: string
  paired: boolean
  singleSide: CardSide
}) {
  const [scope, setScope] = useState<Scope>(paired ? 'card' : singleSide)
  const [data, setData] = useState<GradeResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    setData(null)
    setError(null)
    getGrades(analysisId, controller.signal).then(result => {
      if (!controller.signal.aborted) {
        const missing = result.grades.missing_sides
        if (paired ? missing.length !== 0 : missing.length !== 1 || missing.includes(singleSide)) {
          setError('Unexpected card sides in grading response.')
        } else setData(result)
      }
    }).catch((failure: unknown) => {
      if (!controller.signal.aborted) setError(failure instanceof Error ? failure.message : 'Could not load grades.')
    })
    return () => controller.abort()
  }, [analysisId, attempt, paired, singleSide])

  const selectedSides: CardSide[] = scope === 'card' ? ['front', 'back'] : [scope]
  const warnings = data ? [...new Set(selectedSides.flatMap(s => data.grades.observations[s]?.review_reasons ?? []))].sort() : []

  return <section className="panel grading-panel" aria-labelledby="grades-title">
    <div className="panel-heading">
      <h2 id="grades-title">Grade estimates</h2>
      <button type="button" disabled={!data && !error} onClick={() => {
        setData(null); setError(null); setAttempt(n => n + 1)
      }}>Refresh</button>
    </div>
    <p className="footnote">Experimental pre-grading · Saved centering and whitening measurements only. Surface and authenticity are not evaluated. Special labels are not assigned.</p>
    {!paired && <p className="review-note">Only the {singleSide} is available. A whole-card estimate requires both photos.</p>}
    {error ? <p role="alert" className="error">{error}</p> : !data ? <p role="status">Loading grades…</p> : <>
      {paired && <div className="preview-tabs grade-scope" role="group" aria-label="Grade estimate scope">
        {(['card', 'front', 'back'] as const).map(s =>
          <button key={s} type="button" aria-pressed={scope === s} onClick={() => setScope(s)}>{LABELS[s]}</button>)}
      </div>}
      <div className="grade-summary-grid">
        {GRADERS.map(grader => {
          const entry = data.grades.graders[grader]
          const estimate = scope === 'card' ? entry.card : entry.faces[scope]
          if (!estimate) return null
          return <article className="grade-summary-card" key={grader}>
            <div className="grade-summary-heading"><h3>{grader}</h3>
              <strong className={'grade-number ' + (estimate.status === 'estimated' ? '' : 'grade-unavailable')}>{gradeLabel(estimate)}</strong>
            </div>
            <dl className="grade-criteria">
              {CRITERIA.map(c => <div key={c}><dt>{LABELS[c]}</dt><dd>{estimate.criteria ? gradeLabel(estimate.criteria[c]) : 'Not available'}</dd></div>)}
            </dl>
            <h4>{estimate.status === 'estimated' ? 'Why not higher?' : 'What limits the estimate?'}</h4>
            {estimate.blockers.length ? <ul className="grade-blockers">
              {estimate.blockers.map((b, i) => <li key={i}>{explain(b)}</li>)}
            </ul> : <p className="footnote">Highest modeled numeric grade meets all available criteria.</p>}
            {estimate.criteria && <details className="grade-standard-info">
              <summary>Criterion details</summary>
              {CRITERIA.map(c => {
                const item = estimate.criteria![c]
                return <div key={c}><h4>{LABELS[c]} — {gradeLabel(item)}</h4>
                  {item.blockers.length ? <ul className="grade-blockers">
                    {item.blockers.map((b, i) => <li key={i}>{explain(b)}</li>)}
                  </ul> : <p className="footnote">Highest modeled criterion grade.</p>}
                </div>
              })}
            </details>}
          </article>
        })}
      </div>
      <p className="footnote">Below 7 means the observed candidates exceed our modeled thresholds, not a confirmed professional grade. Criterion grades are eligibility estimates, not official subgrades.</p>
      {!!warnings.length && <details className="grade-standard-info grade-warnings">
        <summary>Measurement limitations and review notes</summary>
        <ul className="grade-blockers">{warnings.map(w => <li key={w}>{humanize(w)}</li>)}</ul>
      </details>}
      <p className="footnote">Standards: {data.grades.standards_version} · Uncalibrated</p>
    </>}
  </section>
}
