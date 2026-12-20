import { createContext, useContext, useEffect, useId, useState, type ReactNode } from 'react'
import { RefreshCw, ChevronDown } from 'lucide-react'
import './grades-panel.css'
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

type GradeLoad = { key: string; data: GradeResponse | null; error: string | null }
type ScopeMode = 'card' | 'side'
interface GradeContextValue {
  paired: boolean
  mode: ScopeMode
  setMode: (mode: ScopeMode) => void
  data: GradeResponse | null
  error: string | null
  available: boolean
  busy: boolean
  refresh: () => void
}

const GradeContext = createContext<GradeContextValue | null>(null)

// One shared request for both sides. A saved revision invalidates previous grades
// immediately, even before the next request has completed.
export function GradesProvider({ analysisId, paired, singleSide, ready, busy, revision, children }: {
  analysisId: string
  paired: boolean
  singleSide: CardSide
  ready: boolean
  busy: boolean
  revision: number
  children: ReactNode
}) {
  const [mode, setMode] = useState<ScopeMode>('card')
  const [loaded, setLoaded] = useState<GradeLoad | null>(null)
  const [attempt, setAttempt] = useState(0)
  const key = `${analysisId}:${paired}:${singleSide}:${revision}:${attempt}`
  const available = ready && !busy

  useEffect(() => {
    setLoaded(null)
    if (!available) return
    const controller = new AbortController()
    getGrades(analysisId, controller.signal).then(result => {
      if (controller.signal.aborted) return
      const missing = result.grades.missing_sides
      if (paired ? missing.length !== 0 : missing.length !== 1 || missing.includes(singleSide)) {
        throw new Error('Unexpected card sides in grading response.')
      }
      setLoaded({ key, data: result, error: null })
    }).catch((failure: unknown) => {
      if (!controller.signal.aborted) setLoaded({ key, data: null, error: failure instanceof Error ? failure.message : 'Could not load grades.' })
    })
    return () => controller.abort()
  }, [analysisId, available, key, paired, singleSide])

  const current = available && loaded?.key === key ? loaded : null
  return <GradeContext.Provider value={{
    paired, mode, setMode, data: current?.data ?? null, error: current?.error ?? null, available, busy,
    refresh: () => { setLoaded(null); setAttempt(n => n + 1) },
  }}>{children}</GradeContext.Provider>
}

export default function GradesPanel({ side, dirty }: { side: CardSide; dirty: boolean }) {
  const state = useContext(GradeContext)
  const titleId = useId()
  if (!state) return null
  const { paired, mode, setMode, data, error, available, busy, refresh } = state
  const scope: Scope = paired && mode === 'card' ? 'card' : side
  const selectedSides: CardSide[] = scope === 'card' ? ['front', 'back'] : [scope]
  const warnings = data ? [...new Set(selectedSides.flatMap(s => data.grades.observations[s]?.review_reasons ?? []))].sort() : []

  return <section className="result-section inline-grades" aria-labelledby={titleId}>
    <div className="inline-grades-heading">
      <h3 id={titleId}>Estimated grades</h3>
      <button type="button" className="grade-refresh" title="Refresh saved grades" aria-label="Refresh saved grades"
        disabled={!available || (!data && !error)} onClick={refresh}><RefreshCw size={16} aria-hidden="true" /></button>
    </div>
    <p className="footnote">Experimental · Saved measurements only</p>
    {paired ? <div className="preview-tabs inline-grade-scope" role="group" aria-label="Grade estimate scope">
      <button type="button" aria-pressed={mode === 'card'} onClick={() => setMode('card')}>Both sides</button>
      <button type="button" aria-pressed={mode === 'side'} onClick={() => setMode('side')}>{LABELS[side]} only</button>
    </div> : <p className="review-note grade-scope-note">{LABELS[side]} only · Whole-card grade requires both photos.</p>}
    {dirty && <p className="review-note">Unsaved edits affect live centering only. Apply changes to update these grades.</p>}
    {!available ? <p role="status" className="footnote">{busy ? 'Grades will refresh after the analysis updates.' : 'Grades unavailable while the backend is offline.'}</p>
      : error ? <p role="alert" className="error">{error}</p> : !data ? <p role="status" className="footnote">Loading grades…</p> : <>
      <div className="inline-grade-grid">
        {GRADERS.map(grader => {
          const entry = data.grades.graders[grader]
          const estimate = scope === 'card' ? entry.card : entry.faces[scope]
          if (!estimate) return null
          return <details className="inline-grade-card" key={`${grader}:${scope}`}>
            <summary aria-label={`${grader} estimated grade: ${gradeLabel(estimate)}. Show details`}>
              <span className="inline-grade-brand">{grader}</span>
              <strong className={'grade-number ' + (estimate.status === 'estimated' ? '' : 'grade-unavailable')}>{gradeLabel(estimate)}</strong>
              <ChevronDown size={16} aria-hidden="true" className="grade-chevron" />
            </summary>
            <div className="inline-grade-details">
              {estimate.criteria && <dl className="grade-criteria">
                {CRITERIA.map(c => <div key={c}><dt>{LABELS[c]}</dt><dd>{gradeLabel(estimate.criteria![c])}</dd></div>)}
              </dl>}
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
            </div>
          </details>
        })}
      </div>
      {!!warnings.length && <details className="grade-standard-info grade-warnings">
        <summary>Measurement limitations and review notes</summary>
        <ul className="grade-blockers">{warnings.map(w => <li key={w}>{humanize(w)}</li>)}</ul>
      </details>}
      <details className="grade-standard-info">
        <summary>About estimated grades</summary>
        <p className="footnote">Based on saved centering and whitening measurements. Surface and authenticity are not evaluated. Special labels are not assigned. Below 7 means the observed candidates exceed modeled thresholds, not a confirmed professional grade. Criterion grades are eligibility estimates, not official subgrades.</p>
        <p className="footnote">Standards: {data.grades.standards_version} · Uncalibrated</p>
      </details>
    </>}
    <p className="footnote grade-limitation">Surface and authenticity not evaluated. No official grade.</p>
  </section>
}
