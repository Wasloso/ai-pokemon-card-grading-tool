import { createContext, useContext, useEffect, useId, useState, type ReactNode, type Ref } from 'react'
import { RefreshCw, ChevronDown } from 'lucide-react'
import './grades-panel.css'
import type { CardSide } from './api'
import { CRITERIA, GRADERS, getGrades, type GradeResponse } from './gradeApi'
import { LABELS, gradeLabel, humanize } from './gradeExplanationUtils'
import GradeExplanation, { type LocateDamage } from './GradeExplanation'

type Scope = CardSide | 'card'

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

export default function GradesPanel({ side, dirty, onLocate, sectionRef, sectionId }: { side: CardSide; dirty: boolean; onLocate?: LocateDamage; sectionRef?: Ref<HTMLElement>; sectionId?: string }) {
  const state = useContext(GradeContext)
  const titleId = useId()
  const [includeReview, setIncludeReview] = useState(true)
  if (!state) return null
  const { paired, mode, setMode, data, error, available, busy, refresh } = state
  const scope: Scope = paired && mode === 'card' ? 'card' : side
  const selectedSides: CardSide[] = scope === 'card' ? ['front', 'back'] : [scope]
  const hasPreview = data && GRADERS.some(grader => {
    const entry = data.grades.graders[grader]
    return (scope === 'card' ? entry.card : entry.faces[scope])?.review_preview
  })
  const warnings = data ? [...new Set(selectedSides.flatMap(s => data.grades.observations[s]?.review_reasons ?? []))].sort() : []

  return <section ref={sectionRef} id={sectionId} tabIndex={-1} className="result-section inline-grades inspection-anchor" aria-labelledby={titleId}>
    <div className="inline-grades-heading">
      <h3 id={titleId}>{scope === 'card' ? 'Estimated grades' : LABELS[scope] + ' only · Estimated grades'}</h3>
      <button type="button" className="grade-refresh" title="Refresh saved grades" aria-label="Refresh saved grades"
        disabled={!available || (!data && !error)} onClick={refresh}><RefreshCw size={16} aria-hidden="true" /></button>
    </div>
    <p className="footnote">Experimental · Saved measurements only</p>
    {paired ? <div className="preview-tabs inline-grade-scope" role="group" aria-label="Grade estimate scope">
      <button type="button" aria-pressed={mode === 'card'} onClick={() => setMode('card')}>Both sides</button>
      <button type="button" aria-pressed={mode === 'side'} onClick={() => setMode('side')}>{LABELS[side]} only</button>
    </div> : null}
    {scope !== 'card' && <p className="review-note grade-scope-note">
      <strong>{LABELS[scope]} only.</strong> These estimates cover one side. The other side may lower the overall grade.
    </p>}
    {dirty && <p className="review-note">Unsaved edits affect live centering only. Apply changes to update these grades.</p>}
    {!available ? <p role="status" className="footnote">{busy ? 'Grades will refresh after the analysis updates.' : 'Grades unavailable while the backend is offline.'}</p>
      : error ? <p role="alert" className="error">{error}</p> : !data ? <p role="status" className="footnote">Loading grades…</p> : <>
      {hasPreview && <div className="grade-review-preview">
        <label><input type="checkbox" checked={includeReview}
          onChange={event => setIncludeReview(event.target.checked)} /> Include measurements needing review</label>
        <p>{includeReview
          ? 'Preview only. Check the outer frame, inner lines and whitening masks. Reflections can lower these estimates.'
          : 'Estimates are withheld where saved measurements need review.'}</p>
      </div>}
      <div className="inline-grade-grid">
        {GRADERS.map(grader => {
          const entry = data.grades.graders[grader]
          const saved = scope === 'card' ? entry.card : entry.faces[scope]
          const preview = includeReview && saved?.review_preview
          const estimate = preview || saved
          if (!estimate) return null
          const partial = scope !== 'card' && estimate.status === 'incomplete' && estimate.criteria
          return <details className="inline-grade-card" key={`${grader}:${scope}`}>
            <summary aria-label={`${grader} ${LABELS[scope]} estimated grade: ${gradeLabel(estimate)}. Show details`}>
              <span className="inline-grade-brand">{grader}{preview && <small className="grade-preview-label">Preview</small>}</span>
              <strong className={'grade-number ' + (estimate.status === 'estimated' ? '' : 'grade-unavailable')}>{partial ? 'Incomplete' : gradeLabel(estimate)}</strong>
              <ChevronDown size={16} aria-hidden="true" className="grade-chevron" />
            </summary>
            <div className="inline-grade-details">
              <GradeExplanation estimate={estimate} onLocate={onLocate} />
            </div>
          </details>
        })}
      </div>
      {scope !== 'card' && GRADERS.some(grader => {
        const saved = data.grades.graders[grader].faces[scope]
        return (includeReview && saved?.review_preview || saved)?.status === 'incomplete'
      }) && <p className="review-note">Open an incomplete estimate to see the available scores for {CRITERIA.map(c => LABELS[c]).join(', ')}. All three are needed for a side grade.</p>}
      {scope === 'card' && data.grades.bgs_preview && (includeReview || !data.grades.graders.BGS.card.review_preview) &&
        <section className="grade-review-preview" aria-label="Experimental BGS comparison">
          <strong>BGS · Calibrated preview · {data.grades.bgs_preview.grade}</strong>
          <p>Centering {data.grades.bgs_preview.centering} · Corners {data.grades.bgs_preview.corners} · Edges {data.grades.bgs_preview.edges}</p>
          <p>Both sides · Experimental fit on 32 pairs per criterion. Corners and edges can each score 8 or 9. Centering uses the existing limits. Surface excluded.</p>
        </section>}
      {!!warnings.length && <details className="grade-standard-info grade-warnings">
        <summary>Measurement limitations and review notes</summary>
        <ul className="grade-blockers">{warnings.map(w => <li key={w}>{humanize(w)}</li>)}</ul>
      </details>}
      <details className="grade-standard-info">
        <summary>About estimated grades</summary>
        <p className="footnote">Based on saved centering and whitening measurements. Surface and authenticity are not evaluated. Special labels are not assigned. Below 7 means the observed candidates exceed modeled thresholds, not a confirmed professional grade. Criterion grades are eligibility estimates, not official subgrades.</p>
        <p className="footnote">Standards: {data.grades.standards_version} · Main estimates use the original rules</p>
      </details>
    </>}
    <p className="footnote grade-limitation">Surface and authenticity not evaluated. No official grade.</p>
  </section>
}
