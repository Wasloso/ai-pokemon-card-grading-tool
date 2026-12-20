import { useId, useState } from 'react'
import { CircleCheck, CircleAlert, ScanLine, RectangleHorizontal, SquareDashed, MapPin } from 'lucide-react'
import { CRITERIA, type Criterion, type GradeBlocker, type GradeEstimate } from './gradeApi'
import { blockerComparison, blockerRegions, blockerTitle, gradeLabel, humanize, LABELS, selectTrial } from './gradeExplanationUtils'

import type { CardSide } from './api'
import { REGION_LABELS, type DamageRegion } from './damageInspection'

export type LocateDamage = (side: CardSide, region: DamageRegion) => void

const ICONS = { centering: ScanLine, corners: SquareDashed, edges: RectangleHorizontal }

function BlockerCard({ blocker: b, onLocate }: { blocker: GradeBlocker; onLocate?: LocateDamage }) {
  const regions = blockerRegions(b)
  const comparison = blockerComparison(b)
  const missing = b.code === 'measurement_unavailable' || b.code === 'missing_card_side'
  return <li className="grade-factor" data-missing={missing}>
    <div className="factor-heading"><span>{blockerTitle(b)}</span><small>{LABELS[b.side]}</small></div>
    {comparison ? <>
      <dl className="factor-values">
        <div><dt>Observed</dt><dd>{comparison.observed}</dd></div>
        <div><dt>Allowed</dt><dd>{comparison.allowed}</dd></div>
      </dl>
      <div className="factor-track" aria-hidden="true">
        <span style={{ width: `${comparison.observedPosition}%` }} />
        <i style={{ left: `${comparison.allowedPosition}%` }} />
      </div>
      <p className="factor-scale">{comparison.domain}<span>│ Limit</span></p>
    </> : !missing && (b.observed !== undefined || b.allowed !== undefined) && <p className="footnote">Observed: {b.observed ?? '—'} · Allowed: {b.allowed ?? '—'}</p>}
    {onLocate && regions.length > 0 && <div className="factor-locations">
      {regions.map(region => <button key={region} type="button" aria-label={`Locate ${REGION_LABELS[region]} on ${LABELS[b.side]}`} onClick={() => onLocate(b.side, region)}>
        <MapPin size={14} aria-hidden="true" /> Locate {REGION_LABELS[region]}
      </button>)}
    </div>}
    {(!onLocate || !regions.length) && !!b.regions?.length && <div className="factor-regions">{b.regions.map((r, i) => <span key={i}>{humanize(r)}</span>)}</div>}
    {!!b.reasons?.length && <ul className="factor-reasons">{b.reasons.map((r, i) => <li key={i}>{humanize(r)}</li>)}</ul>}
  </li>
}

function Factors({ blockers, onLocate }: { blockers: GradeBlocker[]; onLocate?: LocateDamage }) {
  return <div className="factor-groups">
    {([...CRITERIA, undefined] as const).map(criterion => {
      const group = blockers.filter(b => b.criterion === criterion)
      if (!group.length) return null
      return <section key={criterion ?? 'other'} className="factor-group">
        <h5>{criterion ? LABELS[criterion] : 'Other limitations'} <span>{group.length}</span></h5>
        <ul className="factor-list">{group.map((b, i) => <BlockerCard key={i} blocker={b} onLocate={onLocate} />)}</ul>
      </section>
    })}
  </div>
}

export default function GradeExplanation({ estimate, onLocate }: { estimate: GradeEstimate; onLocate?: LocateDamage }) {
  const targetId = useId()
  const [target, setTarget] = useState<number | null>(null)
  const [filter, setFilter] = useState<Criterion | null>(null)
  const trial = selectTrial(estimate, target)
  const blockers = trial ? [...trial.missing, ...trial.failures] : estimate.blockers
  const filtered = filter ? blockers.filter(b => b.criterion === filter) : blockers
  const missing = trial ? trial.missing.length > 0 : blockers.some(b => b.code === 'measurement_unavailable' || b.code === 'missing_card_side')
  const passes = trial ? trial.eligible : estimate.status === 'estimated' && !blockers.length
  return <div className="grade-explanation">
    {estimate.criteria && <><p className="criterion-picker-label">Criterion estimates · filter limitations</p><div className="criterion-picker" role="group" aria-label="Filter grade factors by criterion">
      {CRITERIA.map(c => {
        const item = estimate.criteria![c]
        const Icon = ICONS[c]
        const count = blockers.filter(b => b.criterion === c).length
        return <button type="button" className="criterion-tile" key={c} aria-pressed={filter === c}
          aria-label={`Filter ${LABELS[c]}, criterion estimate ${gradeLabel(item)}`}
          onClick={() => setFilter(previous => previous === c ? null : c)}>
          <span><Icon size={14} aria-hidden="true" />{LABELS[c]}</span>
          <strong data-status={item.status}>{gradeLabel(item)}</strong>
          <small>{count ? `${count} limit${count === 1 ? '' : 's'}` : 'No listed limits'}</small>
        </button>
      })}
    </div></>}
    {trial && <label className="target-grade" htmlFor={targetId}>
      <span>Compare with target grade</span>
      <select id={targetId} value={trial.grade} onChange={e => setTarget(Number(e.target.value))}>
        {estimate.rule_evaluations!.map(rule => <option key={rule.grade} value={rule.grade}>{rule.grade}</option>)}
      </select>
    </label>}
    <div className="factor-verdict" data-pass={passes} role="status">
      {passes ? <CircleCheck size={18} aria-hidden="true" /> : <CircleAlert size={18} aria-hidden="true" />}
      <div><strong>{passes ? 'Modeled criteria met' : missing ? 'Incomplete measurements' : 'Limiting factors'}</strong>
        <small>{trial ? `Target ${trial.grade} · ${blockers.length} listed limitation${blockers.length === 1 ? '' : 's'}` : 'Saved estimate · Threshold breakdown unavailable'}</small></div>
    </div>
    {filter && <div className="factor-filter"><span>{LABELS[filter]} factors</span><button type="button" onClick={() => setFilter(null)}>Show all</button></div>}
    {filtered.length ? <Factors blockers={filtered} onLocate={onLocate} /> : <p className="footnote">{filter ? 'No listed limitations for this criterion at the selected target.' : passes ? 'All available modeled criteria satisfy this threshold.' : 'No detailed limitations were reported.'}</p>}
    {estimate.criteria && <details className="grade-standard-info independent-criteria">
      <summary>Individual criterion details</summary>
      <p className="footnote">Calculated independently of the combined estimate.</p>
      {CRITERIA.map(c => {
        const item = estimate.criteria![c]
        return <section key={c}><h4>{LABELS[c]} — {gradeLabel(item)}</h4>
          {item.blockers.length ? <Factors blockers={item.blockers} onLocate={onLocate} /> : <p className="footnote">{item.status === 'estimated' ? 'No listed limitations for the criterion estimate.' : 'No detailed limitations were reported.'}</p>}
        </section>
      })}
    </details>}
  </div>
}
