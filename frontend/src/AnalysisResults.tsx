import { useEffect, useId, useRef, useState, type ReactNode } from 'react'
import { artifactUrl, correctGeometry, correctCentering, resetAnalysis, type AnalysisResponse, type CardSide, type AnalysisTarget, type ConditionReport } from './api'
import BorderEditor from './BorderEditor'
import { Check, Undo2, RotateCcw, ExternalLink, ScanLine, CircleCheck, CircleAlert, Award, RectangleHorizontal, Search } from 'lucide-react'
import './inspection.css'
import GradeEstimates from './GradeEstimates'
import GradesPanel from './GradesPanel'
import DamageInspector from './DamageInspector'
import DamageMaskEditor from './DamageMaskEditor'
import { inspectRegion } from './damageInspection'
import { CORNER_NAMES, EDGE_NAMES, REGION_LABELS, type DamageLocation, type DamageRegion } from './damageInspection'
import { centeringRatios, initialCorners, initialLines, reprojectLines, sameCorners, sameLines, type Corners, type Lines } from './borderMath'

function percent(value: number | null | undefined): string {
  return value == null ? '—' : `${(value * 100).toFixed(2)}%`
}

function Status({ value }: { value: string }) {
  return <span className="measurement-status">{value.replaceAll('_', ' ')}</span>
}

function Ratio({ title, labels, values }: {
  title: string
  labels: [string, string]
  values: [number, number] | null
}) {
  return (
    <div className="ratio">
      <div className="ratio-heading"><span>{title}</span>
        <strong>{values ? values.map((value) => value.toFixed(2)).join(' / ') : 'Not measured'}</strong></div>
      {values && <>
        <div className="ratio-track" aria-hidden="true">
          <span style={{ flex: values[0] }} /><span style={{ flex: values[1] }} />
        </div>
        <div className="ratio-heading footnote"><span>{labels[0]}</span><span>{labels[1]}</span></div>
      </>}
    </div>
  )
}

function ConditionTable({ title, section, names, ai = false, edges = false, onInspect }: {
  title: string
  section?: ConditionReport
  names: readonly DamageRegion[]
  onInspect: (region: DamageRegion) => void
  ai?: boolean
  edges?: boolean
}) {
  return (
    <section className="result-section">
      <h3>{title}</h3>
      {!section ? <p className="footnote">Not requested</p> : <>
        <p className="footnote"><Status value={section.status} />
          {section.provisional && ' · Experimental result'}
          {edges && section.coverage !== undefined && ` · Coverage ${percent(section.coverage)}`}
        </p>
        {Object.keys(section.regions).length > 0 && <div className="table-scroll">
          <table className="condition-table">
            <thead><tr><th>Region</th><th>{ai ? 'Prediction' : 'Status'}</th>
              <th>{ai ? 'P(worn)' : 'Whitening'}</th>{edges && <th>Coverage</th>}</tr></thead>
            <tbody>{names.map((name) => {
              const item = section.regions[name]
              return <tr key={name}>
                <th scope="row"><button type="button" className="damage-region-link" onClick={() => onInspect(name)}>{name.replaceAll('_', ' ')}</button></th>
                <td>{item ? <Status value={ai ? item.prediction ?? item.status : item.status} /> : '—'}
                  {item?.provisional && <span className="review-mark" title="Requires review"> *</span>}</td>
                <td>{percent(ai ? item?.worn_probability : item?.whitening_ratio)}</td>
                {edges && <td>{percent(item?.coverage)}</td>}
              </tr>
            })}</tbody>
          </table>
        </div>}
      </>}
    </section>
  )
}

export default function AnalysisResults({ result, paired = false, ready, onResult, onBusyChange, combinedCentering, locateRequest, onLocate, sideNavigation, onDirtyChange }: {
  result: AnalysisResponse
  paired?: boolean
  locateRequest?: DamageLocation | null
  onLocate?: (side: CardSide, region: DamageRegion) => void
  combinedCentering?: ReactNode
  sideNavigation?: ReactNode
  onDirtyChange?: (side: CardSide, dirty: boolean) => void
  ready: boolean
  onResult: (result: AnalysisResponse) => void
  onBusyChange: (busy: boolean) => void
}) {
  const { report, analysis_id: id } = result
  const target: AnalysisTarget = paired ? { id, side: report.card_side } : id
  const sideLabel = report.card_side === 'front' ? 'Front' : 'Back'
  const titleId = useId()
  const captureQualityId = useId()
  const p = report.preview_padding ?? 24
  const starting = initialLines(report)
  const [corners, setCorners] = useState<Corners>(() => initialCorners(p))
  const [lines, setLines] = useState<Lines>(() => initialLines(report).lines)
  const [revision, setRevision] = useState(0)
  const [selectedRegion, setSelectedRegion] = useState<DamageRegion>('top_left')
  const [localRequest, setLocalRequest] = useState<DamageLocation | null>(null)
  const [highlight, setHighlight] = useState<DamageLocation | null>(null)
  const previewRef = useRef<HTMLDivElement>(null)
  const gradesRef = useRef<HTMLElement>(null)
  const centeringRef = useRef<HTMLElement>(null)
  const damageRef = useRef<HTMLDivElement>(null)
  const sections = [
    { key: 'preview', label: 'Card preview', Icon: ScanLine, ref: previewRef },
    { key: 'grades', label: 'Grades', Icon: Award, ref: gradesRef },
    { key: 'centering', label: 'Centering', Icon: RectangleHorizontal, ref: centeringRef },
    { key: 'damage', label: 'Damage', Icon: Search, ref: damageRef },
  ] as const

  function jumpTo(element: HTMLElement | null) {
    element?.scrollIntoView({ block: 'start', inline: 'nearest', behavior: 'instant' })
    element?.focus({ preventScroll: true })
  }
  const location = paired ? locateRequest : localRequest
  useEffect(() => {
    if (!location || location.side !== report.card_side) return
    setHighlight(location)
    setSelectedRegion(location.region)
    // The paired view has already made this side visible when the effect runs.
    jumpTo(previewRef.current)
  }, [location, report.card_side])
  const [busy, setBusy] = useState(false)
  const [editing, setEditing] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const request = useRef<AbortController | null>(null)
  useEffect(() => () => request.current?.abort(), [])

  const outerChanged = !sameCorners(corners, initialCorners(p))
  const innerChanged = !sameLines(lines, starting.lines)
  const dirty = outerChanged || innerChanged
  useEffect(() => { onDirtyChange?.(report.card_side, dirty) }, [dirty, report.card_side, onDirtyChange])
  const projected = reprojectLines(corners, lines, p)
  const draft = dirty && projected && (!starting.estimated || innerChanged) ? centeringRatios(projected, p) : null

  const horizontal = dirty ? draft?.horizontal ?? null : report.centering.horizontal
  const vertical = dirty ? draft?.vertical ?? null : report.centering.vertical

  function accept(updated: AnalysisResponse, pendingLines?: Lines) {
    setHighlight(null)
    onResult(updated)
    setCorners(initialCorners(updated.report.preview_padding ?? 24))
    setLines(pendingLines ?? initialLines(updated.report).lines)
    setRevision((value) => value + 1)
  }

  function inspect(region: DamageRegion) {
    if (editing) return
    setSelectedRegion(region)
    jumpTo(damageRef.current)
  }

  function locate(side: CardSide, region: DamageRegion) {
    if (busy || editing) return
    if (paired) onLocate?.(side, region)
    else if (side === report.card_side) setLocalRequest({ side, region })
  }

  function discard() {
    setCorners(initialCorners(p))
    setLines(starting.lines)
    setError(null)
  }

  async function save(reset = false) {
    if (editing || !ready || request.current || (!reset && (!dirty || (innerChanged && !projected)))) return
    const manual = [report.whitening, report.edge_whitening].some(section => Object.values(section?.regions ?? {}).some(item => item.measurement_source === 'manual'))
    if ((outerChanged || reset) && manual && !window.confirm('This operation replaces the active manual damage masks. Continue?')) return
    const controller = new AbortController()
    request.current = controller
    setBusy(true)
    onBusyChange(true)
    setError(null)
    let geometrySaved = false
    try {
      if (reset) {
        const updated = await resetAnalysis(target, controller.signal)
        if (!controller.signal.aborted) accept(updated)
      } else {
        if (outerChanged) {
          const updated = await correctGeometry(target, corners, controller.signal)
          if (controller.signal.aborted) return
          geometrySaved = true
          // Publish the successful revision before attempting a second independent PATCH.
          accept(updated, innerChanged && projected ? projected : undefined)
        }
        if (innerChanged && projected) {
          const updated = await correctCentering(target, projected, controller.signal)
          if (!controller.signal.aborted) accept(updated)
        }
      }
    } catch (error: unknown) {
      if (!controller.signal.aborted) {
        const detail = error instanceof Error ? error.message : 'Unexpected correction error.'
        setError(geometrySaved ? `Outer geometry was saved. Inner correction was not confirmed. ${detail} Check the report before retrying.` : detail)
      }
    } finally {
      request.current = null
      if (!controller.signal.aborted) {
        setBusy(false)
        onBusyChange(false)
      }
    }
  }

  return (
    <section className="inspection-workspace" aria-labelledby={titleId}>
      <div className="inspection-heading">
        <div>
          <h2 id={titleId}>{`${sideLabel} inspection`}</h2>
          <p>{report.geometry_source} geometry</p>
        </div>
        <span className="inspection-status" data-supported={report.geometry_status === 'supported'}>{report.geometry_status === 'supported' ? <CircleCheck size={17} aria-hidden="true" /> : <CircleAlert size={17} aria-hidden="true" />}<Status value={report.geometry_status} /></span>
      </div>
      {report.geometry_status !== 'supported' && <p className="review-note">Outer geometry requires review. Dependent measurements may be inaccurate.</p>}
      {report.capture_quality && <details className="capture-quality inspection-quality" open={report.capture_quality.issues.length > 0} aria-labelledby={captureQualityId}>
        <summary id={captureQualityId}>Photo quality <span className={report.capture_quality.issues.length ? 'review-note' : 'good'}>{report.capture_quality.issues.length ? `${report.capture_quality.issues.length} warning(s)` : 'No obvious issues'}</span></summary>
        {report.capture_quality.issues.length ? <>
          <p className="review-note">Consider retaking this photo.</p>
          <ul>{report.capture_quality.issues.map((issue) => <li key={issue.code}>{issue.message}</li>)}</ul>
        </> : <p className="footnote">No obvious photo quality issues detected.</p>}
      </details>}
      <nav className="inspection-navigation" aria-label="Inspection sections">
        {sections.map(({ key, label, Icon, ref }) => <button key={key} type="button"
          aria-controls={`${titleId}-${key}`} onClick={() => jumpTo(ref.current)}>
          <Icon size={16} aria-hidden="true" /><span>{label}</span>
        </button>)}
      </nav>
      <div className="results-grid inspection-grid">
        <div ref={previewRef} id={`${titleId}-preview`} tabIndex={-1} className="result-image-column inspection-card inspection-anchor">
          <div className="inspection-card-heading">
            <h3><ScanLine size={19} aria-hidden="true" /> Card preview</h3>
            <div className="preview-heading-actions">
              {sideNavigation}
              <span className={dirty ? 'review-note' : 'footnote'}>{dirty ? 'Unsaved edits' : 'Saved analysis'}</span>
            </div>
          </div>
          <div className="editor-actions inspection-actions">
            <button type="button" className="primary-button" disabled={!ready || busy || editing || !dirty || (innerChanged && !projected)} onClick={() => void save()}><Check size={17} aria-hidden="true" /> {busy ? 'Updating…' : 'Apply changes'}</button>
            <button type="button" disabled={busy || editing || !dirty} onClick={discard}><Undo2 size={17} aria-hidden="true" /> Discard edits</button>
            <button type="button" disabled={!ready || busy || editing} onClick={() => void save(true)}><RotateCcw size={17} aria-hidden="true" /> Reset analysis</button>
          </div>
          {highlight && <div className="damage-location-bar" role="status">
            <span>Located: {sideLabel} · {REGION_LABELS[highlight.region]} · Saved region</span>
            <div><button type="button" disabled={busy || editing} onClick={() => inspect(highlight.region)}>View close-up</button>
              <button type="button" onClick={() => setHighlight(null)}>Clear</button></div>
          </div>}
          <BorderEditor key={revision} target={target} padding={p} revision={revision} corners={corners} lines={lines}
            busy={busy || editing} disabled={!ready} estimated={starting.estimated} highlight={highlight} onCorners={setCorners} onLines={setLines} />
          {error && <p role="alert" className="error">{error}</p>}
          {busy && <p role="status" className="footnote">Updating analysis…</p>}
          {!projected && dirty && <p className="review-note">Inner guides must fit inside the outer outline for a valid live measurement.</p>}
          {outerChanged && <p className="footnote">Saving outer changes recalculates geometry and condition. {innerChanged ? 'Edited inner lines will be mapped onto the new preview and saved next.' : 'Inner borders will be detected again automatically.'}</p>}
          <a className="result-link" href={artifactUrl(target, 'outline.png', revision)} target="_blank" rel="noreferrer">View saved original outline <ExternalLink size={14} aria-hidden="true" /></a>
        </div>
        <div className="result-details inspection-card inspection-summary">
          <GradesPanel sectionRef={gradesRef} sectionId={`${titleId}-grades`} side={report.card_side} dirty={dirty} onLocate={!busy && !editing ? locate : undefined} />
          <section ref={centeringRef} id={`${titleId}-centering`} tabIndex={-1} className="result-section inspection-anchor" aria-label="Centering">
            <h3>Centering</h3>
            <p className="footnote">{dirty ? 'Live preview · Unsaved' : <><Status value={report.centering.status} />{report.centering.provisional && ' · Requires review'}</>}</p>
            <Ratio title="Horizontal" labels={['Left', 'Right']} values={horizontal} />
            <Ratio title="Vertical" labels={['Top', 'Bottom']} values={vertical} />
            {dirty && !draft && <p className="review-note">Adjust the guides to obtain a valid preview.</p>}
            {outerChanged && draft && <p className="footnote">Estimated after rectifying the edited outline. Nonparallel inner edges are approximated by straight, axis-aligned lines.</p>}
          </section>
          <GradeEstimates side={report.card_side} horizontal={horizontal} vertical={vertical}
            dirty={dirty} provisional={dirty || report.geometry_status !== 'supported' || Boolean(report.centering.provisional)} />
          {combinedCentering}
          {outerChanged && <p className="review-note">Condition results below are from the saved analysis; apply changes to update them.</p>}
          <ConditionTable title="Corner whitening" section={report.whitening} names={CORNER_NAMES} onInspect={inspect} />
          <ConditionTable title="Edge whitening" section={report.edge_whitening} names={EDGE_NAMES} onInspect={inspect} edges />
          <ConditionTable title="AI corner wear" section={report.corner_wear} names={CORNER_NAMES} onInspect={inspect} ai />
        </div>
      </div>
      <div ref={damageRef} id={`${titleId}-damage`} tabIndex={-1} className="damage-anchor inspection-card inspection-damage inspection-anchor">
        {editing ? <DamageMaskEditor target={target} region={selectedRegion}
          originalUrl={artifactUrl(target, inspectRegion(report, selectedRegion).paths.original!, revision)}
          onCancel={() => { setEditing(false); onBusyChange(false) }}
          onSaved={updated => { accept(updated); setEditing(false); onBusyChange(false) }} /> :
          <DamageInspector target={target} report={report} revision={revision} selected={selectedRegion} location={highlight} onSelect={setSelectedRegion} outerChanged={outerChanged} busy={busy}
            editDisabled={!ready || dirty} onEdit={() => { setEditing(true); onBusyChange(true) }} />}
      </div>
      <p className="footnote">* Requires review. Whitening is a share of analyzed pixels, not a condition grade. AI scores are uncalibrated estimates of corner wear, not whitening measurements.</p>
      {!paired && <>
        <p className="footnote filename">Analysis ID: {id}</p>
        <a className="result-link" href={`/api/analyses/${id}`} target="_blank" rel="noreferrer">View full JSON report ↗</a>
      </>}
    </section>
  )
}
