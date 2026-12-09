import { useEffect, useRef, useState } from 'react'
import { artifactUrl, correctGeometry, correctCentering, resetAnalysis, type AnalysisResponse, type ConditionReport } from './api'
import BorderEditor, { type BorderMode } from './BorderEditor'
import type { Corners, Lines } from './borderMath'

const CORNERS = ['top_left', 'top_right', 'bottom_left', 'bottom_right']
const EDGES = ['top', 'right', 'bottom', 'left']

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

function ConditionTable({ title, section, names, ai = false, edges = false }: {
  title: string
  section?: ConditionReport
  names: string[]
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
                <th scope="row">{name.replaceAll('_', ' ')}</th>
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

export default function AnalysisResults({ result, ready, onResult, onBusyChange }: {
  result: AnalysisResponse
  ready: boolean
  onResult: (result: AnalysisResponse) => void
  onBusyChange: (busy: boolean) => void
}) {
  const { report, analysis_id: id } = result
  const hasCenteringImage = report.card_side === 'back' || report.centering.status !== 'unsupported_layout'
  const [view, setView] = useState(hasCenteringImage ? 'centering_preview.png' : 'rectified_preview.png')
  const [imageError, setImageError] = useState(false)
  const [mode, setMode] = useState<BorderMode | null>(null)
  const [revision, setRevision] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const request = useRef<AbortController | null>(null)
  useEffect(() => () => request.current?.abort(), [])

  async function save(action: BorderMode | 'reset', corners?: Corners, lines?: Lines) {
    if (!ready || request.current) return
    const controller = new AbortController()
    request.current = controller
    setBusy(true)
    onBusyChange(true)
    setError(null)
    try {
      const updated = action === 'reset' ? await resetAnalysis(id, controller.signal) :
        action === 'outer' && corners ? await correctGeometry(id, corners, controller.signal) :
        action === 'inner' && lines ? await correctCentering(id, lines, controller.signal) : null
      if (!updated) throw new Error('Missing correction coordinates')
      if (controller.signal.aborted) return
      onResult(updated)
      setRevision((value) => value + 1)
      setImageError(false)
      setMode(null)
      setView(updated.report.card_side === 'back' || updated.report.centering.status !== 'unsupported_layout' ? 'centering_preview.png' : 'rectified_preview.png')
    } catch (error: unknown) {
      if (!controller.signal.aborted) setError(error instanceof Error ? error.message : 'Unexpected correction error.')
    } finally {
      request.current = null
      if (!controller.signal.aborted) {
        setBusy(false)
        onBusyChange(false)
      }
    }
  }

  function openEditor(next: BorderMode) {
    setError(null)
    setMode(next)
  }

  function changeView(next: string) {
    setImageError(false)
    setView(next)
  }

  return (
    <section className="panel" aria-labelledby="results-title">
      <div className="panel-heading">
        <div><h2 id="results-title">Analysis results</h2><p>{report.card_side === 'back' ? 'Back' : 'Front'} · {report.geometry_source} geometry</p></div>
        <Status value={report.geometry_status} />
      </div>
      {report.geometry_status !== 'supported' && <p className="review-note">Outer geometry requires review. Dependent measurements may be inaccurate.</p>}
      <div className="results-grid">
        <div className="result-image-column">
          <div className="editor-actions">
            <button type="button" disabled={!ready || busy || mode !== null} onClick={() => openEditor('outer')}>Edit outer borders</button>
            <button type="button" disabled={!ready || busy || mode !== null} onClick={() => openEditor('inner')}>Edit inner borders</button>
            <button type="button" disabled={!ready || busy || mode !== null} onClick={() => void save('reset')}>Reset analysis</button>
          </div>
          {error && <p role="alert" className="error">{error}</p>}
          {busy && <p role="status" className="footnote">Updating analysis…</p>}
          {mode ? <BorderEditor key={`${revision}-${mode}`} result={result} revision={revision} mode={mode} busy={busy} disabled={!ready}
            onApply={(corners, lines) => void save(mode, corners, lines)} onCancel={() => { setMode(null); setError(null) }} /> : <>
          <div className="preview-tabs" role="group" aria-label="Card view">
            <button type="button" aria-pressed={view === 'rectified_preview.png'} onClick={() => changeView('rectified_preview.png')}>Rectified</button>
            {hasCenteringImage && <button type="button" aria-pressed={view === 'centering_preview.png'} onClick={() => changeView('centering_preview.png')}>Centering</button>}
          </div>
          <div className="result-image">
            {imageError ? <p role="alert" className="error">Could not load this image.</p> :
              <img key={`${view}-${revision}`} src={`${artifactUrl(id, view)}?revision=${revision}`} alt={view === 'centering_preview.png' ? 'Card with centering guides' : 'Rectified card with outer outline'} onError={() => setImageError(true)} />}
          </div>
          <a className="result-link" href={`${artifactUrl(id, 'outline.png')}?revision=${revision}`} target="_blank" rel="noreferrer">View original outline ↗</a>
          </>}
        </div>
        <div className="result-details">
          <section className="result-section">
            <h3>Centering</h3>
            <p className="footnote"><Status value={report.centering.status} />{report.centering.provisional && ' · Requires review'}</p>
            <Ratio title="Horizontal" labels={['Left', 'Right']} values={report.centering.horizontal} />
            <Ratio title="Vertical" labels={['Top', 'Bottom']} values={report.centering.vertical} />
          </section>
          <ConditionTable title="Corner whitening" section={report.whitening} names={CORNERS} />
          <ConditionTable title="Edge whitening" section={report.edge_whitening} names={EDGES} edges />
          <ConditionTable title="AI corner wear" section={report.corner_wear} names={CORNERS} ai />
        </div>
      </div>
      <p className="footnote">* Requires review. Whitening is a share of analyzed pixels, not a condition grade. AI scores are uncalibrated estimates of corner wear, not whitening measurements.</p>
      <p className="footnote filename">Analysis ID: {id}</p>
      <a className="result-link" href={`/api/analyses/${id}`} target="_blank" rel="noreferrer">View full JSON report ↗</a>
    </section>
  )
}
