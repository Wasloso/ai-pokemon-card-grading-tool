import { useState } from 'react'
import { artifactUrl, type AnalysisResponse, type ConditionReport } from './api'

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

export default function AnalysisResults({ result }: { result: AnalysisResponse }) {
  const { report, analysis_id: id } = result
  const hasCenteringImage = report.card_side === 'back' || report.centering.status !== 'unsupported_layout'
  const [view, setView] = useState(hasCenteringImage ? 'centering_preview.png' : 'rectified_preview.png')
  const [imageError, setImageError] = useState(false)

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
          <div className="preview-tabs" role="group" aria-label="Card view">
            <button type="button" aria-pressed={view === 'rectified_preview.png'} onClick={() => changeView('rectified_preview.png')}>Rectified</button>
            {hasCenteringImage && <button type="button" aria-pressed={view === 'centering_preview.png'} onClick={() => changeView('centering_preview.png')}>Centering</button>}
          </div>
          <div className="result-image">
            {imageError ? <p role="alert" className="error">Could not load this image.</p> :
              <img key={view} src={artifactUrl(id, view)} alt={view === 'centering_preview.png' ? 'Card with centering guides' : 'Rectified card with outer outline'} onError={() => setImageError(true)} />}
          </div>
          <a className="result-link" href={artifactUrl(id, 'outline.png')} target="_blank" rel="noreferrer">View original outline ↗</a>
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
