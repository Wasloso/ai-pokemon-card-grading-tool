import { useState } from 'react'
import { Images } from 'lucide-react'
import './inspection.css'
import AnalysisResults from './AnalysisResults'
import type { AnalysisResponse, CardSide, PairedAnalysisResponse } from './api'
import type { DamageLocation, DamageRegion } from './damageInspection'
import { estimatePairedCenteringGrades, worstCentering } from './gradingStandards'

const SIDE_LABELS = { front: 'Front', back: 'Back' } as const
const SIDES = ['front', 'back'] as const

export default function PairedAnalysisResults({ result, ready, busy, onResult, onBusyChange }: {
  result: PairedAnalysisResponse
  ready: boolean
  busy: boolean
  onResult: (result: AnalysisResponse) => void
  onBusyChange: (busy: boolean) => void
}) {
  const [selectedSide, setSelectedSide] = useState<CardSide>('front')
  const [location, setLocation] = useState<DamageLocation | null>(null)
  function locate(side: CardSide, region: DamageRegion) {
    if (busy) return
    setSelectedSide(side)
    setLocation({ side, region })
  }
  const front = worstCentering(result.front.centering.horizontal, result.front.centering.vertical)
  const back = worstCentering(result.back.centering.horizontal, result.back.centering.vertical)
  const ratios = { front, back }
  const estimates = estimatePairedCenteringGrades(front, back)
  const provisional = SIDES.some((side) => result[side].geometry_status !== 'supported' || result[side].centering.provisional)

  const combinedCentering = <details className="paired-summary combined-centering">
        <summary>Combined centering estimates</summary>
      <dl className="paired-ratios">
        {SIDES.map((side) => {
          const ratio = ratios[side]
          return <div key={side}>
            <dt>{SIDE_LABELS[side]} limiting ratio</dt>
            <dd>{ratio === null ? 'Not measured' : `${ratio.toFixed(2)} / ${(100 - ratio).toFixed(2)}`}</dd>
          </div>
        })}
      </dl>
      {provisional && <p className="review-note">Centering requires verification on at least one side.</p>}
      <div className="grade-list">
        {estimates.map((estimate) => <div className="grade-row" key={estimate.grader}>
          <span className="grade-company">{estimate.grader}</span>
          <div className="grade-result">
            {estimate.status === 'unavailable' ? <strong>Requires measurements from both sides</strong> : <>
              <strong>{estimate.status === 'matched' ? estimate.grades.join(' / ') : `Below ${estimate.lowest}`}</strong>
              <small>{estimate.limitingSide === 'both' ? 'Same estimate on both sides' : `${SIDE_LABELS[estimate.limitingSide]} limits the grade`}</small>
            </>}
          </div>
        </div>)}
      </div>
      <p className="footnote">Estimates use saved centering measurements from both sides. A full grade also depends on corners, edges and surface.</p>
      </details>

  return <>
    <section className="inspection-card paired-inspection-header" aria-label="Paired analysis">
      <div className="inspection-heading">
        <div className="paired-heading"><Images size={20} aria-hidden="true" /><h2>Front &amp; back</h2></div>
        <div className="preview-tabs paired-side-picker" role="group" aria-label="Side to inspect">
          {SIDES.map((side) => <button key={side} type="button" aria-pressed={selectedSide === side}
            disabled={busy} onClick={() => setSelectedSide(side)}>{SIDE_LABELS[side]}</button>)}
        </div>
      </div>
      <a className="result-link" href={`/api/paired-analyses/${result.analysis_id}`} target="_blank" rel="noreferrer">View full JSON report ↗</a>
    </section>
    {SIDES.map((side) => <div key={side} hidden={selectedSide !== side}>
      <AnalysisResults paired result={{ analysis_id: result.analysis_id, report: result[side] }}
        ready={ready} locateRequest={location} onLocate={locate} combinedCentering={combinedCentering} onResult={onResult} onBusyChange={onBusyChange} />
    </div>)}
  </>
}
