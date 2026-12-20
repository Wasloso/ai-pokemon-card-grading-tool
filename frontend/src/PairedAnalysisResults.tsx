import { useCallback, useLayoutEffect, useRef, useState } from 'react'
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
  const [dirtySides, setDirtySides] = useState<Record<CardSide, boolean>>({ front: false, back: false })
  const markDirty = useCallback((side: CardSide, dirty: boolean) => {
    setDirtySides(previous => previous[side] === dirty ? previous : { ...previous, [side]: dirty })
  }, [])
  const [location, setLocation] = useState<DamageLocation | null>(null)
  const activeSideButton = useRef<HTMLButtonElement>(null)
  const focusSideButton = useRef(false)
  useLayoutEffect(() => {
    if (!focusSideButton.current) return
    focusSideButton.current = false
    activeSideButton.current?.focus({ preventScroll: true })
    activeSideButton.current?.scrollIntoView({ block: 'nearest' })
  }, [selectedSide])

  function navigate(side: CardSide) {
    if (busy || side === selectedSide) return
    focusSideButton.current = true
    setSelectedSide(side)
  }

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
    {SIDES.map((side) => <div key={side} hidden={selectedSide !== side}>
      <AnalysisResults paired result={{ analysis_id: result.analysis_id, report: result[side] }}
        ready={ready} onDirtyChange={markDirty} sideNavigation={<div className="preview-tabs preview-side-picker" role="group" aria-label="Side to inspect">
          {SIDES.map(choice => <button key={choice} type="button" aria-pressed={side === choice}
            ref={side === selectedSide && choice === side ? activeSideButton : undefined}
            disabled={busy} title={dirtySides[choice] ? `${SIDE_LABELS[choice]} — unsaved edits` : SIDE_LABELS[choice]}
            aria-description={dirtySides[choice] ? 'Unsaved edits' : undefined}
            onClick={() => navigate(choice)}>{SIDE_LABELS[choice]}{dirtySides[choice] && <span className="side-dirty-dot" aria-hidden="true" />}</button>)}
        </div>} locateRequest={location} onLocate={locate} combinedCentering={combinedCentering} onResult={onResult} onBusyChange={onBusyChange} />
    </div>)}
    <a className="result-link paired-report-link" href={`/api/paired-analyses/${result.analysis_id}`} target="_blank" rel="noreferrer">View full JSON report ↗</a>
  </>
}
