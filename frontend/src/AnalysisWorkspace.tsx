import { useEffect, useRef, useState, type FormEvent } from 'react'
import { createAnalysis, createPairedAnalysis, openSession, deleteSession, MAX_IMAGE_BYTES, type AnalysisResponse, type CardSide,
  type ConditionOptions, type PairedAnalysisResponse, type SessionSummary } from './api'
import AnalysisResults from './AnalysisResults'
import PairedAnalysisResults from './PairedAnalysisResults'
import Sidebar, { type Page } from './Sidebar'
import SessionHistory, { useHistoryData, downloadReport } from './SessionHistory'
import GradesPanel from './GradesPanel'
import type { ReactNode } from 'react'
import { Image, Images, ScanLine, ArrowRight, LoaderCircle, Info } from 'lucide-react'
import PhotoInput, { type Photo } from './PhotoInput'
import './upload.css'

interface Props {
  ready: boolean
  aiAvailable: boolean
  checking: boolean
  connectionError: string | null
  refresh: () => void
}

type PhotoSlot = CardSide | 'single'
const EMPTY_PHOTO: Photo = { file: null, rotate: false }

// Keep inspection mounted when switching views so unsaved border guides
// are preserved. Grades are calculated only from the saved server report.
function ResultTabs({ result, ready, busy, revision, children }: {
  result: AnalysisResponse | PairedAnalysisResponse
  ready: boolean
  busy: boolean
  revision: number
  children: ReactNode
}) {
  const [view, setView] = useState<'inspection' | 'grades'>('inspection')
  const paired = !('report' in result)
  const singleSide = 'report' in result ? result.report.card_side : 'front'
  return <>
    <div className="result-view-tabs preview-tabs" role="group" aria-label="Analysis result view">
      <button type="button" aria-pressed={view === 'inspection'} disabled={busy} onClick={() => setView('inspection')}>Inspection</button>
      <button type="button" aria-pressed={view === 'grades'} disabled={busy} onClick={() => setView('grades')}>Grades</button>
    </div>
    <div hidden={view !== 'inspection'}>{children}</div>
    {view === 'grades' && (ready && !busy
      ? <GradesPanel key={`${result.analysis_id}:${revision}`} analysisId={result.analysis_id} paired={paired} singleSide={singleSide} />
      : <section className="panel"><p role="status">Grades are unavailable while the analysis is updating or the backend is offline.</p></section>)}
  </>
}

export default function AnalysisWorkspace({ ready, aiAvailable, checking, connectionError, refresh }: Props) {
  const [paired, setPaired] = useState(false)
  const [side, setSide] = useState<CardSide>('back')
  const [photos, setPhotos] = useState<Record<PhotoSlot, Photo>>({
    single: EMPTY_PHOTO, front: EMPTY_PHOTO, back: EMPTY_PHOTO,
  })
  const [options, setOptions] = useState<ConditionOptions>({ whitening: true, edge_whitening: true, corner_wear: false })
  const [result, setResult] = useState<AnalysisResponse | PairedAnalysisResponse | null>(null)
  const [busy, setBusy] = useState(false)
  const [correctionBusy, setCorrectionBusy] = useState(false)
  const [sessionBusy, setSessionBusy] = useState(false)
  const [historyVersion, setHistoryVersion] = useState(0)
  const [resultEpoch, setResultEpoch] = useState(0)
  const [sessionError, setSessionError] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const request = useRef<AbortController | null>(null)
  const canAnalyze = paired ? Boolean(photos.front.file && photos.back.file) : Boolean(photos.single.file)

  useEffect(() => () => request.current?.abort(), [])

  const [page, setPage] = useState<Page>('new')
  const history = useHistoryData(ready, historyVersion)
  const locked = busy || correctionBusy || sessionBusy
  const heading = useRef<HTMLHeadingElement>(null)
  function navigate(next: Page) {
    setPage(next)
    requestAnimationFrame(() => {
      heading.current?.focus({ preventScroll: true })
      window.scrollTo(0, 0)
    })
  }

  function clearError() {
    setError(null)
  }

  function updatePhoto(slot: PhotoSlot, update: Partial<Photo>) {
    setPhotos((previous) => ({ ...previous, [slot]: { ...previous[slot], ...update } }))
    clearError()
  }

  function selectFile(slot: PhotoSlot, next: File | null) {
    if (next && (next.size === 0 || next.size > MAX_IMAGE_BYTES)) {
      const label = slot === 'front' ? 'Front photo' : slot === 'back' ? 'Back photo' : 'Card photo'
      setError(next.size === 0 ? `${label} is empty.` : `${label} exceeds 15 MiB.`)
      return false
    }
    updatePhoto(slot, { file: next, rotate: false })
    return true
  }

  function updateOptions(next: Partial<ConditionOptions>) {
    setOptions((previous) => ({ ...previous, ...next }))
    clearError()
  }

  function updateResult(updated: AnalysisResponse) {
    setHistoryVersion((value) => value + 1)
    setResult((previous) => {
      if (!previous || previous.analysis_id !== updated.analysis_id) return previous
      return 'report' in previous ? updated : { ...previous, [updated.report.card_side]: updated.report }
    })
  }

  async function analyze(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!canAnalyze || !ready || correctionBusy || sessionBusy || request.current) return
    if (result && !window.confirm('Replace the open analysis? Unsaved edits will be discarded.')) return
    const controller = new AbortController()
    request.current = controller
    setBusy(true)
    clearError()
    try {
      const condition = { ...options, corner_wear: aiAvailable && options.corner_wear }
      const { front, back, single } = photos
      if (paired && front.file && back.file) {
        const response = await createPairedAnalysis({ front: front.file, back: back.file }, {
          ...condition, rotate_front_180: front.rotate, rotate_back_180: back.rotate,
        }, controller.signal)
        if (!controller.signal.aborted) {
          setResult(response)
          navigate('analysis')
          setHistoryVersion((value) => value + 1)
        }
      } else if (!paired && single.file) {
        const response = await createAnalysis(single.file, { ...condition, side, rotate_180: single.rotate }, controller.signal)
        if (!controller.signal.aborted) {
          setResult(response)
          navigate('analysis')
          setHistoryVersion((value) => value + 1)
        }
      }
    } catch (error: unknown) {
      if (!controller.signal.aborted) {
        setError(error instanceof Error ? error.message : 'Unexpected analysis error.')
      }
    } finally {
      request.current = null
      if (!controller.signal.aborted) setBusy(false)
    }
  }

  async function manageSession(session: SessionSummary, action: 'open' | 'delete') {
    if (!ready || busy || correctionBusy || sessionBusy || request.current) return
    if (action === 'delete' && !window.confirm(`Permanently delete analysis ${session.analysis_id}, including all photos and revisions?`)) return
    if (action === 'open' && result && !window.confirm('Open saved analysis? Any unsaved border edits in the current view will be discarded.')) return
    const controller = new AbortController()
    request.current = controller
    setSessionBusy(true)
    setSessionError(null)
    try {
      if (action === 'open') {
        const saved = await openSession(session, controller.signal)
        if (!controller.signal.aborted) {
          setResult(saved)
          navigate('analysis')
          setResultEpoch((value) => value + 1)
          setError(null)
        }
      } else {
        await deleteSession(session.analysis_id, controller.signal)
        if (!controller.signal.aborted) {
          setResult((previous) => previous?.analysis_id === session.analysis_id ? null : previous)
          setHistoryVersion((value) => value + 1)
        }
      }
    } catch (failure: unknown) {
      if (!controller.signal.aborted) {
        setSessionError(failure instanceof Error ? failure.message : 'Session operation failed.')
        setHistoryVersion((value) => value + 1)
      }
    } finally {
      request.current = null
      if (!controller.signal.aborted) setSessionBusy(false)
    }
  }

  return (
    <div className="app-shell">
      <Sidebar page={page} navigate={navigate} hasResult={!!result} locked={locked}
        ready={ready} checking={checking} refresh={refresh} history={history}
        onOpen={session => void manageSession(session, 'open')} />
      <main className="workspace">
      <div className="panel-heading">
        <h1 ref={heading} tabIndex={-1}>{page === 'new' ? 'New Analysis' : page === 'analysis' ? 'Analysis' : 'History'}</h1>
        {page === 'analysis' && result && <button type="button" disabled={locked} onClick={() => downloadReport(result)}>Download saved JSON</button>}
      </div>
      {connectionError && <p role="alert" className="error">{connectionError} Check the backend on port 8000. <button onClick={refresh}>Retry</button></p>}
      <section hidden={page !== 'new'} className="new-analysis" aria-label="New card analysis">
        <p className="upload-intro">Upload card photos to inspect centering, corners and edges.</p>
        <form onSubmit={analyze} aria-busy={busy}>
          <fieldset className="upload-form" disabled={locked}>
            <div className="upload-main">
              <section className="upload-panel" aria-labelledby="upload-mode-title">
                <h2 id="upload-mode-title">Analysis mode</h2>
                <div className="upload-mode-picker" role="group" aria-label="Photos to analyze">
                  <button type="button" aria-pressed={!paired} onClick={() => { setPaired(false); clearError() }}>
                    <Image size={22} aria-hidden="true" />
                    <span><strong>Single side</strong><small>One card photo</small></span>
                  </button>
                  <button type="button" aria-pressed={paired} onClick={() => { setPaired(true); clearError() }}>
                    <Images size={22} aria-hidden="true" />
                    <span><strong>Front &amp; back</strong><small>Both sides of the card</small></span>
                  </button>
                </div>
              </section>
              <section className="upload-panel" aria-labelledby="upload-photos-title">
                <div className="upload-photo-heading">
                  <h2 id="upload-photos-title">Card photos</h2>
                  <span>{paired ? Number(!!photos.front.file) + Number(!!photos.back.file) : Number(!!photos.single.file)} / {paired ? 2 : 1} selected</span>
                </div>
                {!paired && <div className="upload-side">
                  <span>Card side</span>
                  <div className="upload-side-picker" role="group" aria-label="Card side">
                    {(['front', 'back'] as const).map(value => <button key={value} type="button" aria-pressed={side === value}
                      onClick={() => { setSide(value); clearError() }}>{value === 'front' ? 'Front' : 'Back'}</button>)}
                  </div>
                </div>}
                <div hidden={paired}>
                  <PhotoInput title="Card photo" photo={photos.single} disabled={locked}
                    onFile={(file) => selectFile('single', file)} onRotate={(rotate) => updatePhoto('single', { rotate })} />
                </div>
                <div hidden={!paired}>
                  <div className="upload-paired">
                    {(['front', 'back'] as const).map(slot =>
                      <PhotoInput key={slot} title={slot === 'front' ? 'Front photo' : 'Back photo'} photo={photos[slot]} disabled={locked}
                        onFile={(file) => selectFile(slot, file)} onRotate={(rotate) => updatePhoto(slot, { rotate })} />)}
                  </div>
                </div>
                <p className="upload-format-note">JPG / JPEG, PNG, TIF / TIFF, HEIC / HEIF · Up to 15 MiB and 24 MP per photo.</p>
                {error && <p role="alert" className="error upload-error">{error}</p>}
              </section>
            </div>
            <section className="upload-panel upload-options" aria-labelledby="upload-options-title">
              <h2 id="upload-options-title">Analysis options</h2>
              <div className="upload-always"><ScanLine size={21} aria-hidden="true" /><div><strong>Centering</strong><small>Always enabled</small></div></div>
              <label className="upload-option">
                <span><strong>Corner whitening</strong><small>Detect white marks on corners.</small></span>
                <input type="checkbox" checked={options.whitening}
                  onChange={event => updateOptions({ whitening: event.target.checked })} />
              </label>
              <label className="upload-option">
                <span><strong>Edge whitening</strong><small>Detect imperfections along edges.</small></span>
                <input type="checkbox" checked={options.edge_whitening}
                  onChange={event => updateOptions({ edge_whitening: event.target.checked })} />
              </label>
              <label className="upload-option">
                <span><strong>AI corner wear</strong><small>{aiAvailable ? 'Classify corner wear using the AI model.' : 'AI model is unavailable.'}</small></span>
                <input type="checkbox" checked={aiAvailable && options.corner_wear} disabled={!aiAvailable}
                  onChange={event => updateOptions({ corner_wear: event.target.checked })} />
              </label>
              <div className="upload-tip"><Info size={19} aria-hidden="true" /><p>Use a dark, plain background and even lighting for more reliable whitening detection.</p></div>
              <div className="upload-submit">
                <button className="primary-button upload-submit-button" type="submit" disabled={!ready || !canAnalyze || locked}>
                  {busy ? <LoaderCircle className="upload-spinner" size={19} aria-hidden="true" /> : <ScanLine size={19} aria-hidden="true" />}
                  <span>{busy ? 'Analyzing…' : paired ? 'Analyze both sides' : 'Analyze card'}</span>
                  {!busy && <ArrowRight size={18} aria-hidden="true" />}
                </button>
                {!ready && !busy ? <p className="footnote">Connect to the backend before analyzing.</p>
                  : !canAnalyze && !busy ? <p className="footnote">{paired ? 'Select front and back photos to continue.' : 'Select a card photo to continue.'}</p> : null}
                {busy && <div className="upload-running" role="status">
                  <div className="upload-progress-track" aria-hidden="true"><span /></div>
                  <p>{paired ? 'Analyzing both sides…' : 'Analyzing card…'} Results will open automatically.</p>
                </div>}
              </div>
            </section>
          </fieldset>
        </form>
      </section>
      <div hidden={page !== 'history'}>
      <SessionHistory ready={ready} disabled={locked} history={history}
        result={result} onOpen={(session) => void manageSession(session, 'open')} onDelete={(session) => void manageSession(session, 'delete')} />
      </div>
      {sessionBusy && <p role="status" className="footnote">Updating saved analyses…</p>}
      {sessionError && <p role="alert" className="error">{sessionError}</p>}
      <div hidden={page !== 'analysis'}>
      {result && <ResultTabs key={`${result.analysis_id}:${resultEpoch}`} result={result}
        ready={ready && !sessionBusy} busy={correctionBusy || sessionBusy || busy} revision={historyVersion}>
        {'report' in result
          ? <AnalysisResults result={result} ready={ready && !sessionBusy} onResult={updateResult} onBusyChange={setCorrectionBusy} />
          : <PairedAnalysisResults result={result} ready={ready && !sessionBusy} busy={correctionBusy}
            onResult={updateResult} onBusyChange={setCorrectionBusy} />}
      </ResultTabs>}
      </div>
      </main>
    </div>
  )
}
