import { useEffect, useRef, useState, type FormEvent } from 'react'
import { createAnalysis, createPairedAnalysis, openSession, deleteSession, MAX_IMAGE_BYTES, ACCEPTED_IMAGE_TYPES, type AnalysisResponse, type CardSide,
  type ConditionOptions, type PairedAnalysisResponse, type SessionSummary } from './api'
import AnalysisResults from './AnalysisResults'
import PairedAnalysisResults from './PairedAnalysisResults'
import Sidebar, { type Page } from './Sidebar'
import SessionHistory, { useHistoryData, downloadReport } from './SessionHistory'
import GradesPanel from './GradesPanel'
import type { ReactNode } from 'react'

interface Props {
  ready: boolean
  aiAvailable: boolean
  checking: boolean
  connectionError: string | null
  refresh: () => void
}

type PhotoSlot = CardSide | 'single'
interface Photo {
  file: File | null
  rotate: boolean
}

const EMPTY_PHOTO: Photo = { file: null, rotate: false }

function PhotoInput({ title, photo, onFile, onRotate }: {
  title: string
  photo: Photo
  onFile: (file: File | null) => boolean
  onRotate: (rotate: boolean) => void
}) {
  const [preview, setPreview] = useState<string | null>(null)
  const [failedPreview, setFailedPreview] = useState<string | null>(null)
  const { file, rotate } = photo
  useEffect(() => {
    setFailedPreview(null)
    if (!file) {
      setPreview(null)
      return
    }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  return <div className="photo-input">
    <label className="field">
      <span>{title}</span>
      <input type="file" accept={ACCEPTED_IMAGE_TYPES}
        onChange={(event) => {
          if (!onFile(event.target.files?.[0] ?? null)) event.target.value = ''
        }} />
    </label>
    <div className="upload-preview">
      {preview && failedPreview !== preview ? <img key={preview} src={preview} alt={title}
        onError={() => setFailedPreview(preview)} /> : file
        ? <p>Local preview unavailable. The server will decode the original photo during analysis.</p>
        : <p>No image selected</p>}
      {file && <span className="footnote filename">{file.name}</span>}
    </div>
    <label className="check-option"><input type="checkbox" checked={rotate}
      aria-label={`Rotate ${title.toLowerCase()} 180°`} onChange={(event) => onRotate(event.target.checked)} /> Rotate 180°</label>
  </div>
}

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
      updatePhoto(slot, { file: null })
      const label = slot === 'front' ? 'Front photo' : slot === 'back' ? 'Back photo' : 'Card photo'
      setError(next.size === 0 ? `${label} is empty.` : `${label} exceeds 15 MiB.`)
      return false
    }
    updatePhoto(slot, { file: next })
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
      <section hidden={page !== 'new'} className="panel" aria-labelledby="analysis-title">
        <h2 id="analysis-title">Card analysis</h2>
        <p>JPEG, PNG, TIFF or HEIC/HEIF, up to 15 MiB and 24 megapixels per photo.</p>
        <form onSubmit={analyze} aria-busy={busy}>
          <fieldset className="analysis-form" disabled={busy || correctionBusy || sessionBusy}>
            <label className="field analysis-mode">
              <span>Photos to analyze</span>
              <select value={paired ? 'paired' : 'single'} onChange={(event) => {
                setPaired(event.target.value === 'paired')
                clearError()
              }}>
                <option value="single">One side</option>
                <option value="paired">Front and back</option>
              </select>
            </label>
            <div>
              <div hidden={paired}>
                <PhotoInput title="Card photo" photo={photos.single}
                  onFile={(file) => selectFile('single', file)} onRotate={(rotate) => updatePhoto('single', { rotate })} />
              </div>
              <div hidden={!paired}>
                <div className="paired-photo-inputs">
                  {(['front', 'back'] as const).map((slot) =>
                    <PhotoInput key={slot} title={slot === 'front' ? 'Front photo' : 'Back photo'} photo={photos[slot]}
                      onFile={(file) => selectFile(slot, file)} onRotate={(rotate) => updatePhoto(slot, { rotate })} />
                  )}
                </div>
              </div>
            </div>
            <div className="form-controls">
              {!paired && <label className="field">
                <span>Card side</span>
                <select value={side} onChange={(event) => {
                  setSide(event.target.value === 'front' ? 'front' : 'back')
                  clearError()
                }}>
                  <option value="front">Front</option>
                  <option value="back">Back</option>
                </select>
              </label>}
              <label className="check-option"><input type="checkbox" checked={options.whitening}
                onChange={(event) => updateOptions({ whitening: event.target.checked })} /> Corner whitening</label>
              <label className="check-option"><input type="checkbox" checked={options.edge_whitening}
                onChange={(event) => updateOptions({ edge_whitening: event.target.checked })} /> Edge whitening</label>
              <label className="check-option"><input type="checkbox" checked={aiAvailable && options.corner_wear}
                disabled={!aiAvailable}
                onChange={(event) => updateOptions({ corner_wear: event.target.checked })} /> AI corner wear</label>
              {!aiAvailable && <span className="footnote">AI is not currently available.</span>}
              <button className="primary-button" type="submit" disabled={!ready || !canAnalyze || busy}>
                {busy ? 'Analyzing…' : paired ? 'Analyze both sides' : 'Analyze card'}
              </button>
            </div>
          </fieldset>
        </form>
        {busy && <p role="status" className="analysis-progress"><span className="spinner" aria-hidden="true" /> {paired ? 'Analyzing both sides…' : 'Analyzing card…'}</p>}
        {!ready && !busy && <p className="footnote">Connect to the backend before analyzing.</p>}
        {error && <p role="alert" className="error">{error}</p>}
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
