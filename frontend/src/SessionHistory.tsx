import { useEffect, useState } from 'react'
import { listSessions, sessionReportJson, type SavedAnalysis, type SessionListResponse, type SessionSummary } from './api'

interface Props {
  ready: boolean
  disabled: boolean
  history: ReturnType<typeof useHistoryData>
  result: SavedAnalysis | null
  onOpen: (session: SessionSummary) => void
  onDelete: (session: SessionSummary) => void
}

export function downloadReport(result: SavedAnalysis) {
  const url = URL.createObjectURL(new Blob([sessionReportJson(result)], { type: 'application/json' }))
  const link = document.createElement('a')
  link.href = url
  link.download = `card-analysis-${result.analysis_id}.json`
  document.body.appendChild(link)
  try { link.click() } finally {
    link.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
}

export function useHistoryData(ready: boolean, refreshVersion: number) {
  const [data, setData] = useState<SessionListResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (!ready) {
      setData(null)
      setLoading(false)
      return
    }
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    listSessions(controller.signal).then((value) => {
      if (!controller.signal.aborted) setData(value)
    }).catch((failure: unknown) => {
      if (!controller.signal.aborted) {
        setData(null)
        setError(failure instanceof Error ? failure.message : 'Could not load saved analyses.')
      }
    }).finally(() => {
      if (!controller.signal.aborted) setLoading(false)
    })
    return () => controller.abort()
  }, [ready, refreshVersion, attempt])

  return { data, loading, error, reload: () => setAttempt(value => value + 1) }
}

export default function SessionHistory({ ready, disabled, history, result, onOpen, onDelete }: Props) {
  const { data, loading, error, reload } = history
  return <section className="panel session-history" aria-labelledby="history-title" aria-busy={loading || disabled}>
    <div className="panel-heading">
      <div><h2 id="history-title">Saved analyses</h2><p>Sessions stored by the local analysis server.</p></div>
      <div className="session-actions">
        <button type="button" disabled={!ready || disabled || loading} onClick={reload}>Refresh history</button>
        <button type="button" disabled={!result || disabled} onClick={() => result && downloadReport(result)}>Download saved JSON</button>
      </div>
    </div>
    {result && <p className="footnote">Export includes saved report data only, not unsaved border edits or image files.</p>}
    {!ready && <p className="footnote">Connect to the backend to view saved analyses.</p>}
    {ready && loading && <p role="status" className="footnote">Loading history…</p>}
    {ready && error && <p role="alert" className="error">{error}</p>}
    {ready && !loading && data?.sessions.length === 0 && <p className="footnote">No saved analyses.</p>}
    {ready && Boolean(data?.skipped) && <p className="review-note">{data?.skipped} invalid or incomplete session(s) were omitted. No files were removed.</p>}
    {ready && data && data.sessions.length > 0 && <div className="session-list">
      {data.sessions.map((session) => <div className="session-row" key={session.analysis_id}>
        <div className="session-info">
          <strong>{session.kind === 'paired' ? 'Front and back' : session.sides[0] === 'front' ? 'Front' : 'Back'}{result?.analysis_id === session.analysis_id && ' · Open'}</strong>
          <span className="footnote">Updated: {new Date(session.updated_at).toLocaleString()}</span>
          <span className="footnote filename">{session.analysis_id}</span>
        </div>
        <div className="session-actions">
          <button type="button" disabled={disabled || loading} onClick={() => onOpen(session)}>Open</button>
          <button type="button" className="session-delete" disabled={disabled || loading} onClick={() => onDelete(session)}>Delete</button>
        </div>
      </div>)}
    </div>}
  </section>
}
