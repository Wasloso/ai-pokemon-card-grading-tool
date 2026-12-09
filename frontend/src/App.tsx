import { useEffect, useState } from 'react'
import { getBackendStatus, type BackendStatus } from './api'

type Connection =
  | { status: 'loading' }
  | { status: 'ready'; data: BackendStatus }
  | { status: 'error'; message: string }

export default function App() {
  const [connection, setConnection] = useState<Connection>({ status: 'loading' })
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    let active = true
    const timer = window.setTimeout(() => controller.abort(), 10000)

    getBackendStatus(controller.signal)
      .then((data) => {
        if (active) setConnection({ status: 'ready', data })
      })
      .catch((error: unknown) => {
        if (!active) return
        const message = controller.signal.aborted
          ? 'Connection timed out.'
          : error instanceof Error ? error.message : 'Unexpected connection error.'
        setConnection({ status: 'error', message })
      })
      .finally(() => window.clearTimeout(timer))

    return () => {
      active = false
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [attempt])

  function refresh() {
    setConnection({ status: 'loading' })
    setAttempt((value) => value + 1)
  }

  const ready = connection.status === 'ready'
  const aiAvailable = ready && connection.data.capabilities.corner_wear

  return (
    <main className="workspace">
      <header className="header">
        <span className="brand-mark" aria-hidden="true">CG</span>
        <span className="brand">Card Grader</span>
        <span className="version">Development · 0.1</span>
      </header>
      <section className="intro">
        <p className="eyebrow">Analysis workspace</p>
        <h1>Card condition inspection</h1>
        <p>Inspect card geometry, centering and signs of wear.</p>
      </section>
      <section className="panel" aria-labelledby="connection-title">
        <div className="panel-heading">
          <div>
            <h2 id="connection-title">Backend connection</h2>
            <p>Local analysis service</p>
          </div>
          <button onClick={refresh} disabled={connection.status === 'loading'}>
            {connection.status === 'loading' ? 'Checking…' : 'Refresh status'}
          </button>
        </div>
        <div className="status-grid" aria-live="polite">
          <div className="status-item">
            <span>REST API</span>
            <strong className={ready ? 'good' : connection.status === 'error' ? 'bad' : ''}>
              {ready ? 'Connected' : connection.status === 'loading' ? 'Checking…' : 'Unavailable'}
            </strong>
          </div>
          <div className="status-item">
            <span>AI corner wear</span>
            <strong className={aiAvailable ? 'good' : ''}>
              {ready ? aiAvailable ? 'Available' : 'Disabled' : 'Unknown'}
            </strong>
          </div>
        </div>
        {connection.status === 'error' && (
          <p role="alert" className="error">{connection.message} Start the FastAPI server on port 8000, then refresh.</p>
        )}
        <p className="footnote">{ready ? `Service: ${connection.data.health.service}` : 'Waiting for a valid API response.'}</p>
      </section>
      <section className="panel next-panel">
        <h2>Card analysis</h2>
        <p>Image upload and analysis results will be added in the next development step.</p>
      </section>
    </main>
  )
}
