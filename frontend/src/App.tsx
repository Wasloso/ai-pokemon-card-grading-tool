import { useEffect, useState } from 'react'
import { getBackendStatus, type BackendStatus } from './api'
import AnalysisWorkspace from './AnalysisWorkspace'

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

  return <AnalysisWorkspace ready={ready} aiAvailable={aiAvailable}
    checking={connection.status === 'loading'} refresh={refresh}
    connectionError={connection.status === 'error' ? connection.message : null} />
}
