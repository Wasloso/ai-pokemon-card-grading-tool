import { useEffect, useRef, useState } from 'react'
import { Plus, ScanLine, History, Clock, PanelLeft, CircleCheck, CircleAlert, LoaderCircle } from 'lucide-react'
import type { SessionSummary } from './api'
import type { useHistoryData } from './SessionHistory'
import './sidebar.css'

export type Page = 'new' | 'analysis' | 'history'
interface Props {
  page: Page
  navigate: (page: Page) => void
  hasResult: boolean
  ready: boolean
  checking: boolean
  refresh: () => void
  locked: boolean
  history: ReturnType<typeof useHistoryData>
  onOpen: (session: SessionSummary) => void
}

export default function Sidebar({ page, navigate, hasResult, ready, checking, refresh, locked, history, onOpen }: Props) {
  const [open, setOpen] = useState(false)
  const [recent, setRecent] = useState(false)
  const rail = useRef<HTMLElement>(null)
  const toggle = useRef<HTMLButtonElement>(null)
  const Status = checking ? LoaderCircle : ready ? CircleCheck : CircleAlert
  const label = checking ? 'Checking…' : ready ? 'Connected' : 'Disconnected'
  const sessions = [...(history.data?.sessions ?? [])]
    .sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at)).slice(0, 5)

  useEffect(() => {
    function outside(event: PointerEvent) {
      if (!rail.current?.contains(event.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', outside)
    function escape(event: KeyboardEvent) {
      if (event.key === 'Escape') setOpen(false)
    }
    document.addEventListener('keydown', escape)
    return () => {
      document.removeEventListener('pointerdown', outside)
      document.removeEventListener('keydown', escape)
    }
  }, [])

  return <aside className="nav-rail" ref={rail} data-open={open}
    onPointerEnter={e => { if (e.pointerType === 'mouse' && window.matchMedia('(hover: hover) and (pointer: fine)').matches) setOpen(true) }}
    onPointerLeave={e => {
      if (e.pointerType === 'mouse' && !rail.current?.querySelector(':focus-visible')) setOpen(false)
    }}
    onFocus={e => { if (e.target.matches(':focus-visible')) setOpen(true) }}
    onBlur={e => { if (!e.currentTarget.contains(e.relatedTarget)) setOpen(false) }}
    onKeyDown={e => {
      if (e.key === 'Escape') { toggle.current?.focus(); setOpen(false) }
    }}>
    <button className="rail-item rail-brand" ref={toggle} aria-label="Toggle navigation" aria-expanded={open}
      onClick={() => setOpen(!open)}><PanelLeft /><span>Card Grader</span></button>
    <nav aria-label="Workspace">
      {([['new', 'New Analysis', Plus], ['analysis', 'Analysis', ScanLine], ['history', 'History', History]] as const)
        .map(([id, title, Icon]) => <button key={id} className="rail-item" aria-label={title} title={title}
          disabled={locked || (id === 'analysis' && !hasResult)}
          aria-current={page === id ? 'page' : undefined}
          onClick={() => { setOpen(false); navigate(id) }}>
          <Icon /><span>{title}</span>
        </button>)}
      <button className="rail-item" aria-label="Recent Analyses" title="Recent Analyses" aria-expanded={open && recent}
        aria-controls="recent-list" onClick={() => { setRecent(!open || !recent); setOpen(true) }}>
        <Clock /><span>Recent Analyses</span>
      </button>
      <div id="recent-list" hidden={!open || !recent}>
        {!ready || history.loading || history.error || !sessions.length
          ? <p className="footnote">{!ready ? 'Waiting for connection' : history.loading ? 'Loading…' : history.error || 'No saved analyses'}</p>
          : sessions.map(s => <button key={s.analysis_id} disabled={locked}
            onClick={() => { setOpen(false); onOpen(s) }}>
            {s.kind === 'paired' ? 'Front and back' : s.sides[0] === 'front' ? 'Front' : 'Back'} · {s.analysis_id.slice(0, 6)}
            <time dateTime={s.updated_at}>{new Date(s.updated_at).toLocaleString()}</time>
          </button>)}
      </div>
    </nav>
    <button className="rail-item rail-status" aria-label={label + ' — refresh backend status'}
      title="Refresh backend status" disabled={checking || locked} onClick={refresh}>
      <Status aria-hidden="true" className={checking ? 'rail-spinner' : ready ? 'good' : 'bad'} /><span aria-live="polite">{label}</span>
    </button>
  </aside>
}
