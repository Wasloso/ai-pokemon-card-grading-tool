import { useEffect, useRef, useState, type PointerEvent } from 'react'
import { correctDamage, getDamageEditor, type AnalysisResponse, type AnalysisTarget, type DamageEditorState } from './api'
import { decodeMask, encodeMask, paintMask, type PixelPoint } from './damageMaskMath'
import { REGION_LABELS, type DamageRegion } from './damageInspection'

const HISTORY_LIMIT = 20

export default function DamageMaskEditor({ target, region, originalUrl, onSaved, onCancel }: {
  target: AnalysisTarget
  region: DamageRegion
  originalUrl: string
  onSaved: (result: AnalysisResponse) => void
  onCancel: () => void
}) {
  const [state, setState] = useState<DamageEditorState | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [loaded, setLoaded] = useState(false)
  const [mode, setMode] = useState<'add' | 'remove'>('add')
  const [radius, setRadius] = useState(3)
  const [zoom, setZoom] = useState(2)
  const [showAllowed, setShowAllowed] = useState(false)
  const [showMask, setShowMask] = useState(true)
  const [count, setCount] = useState(0)
  const [dirty, setDirty] = useState(false)
  const [history, setHistory] = useState({ undo: 0, redo: 0 })
  const canvas = useRef<HTMLCanvasElement>(null)
  const mask = useRef<Uint8Array | null>(null)
  const allowed = useRef<Uint8Array | null>(null)
  const undo = useRef<string[]>([])
  const redo = useRef<string[]>([])
  const stroke = useRef<{ id: number; last: PixelPoint; before: string } | null>(null)
  const request = useRef<AbortController | null>(null)
  const targetId = typeof target === 'string' ? target : target.id
  const side = typeof target === 'string' ? undefined : target.side

  useEffect(() => {
    const controller = new AbortController()
    void getDamageEditor(side ? { id: targetId, side } : targetId, region, controller.signal).then(data => {
      if (controller.signal.aborted) return
      const draft = decodeMask(data.mask, data.width * data.height)
      const permitted = decodeMask(data.allowed, draft.length)
      if (draft.some((v, i) => v && !permitted[i])) throw new Error('Saved mask exceeds the analysis band')
      mask.current = draft
      allowed.current = permitted
      setCount(draft.reduce((a, b) => a + b, 0))
      setState(data)
    }).catch((e: unknown) => { if (!controller.signal.aborted) setError(e instanceof Error ? e.message : 'Could not open editor') })
    return () => { controller.abort(); request.current?.abort() }
  }, [targetId, side, region])

  function redraw() {
    const surface = canvas.current
    const draft = mask.current
    const permit = allowed.current
    if (!surface || !draft || !permit) return
    const ctx = surface.getContext('2d')
    if (!ctx) return
    const image = ctx.createImageData(surface.width, surface.height)
    for (let i = 0; i < draft.length; i++) {
      const offset = i * 4
      if (showMask && draft[i]) { image.data[offset] = 255; image.data[offset+3] = 166 }
      else if (showAllowed && permit[i]) { image.data[offset+1] = 180; image.data[offset+2] = 255; image.data[offset+3] = 65 }
    }
    ctx.putImageData(image, 0, 0)
  }
  useEffect(redraw, [state, showAllowed, showMask])

  function point(event: PointerEvent<HTMLCanvasElement>): PixelPoint {
    const rect = event.currentTarget.getBoundingClientRect()
    return { x: Math.max(0, Math.min(event.currentTarget.width - 1, Math.floor((event.clientX - rect.left) * event.currentTarget.width / rect.width))),
      y: Math.max(0, Math.min(event.currentTarget.height - 1, Math.floor((event.clientY - rect.top) * event.currentTarget.height / rect.height))) }
  }
  function paint(from: PixelPoint, to: PixelPoint) {
    if (!state || !mask.current || !allowed.current) return
    const delta = paintMask(mask.current, allowed.current, state.width, state.height, from, to, radius, mode === 'add' ? 1 : 0)
    if (delta) setCount(value => value + delta)
    redraw()
  }
  function start(event: PointerEvent<HTMLCanvasElement>) {
    if (saving || !loaded || !mask.current || stroke.current || event.button !== 0 || !showMask) return
    const p = point(event)
    stroke.current = { id: event.pointerId, last: p, before: encodeMask(mask.current) }
    event.currentTarget.setPointerCapture(event.pointerId)
    paint(p, p)
  }
  function move(event: PointerEvent<HTMLCanvasElement>) {
    if (stroke.current?.id !== event.pointerId) return
    const p = point(event)
    paint(stroke.current.last, p)
    stroke.current.last = p
  }
  function finish(event: PointerEvent<HTMLCanvasElement>) {
    if (stroke.current?.id !== event.pointerId || !mask.current) return
    const before = stroke.current.before
    stroke.current = null
    const after = encodeMask(mask.current)
    if (before !== after) {
      undo.current.push(before)
      if (undo.current.length > HISTORY_LIMIT) undo.current.shift()
      redo.current = []
      setDirty(after !== state?.mask)
      setHistory({ undo: undo.current.length, redo: 0 })
    }
  }
  function restore(direction: 'undo' | 'redo') {
    if (!mask.current || !state || saving || stroke.current) return
    const from = direction === 'undo' ? undo.current : redo.current
    const to = direction === 'undo' ? redo.current : undo.current
    const previous = from.pop()
    if (previous === undefined) return
    to.push(encodeMask(mask.current))
    mask.current = decodeMask(previous, mask.current.length)
    setCount(mask.current.reduce((a,b) => a+b, 0))
    setDirty(previous !== state.mask)
    setHistory({ undo: undo.current.length, redo: redo.current.length })
    redraw()
  }
  function restoreAutomatic() {
    if (!state?.automatic || !mask.current || saving || stroke.current) return
    const before = encodeMask(mask.current)
    if (before === state.automatic) return
    const next = decodeMask(state.automatic, mask.current.length)
    if (next.some((value, i) => value && !allowed.current?.[i])) { setError('Automatic mask exceeds the editable band'); return }
    undo.current.push(before)
    if (undo.current.length > HISTORY_LIMIT) undo.current.shift()
    redo.current = []
    mask.current = next
    setCount(next.reduce((a,b) => a+b, 0))
    setDirty(state.automatic !== state.mask)
    setHistory({ undo: undo.current.length, redo: 0 })
    redraw()
  }
  async function save() {
    if (!state || !mask.current || !loaded || !dirty || stroke.current || request.current) return
    const controller = new AbortController()
    request.current = controller
    setSaving(true); setError(null)
    try {
      const result = await correctDamage(target, region, state.revision, encodeMask(mask.current), controller.signal)
      if (!controller.signal.aborted) onSaved(result)
    } catch (e: unknown) {
      if (!controller.signal.aborted) setError(e instanceof Error ? e.message : 'Could not save mask')
    } finally { request.current = null; if (!controller.signal.aborted) setSaving(false) }
  }

  return <section className="damage-inspector" aria-busy={saving}>
    <h3>Manual damage editor – {REGION_LABELS[region]}</h3>
    <p className="footnote">Paint only inside the evaluated band. Changes are saved as a new revision. The original automatic mask is preserved.</p>
    {error && <p className="error" role="alert">{error}</p>}
    {!state && !error && <p role="status">Loading mask…</p>}
    {state && <>
      <div className="damage-tabs">
        <button type="button" aria-pressed={mode === 'add'} disabled={saving} onClick={() => setMode('add')}>Add damage</button>
        <button type="button" aria-pressed={mode === 'remove'} disabled={saving} onClick={() => setMode('remove')}>Remove damage</button>
        <button type="button" disabled={saving || !history.undo} onClick={() => restore('undo')}>Undo</button>
        <button type="button" disabled={saving || !history.redo} onClick={() => restore('redo')}>Redo</button>
        {state.automatic && <button type="button" disabled={saving} onClick={restoreAutomatic}>Restore automatic mask</button>}
        <label>Brush radius: {radius} px <input type="range" min={1} max={16} value={radius} disabled={saving} onChange={event => setRadius(Number(event.target.value))}/></label>
      </div>
      <div className="damage-zoom">
        {[0,1,2,4].map(value => <button key={value} type="button" aria-pressed={zoom === value} disabled={saving} onClick={() => setZoom(value)}>{value ? `${value * 100}%` : 'Fit'}</button>)}
        <label><input type="checkbox" checked={showMask} onChange={e => setShowMask(e.target.checked)}/> Show mask</label>
        <label><input type="checkbox" checked={showAllowed} onChange={e => setShowAllowed(e.target.checked)}/> Show editable band</label>
      </div>
      <div className="manual-damage-scroll">
        <div className="manual-damage-stage" style={{ width: zoom ? state.width * zoom : '100%', maxWidth: zoom ? 'none' : state.width, aspectRatio: `${state.width}/${state.height}` }}>
          <img src={originalUrl} alt="Original native crop" draggable={false} onLoad={e => {
            if (e.currentTarget.naturalWidth === state.width && e.currentTarget.naturalHeight === state.height) setLoaded(true)
            else setError('Crop dimensions changed. Reopen the editor.')
          }} onError={() => setError('Could not load crop')}/>
          <canvas ref={canvas} width={state.width} height={state.height} aria-label="Damage mask painting surface" onPointerDown={start} onPointerMove={move} onPointerUp={finish} onPointerCancel={finish} onLostPointerCapture={finish}/>
        </div>
      </div>
      <p className="footnote">Marked pixels: {count} · Physical measurements and severity are recalculated on save.</p>
    </>}
    <div className="editor-actions">
      <button type="button" className="primary-button" disabled={!loaded || !dirty || saving} onClick={() => void save()}>{saving ? 'Saving…' : 'Apply mask changes'}</button>
      <button type="button" disabled={saving} onClick={() => { if (!dirty || window.confirm('Discard unsaved mask edits?')) onCancel() }}>Close / discard</button>
    </div>
  </section>
}