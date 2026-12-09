import { useRef, useState, type PointerEvent, type KeyboardEvent } from 'react'
import { artifactUrl, type AnalysisResponse } from './api'
import { centeringRatios, initialCorners, initialLines, moveCorner, moveLine, previewSize,
  type Corners, type Lines, type Point } from './borderMath'

export type BorderMode = 'outer' | 'inner'
interface Props {
  result: AnalysisResponse
  revision: number
  mode: BorderMode
  busy: boolean
  disabled: boolean
  onApply: (corners: Corners, lines: Lines) => void
  onCancel: () => void
}

export default function BorderEditor({ result, revision, mode, busy, disabled, onApply, onCancel }: Props) {
  const p = result.report.preview_padding ?? 24
  const { width, height } = previewSize(p)
  const [corners, setCorners] = useState(() => initialCorners(p))
  const [initial] = useState(() => initialLines(result.report))
  const [lines, setLines] = useState(initial.lines)
  const [imageState, setImageState] = useState<'loading' | 'ready' | 'error'>('loading')
  const svg = useRef<SVGSVGElement>(null)
  const drag = useRef<{ index: number; pointer: number } | null>(null)
  const locked = busy || disabled || imageState !== 'ready'
  const ratios = centeringRatios(lines, p)

  function start(event: PointerEvent<SVGElement>, index: number) {
    if (locked || drag.current || event.button !== 0 || !svg.current) return
    event.preventDefault()
    svg.current.setPointerCapture(event.pointerId)
    drag.current = { index, pointer: event.pointerId }
  }

  function move(event: PointerEvent<SVGSVGElement>) {
    const current = drag.current
    const matrix = svg.current?.getScreenCTM()
    if (locked || !current || current.pointer !== event.pointerId || !matrix) return
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse())
    if (mode === 'outer') setCorners((old) => moveCorner(old, current.index, [point.x, point.y], p))
    else setLines((old) => moveLine(old, current.index, current.index < 2 ? point.x : point.y, p))
  }

  function stop(event: PointerEvent<SVGSVGElement>) {
    if (drag.current?.pointer !== event.pointerId) return
    drag.current = null
    if (svg.current?.hasPointerCapture(event.pointerId)) svg.current.releasePointerCapture(event.pointerId)
  }

  function keyMove(event: KeyboardEvent<SVGElement>, index: number) {
    if (locked) return
    const step = event.shiftKey ? 5 : 1
    const delta: Record<string, Point> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }
    const d = delta[event.key]
    if (!d) return
    event.preventDefault()
    if (mode === 'outer') setCorners((old) => moveCorner(old, index, [old[index][0] + d[0], old[index][1] + d[1]], p))
    else setLines((old) => moveLine(old, index, old[index] + d[index < 2 ? 0 : 1], p))
  }

  const guides: [number, number, number, number][] = [
    [lines[0], p, lines[0], p + 879], [lines[1], p, lines[1], p + 879],
    [p, lines[2], p + 629, lines[2]], [p, lines[3], p + 629, lines[3]],
  ]
  const outer = mode === 'outer' ? corners : initialCorners(p)
  const points = outer.map((point) => point.join(',')).join(' ')

  return (
    <div className="border-editor" aria-busy={busy}>
      <h3>{mode === 'outer' ? 'Edit outer borders' : 'Edit inner borders'}</h3>
      <p className="footnote">{mode === 'outer' ? 'Drag the red corners. Applying will recalculate geometry and condition.' : 'Drag the green lines. Only centering will be recalculated.'} Focus a handle and use arrow keys for fine adjustment (Shift: 5 px).</p>
      {mode === 'inner' && initial.estimated && <p className="review-note">Some automatic lines are unavailable. Starting positions are estimates; place all four lines manually.</p>}
      <div className="editor-stage" style={{ aspectRatio: `${width} / ${height}` }}>
        <img src={`${artifactUrl(result.analysis_id, 'rectified_clean_preview.png')}?revision=${revision}`}
          alt="Unmarked rectified card and surrounding pixels" onLoad={() => setImageState('ready')} onError={() => setImageState('error')} draggable={false} />
        <svg ref={svg} viewBox={`0 0 ${width} ${height}`} aria-label="Editable card borders"
          onPointerMove={move} onPointerUp={stop} onPointerCancel={stop} onLostPointerCapture={stop}>
          {imageState === 'ready' && <>
            <polygon points={points} className="outer-guide-shadow" />
            <polygon points={points} className="outer-guide" />
            {mode === 'outer' ? corners.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={10}
              className="outer-handle" tabIndex={locked ? -1 : 0} role="button" aria-label={`${['Top left', 'Top right', 'Bottom right', 'Bottom left'][i]} corner. Adjust with arrow keys.`}
              onPointerDown={(event) => start(event, i)} onKeyDown={(event) => keyMove(event, i)} />) :
              guides.map(([x1, y1, x2, y2], i) => <g key={i}>
                <line x1={x1} y1={y1} x2={x2} y2={y2} className="inner-guide" />
                <line x1={x1} y1={y1} x2={x2} y2={y2} className={`line-hit ${i < 2 ? 'vertical-hit' : 'horizontal-hit'}`} onPointerDown={(event) => start(event, i)} />
                <circle cx={(x1 + x2) / 2} cy={(y1 + y2) / 2} r={10} className="inner-handle" tabIndex={locked ? -1 : 0} role="button" aria-label={`${['Left', 'Right', 'Top', 'Bottom'][i]} inner line. Adjust with arrow keys.`}
                  onPointerDown={(event) => start(event, i)} onKeyDown={(event) => keyMove(event, i)} />
              </g>)}
          </>}
        </svg>
      </div>
      {imageState === 'error' && <p role="alert" className="error">Clean preview unavailable. Create a new analysis with the updated backend.</p>}
      {mode === 'inner' && ratios && <div className="draft-ratios" aria-live="polite">
        <span>L/R: {ratios.horizontal.map((x) => x.toFixed(2)).join(' / ')}</span>
        <span>T/B: {ratios.vertical.map((x) => x.toFixed(2)).join(' / ')}</span>
        <small>Unsaved preview</small>
      </div>}
      <div className="editor-actions">
        <button type="button" className="primary-button" disabled={locked} onClick={() => onApply(corners, lines)}>{busy ? 'Applying…' : 'Apply changes'}</button>
        <button type="button" disabled={busy} onClick={onCancel}>Cancel</button>
      </div>
    </div>
  )
}
