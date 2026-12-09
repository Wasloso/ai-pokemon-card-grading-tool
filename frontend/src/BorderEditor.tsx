import { useRef, useState, type PointerEvent, type KeyboardEvent } from 'react'
import { artifactUrl, type AnalysisResponse } from './api'
import { moveCorner, moveDraftLine, moveOuterEdge, previewSize,
  type Corners, type Lines, type Point } from './borderMath'

type Guide = 'corner' | 'edge' | 'inner'
interface Props {
  result: AnalysisResponse
  revision: number
  corners: Corners
  lines: Lines
  busy: boolean
  disabled: boolean
  estimated: boolean
  onCorners: (corners: Corners) => void
  onLines: (lines: Lines) => void
}

export default function BorderEditor({ result, revision, corners, lines, busy, disabled, estimated, onCorners, onLines }: Props) {
  const p = result.report.preview_padding ?? 24
  const { width, height } = previewSize(p)
  const [imageState, setImageState] = useState<'loading' | 'ready' | 'error'>('loading')
  const svg = useRef<SVGSVGElement>(null)
  const drag = useRef<{ kind: Guide; index: number; pointer: number; start: Point; corners: Corners; lines: Lines } | null>(null)
  const locked = busy || disabled || imageState !== 'ready'

  function position(event: PointerEvent<SVGElement>): Point | null {
    const matrix = svg.current?.getScreenCTM()
    if (!matrix) return null
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse())
    return [point.x, point.y]
  }

  function start(event: PointerEvent<SVGElement>, kind: Guide, index: number) {
    if (locked || drag.current || event.button !== 0 || !svg.current) return
    const point = position(event)
    if (!point) return
    event.preventDefault()
    svg.current.setPointerCapture(event.pointerId)
    drag.current = { kind, index, pointer: event.pointerId, start: point, corners, lines }
  }

  function move(event: PointerEvent<SVGSVGElement>) {
    const current = drag.current
    if (locked || !current || current.pointer !== event.pointerId) return
    const point = position(event)
    if (!point) return
    const dx = point[0] - current.start[0], dy = point[1] - current.start[1]
    const i = current.index
    if (current.kind === 'corner') {
      const [x, y] = current.corners[i]
      onCorners(moveCorner(current.corners, i, [x + dx, y + dy], p))
    } else if (current.kind === 'edge') {
      onCorners(moveOuterEdge(current.corners, i, i % 2 === 0 ? dy : dx, p))
    } else {
      onLines(moveDraftLine(current.lines, i, current.lines[i] + (i < 2 ? dx : dy), p))
    }
  }

  function stop(event: PointerEvent<SVGSVGElement>) {
    if (drag.current?.pointer !== event.pointerId) return
    drag.current = null
    if (svg.current?.hasPointerCapture(event.pointerId)) svg.current.releasePointerCapture(event.pointerId)
  }

  function keyMove(event: KeyboardEvent<SVGElement>, kind: Guide, index: number) {
    if (locked) return
    const step = event.shiftKey ? 5 : 1
    const delta: Record<string, Point> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }
    const d = delta[event.key]
    if (!d) return
    event.preventDefault()
    if (kind === 'corner') onCorners(moveCorner(corners, index, [corners[index][0] + d[0], corners[index][1] + d[1]], p))
    else if (kind === 'edge') onCorners(moveOuterEdge(corners, index, d[index % 2 === 0 ? 1 : 0], p))
    else onLines(moveDraftLine(lines, index, lines[index] + d[index < 2 ? 0 : 1], p))
  }

  const [l, r, t, b] = lines
  const guides: [number, number, number, number][] = [
    [l, t, l, b], [r, t, r, b], [l, t, r, t], [l, b, r, b],
  ]
  const points = corners.map((point) => point.join(',')).join(' ')

  return (
    <div className="border-editor" aria-busy={busy}>
      <div className="guide-legend"><span className="legend-outer">Outer borders</span><span className="legend-inner">Inner borders</span></div>
      <p className="footnote">Drag either border directly. Use Tab and arrow keys for fine adjustment (Shift: 5 px).</p>
      {estimated && <p className="review-note">Some automatic inner lines are unavailable. Starting positions are estimates; verify all four before saving an inner correction.</p>}
      <div className="editor-stage" style={{ aspectRatio: `${width} / ${height}` }}>
        <img src={`${artifactUrl(result.analysis_id, 'rectified_clean_preview.png')}?revision=${revision}`}
          alt="Unmarked rectified card and surrounding pixels" onLoad={() => setImageState('ready')} onError={() => setImageState('error')} draggable={false} />
        <svg ref={svg} viewBox={`0 0 ${width} ${height}`} aria-label="Editable card borders"
          onPointerMove={move} onPointerUp={stop} onPointerCancel={stop} onLostPointerCapture={stop}>
          {imageState === 'ready' && <>
            <polygon points={points} className="outer-guide-shadow" />
            <polygon points={points} className="outer-guide" />
            {corners.map(([x1, y1], i) => {
              const [x2, y2] = corners[(i + 1) % 4]
              return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2}
                className={`line-hit ${i % 2 === 0 ? 'horizontal-hit' : 'vertical-hit'}`}
                tabIndex={locked ? -1 : 0} role="button" aria-label={`${['Top', 'Right', 'Bottom', 'Left'][i]} outer edge. Adjust with arrow keys.`}
                onPointerDown={(event) => start(event, 'edge', i)} onKeyDown={(event) => keyMove(event, 'edge', i)} />
            })}
            {guides.map(([x1, y1, x2, y2], i) => <g key={i}>
              <line x1={x1} y1={y1} x2={x2} y2={y2} className="inner-guide-shadow" />
              <line x1={x1} y1={y1} x2={x2} y2={y2} className="inner-guide" />
              <line x1={x1} y1={y1} x2={x2} y2={y2} className={`line-hit ${i < 2 ? 'vertical-hit' : 'horizontal-hit'}`} onPointerDown={(event) => start(event, 'inner', i)} />
              <circle cx={(x1 + x2) / 2} cy={(y1 + y2) / 2} r={8} className="inner-handle" tabIndex={locked ? -1 : 0} role="button" aria-label={`${['Left', 'Right', 'Top', 'Bottom'][i]} inner line. Adjust with arrow keys.`}
                onPointerDown={(event) => start(event, 'inner', i)} onKeyDown={(event) => keyMove(event, 'inner', i)} />
            </g>)}
            {corners.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={9}
              className="outer-handle" tabIndex={locked ? -1 : 0} role="button" aria-label={`${['Top left', 'Top right', 'Bottom right', 'Bottom left'][i]} corner. Adjust with arrow keys.`}
              onPointerDown={(event) => start(event, 'corner', i)} onKeyDown={(event) => keyMove(event, 'corner', i)} />)}
          </>}
        </svg>
      </div>
      {imageState === 'error' && <p role="alert" className="error">Clean preview unavailable. Create a new analysis with the updated backend.</p>}
    </div>
  )
}
