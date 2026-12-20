import { useLayoutEffect, useRef, useState, type PointerEvent, type KeyboardEvent } from 'react'
import { artifactUrl, type AnalysisTarget } from './api'
import { moveCorner, moveDraftLine, moveOuterEdge, previewSize,
  type Corners, type Lines, type Point } from './borderMath'
import { Scan, RectangleHorizontal, Maximize, LoaderCircle } from 'lucide-react'
import { EDITOR_ZOOMS, zoomScrollOffset, type EditorZoom } from './editorZoom'

import { damageRegionBounds, type DamageLocation } from './damageInspection'

type Guide = 'corner' | 'edge' | 'inner'
interface Props {
  target: AnalysisTarget
  padding: number
  revision: number
  corners: Corners
  lines: Lines
  busy: boolean
  disabled: boolean
  estimated: boolean
  highlight: DamageLocation | null
  onCorners: (corners: Corners) => void
  onLines: (lines: Lines) => void
}

export default function BorderEditor({ target, padding: p, revision, corners, lines, busy, disabled, estimated, highlight, onCorners, onLines }: Props) {
  const { width, height } = previewSize(p)
  const [imageState, setImageState] = useState<'loading' | 'ready' | 'error'>('loading')
  const [zoom, setZoom] = useState<EditorZoom>(1)
  const [panning, setPanning] = useState(false)
  const [showOuter, setShowOuter] = useState(true)
  const [showInner, setShowInner] = useState(true)
  const viewport = useRef<HTMLDivElement>(null)
  const stage = useRef<HTMLDivElement>(null)
  const svg = useRef<SVGSVGElement>(null)
  const pan = useRef<{ pointer: number; x: number; y: number; left: number; top: number } | null>(null)
  const anchor = useRef<{ left: number; top: number; width: number; height: number; viewportWidth: number; viewportHeight: number } | null>(null)
  const drag = useRef<{ kind: Guide; index: number; pointer: number; start: Point; corners: Corners; lines: Lines } | null>(null)
  const locked = busy || disabled || imageState !== 'ready'

  function changeZoom(next: EditorZoom) {
    const area = viewport.current, image = stage.current
    if (busy || drag.current || pan.current || next === zoom || !area || !image) return
    anchor.current = { left: area.scrollLeft, top: area.scrollTop, width: image.offsetWidth,
      height: image.offsetHeight, viewportWidth: area.clientWidth, viewportHeight: area.clientHeight }
    setZoom(next)
  }

  useLayoutEffect(() => {
    const previous = anchor.current, area = viewport.current, image = stage.current
    anchor.current = null
    if (!previous || !area || !image) return
    area.scrollLeft = zoom === 1 ? 0 : zoomScrollOffset(previous.left, previous.width,
      previous.viewportWidth, image.offsetWidth, area.clientWidth)
    area.scrollTop = zoom === 1 ? 0 : zoomScrollOffset(previous.top, previous.height,
      previous.viewportHeight, image.offsetHeight, area.clientHeight)
  }, [zoom])

  useLayoutEffect(() => {
    if (!highlight) return
    anchor.current = null
    setZoom(1)
    if (viewport.current) {
      viewport.current.scrollLeft = 0
      viewport.current.scrollTop = 0
    }
  }, [highlight])

  function startPan(event: PointerEvent<SVGSVGElement>) {
    const area = viewport.current
    // Only the empty SVG background starts panning; handles keep their own drag behaviour.
    if (zoom === 1 || busy || imageState !== 'ready' || event.target !== event.currentTarget ||
      event.button !== 0 || drag.current || pan.current || !area) return
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    pan.current = { pointer: event.pointerId, x: event.clientX, y: event.clientY,
      left: area.scrollLeft, top: area.scrollTop }
    setPanning(true)
  }

  function position(event: PointerEvent<SVGElement>): Point | null {
    const matrix = svg.current?.getScreenCTM()
    if (!matrix) return null
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse())
    return [point.x, point.y]
  }

  function start(event: PointerEvent<SVGElement>, kind: Guide, index: number) {
    if (locked || drag.current || pan.current || event.button !== 0 || !svg.current) return
    const point = position(event)
    if (!point) return
    event.preventDefault()
    svg.current.setPointerCapture(event.pointerId)
    drag.current = { kind, index, pointer: event.pointerId, start: point, corners, lines }
  }

  function move(event: PointerEvent<SVGSVGElement>) {
    const moving = pan.current
    const area = viewport.current
    if (moving && moving.pointer === event.pointerId && area) {
      area.scrollLeft = moving.left - (event.clientX - moving.x)
      area.scrollTop = moving.top - (event.clientY - moving.y)
      return
    }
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
    if (pan.current?.pointer === event.pointerId) {
      pan.current = null
      setPanning(false)
    } else if (drag.current?.pointer === event.pointerId) {
      drag.current = null
    } else return
    if (svg.current?.hasPointerCapture(event.pointerId)) svg.current.releasePointerCapture(event.pointerId)
  }

  function keyMove(event: KeyboardEvent<SVGElement>, kind: Guide, index: number) {
    if (locked || drag.current || pan.current) return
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
  const fitCap = `max(340px, min(740px, ${Math.round(100 * width / height * .82)}vh))`
  const scaledCap = `calc(${zoom} * ${fitCap})`

  return (
    <div className="border-editor" aria-busy={busy}>
      <div className="card-tools">
        <div className="card-tool-group" role="group" aria-label="Visible border guides">
          <button type="button" aria-pressed={showOuter} disabled={busy || panning} onClick={() => setShowOuter(v => !v)}>
            <Scan size={17} aria-hidden="true" className="outer-tool-icon" /> Outer
          </button>
          <button type="button" aria-pressed={showInner} disabled={busy || panning} onClick={() => setShowInner(v => !v)}>
            <RectangleHorizontal size={17} aria-hidden="true" className="inner-tool-icon" /> Inner
          </button>
        </div>
        <div className="editor-zoom card-tool-group" role="group" aria-label="Card preview magnification">
          {EDITOR_ZOOMS.map((level) => <button key={level} type="button" aria-pressed={zoom === level}
            disabled={busy || imageState !== 'ready' || panning} onClick={() => changeZoom(level)}>{level === 1 ? <><Maximize size={15} aria-hidden="true" /> Fit</> : `${level * 100}%`}</button>)}
        </div>
      </div>
      {estimated && showInner && <p className="review-note">Some automatic inner lines are unavailable. Starting positions are estimates; verify all four before saving an inner correction.</p>}
      <div className="card-canvas">
        <div ref={viewport} className={`editor-viewport${zoom > 1 ? ' editor-zoomed' : ''}`}
          style={{ maxWidth: `min(100%, ${scaledCap})` }}
          tabIndex={zoom > 1 ? 0 : -1} aria-label="Scrollable card preview">
          <div ref={stage} className="editor-stage" style={{ aspectRatio: `${width} / ${height}`, width: `min(${zoom * 100}%, ${scaledCap})` }}>
          <img src={artifactUrl(target, 'rectified_clean_preview.png', revision)}
            alt="Unmarked rectified card and surrounding pixels" onLoad={() => setImageState('ready')} onError={() => setImageState('error')} draggable={false} />
          <svg ref={svg} viewBox={`0 0 ${width} ${height}`} aria-label="Editable card borders"
            className={panning ? 'editor-panning' : undefined} onPointerDown={startPan}
            onPointerMove={move} onPointerUp={stop} onPointerCancel={stop} onLostPointerCapture={stop}>
            {imageState === 'ready' && <>
              {showOuter && <><polygon points={points} className="outer-guide-shadow" />
              <polygon points={points} className="outer-guide" />
              {corners.map(([x1, y1], i) => {
                const [x2, y2] = corners[(i + 1) % 4]
                return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2}
                  className={`line-hit ${i % 2 === 0 ? 'horizontal-hit' : 'vertical-hit'}`}
                  tabIndex={locked ? -1 : 0} role="button" aria-label={`${['Top', 'Right', 'Bottom', 'Left'][i]} outer edge. Adjust with arrow keys.`}
                  onPointerDown={(event) => start(event, 'edge', i)} onKeyDown={(event) => keyMove(event, 'edge', i)} />
              })}
              </>}
              {showInner && guides.map(([x1, y1, x2, y2], i) => <g key={i}>
                <line x1={x1} y1={y1} x2={x2} y2={y2} className="inner-guide-shadow" />
                <line x1={x1} y1={y1} x2={x2} y2={y2} className="inner-guide" />
                <line x1={x1} y1={y1} x2={x2} y2={y2} className={`line-hit ${i < 2 ? 'vertical-hit' : 'horizontal-hit'}`} onPointerDown={(event) => start(event, 'inner', i)} />
                <circle cx={(x1 + x2) / 2} cy={(y1 + y2) / 2} r={8 / zoom} className="inner-handle" tabIndex={locked ? -1 : 0} role="button" aria-label={`${['Left', 'Right', 'Top', 'Bottom'][i]} inner line. Adjust with arrow keys.`}
                  onPointerDown={(event) => start(event, 'inner', i)} onKeyDown={(event) => keyMove(event, 'inner', i)} />
              </g>)}
              {showOuter && corners.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={9 / zoom}
                className="outer-handle" tabIndex={locked ? -1 : 0} role="button" aria-label={`${['Top left', 'Top right', 'Bottom right', 'Bottom left'][i]} corner. Adjust with arrow keys.`}
                onPointerDown={(event) => start(event, 'corner', i)} onKeyDown={(event) => keyMove(event, 'corner', i)} />)}
              {highlight && <rect {...damageRegionBounds(highlight.region, p)} rx={6} className="damage-region-highlight" pointerEvents="none" />}
            </>}
          </svg>
        </div>
      </div>
      </div>
      {imageState === 'loading' && <p className="footnote card-loading" role="status"><LoaderCircle size={16} className="inspection-spinner" aria-hidden="true" /> Loading card preview…</p>}
      <p className="footnote card-guide-hint">{!showOuter && !showInner ? 'Clean preview · enable a border guide to edit.' : 'Drag guides to edit. Tab + arrow keys for fine adjustment (Shift: 5 px).'} {zoom > 1 && 'Drag the background to pan.'}</p>
      {imageState === 'error' && <p role="alert" className="error">Clean preview unavailable. Create a new analysis with the updated backend.</p>}
    </div>
  )
}
