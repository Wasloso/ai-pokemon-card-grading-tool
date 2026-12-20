import { artifactUrl } from './api'
import { useEffect, useId, useRef, useState, type PointerEvent } from 'react'
import { createPortal } from 'react-dom'
import { LENS_SIZE, lensSample, lensPosition } from './magnifierMath'
import type { AnalysisReport, AnalysisTarget } from './api'
import { availableView, inspectRegion, inspectionUrl, REGION_LABELS, type DamageLocation, type DamageRegion, type DamageView } from './damageInspection'

const VIEWS: { id: DamageView; label: string }[] = [
  { id: 'original', label: 'Original crop' },
  { id: 'preview', label: 'Whitening overlay' },
  { id: 'mask', label: 'Binary mask' },
]
const MAP: (DamageRegion | null)[] = [
  'top_left', 'top', 'top_right', 'left', null, 'right', 'bottom_left', 'bottom', 'bottom_right',
]

function percent(value: number | null | undefined): string {
  return value == null ? '—' : `${(value * 100).toFixed(2)}%`
}

function CropImage({ url, alt }: { url: string; alt: string }) {
  const [zoom, setZoom] = useState<'fit' | 'native' | 'double'>('fit')
  const [size, setSize] = useState<{ width: number; height: number } | null>(null)
  const [failed, setFailed] = useState(false)
  const scale = zoom === 'double' ? 2 : 1
  const lens = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)

  function hideLens() {
    if (lens.current) lens.current.hidden = true
  }

  useEffect(() => {
    const hide = () => { if (lens.current) lens.current.hidden = true }
    window.addEventListener('scroll', hide, true)
    window.addEventListener('resize', hide)
    window.addEventListener('blur', hide)
    return () => {
      window.removeEventListener('scroll', hide, true)
      window.removeEventListener('resize', hide)
      window.removeEventListener('blur', hide)
    }
  }, [])

  function showLens(event: PointerEvent<HTMLImageElement>) {
    const image = event.currentTarget
    const surface = canvas.current
    const popup = lens.current
    if (event.pointerType === 'touch' || !surface || !popup || !image.complete || !size || failed) {
      hideLens()
      return
    }
    const sample = lensSample(image.getBoundingClientRect(), image.naturalWidth, image.naturalHeight,
      event.clientX, event.clientY)
    const position = lensPosition(event.clientX, event.clientY, window.innerWidth, window.innerHeight)
    const context = surface.getContext('2d')
    if (!sample || !position || !context) { hideLens(); return }

    const pixels = Math.round(LENS_SIZE * Math.min(2, window.devicePixelRatio || 1))
    if (surface.width !== pixels || surface.height !== pixels) {
      surface.width = pixels
      surface.height = pixels
    }
    context.setTransform(pixels / LENS_SIZE, 0, 0, pixels / LENS_SIZE, 0, 0)
    context.fillStyle = '#080c12'
    context.fillRect(0, 0, LENS_SIZE, LENS_SIZE)
    context.imageSmoothingEnabled = false
    const { sx, sy, sw, sh, dx, dy, dw, dh } = sample
    // Draw from the already loaded image, not a second HTTP request.
    context.drawImage(image, sx, sy, sw, sh, dx, dy, dw, dh)
    popup.style.left = `${position.left}px`
    popup.style.top = `${position.top}px`
    popup.hidden = false
  }
  return <>
    <div className="damage-zoom" role="group" aria-label="Crop magnification">
      {([['fit', 'Fit'], ['native', '100%'], ['double', '200%']] as const).map(([id, label]) =>
        <button key={id} type="button" aria-pressed={zoom === id} disabled={!size || failed} onClick={() => { hideLens(); setZoom(id) }}>{label}</button>)}
      {size && !failed && <span className="footnote">{size.width} × {size.height} px</span>}
    </div>
    {failed ? <p role="alert" className="error">This image could not be loaded. Check the backend or create a new analysis.</p> :
      <div className={`damage-image-scroll ${zoom === 'fit' ? 'damage-fit' : 'damage-native'}`} tabIndex={0} aria-label="Scrollable crop image">
        <img src={url} alt={alt} draggable={false}
          style={zoom !== 'fit' && size ? { width: size.width * scale, height: size.height * scale } : undefined}
          onLoad={(event) => setSize({ width: event.currentTarget.naturalWidth, height: event.currentTarget.naturalHeight })}
          onPointerEnter={showLens} onPointerMove={showLens}
          onPointerLeave={hideLens} onPointerCancel={hideLens}
          onError={() => { hideLens(); setFailed(true) }} />
      </div>}
    {!failed && <p className="footnote damage-lens-hint">Hover over the image to magnify local details.</p>}
    {createPortal(<div ref={lens} className="damage-lens" hidden aria-hidden="true">
      <canvas ref={canvas} width={LENS_SIZE} height={LENS_SIZE} />
    </div>, document.body)}
    {zoom !== 'fit' && !failed && <p className="footnote">Scroll to inspect the full crop. Magnification does not add image detail.</p>}
  </>
}

export default function DamageInspector({ target, report, revision, selected, location, onSelect, outerChanged, busy, onEdit, editDisabled }: {
  target: AnalysisTarget
  report: AnalysisReport
  revision: number
  selected: DamageRegion
  location?: DamageLocation | null
  onSelect: (region: DamageRegion) => void
  outerChanged: boolean
  busy: boolean
  onEdit: () => void
  editDisabled: boolean
}) {
  const [preferred, setPreferred] = useState<DamageView>('original')
  useEffect(() => { if (location) setPreferred('preview') }, [location])
  const titleId = useId()
  const inspection = inspectRegion(report, selected)
  const view = availableView(inspection, preferred)
  const url = view ? inspectionUrl(target, inspection, view, revision) : null
  const item = inspection.measurement
  const severity = (inspection.kind === 'corner' ? report.damage_severity?.corners : report.damage_severity?.edges)?.regions?.[selected]
  const ai = inspection.ai
  const label = REGION_LABELS[selected]

  return <section className="damage-inspector" aria-labelledby={titleId} aria-busy={busy}>
    <h3 id={titleId}>Damage inspection</h3>
    <p className="footnote">Select a corner or edge to inspect the saved, native-resolution crop.</p>
    {(outerChanged || busy) && <p className="review-note">Showing saved condition results. Apply outer geometry changes to recalculate them.</p>}
    <div className="damage-layout">
      <div className="damage-selector">
        <div className="damage-map" role="group" aria-label="Card region">
          {MAP.map((region, index) => region === null
            ? <span className="damage-map-center" key="center" aria-hidden="true">CARD</span>
            : <button type="button" key={region} aria-pressed={selected === region} disabled={busy}
              className={index % 2 === 0 ? 'damage-corner' : 'damage-edge'} onClick={() => onSelect(region)}>{REGION_LABELS[region]}</button>)}
        </div>
        <h4>{label} {inspection.kind}</h4>
        <dl className="damage-metrics">
          <dt>Status</dt><dd>{inspection.status.replaceAll('_', ' ')}</dd>
          <dt>Whitening</dt><dd>{percent(item?.whitening_ratio)}</dd>
          <dt>Candidate pixels</dt><dd>{item?.candidate_pixels ?? '—'}</dd>
          <dt>Estimated whitening area</dt><dd>{typeof item?.damage_metrics?.damage_area_mm2 === 'number' ? `${item.damage_metrics.damage_area_mm2.toFixed(3)} mm²` : '—'}</dd>
          <dt>Experimental severity</dt><dd>{typeof severity?.observed_label === 'string' ? severity.observed_label.replaceAll('_', ' ') : '—'}</dd>
          {inspection.kind === 'edge' && <><dt>Coverage</dt><dd>{percent(item?.coverage)}</dd></>}
          {typeof item?.segment_count === 'number' && <><dt>Measured segments</dt><dd>{item.measured_segments ?? '—'} / {item.segment_count}</dd></>}
          {inspection.kind === 'corner' && <><dt>AI prediction</dt><dd>{ai?.prediction ?? '—'}</dd><dt>AI P(worn)</dt><dd>{percent(ai?.worn_probability)}</dd></>}
        </dl>
        <button type="button" disabled={editDisabled || busy || !inspection.paths.mask || !inspection.paths.original || item?.damage_metrics?.status !== 'measured' || report.geometry_status !== 'supported'} onClick={onEdit}>Edit damage mask</button>
        {item?.measurement_source === 'manual' && <p className="footnote">Manually edited mask. <a href={artifactUrl(target, `${inspection.kind === 'corner' ? 'whitening' : 'edge_whitening'}/${selected}_automatic_mask.png`, revision)} target="_blank" rel="noreferrer">View automatic mask</a></p>}
        {inspection.reason && <p className="footnote">Reason: {inspection.reason.replaceAll('_', ' ')}</p>}
        {(item?.provisional || ai?.provisional || report.geometry_status !== 'supported') && <p className="review-note">Results require verification.</p>}
      </div>
      <div className="damage-viewer">
        <div className="damage-tabs" role="group" aria-label="Crop view">
          {VIEWS.map(({ id, label }) => <button key={id} type="button" aria-pressed={view === id}
            disabled={busy || !inspection.paths[id]} onClick={() => setPreferred(id)}>{label}</button>)}
        </div>
        {url ? <CropImage key={`${url}:${view}`} url={url} alt={`${label} ${inspection.kind}, ${VIEWS.find((entry) => entry.id === view)?.label}`} />
          : <p className="footnote">No image was exported for this region. Enable edge whitening when analyzing to obtain edge crops, where supported.</p>}
        {view === 'preview' && <p className="footnote">Red marks show potential whitening candidates, not confirmed damage or AI localization.</p>}
        {view === 'mask' && <p className="footnote">White pixels are detected candidates; black pixels are not marked. Black may include areas that were not evaluated.</p>}
        {!inspection.paths.preview && <p className="footnote">Whitening overlay and mask are available only when exported by the detector.</p>}
      </div>
    </div>
  </section>
}