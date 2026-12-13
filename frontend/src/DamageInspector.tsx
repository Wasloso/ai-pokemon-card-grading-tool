import { useId, useState } from 'react'
import type { AnalysisReport, AnalysisTarget } from './api'
import { availableView, inspectRegion, inspectionUrl, REGION_LABELS, type DamageRegion, type DamageView } from './damageInspection'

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
  return <>
    <div className="damage-zoom" role="group" aria-label="Crop magnification">
      {([['fit', 'Fit'], ['native', '100%'], ['double', '200%']] as const).map(([id, label]) =>
        <button key={id} type="button" aria-pressed={zoom === id} disabled={!size || failed} onClick={() => setZoom(id)}>{label}</button>)}
      {size && !failed && <span className="footnote">{size.width} × {size.height} px</span>}
    </div>
    {failed ? <p role="alert" className="error">This image could not be loaded. Check the backend or create a new analysis.</p> :
      <div className={`damage-image-scroll ${zoom === 'fit' ? 'damage-fit' : 'damage-native'}`} tabIndex={0} aria-label="Scrollable crop image">
        <img src={url} alt={alt} draggable={false}
          style={zoom !== 'fit' && size ? { width: size.width * scale, height: size.height * scale } : undefined}
          onLoad={(event) => setSize({ width: event.currentTarget.naturalWidth, height: event.currentTarget.naturalHeight })}
          onError={() => setFailed(true)} />
      </div>}
    {zoom !== 'fit' && !failed && <p className="footnote">Scroll to inspect the full crop. Magnification does not add image detail.</p>}
  </>
}

export default function DamageInspector({ target, report, revision, selected, onSelect, outerChanged, busy }: {
  target: AnalysisTarget
  report: AnalysisReport
  revision: number
  selected: DamageRegion
  onSelect: (region: DamageRegion) => void
  outerChanged: boolean
  busy: boolean
}) {
  const [preferred, setPreferred] = useState<DamageView>('original')
  const titleId = useId()
  const inspection = inspectRegion(report, selected)
  const view = availableView(inspection, preferred)
  const url = view ? inspectionUrl(target, inspection, view, revision) : null
  const item = inspection.measurement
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
          {inspection.kind === 'edge' && <><dt>Coverage</dt><dd>{percent(item?.coverage)}</dd></>}
          {typeof item?.segment_count === 'number' && <><dt>Measured segments</dt><dd>{item.measured_segments ?? '—'} / {item.segment_count}</dd></>}
          {inspection.kind === 'corner' && <><dt>AI prediction</dt><dd>{ai?.prediction ?? '—'}</dd><dt>AI P(worn)</dt><dd>{percent(ai?.worn_probability)}</dd></>}
        </dl>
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
