import { CARD_WIDTH, CARD_HEIGHT } from './borderMath.ts'
import { artifactUrl, type AnalysisReport, type CardSide, type AnalysisTarget, type Measurement } from './api.ts'

export const CORNER_NAMES = ['top_left', 'top_right', 'bottom_left', 'bottom_right'] as const
export const EDGE_NAMES = ['top', 'right', 'bottom', 'left'] as const
export type DamageRegion = typeof CORNER_NAMES[number] | typeof EDGE_NAMES[number]
export interface DamageLocation {
  side: CardSide
  region: DamageRegion
}
export type DamageView = 'original' | 'preview' | 'mask'

export const REGION_LABELS: Record<DamageRegion, string> = {
  top_left: 'Top left', top_right: 'Top right', bottom_left: 'Bottom left', bottom_right: 'Bottom right',
  top: 'Top', right: 'Right', bottom: 'Bottom', left: 'Left',
}

export interface RegionInspection {
  region: DamageRegion
  kind: 'corner' | 'edge'
  status: string
  reason: string | null
  measurement?: Measurement
  ai?: Measurement
  paths: Record<DamageView, string | null>
}

// Only use a path explicitly exported for this region. Do not guess missing masks.
function exportedPath(value: unknown, expected: string): string | null {
  return value === expected ? expected : null
}

export function inspectRegion(report: AnalysisReport, region: DamageRegion): RegionInspection {
  const corner = CORNER_NAMES.some((name) => name === region)
  if (!corner && !EDGE_NAMES.some((name) => name === region)) throw new Error('Invalid damage region')
  const section = corner ? report.whitening : report.edge_whitening
  const measurement = section?.regions[region]
  const prefix = corner ? 'whitening' : 'edge_whitening'
  const original = corner
    ? exportedPath(report.regions?.[region]?.file, `${region}.png`)
    : exportedPath(measurement?.file, `${prefix}/${region}.png`)
  const measured = measurement?.status === 'measured' || measurement?.status === 'partial'
  const reason = measurement?.reason ?? section?.reason
  return {
    region, kind: corner ? 'corner' : 'edge',
    status: measurement?.status ?? section?.status ?? 'not_requested',
    reason: typeof reason === 'string' ? reason : null,
    measurement,
    ai: corner ? report.corner_wear?.regions[region] : undefined,
    paths: {
      original,
      preview: measured ? exportedPath(measurement?.preview, `${prefix}/${region}_preview.png`) : null,
      mask: measured ? exportedPath(measurement?.mask, `${prefix}/${region}_mask.png`) : null,
    },
  }
}

export function availableView(inspection: RegionInspection, preferred: DamageView): DamageView | null {
  if (inspection.paths[preferred]) return preferred
  return (['original', 'preview', 'mask'] as const).find((view) => inspection.paths[view] !== null) ?? null
}

export function inspectionUrl(target: AnalysisTarget, inspection: RegionInspection, view: DamageView, revision: number): string | null {
  const path = inspection.paths[view]
  return path ? artifactUrl(target, path, revision) : null
}

// Draw an approximate region on the saved rectified preview, not a pixel mask.
// Corners and edge strips stay separate and never follow unsaved guide edits.
export function damageRegionBounds(region: DamageRegion, padding: number) {
  const w = CARD_WIDTH, h = CARD_HEIGHT, corner = 108, band = 36
  const p = padding
  const bounds: Record<DamageRegion, [number, number, number, number]> = {
    top_left: [p, p, corner, corner],
    top_right: [p + w - corner, p, corner, corner],
    bottom_left: [p, p + h - corner, corner, corner],
    bottom_right: [p + w - corner, p + h - corner, corner, corner],
    top: [p + corner, p, w - 2 * corner, band],
    bottom: [p + corner, p + h - band, w - 2 * corner, band],
    left: [p, p + corner, band, h - 2 * corner],
    right: [p + w - band, p + corner, band, h - 2 * corner],
  }
  const [x, y, width, height] = bounds[region]
  return { x, y, width, height }
}


// Comparison requires an explicitly exported original and a derived image from
// the same region; unavailable detector results must never appear as clean.
export function comparisonView(inspection: RegionInspection, preferred: DamageView): 'preview' | 'mask' | null {
  if (!inspection.paths.original) return null
  if (preferred === 'mask' && inspection.paths.mask) return 'mask'
  if (inspection.paths.preview) return 'preview'
  return inspection.paths.mask ? 'mask' : null
}
