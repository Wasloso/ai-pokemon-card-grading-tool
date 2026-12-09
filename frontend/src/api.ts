export interface HealthResponse {
  status: 'ok'
  service: 'card-grader'
}

export interface CapabilitiesResponse {
  corner_wear: boolean
}

export interface BackendStatus {
  health: HealthResponse
  capabilities: CapabilitiesResponse
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

async function getJson(
  path: string,
  signal?: AbortSignal,
  fetcher: typeof fetch = fetch,
): Promise<unknown> {
  const response = await fetcher(path, { signal, cache: 'no-store' })
  if (!response.ok) {
    throw new Error(`${path}: HTTP ${response.status}`)
  }
  return response.json()
}

export async function getBackendStatus(
  signal?: AbortSignal,
  fetcher: typeof fetch = fetch,
): Promise<BackendStatus> {
  const [health, capabilities] = await Promise.all([
    getJson('/api/health', signal, fetcher),
    getJson('/api/capabilities', signal, fetcher),
  ])

  if (!isRecord(health) || health.status !== 'ok' || health.service !== 'card-grader') {
    throw new Error('Unexpected health response')
  }
  if (!isRecord(capabilities) || typeof capabilities.corner_wear !== 'boolean') {
    throw new Error('Unexpected capabilities response')
  }

  return {
    health: { status: health.status, service: health.service },
    capabilities: { corner_wear: capabilities.corner_wear },
  }
}

export type CardSide = 'front' | 'back'

export interface AnalysisOptions {
  side: CardSide
  whitening: boolean
  edge_whitening: boolean
  rotate_180: boolean
  corner_wear: boolean
}

export interface Measurement {
  status: string
  provisional?: boolean
  whitening_ratio?: number | null
  candidate_pixels?: number | null
  coverage?: number
  prediction?: 'clean' | 'worn'
  worn_probability?: number
}

export interface ConditionReport extends Measurement {
  regions: Record<string, Measurement>
}

export interface AnalysisReport {
  card_side: CardSide
  geometry_status: string
  geometry_source: string
  centering: {
    status: string
    horizontal: [number, number] | null
    vertical: [number, number] | null
    provisional?: boolean
  }
  whitening?: ConditionReport
  edge_whitening?: ConditionReport
  corner_wear?: ConditionReport
}

export interface AnalysisResponse {
  analysis_id: string
  report: AnalysisReport
}

export const MAX_IMAGE_BYTES = 15 * 1024 * 1024
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/

function isNumber(value: unknown, min: number, max: number): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= min && value <= max
}

function isPair(value: unknown): value is [number, number] | null {
  return value === null || (Array.isArray(value) && value.length === 2 &&
    value.every((part) => isNumber(part, 0, 100)))
}

function isMeasurement(value: unknown): value is Measurement {
  return isRecord(value) && typeof value.status === 'string' &&
    (value.provisional === undefined || typeof value.provisional === 'boolean') &&
    (value.whitening_ratio == null || isNumber(value.whitening_ratio, 0, 1)) &&
    (value.candidate_pixels == null || (isNumber(value.candidate_pixels, 0, Number.MAX_SAFE_INTEGER) && Number.isInteger(value.candidate_pixels))) &&
    (value.coverage === undefined || isNumber(value.coverage, 0, 1)) &&
    (value.prediction === undefined || value.prediction === 'clean' || value.prediction === 'worn') &&
    (value.worn_probability === undefined || isNumber(value.worn_probability, 0, 1))
}

function isCondition(value: unknown): value is ConditionReport {
  return isRecord(value) && isMeasurement(value) && isRecord(value.regions) &&
    Object.values(value.regions).every(isMeasurement)
}

export function parseAnalysisResponse(value: unknown): AnalysisResponse {
  if (!isRecord(value) || typeof value.analysis_id !== 'string' ||
    !UUID.test(value.analysis_id) || !isRecord(value.report)) {
    throw new Error('Unexpected analysis response')
  }
  const report = value.report
  const centering = report.centering
  if ((report.card_side !== 'front' && report.card_side !== 'back') ||
    typeof report.geometry_status !== 'string' || typeof report.geometry_source !== 'string' ||
    !isRecord(centering) || typeof centering.status !== 'string' ||
    !isPair(centering.horizontal) || !isPair(centering.vertical) ||
    (centering.provisional !== undefined && typeof centering.provisional !== 'boolean') ||
    !['whitening', 'edge_whitening', 'corner_wear'].every((key) =>
      report[key] === undefined || isCondition(report[key]))) {
    throw new Error('Unexpected analysis report')
  }
  // Preserve all server fields for the later geometry editor.
  return value as unknown as AnalysisResponse
}

export async function createAnalysis(
  image: File,
  options: AnalysisOptions,
  signal?: AbortSignal,
  fetcher: typeof fetch = fetch,
): Promise<AnalysisResponse> {
  if (image.size === 0) throw new Error('Empty image')
  if (image.size > MAX_IMAGE_BYTES) throw new Error('Image exceeds 15 MiB')

  const form = new FormData()
  form.append('image', image)
  for (const [key, value] of Object.entries(options)) {
    form.append(key, String(value))
  }

  const response = await fetcher('/api/analyses', {
    method: 'POST', body: form, signal, cache: 'no-store',
  })
  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null)
    const detail = isRecord(body) && typeof body.detail === 'string' ? `: ${body.detail}` : ''
    throw new Error(`Analysis failed (HTTP ${response.status})${detail}`)
  }
  return parseAnalysisResponse(await response.json())
}

export function artifactUrl(analysisId: string, path: string): string {
  if (!UUID.test(analysisId) || !/^[a-z_]+(?:\/[a-z_]+)?\.png$/.test(path)) {
    throw new Error('Invalid artifact path')
  }
  return `/api/analyses/${analysisId}/artifacts/${path}`
}
