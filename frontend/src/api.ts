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
export type AnalysisTarget = string | { id: string; side: CardSide }

export interface ConditionOptions {
  whitening: boolean
  edge_whitening: boolean
  corner_wear: boolean
}

export interface AnalysisOptions extends ConditionOptions {
  side: CardSide
  rotate_180: boolean
}

export interface PairedAnalysisOptions extends ConditionOptions {
  rotate_front_180: boolean
  rotate_back_180: boolean
}

export interface Measurement {
  status: string
  provisional?: boolean
  whitening_ratio?: number | null
  candidate_pixels?: number | null
  coverage?: number
  prediction?: 'clean' | 'worn'
  worn_probability?: number
  file?: string
  mask?: string
  preview?: string
  reason?: string | null
  analysis_pixels?: number
  evaluated_pixels?: number
  measurement_source?: string
  damage_metrics?: { status: string; damage_area_mm2?: number | null; coverage?: number | null }
  manual_edit?: { automatic_mask: string }
  segment_count?: number
  measured_segments?: number
}

export interface ConditionReport extends Measurement {
  regions: Record<string, Measurement>
}

export interface AnalysisReport {
  card_side: CardSide
  geometry_status: string
  geometry_source: string
  preview_padding?: number
  capture_quality?: {
    issues: { code: string; message: string }[]
  }
  centering: {
    status: string
    horizontal: [number, number] | null
    vertical: [number, number] | null
    sides?: Record<string, { status: string; margin_px?: number | null }>
    provisional?: boolean
  }
  regions?: Record<string, { file?: string; clipped?: boolean }>
  whitening?: ConditionReport
  edge_whitening?: ConditionReport
  corner_wear?: ConditionReport
  damage_severity?: {
    corners?: { regions?: Record<string, { observed_level?: number | null; observed_label?: string | null }> }
    edges?: { regions?: Record<string, { observed_level?: number | null; observed_label?: string | null }> }
  }
}

export interface AnalysisResponse {
  analysis_id: string
  report: AnalysisReport
}

export interface PairedAnalysisResponse {
  analysis_id: string
  front: AnalysisReport
  back: AnalysisReport
}

export const MAX_IMAGE_BYTES = 15 * 1024 * 1024
export const ACCEPTED_IMAGE_TYPES = 'image/jpeg,image/webp,.webp,image/png,image/tiff,image/heic,image/heif,.jpg,.jpeg,.png,.tif,.tiff,.heic,.heif'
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
  const captureQuality = report.capture_quality
  if ((report.card_side !== 'front' && report.card_side !== 'back') ||
    typeof report.geometry_status !== 'string' || typeof report.geometry_source !== 'string' ||
    (report.preview_padding !== undefined && (!isNumber(report.preview_padding, 0, 10000) || !Number.isInteger(report.preview_padding))) ||
    (captureQuality !== undefined && (!isRecord(captureQuality) || !Array.isArray(captureQuality.issues) ||
      !captureQuality.issues.every((issue) => isRecord(issue) && typeof issue.code === 'string' && typeof issue.message === 'string'))) ||
    !isRecord(centering) || typeof centering.status !== 'string' ||
    !isPair(centering.horizontal) || !isPair(centering.vertical) ||
    (centering.sides !== undefined && (!isRecord(centering.sides) || !Object.values(centering.sides).every((side) =>
      isRecord(side) && typeof side.status === 'string' && (side.margin_px == null || isNumber(side.margin_px, 0, Number.MAX_SAFE_INTEGER))))) ||
    (centering.provisional !== undefined && typeof centering.provisional !== 'boolean') ||
    !['whitening', 'edge_whitening', 'corner_wear'].every((key) =>
      report[key] === undefined || isCondition(report[key]))) {
    throw new Error('Unexpected analysis report')
  }
  // Preserve all server fields for the later geometry editor.
  return value as unknown as AnalysisResponse
}

function validateImage(image: File, prefix = '') {
  if (image.size === 0) throw new Error(`${prefix}Empty image`)
  if (image.size > MAX_IMAGE_BYTES) throw new Error(`${prefix}Image exceeds 15 MiB`)
}

async function uploadAnalysis(
  url: string, form: FormData, options: AnalysisOptions | PairedAnalysisOptions,
  signal: AbortSignal | undefined, fetcher: typeof fetch,
): Promise<unknown> {
  for (const [key, value] of Object.entries(options)) {
    form.append(key, String(value))
  }

  const response = await fetcher(url, {
    method: 'POST', body: form, signal, cache: 'no-store',
  })
  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null)
    const detail = isRecord(body) && typeof body.detail === 'string' ? `: ${body.detail}` : ''
    throw new Error(`Analysis failed (HTTP ${response.status})${detail}`)
  }
  return response.json()
}

export async function createAnalysis(
  image: File, options: AnalysisOptions, signal?: AbortSignal, fetcher: typeof fetch = fetch,
): Promise<AnalysisResponse> {
  validateImage(image)
  const form = new FormData()
  form.append('image', image)
  return parseAnalysisResponse(await uploadAnalysis('/api/analyses', form, options, signal, fetcher))
}

export async function createPairedAnalysis(
  photos: Record<CardSide, File>, options: PairedAnalysisOptions,
  signal?: AbortSignal, fetcher: typeof fetch = fetch,
): Promise<PairedAnalysisResponse> {
  validateImage(photos.front, 'Front photo: ')
  validateImage(photos.back, 'Back photo: ')
  const form = new FormData()
  form.append('front', photos.front)
  form.append('back', photos.back)

  const data = await uploadAnalysis('/api/paired-analyses', form, options, signal, fetcher)
  if (!isRecord(data) || typeof data.analysis_id !== 'string') throw new Error('Unexpected paired analysis response')
  const front = parseAnalysisResponse({ analysis_id: data.analysis_id, report: data.front }).report
  const back = parseAnalysisResponse({ analysis_id: data.analysis_id, report: data.back }).report
  if (front.card_side !== 'front' || back.card_side !== 'back') throw new Error('Unexpected reports for card sides')
  return { analysis_id: data.analysis_id, front, back }
}

function analysisUrl(id: string, side: CardSide | undefined, path: string, revision?: number): string {
  const query = new URLSearchParams()
  if (side) query.set('side', side)
  if (revision !== undefined) query.set('revision', String(revision))
  return `/api/analyses/${id}${path}${query.size ? `?${query}` : ''}`
}

export function artifactUrl(target: AnalysisTarget, path: string, revision?: number): string {
  const { id, side } = typeof target === 'string' ? { id: target, side: undefined } : target
  if (!UUID.test(id) || !/^[a-z_]+(?:\/[a-z_]+)?\.png$/.test(path)) {
    throw new Error('Invalid artifact path')
  }
  return analysisUrl(id, side, `/artifacts/${path}`, revision)
}


async function changeAnalysis(
  target: AnalysisTarget, action: 'geometry' | 'centering' | 'reset' | `damage/${import('./damageInspection.ts').DamageRegion}`,
  payload: object | undefined, signal?: AbortSignal, fetcher: typeof fetch = fetch,
): Promise<AnalysisResponse> {
  const { id, side } = typeof target === 'string' ? { id: target, side: undefined } : target
  if (!UUID.test(id)) throw new Error('Invalid analysis ID')
  const response = await fetcher(analysisUrl(id, side, `/${action}`), {
    method: action === 'reset' ? 'POST' : 'PATCH',
    ...(payload === undefined ? {} : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }),
    signal, cache: 'no-store',
  })
  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null)
    const detail = isRecord(body) && typeof body.detail === 'string' ? `: ${body.detail}` : ''
    throw new Error(`Correction failed (HTTP ${response.status})${detail}`)
  }
  const result = parseAnalysisResponse(await response.json())
  if (result.analysis_id !== id) throw new Error('Unexpected analysis ID')
  if (side && result.report.card_side !== side) throw new Error('Unexpected card side')
  return result
}

export function correctGeometry(target: AnalysisTarget, corners: import('./borderMath.ts').Corners, signal?: AbortSignal, fetcher: typeof fetch = fetch) {
  return changeAnalysis(target, 'geometry', { preview_corners: corners }, signal, fetcher)
}

export function correctCentering(target: AnalysisTarget, lines: import('./borderMath.ts').Lines, signal?: AbortSignal, fetcher: typeof fetch = fetch) {
  return changeAnalysis(target, 'centering', { preview_lines: lines }, signal, fetcher)
}

export function resetAnalysis(target: AnalysisTarget, signal?: AbortSignal, fetcher: typeof fetch = fetch) {
  return changeAnalysis(target, 'reset', undefined, signal, fetcher)
}

export type SavedAnalysis = AnalysisResponse | PairedAnalysisResponse

export interface SessionSummary {
  analysis_id: string
  kind: 'single' | 'paired'
  sides: CardSide[]
  updated_at: string
}

export interface SessionListResponse {
  sessions: SessionSummary[]
  skipped: number
}

function isSessionSummary(value: unknown): value is SessionSummary {
  return isRecord(value) && typeof value.analysis_id === 'string' && UUID.test(value.analysis_id) &&
    typeof value.updated_at === 'string' && Number.isFinite(Date.parse(value.updated_at)) &&
    Array.isArray(value.sides) && (
      (value.kind === 'single' && value.sides.length === 1 && (value.sides[0] === 'front' || value.sides[0] === 'back')) ||
      (value.kind === 'paired' && value.sides.length === 2 && value.sides[0] === 'front' && value.sides[1] === 'back')
    )
}

export async function listSessions(signal?: AbortSignal, fetcher: typeof fetch = fetch): Promise<SessionListResponse> {
  const data = await getJson('/api/analyses', signal, fetcher)
  if (!isRecord(data) || !Array.isArray(data.sessions) || !data.sessions.every(isSessionSummary) ||
    !isNumber(data.skipped, 0, Number.MAX_SAFE_INTEGER) || !Number.isInteger(data.skipped) ||
    new Set(data.sessions.map((session) => session.analysis_id)).size !== data.sessions.length) {
    throw new Error('Unexpected session list')
  }
  return { sessions: data.sessions, skipped: data.skipped }
}

export async function openSession(session: SessionSummary, signal?: AbortSignal, fetcher: typeof fetch = fetch): Promise<SavedAnalysis> {
  if (!isSessionSummary(session)) throw new Error('Invalid session')
  const id = session.analysis_id
  const data = await getJson(`/api/${session.kind === 'paired' ? 'paired-analyses' : 'analyses'}/${id}`, signal, fetcher)
  if (session.kind === 'single') {
    const result = parseAnalysisResponse(data)
    if (result.analysis_id !== id || result.report.card_side !== session.sides[0]) throw new Error('Unexpected saved analysis')
    return result
  }
  if (!isRecord(data) || data.analysis_id !== id) throw new Error('Unexpected paired analysis response')
  const front = parseAnalysisResponse({ analysis_id: id, report: data.front }).report
  const back = parseAnalysisResponse({ analysis_id: id, report: data.back }).report
  if (front.card_side !== 'front' || back.card_side !== 'back') throw new Error('Unexpected reports for card sides')
  return { analysis_id: id, front, back }
}

export async function deleteSession(id: string, signal?: AbortSignal, fetcher: typeof fetch = fetch): Promise<void> {
  if (!UUID.test(id)) throw new Error('Invalid analysis ID')
  const response = await fetcher(`/api/analyses/${id}`, { method: 'DELETE', signal, cache: 'no-store' })
  if (response.status !== 204) throw new Error(`Deletion failed (HTTP ${response.status})`)
}

// Export the saved report, including fields not displayed in the UI.
export function sessionReportJson(result: SavedAnalysis): string {
  return JSON.stringify(result, null, 2) + '\n'
}

export interface DamageEditorState {
  revision: string
  width: number
  height: number
  mask: string
  allowed: string
  automatic?: string
}

export async function getDamageEditor(target: AnalysisTarget, region: import('./damageInspection.ts').DamageRegion, signal?: AbortSignal, fetcher: typeof fetch = fetch): Promise<DamageEditorState> {
  const { id, side } = typeof target === 'string' ? { id: target, side: undefined } : target
  if (!UUID.test(id)) throw new Error('Invalid analysis ID')
  const path = analysisUrl(id, side, `/damage/${region}`)
  const response = await fetcher(path, { signal, cache: 'no-store' })
  const data: unknown = await response.json().catch(() => null)
  if (!response.ok) throw new Error(isRecord(data) && typeof data.detail === 'string' ? data.detail : `Could not open mask (HTTP ${response.status})`)
  if (!isRecord(data) || typeof data.revision !== 'string' || (data.revision !== 'original' && !UUID.test(data.revision)) ||
      typeof data.width !== 'number' || typeof data.height !== 'number' || !Number.isInteger(data.width) || !Number.isInteger(data.height) ||
      data.width < 1 || data.height < 1 || data.width * data.height > 4_000_000 ||
      typeof data.mask !== 'string' || typeof data.allowed !== 'string' || (data.automatic !== undefined && typeof data.automatic !== 'string')) throw new Error('Invalid mask editor response')
  return { revision: data.revision, width: data.width, height: data.height, mask: data.mask, allowed: data.allowed, ...(typeof data.automatic === 'string' ? { automatic: data.automatic } : {}) }
}

export function correctDamage(target: AnalysisTarget, region: import('./damageInspection.ts').DamageRegion, revision: string, mask: string, signal?: AbortSignal, fetcher: typeof fetch = fetch) {
  return changeAnalysis(target, `damage/${region}`, { revision, mask }, signal, fetcher)
}