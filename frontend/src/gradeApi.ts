import type { CardSide } from './api.ts'

export const GRADERS = ['PSA', 'BGS', 'CGC'] as const
export const CRITERIA = ['centering', 'corners', 'edges'] as const
export type Grader = typeof GRADERS[number]
export type Criterion = typeof CRITERIA[number]
export type EstimateStatus = 'estimated' | 'incomplete' | 'below_modeled_range'

export interface GradeBlocker {
  side: CardSide
  criterion?: Criterion
  code: string
  axis?: string
  region?: string
  regions?: string[]
  observed?: number
  allowed?: number
  reasons?: string[]
}

export interface RuleEvaluation {
  grade: number
  eligible: boolean
  failures: GradeBlocker[]
  missing: GradeBlocker[]
}

export interface CriterionEstimate {
  status: EstimateStatus
  grade: number | null
  blockers: GradeBlocker[]
  rule_evaluations?: RuleEvaluation[]
}

export interface GradeEstimate extends CriterionEstimate {
  criteria?: Record<Criterion, CriterionEstimate>
  review_preview?: GradeEstimate
  special_designation: null
}

export interface GradeResponse {
  analysis_id: string
  grades: {
    bgs_preview?: { method: 'fixed_centering_v1'; centering: number; corners: number; edges: number; grade: number }
    standards_version: string
    provisional: true
    calibrated: false
    surface_evaluated: false
    authenticity_evaluated: false
    missing_sides: CardSide[]
    observations: Partial<Record<CardSide, { review_reasons: string[] }>>
    graders: Record<Grader, { faces: Partial<Record<CardSide, GradeEstimate>>; card: GradeEstimate }>
  }
}

const SIDES = ['front', 'back'] as const
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/
const ALLOWED: Record<Grader, readonly number[]> = {
  PSA: [10, 9, 8, 7],
  BGS: [10, 9.5, 9, 8, 7],
  CGC: [10, 9.5, 9, 8.5, 8, 7.5, 7],
}

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}
function side(value: unknown): value is CardSide { return value === 'front' || value === 'back' }
function strings(value: unknown): value is string[] {
  return Array.isArray(value) && value.every(v => typeof v === 'string')
}
function optionalNumber(value: unknown): boolean {
  return value === undefined || (typeof value === 'number' && Number.isFinite(value))
}
function blocker(value: unknown): value is GradeBlocker {
  return record(value) && side(value.side) && typeof value.code === 'string' &&
    (value.criterion === undefined || CRITERIA.some(c => c === value.criterion)) &&
    ['axis', 'region'].every(k => value[k] === undefined || typeof value[k] === 'string') &&
    ['regions', 'reasons'].every(k => value[k] === undefined || strings(value[k])) &&
    optionalNumber(value.observed) && optionalNumber(value.allowed)
}
function ruleEvaluations(value: unknown, grader: Grader): value is RuleEvaluation[] {
  return Array.isArray(value) && value.length > 0 && value.every((trial, index) =>
    record(trial) && typeof trial.grade === 'number' && ALLOWED[grader].includes(trial.grade) &&
    (index === 0 || value[index - 1].grade > trial.grade) &&
    Array.isArray(trial.failures) && trial.failures.every(blocker) &&
    Array.isArray(trial.missing) && trial.missing.every(blocker) &&
    typeof trial.eligible === 'boolean' && trial.eligible === (trial.failures.length === 0 && trial.missing.length === 0))
}
function criterion(value: unknown, grader: Grader): value is CriterionEstimate {
  return record(value) &&
    (value.status === 'estimated' ? typeof value.grade === 'number' && ALLOWED[grader].includes(value.grade) :
      (value.status === 'incomplete' || value.status === 'below_modeled_range') && value.grade === null) &&
    Array.isArray(value.blockers) && value.blockers.every(blocker) &&
    (value.rule_evaluations === undefined || ruleEvaluations(value.rule_evaluations, grader))
}
function estimate(value: unknown, grader: Grader, hasCriteria: boolean): value is GradeEstimate {
  if (!record(value) || value.special_designation !== null) return false
  if (value.review_preview !== undefined) {
    const preview = value.review_preview
    if (!hasCriteria || value.status !== 'incomplete' || !record(preview) ||
        preview.review_preview !== undefined || !estimate(preview, grader, true)) return false
  }
  const criteria = value.criteria
  return criterion(value, grader) && (hasCriteria
    ? record(criteria) && CRITERIA.every(c => criterion(criteria[c], grader))
    : value.status === 'incomplete' && criteria === undefined)
}

export function parseGradeResponse(value: unknown, id: string): GradeResponse {
  if (!record(value) || value.analysis_id !== id || !record(value.grades)) throw new Error('Unexpected grading response')
  const g = value.grades
  if (typeof g.standards_version !== 'string' || g.provisional !== true || g.calibrated !== false ||
      g.surface_evaluated !== false || g.authenticity_evaluated !== false ||
      !Array.isArray(g.missing_sides) || !g.missing_sides.every(side) ||
      new Set(g.missing_sides).size !== g.missing_sides.length || g.missing_sides.length > 1 ||
      !record(g.observations) || !record(g.graders)) throw new Error('Unexpected grading response')
  const missing = g.missing_sides
  const observations = g.observations
  const graders = g.graders
  for (const s of SIDES) {
    const observation = observations[s]
    if (missing.includes(s) ? observation !== undefined : !record(observation) || !strings(observation.review_reasons)) {
      throw new Error('Unexpected grading observations')
    }
  }
  for (const grader of GRADERS) {
    const entry = graders[grader]
    if (!record(entry) || !record(entry.faces) || !estimate(entry.card, grader, missing.length === 0)) {
      throw new Error('Unexpected grade estimate')
    }
    for (const s of SIDES) {
      if (missing.includes(s) ? entry.faces[s] !== undefined : !estimate(entry.faces[s], grader, true)) {
        throw new Error('Unexpected face grade estimate')
      }
    }
  }
  if (g.bgs_preview !== undefined) {
    const p = g.bgs_preview
    const card = (graders.BGS as GradeResponse['grades']['graders']['BGS']).card
    const estimate = card.review_preview ?? card
    if (missing.length || estimate.status !== 'estimated' || !record(p) || p.method !== 'fixed_centering_v1' ||
        typeof p.centering !== 'number' || p.centering !== estimate.criteria?.centering.grade ||
        (p.corners !== 8 && p.corners !== 9) || (p.edges !== 8 && p.edges !== 9)) {
      throw new Error('Unexpected BGS comparison')
    }
    const [low, middle] = [p.centering, p.corners, p.edges].sort((a, b) => a - b)
    if (p.grade !== Math.min(low + 0.5, middle)) throw new Error('Unexpected BGS comparison')
  }
  return value as unknown as GradeResponse
}

export async function getGrades(id: string, signal?: AbortSignal, fetcher: typeof fetch = fetch): Promise<GradeResponse> {
  if (!UUID.test(id)) throw new Error('Invalid analysis ID')
  const response = await fetcher(`/api/analyses/${id}/grades`, { signal, cache: 'no-store' })
  if (!response.ok) throw new Error(`Could not load grades (HTTP ${response.status})`)
  return parseGradeResponse(await response.json(), id)
}
