import { CORNER_NAMES, EDGE_NAMES, type DamageRegion } from './damageInspection.ts'
import type { CriterionEstimate, GradeBlocker, RuleEvaluation } from './gradeApi.ts'

export const LABELS = { centering: 'Centering', corners: 'Corners', edges: 'Edges', front: 'Front', back: 'Back', card: 'Both sides' } as const
const LEVELS = ['None', 'Micro', 'Trace', 'Minor', 'Moderate', 'Major', 'Severe']
export const humanize = (value: string) => value.replaceAll('_', ' ').replace(/^./, c => c.toUpperCase())
export function gradeLabel(value: CriterionEstimate): string {
  if (value.status === 'estimated') return String(value.grade)
  return value.status === 'below_modeled_range' ? 'Below 7' : 'Not available'
}

// The backend reports blockers against the immediately higher evaluated tier,
// or the lowest modeled tier when no estimate is available.
export function defaultTrial(estimate: CriterionEstimate): RuleEvaluation | undefined {
  const trials = estimate.rule_evaluations
  if (!trials?.length) return undefined
  if (estimate.status !== 'estimated') return trials[trials.length - 1]
  const index = trials.findIndex(t => t.grade === estimate.grade)
  return index < 0 ? undefined : trials[Math.max(0, index - 1)]
}

export function selectTrial(estimate: CriterionEstimate, target: number | null): RuleEvaluation | undefined {
  return estimate.rule_evaluations?.find(t => t.grade === target) ?? defaultTrial(estimate)
}

export interface Comparison {
  observed: string
  allowed: string
  observedPosition: number
  allowedPosition: number
  domain: string
}

// Compare only like-for-like units. Unknown or invalid values stay textual.
export function blockerComparison(b: GradeBlocker): Comparison | null {
  const { observed, allowed } = b
  if (observed === undefined || allowed === undefined || !Number.isFinite(observed) || !Number.isFinite(allowed)) return null
  let min = 0, max = 0, domain = ''
  let format: (n: number) => string = String
  if (b.code === 'centering_limit') {
    min = 50; max = 100; domain = 'Larger border share · 50–100%'
    format = n => `${n}%`
  } else if (b.code === 'severity_limit') {
    max = 6; domain = 'Experimental severity · 0–6'
    if (![observed, allowed].every(Number.isInteger)) return null
    format = n => `${LEVELS[Number(n)]} (${n})`
  } else if (b.code === 'affected_region_limit') {
    max = 4; domain = 'Affected regions · 0–4'
    if (![observed, allowed].every(Number.isInteger)) return null
  } else return null
  if ([observed, allowed].some(n => n < min || n > max)) return null
  const position = (n: number) => 100 * (n - min) / (max - min)
  return { observed: format(observed), allowed: format(allowed), observedPosition: position(observed), allowedPosition: position(allowed), domain }
}

export function blockerTitle(b: GradeBlocker): string {
  switch (b.code) {
    case 'centering_limit': return `${humanize(b.axis ?? 'Centering')} imbalance`
    case 'severity_limit': return `${humanize(b.region ?? 'Region')} severity`
    case 'affected_region_limit': return 'Affected region count'
    case 'measurement_unavailable': return 'Measurement unavailable'
    case 'missing_card_side': return 'Photo not analyzed'
    default: return humanize(b.code)
  }
}

// Only localize regions explicitly identified by the saved grade evaluation.
export function blockerRegions(b: GradeBlocker): DamageRegion[] {
  const valid: readonly DamageRegion[] = b.criterion === 'corners' ? CORNER_NAMES : b.criterion === 'edges' ? EDGE_NAMES : []
  const candidates = b.code === 'severity_limit' ? [b.region] : b.code === 'affected_region_limit' ? b.regions ?? [] : []
  return [...new Set(candidates.filter((r): r is DamageRegion => valid.some(name => name === r)))]
}
