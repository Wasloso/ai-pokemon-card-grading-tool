import type { CardSide } from './api.ts'

export type Grader = 'PSA' | 'CGC' | 'BGS'
export type Ratio = readonly [number, number]
export interface CenteringRule {
  readonly grade: string
  readonly front: number
  readonly back: number
}

// Project thresholds supplied on 2026-12-09, values are the larger percentage
// Ordered from highest to lowest grade. Omitted lower grades have no supplied centering cutoff.
export const STANDARDS_VERSION = '2026-12-09-project-v1'
export const GRADING_STANDARDS: Readonly<Record<Grader, readonly CenteringRule[]>> = {
  PSA: [
    { grade: '10', front: 55, back: 75 },
    { grade: '9', front: 60, back: 90 },
    { grade: '8', front: 65, back: 90 },
    { grade: '7', front: 70, back: 90 },
    { grade: '6', front: 80, back: 90 },
    { grade: '5', front: 85, back: 90 },
    { grade: '4', front: 85, back: 90 },
  ],
  CGC: [
    { grade: 'Pristine 10', front: 50, back: 50 },
    { grade: '10', front: 55, back: 75 },
    { grade: '9', front: 60, back: 90 },
    { grade: '8', front: 65, back: 90 },
    { grade: '7', front: 70, back: 90 },
    { grade: '6', front: 75, back: 90 },
    { grade: '5', front: 80, back: 90 },
    { grade: '4.5', front: 85, back: 90 },
    { grade: '3.5', front: 90, back: 90 },
    { grade: '3', front: 90, back: 100 }
  ],
  BGS: [
    { grade: 'Black Label 10', front: 50, back: 55 },
    { grade: 'Pristine 10', front: 50, back: 55 },
    { grade: '9.5', front: 55, back: 60 },
    { grade: '9', front: 55, back: 70 },
    { grade: '8', front: 60, back: 80 },
    { grade: '7', front: 65, back: 90 },
    { grade: '6', front: 70, back: 95 },
    { grade: '5', front: 75, back: 95 },
    { grade: '4', front: 80, back: 100 },
    { grade: '3', front: 85, back: 100 },
    { grade: '2', front: 90, back: 100 },
    { grade: '1', front: 100, back: 100 },
  ],
}

export type GradeEstimate =
  | { grader: Grader; status: 'unavailable' }
  | { grader: Grader; status: 'below_listed'; lowest: string; limit: number }
  | { grader: Grader; status: 'matched'; grades: readonly string[]; limit: number }

type PairedGradeEstimate =
  | { grader: Grader; status: 'unavailable' }
  | { grader: Grader; status: 'below_listed'; lowest: string; limitingSide: CardSide | 'both' }
  | { grader: Grader; status: 'matched'; grades: readonly string[]; limitingSide: CardSide | 'both' }

const GRADERS: readonly Grader[] = ['PSA', 'CGC', 'BGS']
const EPSILON = 1e-9

function validRatio(ratio: Ratio | null): ratio is Ratio {
  return Array.isArray(ratio) && ratio.length === 2 &&
    ratio.every((part) => Number.isFinite(part) && part >= 0 && part <= 100) &&
    Math.abs(ratio[0] + ratio[1] - 100) <= 0.01 + EPSILON
}

export function worstCentering(horizontal: Ratio | null, vertical: Ratio | null): number | null {
  if (!validRatio(horizontal) || !validRatio(vertical)) return null
  return Math.max(...horizontal, ...vertical)
}

function gradeRank(rules: readonly CenteringRule[], side: CardSide, worst: number): number {
  const index = rules.findIndex((rule) => worst <= rule[side] + EPSILON)
  return index < 0 ? rules.length : index
}

function gradeNames(grader: Grader, grade: string): readonly string[] {
  // Both of these BGS labels have identical centering requirements.
  return grader === 'BGS' && grade === 'Black Label 10' ? ['Black Label 10', 'Pristine 10'] : [grade]
}

export function estimateCenteringGrades(
  side: CardSide,
  horizontal: Ratio | null,
  vertical: Ratio | null,
): GradeEstimate[] {
  const worst = worstCentering(horizontal, vertical)
  return GRADERS.map((grader): GradeEstimate => {
    if (worst === null || (side !== 'front' && side !== 'back')) {
      return { grader, status: 'unavailable' }
    }
    const rules = GRADING_STANDARDS[grader]
    const best = rules[gradeRank(rules, side, worst)]
    if (!best) {
      const lowest = rules[rules.length - 1]
      return { grader, status: 'below_listed', lowest: lowest.grade, limit: lowest[side] }
    }
    return { grader, status: 'matched', grades: gradeNames(grader, best.grade), limit: best[side] }
  })
}

export function estimatePairedCenteringGrades(front: number | null, back: number | null): PairedGradeEstimate[] {
  return GRADERS.map((grader): PairedGradeEstimate => {
    if (front === null || back === null) return { grader, status: 'unavailable' }

    const rules = GRADING_STANDARDS[grader]
    const frontRank = gradeRank(rules, 'front', front)
    const backRank = gradeRank(rules, 'back', back)
    const best = rules[Math.max(frontRank, backRank)]
    const limitingSide = frontRank === backRank ? 'both' : frontRank > backRank ? 'front' : 'back'
    return best
      ? { grader, status: 'matched', grades: gradeNames(grader, best.grade), limitingSide }
      : { grader, status: 'below_listed', lowest: rules[rules.length - 1].grade, limitingSide }
  })
}
