import type { AnalysisReport } from './api.ts'

export type Point = [number, number]
export type Corners = [Point, Point, Point, Point]
export type Lines = [number, number, number, number]

export const CARD_WIDTH = 630
export const CARD_HEIGHT = 880

export function previewSize(padding: number) {
  return { width: CARD_WIDTH + 2 * padding, height: CARD_HEIGHT + 2 * padding }
}

export function initialCorners(padding: number): Corners {
  return [[padding, padding], [padding + 629, padding],
    [padding + 629, padding + 879], [padding, padding + 879]]
}

export function initialLines(report: AnalysisReport): { lines: Lines; estimated: boolean } {
  const p = report.preview_padding ?? 24
  const sides = report.centering.sides
  let estimated = false
  function margin(name: string, limit: number) {
    const side = sides?.[name]
    const value = side?.margin_px
    if (side?.status === 'measured' && typeof value === 'number' &&
      Number.isFinite(value) && value > 0 && value < limit) return value
    estimated = true
    return 30
  }
  const lines: Lines = [p + margin('left', 629), p + 629 - margin('right', 629),
    p + margin('top', 879), p + 879 - margin('bottom', 879)]
  if (!validLines(lines, p)) {
    return { lines: [p + 30, p + 599, p + 30, p + 849], estimated: true }
  }
  return { lines, estimated }
}

export function validCorners(points: Corners, padding: number): boolean {
  const { width, height } = previewSize(padding)
  if (!points.every(([x, y]) => Number.isFinite(x) && Number.isFinite(y) &&
    x >= 0 && x < width && y >= 0 && y < height)) return false
  // Clockwise in image coordinates, strictly convex and nondegenerate.
  const crosses = points.map((a, i) => {
    const b = points[(i + 1) % 4], c = points[(i + 2) % 4]
    return (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
  })
  const area = points.reduce((sum, a, i) => {
    const b = points[(i + 1) % 4]
    return sum + a[0] * b[1] - a[1] * b[0]
  }, 0) / 2
  return crosses.every((cross) => cross > 0) && area >= 1
}

export function validLines([left, right, top, bottom]: Lines, p: number): boolean {
  return [left, right, top, bottom].every(Number.isFinite) &&
    p < left && left < right && right < p + 629 &&
    p < top && top < bottom && bottom < p + 879
}

export function centeringRatios(lines: Lines, p: number) {
  if (!validLines(lines, p)) return null
  const [l, r, t, b] = lines
  function ratio(a: number, b: number): [number, number] {
    const left = 100 * a / (a + b)
    return [left, 100 - left]
  }
  return { horizontal: ratio(l - p, p + 629 - r), vertical: ratio(t - p, p + 879 - b) }
}

export function moveCorner(points: Corners, index: number, point: Point, p: number): Corners {
  const { width, height } = previewSize(p)
  const next = points.map((value, i) => i === index ? [
    Math.max(0, Math.min(width - 1, point[0])), Math.max(0, Math.min(height - 1, point[1])),
  ] : value) as Corners
  return validCorners(next, p) ? next : points
}

export function moveLine(lines: Lines, index: number, value: number, p: number): Lines {
  const next = [...lines] as Lines
  const min = [p, lines[0], p, lines[2]][index]
  const max = [lines[1], p + 629, lines[3], p + 879][index]
  if (max - min < 0.02) return lines
  next[index] = Math.max(min + 0.01, Math.min(max - 0.01, value))
  return validLines(next, p) ? next : lines
}
