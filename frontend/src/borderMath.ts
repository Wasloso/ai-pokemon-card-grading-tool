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

// Map the inner rectangle through the projective transform defined by the edited outer quad.
// The backend accepts axis-aligned inner lines, so average each transformed pair of endpoints.
export function reprojectLines(corners: Corners, lines: Lines, p: number): Lines | null {
  if (!validCorners(corners, p)) return null
  const [a, b, c, d] = corners
  const dx1 = b[0] - c[0], dx2 = d[0] - c[0]
  const dy1 = b[1] - c[1], dy2 = d[1] - c[1]
  const sx = a[0] - b[0] + c[0] - d[0]
  const sy = a[1] - b[1] + c[1] - d[1]
  const det = dx1 * dy2 - dx2 * dy1
  if (Math.abs(det) < 1e-9) return null
  const g = (sx * dy2 - dx2 * sy) / det
  const h = (dx1 * sy - sx * dy1) / det
  // Forward homography: unit square -> edited outer quad. Invert for each inner corner.
  const A = b[0] - a[0] + g * b[0], B = d[0] - a[0] + h * d[0]
  const D = b[1] - a[1] + g * b[1], E = d[1] - a[1] + h * d[1]
  function project([x, y]: Point): Point | null {
    const m = A - x * g, n = B - x * h
    const r = D - y * g, s = E - y * h
    const denom = m * s - n * r
    if (Math.abs(denom) < 1e-9) return null
    const u = ((x - a[0]) * s - n * (y - a[1])) / denom
    const v = (m * (y - a[1]) - (x - a[0]) * r) / denom
    if (!(u > 0 && u < 1 && v > 0 && v < 1)) return null
    return [p + u * (CARD_WIDTH - 1), p + v * (CARD_HEIGHT - 1)]
  }
  const [l, r, t, btm] = lines
  if (![l, r, t, btm].every(Number.isFinite) || l >= r || t >= btm) return null
  const tl = project([l, t]), tr = project([r, t])
  const br = project([r, btm]), bl = project([l, btm])
  if (!tl || !tr || !br || !bl) return null
  const mapped: Lines = [(tl[0] + bl[0]) / 2, (tr[0] + br[0]) / 2,
    (tl[1] + tr[1]) / 2, (bl[1] + br[1]) / 2]
  return validLines(mapped, p) ? mapped : null
}

export function moveOuterEdge(points: Corners, index: number, delta: number, p: number): Corners {
  const next = points.map(([x, y], i) => {
    if (i !== index && i !== (index + 1) % 4) return [x, y]
    return index % 2 === 0 ? [x, y + delta] : [x + delta, y]
  }) as Corners
  return validCorners(next, p) ? next : points
}

export function moveDraftLine(lines: Lines, index: number, value: number, p: number): Lines {
  if (!Number.isFinite(value)) return lines
  const { width, height } = previewSize(p)
  const min = [0, lines[0], 0, lines[2]][index]
  const max = [lines[1], width - 1, lines[3], height - 1][index]
  if (max - min < 0.02) return lines
  const next = [...lines] as Lines
  next[index] = Math.max(min + 0.01, Math.min(max - 0.01, value))
  return next
}

export function sameCorners(a: Corners, b: Corners): boolean {
  return a.every(([x, y], i) => Math.abs(x - b[i][0]) < 1e-7 && Math.abs(y - b[i][1]) < 1e-7)
}

export function sameLines(a: Lines, b: Lines): boolean {
  return a.every((value, i) => Math.abs(value - b[i]) < 1e-7)
}
