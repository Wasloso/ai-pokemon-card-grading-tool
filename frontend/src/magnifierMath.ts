export const LENS_SIZE = 180

interface ImageBounds {
  left: number
  top: number
  width: number
  height: number
}

// Keep the pointed source pixel at the centre, even near the image boundary
export function lensSample(
  bounds: ImageBounds, width: number, height: number,
  clientX: number, clientY: number,
) {
  if (![bounds.left, bounds.top, bounds.width, bounds.height, width, height, clientX, clientY].every(Number.isFinite) ||
    Math.min(bounds.width, bounds.height, width, height) <= 0) return null

  const x = (clientX - bounds.left) * width / bounds.width
  const y = (clientY - bounds.top) * height / bounds.height
  if (x < 0 || x > width || y < 0 || y > height) return null

  // At least 3x the displayed crop and at least 2x native image pixels
  const scale = Math.max(2, 3 * bounds.width / width, 3 * bounds.height / height)
  const half = LENS_SIZE / (2 * scale)
  const left = x - half
  const top = y - half
  const sx = Math.max(0, left)
  const sy = Math.max(0, top)
  const sw = Math.min(width, x + half) - sx
  const sh = Math.min(height, y + half) - sy

  return { sx, sy, sw, sh, dx: (sx - left) * scale, dy: (sy - top) * scale,
    dw: sw * scale, dh: sh * scale, scale }
}

export function lensPosition(x: number, y: number, viewportWidth: number, viewportHeight: number) {
  const margin = 8
  const gap = 16
  if (![x, y, viewportWidth, viewportHeight].every(Number.isFinite) ||
    viewportWidth < LENS_SIZE + 2 * margin || viewportHeight < LENS_SIZE + 2 * margin) return null
  const left = x + gap + LENS_SIZE <= viewportWidth - margin ? x + gap : x - gap - LENS_SIZE
  const top = y + gap + LENS_SIZE <= viewportHeight - margin ? y + gap : y - gap - LENS_SIZE
  return {
    left: Math.max(margin, Math.min(left, viewportWidth - LENS_SIZE - margin)),
    top: Math.max(margin, Math.min(top, viewportHeight - LENS_SIZE - margin)),
  }
}