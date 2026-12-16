// Native pixels, row-major, little-endian bit packing; identical to the API.
export function decodeMask(text: string, count: number): Uint8Array {
  if (!Number.isInteger(count) || count < 1 || count > 4_000_000 || text.length > 666668) throw new Error('Invalid mask size')
  const packed = atob(text)
  if (packed.length !== Math.ceil(count / 8)) throw new Error('Invalid mask length')
  const result = new Uint8Array(count)
  for (let i = 0; i < count; i++) result[i] = (packed.charCodeAt(i >> 3) >> (i & 7)) & 1
  if (count % 8 && packed.charCodeAt(packed.length - 1) >> (count % 8)) throw new Error('Invalid padding bits')
  return result
}

export function encodeMask(mask: Uint8Array): string {
  const packed = new Uint8Array(Math.ceil(mask.length / 8))
  for (let i = 0; i < mask.length; i++) if (mask[i]) packed[i >> 3] |= 1 << (i & 7)
  let text = ''
  for (let i = 0; i < packed.length; i += 8192) text += String.fromCharCode(...packed.subarray(i, i + 8192))
  return btoa(text)
}

export type PixelPoint = { x: number; y: number }
export function paintMask(mask: Uint8Array, allowed: Uint8Array, width: number, height: number, from: PixelPoint, to: PixelPoint, radius: number, value: 0 | 1): number {
  // Interpolation ensures a continuous stroke even when pointer events are sparse.
  const steps = Math.max(1, Math.ceil(Math.hypot(to.x - from.x, to.y - from.y)))
  let delta = 0
  for (let step = 0; step <= steps; step++) {
    const cx = Math.round(from.x + (to.x - from.x) * step / steps)
    const cy = Math.round(from.y + (to.y - from.y) * step / steps)
    for (let y = Math.max(0, cy - radius); y <= Math.min(height - 1, cy + radius); y++) {
      for (let x = Math.max(0, cx - radius); x <= Math.min(width - 1, cx + radius); x++) {
        if ((x-cx)**2 + (y-cy)**2 > radius**2) continue
        const i = y * width + x
        if (!allowed[i] || mask[i] === value) continue
        delta += value - mask[i]
        mask[i] = value
      }
    }
  }
  return delta
}