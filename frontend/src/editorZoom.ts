export const EDITOR_ZOOMS = [1, 1.5, 2, 3] as const
export type EditorZoom = typeof EDITOR_ZOOMS[number]

// Keep the centre of the visible area over the same normalized image point
export function zoomScrollOffset(
  offset: number, oldSize: number, oldViewport: number,
  newSize: number, newViewport: number,
): number {
  if (![offset, oldSize, oldViewport, newSize, newViewport].every(Number.isFinite) ||
    Math.min(oldSize, oldViewport, newSize, newViewport) <= 0) return 0
  const anchor = Math.max(0, Math.min(1, (offset + oldViewport / 2) / oldSize))
  return Math.max(0, Math.min(Math.max(0, newSize - newViewport), anchor * newSize - newViewport / 2))
}