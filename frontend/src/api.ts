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
