
import assert from 'node:assert/strict'
import test from 'node:test'
import { getBackendStatus } from '../src/api.ts'

const health = { status: 'ok', service: 'card-grader' }

function stub({
  healthBody = health,
  capabilities = { corner_wear: true },
  status = 200
} = {}) {
  return async (path) =>
    Response.json(
      path === '/api/health' ? healthBody : capabilities,
      { status }
    )
}

test('loads the real endpoint paths and passes the abort signal', async () => {
  const calls = []
  const controller = new AbortController()

  const result = await getBackendStatus(
    controller.signal,
    async (path, options) => {
      calls.push(path)
      assert.equal(options.signal, controller.signal)
      assert.equal(options.cache, 'no-store')
      return stub()(path)
    }
  )

  assert.deepEqual(calls, [
    '/api/health',
    '/api/capabilities'
  ])

  assert.deepEqual(result, {
    health,
    capabilities: { corner_wear: true }
  })
})

test('disabled AI is a valid response', async () => {
  const result = await getBackendStatus(
    undefined,
    stub({ capabilities: { corner_wear: false } })
  )

  assert.equal(result.capabilities.corner_wear, false)
})

test('rejects HTTP errors', async () => {
  await assert.rejects(
    getBackendStatus(undefined, stub({ status: 503 })),
    /HTTP 503/
  )
})

test('rejects invalid health response', async () => {
  await assert.rejects(
    getBackendStatus(
      undefined,
      stub({ healthBody: { status: 'ok' } })
    ),
    /Unexpected health/
  )
})

test('rejects invalid capabilities response', async () => {
  await assert.rejects(
    getBackendStatus(
      undefined,
      stub({ capabilities: { corner_wear: 'true' } })
    ),
    /Unexpected capabilities/
  )
})

test('rejects malformed JSON', async () => {
  await assert.rejects(
    getBackendStatus(
      undefined,
      async () => new Response('not json')
    ),
    SyntaxError
  )
})

test('propagates network failure', async () => {
  await assert.rejects(
    getBackendStatus(undefined, async () => {
      throw new TypeError('fetch failed')
    }),
    /fetch failed/
  )
})
