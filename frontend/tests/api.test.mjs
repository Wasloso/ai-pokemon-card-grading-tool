
import assert from 'node:assert/strict'
import test from 'node:test'
import {
  getBackendStatus,
  createAnalysis,
  artifactUrl,
  parseAnalysisResponse
} from '../src/api.ts'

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

const id = '7770bb50-aff0-44c8-8538-cc4181735443'

const options = {
  side: 'back',
  whitening: true,
  edge_whitening: false,
  rotate_180: false,
  corner_wear: true
}

const result = {
  analysis_id: id,
  report: {
    card_side: 'back',
    geometry_source: 'automatic',
    geometry_status: 'supported',
    centering: {
      status: 'measured',
      horizontal: [45.14, 54.86],
      vertical: [49.25, 50.75]
    },
    whitening: {
      status: 'partial',
      regions: {
        top_left: {
          status: 'measured',
          whitening_ratio: 0
        },
        top_right: {
          status: 'unavailable',
          whitening_ratio: null
        }
      }
    }
  }
}

const image = new File(
  ['image'],
  'card.jpg',
  { type: 'image/jpeg' }
)

test('uploads image and all analysis options as multipart form data', async () => {
  const controller = new AbortController()

  const response = await createAnalysis(
    image,
    options,
    controller.signal,
    async (path, init) => {
      assert.equal(path, '/api/analyses')
      assert.equal(init.method, 'POST')
      assert.equal(init.signal, controller.signal)
      assert.equal(init.headers, undefined)
      assert.ok(init.body instanceof FormData)
      assert.equal(
        init.body.get('image').name,
        image.name
      )

      for (const [key, value] of Object.entries(options)) {
        assert.equal(
          init.body.get(key),
          String(value)
        )
      }

      return Response.json(result, { status: 201 })
    }
  )

  assert.deepEqual(response, result)
})

test('reports backend analysis errors', async () => {
  await assert.rejects(
    createAnalysis(
      image,
      options,
      undefined,
      async () => Response.json(
        { detail: 'Could not analyze the card image' },
        { status: 422 }
      )
    ),
    /HTTP 422.*Could not analyze/
  )
})

test('rejects empty or oversized uploads before sending', async () => {
  const noFetch = () => assert.fail('Unexpected request')

  await assert.rejects(
    createAnalysis(
      new File([], 'empty.jpg'),
      options,
      undefined,
      noFetch
    ),
    /Empty image/
  )

  const large = new File(
    [new Uint8Array(15 * 1024 * 1024 + 1)],
    'large.png'
  )

  await assert.rejects(
    createAnalysis(
      large,
      options,
      undefined,
      noFetch
    ),
    /15 MiB/
  )
})

test('preserves zero, unavailable measurements and extra report fields', () => {
  const data = structuredClone(result)

  data.report.centering.vertical = null
  data.report.homography = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
  ]

  assert.deepEqual(
    parseAnalysisResponse(data),
    data
  )
})

test('rejects invalid analysis response and metrics', () => {
  assert.throws(
    () => parseAnalysisResponse({
      ...result,
      analysis_id: '../other'
    }),
    /Unexpected analysis response/
  )

  const data = structuredClone(result)

  data.report.whitening.regions.top_left.whitening_ratio = 2

  assert.throws(
    () => parseAnalysisResponse(data),
    /Unexpected analysis report/
  )

  data.report.whitening.regions.top_left.whitening_ratio = 0
  data.report.centering.horizontal = ['45', 55]

  assert.throws(
    () => parseAnalysisResponse(data),
    /Unexpected analysis report/
  )
})

test('constructs relative artifact URLs and rejects traversal', () => {
  assert.equal(
    artifactUrl(id, 'edge_whitening/left_preview.png'),
    `/api/analyses/${id}/artifacts/edge_whitening/left_preview.png`
  )

  assert.throws(
    () => artifactUrl(id, '../source.png'),
    /Invalid artifact path/
  )

  assert.throws(
    () => artifactUrl('../other', 'rectified.png'),
    /Invalid artifact path/
  )
})
