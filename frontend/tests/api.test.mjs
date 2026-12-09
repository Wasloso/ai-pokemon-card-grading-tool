
import assert from 'node:assert/strict'
import test from 'node:test'
import {
  getBackendStatus,
  createAnalysis,
  artifactUrl,
  parseAnalysisResponse,
  correctGeometry,
  correctCentering,
  resetAnalysis
} from '../src/api.ts'

import {
  initialCorners,
  initialLines,
  moveCorner,
  moveLine,
  validCorners,
  validLines,
  centeringRatios,
  previewSize
} from '../src/borderMath.ts'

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

test('correction requests use the right methods and JSON payloads', async () => {
  const controller = new AbortController()
  const corners = initialCorners(24)
  const lines = [55.7994, 617.9974, 57, 869]

  let current

  for (const [action, call, payload] of [
    [
      'geometry',
      () => correctGeometry(id, corners, controller.signal, mock),
      { preview_corners: corners }
    ],
    [
      'centering',
      () => correctCentering(id, lines, controller.signal, mock),
      { preview_lines: lines }
    ],
    [
      'reset',
      () => resetAnalysis(id, controller.signal, mock),
      undefined
    ],
  ]) {
    current = { action, payload }
    assert.deepEqual(await call(), result)
  }

  function mock(path, init) {
    assert.equal(
      path,
      `/api/analyses/${id}/${current.action}`
    )

    assert.equal(
      init.method,
      current.action === 'reset' ? 'POST' : 'PATCH'
    )

    assert.equal(init.signal, controller.signal)
    assert.equal(init.cache, 'no-store')

    if (current.payload) {
      assert.equal(
        init.headers['Content-Type'],
        'application/json'
      )
      assert.deepEqual(
        JSON.parse(init.body),
        current.payload
      )
    } else {
      assert.equal(init.body, undefined)
    }

    return Promise.resolve(Response.json(result))
  }
})

test('correction errors and mismatched analysis IDs are rejected', async () => {
  await assert.rejects(
    correctCentering(
      id,
      [54, 620, 57, 869],
      undefined,
      async () => Response.json(
        { detail: 'Invalid card correction' },
        { status: 422 }
      )
    ),
    /HTTP 422.*Invalid card correction/
  )

  await assert.rejects(
    resetAnalysis(
      id,
      undefined,
      async () => Response.json({
        ...result,
        analysis_id: 'aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee'
      })
    ),
    /Unexpected analysis ID/
  )

  await assert.rejects(
    resetAnalysis(
      '../bad',
      undefined,
      () => assert.fail('Unexpected request')
    ),
    /Invalid analysis ID/
  )
})

test('preview dimensions and nominal corners include report padding', () => {
  assert.deepEqual(
    previewSize(24),
    { width: 678, height: 928 }
  )

  assert.deepEqual(
    initialCorners(24),
    [[24, 24], [653, 24], [653, 903], [24, 903]]
  )

  assert.deepEqual(
    initialCorners(10),
    [[10, 10], [639, 10], [639, 889], [10, 889]]
  )
})

test('outer corner edits reject crossed, concave or out-of-image points', () => {
  const corners = initialCorners(24)

  assert.ok(validCorners(corners, 24))

  assert.ok(!validCorners([
    corners[0], corners[2],
    corners[1], corners[3]
  ], 24))

  assert.ok(!validCorners([
    [24, 24], [653, 24],
    [100, 100], [24, 903]
  ], 24))

  assert.ok(!validCorners([
    [-1, 24], corners[1],
    corners[2], corners[3]
  ], 24))

  assert.equal(
    moveCorner(corners, 0, [660, 915], 24),
    corners
  )

  assert.deepEqual(
    moveCorner(corners, 0, [-5, 24], 24)[0],
    [0, 24]
  )
})

test('initial inner guides use measured margins and live ratios match the backend', () => {
  const report = {
    ...result.report,
    preview_padding: 24,
    centering: {
      ...result.report.centering,
      sides: {
        left: {
          status: 'measured',
          margin_px: 28.7994
        },
        right: {
          status: 'measured',
          margin_px: 35.0026
        },
        top: {
          status: 'measured',
          margin_px: 33
        },
        bottom: {
          status: 'measured',
          margin_px: 34
        }
      }
    }
  }

  const initial = initialLines(report)
  assert.equal(initial.estimated, false)

  const changed = moveLine(
    initial.lines,
    0,
    initial.lines[0] + 3,
    24
  )

  const ratios = centeringRatios(changed, 24)

  assert.deepEqual(
    ratios.horizontal.map(x => x.toFixed(2)),
    ['47.60', '52.40']
  )

  assert.deepEqual(
    ratios.vertical.map(x => x.toFixed(2)),
    ['49.25', '50.75']
  )

  assert.ok(validLines(
    moveLine(initial.lines, 0, 10000, 24),
    24
  ))

  assert.equal(
    centeringRatios([620, 57, 57, 869], 24),
    null
  )
})

test('missing centering measurements use explicitly estimated initial guides', () => {
  const initial = initialLines(result.report)

  assert.equal(initial.estimated, true)
  assert.ok(validLines(initial.lines, 24))
})
