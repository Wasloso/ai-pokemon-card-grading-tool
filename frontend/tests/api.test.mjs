import assert from 'node:assert/strict'
import test from 'node:test'
import { getBackendStatus, createAnalysis, artifactUrl, parseAnalysisResponse, correctGeometry, correctCentering, resetAnalysis } from '../src/api.ts'

const health = { status: 'ok', service: 'card-grader' }
function stub({ healthBody = health, capabilities = { corner_wear: true }, status = 200 } = {}) {
  return async (path) => Response.json(path === '/api/health' ? healthBody : capabilities, { status })
}

test('loads the real endpoint paths and passes the abort signal', async () => {
  const calls = []
  const controller = new AbortController()
  const result = await getBackendStatus(controller.signal, async (path, options) => {
    calls.push(path)
    assert.equal(options.signal, controller.signal)
    assert.equal(options.cache, 'no-store')
    return stub()(path)
  })
  assert.deepEqual(calls, ['/api/health', '/api/capabilities'])
  assert.deepEqual(result, { health, capabilities: { corner_wear: true } })
})

test('disabled AI is a valid response', async () => {
  const result = await getBackendStatus(undefined, stub({ capabilities: { corner_wear: false } }))
  assert.equal(result.capabilities.corner_wear, false)
})

test('rejects HTTP errors', async () => {
  await assert.rejects(getBackendStatus(undefined, stub({ status: 503 })), /HTTP 503/)
})

test('rejects invalid health response', async () => {
  await assert.rejects(getBackendStatus(undefined, stub({ healthBody: { status: 'ok' } })), /Unexpected health/)
})

test('rejects invalid capabilities response', async () => {
  await assert.rejects(getBackendStatus(undefined, stub({ capabilities: { corner_wear: 'true' } })), /Unexpected capabilities/)
})

test('rejects malformed JSON', async () => {
  await assert.rejects(getBackendStatus(undefined, async () => new Response('not json')), SyntaxError)
})

test('propagates network failure', async () => {
  await assert.rejects(getBackendStatus(undefined, async () => { throw new TypeError('fetch failed') }), /fetch failed/)
})

const id = '7770bb50-aff0-44c8-8538-cc4181735443'
const options = {
  side: 'back', whitening: true, edge_whitening: false,
  rotate_180: false, corner_wear: true
}
const result = {
  analysis_id: id,
  report: {
    card_side: 'back', geometry_source: 'automatic', geometry_status: 'supported',
    centering: { status: 'measured', horizontal: [45.14, 54.86], vertical: [49.25, 50.75] },
    whitening: { status: 'partial', regions: {
      top_left: { status: 'measured', whitening_ratio: 0 },
      top_right: { status: 'unavailable', whitening_ratio: null }
    } }
  }
}
const image = new File(['image'], 'card.jpg', { type: 'image/jpeg' })

test('uploads image and all analysis options as multipart form data', async () => {
  const controller = new AbortController()
  const response = await createAnalysis(image, options, controller.signal, async (path, init) => {
    assert.equal(path, '/api/analyses')
    assert.equal(init.method, 'POST')
    assert.equal(init.signal, controller.signal)
    assert.equal(init.headers, undefined)
    assert.ok(init.body instanceof FormData)
    assert.equal(init.body.get('image').name, image.name)
    for (const [key, value] of Object.entries(options)) {
      assert.equal(init.body.get(key), String(value))
    }
    return Response.json(result, { status: 201 })
  })
  assert.deepEqual(response, result)
})

test('reports backend analysis errors', async () => {
  await assert.rejects(createAnalysis(image, options, undefined, async () =>
    Response.json({ detail: 'Could not analyze the card image' }, { status: 422 })
  ), /HTTP 422.*Could not analyze/)
})

test('rejects empty or oversized uploads before sending', async () => {
  const noFetch = () => assert.fail('Unexpected request')
  await assert.rejects(createAnalysis(new File([], 'empty.jpg'), options, undefined, noFetch), /Empty image/)
  const large = new File([new Uint8Array(15 * 1024 * 1024 + 1)], 'large.png')
  await assert.rejects(createAnalysis(large, options, undefined, noFetch), /15 MiB/)
})

test('preserves zero, unavailable measurements and extra report fields', () => {
  const data = structuredClone(result)
  data.report.centering.vertical = null
  data.report.homography = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  assert.deepEqual(parseAnalysisResponse(data), data)
})

test('rejects invalid analysis response and metrics', () => {
  assert.throws(() => parseAnalysisResponse({ ...result, analysis_id: '../other' }), /Unexpected analysis response/)
  const data = structuredClone(result)
  data.report.whitening.regions.top_left.whitening_ratio = 2
  assert.throws(() => parseAnalysisResponse(data), /Unexpected analysis report/)
  data.report.whitening.regions.top_left.whitening_ratio = 0
  data.report.centering.horizontal = ['45', 55]
  assert.throws(() => parseAnalysisResponse(data), /Unexpected analysis report/)
})

test('constructs relative artifact URLs and rejects traversal', () => {
  assert.equal(artifactUrl(id, 'edge_whitening/left_preview.png'),
    `/api/analyses/${id}/artifacts/edge_whitening/left_preview.png`)
  assert.throws(() => artifactUrl(id, '../source.png'), /Invalid artifact path/)
  assert.throws(() => artifactUrl('../other', 'rectified.png'), /Invalid artifact path/)
})

import { initialCorners, initialLines, moveCorner, moveLine, validCorners, validLines, centeringRatios, previewSize, reprojectLines, moveOuterEdge, moveDraftLine, sameCorners, sameLines } from '../src/borderMath.ts'

test('correction requests use the right methods and JSON payloads', async () => {
  const controller = new AbortController()
  const corners = initialCorners(24)
  const lines = [55.7994, 617.9974, 57, 869]
  let current
  for (const [action, call, payload] of [
    ['geometry', () => correctGeometry(id, corners, controller.signal, mock), { preview_corners: corners }],
    ['centering', () => correctCentering(id, lines, controller.signal, mock), { preview_lines: lines }],
    ['reset', () => resetAnalysis(id, controller.signal, mock), undefined],
  ]) {
    current = { action, payload }
    assert.deepEqual(await call(), result)
  }
  function mock(path, init) {
    assert.equal(path, `/api/analyses/${id}/${current.action}`)
    assert.equal(init.method, current.action === 'reset' ? 'POST' : 'PATCH')
    assert.equal(init.signal, controller.signal)
    assert.equal(init.cache, 'no-store')
    if (current.payload) {
      assert.equal(init.headers['Content-Type'], 'application/json')
      assert.deepEqual(JSON.parse(init.body), current.payload)
    } else assert.equal(init.body, undefined)
    return Promise.resolve(Response.json(result))
  }
})

test('correction errors and mismatched analysis IDs are rejected', async () => {
  await assert.rejects(correctCentering(id, [54, 620, 57, 869], undefined,
    async () => Response.json({ detail: 'Invalid card correction' }, { status: 422 })), /HTTP 422.*Invalid card correction/)
  await assert.rejects(resetAnalysis(id, undefined, async () => Response.json({ ...result,
    analysis_id: 'aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee' })), /Unexpected analysis ID/)
  await assert.rejects(resetAnalysis('../bad', undefined, () => assert.fail('Unexpected request')), /Invalid analysis ID/)
})

test('preview dimensions and nominal corners include report padding', () => {
  assert.deepEqual(previewSize(24), { width: 678, height: 928 })
  assert.deepEqual(initialCorners(24), [[24, 24], [653, 24], [653, 903], [24, 903]])
  assert.deepEqual(initialCorners(10), [[10, 10], [639, 10], [639, 889], [10, 889]])
})

test('outer corner edits reject crossed, concave or out-of-image points', () => {
  const corners = initialCorners(24)
  assert.ok(validCorners(corners, 24))
  assert.ok(!validCorners([corners[0], corners[2], corners[1], corners[3]], 24))
  assert.ok(!validCorners([[24, 24], [653, 24], [100, 100], [24, 903]], 24))
  assert.ok(!validCorners([[-1, 24], corners[1], corners[2], corners[3]], 24))
  assert.equal(moveCorner(corners, 0, [660, 915], 24), corners)
  assert.deepEqual(moveCorner(corners, 0, [-5, 24], 24)[0], [0, 24])
})

test('initial inner guides use measured margins and live ratios match the backend', () => {
  const report = { ...result.report, preview_padding: 24, centering: { ...result.report.centering,
    sides: { left: { status: 'measured', margin_px: 28.7994 }, right: { status: 'measured', margin_px: 35.0026 },
      top: { status: 'measured', margin_px: 33 }, bottom: { status: 'measured', margin_px: 34 } } } }
  const initial = initialLines(report)
  assert.equal(initial.estimated, false)
  const changed = moveLine(initial.lines, 0, initial.lines[0] + 3, 24)
  const ratios = centeringRatios(changed, 24)
  assert.deepEqual(ratios.horizontal.map(x => x.toFixed(2)), ['47.60', '52.40'])
  assert.deepEqual(ratios.vertical.map(x => x.toFixed(2)), ['49.25', '50.75'])
  assert.ok(validLines(moveLine(initial.lines, 0, 10000, 24), 24))
  assert.equal(centeringRatios([620, 57, 57, 869], 24), null)
})

test('missing centering measurements use explicitly estimated initial guides', () => {
  const initial = initialLines(result.report)
  assert.equal(initial.estimated, true)
  assert.ok(validLines(initial.lines, 24))
})


const referenceLines = [52.7994, 617.9974, 57, 869]

function near(actual, expected) {
  assert.ok(actual)
  assert.equal(actual.length, expected.length)
  actual.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) < 1e-6, `${value} != ${expected[i]}`))
}

test('nominal geometry leaves inner guides unchanged', () => {
  near(reprojectLines(initialCorners(24), referenceLines, 24), referenceLines)
})

test('moving the outer left edge updates live centering', () => {
  const corners = moveOuterEdge(initialCorners(24), 3, 3, 24)
  assert.deepEqual(corners, [[27, 24], [653, 24], [653, 903], [27, 903]])
  const lines = reprojectLines(corners, referenceLines, 24)
  const ratios = centeringRatios(lines, 24)
  near(ratios.horizontal, [100 * (28.7994 - 3) / (28.7994 - 3 + 35.0026), 100 * 35.0026 / (28.7994 - 3 + 35.0026)])
  near(ratios.vertical, [100 * 33 / 67, 100 * 34 / 67])
})

test('perspective reprojection agrees with OpenCV reference', () => {
  const corners = [[20, 22], [659, 28], [648, 908], [28, 899]]
  near(reprojectLines(corners, referenceLines, 24),
    [52.81374684009337, 617.6604390285956, 55.14241502665004, 867.5121897336319])
})

test('inner rectangle outside edited outer geometry has no valid ratio', () => {
  const corners = moveOuterEdge(initialCorners(24), 3, 40, 24)
  assert.equal(reprojectLines(corners, referenceLines, 24), null)
  assert.equal(reprojectLines(initialCorners(24), [600, 50, 57, 869], 24), null)
})

test('outer edge dragging rejects invalid geometry and leaves other endpoints unchanged', () => {
  const corners = initialCorners(24)
  assert.equal(moveOuterEdge(corners, 0, -30, 24), corners)
  assert.deepEqual(moveOuterEdge(corners, 0, 5, 24), [[24, 29], [653, 29], [653, 903], [24, 903]])
})

test('draft guides may extend into padding but cannot cross, and comparisons tolerate floating error', () => {
  const lines = moveDraftLine(referenceLines, 0, 10, 24)
  assert.equal(lines[0], 10)
  assert.ok(moveDraftLine(lines, 0, 10000, 24)[0] < lines[1])
  assert.ok(sameLines(referenceLines, reprojectLines(initialCorners(24), referenceLines, 24)))
  assert.ok(sameCorners(initialCorners(24), initialCorners(24)))
  assert.ok(!sameCorners(initialCorners(24), moveOuterEdge(initialCorners(24), 0, 1, 24)))
})

// Centering-only grading estimates
import { estimateCenteringGrades, worstCentering, GRADING_STANDARDS } from '../src/gradingStandards.ts'

function estimateFor(grader, side, worst) {
  return estimateCenteringGrades(side, [worst, 100 - worst], [50, 50])
    .find((estimate) => estimate.grader === grader)
}

function expectedGrade(grader, side, worst, grade, limit) {
  assert.deepEqual(estimateFor(grader, side, worst), {
    grader, status: 'matched', grades: Array.isArray(grade) ? grade : [grade], limit
  })
}

test('PSA front thresholds are inclusive and select the highest listed grade', () => {
  for (const [worst, grade, limit] of [
    [50, '10', 55], [55, '10', 55], [55.001, '9', 60],
    [60, '9', 60], [60.001, '8', 65], [65, '8', 65],
    [70, '7', 70], [70.001, '6', 80], [80, '6', 80],
    [80.001, '5', 85], [85, '5', 85]
  ]) expectedGrade('PSA', 'front', worst, grade, limit)
  assert.deepEqual(estimateFor('PSA', 'front', 85.001), {
    grader: 'PSA', status: 'below_listed', lowest: '4', limit: 85
  })
})

test('PSA and CGC back thresholds choose the highest grade when lower grades share a limit', () => {
  for (const grader of ['PSA', 'CGC']) {
    expectedGrade(grader, 'back', 75, '10', 75)
    expectedGrade(grader, 'back', 75.001, '9', 90)
    expectedGrade(grader, 'back', 90, '9', 90)
  }
  assert.deepEqual(estimateFor('PSA', 'back', 90.001), {
    grader: 'PSA', status: 'below_listed', lowest: '4', limit: 90
  })
  expectedGrade('CGC', 'back', 90.001, '3', 100)
  expectedGrade('CGC', 'back', 100, '3', 100)
  expectedGrade('CGC', 'back', 50, 'Pristine 10', 50)
  expectedGrade('CGC', 'back', 50.001, '10', 75)
})

test('CGC front includes pristine and the supplied fractional grades', () => {
  for (const [worst, grade, limit] of [
    [50, 'Pristine 10', 50], [50.001, '10', 55], [55, '10', 55],
    [60, '9', 60], [65, '8', 65], [70, '7', 70], [75, '6', 75],
    [80, '5', 80], [80.001, '4.5', 85], [85, '4.5', 85],
    [85.001, '3.5', 90], [90, '3.5', 90]
  ]) expectedGrade('CGC', 'front', worst, grade, limit)
  assert.deepEqual(estimateFor('CGC', 'front', 90.001), {
    grader: 'CGC', status: 'below_listed', lowest: '3', limit: 90
  })
})

test('BGS front reports both top labels and honors the shared 9 and 9.5 threshold', () => {
  expectedGrade('BGS', 'front', 50, ['Black Label 10', 'Pristine 10'], 50)
  for (const [worst, grade, limit] of [
    [50.001, '9.5', 55], [55, '9.5', 55], [55.001, '8', 60],
    [60, '8', 60], [65, '7', 65], [70, '6', 70], [75, '5', 75],
    [80, '4', 80], [85, '3', 85], [90, '2', 90], [90.001, '1', 100], [100, '1', 100]
  ]) expectedGrade('BGS', 'front', worst, grade, limit)
})

test('BGS back uses its distinct limits down to 100/0', () => {
  expectedGrade('BGS', 'back', 55, ['Black Label 10', 'Pristine 10'], 55)
  for (const [worst, grade, limit] of [
    [55.001, '9.5', 60], [60, '9.5', 60], [60.001, '9', 70],
    [70, '9', 70], [80, '8', 80], [90, '7', 90],
    [90.001, '6', 95], [95, '6', 95], [95.001, '4', 100], [100, '4', 100]
  ]) expectedGrade('BGS', 'back', worst, grade, limit)
})

test('grades use the worse axis and are independent of margin order', () => {
  const a = estimateCenteringGrades('front', [49, 51], [42, 58])
  const b = estimateCenteringGrades('front', [58, 42], [51, 49])
  assert.deepEqual(a, b)
  assert.deepEqual(a.map((item) => item.grades), [['9'], ['9'], ['8']])
  assert.equal(worstCentering([49, 51], [42, 58]), 58)
})

test('missing or invalid ratios cannot produce a grading estimate', () => {
  for (const ratio of [null, [0, 0], [NaN, 50], [Infinity, 0], [105, -5], [30, 50], [50]]) {
    assert.equal(worstCentering(ratio, [50, 50]), null)
    assert.ok(estimateCenteringGrades('back', ratio, [50, 50]).every((item) => item.status === 'unavailable'))
    assert.ok(estimateCenteringGrades('front', [50, 50], ratio).every((item) => item.status === 'unavailable'))
  }
})

test('all supplied grade thresholds remain represented, including duplicate limits', () => {
  assert.deepEqual(Object.values(GRADING_STANDARDS).map((rules) => rules.length), [7, 10, 12])
  assert.deepEqual(GRADING_STANDARDS.PSA.at(-1), { grade: '4', front: 85, back: 90 })
  assert.deepEqual(GRADING_STANDARDS.CGC.at(-1), { grade: '3', front: 90, back: 100 })
  assert.deepEqual(GRADING_STANDARDS.BGS.find((rule) => rule.grade === '9'), { grade: '9', front: 55, back: 70 })
  assert.equal(GRADING_STANDARDS.BGS.find((rule) => rule.grade === '5').back, 95)
  for (const grade of ['4', '3', '2', '1']) {
    assert.equal(GRADING_STANDARDS.BGS.find((rule) => rule.grade === grade).back, 100)
  }
})

test('live border adjustments change the grade estimate using the same displayed ratios', () => {
  const p = 24
  const lines = [p + 28, p + 629 - 32, p + 30, p + 879 - 30]
  const before = centeringRatios(lines, p)
  assert.deepEqual(estimateCenteringGrades('front', before.horizontal, before.vertical).map((item) => item.grades), [['10'], ['10'], ['9.5']])
  const changed = centeringRatios(moveDraftLine(lines, 0, p + 20, p), p)
  assert.deepEqual(estimateCenteringGrades('front', changed.horizontal, changed.vertical).map((item) => item.grades), [['8'], ['8'], ['7']])
})

import { inspectRegion, availableView, comparisonView, inspectionUrl, CORNER_NAMES, EDGE_NAMES } from '../src/damageInspection.ts'

function inspectionReport() {
  return {
    ...structuredClone(result.report),
    regions: Object.fromEntries(CORNER_NAMES.map(name => [name, { file: `${name}.png` }])),
    whitening: { status: 'measured', regions: Object.fromEntries(CORNER_NAMES.map(name => [name, {
      status: 'measured', whitening_ratio: 0, candidate_pixels: 0,
      preview: `whitening/${name}_preview.png`, mask: `whitening/${name}_mask.png`
    }])) },
    edge_whitening: { status: 'partial', regions: Object.fromEntries(EDGE_NAMES.map(name => [name, {
      status: 'partial', file: `edge_whitening/${name}.png`,
      preview: `edge_whitening/${name}_preview.png`, mask: `edge_whitening/${name}_mask.png`,
      coverage: 0.8, whitening_ratio: 0.01, candidate_pixels: 10, segment_count: 9, measured_segments: 7
    }])) },
    corner_wear: { status: 'predicted', regions: { top_left: { status: 'predicted', prediction: 'worn', worn_probability: 0.75 } } }
  }
}

test('inspection resolves all eight native crops and their reported masks', () => {
  const report = inspectionReport()
  for (const name of [...CORNER_NAMES, ...EDGE_NAMES]) {
    const item = inspectRegion(report, name)
    const isCorner = CORNER_NAMES.includes(name)
    const folder = isCorner ? 'whitening' : 'edge_whitening'
    assert.equal(item.paths.original, isCorner ? `${name}.png` : `${folder}/${name}.png`)
    assert.equal(item.paths.preview, `${folder}/${name}_preview.png`)
    assert.equal(item.paths.mask, `${folder}/${name}_mask.png`)
    assert.equal(item.kind, isCorner ? 'corner' : 'edge')
  }
})

test('corner inspection keeps zero whitening separate from AI wear', () => {
  const item = inspectRegion(inspectionReport(), 'top_left')
  assert.equal(item.measurement.whitening_ratio, 0)
  assert.equal(item.measurement.candidate_pixels, 0)
  assert.equal(item.ai.worn_probability, 0.75)
  assert.equal(inspectRegion(inspectionReport(), 'top').ai, undefined)
})

test('partial edge exposes measured coverage and real mask', () => {
  const item = inspectRegion(inspectionReport(), 'left')
  assert.equal(item.status, 'partial')
  assert.equal(item.measurement.coverage, 0.8)
  assert.equal(item.measurement.measured_segments, 7)
  assert.equal(availableView(item, 'mask'), 'mask')
})

test('unavailable measurement never advertises a mask or overlay', () => {
  const report = inspectionReport()
  Object.assign(report.edge_whitening.regions.left, { status: 'unavailable', reason: 'insufficient_blue_reference', whitening_ratio: null })
  const item = inspectRegion(report, 'left')
  assert.equal(item.reason, 'insufficient_blue_reference')
  assert.equal(item.measurement.whitening_ratio, null)
  assert.deepEqual(item.paths, { original: 'edge_whitening/left.png', preview: null, mask: null })
  assert.equal(availableView(item, 'mask'), 'original')
})

test('disabled detectors do not prevent viewing an exported corner crop', () => {
  const report = inspectionReport()
  delete report.whitening
  delete report.edge_whitening
  const corner = inspectRegion(report, 'top_left')
  const edge = inspectRegion(report, 'left')
  assert.equal(corner.status, 'not_requested')
  assert.equal(availableView(corner, 'preview'), 'original')
  assert.equal(edge.status, 'not_requested')
  assert.equal(availableView(edge, 'original'), null)
})

test('unsupported layout is distinct from a measured zero', () => {
  const report = inspectionReport()
  report.edge_whitening = { status: 'unsupported_layout', reason: 'supported_border_required', regions: {} }
  const item = inspectRegion(report, 'left')
  assert.equal(item.status, 'unsupported_layout')
  assert.equal(item.reason, 'supported_border_required')
  assert.equal(item.measurement, undefined)
  assert.equal(availableView(item, 'mask'), null)
})

test('inspection rejects missing or unexpected artifact paths rather than guessing', () => {
  const report = inspectionReport()
  report.regions.top_left.file = '../source.png'
  report.whitening.regions.top_left.mask = 'whitening/top_right_mask.png'
  delete report.whitening.regions.top_left.preview
  const item = inspectRegion(report, 'top_left')
  assert.deepEqual(item.paths, { original: null, preview: null, mask: null })
  assert.throws(() => inspectRegion(report, '../bad'), /Invalid damage region/)
})

test('inspection URLs track the active revision and never request missing images', () => {
  const item = inspectRegion(inspectionReport(), 'left')
  assert.equal(inspectionUrl(id, item, 'preview', 3), `/api/analyses/${id}/artifacts/edge_whitening/left_preview.png?revision=3`)
  assert.notEqual(inspectionUrl(id, item, 'preview', 2), inspectionUrl(id, item, 'preview', 3))
  assert.equal(inspectionUrl(id, { ...item, paths: { ...item.paths, mask: null } }, 'mask', 3), null)
})


// Hover magnifier
import { lensSample, lensPosition, LENS_SIZE } from '../src/magnifierMath.ts'

const lensBounds = { left: 100, top: 200, width: 300, height: 150 }

test('magnifier maps a fitted image to native coordinates', () => {
  const sample = lensSample(lensBounds, 600, 300, 250, 275)
  assert.equal(sample.scale, 2)
  assert.equal(sample.sx, 255)
  assert.equal(sample.sy, 105)
  assert.equal(sample.sw, 90)
  assert.equal(sample.dw, LENS_SIZE)
  assert.equal(sample.dx, 0)
})

test('magnifier uses at least three times the current display scale', () => {
  const sample = lensSample({ left: 0, top: 0, width: 1200, height: 600 }, 600, 300, 600, 300)
  assert.equal(sample.scale, 6)
  assert.equal(sample.sx, 285)
  assert.equal(sample.sw, 30)
  assert.equal(sample.dw, LENS_SIZE)
})

test('magnifier clips source pixels at top left and preserves the pointed position', () => {
  const sample = lensSample(lensBounds, 600, 300, 100, 200)
  assert.equal(sample.sx, 0)
  assert.equal(sample.sy, 0)
  assert.equal(sample.dx, LENS_SIZE / 2)
  assert.equal(sample.dy, LENS_SIZE / 2)
  assert.equal(sample.dw, LENS_SIZE / 2)
})

test('magnifier handles a very thin edge crop', () => {
  const sample = lensSample({ left: 0, top: 0, width: 20, height: 400 }, 40, 800, 10, 200)
  assert.equal(sample.sx, 0)
  assert.equal(sample.sw, 40)
  assert.equal(sample.dx, 50)
  assert.equal(sample.dw, 80)
})

test('magnifier rejects unloaded images and invalid pointer positions', () => {
  assert.equal(lensSample(lensBounds, 0, 300, 250, 275), null)
  assert.equal(lensSample(lensBounds, 600, 300, 99, 275), null)
  assert.equal(lensSample(lensBounds, 600, 300, 250, NaN), null)
})

test('magnifier placement flips at viewport edges and stays on screen', () => {
  assert.deepEqual(lensPosition(100, 100, 800, 600), { left: 116, top: 116 })
  assert.deepEqual(lensPosition(790, 590, 800, 600), { left: 594, top: 394 })
  assert.deepEqual(lensPosition(100, 100, 200, 200), { left: 8, top: 8 })
  assert.equal(lensPosition(50, 50, 150, 150), null)
})
import { EDITOR_ZOOMS, zoomScrollOffset } from '../src/editorZoom.ts'

test('main editor zoom levels are relative to the fitted preview', () => {
  assert.deepEqual(EDITOR_ZOOMS, [1, 1.5, 2, 3])
})

test('zooming in preserves the centre of the visible image', () => {
  assert.equal(zoomScrollOffset(0, 600, 600, 1200, 600), 300)
  assert.equal(zoomScrollOffset(0, 800, 800, 1600, 600), 500)
})

test('zooming again after panning preserves the normalized centre', () => {
  assert.equal(zoomScrollOffset(450, 1200, 600, 1800, 600), 825)
  assert.equal(zoomScrollOffset(825, 1800, 600, 1200, 600), 450)
})

test('zoom scrolling clamps at image boundaries and when the image fits', () => {
  assert.equal(zoomScrollOffset(0, 1200, 600, 900, 600), 0)
  assert.equal(zoomScrollOffset(600, 1200, 600, 900, 600), 300)
  assert.equal(zoomScrollOffset(450, 1200, 600, 600, 600), 0)
})

test('invalid or hidden viewport dimensions do not produce invalid scroll positions', () => {
  assert.equal(zoomScrollOffset(0, 0, 0, 1200, 600), 0)
  assert.equal(zoomScrollOffset(NaN, 600, 600, 1200, 600), 0)
  assert.equal(zoomScrollOffset(0, 600, 600, 1200, -1), 0)
})

import { listSessions, openSession, deleteSession, sessionReportJson } from '../src/api.ts'

const savedSingle = { analysis_id: id, kind: 'single', sides: ['back'], updated_at: '2026-12-13T19:00:00Z' }
const savedPaired = { ...savedSingle, kind: 'paired', sides: ['front', 'back'] }
const pairedReport = { analysis_id: id, front: { ...result.report, card_side: 'front' }, back: result.report }

test('loads the saved session list without caching', async () => {
  const controller = new AbortController()
  const expected = { sessions: [savedSingle], skipped: 2 }
  assert.deepEqual(await listSessions(controller.signal, async (path, init) => {
    assert.equal(path, '/api/analyses')
    assert.equal(init.signal, controller.signal)
    assert.equal(init.cache, 'no-store')
    return Response.json(expected)
  }), expected)
})

test('rejects malformed or duplicate session summaries', async () => {
  for (const sessions of [[{ ...savedSingle, analysis_id: '../bad' }], [{ ...savedSingle, updated_at: 'invalid' }], [savedSingle, savedSingle], [{ ...savedPaired, sides: ['back'] }]]) {
    await assert.rejects(listSessions(undefined, async () => Response.json({ sessions, skipped: 0 })), /Unexpected session list/)
  }
})

test('reopens the correct single and paired endpoints', async () => {
  for (const [session, expected, route] of [[savedSingle, result, 'analyses'], [savedPaired, pairedReport, 'paired-analyses']]) {
    assert.deepEqual(await openSession(session, undefined, async (path, init) => {
      assert.equal(path, `/api/${route}/${id}`)
      assert.equal(init.cache, 'no-store')
      return Response.json(expected)
    }), expected)
  }
})

test('opening rejects mismatched IDs or sides and unsafe paths', async () => {
  await assert.rejects(openSession(savedSingle, undefined, async () => Response.json({ ...result, analysis_id: 'aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee' })), /Unexpected saved analysis/)
  await assert.rejects(openSession(savedPaired, undefined, async () => Response.json({ ...pairedReport, front: pairedReport.back })), /Unexpected reports for card sides/)
  await assert.rejects(openSession({ ...savedSingle, analysis_id: '../other' }, undefined, () => assert.fail('Unexpected request')), /Invalid session/)
})

test('delete requires 204 and uses the same session endpoint for both kinds', async () => {
  const controller = new AbortController()
  await deleteSession(id, controller.signal, async (path, init) => {
    assert.equal(path, `/api/analyses/${id}`)
    assert.equal(init.method, 'DELETE')
    assert.equal(init.signal, controller.signal)
    return new Response(null, { status: 204 })
  })
  await assert.rejects(deleteSession(id, undefined, async () => new Response(null, { status: 404 })), /HTTP 404/)
  await assert.rejects(deleteSession('../bad', undefined, () => assert.fail('Unexpected request')), /Invalid analysis ID/)
})

test('JSON export preserves complete saved reports including extra fields', () => {
  const saved = structuredClone(pairedReport)
  saved.front.extra = { value: 42 }
  assert.deepEqual(JSON.parse(sessionReportJson(saved)), saved)
  assert.deepEqual(JSON.parse(sessionReportJson(result)), result)
})

import { ACCEPTED_IMAGE_TYPES, createPairedAnalysis } from '../src/api.ts'

test('file picker offers JPEG, PNG, TIFF and HEIF and WebP', () => {
  const types = ACCEPTED_IMAGE_TYPES.split(',')
  for (const type of ['image/jpeg', 'image/png', 'image/tiff', 'image/heic', 'image/heif', '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.heic', '.heif']) {
    assert.ok(types.includes(type), type)
  }
  assert.ok(types.includes('.webp'))
  assert.ok(types.includes('image/webp'))
})

test('new image formats are uploaded unchanged even when MIME is unknown', async () => {
  for (const extension of ['webp', 'tif', 'tiff', 'heic', 'heif']) {
    const photo = new File([new Uint8Array([0, 15, 255])], `card.${extension}`)
    await createAnalysis(photo, options, undefined, async (path, init) => {
      assert.equal(path, '/api/analyses')
      const uploaded = init.body.get('image')
      assert.equal(uploaded.name, photo.name)
      assert.deepEqual(await uploaded.arrayBuffer(), await photo.arrayBuffer())
      return Response.json(result, { status: 201 })
    })
  }
})

test('paired upload accepts mixed TIFF and HEIC without client conversion', async () => {
  const front = new File(['tiff bytes'], 'front.tif', { type: 'image/tiff' })
  const back = new File(['heif bytes'], 'back.heic', { type: 'image/heic' })
  const pairedOptions = { whitening: true, edge_whitening: true, corner_wear: false, rotate_front_180: false, rotate_back_180: true }
  assert.deepEqual(await createPairedAnalysis({ front, back }, pairedOptions, undefined, async (path, init) => {
    assert.equal(path, '/api/paired-analyses')
    assert.equal(init.body.get('front').name, front.name)
    assert.equal(init.body.get('back').name, back.name)
    assert.equal(await init.body.get('front').text(), 'tiff bytes')
    assert.equal(await init.body.get('back').text(), 'heif bytes')
    return Response.json(pairedReport, { status: 201 })
  }), pairedReport)
})

import { decodeMask, encodeMask, paintMask } from '../src/damageMaskMath.ts'
import { getDamageEditor, correctDamage } from '../src/api.ts'

test('manual masks round trip with native row-major little-endian bit packing', () => {
  const mask = Uint8Array.from([1, 0, 1, 0, 1, 0, 0, 1, 1])
  assert.deepEqual(decodeMask(encodeMask(mask), mask.length), mask)
  assert.equal(encodeMask(Uint8Array.from([1, 0, 1, 0, 1, 0])), 'FQ==')
  assert.throws(() => decodeMask('/w==', 6), /padding/)
  assert.throws(() => decodeMask('AA==', 9), /length/)
})

test('brush draws a continuous stroke only in the permitted band', () => {
  const mask = new Uint8Array(50)
  const allowed = new Uint8Array(50)
  allowed.fill(1, 20, 30)
  assert.equal(paintMask(mask, allowed, 10, 5, { x: 0, y: 2 }, { x: 9, y: 2 }, 1, 1), 10)
  assert.deepEqual(mask, allowed)
  assert.equal(paintMask(mask, allowed, 10, 5, { x: 0, y: 2 }, { x: 9, y: 2 }, 1, 0), -10)
  assert.equal(mask.some(Boolean), false)
})

test('loads the editor for the requested side and validates response', async () => {
  const data = {revision: 'original', width: 3, height: 2, mask: 'AA==', allowed: 'Pw=='}
  const result = await getDamageEditor({id, side: 'back'}, 'left', undefined, async (path, opts) => {
    assert.equal(path, `/api/analyses/${id}/damage/left?side=back`)
    assert.equal(opts.cache, 'no-store')
    return Response.json(data)
  })
  assert.deepEqual(result, data)
  await assert.rejects(getDamageEditor(id, 'left', undefined, async () => Response.json({...data, width: 0})), /Invalid mask/)
})

test('manual mask save sends revision and packed mask and surfaces stale revision error', async () => {
  await assert.rejects(correctDamage({id, side: 'back'}, 'left', 'original', 'AA==', undefined, async (path, opts) => {
    assert.equal(path, `/api/analyses/${id}/damage/left?side=back`)
    assert.equal(opts.method, 'PATCH')
    assert.deepEqual(JSON.parse(opts.body), {revision:'original', mask:'AA=='})
    return Response.json({detail:'Analysis changed; reopen the mask editor'}, {status:409})
  }), /Analysis changed/)
})

import { getGrades, parseGradeResponse } from '../src/gradeApi.ts'

const gradingId = 'c5dba970-c947-4bd3-a592-3068c0a03794'
function gradingPayload(paired = false) {
  const score = () => ({ status: 'estimated', grade: 9, blockers: [] })
  const estimate = () => ({ ...score(), special_designation: null,
    criteria: { centering: score(), corners: score(), edges: score() } })
  return { analysis_id: gradingId, grades: {
    standards_version: 'experimental_grading_v2', provisional: true, calibrated: false,
    surface_evaluated: false, authenticity_evaluated: false,
    missing_sides: paired ? [] : ['front'],
    observations: paired ? { front: { review_reasons: [] }, back: { review_reasons: [] } } :
      { back: { review_reasons: [] } },
    graders: Object.fromEntries(['PSA', 'BGS', 'CGC'].map(name => [name, {
      faces: paired ? { front: estimate(), back: estimate() } : { back: estimate() },
      card: paired ? estimate() : { status: 'incomplete', grade: null, special_designation: null,
        blockers: [{ side: 'front', code: 'missing_card_side' }] },
    }]))
  }}
}

test('loads grading endpoint with no cache and abort signal', async () => {
  const controller = new AbortController()
  const data = gradingPayload()
  const result = await getGrades(gradingId, controller.signal, async (path, options) => {
    assert.equal(path, `/api/analyses/${gradingId}/grades`)
    assert.equal(options.cache, 'no-store')
    assert.equal(options.signal, controller.signal)
    return Response.json(data)
  })
  assert.deepEqual(result, data)
})

test('accepts paired grades, rejects unsupported or misleading values', () => {
  const paired = gradingPayload(true)
  assert.deepEqual(parseGradeResponse(paired, gradingId), paired)
  for (const [grader, grade] of [['PSA', 9.5], ['PSA', 8.5], ['BGS', 7.5]]) {
    const data = gradingPayload(true)
    data.grades.graders[grader].card.grade = grade
    assert.throws(() => parseGradeResponse(data, gradingId), /Unexpected grade/)
  }
  const bgs = gradingPayload(true)
  bgs.grades.graders.BGS.card.grade = 9.5
  assert.deepEqual(parseGradeResponse(bgs, gradingId), bgs)
  const cgc = gradingPayload(true)
  cgc.grades.graders.CGC.card.grade = 8.5
  assert.deepEqual(parseGradeResponse(cgc, gradingId), cgc)
  const special = gradingPayload(true)
  special.grades.graders.BGS.card.special_designation = 'Black Label 10'
  assert.throws(() => parseGradeResponse(special, gradingId), /Unexpected grade/)
})

test('does not accept a whole-card estimate with a missing side', () => {
  const single = gradingPayload()
  single.grades.graders.PSA.card = single.grades.graders.PSA.faces.back
  assert.throws(() => parseGradeResponse(single, gradingId), /Unexpected grade/)
  assert.throws(() => parseGradeResponse(gradingPayload(), 'wrong'), /Unexpected grading response/)
})

test('rejects invalid ID and grading HTTP errors', async () => {
  await assert.rejects(getGrades('invalid', undefined, async () => {
    throw new Error('must not fetch')
  }), /Invalid analysis ID/)
  await assert.rejects(getGrades(gradingId, undefined, async () =>
    Response.json({}, { status: 404 })), /HTTP 404/)
})

import { blockerComparison, defaultTrial, selectTrial, blockerTitle, blockerRegions } from '../src/gradeExplanationUtils.ts'

const rule = (grade, failures = [], missing = []) => ({ grade, failures, missing, eligible: !failures.length && !missing.length })
const severityBlocker = { side: 'back', criterion: 'corners', code: 'severity_limit', region: 'top_left', observed: 4, allowed: 3 }

test('grade explanation compares the actual immediately higher evaluated tier', () => {
  const trials = [rule(10, [severityBlocker]), rule(9.5, [severityBlocker]), rule(9)]
  const estimate = { status: 'estimated', grade: 9, blockers: [severityBlocker], rule_evaluations: trials }
  assert.equal(defaultTrial(estimate).grade, 9.5)
  assert.equal(selectTrial(estimate, 10), trials[0])
  assert.equal(selectTrial(estimate, 8.5), trials[1])
  assert.equal(defaultTrial({ ...estimate, status: 'below_modeled_range', grade: null }), trials[2])
  assert.equal(defaultTrial({ ...estimate, status: 'incomplete', grade: null }), trials[2])
  assert.equal(defaultTrial({ ...estimate, grade: 10 }), trials[0])
  assert.equal(defaultTrial({ ...estimate, rule_evaluations: undefined }), undefined)
})

test('comparison scales use centering percent, ordinal severity and region count independently', () => {
  assert.deepEqual(blockerComparison({ side: 'front', code: 'centering_limit', observed: 60, allowed: 55 }), {
    observed: '60%', allowed: '55%', observedPosition: 20, allowedPosition: 10, domain: 'Larger border share · 50–100%',
  })
  assert.equal(blockerComparison(severityBlocker).observed, 'Moderate (4)')
  assert.equal(blockerComparison(severityBlocker).allowed, 'Minor (3)')
  assert.equal(blockerComparison(severityBlocker).allowedPosition, 50)
  assert.equal(blockerComparison({ side: 'back', code: 'affected_region_limit', observed: 4, allowed: 0 }).observedPosition, 100)
  assert.equal(blockerComparison({ ...severityBlocker, observed: 7 }), null)
  assert.equal(blockerComparison({ ...severityBlocker, allowed: undefined }), null)
  assert.equal(blockerComparison({ ...severityBlocker, observed: 1.5 }), null)
  assert.equal(blockerComparison({ side: 'back', code: 'measurement_unavailable' }), null)
  assert.equal(blockerTitle({ side: 'front', code: 'missing_card_side' }), 'Photo not analyzed')
})

test('optional rule evaluations are validated without requiring newer backend fields', () => {
  const data = gradingPayload(true)
  const entry = data.grades.graders.BGS.card
  entry.rule_evaluations = [rule(10, [severityBlocker]), rule(9.5, [severityBlocker]), rule(9)]
  assert.equal(parseGradeResponse(data, gradingId).grades.graders.BGS.card.rule_evaluations.length, 3)
  for (const invalid of [
    [rule(10), rule(8.5)],
    [rule(9), rule(10)],
    [rule(10), rule(10)],
    [{ ...rule(10, [severityBlocker]), eligible: true }],
    [],
  ]) {
    entry.rule_evaluations = invalid
    assert.throws(() => parseGradeResponse(data, gradingId), /Unexpected grade/)
  }
})


test('grade localization exposes only explicitly reported regions for the matching criterion', () => {
  assert.deepEqual(blockerRegions(severityBlocker), ['top_left'])
  assert.deepEqual(blockerRegions({ ...severityBlocker, criterion: 'edges' }), [])
  assert.deepEqual(blockerRegions({ ...severityBlocker, code: 'measurement_unavailable' }), [])
  assert.deepEqual(blockerRegions({ ...severityBlocker, code: 'centering_limit' }), [])
  assert.deepEqual(blockerRegions({ ...severityBlocker, code: 'affected_region_limit', regions: ['top_left', 'top_left', 'bottom_right', 'left', 'unknown'] }), ['top_left', 'bottom_right'])
  assert.deepEqual(blockerRegions({ side: 'back', criterion: 'edges', code: 'affected_region_limit', regions: ['right', 'top', 'top_right'] }), ['right', 'top'])
  assert.deepEqual(blockerRegions({ side: 'back', criterion: 'edges', code: 'affected_region_limit' }), [])
})

import { damageRegionBounds } from '../src/damageInspection.ts'
test('damage highlights are inside the saved preview and distinguish corners from edges', () => {
  for (const p of [0, 24, 80]) {
    const tr = damageRegionBounds('top_right', p)
    const bl = damageRegionBounds('bottom_left', p)
    assert.equal(tr.x + tr.width, p + 630)
    assert.equal(tr.y, p)
    assert.equal(bl.x, p)
    assert.equal(bl.y + bl.height, p + 880)
    for (const name of ['top_left', 'top_right', 'bottom_left', 'bottom_right', 'top', 'right', 'bottom', 'left']) {
      const { x, y, width, height } = damageRegionBounds(name, p)
      assert.ok(x >= p && y >= p && x + width <= p + 630 && y + height <= p + 880)
    }
    const right = damageRegionBounds('right', p)
    assert.equal(right.x + right.width, p + 630)
    assert.ok(right.height > tr.height && right.width < tr.width)
  }
})


test('comparison uses original and a reported derived crop from the same region', () => {
  const corner = inspectRegion(inspectionReport(), 'top_left')
  const edge = inspectRegion(inspectionReport(), 'left')
  for (const region of [corner, edge]) {
    assert.equal(comparisonView(region, 'original'), 'preview')
    assert.equal(comparisonView(region, 'preview'), 'preview')
    assert.equal(comparisonView(region, 'mask'), 'mask')
    assert.equal(comparisonView({ ...region, paths: { ...region.paths, preview: null } }, 'preview'), 'mask')
    assert.equal(comparisonView({ ...region, paths: { ...region.paths, mask: null } }, 'mask'), 'preview')
    assert.equal(comparisonView({ ...region, paths: { ...region.paths, original: null } }, 'mask'), null)
    assert.equal(comparisonView({ ...region, paths: { ...region.paths, preview: null, mask: null } }, 'original'), null)
  }
})

test('review preview is optional and cannot replace a missing side or bypass grade validation', () => {
  const data = gradingPayload(true)
  const card = data.grades.graders.PSA.card
  card.review_preview = structuredClone(card)
  card.status = 'incomplete'
  card.grade = null
  assert.equal(parseGradeResponse(data, gradingId).grades.graders.PSA.card.review_preview.grade, 9)
  const single = gradingPayload()
  single.grades.graders.PSA.card.review_preview = card.review_preview
  assert.throws(() => parseGradeResponse(single, gradingId), /Unexpected grade/)
  card.review_preview.grade = 11
  assert.throws(() => parseGradeResponse(data, gradingId), /Unexpected grade/)
})

test('BGS comparison requires both sides and preserves centering', () => {
  const data = gradingPayload(true)
  const p = { method: 'fixed_centering_v1', centering: 9, corners: 8, edges: 9, grade: 8.5 }
  data.grades.bgs_preview = p
  assert.deepEqual(parseGradeResponse(data, gradingId).grades.bgs_preview, p)
  for (const change of [{ grade: 9 }, { centering: 10 }, { edges: 10 }, { method: 'other' }]) {
    data.grades.bgs_preview = { ...p, ...change }
    assert.throws(() => parseGradeResponse(data, gradingId), /BGS comparison/)
  }
  const single = gradingPayload(false)
  single.grades.bgs_preview = p
  assert.throws(() => parseGradeResponse(single, gradingId), /BGS comparison/)
})
