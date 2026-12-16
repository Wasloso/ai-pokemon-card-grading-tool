import json

import cv2
import numpy as np
import pytest
from PIL import Image

from card_grader.analysis import analyze_card
from card_grader.damage_metrics import measure_damage, summarize_damage
from card_grader.damage_regions import DamageRegion, extract_damage_regions
from card_grader.edge_regions import extract_edge_regions
from card_grader.edge_whitening import detect_edge_whitening
from card_grader.regions import CornerRegion
from test_edge_whitening import MATRIX, sample
from test_whitening import sample_card

SX, SY = 63 / 629, 88 / 879


def measure(region, mask, name='top', matrix=MATRIX, evaluated=None):
    return measure_damage(region, mask, region.analysis_mask if evaluated is None else evaluated,
                          matrix, name, geometry_status='supported')


def at(region, coordinates):
    mask = np.zeros_like(region.analysis_mask)
    left, top, _, _ = region.crop.bounds
    for x, y in coordinates:
        mask[y-top, x-left] = True
    assert not (mask & ~region.analysis_mask).any()
    return mask


def test_exact_area_and_extent():
    region = extract_edge_regions(sample(), MATRIX)['top']
    mask = at(region, [(x, y) for x in range(230, 234) for y in range(68, 71)])
    m = measure(region, mask)
    assert m['damage_area_mm2'] == pytest.approx(12 * SX * SY)
    assert m['damaged_length_mm'] == pytest.approx(4 * SX)
    assert m['component_count'] == 1
    assert m['components'][0]['source_bounds'] == [230, 68, 234, 71]
    assert m['largest_component_mm2'] == pytest.approx(m['damage_area_mm2'])
    assert m['max_damage_depth_mm'] == pytest.approx((10 - region.boundary_fit['offset']) * SY)


def test_no_double_counting_length_of_overlapping_projections():
    region = extract_edge_regions(sample(), MATRIX)['top']
    mask = at(region, [(230, 62), (231, 62), (230, 69), (231, 69), (250, 69)])
    m = measure(region, mask)
    assert m['component_count'] == 3
    assert m['damaged_length_mm'] == pytest.approx(3 * SX)
    assert sum(c['length_mm'] for c in m['components']) == pytest.approx(5 * SX)
    assert m['largest_component_mm2'] == pytest.approx(2 * SX * SY)


def test_resolution_invariance_for_same_pixel_footprint():
    region = extract_edge_regions(sample(), MATRIX)['top']
    mask = at(region, [(230, 68), (231, 68)])
    a = measure(region, mask)
    # Upscale a native crop exactly; align pixel centres with the old footprints.
    def upscale(value):
        return np.repeat(np.repeat(value, 2, axis=0), 2, axis=1)
    crop = CornerRegion(upscale(region.crop.image), tuple(2*v for v in region.crop.bounds), False)
    high = DamageRegion(crop, *(upscale(getattr(region, k)) for k in
                        ('roi_mask','card_mask','analysis_mask','reference_mask','boundary_mask')), region.boundary_fit)
    matrix = MATRIX @ np.array([[.5, 0, -.25], [0, .5, -.25], [0, 0, 1]])
    b = measure(high, upscale(mask), matrix=matrix)
    for key in ('damage_area_mm2', 'damaged_length_mm', 'analysis_area_mm2', 'damage_ratio'):
        assert a[key] == pytest.approx(b[key])
    assert b['components'][0]['candidate_pixels'] == 8
    assert b['evaluated_pixel_area_mm2_range'][0] == pytest.approx(a['evaluated_pixel_area_mm2_range'][0]/4)


def test_perspective_uses_projected_pixel_footprints():
    region = extract_edge_regions(sample(), MATRIX)['top']
    points = [(230, 68), (500, 68)]
    mask = at(region, points)
    matrix = MATRIX.copy()
    matrix[2, 0] = .0008
    m = measure(region, mask, matrix=matrix)
    expected = []
    for x, y in points:
        corners = np.array([[[x-.5,y-.5],[x+.5,y-.5],[x+.5,y+.5],[x-.5,y+.5]]], np.float64)
        poly = cv2.perspectiveTransform(corners, matrix)[0] * [SX,SY]
        expected.append(cv2.contourArea(poly.astype(np.float32)))
    assert m['damage_area_mm2'] == pytest.approx(sum(expected), rel=.0001)
    assert m['components'][0]['area_mm2'] != pytest.approx(m['components'][1]['area_mm2'])


def test_partial_coverage_uses_actual_evaluated_mask():
    image = sample()
    image[73:81, 181:252] = 130
    image[68, 280:282] = (70, 90, 130)
    region = extract_edge_regions(image, MATRIX)['top']
    result = detect_edge_whitening(region, MATRIX, 'top', version='v2')
    m = measure(region, result.mask, evaluated=result.evaluated_mask)
    assert m['status'] == 'partial'
    assert 0 < m['coverage'] < 1
    assert m['evaluated_area_mm2'] == pytest.approx(result.metrics['evaluated_pixels'] * SX * SY)
    assert m['damage_ratio'] == pytest.approx(result.metrics['whitening_ratio'])


def test_unavailable_distinct_from_zero():
    region = extract_edge_regions(sample(), MATRIX)['top']
    empty = np.zeros_like(region.analysis_mask)
    no = measure(region, empty, evaluated=empty)
    clean = measure(region, empty)
    assert no['status'] == 'unavailable' and no['damage_area_mm2'] is None
    assert no['components'] is None
    assert clean['status'] == 'measured' and clean['damage_area_mm2'] == 0
    assert clean['components'] == []
    assert clean['evaluated_pixel_area_mm2_range'][0] > 0


@pytest.mark.parametrize('name', ['top_left','top_right','bottom_left','bottom_right'])
def test_corner_depth_and_no_edge_length(name):
    image, matrix = sample_card(0)
    region = extract_damage_regions(image, matrix)[name]
    mask = np.zeros_like(region.analysis_mask)
    coords = np.argwhere(region.analysis_mask & ~region.boundary_mask)
    y,x = coords[len(coords)//2]
    mask[y,x] = True
    m = measure(region, mask, name, matrix)
    assert m['damage_area_mm2'] == pytest.approx(SX*SY)
    assert m['max_damage_depth_mm'] > 0
    assert m['damaged_length_mm'] is None
    assert m['component_count'] == 1


def test_summary_does_not_count_missing_as_clean():
    region = extract_edge_regions(sample(), MATRIX)['top']
    m = measure(region, at(region, [(230,68)]))
    summary = summarize_damage({'top': {'damage_metrics': m}}, kind='edge')
    assert summary['status'] == 'partial'
    assert summary['evaluated_regions'] == 1
    assert summary['affected_regions'] == 1
    assert summary['coverage'] is None
    assert summary['damage_area_mm2'] == m['damage_area_mm2']
    assert summarize_damage({}, kind='corner')['damage_area_mm2'] is None


def test_invalid_masks_rejected():
    region = extract_edge_regions(sample(), MATRIX)['top']
    with pytest.raises(ValueError, match='masks'):
        measure(region, np.ones_like(region.analysis_mask))


def test_pipeline_export_and_unchanged_native_mask(tmp_path):
    image = sample()
    image[68:71,248:254] = 205
    path = tmp_path / 'card.png'
    Image.fromarray(image).save(path)
    report = analyze_card(path, tmp_path / 'results', side='back',
                          source_corners=[80,60,709,60,709,939,80,939],
                          whitening_enabled=True, edge_whitening=True)
    entry = report['edge_whitening']['regions']['top']
    mask = np.asarray(Image.open(tmp_path / 'results' / entry['mask'])) > 0
    assert int(mask.sum()) == entry['candidate_pixels']
    assert entry['damage_metrics']['damage_area_mm2'] == pytest.approx(mask.sum()*SX*SY)
    assert report['edge_whitening']['damage_metrics']['affected_regions'] == 1
    assert report == json.loads((tmp_path / 'results' / 'report.json').read_text())
    assert report['whitening']['damage_metrics']['expected_regions'] == 4