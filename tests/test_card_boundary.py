import numpy as np
import pytest
from PIL import Image

from card_grader.analysis import analyze_card
from card_grader.damage_regions import extract_damage_regions
from card_grader.edge_quality import assess_edge_quality
from card_grader.edge_regions import extract_edge_regions
from card_grader.whitening import detect_corner_whitening


def rounded_card(radius=34, background=245, offset=0):
    image = np.full((1000, 800, 3), background, np.uint8)
    y, x = np.ogrid[:880, :630]
    qx = radius - np.minimum(x, 629-x)
    qy = radius - np.minimum(y, 879-y)
    card = radius >= np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
    patch = image[60+offset:940+offset, 80+offset:710+offset]
    patch[card] = (42, 63, 115)
    patch[40:840, 40:590] = (210, 210, 210)
    matrix = np.array([[1., 0, -80], [0, 1., -60], [0, 0, 1.]])
    return image, matrix


@pytest.mark.parametrize('radius', [16, 25, 34, 40])
def test_fitted_radius_avoids_white_background(radius):
    image, matrix = rounded_card(radius)
    for region in extract_damage_regions(image, matrix).values():
        assert region.boundary_fit['status'] == 'fitted'
        assert abs(region.boundary_fit['radius'] - radius) < 4
        result = detect_corner_whitening(region)
        assert result.metrics['status'] == 'measured'
        assert result.metrics['candidate_pixels'] == 0


def test_local_straight_defect_preserved_even_if_same_color_as_background():
    image, matrix = rounded_card()
    image[60:65, 140:147] = 245
    region = extract_damage_regions(image, matrix)['top_left']
    result = detect_corner_whitening(region)
    assert result.metrics['candidate_pixels'] == 35
    assert region.boundary_fit['status'] == 'fitted'


def test_straight_edge_offset_excludes_background_without_erasing_defect():
    image, matrix = rounded_card(offset=2)
    image[62:66, 350:358] = 245
    edge = extract_edge_regions(image, matrix)['top']
    assert edge.boundary_fit['status'] == 'fitted'
    assert 1 <= edge.boundary_fit['offset'] <= 2.5
    result = detect_corner_whitening(edge)
    assert result.metrics['candidate_pixels'] == 32


def test_no_evidence_falls_back_without_inventing_boundary():
    image = np.full((1000, 800, 3), 120, np.uint8)
    matrix = np.array([[1., 0, -80], [0, 1., -60], [0, 0, 1.]])
    for region in extract_damage_regions(image, matrix).values():
        assert region.boundary_fit['status'] == 'nominal_fallback'
        assert region.boundary_fit['coverage'] == 0


def test_source_frame_is_not_observed_boundary():
    image, _ = rounded_card()
    clipped = image[60:940, 80:710].copy()
    quality = assess_edge_quality(clipped, np.eye(3))
    assert quality['status'] == 'needs_review'
    assert all('source_boundary_unverified' in side['reasons'] for side in quality['sides'].values())


def test_report_records_boundary_fit_without_altering_original_crop(tmp_path):
    image, _ = rounded_card()
    source = tmp_path / 'card.png'
    Image.fromarray(image).save(source)
    output = tmp_path / 'out'
    result = analyze_card(source, output, side='back', source_corners=[80, 60, 709, 60, 709, 939, 80, 939],
                          whitening_enabled=True, edge_whitening=True, export_damage_regions=True)
    assert result['damage_regions']['method'] == 'adaptive_rounded_corner_v2'
    assert result['geometry_status'] == 'supported'
    for name, region in result['regions'].items():
        left, top, right, bottom = region['bounds']
        np.testing.assert_array_equal(np.asarray(Image.open(output / region['file'])), image[top:bottom,left:right])
        assert result['whitening']['regions'][name]['boundary_fit']['status'] == 'fitted'
    assert all(v['boundary_fit']['status'] == 'fitted' for v in result['edge_whitening']['regions'].values())


def test_local_arc_defect_survives_robust_fit():
    image, matrix = rounded_card()
    y, x = np.ogrid[:880, :630]
    distance = 34 - np.hypot(np.maximum(34-x, 0), np.maximum(34-y, 0))
    defect = (distance >= 0) & (distance < 4) & (x > 7) & (x < 16) & (y < 20)
    image[60:940, 80:710][defect] = 245
    region = extract_damage_regions(image, matrix)['top_left']
    result = detect_corner_whitening(region)
    left, top, right, bottom = region.crop.bounds
    expected = np.zeros(image.shape[:2], dtype=bool)
    expected[60:940, 80:710] = defect
    expected = expected[top:bottom, left:right]
    assert region.boundary_fit['status'] == 'fitted'
    assert not (result.mask & ~expected).any()
    # The conservative subpixel fringe may exclude a few ambiguous edge pixels.
    assert (result.mask & expected).sum() / expected.sum() >= .8