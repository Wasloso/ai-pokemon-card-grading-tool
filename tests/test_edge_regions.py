import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
from PIL import Image

from card_grader.damage_regions import extract_damage_regions
from card_grader.edge_regions import EDGE_NAMES, extract_edge_regions


def sample():
    image = np.random.default_rng(42).integers(0, 256, (1000, 800, 3), dtype=np.uint8)
    matrix = np.array([[1., 0, -80], [0, 1., -60], [0, 0, 1.]])
    return image, matrix


def test_native_pixels_and_masks():
    image, matrix = sample()
    regions = extract_edge_regions(image, matrix)
    assert tuple(regions) == EDGE_NAMES
    for region in regions.values():
        x1, y1, x2, y2 = region.crop.bounds
        np.testing.assert_array_equal(region.crop.image, image[y1:y2, x1:x2])
        assert not region.crop.clipped
        for mask in (region.roi_mask, region.card_mask, region.analysis_mask,
                     region.reference_mask, region.boundary_mask):
            assert mask.dtype == bool
            assert mask.shape == region.crop.image.shape[:2]
            assert mask.any()
        assert not (region.card_mask & ~region.roi_mask).any()
        assert not (region.analysis_mask & ~region.card_mask).any()
        assert not (region.reference_mask & ~region.card_mask).any()
        assert not (region.analysis_mask & region.reference_mask).any()
        assert not (region.boundary_mask & ~region.roi_mask).any()
        assert (region.boundary_mask & ~region.card_mask).any()


@pytest.mark.parametrize('name', EDGE_NAMES)
def test_mask_distances_and_corner_cutoffs(name):
    image, matrix = sample()
    region = extract_edge_regions(image, matrix)[name]
    left, top, _, _ = region.crop.bounds
    length = 629 if name in ('top', 'bottom') else 879

    def at(mask, s, d):
        u, v = {'top': (s, d), 'bottom': (s, 879-d),
                'left': (d, s), 'right': (629-d, s)}[name]
        return bool(mask[60+v-top, 80+u-left])

    for s in (101, length // 2, length-101):
        assert at(region.roi_mask, s, -12)
        assert not at(region.card_mask, s, -1)
        assert at(region.analysis_mask, s, 0)
        assert at(region.analysis_mask, s, 12)
        assert not at(region.analysis_mask, s, 13)
        assert at(region.reference_mask, s, 13)
        assert at(region.reference_mask, s, 20)
        assert at(region.boundary_mask, s, -4)
        assert at(region.boundary_mask, s, 4)
        assert not at(region.boundary_mask, s, 5)
    for s in (100, length-100):
        assert not at(region.roi_mask, s, 5)


@pytest.mark.parametrize('perspective', [False, True])
def test_disjoint_regions_and_complete_analysis_band(perspective):
    image, matrix = sample()
    if perspective:
        corners = np.float32([[150, 100], [650, 200], [700, 850], [60, 780]])
        matrix = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [629, 0], [629, 879], [0, 879]]))
    edges = extract_edge_regions(image, matrix)
    corners = extract_damage_regions(image, matrix)
    for kind in ('roi', 'analysis', 'reference'):
        occupancy = np.zeros(image.shape[:2], np.uint8)
        for region in (*edges.values(), *corners.values()):
            x1, y1, x2, y2 = region.crop.bounds
            occupancy[y1:y2, x1:x2] += getattr(region, f'{kind}_mask')
        assert occupancy.max() == 1
    # Compare combined analysis to the full nominal rounded-rectangle band.
    y, x = np.indices(image.shape[:2], dtype=np.float64)
    z = matrix[2, 0]*x + matrix[2, 1]*y + matrix[2, 2]
    u = (matrix[0, 0]*x + matrix[0, 1]*y + matrix[0, 2])/z
    v = (matrix[1, 0]*x + matrix[1, 1]*y + matrix[1, 2])/z
    qx = 25 - np.minimum(u, 629-u)
    qy = 25 - np.minimum(v, 879-v)
    dist = 25 - (np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0))
    expected = (dist >= -1e-8) & (dist <= 12+1e-8)
    occupancy = np.zeros(image.shape[:2], bool)
    for region in (*edges.values(), *corners.values()):
        x1, y1, x2, y2 = region.crop.bounds
        occupancy[y1:y2, x1:x2] |= region.analysis_mask
    np.testing.assert_array_equal(occupancy, expected)


def test_homography_scale_and_clipping():
    image = np.zeros((880, 630, 3), np.uint8)
    base = extract_edge_regions(image, np.eye(3))
    scaled = extract_edge_regions(image, -7*np.eye(3))
    for name in EDGE_NAMES:
        assert base[name].crop.clipped
        assert base[name].crop.bounds == scaled[name].crop.bounds
        np.testing.assert_array_equal(base[name].analysis_mask, scaled[name].analysis_mask)
        assert base[name].analysis_mask.any()


@pytest.mark.parametrize('kwargs', [{'size': 315}, {'edge_band': 25}, {'uncertainty': 13}, {'margin': float('nan')}])
def test_invalid_parameters(kwargs):
    image, matrix = sample()
    with pytest.raises(ValueError):
        extract_edge_regions(image, matrix, **kwargs)


@pytest.mark.parametrize('matrix', [np.zeros((3, 3)), np.ones((3, 3)), np.eye(2), np.array([[1., 0, 0], [0, 1., 0], [0.003, 0, -1.]])])
def test_invalid_homography(matrix):
    image, _ = sample()
    with pytest.raises(ValueError):
        extract_edge_regions(image, matrix)


def test_debug_export(tmp_path):
    image, matrix = sample()
    source = tmp_path / 'card.png'
    report = tmp_path / 'report.json'
    output = tmp_path / 'edges'
    Image.fromarray(image).save(source)
    report.write_text(json.dumps({'homography': matrix.tolist(), 'edge_quality': {'status': 'supported'}}))
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'inspect_edge_regions.py'
    subprocess.run([sys.executable, str(script), str(source), str(report), '--output', str(output)], check=True)
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['geometry_status'] == 'supported'
    assert len(list(output.glob('*.png'))) == 28
    for name, region in summary['regions'].items():
        shape = np.array(Image.open(output / f'{name}.png')).shape[:2]
        for entry in region['masks'].values():
            mask = np.array(Image.open(output / entry['file']))
            assert mask.shape == shape
            assert set(np.unique(mask)) <= {0, 255}
            assert np.count_nonzero(mask) == entry['pixels']
