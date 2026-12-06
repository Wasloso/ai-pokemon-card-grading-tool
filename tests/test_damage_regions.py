import cv2
import numpy as np
import pytest
from PIL import Image

from card_grader.cli import main
from card_grader.damage_regions import extract_damage_regions
from card_grader.geometry import rectify_card
from card_grader.regions import extract_corner_regions


def sample():
    image = np.random.default_rng(42).integers(
        0, 256, (1000, 800, 3), dtype=np.uint8
    )
    matrix = np.array([[1., 0, -80], [0, 1., -60], [0, 0, 1.]])
    return image, matrix


def test_original_pixels_and_mask_invariants():
    image, matrix = sample()
    old = extract_corner_regions(image, matrix)
    new = extract_damage_regions(image, matrix)
    assert new.keys() == old.keys()
    for name, region in new.items():
        assert region.crop.bounds == old[name].bounds
        np.testing.assert_array_equal(region.crop.image, old[name].image)
        for mask in (region.roi_mask, region.card_mask, region.analysis_mask,
                     region.reference_mask, region.boundary_mask):
            assert mask.dtype == bool
            assert mask.shape == region.crop.image.shape[:2]
            assert mask.any()
        assert not (region.card_mask & ~region.roi_mask).any()
        assert not (region.analysis_mask & ~region.card_mask).any()
        assert not (region.reference_mask & ~region.card_mask).any()
        assert not (region.analysis_mask & region.reference_mask).any()
        assert (region.boundary_mask & ~region.card_mask).any()


@pytest.mark.parametrize('name', ['top_left', 'top_right', 'bottom_left', 'bottom_right'])
def test_corner_masks_match_expected_points(name):
    image, matrix = sample()
    region = extract_damage_regions(image, matrix)[name]
    left, top, _, _ = region.crop.bounds

    def at(mask, u, v):
        x = 80 + (629-u if name.endswith('right') else u)
        y = 60 + (879-v if name.startswith('bottom') else v)
        return mask[y-top, x-left]

    assert not at(region.card_mask, 0, 0)  # rounded-away corner
    assert at(region.analysis_mask, 50, 5)
    assert at(region.reference_mask, 50, 16)
    assert at(region.boundary_mask, 50, -2)
    assert not at(region.card_mask, 50, -2)
    assert not at(region.analysis_mask, 50, 40)


def test_perspective_and_scale_invariance():
    image, _ = sample()
    corners = np.float32([[150, 100], [650, 200], [700, 850], [60, 780]])
    _, matrix = rectify_card(image, corners)
    regions = extract_damage_regions(image, matrix)
    scaled = extract_damage_regions(image, -7 * matrix)
    for name, region in regions.items():
        assert region.crop.bounds == scaled[name].crop.bounds
        np.testing.assert_array_equal(region.analysis_mask, scaled[name].analysis_mask)
        assert (~region.roi_mask).any()
    region = regions['top_left']
    points = cv2.perspectiveTransform(
        np.float64([[[60, 6], [60, 17], [60, -2], [60, 50]]]),
        np.linalg.inv(matrix),
    )[0].round().astype(int)
    left, top, _, _ = region.crop.bounds
    masks = [region.analysis_mask, region.reference_mask,
             region.boundary_mask, region.analysis_mask]
    for i, ((x, y), mask) in enumerate(zip(points, masks, strict=True)):
        assert bool(mask[y-top, x-left]) == (i != 3)


def test_clipped_and_grayscale():
    image = np.full((880, 630, 3), 100, np.uint8)
    for region in extract_damage_regions(image, np.eye(3)).values():
        assert region.crop.clipped
        assert region.analysis_mask.any()
        assert np.all(region.crop.image == 100)


@pytest.mark.parametrize('kwargs', [{'radius': -1}, {'edge_band': 25},
                                    {'uncertainty': 13}, {'radius': float('nan')}])
def test_invalid_parameters(kwargs):
    image, matrix = sample()
    with pytest.raises(ValueError):
        extract_damage_regions(image, matrix, **kwargs)


def test_cli_optional_masks(tmp_path):
    import json

    image, _ = sample()
    source = tmp_path / 'card.png'
    Image.fromarray(image).save(source)
    args = [str(source), '--corners', '80', '60', '709', '60', '709', '939', '80', '939']
    normal, damage = tmp_path / 'normal', tmp_path / 'damage'
    assert main(args + ['--output', str(normal)]) == 0
    assert main(args + ['--output', str(damage), '--damage-regions']) == 0
    before = json.loads((normal / 'report.json').read_text())
    after = json.loads((damage / 'report.json').read_text())
    assert 'damage_regions' not in before
    regions = after.pop('damage_regions')
    assert before == after
    for name, entry in regions['regions'].items():
        for filename in entry['masks'].values():
            mask = np.array(Image.open(damage / filename))
            assert set(np.unique(mask)) <= {0, 255}
            assert mask.shape == np.array(Image.open(damage / f'{name}.png')).shape[:2]
