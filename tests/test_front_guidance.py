import json

import numpy as np
import pytest
from PIL import Image

from card_grader import cli, analysis
from card_grader.centering import measure_front_centering
from card_grader.edge_quality import assess_edge_quality
from card_grader.front_guidance import recover_front_outline
from card_grader.geometry import rectify_card


def sample_card(border=(210, 205, 200)):
    image = np.full((1000, 800, 3), 40, dtype=np.uint8)
    image[60:940, 80:710] = border
    image[85:905, 100:680] = (85, 100, 145)
    corners = np.array([[80, 60], [709, 60], [709, 939], [80, 939]], dtype=np.float32)
    return image, corners


def tilted(corners, side):
    result = corners.copy()
    edge = corners[(side + 1) % 4] - corners[side]
    inward = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
    result[side] += 8 * inward
    result[(side + 1) % 4] -= 3 * inward
    return result


def recover(image, corners):
    rectified, matrix = rectify_card(image, corners)
    quality = assess_edge_quality(image, matrix)
    return recover_front_outline(image, corners, rectified, matrix, quality)


@pytest.mark.parametrize('border', [(210, 205, 200), (225, 190, 45)])
@pytest.mark.parametrize('side', range(4))
def test_recovers_each_side_and_preserves_asymmetry(border, side):
    image, truth = sample_card(border)
    initial = tilted(truth, side)
    corners, rectified, _, quality, corrections = recover(image, initial)
    assert corrections == [{'side': ('top', 'right', 'bottom', 'left')[side], 'method': 'front_inner_guided'}]
    assert np.linalg.norm(corners - truth, axis=1).max() < 2
    assert quality['status'] == 'supported'
    result = measure_front_centering(rectified)
    np.testing.assert_allclose(result['horizontal'], [40, 60], atol=2)
    np.testing.assert_allclose(result['vertical'], [41.67, 58.33], atol=2)


def test_correct_outline_is_unchanged():
    image, corners = sample_card()
    result = recover(image, corners)
    np.testing.assert_array_equal(result[0], corners)
    assert result[-1] == []


def test_missing_physical_edge_is_not_invented():
    image, corners = sample_card()
    image[:] = (210, 205, 200)
    image[85:905, 100:680] = (85, 100, 145)
    result = recover(image, corners)
    np.testing.assert_array_equal(result[0], corners)
    assert result[-1] == []


@pytest.mark.parametrize('manual,disabled', [(True, False), (False, True), (False, False)])
def test_cli_recovery_switch(tmp_path, monkeypatch, manual, disabled):
    image, corners = sample_card()
    initial = tilted(corners, 3)
    monkeypatch.setattr(analysis, "detect_card_corners", lambda *args, **kwargs: initial)
    source = tmp_path / 'card.png'
    Image.fromarray(image).save(source)
    output = tmp_path / 'output'
    args = [str(source), '--output', str(output), '--side', 'front']
    if manual:
        args += ['--corners', *map(str, initial.ravel())]
    if disabled:
        args += ['--no-inner-guide']
    assert cli.main(args) == 0
    report = json.loads((output / 'report.json').read_text())
    assert bool(report['geometry_corrections']) == (not manual and not disabled)
