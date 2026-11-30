import json

import cv2
import numpy as np
import pytest
from PIL import Image

from card_grader.centering import measure_centering, draw_centering
from card_grader.cli import main
from card_grader.geometry import rectify_card


def sample_back():
    image = np.full((880, 630, 3), (30, 65, 155), dtype=np.uint8)
    image[25:845, 20:600] = (220, 220, 210)
    return image


@pytest.mark.parametrize("sigma", [0, 2])
def test_asymmetric_centering(sigma):
    image = sample_back()
    if sigma:
        image = cv2.GaussianBlur(image, (0, 0), sigma)
    result = measure_centering(image)
    assert result["status"] == "measured"
    np.testing.assert_allclose(result["horizontal"], [40, 60], atol=1.5)
    np.testing.assert_allclose(result["vertical"], [41.67, 58.33], atol=1.5)


def test_unsupported_image():
    result = measure_centering(np.full((880, 630, 3), 150, dtype=np.uint8))
    assert result["status"] == "unavailable"
    assert result["horizontal"] is None
    assert result["vertical"] is None


def test_uniform_blue_has_no_inner_edge():
    image = np.full((880, 630, 3), (30, 65, 155), dtype=np.uint8)
    assert measure_centering(image)["status"] == "unavailable"


def test_centering_after_perspective_correction():
    image = sample_back()
    source = np.array([[0, 0], [629, 0], [629, 879], [0, 879]], np.float32)
    target = np.array([[200, 150], [810, 220], [870, 980], [120, 1080]], np.float32)
    matrix = cv2.getPerspectiveTransform(source, target)
    photo = cv2.warpPerspective(image, matrix, (1000, 1200))
    rectified, _ = rectify_card(photo, target)
    result = measure_centering(rectified)
    assert result["status"] == "measured"
    np.testing.assert_allclose(result["horizontal"], [40, 60], atol=1.5)
    np.testing.assert_allclose(result["vertical"], [41.67, 58.33], atol=1.5)


def test_cli_back_and_front(tmp_path):
    source = tmp_path / "card.png"
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[60:940, 80:710] = sample_back()
    Image.fromarray(image).save(source)
    for side in ("back", "front"):
        output = tmp_path / side
        assert main([str(source), "--output", str(output), "--side", side,
                     "--corners", "80", "60", "709", "60", "709", "939", "80", "939"]) == 0
        report = json.loads((output / "report.json").read_text())
        if side == "back":
            assert report["centering"]["status"] == "measured"
            assert (output / "centering.png").exists()
        else:
            assert report["centering"]["status"] == "unsupported_layout"
            assert not (output / "centering.png").exists()


def test_balanced_centering():
    image = np.full((880, 630, 3), (30, 65, 155), dtype=np.uint8)
    image[30:850, 25:605] = (220, 220, 210)
    result = measure_centering(image)
    assert result["status"] == "measured"
    np.testing.assert_allclose(result["horizontal"], [50, 50], atol=1)
    np.testing.assert_allclose(result["vertical"], [50, 50], atol=1)


def test_partial_centering():
    image = np.full((880, 630, 3), (30, 65, 155), dtype=np.uint8)
    image[:, 20:600] = (220, 220, 210)
    result = measure_centering(image)
    assert result["status"] == "partial"
    np.testing.assert_allclose(result["horizontal"], [40, 60], atol=1.5)
    assert result["vertical"] is None


def test_cli_uncertain_outer_edge_is_provisional(tmp_path):
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[60:940, 80:710] = sample_back()
    source = tmp_path / "card.png"
    output = tmp_path / "result"
    Image.fromarray(image).save(source)
    assert main([str(source), "--output", str(output), "--side", "back",
                 "--corners", "86", "60", "709", "60", "709", "939", "86", "939"]) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["edge_quality"]["status"] == "needs_review"
    assert report["centering"]["status"] == "measured"
    assert report["centering"]["provisional"] is True

@pytest.mark.parametrize('sigma', [0, 1])
def test_dark_desaturated_back(sigma):
    image = np.full((880, 630, 3), (50, 49, 60), dtype=np.uint8)
    image[25:845, 20:600] = (64, 63, 76)
    if sigma:
        image = cv2.GaussianBlur(image, (0, 0), sigma)
    result = measure_centering(image)
    assert result['status'] == 'measured'
    np.testing.assert_allclose(result['horizontal'], [40, 60], atol=1.5)
    np.testing.assert_allclose(result['vertical'], [41.67, 58.33], atol=1.5)


def test_partial_reflection_on_border():
    image = np.full((880, 630, 3), (50, 49, 60), dtype=np.uint8)
    image[25:845, 20:600] = (64, 63, 76)
    image[160:480, :20] = (58, 56, 60)
    result = measure_centering(image)
    assert result['status'] == 'measured'
    np.testing.assert_allclose(result['horizontal'], [40, 60], atol=1.5)


def test_draw_outer_and_inner_lines():
    image = np.full((880, 630, 3), (30, 65, 155), dtype=np.uint8)
    image[25:845, 20:600] = (220, 220, 210)
    result = measure_centering(image)
    overlay = draw_centering(image, result)
    assert overlay[0, 10].tolist() == [255, 165, 0]
    margin = round(result['sides']['top']['margin_px'])
    assert overlay[margin, 315].tolist() == [0, 255, 0]
    assert image[0, 10].tolist() == [30, 65, 155]
