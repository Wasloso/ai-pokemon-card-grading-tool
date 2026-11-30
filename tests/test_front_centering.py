import json

import cv2
import numpy as np
import pytest
from PIL import Image

from card_grader.centering import measure_centering, measure_front_centering
from card_grader.cli import main


def sample_front(border=(210, 205, 200)):
    image = np.full((880, 630, 3), border, dtype=np.uint8)
    image[25:845, 20:600] = (85, 100, 145)
    return image


@pytest.mark.parametrize("border,layout", [((225, 190, 45), "yellow"), ((210, 205, 200), "silver"), ((230, 190, 155), "silver")])
@pytest.mark.parametrize("sigma", [0, 2])
def test_front_asymmetry(border, layout, sigma):
    image = sample_front(border)
    if sigma:
        image = cv2.GaussianBlur(image, (0, 0), sigma)
    result = measure_front_centering(image)
    assert result["layout"] == layout
    assert result["status"] == "measured"
    np.testing.assert_allclose(result["horizontal"], [40, 60], atol=2)
    np.testing.assert_allclose(result["vertical"], [41.67, 58.33], atol=2)


def test_front_unsupported_blue():
    image = sample_front((30, 65, 155))
    assert measure_front_centering(image)["status"] == "unsupported_layout"
    assert measure_centering(image)["status"] == "measured"


def test_dark_full_art_like_layout():
    image = sample_front((25, 30, 40))
    assert measure_front_centering(image)["status"] == "unsupported_layout"


def test_uniform_silver_has_no_edge():
    image = np.full((880, 630, 3), 180, dtype=np.uint8)
    assert measure_front_centering(image)["status"] == "unavailable"


def test_partial_front():
    image = sample_front()
    image[:60] = (210, 205, 200)
    result = measure_front_centering(image)
    assert result["status"] == "partial"
    assert result["vertical"] is None
    assert result["horizontal"] is not None


def test_cli_front_outputs(tmp_path):
    image = np.full((1000, 800, 3), 30, dtype=np.uint8)
    image[60:940, 80:710] = sample_front()
    source = tmp_path / "card.png"
    output = tmp_path / "result"
    Image.fromarray(image).save(source)
    assert main([str(source), "--output", str(output), "--side", "front", "--corners", "80", "60", "709", "60", "709", "939", "80", "939"]) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["centering"]["layout"] == "silver"
    assert report["centering"]["status"] == "measured"
    assert report["centering"]["provisional"] is False
    assert (output / "centering.png").exists()
    assert Image.open(output / "centering_preview.png").size == (678, 928)
    assert report["geometry_corrections"] == []
