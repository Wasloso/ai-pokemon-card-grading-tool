import json

import cv2
import numpy as np
import pytest
from PIL import Image

from card_grader.centering import measure_front_centering
from card_grader.cli import main


def weak_front(delta=12, sigma=4):
    image = np.full((880, 630, 3), 200, dtype=np.uint8)
    image[25:845, 20:600] = 200 - delta
    return cv2.GaussianBlur(image, (0, 0), sigma)


@pytest.mark.parametrize("delta,sigma", [(10, 3), (12, 4), (14, 5)])
def test_weak_blurred_front(delta, sigma):
    image = weak_front(delta, sigma)
    assert measure_front_centering(image, recover_weak=False)["status"] == "unavailable"
    result = measure_front_centering(image)
    assert result["status"] == "measured"
    assert result["provisional"] is True
    np.testing.assert_allclose(result["horizontal"], [40, 60], atol=2)
    np.testing.assert_allclose(result["vertical"], [41.67, 58.33], atol=2)
    assert all(side["measurement_source"] == "weak_edge_recovery"
               for side in result["sides"].values())


def test_competing_weak_edges_are_not_guessed():
    image = np.full((880, 630, 3), 200, dtype=np.uint8)
    image[18:-18, 18:-18] = 190
    image[32:-32, 32:-32] = 180
    image = cv2.GaussianBlur(image, (0, 0), 3)
    result = measure_front_centering(image)
    assert result["status"] == "unavailable"
    assert result["horizontal"] is None
    assert result["vertical"] is None


def test_no_false_edge_from_noise():
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 4, (880, 630, 1))
    image = np.broadcast_to(np.clip(200 + noise, 0, 255), (880, 630, 3)).astype(np.uint8)
    assert measure_front_centering(image)["status"] == "unavailable"


def test_local_transition_does_not_create_other_edges():
    image = np.full((880, 630, 3), 200, dtype=np.uint8)
    image[25:100, 20:600] = 185
    result = measure_front_centering(cv2.GaussianBlur(image, (0, 0), 3))
    assert result["status"] == "unavailable"
    for key in ("left", "right", "bottom"):
        assert result["sides"][key]["status"] == "unavailable"


def test_strong_edges_unchanged():
    image = np.full((880, 630, 3), 200, dtype=np.uint8)
    image[25:845, 20:600] = (85, 100, 145)
    old = measure_front_centering(image, recover_weak=False)
    new = measure_front_centering(image)
    assert new["status"] == "measured"
    assert new["sides"] == old["sides"]
    assert new["horizontal"] == old["horizontal"]
    assert new["vertical"] == old["vertical"]
    assert "provisional" not in new


def test_cli_preserves_weak_measurement_warning(tmp_path):
    image = np.full((1000, 800, 3), 25, dtype=np.uint8)
    image[60:940, 80:710] = weak_front()
    source = tmp_path / "card.png"
    output = tmp_path / "result"
    Image.fromarray(image).save(source)
    assert main([str(source), "--output", str(output), "--side", "front",
                 "--corners", "80", "60", "709", "60", "709", "939", "80", "939"]) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["edge_quality"]["status"] == "supported"
    assert report["centering"]["status"] == "measured"
    assert report["centering"]["provisional"] is True
    assert report["centering"]["sides"]["top"]["measurement_source"] == "weak_edge_recovery"
