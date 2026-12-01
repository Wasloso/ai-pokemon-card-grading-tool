import json

import numpy as np
import pytest
from PIL import Image

from card_grader.card_layout import classify_layout
from card_grader.centering import measure_front_centering
from card_grader.cli import main


def sample_card(border):
    image = np.full((880, 630, 3), border, dtype=np.uint8)
    image[25:845, 20:600] = (85, 100, 145)
    return image


@pytest.mark.parametrize(
    "colour,side,expected",
    [((30, 65, 155), "back", "blue"),
     ((225, 190, 45), "front", "yellow"),
     ((210, 205, 200), "front", "silver"),
     ((230, 190, 155), "front", "silver")],
)
def test_standard_layouts(colour, side, expected):
    result = classify_layout(sample_card(colour), side)
    assert result["status"] == "candidate"
    assert result["candidate"] == expected
    assert result["evidence"][expected]["matching_sides"] == 4


@pytest.mark.parametrize("colour,side", [((25, 30, 40), "front"),
    ((30, 65, 155), "front"), ((225, 190, 45), "back")])
def test_unrecognized(colour, side):
    result = classify_layout(sample_card(colour), side)
    assert result["status"] == "unrecognized"
    assert result["candidate"] is None


def test_front_allows_one_reflective_side():
    image = sample_card((210, 205, 200))
    image[:15] = (20, 20, 20)
    result = classify_layout(image, "front")
    assert result["candidate"] == "silver"
    assert result["evidence"]["silver"]["matching_sides"] == 3


def test_mixed_front_is_unrecognized():
    image = sample_card((210, 205, 200))
    image[:15] = (225, 190, 45)
    image[-15:] = (225, 190, 45)
    result = classify_layout(image, "front")
    assert result["candidate"] is None
    assert result["evidence"]["silver"]["matching_sides"] == 2
    assert result["evidence"]["yellow"]["matching_sides"] == 2


def test_colour_candidate_does_not_guarantee_centering():
    image = np.full((880, 630, 3), 180, dtype=np.uint8)
    assert classify_layout(image, "front")["candidate"] == "silver"
    assert measure_front_centering(image)["status"] == "unavailable"


def test_missing_side_is_not_inferred():
    result = classify_layout(sample_card((30, 65, 155)), None)
    assert result["status"] == "not_requested"
    assert result["candidate"] is None
    assert result["evidence"] == {}


@pytest.mark.parametrize("side,colour,expected", [
    ("front", (210, 205, 200), "silver"),
    ("back", (30, 65, 155), "blue"),
    ("front", (25, 30, 40), None),
])
def test_cli_layout_report(tmp_path, side, colour, expected):
    image = np.full((1000, 800, 3), 10, dtype=np.uint8)
    image[60:940, 80:710] = sample_card(colour)
    source = tmp_path / "card.png"
    output = tmp_path / "result"
    Image.fromarray(image).save(source)
    assert main([str(source), "--output", str(output), "--side", side,
                 "--corners", "80", "60", "709", "60", "709", "939", "80", "939"]) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["layout_assessment"]["candidate"] == expected
    if expected is None:
        assert report["centering"]["status"] == "unsupported_layout"
    else:
        assert report["centering"]["status"] == "measured"
