import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from card_grader.cli import main
from card_grader.damage_regions import extract_damage_regions
from card_grader.whitening import detect_corner_whitening
from test_whitening import sample_card


COLORS = {"yellow": (210, 165, 30), "silver": (155, 155, 155)}


def front_card(layout, background=230, color=None):
    image, matrix = sample_card(background)
    blue = np.all(image == (42, 63, 115), axis=2)
    image[blue] = COLORS[layout] if color is None else color
    # Colored artwork is evidence that the full card is not monochrome.
    image[92:908, 112:678] = (120, 45, 70)
    return image, matrix


@pytest.mark.parametrize("layout", COLORS)
@pytest.mark.parametrize("background", [0, 230])
def test_clean_front(layout, background):
    image, matrix = front_card(layout, background)
    for region in extract_damage_regions(image, matrix).values():
        result = detect_corner_whitening(region, layout=layout)
        assert result.metrics["status"] == "measured"
        assert result.metrics["candidate_pixels"] == 0
        assert not result.mask.any()
        if layout == "silver":
            assert result.metrics["provisional"] is True


@pytest.mark.parametrize("layout", COLORS)
@pytest.mark.parametrize("name", ["top_left", "top_right", "bottom_left", "bottom_right"])
def test_front_defect(layout, name):
    image, matrix = front_card(layout)
    region = extract_damage_regions(image, matrix)[name]
    rgb = region.crop.image.copy()
    eligible = region.analysis_mask & ~region.boundary_mask
    y, x = np.argwhere(eligible)[len(np.argwhere(eligible)) // 2]
    expected = np.zeros(eligible.shape, dtype=bool)
    expected[y-2:y+3, x-2:x+3] = True
    expected &= eligible
    rgb[expected] = (245, 245, 245)
    result = detect_corner_whitening(
        replace(region, crop=replace(region.crop, image=rgb)), layout=layout
    )
    np.testing.assert_array_equal(result.mask, expected)
    assert result.metrics["candidate_pixels"] == int(expected.sum())
    assert result.metrics["component_count"] == 1
    if layout == "silver":
        assert result.metrics["min_saturation_drop"] is None
        assert result.metrics["provisional"] is True


def test_bright_silver_has_no_lightness_headroom():
    image, matrix = front_card("silver", color=(245, 245, 245))
    region = extract_damage_regions(image, matrix)["top_left"]
    result = detect_corner_whitening(region, layout="silver")
    assert result.metrics["status"] == "unavailable"
    assert result.metrics["reason"] == "insufficient_lightness_headroom"
    assert result.metrics["whitening_ratio"] is None


def test_wrong_reference():
    image, matrix = front_card("silver")
    region = extract_damage_regions(image, matrix)["top_left"]
    result = detect_corner_whitening(region, layout="yellow")
    assert result.metrics["reason"] == "insufficient_yellow_reference"
    assert result.metrics["candidate_pixels"] is None


def run_cli(tmp_path, image):
    source = tmp_path / "card.png"
    Image.fromarray(image).save(source)
    out = tmp_path / "output"
    assert main([
        str(source), "--output", str(out), "--side", "front", "--whitening",
        "--corners", "80", "60", "709", "60", "709", "939", "80", "939",
    ]) == 0
    return json.loads((out / "report.json").read_text())["whitening"], out


@pytest.mark.parametrize("layout", COLORS)
def test_cli_front_profile(tmp_path, layout):
    image, _ = front_card(layout)
    image[60:65, 140:147] = 245
    report, out = run_cli(tmp_path, image)
    assert report["method"] == f"{layout}_front_whitening_v2"
    assert report["status"] == "measured"
    assert report["calibrated"] is False
    top = report["regions"]["top_left"]
    assert top["candidate_pixels"] == 35
    assert (out / top["mask"]).is_file()
    assert (out / top["preview"]).is_file()
    assert "candidates_near_nominal_boundary" in top["review_reasons"]
    if layout == "silver":
        assert all(r["provisional"] for r in report["regions"].values())
        assert "silver_reflection_ambiguity" in top["review_reasons"]


def test_cli_monochrome_not_silver(tmp_path):
    image, _ = front_card("silver")
    image[:] = image[..., :1]
    report, out = run_cli(tmp_path, image)
    assert report["status"] == "unavailable"
    assert report["reason"] == "monochrome_card_image"
    assert report["regions"] == {}
    assert not (out / "whitening").exists()
    

def test_slab_foil_filter_preserves_neutral_and_large_chips():
    image, matrix = front_card("silver", background=20, color=(125, 125, 125))
    region = extract_damage_regions(image, matrix)["top_left"]
    rgb = region.crop.image.copy()
    y, x = np.indices(region.card_mask.shape)
    rgb[(x % 10 < 2) & (y % 10 < 2) & region.reference_mask] = 170
    rgb[19:22, 50:53] = (195, 212, 220)
    rgb[19:22, 80:83] = 195
    rgb[19:23, 100:107] = (195, 212, 220)
    region = replace(region, crop=replace(region.crop, image=rgb))
    result = detect_corner_whitening(region, layout="silver", version="v2", slab=True)
    raw = detect_corner_whitening(region, layout="silver", version="v2")
    assert raw.mask[19:22, 50:53].all()
    assert not result.mask[19:22, 50:53].any()
    assert result.mask[19:22, 80:83].all()
    assert result.mask[19:23, 100:107].all()
    assert result.metrics["slab_artifact_excluded_pixels"] >= 9
    rgb[region.reference_mask] = 125
    isolated = detect_corner_whitening(region, layout="silver", version="v2", slab=True)
    assert isolated.mask[19:22, 50:53].all()
