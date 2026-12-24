import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
from PIL import Image

from card_grader.edge_regions import EDGE_NAMES, extract_edge_regions
from card_grader.edge_whitening import detect_edge_whitening


MATRIX = np.array([[1.0, 0, -80], [0, 1.0, -60], [0, 0, 1.0]])


def sample(color=(40, 65, 110)):
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[60:940, 80:710] = color
    return image


def evaluate(image, name="top", **kwargs):
    region = extract_edge_regions(image, MATRIX)[name]
    result = detect_edge_whitening(region, MATRIX, name, geometry_status="supported", **kwargs)
    assert not (result.mask & ~region.analysis_mask).any()
    return result


@pytest.mark.parametrize("name", EDGE_NAMES)
def test_clean_edge(name):
    result = evaluate(sample(), name)
    assert result.metrics["status"] == "measured"
    assert result.metrics["coverage"] == 1
    assert result.metrics["candidate_pixels"] == 0
    assert not result.mask.any()
    assert result.metrics["segment_count"] == (6 if name in ("top", "bottom") else 9)


def test_local_reference_handles_uneven_lighting():
    image = sample()
    image[60:940, 80:395] = (25, 45, 80)
    image[60:940, 395:710] = (90, 125, 180)
    image[62:65, 230:234] = (235, 235, 235)
    image[63:66, 540:544] = (235, 235, 235)
    result = evaluate(image)
    assert result.metrics["status"] == "measured"
    assert result.metrics["candidate_pixels"] == 24
    trace = {}
    replay = evaluate(image, version="v2", trace=trace)
    baseline = evaluate(image, version="v2")
    np.testing.assert_array_equal(replay.mask, baseline.mask)
    assert replay.metrics == baseline.metrics
    assert trace["raw"].sum() == 24
    assert trace["delta_l"][trace["raw"]].max() > trace["delta_l"][trace["raw"]].min()
    assert result.metrics["component_count"] == 2
    assert result.metrics["segments"][0]["reference_lightness"] < result.metrics["segments"][-1]["reference_lightness"]


def test_component_crossing_segment_boundary_and_single_pixel_noise():
    image = sample()
    # First segment ends at s=171.5; two adjacent pixels straddle the split.
    image[62, 80+171:80+173] = 240
    image[65, 80+210] = 240
    result = evaluate(image)
    assert result.metrics["candidate_pixels"] == 2
    assert result.metrics["component_count"] == 1
    assert sum(s["candidate_pixels"] for s in result.metrics["segments"]) == 2
    assert [s["candidate_pixels"] for s in result.metrics["segments"][:2]] == [1, 1]


def test_partial_coverage_does_not_count_missing_as_clean():
    image = sample()
    image[73:81, 181:252] = (130, 130, 130)
    image[62:64, 280:284] = 240
    result = evaluate(image)
    m = result.metrics
    assert m["status"] == "partial"
    assert 0 < m["coverage"] < 1
    assert m["segments"][0]["candidate_pixels"] is None
    assert m["candidate_pixels"] == 8
    assert m["whitening_ratio"] == 8 / m["evaluated_pixels"]


def test_unavailable_reference():
    result = evaluate(sample((150, 150, 150)))
    assert result.metrics["status"] == "unavailable"
    assert result.metrics["candidate_pixels"] is None
    assert result.metrics["whitening_ratio"] is None
    assert not result.mask.any()


@pytest.mark.parametrize("layout,color", [("yellow", (220, 165, 20)), ("silver", (140, 140, 140))])
def test_front_profiles(layout, color):
    image = sample(color)
    image[62:65, 230:234] = 245
    result = evaluate(image, layout=layout)
    assert result.metrics["status"] == "measured"
    assert result.metrics["candidate_pixels"] == 12
    assert result.metrics["provisional"]
    if layout == "silver":
        assert "silver_reflection_ambiguity" in result.metrics["review_reasons"]


def test_perspective_and_no_candidates_outside_masks():
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    corners = np.float32([[150, 100], [650, 200], [700, 850], [60, 780]])
    matrix = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [629, 0], [629, 879], [0, 879]]))
    cv2.fillConvexPoly(image, corners.astype(np.int32), (40, 65, 110))
    # Paint only native pixels strictly inside a chosen analysis band.
    region = extract_edge_regions(image, matrix)["top"]
    yy, xx = np.nonzero(region.analysis_mask & ~region.boundary_mask)
    mid = len(yy) // 2
    x, y = xx[mid], yy[mid]
    left, top, _, _ = region.crop.bounds
    image[top+y-1:top+y+2, left+x-1:left+x+2] = 245
    region = extract_edge_regions(image, matrix)["top"]
    result = detect_edge_whitening(region, matrix, "top")
    assert result.metrics["status"] == "measured"
    assert result.metrics["candidate_pixels"] > 0
    assert not (result.mask & ~region.analysis_mask).any()


@pytest.mark.parametrize("length", [0, float("nan")])
def test_invalid_segment_length(length):
    with pytest.raises(ValueError):
        evaluate(sample(), segment_length=length)


def test_diagnostic_script(tmp_path):
    image_path = tmp_path / "card.png"
    report_path = tmp_path / "report.json"
    output = tmp_path / "result"
    image = sample()
    image[62:65, 230:234] = 240
    Image.fromarray(image).save(image_path)
    report_path.write_text(json.dumps({
        "homography": MATRIX.tolist(), "card_side": "back",
        "layout_assessment": {"candidate": "blue"},
        "edge_quality": {"status": "supported"},
    }))
    script = Path(__file__).resolve().parents[1] / "scripts" / "inspect_edge_whitening.py"
    subprocess.run([sys.executable, str(script), str(image_path), str(report_path),
                    "--output", str(output)], check=True)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "measured"
    assert summary["regions"]["top"]["candidate_pixels"] == 12
    assert len(list(output.glob("*.png"))) == 12


@pytest.mark.parametrize("slab", [False, True])
def test_v2_exterior_streak_and_independent_chip(slab):
    image = sample()
    image[:60] = 220
    image[60:62, 260:310] = 220
    image[66, 350:352] = 235
    result = evaluate(image, version="v2", slab=slab)
    assert result.metrics["reflection_excluded_pixels"] > 0
    assert result.metrics["candidate_pixels"] == 2
    assert sum(s["candidate_pixels"] for s in result.metrics["segments"]) == 2


@pytest.mark.parametrize("layout,color", [
    ("blue", (84, 84, 92)), ("yellow", (200, 195, 160)), ("silver", (220, 220, 220)),
])
def test_slab_reference_keeps_visible_white_defect(layout, color):
    image = sample(color)
    image[63:66, 240:245] = 255
    assert evaluate(image, layout=layout).metrics["status"] == "unavailable"
    result = evaluate(image, layout=layout, slab=True)
    assert result.metrics["status"] == "measured"
    assert result.metrics["candidate_pixels"] == 15
    assert any(reason.startswith("slab_") for reason in result.metrics["review_reasons"])


@pytest.mark.parametrize("layout,color", [
    ("blue", (110, 110, 110)), ("yellow", (255, 255, 0)), ("silver", (250, 250, 250)),
])
def test_slab_rejects_missing_colour_or_clipped_reference(layout, color):
    result = evaluate(sample(color), layout=layout, slab=True)
    assert result.metrics["status"] == "unavailable"
    assert not result.evaluated_mask.any()


def test_slab_yellow_shadow_needs_bright_desaturated_candidate():
    image = sample((220, 187, 55))
    image[60:940:2, 80:710] = (135, 115, 34)
    image[63:66, 240:245] = 255
    assert evaluate(image, layout="yellow").metrics["status"] == "unavailable"
    result = evaluate(image, layout="yellow", slab=True)
    assert result.metrics["status"] == "measured"
    assert "slab_variable_lighting" in result.metrics["review_reasons"]
    assert result.metrics["candidate_pixels"] == 15


def test_slab_v2_removes_continuous_rim_but_preserves_local_chip():
    image = sample()
    image[60:62, 80:710] = (135, 145, 165)
    image[60:62, 300:304] = 245
    regular = evaluate(image, version="v2")
    legacy = evaluate(image, version="v1", slab=True)
    result = evaluate(image, version="v2", slab=True)
    assert legacy.mask.sum() > 400 and regular.mask.sum() > 400
    assert result.mask.sum() == 8
    assert result.metrics["slab_artifact_excluded_pixels"] > 400
    assert "possible_slab_artifacts_excluded" in result.metrics["review_reasons"]
    assert sum(s["candidate_pixels"] for s in result.metrics["segments"]) == 8
    np.testing.assert_array_equal(result.evaluated_mask, regular.evaluated_mask)


def test_slab_v2_preserves_broad_interior_wear():
    image = sample()
    image[66:70, 260:350] = 235
    result = evaluate(image, version="v2", slab=True)
    assert result.mask.sum() == 360
    assert result.metrics["slab_artifact_excluded_pixels"] == 0


def test_silver_slab_glare_crosses_outline_and_segment_seam():
    image = sample((140, 140, 140))
    image[54:69, 225:310] = 245
    image[67:70, 430:434] = 250
    result = evaluate(image, layout="silver", version="v2", slab=True)
    raw = evaluate(image, layout="silver", version="v2")
    assert result.metrics["status"] == "measured"
    assert result.metrics["slab_artifact_excluded_pixels"] > 100
    assert raw.mask.sum() > 100
    assert result.mask.sum() == 12
    assert sum(s["candidate_pixels"] for s in result.metrics["segments"]) == 12
    np.testing.assert_array_equal(result.evaluated_mask, raw.evaluated_mask)


@pytest.mark.parametrize("background", [20, 240])
def test_silver_slab_keeps_wear_without_localized_spill(background):
    image = sample((140, 140, 140))
    image[:60] = background
    image[60:69, 225:310] = 245
    result = evaluate(image, layout="silver", version="v2", slab=True)
    assert result.mask.sum() >= 85 * 4


def test_silver_slab_gradient_requires_unclipped_reference():
    image = sample((80, 80, 80))
    image[:, ::2] = 155
    result = evaluate(image, layout="silver", slab=True)
    assert result.metrics["status"] == "measured"
    assert "slab_variable_lighting" in result.metrics["review_reasons"]
    assert not result.mask.any()
    assert evaluate(image, layout="silver").metrics["status"] != "measured"
    image[:, ::2] = 255
    assert evaluate(image, layout="silver", slab=True).metrics["status"] != "measured"


def test_slab_yellow_repeating_tinted_rim_keeps_isolated_chip():
    image = sample((205, 165, 35))
    for x in (280, 290, 300, 310, 320, 520):
        image[61:62, x:x+2] = (232, 231, 175)
    image[61:62, 330:332] = 245
    result = evaluate(image, layout="yellow", version="v2", slab=True)
    raw = evaluate(image, layout="yellow", version="v2")
    assert raw.mask.sum() == 14
    assert result.mask.sum() == 4
    assert result.metrics["slab_artifact_excluded_pixels"] == 10
    assert sum(s["candidate_pixels"] for s in result.metrics["segments"]) == 4


def test_slab_yellow_local_peak_requires_multiple_pixels_and_rim_contrast():
    image = sample((205, 165, 35))
    image[61, 240:244] = (231, 210, 145)
    image[61, 280] = (231, 210, 145)
    image[61, 340:390] = (231, 210, 145)
    result = evaluate(image, layout="yellow", version="v2", slab=True)
    raw = evaluate(image, layout="yellow", version="v2")
    assert result.mask.sum() == 4
    assert result.metrics["micro_candidate_pixels"] == 4
    assert raw.mask.sum() == 54
    assert sum(s["candidate_pixels"] for s in result.metrics["segments"]) == 4
