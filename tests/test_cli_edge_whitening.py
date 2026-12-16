import json

import numpy as np
import pytest
from PIL import Image

from card_grader import cli

CORNERS = ["80", "60", "709", "60", "709", "939", "80", "939"]


def make_card(border=(40, 65, 110)):
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[60:940, 80:710] = border
    image[92:908, 112:678] = (170, 120, 100)
    return image


def run(tmp_path, image, *flags, side="back", name="out", corners=CORNERS):
    source = tmp_path / "card.png"
    output = tmp_path / name
    Image.fromarray(image).save(source)
    args = [str(source), "--output", str(output), "--corners", *corners, *flags]
    if side is not None:
        args += ["--side", side]
    assert cli.main(args) == 0
    return json.loads((output / "report.json").read_text()), output


@pytest.mark.parametrize("side,border,layout", [
    ("back", (40, 65, 110), "blue"),
    ("front", (210, 165, 30), "yellow"),
    ("front", (155, 155, 155), "silver"),
])
def test_edge_whitening_cli(tmp_path, side, border, layout):
    image = make_card(border)
    image[62:65, 230:234] = 245
    report, out = run(tmp_path, image, "--edge-whitening", side=side)
    result = report["edge_whitening"]
    assert result["reference_layout"] == layout
    assert result["status"] == "measured"
    assert result["coverage"] == 1
    assert result["geometry_status"] == report["edge_quality"]["status"]
    assert result["measured_segments"] == 30
    assert result["candidate_pixels"] == 12
    assert result["provisional"] is True
    assert "whitening" not in report
    assert set(result["regions"]) == {"top", "right", "bottom", "left"}
    for name, entry in result["regions"].items():
        crop = np.array(Image.open(out / entry["file"]))
        mask = np.array(Image.open(out / entry["mask"]))
        preview = np.array(Image.open(out / entry["preview"]))
        assert set(np.unique(mask)) <= {0, 255}
        assert np.count_nonzero(mask) == entry["candidate_pixels"]
        assert entry["candidate_pixels"] == (12 if name == "top" else 0)
        x1, y1, x2, y2 = entry["bounds"]
        np.testing.assert_array_equal(crop, image[y1:y2, x1:x2])
        np.testing.assert_array_equal(preview[mask == 0], crop[mask == 0])


def test_combined_preserves_existing_report_and_files(tmp_path):
    image = make_card()
    image[62:65, 230:234] = 245
    baseline, base = run(tmp_path, image, "--whitening", "--damage-regions", name="baseline")
    actual, out = run(tmp_path, image, "--whitening", "--damage-regions", "--edge-whitening")
    assert "edge_whitening" not in baseline
    assert not (base / "edge_whitening").exists()
    actual.pop("edge_whitening")
    # The new edge summary is the only additional severity information.
    actual["damage_severity"].pop("edges")
    baseline["damage_severity"].pop("edges")
    assert actual == baseline
    for p in base.rglob("*.png"):
        assert p.read_bytes() == (out / p.relative_to(base)).read_bytes()


def test_partial_coverage(tmp_path):
    image = make_card()
    image[73:81, 181:252] = 130
    image[62:64, 280:284] = 240
    report, out = run(tmp_path, image, "--edge-whitening")
    result = report["edge_whitening"]
    assert result["status"] == "partial"
    assert 0 < result["coverage"] < 1
    assert result["candidate_pixels"] == 8
    assert result["whitening_ratio"] == 8 / result["evaluated_pixels"]
    top = result["regions"]["top"]
    assert top["status"] == "partial"
    assert top["segments"][0]["candidate_pixels"] is None
    assert (out / top["mask"]).exists()


def test_unavailable_edge_does_not_export_empty_mask(tmp_path):
    image = make_card()
    image[73:81, 181:609] = 130
    report, out = run(tmp_path, image, "--edge-whitening")
    result = report["edge_whitening"]
    top = result["regions"]["top"]
    assert top["status"] == "unavailable"
    assert top["candidate_pixels"] is None
    assert "mask" not in top and "preview" not in top
    assert (out / top["file"]).exists()
    assert result["status"] == "partial"


@pytest.mark.parametrize("side,border", [(None, (40, 65, 110)), ("back", (130, 130, 130))])
def test_unsupported_layout(tmp_path, side, border):
    report, out = run(tmp_path, make_card(border), "--edge-whitening", side=side)
    result = report["edge_whitening"]
    assert result["status"] == "unsupported_layout"
    assert result["regions"] == {}
    assert not (out / "edge_whitening").exists()


def test_monochrome_silver(tmp_path):
    image = make_card((155, 155, 155))
    image[:] = image[..., :1]
    report, out = run(tmp_path, image, "--edge-whitening", side="front")
    result = report["edge_whitening"]
    assert result["status"] == "unavailable"
    assert result["reason"] == "monochrome_card_image"
    assert not (out / "edge_whitening").exists()


def test_geometry_review_propagated(tmp_path):
    corners = ["86", "60", "709", "60", "709", "939", "86", "939"]
    report, _ = run(tmp_path, make_card(), "--edge-whitening", corners=corners)
    result = report["edge_whitening"]
    assert report["geometry_status"] == result["geometry_status"] == "needs_review"
    assert all("outer_geometry_needs_review" in r["review_reasons"] for r in result["regions"].values())
