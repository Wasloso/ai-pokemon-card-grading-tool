
import json

import cv2
import numpy as np
from PIL import Image

from card_grader.cli import main
from card_grader.edge_quality import assess_edge_quality
from card_grader.geometry import rectify_card


def sample_card():
    image = np.full(
        (1000, 800, 3), 50, dtype=np.uint8
    )

    corners = np.array(
        [
            [80, 60],
            [709, 60],
            [709, 939],
            [80, 939],
        ],
        dtype=np.float32,
    )

    cv2.fillConvexPoly(
        image,
        corners.astype(np.int32),
        (200, 200, 200),
    )

    return image, corners


def assess(image, corners):
    _, matrix = rectify_card(image, corners)

    return assess_edge_quality(image, matrix)


def test_sharp_outline_supported():
    image, corners = sample_card()

    result = assess(image, corners)

    assert result["status"] == "supported"

    assert all(
        side["coverage"] >= 0.9
        for side in result["sides"].values()
    )


def test_inset_left_edge_flagged():
    image, corners = sample_card()

    corners[[0, 3], 0] += 6

    result = assess(image, corners)
    left = result["sides"]["left"]

    assert result["status"] == "needs_review"
    assert "edge_offset" in left["reasons"]
    assert left["median_offset_px"] < -3


def test_blank_image_needs_review():
    image, corners = sample_card()

    result = assess(
        np.zeros_like(image), corners
    )

    assert result["status"] == "needs_review"

    for side in result["sides"].values():
        assert side["coverage"] == 0
        assert side["median_offset_px"] is None


def test_blurred_edge_flagged():
    image, corners = sample_card()

    image = cv2.GaussianBlur(
        image, (0, 0), 5
    )

    result = assess(image, corners)

    assert (
        "broad_transition"
        in result["sides"]["left"]["reasons"]
    )


def test_cli_includes_quality_report(tmp_path):
    image, corners = sample_card()

    source = tmp_path / "card.png"
    output = tmp_path / "result"

    Image.fromarray(image).save(source)

    assert main([
        str(source),
        "--output",
        str(output),
        "--corners",
        *[str(x) for x in corners.ravel()],
    ]) == 0

    report = json.loads(
        (output / "report.json").read_text()
    )

    assert report["geometry_status"] == "supported"
    assert report["geometry_status"] == report["edge_quality"]["status"]
