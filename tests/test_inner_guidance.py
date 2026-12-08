import json
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import Image

from card_grader import analysis, cli, inner_guidance
from card_grader.centering import measure_centering
from card_grader.edge_quality import assess_edge_quality
from card_grader.geometry import rectify_card


def sample_photo():
    image = np.full((1000, 800, 3), (190, 175, 145), dtype=np.uint8)
    image[60:940, 80:710] = (38, 48, 95)
    image[83:905, 100:680] = (120, 145, 185)
    expected = np.array(
        [[80, 60], [709, 60], [709, 939], [80, 939]], dtype=np.float32
    )
    return image, expected


def recover(image, points, *, guide=True):
    rectified, matrix = rectify_card(image, points)
    quality = assess_edge_quality(image, matrix)
    return inner_guidance.recover_back_outline(
        image, points, rectified, matrix, quality, use_inner_guide=guide
    )


@pytest.mark.parametrize("side", range(4))
def test_guided_recovery_preserves_other_edges(side):
    image, expected = sample_photo()
    coarse = expected.copy()
    a, b = expected[side], expected[(side + 1) % 4]
    edge = b - a
    inward = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
    coarse[side] += 7 * inward
    coarse[(side + 1) % 4] -= 2 * inward
    with patch.object(inner_guidance, "refine_back_edge", wraps=inner_guidance.refine_back_edge) as fallback:
        corrected, rectified, _, quality, corrections = recover(image, coarse)
        fallback.assert_not_called()
    assert corrections == [{"side": inner_guidance.SIDE_NAMES[side], "method": "inner_guided"}]
    assert quality["status"] == "supported"
    np.testing.assert_allclose(corrected, expected, atol=2)
    np.testing.assert_array_equal(corrected[[(side + 2) % 4, (side + 3) % 4]], coarse[[(side + 2) % 4, (side + 3) % 4]])
    result = measure_centering(rectified)
    assert result["status"] == "measured"
    np.testing.assert_allclose(result["horizontal"], [40, 60], atol=2)
    np.testing.assert_allclose(result["vertical"], [23 / 58 * 100, 35 / 58 * 100], atol=2)


def test_guidance_under_perspective():
    image, expected = sample_photo()
    destination = np.array([[142, 175], [653, 85], [730, 826], [90, 895]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(expected, destination)
    warped = cv2.warpPerspective(image, transform, (900, 1050), borderValue=(190, 175, 145))
    coarse = expected.copy()
    coarse[0, 1] += 7
    coarse[1, 1] -= 2
    coarse = cv2.perspectiveTransform(coarse[None], transform)[0]
    corrected, rectified, _, quality, corrections = recover(warped, coarse)
    assert corrections == [{"side": "top", "method": "inner_guided"}]
    assert quality["status"] == "supported"
    np.testing.assert_allclose(corrected, destination, atol=2)
    result = measure_centering(rectified)
    np.testing.assert_allclose(result["horizontal"], [40, 60], atol=2)


def test_no_physical_evidence_rejects_printed_prior():
    image, expected = sample_photo()
    coarse = expected.copy()
    coarse[0, 1] += 7
    coarse[1, 1] -= 2
    rectified, matrix = rectify_card(image, coarse)
    inner = measure_centering(rectified)["sides"]["top"]
    assert inner["status"] == "measured"
    candidate = inner_guidance.refine_with_inner_edge(np.zeros_like(image), coarse, matrix, 0, inner)
    np.testing.assert_array_equal(candidate, coarse)


def test_supported_outline_skips_guidance_and_fallback():
    image, expected = sample_photo()
    with patch.object(inner_guidance, "measure_centering") as center, patch.object(inner_guidance, "refine_back_edge") as fallback:
        corrected, _, _, quality, corrections = recover(image, expected)
        center.assert_not_called()
        fallback.assert_not_called()
    assert quality["status"] == "supported"
    assert corrections == []
    np.testing.assert_array_equal(corrected, expected)


def test_missing_inner_edge_falls_back_to_old_recovery():
    image = np.full((1000, 900, 3), (190, 170, 130), dtype=np.uint8)
    expected = np.array([[180, 160], [680, 160], [680, 860], [180, 860]], dtype=np.float32)
    cv2.fillConvexPoly(image, expected.astype(np.int32), (30, 40, 65))
    cv2.rectangle(image, (205, 185), (655, 830), (100, 110, 130), -1)
    coarse = expected.copy()
    coarse[0, 1] += 35
    coarse[1, 1] -= 15
    a = recover(image, coarse)
    b = recover(image, coarse, guide=False)
    assert a[-1] == b[-1] == [{"side": "top", "method": "back_edge"}]
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_allclose(a[0], expected, atol=2)


def test_cli_records_guidance_and_respects_manual_corners(tmp_path, monkeypatch):
    image, expected = sample_photo()
    coarse = expected.copy()
    coarse[0, 1] += 7   
    coarse[1, 1] -= 2
    monkeypatch.setattr(analysis, "detect_card_corners", lambda *a, **k: coarse.copy())
    source = tmp_path / "card.png"
    Image.fromarray(image).save(source)
    for name, options, method in (
        ("guided", [], "inner_guided"),
        ("legacy", ["--no-inner-guide"], "back_edge"),
        ("manual", ["--corners", *map(str, coarse.ravel())], None),
    ):
        output = tmp_path / name
        assert cli.main([str(source), "--output", str(output), "--side", "back", *options]) == 0
        report = json.loads((output / "report.json").read_text())
        if method == "inner_guided":
            assert report["geometry_corrections"] == [{"side": "top", "method": method}]
        elif method is None:
            assert report["geometry_corrections"] == []
            np.testing.assert_array_equal(report["corners"], coarse)
        else:
            assert all(c["method"] == method for c in report["geometry_corrections"])
