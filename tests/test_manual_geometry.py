import json

import numpy as np
import pytest
from PIL import Image

from card_grader import cli, analysis
from card_grader.geometry import rectify_card
from card_grader.manual_geometry import corners_from_preview

SOURCE = np.array([[80, 60], [709, 60], [709, 939], [80, 939]], dtype=np.float32)
PREVIEW = np.array([[24, 24], [653, 24], [653, 903], [24, 903]], dtype=float)
SHAPE = (1000, 800, 3)


def make_report(corners=SOURCE):
    _, matrix = rectify_card(np.zeros(SHAPE, np.uint8), corners)
    return {
        "corners": corners.tolist(),
        "homography": matrix.tolist(),
        "preview_padding": 24,
    }


def test_preview_identity_and_correction():
    report = make_report()
    np.testing.assert_allclose(corners_from_preview(PREVIEW, report, SHAPE), SOURCE)
    edited = PREVIEW.copy()
    edited[[0, 3], 0] += 6
    expected = SOURCE.copy()
    expected[[0, 3], 0] += 6
    np.testing.assert_allclose(corners_from_preview(edited, report, SHAPE), expected)


@pytest.mark.parametrize("rotated", [False, True])
def test_perspective_and_orientation(rotated):
    source = np.array([[110, 75], [670, 125], [735, 910], [55, 950]], np.float32)
    if rotated:
        source = np.roll(source, -2, axis=0)
    report = make_report(source)
    np.testing.assert_allclose(corners_from_preview(PREVIEW, report, SHAPE), source, atol=1e-4)
    edited = PREVIEW + [[-3, 5], [2, -4], [4, 3], [-5, -2]]
    mapped = corners_from_preview(edited, report, SHAPE)
    homogeneous = np.column_stack((mapped, np.ones(4))) @ np.array(report["homography"]).T
    np.testing.assert_allclose(homogeneous[:, :2] / homogeneous[:, 2:], edited - 24, atol=1e-4)


@pytest.mark.parametrize("points", [
    PREVIEW[[0, 2, 1, 3]],
    PREVIEW[::-1],
    np.repeat(PREVIEW[:1], 4, axis=0),
    PREVIEW + [1000, 0],
    PREVIEW * np.nan,
])
def test_invalid_preview_points(points):
    with pytest.raises(ValueError):
        corners_from_preview(points, make_report(), SHAPE)


@pytest.mark.parametrize("change", [
    {"homography": [[0, 0, 0]] * 3},
    {"homography": np.eye(3).tolist()},
    {"preview_padding": -1},
    {"corners": None},
])
def test_invalid_report(change):
    report = make_report()
    report.update(change)
    with pytest.raises(ValueError):
        corners_from_preview(PREVIEW, report, SHAPE)


def test_mapping_outside_source():
    source = SOURCE - [80, 60]
    report = make_report(source.astype(np.float32))
    edited = PREVIEW.copy()
    edited[[0, 3], 0] -= 10
    with pytest.raises(ValueError, match="outside image"):
        corners_from_preview(edited, report, SHAPE)


def run_cli(tmp_path, name, *args):
    out = tmp_path / name
    assert cli.main([str(tmp_path / "card.png"), "--output", str(out), *args]) == 0
    return json.loads((out / "report.json").read_text()), out


def setup_card(tmp_path):
    image = np.zeros(SHAPE, np.uint8)
    image[60:940, 80:710] = (40, 65, 110)
    image[92:908, 112:678] = (170, 120, 100)
    image[62:65, 230:234] = 245
    Image.fromarray(image).save(tmp_path / "card.png")


def flat(points):
    return [str(x) for x in points.ravel()]


def test_cli_preview_correction_matches_source(tmp_path, monkeypatch):
    setup_card(tmp_path)
    flags = ("--whitening", "--edge-whitening", "--damage-regions")
    _, base = run_cli(tmp_path, "base", "--corners", *flat(SOURCE), "--side", "back", *flags)

    def no_detection(*args, **kwargs):
        pytest.fail("Manual correction must not run automatic detection or recovery")

    monkeypatch.setattr(analysis, "detect_card_corners", no_detection)
    monkeypatch.setattr(analysis, "recover_back_outline", no_detection)
    monkeypatch.setattr(analysis, "recover_front_outline", no_detection)
    edited = PREVIEW.copy()
    edited[[0, 3], 0] += 6
    expected = SOURCE.copy()
    expected[[0, 3], 0] += 6
    actual, out = run_cli(tmp_path, "edited", "--geometry-report", str(base / "report.json"),
                          "--preview-corners", *flat(edited), *flags)
    direct, direct_out = run_cli(tmp_path, "direct", "--corners", *flat(expected), "--side", "back", *flags)
    assert actual["geometry_source"] == "manual"
    assert actual["detection_path"] == "manual_preview"
    assert actual["geometry_corrections"] == []
    actual["detection_path"] = "manual"
    assert actual == direct
    for p in direct_out.rglob("*.png"):
        assert p.read_bytes() == (out / p.relative_to(direct_out)).read_bytes()


def test_cli_rotated_preview_replay(tmp_path):
    setup_card(tmp_path)
    before, base = run_cli(tmp_path, "rotated", "--corners", *flat(SOURCE), "--side", "back", "--rotate-180")
    after, out = run_cli(tmp_path, "replayed", "--geometry-report", str(base / "report.json"),
                         "--preview-corners", *flat(PREVIEW))
    assert after["rotation_180"] is True
    assert after["corners"] == before["corners"]
    assert after["centering"] == before["centering"]
    assert (out / "rectified.png").read_bytes() == (base / "rectified.png").read_bytes()


@pytest.mark.parametrize("flags", [
    ["--preview-corners", *flat(PREVIEW)],
    ["--geometry-report", "report.json"],
    ["--preview-corners", *flat(PREVIEW), "--geometry-report", "report.json", "--rotate-180"],
    ["--preview-corners", *flat(PREVIEW), "--corners", *flat(SOURCE)],
])
def test_cli_rejects_conflicting_options(tmp_path, flags):
    with pytest.raises(SystemExit) as exc:
        cli.main([str(tmp_path / "card.png"), "--output", str(tmp_path / "out"), *flags])
    assert exc.value.code == 2
    assert not (tmp_path / "out").exists()


def test_cli_rejects_invalid_report_before_export(tmp_path):
    setup_card(tmp_path)
    report = tmp_path / "bad.json"
    report.write_text("{}")
    out = tmp_path / "out"
    assert cli.main([str(tmp_path / "card.png"), "--output", str(out), "--geometry-report", str(report),
                     "--preview-corners", *flat(PREVIEW)]) == 1
    assert not out.exists()
