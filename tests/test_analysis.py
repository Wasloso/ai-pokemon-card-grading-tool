import json
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from card_grader.analysis import WearAnalysisError, analyze_card
from card_grader.cli import main

CORNERS = (80, 60, 709, 60, 709, 939, 80, 939)
PREVIEW = (24, 24, 653, 24, 653, 903, 24, 903)


@pytest.fixture
def card(tmp_path):
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[60:940, 80:710] = (40, 65, 110)
    image[92:908, 112:678] = (170, 120, 100)
    image[62:65, 230:234] = 245
    path = tmp_path / "card.png"
    Image.fromarray(image).save(path)
    return path


def test_pipeline_matches_cli(card, tmp_path):
    out = tmp_path / "direct"
    result = analyze_card(
        card, out, side="back", source_corners=CORNERS,
        whitening_enabled=True, edge_whitening=True, export_damage_regions=True,
    )
    cli_out = tmp_path / "cli"
    assert main([
        str(card), "--output", str(cli_out), "--side", "back",
        "--corners", *map(str, CORNERS), "--whitening", "--edge-whitening",
        "--damage-regions",
    ]) == 0
    assert result == json.loads((out / "report.json").read_text())
    assert result == json.loads((cli_out / "report.json").read_text())
    paths = {p.relative_to(out) for p in out.rglob("*") if p.is_file()}
    assert paths == {p.relative_to(cli_out) for p in cli_out.rglob("*") if p.is_file()}
    for path in paths:
        assert (out / path).read_bytes() == (cli_out / path).read_bytes()


def test_reuse_predictor(card, tmp_path):
    predictor = Mock()
    predictor.predict.return_value = {"status": "test"}
    for i in range(2):
        report = analyze_card(card, tmp_path / str(i), side="back",
                              source_corners=CORNERS, predictor=predictor)
        assert report["corner_wear"] == {"status": "test"}
    assert predictor.predict.call_count == 2
    for call in predictor.predict.call_args_list:
        assert set(call.args[0]) == {"top_left", "top_right", "bottom_right", "bottom_left"}
        assert call.kwargs["geometry_status"] == report["geometry_status"]


def test_predictor_error_is_propagated(card, tmp_path):
    predictor = Mock()
    predictor.predict.side_effect = RuntimeError("prediction failed")
    out = tmp_path / "failed"
    with pytest.raises(WearAnalysisError, match="prediction failed"):
        analyze_card(card, out, source_corners=CORNERS, predictor=predictor)
    assert not out.exists()


def test_preview_report_is_not_mutated(card, tmp_path):
    original = analyze_card(card, tmp_path / "original", side="back", source_corners=CORNERS)
    snapshot = json.dumps(original)
    corrected = analyze_card(card, tmp_path / "corrected", preview_corners=PREVIEW,
                             geometry_report=original)
    assert json.dumps(original) == snapshot
    assert corrected["corners"] == original["corners"]
    assert corrected["centering"] == original["centering"]
    assert corrected["detection_path"] == "manual_preview"
    assert corrected["card_side"] == "back"


@pytest.mark.parametrize("options", [
    {"side": "invalid"},
    {"preview_corners": PREVIEW},
    {"geometry_report": {}},
    {"preview_corners": PREVIEW, "geometry_report": {}, "source_corners": CORNERS},
    {"preview_corners": PREVIEW, "geometry_report": {}, "rotate_180": True},
    {"preview_corners": PREVIEW, "geometry_report": []},
    {"predictor": Mock(), "wear_model": "model"},
])
def test_invalid_options(card, tmp_path, options):
    out = tmp_path / "invalid"
    with pytest.raises(ValueError):
        analyze_card(card, out, **options)
    assert not out.exists()


def test_existing_output_is_not_overwritten(card, tmp_path):
    out = tmp_path / "existing"
    out.mkdir()
    marker = out / "report.json"
    marker.write_text("original")
    with pytest.raises(FileExistsError):
        analyze_card(card, out, source_corners=CORNERS)
    assert marker.read_text() == "original"
