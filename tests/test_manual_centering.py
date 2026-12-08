import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from card_grader.manual_centering import (
    centering_from_preview,
    measure_manual_centering,
)


def sample_report(status="supported", side="back", padding=24):
    return {
        "card_side": side,
        "preview_padding": padding,
        "geometry_status": status,
        "edge_quality": {"status": status},
        "centering": {"method": "automatic"},
        "edge_whitening": {"candidate_pixels": 2099},
    }


def test_manual_ratios_and_lines():
    result = measure_manual_centering([30, 40, 20, 30], geometry_status="supported")
    assert result["horizontal"] == [42.86, 57.14]
    assert result["vertical"] == [40.0, 60.0]
    assert result["sides"]["right"]["line"] == [[589, 0], [589, 879]]
    assert result["sides"]["bottom"]["line"] == [[629, 849], [0, 849]]
    assert result["provisional"] is True
    assert "coverage" not in result["sides"]["top"]


@pytest.mark.parametrize("side", ["front", "back"])
def test_preview_conversion_does_not_mutate_report(side):
    report = sample_report(side=side)
    before = json.dumps(report)
    result = centering_from_preview([54, 613, 44, 873], report)
    assert result == measure_manual_centering([30, 40, 20, 30], geometry_status="supported")
    assert json.dumps(report) == before


def test_zero_padding():
    result = centering_from_preview([30, 589, 20, 849], sample_report(padding=0))
    assert result["horizontal"] == [42.86, 57.14]


def test_outer_geometry_warning():
    result = centering_from_preview([54, 613, 44, 873], sample_report("needs_review"))
    assert result["outer_edge_status"] == "needs_review"
    assert "outer_geometry_needs_review" in result["review_reasons"]


@pytest.mark.parametrize("margins", [
    [0, 40, 20, 30], [-1, 40, 20, 30], [float("nan"), 40, 20, 30],
    [30, float("inf"), 20, 30], [300, 329, 20, 30], [300, 330, 20, 30],
    [30, 40, 440, 439], [30, 40, 440, 440], [30, 40, 20],
])
def test_invalid_margins(margins):
    with pytest.raises(ValueError):
        measure_manual_centering(margins, geometry_status="supported")


@pytest.mark.parametrize("update", [
    {"preview_padding": -1}, {"preview_padding": True}, {"card_side": None},
    {"geometry_status": "needs_review"},
])
def test_invalid_report(update):
    with pytest.raises(ValueError):
        centering_from_preview([54, 613, 44, 873], sample_report() | update)


def test_preview_lines_outside_card():
    with pytest.raises(ValueError):
        centering_from_preview([23, 613, 44, 873], sample_report())


def test_inspection_script_preserves_original(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    path = source / "report.json"
    path.write_text(json.dumps(sample_report()), encoding="utf-8")
    before = path.read_bytes()
    Image.fromarray(np.zeros((880, 630, 3), dtype=np.uint8)).save(source / "rectified.png")
    Image.fromarray(np.zeros((928, 678, 3), dtype=np.uint8)).save(source / "rectified_preview.png")
    script = Path(__file__).resolve().parents[1] / "scripts" / "inspect_manual_centering.py"
    main = runpy.run_path(str(script))["main"]
    output = tmp_path / "corrected"
    args = [str(path), "--output", str(output), "--preview-lines", "54", "613", "44", "873"]
    assert main(args) == 0
    assert path.read_bytes() == before
    result = json.loads((output / "centering.json").read_text())
    assert result["horizontal"] == [42.86, 57.14]
    with Image.open(output / "centering_preview.png") as preview:
        assert preview.size == (678, 928)
        assert preview.getpixel((54, 400)) == (0, 255, 0)
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 1
