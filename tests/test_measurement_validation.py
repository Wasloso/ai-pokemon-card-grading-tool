from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from card_grader import measurement_validation as mv
from card_grader.web import WebSettings, create_app


def test_masks():
    a = np.array([True, True, False])
    b = np.array([False, True, True])
    s = mv.scores([mv.counts(a, b)])
    assert s["iou"] == 1 / 3 and s["dice"] == s["precision"] == s["recall"] == 0.5
    assert mv.scores([mv.counts(a & False, b & False)])["dice"] is None
    with pytest.raises(ValueError):
        mv.counts(a, b[:1])


def test_web_replay(tmp_path):
    root = tmp_path / "web"
    samples = tmp_path / "samples"
    with TestClient(create_app(WebSettings(analysis_root=root))) as client:
        for index in range(2):
            image = np.zeros((1000, 800, 3), dtype=np.uint8)
            image[60:940, 80:710] = (40, 65, 110 + index)
            image[92:908, 112:678] = (170, 120, 100)
            buffer = BytesIO()
            Image.fromarray(image).save(buffer, format="PNG")
            response = client.post(
                "/api/analyses",
                files={"image": ("card.png", buffer.getvalue(), "image/png")},
                data={"side": "back", "whitening": "true", "edge_whitening": "true"},
            )
            identifier = response.json()["analysis_id"]
            base = f"/api/analyses/{identifier}"
            folder = root / identifier
            args = (folder, samples, "A", "day", "flat", ["top_left", "top"])
            with pytest.raises(ValueError, match="outer"):
                mv.freeze(*args)
            assert (
                client.patch(
                    base + "/geometry",
                    json={
                        "preview_corners": [[24, 24], [653, 24], [653, 903], [24, 903]]
                    },
                ).status_code
                == 200
            )
            assert (
                client.patch(
                    base + "/centering", json={"preview_lines": [57, 618, 57, 869]}
                ).status_code
                == 200
            )
            mv.freeze(*args)
            with pytest.raises(ValueError, match="Duplicate"):
                mv.freeze(*args)
    result = mv.benchmark(samples)
    assert result["overall"]["outer_mean_px"]["coverage"] == 1
    for axis in mv.AXES:
        assert result["overall"][axis + "_fixed_error_pp"]["n"] == 2
        assert result["overall"][axis + "_geometry_delta_pp"]["mae"] == pytest.approx(
            0, abs=0.1
        )
    assert (
        result["overall"]["whitening"]["n"]
        == result["overall"]["edge_whitening"]["n"]
        == 2
    )
    assert result["repeats"][0]["n"] == 2
    mv.write(tmp_path / "report.json", result)


def test_partial_summary():
    summary = mv.summary(
        [
            {"card": "1", "regions": [], "masks": {}, "horizontal_error_pp": -3},
            {"card": "2", "regions": [], "masks": {}},
        ]
    )
    assert summary["horizontal_error_pp"] == {"coverage": 0.5, "n": 1, "mae": 3}
    assert summary["vertical_error_pp"]["mae"] is None
