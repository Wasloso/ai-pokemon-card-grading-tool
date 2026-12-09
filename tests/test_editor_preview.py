from io import BytesIO
from uuid import UUID

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from card_grader.centering import draw_centering
from card_grader.web import WebSettings, create_app


def test_centering_outer_color_and_inner_color():
    image = np.zeros((928, 678, 3), dtype=np.uint8)
    result = {"sides": {"left": {"status": "measured", "line": [[30, 0], [30, 879]]}}}
    overlay = draw_centering(image, result, padding=24)
    assert tuple(overlay[200, 24]) == (255, 0, 0)
    assert tuple(overlay[200, 25]) == (255, 0, 0)
    assert tuple(overlay[200, 54]) == (0, 255, 0)
    assert not image.any()


def test_clean_preview_available_after_corrections_and_reset(tmp_path):
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[60:940, 80:710] = (40, 65, 110)
    image[92:908, 112:678] = (170, 120, 100)
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    with TestClient(create_app(WebSettings(analysis_root=tmp_path))) as client:
        created = client.post(
            "/api/analyses",
            files={"image": ("card.png", buffer.getvalue(), "image/png")},
            data={"side": "back", "corner_wear": "false"},
        )
        assert created.status_code == 201
        identifier = created.json()["analysis_id"]
        assert str(UUID(identifier)) == identifier
        base = f"/api/analyses/{identifier}"
        url = f"{base}/artifacts/rectified_clean_preview.png"
        original = client.get(url)
        assert original.status_code == 200
        clean = np.asarray(Image.open(BytesIO(original.content)))
        assert clean.shape == (928, 678, 3)
        marked = np.asarray(Image.open(BytesIO(client.get(f"{base}/artifacts/rectified_preview.png").content)))
        assert tuple(marked[200, 24]) == (255, 0, 0)
        assert tuple(clean[200, 24]) != (255, 0, 0)
        corrected = client.patch(f"{base}/centering", json={"preview_lines": [54, 620, 57, 869]})
        assert corrected.status_code == 200
        assert client.get(url).content == original.content
        assert corrected.json()["report"]["centering"]["method"] == "manual_inner_borders_v1"
        geometry = client.patch(f"{base}/geometry", json={"preview_corners": [[27, 24], [653, 24], [653, 903], [27, 903]]})
        assert geometry.status_code == 200
        modified = client.get(url)
        assert modified.status_code == 200
        assert modified.content != original.content
        assert client.post(f"{base}/reset").status_code == 200
        assert client.get(url).content == original.content
