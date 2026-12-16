from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from card_grader.manual_damage import pack_mask, unpack_mask
from card_grader.web import WebSettings, create_app


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    root = tmp_path_factory.mktemp("manual_damage")
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[60:940, 80:710] = (40, 65, 110)
    image[92:908, 112:678] = (170, 120, 100)
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    with TestClient(create_app(WebSettings(analysis_root=root))) as client:
        response = client.post("/api/analyses", files={"image": ("card.png", buffer.getvalue(), "image/png")},
                               data={"side": "back", "whitening": "true", "edge_whitening": "true"})
        assert response.status_code == 201, response.text
        body = response.json()
        yield client, f"/api/analyses/{body['analysis_id']}", root / body['analysis_id'], body


@pytest.mark.parametrize("name,section", [("top_left", "whitening"), ("left", "edge_whitening")])
def test_edit_round_trip(stored, name, section, monkeypatch):
    from card_grader import analysis
    client, base, directory, original = stored
    client.post(f"{base}/reset")
    url = f"{base}/damage/{name}"
    editor = client.get(url)
    assert editor.status_code == 200, editor.text
    state = editor.json()
    shape = (state["height"], state["width"])
    old = unpack_mask(state["mask"], shape)
    allowed = unpack_mask(state["allowed"], shape)
    new = np.zeros(shape, bool)
    y, x = np.nonzero(allowed)
    new[y[:12], x[:12]] = True
    monkeypatch.setattr(analysis, "analyze_card", lambda *a, **k: pytest.fail("analysis must not run"))
    payload = {"revision": state["revision"], "mask": pack_mask(new)}
    response = client.patch(url, json=payload)
    assert response.status_code == 200, response.text
    result = response.json()["report"]
    before = original["report"]
    entry = result[section]["regions"][name]
    assert entry["candidate_pixels"] == 12
    assert entry["measurement_source"] == "manual"
    assert entry["automatic_measurement"] == before[section]["regions"][name]
    assert entry["damage_metrics"]["damage_area_mm2"] > 0
    assert result["centering"] == before["centering"]
    assert result["homography"] == before["homography"]
    assert result.get("corner_wear") == before.get("corner_wear")
    assert result["damage_severity"] != before["damage_severity"]
    path = f"{section}/{name}_mask.png"
    automatic = f"{section}/{name}_automatic_mask.png"
    assert client.get(f"{base}/artifacts/{automatic}").content == (directory / "results" / path).read_bytes()
    assert client.patch(url, json=payload).status_code == 409
    state2 = client.get(url).json()
    assert np.array_equal(unpack_mask(state2["mask"], shape), new)
    assert np.array_equal(unpack_mask(state2["automatic"], shape), old)
    response = client.patch(url, json={"revision": state2["revision"], "mask": pack_mask(np.zeros(shape, bool))})
    assert response.status_code == 200, response.text
    entry2 = response.json()["report"][section]["regions"][name]
    assert entry2["damage_metrics"]["damage_area_mm2"] == 0
    assert entry2["automatic_measurement"] == entry["automatic_measurement"]
    assert client.get(f"{base}/artifacts/{automatic}").content == (directory / "results" / path).read_bytes()
    assert client.post(f"{base}/reset").json() == original


def test_reject_outside_and_invalid_encoding(stored):
    client, base, directory, original = stored
    client.post(f"{base}/reset")
    url = f"{base}/damage/top_left"
    state = client.get(url).json()
    shape = state["height"], state["width"]
    allowed = unpack_mask(state["allowed"], shape)
    for mask in (pack_mask(~allowed), "invalid!", "AA=="):
        assert client.patch(url, json={"revision": state["revision"], "mask": mask}).status_code == 422
    assert client.get(base).json() == original
    assert client.get(f"{base}/damage/invalid").status_code == 422


def test_bit_packing():
    bits = np.array([[True, False, True], [False, True, False]])
    assert np.array_equal(unpack_mask(pack_mask(bits), bits.shape), bits)
    with pytest.raises(ValueError):
        unpack_mask("/w==", (2, 3))


def test_centering_preserves_manual_mask(stored):
    client, base, directory, original = stored
    client.post(f"{base}/reset")
    url = f"{base}/damage/left"
    state = client.get(url).json()
    shape = state["height"], state["width"]
    new = unpack_mask(state["allowed"], shape)
    # Keep only a few pixels.
    y, x = np.nonzero(new)
    new[:] = False
    new[y[:4], x[:4]] = True
    response = client.patch(url, json={"revision": state["revision"], "mask": pack_mask(new)})
    assert response.status_code == 200, response.text
    report = response.json()["report"]
    automatic = client.get(f"{base}/artifacts/edge_whitening/left_automatic_mask.png").content
    correction = client.patch(f"{base}/centering", json={"preview_lines": [57, 618, 57, 869]})
    assert correction.status_code == 200, correction.text
    assert correction.json()["report"]["edge_whitening"] == report["edge_whitening"]
    assert client.get(f"{base}/artifacts/edge_whitening/left_automatic_mask.png").content == automatic
    assert client.get(url).json()["mask"] == pack_mask(new)


def test_paired_side_isolation(tmp_path):
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[60:940, 80:710] = (40, 65, 110)
    image[92:908, 112:678] = (170, 120, 100)
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    photo = ("card.png", buffer.getvalue(), "image/png")
    with TestClient(create_app(WebSettings(analysis_root=tmp_path))) as client:
        response = client.post("/api/paired-analyses", files={"front": photo, "back": photo})
        assert response.status_code == 201, response.text
        paired = response.json()
        base = f"/api/analyses/{paired['analysis_id']}"
        url = f"{base}/damage/top_left?side=back"
        state = client.get(url).json()
        shape = state["height"], state["width"]
        mask = unpack_mask(state["allowed"], shape)
        y, x = np.nonzero(mask)
        mask[:] = False
        mask[y[:2], x[:2]] = True
        response = client.patch(url, json={"revision": state["revision"], "mask": pack_mask(mask)})
        assert response.status_code == 200, response.text
        saved = client.get(f"/api/paired-analyses/{paired['analysis_id']}").json()
        assert saved["front"] == paired["front"]
        assert saved["back"] == response.json()["report"]
        assert client.get(f"{base}/damage/top_left").status_code == 404


def test_failed_publish_preserves_mask(stored, monkeypatch):
    from card_grader import web
    client, base, directory, original = stored
    client.post(f"{base}/reset")
    url = f"{base}/damage/top_left"
    state = client.get(url).json()
    previous = set((directory / "revisions").iterdir())
    monkeypatch.setattr(web, "_activate_revision", lambda *a: (_ for _ in ()).throw(OSError("test")))
    response = client.patch(url, json={"revision": state["revision"], "mask": state["allowed"]})
    assert response.status_code == 500
    assert client.get(base).json() == original
    assert set((directory / "revisions").iterdir()) == previous