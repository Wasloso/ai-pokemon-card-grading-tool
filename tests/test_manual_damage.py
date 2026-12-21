from io import BytesIO
import shutil

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from card_grader.grading_engine import estimate_grades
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


def _grades(client, base):
    response = client.get(f"{base}/grades")
    assert response.status_code == 200, response.text
    return response.json()["grades"]


@pytest.mark.parametrize("name,section", [("top_left", "whitening"), ("left", "edge_whitening")])
def test_edit_round_trip(stored, name, section, monkeypatch):
    from card_grader import analysis
    client, base, directory, original = stored
    client.post(f"{base}/reset")
    initial_grades = _grades(client, base)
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
    updated_grades = _grades(client, base)
    assert updated_grades == estimate_grades(result)
    category = "corners" if section == "whitening" else "edges"
    observed = updated_grades["observations"]["back"]["observations"][category]["regions"][name]
    assert observed["measurement_source"] == "manual"
    assert observed["level"] > 0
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
    assert entry2["manual_edit"]["component_comparison"]["automatic_only"] == 0
    assert entry["manual_edit"]["component_comparison"]["reviewed_only"] > 0
    cleared_grades = _grades(client, base)
    assert cleared_grades == estimate_grades(response.json()["report"])
    cleared = cleared_grades["observations"]["back"]["observations"][category]["regions"][name]
    assert cleared["level"] == 0
    assert entry2["automatic_measurement"] == entry["automatic_measurement"]
    assert client.get(f"{base}/artifacts/{automatic}").content == (directory / "results" / path).read_bytes()
    assert client.post(f"{base}/reset").json() == original
    assert _grades(client, base) == initial_grades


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
    grades = _grades(client, base)
    assert grades == estimate_grades(correction.json()["report"])
    assert grades["observations"]["back"]["observations"]["centering"]["measurement_source"] == "manual"
    assert grades["observations"]["back"]["observations"]["edges"]["regions"]["left"]["measurement_source"] == "manual"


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
        initial_grades = _grades(client, base)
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
        updated_grades = _grades(client, base)
        assert updated_grades == estimate_grades(saved["front"], saved["back"])
        assert updated_grades["observations"]["front"] == initial_grades["observations"]["front"]
        assert updated_grades["observations"]["back"]["observations"]["corners"]["regions"]["top_left"]["measurement_source"] == "manual"
        assert client.post(f"{base}/reset?side=back").status_code == 200
        assert _grades(client, base) == initial_grades


def test_failed_publish_preserves_mask(stored, monkeypatch):
    from card_grader import web
    client, base, directory, original = stored
    client.post(f"{base}/reset")
    url = f"{base}/damage/top_left"
    state = client.get(url).json()
    previous = set((directory / "revisions").iterdir())
    initial_grades = _grades(client, base)
    monkeypatch.setattr(web, "_activate_revision", lambda *a: (_ for _ in ()).throw(OSError("test")))
    response = client.patch(url, json={"revision": state["revision"], "mask": state["allowed"]})
    assert response.status_code == 500
    assert client.get(base).json() == original
    assert set((directory / "revisions").iterdir()) == previous
    assert _grades(client, base) == initial_grades

def test_manual_centering_reestimates_saved_grade(stored, monkeypatch):
    from card_grader import analysis
    client, base, _, original = stored
    assert client.post(f"{base}/reset").status_code == 200
    initial = _grades(client, base)

    def no_analysis(*args, **kwargs):
        pytest.fail("Inner correction and grade calculation must not rerun analysis")

    monkeypatch.setattr(analysis, "analyze_card", no_analysis)
    # Back horizontal margins 80/20, then 40/40. Both vertical margins 40.
    for lines, expected in (([104, 633, 64, 863], 9), ([64, 613, 64, 863], 10)):
        response = client.patch(f"{base}/centering", json={"preview_lines": lines})
        assert response.status_code == 200, response.text
        report = response.json()["report"]
        assert report["centering"]["provisional"] is True
        assert report["damage_severity"] == original["report"]["damage_severity"]
        grades = _grades(client, base)
        assert grades == estimate_grades(report)
        assert grades["graders"]["PSA"]["faces"]["back"]["criteria"]["centering"]["grade"] == expected
        assert "manual_inner_edges_not_verified" in grades["observations"]["back"]["review_reasons"]

    before_invalid = _grades(client, base)
    assert client.patch(f"{base}/centering", json={"preview_lines": [20, 613, 64, 863]}).status_code == 422
    assert _grades(client, base) == before_invalid
    assert client.post(f"{base}/reset").status_code == 200
    assert _grades(client, base) == initial


def test_mask_edit_without_centering_artifacts(stored, tmp_path):
    client, base, directory, original = stored
    assert client.post(f"{base}/reset").status_code == 200
    # A separate saved session copy avoids altering the shared original fixture.
    copied = tmp_path / directory.name
    shutil.copytree(directory, copied)
    for name in ("centering.png", "centering_preview.png"):
        (copied / "results" / name).unlink(missing_ok=True)
    with TestClient(create_app(WebSettings(analysis_root=tmp_path))) as isolated:
        editor = isolated.get(f"{base}/damage/top_left")
        assert editor.status_code == 200, editor.text
        state = editor.json()
        shape = (state["height"], state["width"])
        mask = np.zeros(shape, bool)
        response = isolated.patch(f"{base}/damage/top_left", json={
            "revision": state["revision"], "mask": pack_mask(mask)})
        assert response.status_code == 200, response.text
        report = response.json()["report"]
        assert report["centering"] == original["report"]["centering"]
        assert _grades(isolated, base) == estimate_grades(report)
        assert isolated.get(f"{base}/artifacts/centering.png").status_code == 404


def test_outer_geometry_refreshes_grade_observations(stored):
    client, base, _, original = stored
    assert client.post(f"{base}/reset").status_code == 200
    initial = _grades(client, base)
    response = client.patch(f"{base}/geometry", json={
        "preview_corners": [[27, 24], [653, 24], [653, 903], [27, 903]]})
    assert response.status_code == 200, response.text
    report = response.json()["report"]
    assert report["geometry_source"] == "manual"
    assert report["homography"] != original["report"]["homography"]
    assert _grades(client, base) == estimate_grades(report)
    assert client.post(f"{base}/reset").status_code == 200
    assert _grades(client, base) == initial
