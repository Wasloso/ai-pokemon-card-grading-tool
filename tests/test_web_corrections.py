import json
from io import BytesIO
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from card_grader import analysis, web
from card_grader.web import WebSettings, create_app


CORNERS = [[24, 24], [653, 24], [653, 903], [24, 903]]
SHIFTED = [[27, 24], [653, 24], [653, 903], [27, 903]]
LINES = [57, 618, 57, 869]


@pytest.fixture
def root(tmp_path):
    return tmp_path / "analyses"


@pytest.fixture
def client(root):
    with TestClient(create_app(WebSettings(analysis_root=root))) as test_client:
        yield test_client


def upload(client, *, rotated=False):
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[60:940, 80:710] = (40, 65, 110)
    image[92:908, 112:678] = (170, 120, 100)
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    response = client.post(
        "/api/analyses",
        files={"image": ("card.png", buffer.getvalue(), "image/png")},
        data={"side": "back", "rotate_180": str(rotated).lower()},
    )
    assert response.status_code == 201, response.text
    return response.json()


@pytest.fixture
def stored(client, root):
    body = upload(client)
    identifier = body["analysis_id"]
    return f"/api/analyses/{identifier}", root / identifier, body


def files(directory):
    return {p.relative_to(directory).as_posix(): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def session(directory):
    return json.loads((directory / "session.json").read_text(encoding="utf-8"))


def test_geometry_replay(client, stored):
    base, directory, original = stored
    before = files(directory / "results")
    response = client.patch(f"{base}/geometry", json={"preview_corners": CORNERS})
    assert response.status_code == 200, response.text
    report = response.json()["report"]
    expected = dict(original["report"], geometry_source="manual", detection_path="manual_preview")
    assert report == expected
    assert client.get(base).json() == response.json()
    assert client.get(f"{base}/artifacts/rectified.png").content == before["rectified.png"]
    assert files(directory / "results") == before
    assert session(directory)["active_revision"]


def test_geometry_shift_recalculates(client, stored):
    base, directory, original = stored
    response = client.patch(f"{base}/geometry", json={"preview_corners": SHIFTED})
    assert response.status_code == 200, response.text
    report = response.json()["report"]
    assert report["homography"] != original["report"]["homography"]
    assert report["corners"] != original["report"]["corners"]
    assert report["geometry_source"] == "manual"
    assert "whitening" in report and "edge_whitening" in report
    active = directory / "revisions" / session(directory)["active_revision"] / "results"
    assert client.get(f"{base}/artifacts/rectified.png").content == (active / "rectified.png").read_bytes()


def test_rotated_replay(client):
    original = upload(client, rotated=True)
    base = f"/api/analyses/{original['analysis_id']}"
    response = client.patch(f"{base}/geometry", json={"preview_corners": CORNERS})
    assert response.status_code == 200, response.text
    assert response.json()["report"]["rotation_180"] is True
    assert response.json()["report"]["corners"] == original["report"]["corners"]


def test_centering_only(client, stored, monkeypatch):
    base, directory, original = stored
    before = files(directory / "results")

    def no_analysis(*args, **kwargs):
        pytest.fail("Inner correction must not run analysis")

    monkeypatch.setattr(analysis, "analyze_card", no_analysis)
    response = client.patch(f"{base}/centering", json={"preview_lines": LINES})
    assert response.status_code == 200, response.text
    report = response.json()["report"]
    assert report["centering"]["method"] == "manual_inner_borders_v1"
    assert report["centering"]["horizontal"] == [48.53, 51.47]
    assert report["centering"]["vertical"] == [49.25, 50.75]
    assert report == dict(original["report"], centering=report["centering"])
    active = directory / "revisions" / session(directory)["active_revision"] / "results"
    after = files(active)
    for name in before.keys() - {"report.json", "centering.png", "centering_preview.png"}:
        assert before[name] == after[name]
    assert client.get(f"{base}/artifacts/centering.png").content == after["centering.png"]
    assert files(directory / "results") == before


def test_correction_chain_and_reset(client, stored, root):
    base, directory, original = stored
    first = client.patch(f"{base}/geometry", json={"preview_corners": SHIFTED})
    assert first.status_code == 200
    first_report = first.json()["report"]
    second = client.patch(f"{base}/centering", json={"preview_lines": LINES})
    assert second.status_code == 200
    assert second.json()["report"] == dict(first_report, centering=second.json()["report"]["centering"])
    with TestClient(create_app(WebSettings(analysis_root=root))) as restarted:
        assert restarted.get(base).json() == second.json()
        assert restarted.post(f"{base}/reset").json() == original
        assert restarted.get(base).json() == original
        assert restarted.get(f"{base}/artifacts/rectified.png").content == (directory / "results/rectified.png").read_bytes()
    assert "active_revision" not in session(directory)
    assert client.post(f"{base}/reset").json() == original


@pytest.mark.parametrize(("endpoint", "body"), [
    ("geometry", {"preview_corners": [[24, 24]]}),
    ("geometry", {"preview_corners": [[24, 24], [653, 903], [653, 24], [24, 903]]}),
    ("geometry", {"preview_corners": [[-1, 24], [653, 24], [653, 903], [24, 903]]}),
    ("geometry", {"preview_corners": CORNERS, "side": "front"}),
    ("centering", {"preview_lines": [57, 618, 57]}),
    ("centering", {"preview_lines": [620, 57, 57, 869]}),
    ("centering", {"preview_lines": [20, 618, 57, 869]}),
    ("centering", {"preview_lines": ["nan", 618, 57, 869]}),
])
def test_invalid_correction(client, stored, endpoint, body):
    base, directory, original = stored
    response = client.patch(f"{base}/{endpoint}", json=body)
    assert response.status_code == 422, response.text
    assert client.get(base).json() == original
    assert "active_revision" not in session(directory)
    assert not list((directory / "revisions").glob("*"))


def test_source_tampering(client, stored):
    base, directory, original = stored
    (directory / session(directory)["source_file"]).write_bytes(b"changed")
    response = client.patch(f"{base}/geometry", json={"preview_corners": CORNERS})
    assert response.status_code == 409
    assert client.get(base).json() == original


def test_failed_pipeline_preserves_active_revision(client, stored, monkeypatch):
    base, directory, _ = stored
    initial = client.patch(f"{base}/centering", json={"preview_lines": LINES})
    assert initial.status_code == 200
    old_revision = session(directory)["active_revision"]

    def fail(source, output, **kwargs):
        output.mkdir()
        (output / "partial.txt").write_text("failed")
        raise RuntimeError("pipeline error")

    monkeypatch.setattr(analysis, "analyze_card", fail)
    response = client.patch(f"{base}/geometry", json={"preview_corners": CORNERS})
    assert response.status_code == 500
    assert client.get(base).json() == initial.json()
    assert session(directory)["active_revision"] == old_revision
    assert {p.name for p in (directory / "revisions").iterdir()} == {old_revision}


def test_failed_publish_preserves_original(client, stored, monkeypatch):
    base, directory, original = stored

    def fail(*args):
        raise OSError("cannot replace session")

    monkeypatch.setattr(web.os, "replace", fail)
    response = client.patch(f"{base}/centering", json={"preview_lines": LINES})
    assert response.status_code == 500
    assert client.get(base).json() == original
    assert not list((directory / "revisions").glob("*"))
    assert not list(directory.glob(".session-*.tmp"))


@pytest.mark.parametrize("endpoint", ["geometry", "centering", "reset"])
def test_unknown_analysis(client, endpoint):
    base = f"/api/analyses/{uuid4()}/{endpoint}"
    if endpoint == "reset":
        response = client.post(base)
    else:
        body = {"preview_corners": CORNERS} if endpoint == "geometry" else {"preview_lines": LINES}
        response = client.patch(base, json=body)
    assert response.status_code == 404
