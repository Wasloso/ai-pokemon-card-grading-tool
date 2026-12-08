import json
from io import BytesIO
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from card_grader import analysis
from card_grader.web import WebSettings, create_app


@pytest.fixture
def root(tmp_path):
    return tmp_path / "analyses"


@pytest.fixture
def client(root):
    with TestClient(create_app(WebSettings(analysis_root=root))) as test_client:
        yield test_client


@pytest.fixture
def stored(root):
    identifier = str(uuid4())
    directory = root / identifier
    results = directory / "results"
    results.mkdir(parents=True)
    report = {"card_side": "back", "geometry_status": "supported"}
    (results / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (directory / "session.json").write_text(
        json.dumps({"analysis_id": identifier, "source_file": "source.jpg"}),
        encoding="utf-8",
    )
    (directory / "source.jpg").write_bytes(b"private source")
    buffer = BytesIO()
    Image.new("RGB", (10, 10), (40, 65, 110)).save(buffer, format="PNG")
    data = buffer.getvalue()
    for name in (
        "rectified.png",
        "whitening/top_left_preview.png",
        "edge_whitening/left_mask.png",
        "damage_masks/bottom_right_analysis.png",
        "unexpected.png",
    ):
        path = results / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return identifier, directory, report, data


def test_get_report(client, stored, monkeypatch):
    identifier, _, report, _ = stored

    def no_analysis(*args, **kwargs):
        pytest.fail("GET must not run analysis")

    monkeypatch.setattr(analysis, "analyze_card", no_analysis)
    response = client.get(f"/api/analyses/{identifier}")
    assert response.status_code == 200
    assert response.json() == {"analysis_id": identifier, "report": report}
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    "name",
    [
        "rectified.png",
        "whitening/top_left_preview.png",
        "edge_whitening/left_mask.png",
        "damage_masks/bottom_right_analysis.png",
    ],
)
def test_get_artifact(client, stored, name):
    identifier, _, _, data = stored
    response = client.get(f"/api/analyses/{identifier}/artifacts/{name}")
    assert response.status_code == 200
    assert response.content == data
    assert response.headers["content-type"] == "image/png"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize("identifier", ["invalid", "..", str(uuid4())])
def test_unknown_analysis(client, identifier):
    assert client.get(f"/api/analyses/{identifier}").status_code == 404
    assert client.get(
        f"/api/analyses/{identifier}/artifacts/rectified.png"
    ).status_code == 404


@pytest.mark.parametrize(
    "name",
    [
        "centering.png",  # valid name, missing file
        "report.json",
        "unexpected.png",  # exists, but not a pipeline artifact
        "source.jpg",
        "%2e%2e/session.json",
        "%2e%2e/source.jpg",
        "%2e%2e%5csource.jpg",
        "%2Frectified.png",
        "rectified.png%3A%24DATA",
        "whitening/%2e%2e/rectified.png",
    ],
)
def test_reject_artifact_paths(client, stored, name):
    identifier, _, _, _ = stored
    assert client.get(
        f"/api/analyses/{identifier}/artifacts/{name}"
    ).status_code == 404


def test_missing_session_not_visible(client, stored):
    identifier, directory, _, _ = stored
    (directory / "session.json").unlink()
    assert client.get(f"/api/analyses/{identifier}").status_code == 404
    assert client.get(
        f"/api/analyses/{identifier}/artifacts/rectified.png"
    ).status_code == 404


@pytest.mark.parametrize("name", ["session.json", "results/report.json"])
def test_corrupt_json(client, stored, name):
    identifier, directory, _, _ = stored
    (directory / name).write_text("not JSON", encoding="utf-8")
    response = client.get(f"/api/analyses/{identifier}")
    assert response.status_code == 500
    assert response.json() == {"detail": "Stored analysis is invalid"}
    assert str(directory) not in response.text


def test_mismatched_session_id(client, stored):
    identifier, directory, _, _ = stored
    (directory / "session.json").write_text(
        json.dumps({"analysis_id": str(uuid4())}), encoding="utf-8"
    )
    assert client.get(f"/api/analyses/{identifier}").status_code == 500


def make_symlink(link, target, *, directory=False):
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks not available on this platform")


def test_reject_artifact_symlink(client, stored, tmp_path):
    identifier, directory, _, _ = stored
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"private")
    link = directory / "results" / "outline.png"
    make_symlink(link, outside)
    assert client.get(
        f"/api/analyses/{identifier}/artifacts/outline.png"
    ).status_code == 404


def test_reject_session_directory_symlink(client, stored, root):
    identifier, directory, _, _ = stored
    outside = root.parent / "outside"
    directory.rename(outside)
    make_symlink(directory, outside, directory=True)
    assert client.get(f"/api/analyses/{identifier}").status_code == 404


def test_reject_nested_directory_symlink(client, stored, tmp_path):
    identifier, directory, _, _ = stored
    original = directory / "results" / "whitening"
    outside = tmp_path / "outside"
    original.rename(outside)
    make_symlink(original, outside, directory=True)
    assert client.get(
        f"/api/analyses/{identifier}/artifacts/whitening/top_left_preview.png"
    ).status_code == 404


def test_real_upload_and_retrieve(client, root):
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[60:940, 80:710] = (40, 65, 110)
    image[92:908, 112:678] = (170, 120, 100)
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    created = client.post(
        "/api/analyses",
        files={"image": ("card.png", buffer.getvalue(), "image/png")},
        data={"side": "back"},
    )
    assert created.status_code == 201
    identifier = created.json()["analysis_id"]
    base = f"/api/analyses/{identifier}"
    assert client.get(base).json() == created.json()
    results = root / identifier / "results"
    for path in results.rglob("*.png"):
        response = client.get(f"{base}/artifacts/{path.relative_to(results).as_posix()}")
        assert response.status_code == 200
        assert response.content == path.read_bytes()
    # A fresh app instance can retrieve an existing analysis from disk
    with TestClient(create_app(WebSettings(analysis_root=root))) as restarted:
        assert restarted.get(base).json() == created.json()
