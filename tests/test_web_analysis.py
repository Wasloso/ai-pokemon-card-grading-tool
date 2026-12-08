import hashlib
import json
from io import BytesIO
from uuid import UUID

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from card_grader import analysis, images
from card_grader.web import WebSettings, create_app


@pytest.fixture
def root(tmp_path):
    return tmp_path / "analyses"


@pytest.fixture
def client(root):
    with TestClient(create_app(WebSettings(analysis_root=root))) as test_client:
        yield test_client


def image_bytes(fmt="PNG", size=(80, 100)):
    buffer = BytesIO()
    Image.new("RGB", size, (40, 65, 110)).save(buffer, format=fmt)
    return buffer.getvalue()


def upload(client, data=None, *, name="card.png", fields=None):
    return client.post(
        "/api/analyses",
        files={"image": (name, image_bytes() if data is None else data, "image/png")},
        data={"side": "back"} if fields is None else fields,
    )


@pytest.fixture
def calls(monkeypatch):
    records = []

    def fake(source, output, **options):
        records.append((source, output, options))
        output.mkdir()
        report = {"card_side": options["side"], "geometry_status": "supported"}
        (output / "report.json").write_text(json.dumps(report), encoding="utf-8")
        return report

    monkeypatch.setattr(analysis, "analyze_card", fake)
    return records


@pytest.mark.parametrize(("fmt", "suffix"), [("PNG", ".png"), ("JPEG", ".jpg")])
def test_create_analysis(client, root, calls, fmt, suffix):
    raw = image_bytes(fmt)
    response = upload(client, raw, name="../../outside.txt")
    assert response.status_code == 201
    body = response.json()
    identifier = body["analysis_id"]
    assert str(UUID(identifier)) == identifier
    directory = root / identifier
    source, output, options = calls[0]
    assert source == directory / f"source{suffix}"
    assert source.read_bytes() == raw
    assert output == directory / "results"
    assert body["report"] == json.loads((output / "report.json").read_text())
    assert options == {
        "side": "back", "whitening_enabled": True,
        "edge_whitening": True, "rotate_180": False,
    }
    session = json.loads((directory / "session.json").read_text())
    assert session["analysis_id"] == identifier
    assert session["source_file"] == source.name
    assert session["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert session["options"] == {
        "side": "back", "whitening": True,
        "edge_whitening": True, "rotate_180": False,
    }
    assert {p.name for p in directory.iterdir()} == {source.name, "results", "session.json"}


def test_form_options(client, calls):
    result = upload(client, fields={
        "side": "front", "whitening": "false",
        "edge_whitening": "false", "rotate_180": "true",
    })
    assert result.status_code == 201
    assert calls[0][2] == {
        "side": "front", "whitening_enabled": False,
        "edge_whitening": False, "rotate_180": True,
    }


def test_independent_analyses(client, root, calls):
    first = upload(client).json()["analysis_id"]
    second = upload(client).json()["analysis_id"]
    assert first != second
    assert (root / first / "results" / "report.json").exists()
    assert (root / second / "results" / "report.json").exists()
    assert len(calls) == 2


@pytest.mark.parametrize("data", [b"", b"not an image", image_bytes("GIF"), b"\x89PNG\r\n\x1a\n"])
def test_invalid_images(client, root, calls, data):
    assert upload(client, data).status_code == 422
    assert not calls
    assert not root.exists()


def test_size_limit(client, root, calls, monkeypatch):
    monkeypatch.setattr(images, "MAX_BYTES", 10)
    assert upload(client).status_code == 413
    assert not calls
    assert not root.exists()


def test_resolution_limit(client, root, calls, monkeypatch):
    monkeypatch.setattr(images, "MAX_PIXELS", 100)
    assert upload(client).status_code == 422
    assert not calls
    assert not root.exists()


@pytest.mark.parametrize("fields", [{}, {"side": "unknown"}, {"side": "back", "whitening": "unknown"}])
def test_invalid_fields(client, root, calls, fields):
    assert upload(client, fields=fields).status_code == 422
    assert not calls
    assert not root.exists()


def test_missing_image(client, root, calls):
    assert client.post("/api/analyses", data={"side": "back"}).status_code == 422
    assert not calls
    assert not root.exists()


@pytest.mark.parametrize(("error", "code"), [(ValueError("bad geometry"), 422), (OSError("secret path"), 500), (RuntimeError("internal detail"), 500)])
def test_cleanup_failed_analysis(client, root, monkeypatch, error, code):
    def fail(source, output, **options):
        output.mkdir()
        (output / "partial.png").write_bytes(b"partial")
        raise error

    monkeypatch.setattr(analysis, "analyze_card", fail)
    response = upload(client)
    assert response.status_code == code
    assert str(error) not in response.text
    assert list(root.iterdir()) == []


def test_real_pipeline_matches_direct(client, root, tmp_path):
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[60:940, 80:710] = (40, 65, 110)
    image[92:908, 112:678] = (170, 120, 100)
    image[62:65, 230:234] = 245
    original = tmp_path / "card.png"
    Image.fromarray(image).save(original)
    direct = analysis.analyze_card(original, tmp_path / "direct", side="back", whitening_enabled=True, edge_whitening=True)
    response = upload(client, original.read_bytes())
    assert response.status_code == 201
    body = response.json()
    assert body["report"] == direct
    results = root / body["analysis_id"] / "results"
    direct_dir = tmp_path / "direct"
    expected_paths = {p.relative_to(direct_dir) for p in direct_dir.rglob("*") if p.is_file()}
    assert {p.relative_to(results) for p in results.rglob("*") if p.is_file()} == expected_paths
    for path in expected_paths:
        assert (results / path).read_bytes() == (direct_dir / path).read_bytes()
    assert "corner_wear" not in body["report"]
