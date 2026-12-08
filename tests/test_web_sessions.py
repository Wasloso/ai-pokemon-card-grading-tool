import json
from io import BytesIO
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from card_grader import web
from card_grader.web import WebSettings, create_app


CORNERS = [[27, 24], [653, 24], [653, 903], [27, 903]]
LINES = [57, 618, 57, 869]


class FakePredictor:
    def __init__(self):
        self.calls = []
        self.fail = False

    def predict(self, regions, *, geometry_status):
        if self.fail:
            raise RuntimeError("Private model error")
        self.calls.append(geometry_status)
        return {
            "status": "predicted",
            "geometry_status": geometry_status,
            "regions": {
                name: {"worn_probability": 0.6, "prediction": "worn"}
                for name in regions
            },
        }


@pytest.fixture
def image_bytes():
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[60:940, 80:710] = (40, 65, 110)
    image[92:908, 112:678] = (170, 120, 100)
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def settings(tmp_path):
    return WebSettings(analysis_root=tmp_path / "analyses")


@pytest.fixture
def model_app(settings, monkeypatch, tmp_path):
    predictor = FakePredictor()
    loads = []

    def load(config):
        loads.append(config)
        return predictor

    monkeypatch.setattr(web, "_load_wear_predictor", load)
    configured = WebSettings(
        analysis_root=settings.analysis_root,
        wear_model=tmp_path / "trusted-model",
        wear_device="cpu",
    )
    app = create_app(configured)
    return app, predictor, loads


def upload(client, image_bytes, *, wear=False):
    return client.post(
        "/api/analyses",
        files={"image": ("card.png", image_bytes, "image/png")},
        data={"side": "back", "corner_wear": str(wear).lower()},
    )


def base_url(body):
    return f"/api/analyses/{body['analysis_id']}"


def test_model_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("CARD_GRADER_ANALYSIS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("CARD_GRADER_WEAR_MODEL", str(tmp_path / "model"))
    monkeypatch.setenv("CARD_GRADER_WEAR_DEVICE", "cpu")
    config = WebSettings.from_env()
    assert config.wear_model == tmp_path / "model"
    assert config.wear_device == "cpu"


@pytest.mark.parametrize(("name", "value"), [
    ("CARD_GRADER_WEAR_MODEL", "  "),
    ("CARD_GRADER_WEAR_DEVICE", "unknown"),
])
def test_invalid_configuration(monkeypatch, name, value):
    monkeypatch.delenv("CARD_GRADER_WEAR_MODEL", raising=False)
    monkeypatch.delenv("CARD_GRADER_WEAR_DEVICE", raising=False)
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        WebSettings.from_env()


def test_disabled_model(settings, image_bytes, monkeypatch):
    def forbidden(*args):
        pytest.fail("Unconfigured model must not load")

    monkeypatch.setattr(web, "_load_wear_predictor", forbidden)
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/capabilities").json() == {"corner_wear": False}
        assert upload(client, image_bytes, wear=True).status_code == 503
        assert not settings.analysis_root.exists()
        assert upload(client, image_bytes).status_code == 201


def test_model_loaded_once_and_opt_in(model_app, image_bytes, settings):
    app, predictor, loads = model_app
    assert not loads
    with TestClient(app) as client:
        assert len(loads) == 1
        assert client.get("/api/capabilities").json() == {"corner_wear": True}
        first = upload(client, image_bytes, wear=True)
        second = upload(client, image_bytes, wear=True)
        classic = upload(client, image_bytes)
        assert first.status_code == second.status_code == classic.status_code == 201
        assert "corner_wear" in first.json()["report"]
        assert "corner_wear" in second.json()["report"]
        assert "corner_wear" not in classic.json()["report"]
        assert len(loads) == 1
        assert len(predictor.calls) == 2
        session = settings.analysis_root / first.json()["analysis_id"] / "session.json"
        assert json.loads(session.read_text())["options"]["corner_wear"] is True
    assert app.state.wear_predictor is None


def test_geometry_repredicts_but_centering_and_reset_do_not(model_app, image_bytes):
    app, predictor, loads = model_app
    with TestClient(app) as client:
        created = upload(client, image_bytes, wear=True).json()
        base = base_url(created)
        shifted = client.patch(f"{base}/geometry", json={"preview_corners": CORNERS})
        assert shifted.status_code == 200, shifted.text
        assert len(predictor.calls) == 2
        report = shifted.json()["report"]
        assert report["corner_wear"]["geometry_status"] == report["geometry_status"]
        centered = client.patch(f"{base}/centering", json={"preview_lines": LINES})
        assert centered.status_code == 200, centered.text
        assert centered.json()["report"]["corner_wear"] == report["corner_wear"]
        assert client.post(f"{base}/reset").json() == created
        assert len(predictor.calls) == 2 and len(loads) == 1


def test_existing_classic_session_stays_classic(settings, model_app, image_bytes):
    app, predictor, _ = model_app
    with TestClient(create_app(settings)) as classic:
        created = upload(classic, image_bytes).json()
    with TestClient(app) as client:
        corrected = client.patch(f"{base_url(created)}/geometry", json={"preview_corners": CORNERS})
        assert corrected.status_code == 200, corrected.text
        assert "corner_wear" not in corrected.json()["report"]
        assert not predictor.calls


def test_ai_session_without_model_preserves_results(settings, model_app, image_bytes):
    app, _, _ = model_app
    with TestClient(app) as client:
        created = upload(client, image_bytes, wear=True).json()
    base = base_url(created)
    with TestClient(create_app(settings)) as client:
        assert client.get(base).json() == created
        assert client.patch(f"{base}/geometry", json={"preview_corners": CORNERS}).status_code == 503
        assert client.get(base).json() == created
        assert client.patch(f"{base}/centering", json={"preview_lines": LINES}).status_code == 200
        assert client.post(f"{base}/reset").json() == created


def test_inference_failure_keeps_previous_results(model_app, image_bytes, settings):
    app, predictor, _ = model_app
    with TestClient(app) as client:
        created = upload(client, image_bytes, wear=True).json()
        base = base_url(created)
        predictor.fail = True
        failure = client.patch(f"{base}/geometry", json={"preview_corners": CORNERS})
        assert failure.status_code == 500
        assert "Private model error" not in failure.text
        assert client.get(base).json() == created
        failure = upload(client, image_bytes, wear=True)
        assert failure.status_code == 500
        assert {p.name for p in settings.analysis_root.iterdir()} == {created["analysis_id"]}


def test_configured_model_startup_failure(settings, monkeypatch, tmp_path):
    def fail(config):
        raise RuntimeError("Model failed to load")

    monkeypatch.setattr(web, "_load_wear_predictor", fail)
    app = create_app(WebSettings(analysis_root=settings.analysis_root, wear_model=tmp_path))
    with pytest.raises(RuntimeError, match="Model failed to load"):
        with TestClient(app):
            pass


def test_delete_session_with_revisions(settings, image_bytes):
    with TestClient(create_app(settings)) as client:
        created = upload(client, image_bytes).json()
        other = upload(client, image_bytes).json()
        base = base_url(created)
        assert client.patch(f"{base}/centering", json={"preview_lines": LINES}).status_code == 200
        directory = settings.analysis_root / created["analysis_id"]
        assert (directory / "revisions").is_dir()
        deleted = client.delete(base)
        assert deleted.status_code == 204 and deleted.content == b""
        assert not directory.exists()
        assert client.get(base).status_code == 404
        assert client.get(f"{base}/artifacts/rectified.png").status_code == 404
        assert client.delete(base).status_code == 404
        assert client.get(base_url(other)).json() == other


@pytest.mark.parametrize("identifier", ["invalid", str(uuid4())])
def test_delete_unknown_session(settings, identifier):
    with TestClient(create_app(settings)) as client:
        assert client.delete(f"/api/analyses/{identifier}").status_code == 404


def test_delete_wrong_session_id(settings, image_bytes):
    with TestClient(create_app(settings)) as client:
        created = upload(client, image_bytes).json()
        directory = settings.analysis_root / created["analysis_id"]
        session_path = directory / "session.json"
        session = json.loads(session_path.read_text())
        session["analysis_id"] = str(uuid4())
        session_path.write_text(json.dumps(session))
        assert client.delete(base_url(created)).status_code == 500
        assert directory.exists()
