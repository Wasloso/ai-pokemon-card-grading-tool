import pytest
from fastapi.testclient import TestClient

from card_grader.web import WebSettings, create_app

def test_health(tmp_path):
    app = create_app(WebSettings(analysis_root=tmp_path / "analyses"))
    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "card-grader"}
    assert not app.state.settings.analysis_root.exists()


def test_default_settings(monkeypatch, tmp_path):
    monkeypatch.delenv("CARD_GRADER_ANALYSIS_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)

    assert WebSettings.from_env().analysis_root == tmp_path / "runs" / "web"


def test_settings_from_env(monkeypatch, tmp_path):
    root = tmp_path / "custom"
    monkeypatch.setenv("CARD_GRADER_ANALYSIS_ROOT", str(root))

    assert create_app().state.settings.analysis_root == root
    assert not root.exists()


@pytest.mark.parametrize("value", ["", "   "])
def test_reject_empty_root(monkeypatch, value):
    monkeypatch.setenv("CARD_GRADER_ANALYSIS_ROOT", value)
    with pytest.raises(ValueError, match="must not be empty"):
        WebSettings.from_env()


def test_independent_apps(tmp_path, monkeypatch):
    monkeypatch.setenv("CARD_GRADER_ANALYSIS_ROOT", str(tmp_path / "env"))
    first = create_app(WebSettings(analysis_root=tmp_path / "first"))
    second = create_app(WebSettings(analysis_root=tmp_path / "second"))

    assert first.state.settings.analysis_root == tmp_path / "first"
    assert second.state.settings.analysis_root == tmp_path / "second"
    assert first is not second


def test_openapi_and_docs(tmp_path):
    with TestClient(create_app(WebSettings(analysis_root=tmp_path))) as client:
        assert client.get("/docs").status_code == 200
        response = client.get("/openapi.json")

    assert response.status_code == 200
    operation = response.json()["paths"]["/api/health"]["get"]
    assert "200" in operation["responses"]


def test_unknown_route_and_wrong_method(tmp_path):
    with TestClient(create_app(WebSettings(analysis_root=tmp_path))) as client:
        assert client.get("/api/unknown").status_code == 404
        assert client.post("/api/health").status_code == 405
