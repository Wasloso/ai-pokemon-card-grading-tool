import json
from io import BytesIO
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from card_grader.web import WebSettings, create_app


def test_empty_history_does_not_create_directory(tmp_path):
    root = tmp_path / "history"
    with TestClient(create_app(WebSettings(analysis_root=root))) as client:
        response = client.get("/api/analyses")
        assert response.status_code == 200
        assert response.json() == {"sessions": [], "skipped": 0}
        assert response.headers["cache-control"] == "no-store"
    assert not root.exists()


def test_history_reopens_and_deletes_single_and_paired_sessions(tmp_path):
    root = tmp_path / "history"
    settings = WebSettings(analysis_root=root)
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[60:940, 80:710] = (40, 65, 110)
    image[92:908, 112:678] = (170, 120, 100)
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    photo = ("card.png", buffer.getvalue(), "image/png")
    with TestClient(create_app(settings)) as client:
        single = client.post(
            "/api/analyses", files={"image": photo}, data={"side": "back"}
        )
        assert single.status_code == 201, single.text
        paired = client.post(
            "/api/paired-analyses", files={"front": photo, "back": photo}
        )
        assert paired.status_code == 201, paired.text
        a, b = single.json()["analysis_id"], paired.json()["analysis_id"]
        correction = client.patch(
            f"/api/analyses/{b}/centering?side=back",
            json={"preview_lines": [57, 618, 57, 869]},
        )
        assert correction.status_code == 200, correction.text
        saved = client.get(f"/api/paired-analyses/{b}").json()
        assert saved["back"] == correction.json()["report"]
        assert saved["front"] == paired.json()["front"]

    # A new app instance must discover sessions without any in-memory registry.
    with TestClient(create_app(settings)) as client:
        history = client.get("/api/analyses").json()
        assert history["skipped"] == 0
        assert [row["analysis_id"] for row in history["sessions"]] == [b, a]
        entries = {row["analysis_id"]: row for row in history["sessions"]}
        assert entries[a]["kind"] == "single" and entries[a]["sides"] == ["back"]
        assert entries[b]["kind"] == "paired" and entries[b]["sides"] == [
            "front",
            "back",
        ]
        assert client.get(f"/api/analyses/{a}").json() == single.json()
        assert client.get(f"/api/paired-analyses/{b}").json() == saved
        assert client.delete(f"/api/analyses/{b}").status_code == 204
        assert not (root / b).exists()
        assert client.get(f"/api/paired-analyses/{b}").status_code == 404
        assert client.get(f"/api/analyses/{a}").json() == single.json()
        assert [
            row["analysis_id"] for row in client.get("/api/analyses").json()["sessions"]
        ] == [a]
        assert client.delete(f"/api/analyses/{a}").status_code == 204
        assert client.get("/api/analyses").json() == {"sessions": [], "skipped": 0}


def test_history_ignores_staging_and_keeps_invalid_sessions(tmp_path):
    root = tmp_path / "history"
    root.mkdir()
    (root / ".pair-staging").mkdir()
    broken = root / str(uuid4())
    broken.mkdir()
    (broken / "session.json").write_text("not json")
    incomplete = root / str(uuid4())
    (incomplete / "front" / "results").mkdir(parents=True)
    (incomplete / "front" / "session.json").write_text(
        json.dumps({"analysis_id": incomplete.name})
    )
    (incomplete / "front" / "results" / "report.json").write_text(
        json.dumps({"card_side": "front"})
    )
    with TestClient(create_app(WebSettings(analysis_root=root))) as client:
        assert client.get("/api/analyses").json() == {"sessions": [], "skipped": 2}
        assert client.delete(f"/api/analyses/{incomplete.name}").status_code == 404
        assert client.delete(f"/api/analyses/{broken.name}").status_code == 500
    assert broken.exists() and incomplete.exists() and (root / ".pair-staging").exists()


def test_history_does_not_follow_session_symlinks(tmp_path):
    root = tmp_path / "history"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    identifier = str(uuid4())
    (outside / "session.json").write_text(json.dumps({"analysis_id": identifier}))
    (outside / "results").mkdir()
    (outside / "results" / "report.json").write_text(json.dumps({"card_side": "back"}))
    try:
        (root / identifier).symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Directory symlinks unavailable")
    with TestClient(create_app(WebSettings(analysis_root=root))) as client:
        assert client.get("/api/analyses").json() == {"sessions": [], "skipped": 1}
        assert client.delete(f"/api/analyses/{identifier}").status_code == 404
    assert outside.exists()
