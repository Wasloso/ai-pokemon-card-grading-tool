from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from card_grader.grading_standards import DEFAULT_GRADING_STANDARDS
from card_grader.grading_engine import REGIONS
from card_grader.web import WebSettings, create_app


def _report(side, ratio=50):
    severity = {"method": "candidate_severity_v1",
                "config": asdict(DEFAULT_GRADING_STANDARDS.severity_config)}
    for kind, names in REGIONS.items():
        severity[kind] = {"status": "measured", "regions": {
            name: {"status": "measured", "observed_level": 0, "micro_sampling_supported": True}
            for name in names}}
    return {"card_side": side, "geometry_status": "supported", "capture_quality": {"issues": []},
            "centering": {"status": "measured", "provisional": False,
                          "horizontal": [ratio, 100-ratio], "vertical": [50, 50]},
            "damage_severity": severity}


def _write_snapshot(directory, analysis_id, report, revision=None):
    results = directory / "results" if revision is None else directory / "revisions" / revision / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "report.json").write_text(json.dumps(report), encoding="utf-8")
    session = {"analysis_id": analysis_id}
    if revision is not None:
        session["active_revision"] = revision
    (directory / "session.json").write_text(json.dumps(session), encoding="utf-8")


class TestWebGrades(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.client = TestClient(create_app(WebSettings(analysis_root=self.root)))
        self.addCleanup(self.client.close)

    def test_single_and_original_report_unchanged(self):
        identifier = str(uuid4())
        directory = self.root / identifier
        _write_snapshot(directory, identifier, _report("back"))
        original = (directory / "results" / "report.json").read_bytes()
        response = self.client.get(f"/api/analyses/{identifier}/grades")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.json()["analysis_id"], identifier)
        grade = response.json()["grades"]["graders"]["PSA"]
        self.assertEqual(grade["faces"]["back"]["grade"], 10)
        self.assertIsNone(grade["card"]["grade"])
        self.assertEqual((directory / "results" / "report.json").read_bytes(), original)

    def test_pair_uses_current_revision_and_reset(self):
        identifier = str(uuid4())
        directory = self.root / identifier
        front = _report("front")
        _write_snapshot(directory / "front", identifier, front)
        _write_snapshot(directory / "back", identifier, _report("back"))
        url = f"/api/analyses/{identifier}/grades"
        self.assertEqual(self.client.get(url).json()["grades"]["graders"]["PSA"]["card"]["grade"], 10)
        revision = str(uuid4())
        corrected = _report("front", 65)
        corrected["centering"].update(method="manual_inner_borders_v1", provisional=True,
            outer_edge_status="supported",
            sides={name: {"status": "measured", "measurement_source": "manual"}
                   for name in REGIONS["edges"]})
        _write_snapshot(directory / "front", identifier, corrected, revision)
        current = self.client.get(url).json()["grades"]
        self.assertEqual(current["graders"]["PSA"]["card"]["grade"], 8)
        self.assertIn("manual_inner_edges_not_verified", current["observations"]["front"]["review_reasons"])
        # Exercise the actual reset endpoint, not a fixture rewrite.
        response = self.client.post(f"/api/analyses/{identifier}/reset?side=front")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.client.get(url).json()["grades"]["graders"]["PSA"]["card"]["grade"], 10)

    def test_manual_damage_revision_updates_pair_and_only_selected_side(self):
        identifier = str(uuid4())
        directory = self.root / identifier
        _write_snapshot(directory / "front", identifier, _report("front"))
        back = _report("back")
        _write_snapshot(directory / "back", identifier, back)
        url = f"/api/analyses/{identifier}/grades"
        initial = self.client.get(url).json()["grades"]
        back["damage_severity"]["edges"]["regions"]["left"]["observed_level"] = 2
        back["edge_whitening"] = {"regions": {"left": {"measurement_source": "manual"}}}
        _write_snapshot(directory / "back", identifier, back, str(uuid4()))
        updated = self.client.get(url).json()["grades"]
        self.assertEqual(updated["graders"]["PSA"]["card"]["grade"], 8)
        self.assertEqual(updated["observations"]["front"], initial["observations"]["front"])
        self.assertEqual(updated["observations"]["back"]["observations"]["edges"]["regions"]["left"]
                         ["measurement_source"], "manual")
        self.assertEqual(self.client.post(f"/api/analyses/{identifier}/reset?side=back").status_code, 200)
        self.assertEqual(self.client.get(url).json()["grades"], initial)

    def test_old_report_missing_measurements_returns_incomplete(self):
        identifier = str(uuid4())
        _write_snapshot(self.root / identifier, identifier, {"card_side": "back"})
        response = self.client.get(f"/api/analyses/{identifier}/grades")
        self.assertEqual(response.status_code, 200)
        result = response.json()["grades"]["graders"]["CGC"]["faces"]["back"]
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["grade"])

    def test_unknown_invalid_and_incomplete_pair(self):
        for identifier in ("not-a-uuid", str(uuid4())):
            self.assertEqual(self.client.get(f"/api/analyses/{identifier}/grades").status_code, 404)
        identifier = str(uuid4())
        _write_snapshot(self.root / identifier / "front", identifier, _report("front"))
        self.assertEqual(self.client.get(f"/api/analyses/{identifier}/grades").status_code, 404)


def test_side_previews_and_optional_bgs_comparison(tmp_path):
    client = TestClient(create_app(WebSettings(analysis_root=tmp_path)))
    pair_id = str(uuid4())
    for side in ("front", "back"):
        report = _report(side)
        report["geometry_status"] = "needs_review"
        for kind, names in REGIONS.items():
            section = "whitening" if kind == "corners" else "edge_whitening"
            report[section] = {"regions": {name: dict(
                status="measured", damage_metrics=dict(
                    method="projected_native_pixels_v1", status="measured",
                    analysis_area_mm2=20, evaluated_area_mm2=20, coverage=1,
                    damage_area_mm2=0, damage_ratio=0, largest_component_mm2=0,
                    max_damage_depth_mm=0, component_count=0, damaged_length_mm=0))
                for name in names}}
        uid = str(uuid4())
        _write_snapshot(tmp_path / uid, uid, report)
        _write_snapshot(tmp_path / pair_id / side, pair_id, report)
        grades = client.get(f"/api/analyses/{uid}/grades").json()["grades"]
        assert "bgs_preview" not in grades
        for item in grades["graders"].values():
            assert item["faces"][side]["review_preview"]["grade"] == 10
            assert item["card"]["grade"] is None
    url = f"/api/analyses/{pair_id}/grades"
    grades = client.get(url).json()["grades"]
    assert grades["graders"]["BGS"]["card"]["review_preview"]["grade"] == 10
    assert grades["bgs_preview"] == dict(method="fixed_centering_v1", centering=10,
                                         corners=9, edges=9, grade=9)
    metrics = report["whitening"]["regions"]["top_left"]["damage_metrics"]
    metrics.update(component_count=1, damage_area_mm2=.2, damage_ratio=.01)
    _write_snapshot(tmp_path / pair_id / "back", pair_id, report, str(uuid4()))
    assert client.get(url).json()["grades"]["bgs_preview"]["grade"] == 8.5
    metrics["coverage"] = .9
    _write_snapshot(tmp_path / pair_id / "back", pair_id, report, str(uuid4()))
    assert "bgs_preview" not in client.get(url).json()["grades"]
    client.close()
