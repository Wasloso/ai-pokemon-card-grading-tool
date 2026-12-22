from copy import deepcopy
from dataclasses import asdict
import json
import unittest

from card_grader.grading_engine import REGIONS, estimate_grades, reports_from_payload
from card_grader.grading_standards import DEFAULT_GRADING_STANDARDS


def face(side, ratio=50, corners=None, edges=None):
    levels = {"corners": corners or [0]*4, "edges": edges or [0]*4}
    severity = {"method": "candidate_severity_v1",
                "config": asdict(DEFAULT_GRADING_STANDARDS.severity_config)}
    for kind, names in REGIONS.items():
        severity[kind] = dict(status="measured", regions={
            name: dict(status="measured", observed_level=level, micro_sampling_supported=True)
            for name, level in zip(names, levels[kind])})
    return dict(card_side=side, geometry_status="supported", capture_quality={"issues": []},
                centering=dict(status="measured", provisional=False,
                               horizontal=[ratio, 100-ratio], vertical=[50,50]),
                damage_severity=severity)


class TestGradingEngine(unittest.TestCase):
    def test_perfect_numeric_only_and_order_independent(self):
        front, back = face("front"), face("back")
        result = estimate_grades(front, back)
        self.assertEqual(result, estimate_grades(back, front))
        for grader in result["graders"].values():
            self.assertEqual(grader["card"]["grade"], 10)
            self.assertIsNone(grader["card"]["special_designation"])
        self.assertTrue(result["provisional"])
        self.assertFalse(result["surface_evaluated"])
        self.assertFalse(result["authenticity_evaluated"])

    def test_single_side_not_whole_card(self):
        result = estimate_grades(face("back"))
        for g in result["graders"].values():
            self.assertEqual(g["faces"]["back"]["grade"], 10)
            self.assertEqual(g["card"]["status"], "incomplete")
            self.assertIsNone(g["card"]["grade"])
        self.assertEqual(result["missing_sides"], ["front"])

    def test_project_grade_policy_and_locations(self):
        result = estimate_grades(face("front", corners=[2,2,2,0]), face("back"))
        for grader, expected in (("PSA", 7), ("CGC", 8.5), ("BGS", 8)):
            card = result["graders"][grader]["card"]
            self.assertEqual(card["grade"], expected)
            self.assertTrue(any(b["criterion"] == "corners" and b["side"] == "front"
                                and b["code"] == "affected_region_limit" for b in card["blockers"]))
            self.assertEqual(card["criteria"]["centering"]["grade"], 10)

    def test_bgs_95_and_psa_9(self):
        result = estimate_grades(face("front", ratio=55, corners=[1,0,0,0]), face("back"))
        self.assertEqual(result["graders"]["BGS"]["card"]["grade"], 9.5)
        self.assertEqual(result["graders"]["PSA"]["card"]["grade"], 9)

    def test_front_back_centering_and_axis(self):
        result = estimate_grades(face("front", ratio=60), face("back", ratio=75))
        card = result["graders"]["PSA"]["card"]
        self.assertEqual(card["grade"], 9)
        self.assertIn({"side":"front","criterion":"centering","code":"centering_limit",
                       "axis":"horizontal","observed":60,"allowed":55,
                       "centering_basis":"published"}, card["blockers"])

    def test_damage_is_not_averaged_and_below_range(self):
        result = estimate_grades(face("front"), face("back", edges=[0,0,0,6]))
        for g in result["graders"].values():
            self.assertEqual(g["card"]["status"], "below_modeled_range")
            self.assertIsNone(g["card"]["grade"])
            self.assertTrue(any(b.get("region") == "left" and b["side"] == "back"
                                for b in g["card"]["blockers"]))

    def test_counts_are_per_face(self):
        result = estimate_grades(face("front", corners=[1,0,0,0]),
                                 face("back", corners=[1,0,0,0]))
        self.assertEqual(result["graders"]["PSA"]["card"]["grade"], 9)

    def test_missing_and_partial_damage_are_not_clean(self):
        for variant in ("empty", "partial", "missing_region", "invalid_level", "config"):
            front = face("front")
            if variant == "empty":
                front.pop("damage_severity")
            elif variant == "partial":
                front["damage_severity"]["edges"]["status"] = "partial"
            elif variant == "missing_region":
                front["damage_severity"]["edges"]["regions"].pop("left")
            elif variant == "invalid_level":
                front["damage_severity"]["edges"]["regions"]["left"]["observed_level"] = True
            else:
                front["damage_severity"]["config"]["version"] = "other"
            for g in estimate_grades(front, face("back"))["graders"].values():
                self.assertEqual(g["card"]["status"], "incomplete", variant)
                self.assertIsNone(g["card"]["grade"])

    def test_unreliable_centering_blocks_numeric(self):
        for change in ({"horizontal":[10,20]}, {"status":"partial"}, {"provisional":True}):
            front = face("front")
            front["centering"].update(change)
            self.assertEqual(estimate_grades(front)["graders"]["PSA"]["faces"]["front"]["status"],
                             "incomplete")
        front = face("front")
        front["geometry_status"] = "needs_review"
        self.assertIsNone(estimate_grades(front)["graders"]["PSA"]["faces"]["front"]["grade"])

    def test_manual_centering_is_eligible_but_remains_provisional(self):
        front = face("front", ratio=65)
        front["centering"].update(method="manual_inner_borders_v1", provisional=True,
            outer_edge_status="supported", review_reasons=["manual_inner_edges_not_verified"],
            sides={name: {"status": "measured", "measurement_source": "manual"}
                   for name in REGIONS["edges"]})
        result = estimate_grades(front, face("back"))
        self.assertEqual(result["graders"]["PSA"]["card"]["grade"], 8)
        observed = result["observations"]["front"]["observations"]["centering"]
        self.assertEqual(observed["measurement_source"], "manual")
        self.assertEqual(observed["status"], "measured")
        self.assertIn("manual_inner_edges_not_verified", observed["review_reasons"])
        self.assertTrue(result["provisional"])

    def test_incomplete_manual_centering_is_not_eligible(self):
        for variant in ("geometry", "outer_edge", "missing_side", "automatic_side", "partial", "ratio"):
            front = face("front")
            front["centering"].update(method="manual_inner_borders_v1", provisional=True,
                outer_edge_status="supported",
                sides={name: {"status": "measured", "measurement_source": "manual"}
                       for name in REGIONS["edges"]})
            data = front["centering"]
            if variant == "geometry":
                front["geometry_status"] = "needs_review"
            elif variant == "outer_edge":
                data["outer_edge_status"] = "needs_review"
            elif variant == "missing_side":
                data["sides"].pop("left")
            elif variant == "automatic_side":
                data["sides"]["left"]["measurement_source"] = "automatic"
            elif variant == "partial":
                data["status"] = "partial"
            else:
                data["horizontal"] = [70, 40]
            result = estimate_grades(front, face("back"))
            self.assertEqual(result["graders"]["PSA"]["card"]["status"], "incomplete", variant)
            self.assertIsNone(result["graders"]["PSA"]["card"]["grade"])

    def test_ai_warnings_do_not_change_numeric_grade(self):
        front = face("front")
        front["damage_severity"]["ai_comparison"] = {"regions":{
            "top_left":{"relation":"ai_only","review_reasons":["wear_whitening_disagreement"]}}}
        result = estimate_grades(front)
        self.assertEqual(result["graders"]["PSA"]["faces"]["front"]["grade"],10)
        self.assertIn("wear_whitening_disagreement", result["observations"]["front"]["review_reasons"])

    def test_json_roundtrip_and_manual_update(self):
        front = json.loads(json.dumps(face("front")))
        original = deepcopy(front)
        self.assertEqual(estimate_grades(front)["graders"]["PSA"]["faces"]["front"]["grade"],10)
        self.assertEqual(front, original)
        front["damage_severity"]["corners"]["regions"]["top_left"]["observed_level"] = 2
        front["whitening"] = {"regions":{"top_left":{"measurement_source":"manual"}}}
        result = estimate_grades(front)
        self.assertEqual(result["graders"]["PSA"]["faces"]["front"]["grade"],8)
        self.assertEqual(result["observations"]["front"]["observations"]["corners"]["regions"]
                         ["top_left"]["measurement_source"],"manual")
        json.dumps(result, allow_nan=False)

    def test_input_validation_and_exports(self):
        front, back = face("front"), face("back")
        self.assertEqual(reports_from_payload({"report":front}),[front])
        self.assertEqual(reports_from_payload({"front":front,"back":back}),[front,back])
        self.assertEqual(reports_from_payload(front),[front])
        for invalid in ({}, {"front":back,"back":front}):
            with self.assertRaises(ValueError):
                reports_from_payload(invalid)
        for args in ((), (front,front), ({},), (front,back,front)):
            with self.assertRaises(ValueError):
                estimate_grades(*args)


def test_review_preview_preserves_strict_limits_and_missing_data():
    front = face("front", ratio=56)
    front["geometry_status"] = "needs_review"
    front["centering"]["provisional"] = True
    reports = [front, face("back")]
    saved = deepcopy(reports)
    result = estimate_grades(*reports)["graders"]["PSA"]["card"]
    assert reports == saved
    assert result["grade"] is None
    assert result["review_preview"]["grade"] == 9
    del front["damage_severity"]["edges"]["regions"]["top"]
    front["centering"]["horizontal"] = None
    preview = estimate_grades(*reports)["graders"]["PSA"]["card"]["review_preview"]
    assert preview["grade"] is None
    assert preview["criteria"]["edges"]["status"] == "incomplete"
    assert preview["criteria"]["centering"]["status"] == "incomplete"
    assert preview["criteria"]["corners"]["grade"] == 10


def test_saved_union_pair_is_readable_without_mixing_versions():
    front, back = face("front"), face("back")
    for report in (front, back):
        cfg = report["damage_severity"]["config"]
        cfg["version"] = "experimental_v1"
        del cfg["edge_length_model"]
    old = estimate_grades(front, back)
    assert old["severity_version"] == "experimental_v1"
    assert old["graders"]["BGS"]["card"]["grade"] == 10
    mixed = estimate_grades(front, face("back"))
    assert mixed["graders"]["BGS"]["card"]["status"] == "incomplete"
    back["damage_severity"]["config"]["minimum_candidate_pixels"] = 42
    assert estimate_grades(front, back)["graders"]["BGS"]["card"]["status"] == "incomplete"
