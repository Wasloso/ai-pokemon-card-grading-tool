from copy import deepcopy
import csv
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from card_grader.calibration_dataset import MANIFEST_COLUMNS, compare_bgs, compare_bgs_reports, prepare_dataset
from card_grader.grading_engine import REGIONS
from card_grader.grading_standards import DEFAULT_GRADING_STANDARDS


def face(side, tag="one"):
    severity = dict(method="candidate_severity_v1",
                    config=asdict(DEFAULT_GRADING_STANDARDS.severity_config))
    data = dict(card_side=side, geometry_status="supported", geometry_source="automatic",
                source_tag=tag, capture_quality={"issues": []},
                centering=dict(status="measured", provisional=False,
                               horizontal=[50, 50], vertical=[50, 50]),
                damage_severity=severity)
    for kind, names in REGIONS.items():
        severity[kind] = dict(status="measured", regions={
            name: dict(status="measured", observed_level=0, micro_sampling_supported=True)
            for name in names})
        data["whitening" if kind == "corners" else "edge_whitening"] = dict(
            method="test_detector", regions={
                name: dict(status="measured", candidate_pixels=0,
                           damage_metrics=dict(method="projected_native_pixels_v1",
                                               status="measured", analysis_area_mm2=20,
                                               evaluated_area_mm2=20, coverage=1,
                                               damage_area_mm2=0, damage_ratio=0,
                                               largest_component_mm2=0,
                                               damaged_length_mm=0 if kind == "edges" else None,
                                               max_damage_depth_mm=0, component_count=0,
                                               components=[]))
                for name in names})
    return data


class TestCalibrationDataset(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / "manifest.csv"
        self.output = self.root / "output"

    def write(self, name, data):
        (self.root / name).write_text(json.dumps(data), encoding="utf-8")
        return name

    def row(self, **kwargs):
        return dict(sample_id="sample-1", card_id="card-1", grader="PSA",
                    actual_grade="9", grade_reference="synthetic-test-label",
                    report_path="pair.json", capture_source="slab") | kwargs

    def run_rows(self, *rows, output=None):
        with self.manifest.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return prepare_dataset(self.manifest, output or self.output)

    def read(self, name, output=None):
        with ((output or self.output) / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def pair(self, name="pair.json", tag="one"):
        return self.write(name, {"front": face("front", tag), "back": face("back", tag)})

    def test_paired_export_and_exact_label_preserved(self):
        self.pair()
        summary = self.run_rows(self.row(actual_grade="8.5"))
        card, = self.read("cards.csv")
        self.assertEqual(float(card["actual_grade"]), 8.5)
        self.assertEqual(card["actual_grade_in_project_scale"], "False")
        self.assertEqual(card["baseline_grade"], "10")
        self.assertEqual(float(card["baseline_minus_actual"]), 1.5)
        self.assertEqual(card["measurements_complete"], "True")
        self.assertEqual(summary["region_rows"], 16)
        self.assertFalse(summary["calibrated"])
        self.assertEqual(len(self.read("faces.csv")), 2)

    def test_single_side_missing_metrics_and_zero_are_distinct(self):
        back = face("back")
        back["whitening"]["regions"].pop("top_left")
        self.write("back.json", {"analysis_id": "id", "report": back})
        self.run_rows(self.row(report_path="back.json"))
        card, = self.read("cards.csv")
        self.assertEqual(card["baseline_status"], "incomplete")
        self.assertEqual(card["baseline_grade"], "")
        self.assertEqual(card["measurements_complete"], "False")
        regions = {r["region"]: r for r in self.read("regions.csv")}
        self.assertEqual(regions["top_left"]["damage_area_mm2"], "")
        self.assertEqual(regions["top_right"]["damage_area_mm2"], "0")
        self.assertEqual(regions["top_left"]["metrics_complete"], "False")

    def test_two_separate_reports_manual_snapshot_preserved(self):
        front, back = face("front"), face("back")
        entry = back["whitening"]["regions"]["top_left"]
        old = deepcopy(entry)
        old["candidate_pixels"] = 20
        old["damage_metrics"].update(damage_area_mm2=.2, damage_ratio=.01,
                                     largest_component_mm2=.2, component_count=1)
        entry.update(measurement_source="manual", automatic_measurement=old)
        self.write("front.json", front)
        self.write("back.json", {"report": back})
        summary = self.run_rows(self.row(report_path="back.json", second_report_path="front.json"))
        card, = self.read("cards.csv")
        self.assertEqual(card["edited_measurements"], "True")
        rows = [r for r in self.read("regions.csv") if r["side"] == "back"
                and r["region"] == "top_left"]
        self.assertEqual([r["measurement_variant"] for r in rows], ["effective", "automatic_snapshot"])
        self.assertEqual([float(r["damage_area_mm2"]) for r in rows], [0, .2])
        self.assertEqual(rows[1]["observed_level"], "")
        self.assertEqual(summary["region_rows"], 17)

    def test_partial_is_not_complete_and_lower_grade_not_dropped(self):
        back = face("back")
        back["whitening"]["regions"]["top_left"]["damage_metrics"].update(
            status="partial", coverage=.5, evaluated_area_mm2=10)
        self.write("pair.json", {"front": face("front"), "back": back})
        self.run_rows(self.row(actual_grade="5"))
        card, = self.read("cards.csv")
        self.assertEqual(card["actual_grade"], "5.0")
        self.assertEqual(card["measurements_complete"], "False")

    def test_group_split_shared_and_stable_across_order(self):
        self.pair()
        self.pair("pair2.json", "second")
        a = self.row()
        b = self.row(sample_id="sample-2", report_path="pair2.json", card_id="CARD-1")
        self.run_rows(a, b)
        first = {c["sample_id"]: c["split"] for c in self.read("cards.csv")}
        second_dir = self.root / "output2"
        self.run_rows(b, a, output=second_dir)
        second = {c["sample_id"]: c["split"] for c in self.read("cards.csv", second_dir)}
        self.assertEqual(first, second)
        self.assertEqual(len(set(first.values())), 1)

    def test_explicit_split_propagates_to_group(self):
        self.pair()
        a = self.row(split="test")
        b = self.row(sample_id="sample-2")
        self.run_rows(b, a)
        self.assertEqual({c["split"] for c in self.read("cards.csv")}, {"test"})

    def test_conflicting_groups_duplicate_ids_labels_and_files_rejected(self):
        self.pair()
        a = self.row(split="train")
        for b in (
            self.row(),
            self.row(sample_id="sample-2", split="test"),
            self.row(sample_id="sample-2", actual_grade="8"),
            self.row(sample_id="sample-2", card_id="other"),
        ):
            with self.subTest(row=b), self.assertRaises(ValueError):
                self.run_rows(a, b)
            self.assertFalse(self.output.exists())

    def test_invalid_grade_or_missing_reference_rejected(self):
        self.pair()
        for change in ({"actual_grade": "nan"}, {"actual_grade": "10.5"},
                       {"actual_grade": "8.3"}, {"grade_reference": ""},
                       {"capture_source": "unrecognized"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_rows(self.row(**change))
            self.assertFalse(self.output.exists())

    def test_below_range_baseline_and_bgs_half_grade_policy(self):
        front = face("front")
        front["damage_severity"]["corners"]["regions"]["top_left"]["observed_level"] = 6
        self.write("pair.json", {"front": front, "back": face("back")})
        self.run_rows(self.row(grader="BGS", actual_grade="8.5"))
        card, = self.read("cards.csv")
        self.assertEqual(card["baseline_status"], "below_modeled_range")
        self.assertEqual(card["baseline_grade"], "")
        self.assertEqual(card["baseline_minus_actual"], "")
        self.assertEqual(card["actual_grade_in_project_scale"], "False")

    def test_same_side_rejected_and_output_not_overwritten(self):
        self.write("front.json", face("front"))
        with self.assertRaisesRegex(ValueError, "Duplicate card side"):
            self.run_rows(self.row(report_path="front.json", second_report_path="front.json"))
        self.assertFalse(self.output.exists())
        self.pair()
        self.run_rows(self.row())
        original = (self.output / "cards.csv").read_bytes()
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.run_rows(self.row(actual_grade="10"))
        self.assertEqual((self.output / "cards.csv").read_bytes(), original)


    def test_bgs_preview_separates_labels_and_length_blockers(self):
        front, back = face("front"), face("back")
        front["centering"]["provisional"] = True
        back["damage_severity"]["edges"]["regions"]["top"].update(
            observed_level=4, limiting_metrics=["damaged_length_mm"],
            measurements={"damaged_length_mm": 1.3})
        back["edge_whitening"]["regions"]["top"]["damage_metrics"]["components"] = [
            {"length_mm": .7}, {"length_mm": .6}]
        labels = dict(card_id="BGS_001", grade="7", centering="9.5", corners="8", edges="6")
        row = compare_bgs_reports([back, front], labels)
        self.assertEqual(row["strict_status"], "incomplete")
        self.assertTrue(row["used_review_preview"])
        self.assertEqual(row["card_status"], "below_modeled_range")
        self.assertIsNone(row["edges_delta"])
        self.assertEqual(row["edges_actual"], 6)
        self.assertEqual(row["corners_delta"], 2)
        self.assertIn("back edges top damaged_length_mm", row["below_range_causes"])
        self.assertEqual(json.loads(row["blockers"])[0]["longest_component_mm"], .7)
        other = compare_bgs_reports([front, back], dict(labels, edges="10"))
        self.assertEqual(other["blockers"], row["blockers"])

    def test_bgs_no_estimate_for_missing_side(self):
        labels = dict(card_id="BGS_002", grade="9", centering="9", corners="9", edges="9")
        for reports in ([], [face("front")]):
            row = compare_bgs_reports(reports, labels)
            self.assertEqual(row["card_status"], "incomplete")
            self.assertIsNone(row["corners_delta"])
            self.assertFalse(row["below_range_causes"])

    def test_spearman_ties_and_constant_measurements(self):
        from card_grader.calibration_dataset import _rank_summary
        pairs = [(0, 10), (0, 10), (2, 9), (3, 8), (4, 7)]
        result = _rank_summary(pairs, seed=3, draws=100)
        self.assertAlmostEqual(result["spearman_rho"], -1)
        self.assertEqual(result["n_grade_ge_8_5"], 3)
        self.assertEqual(result, _rank_summary(pairs, seed=3, draws=100))
        self.assertIsNone(_rank_summary([(0, 8), (0, 9), (0, 10)], 1)["spearman_rho"])
        self.assertIsNone(_rank_summary([], 1)["ci95_low"])

    def test_bgs_duplicate_criterion_rejected(self):
        from card_grader.calibration_dataset import analyze_bgs_damage
        self.manifest.write_text("card_id,kind,metrics_complete,subgrade_actual\n"
                                 "A,edges,False,9\na,edges,True,9\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            analyze_bgs_damage(self.manifest, self.output)
        self.assertFalse(self.output.exists())

    def test_bgs_damage_export_preserves_components_and_missing_data(self):
        from unittest.mock import patch
        from card_grader.geometry import CardOutlineNotFoundError

        self.manifest.write_text(
            "card_id,grade,centering,corners,edges,front_path,back_path\n"
            "x,9,9,9,8.5,f.png,b.png\ny,8,9,8,8,ff.png,bb.png\n", encoding="utf-8")
        for path in ("f.png", "b.png", "ff.png", "bb.png"):
            (self.root / path).touch()
        front = face("front")
        front["edge_whitening"]["regions"]["top"]["damage_metrics"].update(
            analysis_area_mm2=40, evaluated_area_mm2=40, damage_area_mm2=2,
            damage_ratio=.05, largest_component_mm2=1.5, max_damage_depth_mm=.3,
            component_count=2, components=[{"length_mm": .7}, {"length_mm": .6}],
            damaged_length_mm=1.1)
        with patch("card_grader.analysis.analyze_card", side_effect=[
                front, face("back"), front, CardOutlineNotFoundError("missing")]):
            compare_bgs(self.manifest, self.root, self.output)
        rows = self.read("bgs_damage.csv")
        self.assertEqual(len(rows), 4)
        values = {(r["card_id"], r["kind"]): r for r in rows}
        edges = values["x", "edges"]
        self.assertEqual(edges["subgrade_actual"], "8.5")
        self.assertEqual(edges["component_count"], "2")
        self.assertEqual(edges["affected_regions"], "1")
        self.assertEqual(edges["longest_component_mm"], "0.7")
        self.assertEqual(edges["damaged_length_mm"], "1.1")
        self.assertAlmostEqual(float(edges["damage_ratio"]), 2 / 180)
        self.assertEqual(values["x", "corners"]["longest_component_mm"], "")
        self.assertEqual(float(edges["back_longest_component_mm"]), 0)
        missing = values["y", "edges"]
        self.assertEqual(missing["front_component_count"], "2")
        self.assertEqual(missing["component_count"], "")
        self.assertEqual(missing["metrics_complete"], "False")
        regions = self.read("bgs_regions.csv")
        self.assertEqual(len(regions), 32)
        self.assertEqual(sum(r["reason"] == "outline_missing" for r in regions), 8)

        from card_grader.calibration_dataset import analyze_bgs_damage
        target = self.root / "stats"
        summary = analyze_bgs_damage(self.output / "bgs_damage.csv", target)
        self.assertEqual(summary["edges"], {"complete": 1, "excluded": 1})
        stats = self.read("bgs_correlations.csv", target)
        self.assertEqual(len(stats), 42)
        self.assertTrue(all(r["n"] == "1" and r["spearman_rho"] == "" for r in stats))
        with self.assertRaisesRegex(ValueError, "new output"):
            analyze_bgs_damage(self.output / "bgs_damage.csv", target)

    def test_front_review_uses_exact_pixels_and_escapes_ids(self):
        from base64 import b64decode
        from io import BytesIO
        from PIL import Image
        from card_grader.front_review import review_items, write_review

        source = self.root / "source.png"
        Image.new("RGB", (120, 120), (20, 50, 100)).save(source)
        mask = Image.new("L", (10, 10))
        for point in [(1, 1), (2, 2), (8, 8)]:
            mask.putpixel(point, 255)
        mask.save(self.root / "mask.png")
        components = [dict(id=1, source_bounds=[41, 31, 43, 33], candidate_pixels=2, area_mm2=.02),
                      dict(id=2, source_bounds=[48, 38, 49, 39], candidate_pixels=1, area_mm2=.01)]
        entry = dict(mask="mask.png", damage_metrics=dict(components=components))
        report = dict(layout_assessment=dict(candidate="yellow"),
                      regions=dict(top_left=dict(bounds=[40, 30, 50, 40])),
                      whitening=dict(regions=dict(top_left=entry)))
        items = list(review_items("<bad>", source, self.root, report))
        self.assertEqual(len(items), 2)
        for item in items:
            with Image.open(BytesIO(b64decode(item["marked"].split(",")[1]))) as im:
                self.assertEqual(dict((rgb, n) for n, rgb in im.getcolors())[(255, 0, 100)],
                                 item["pixels"])
        target = self.root / "review.html"
        write_review(target, items, 1)
        html = target.read_text(encoding="utf-8")
        self.assertNotIn("<bad>", html)
        self.assertIn("&lt;bad&gt;", html)
        components[0]["candidate_pixels"] = 4
        with self.assertRaisesRegex(ValueError, "coordinates"):
            list(review_items("x", source, self.root, report))

    def test_damage_review_preserves_empty_regions_and_native_coordinates(self):
        from card_grader.damage_review import audit_items, write_audit
        from card_grader.edge_regions import extract_edge_regions
        from base64 import b64decode
        from io import BytesIO
        import numpy as np
        from PIL import Image

        rgb = np.full((1000, 800, 3), 90, dtype=np.uint8)
        source = self.root / "source.png"
        Image.fromarray(rgb).save(source)
        matrix = np.array([[1., 0, -80], [0, 1., -60], [0, 0, 1.]])
        edges = extract_edge_regions(rgb, matrix)
        entries = {}
        for name in ("left", "top"):
            band = edges[name].analysis_mask
            mask = np.zeros_like(band, dtype=np.uint8)
            if name == "left":
                y, x = np.argwhere(band)[50]
                mask[y, x] = 255
            Image.fromarray(mask).save(self.root / f"{name}.png")
            entries[name] = dict(status="measured", mask=f"{name}.png",
                                 candidate_pixels=int((mask > 0).sum()), analysis_pixels=int(band.sum()))
        report = dict(card_side="front", homography=matrix.tolist(), layout_assessment={"candidate":"yellow"},
                      edge_whitening=dict(regions=entries), whitening=dict(regions={}))
        items = list(audit_items("</script>", source, self.root, report))
        self.assertEqual(len(items), 2)
        left = next(i for i in items if i["region"] == "left")
        self.assertTrue(left["rotated"])
        with Image.open(BytesIO(b64decode(left["band"].split(",")[1]))) as image:
            yy, xx = np.argwhere(np.asarray(image) == 255)[0]
            self.assertEqual((left["box"][2]-1-yy, left["box"][1]+xx),
                             (left["box"][0]+x, left["box"][1]+y))
        path = self.root / "audit.html"
        write_audit(path, items, 1)
        self.assertEqual(path.read_text(encoding="utf-8").count("</script>"), 1)
        from card_grader.damage_regions import extract_damage_regions
        corners = extract_damage_regions(rgb, matrix)
        report["whitening"]["regions"]["top_left"] = dict(
            status="measured", analysis_pixels=int(corners["top_left"].analysis_mask.sum()))
        outer = list(audit_items("x", source, None, report, boundary=True))
        self.assertEqual(len(outer), 3)
        for item in outer:
            region = {**edges, **corners}[item["region"]]
            with Image.open(BytesIO(b64decode(item["band"].split(",")[1]))) as image:
                codes = np.rot90(np.asarray(image), -int(item["rotated"]))
                np.testing.assert_array_equal(codes == 64, region.boundary_mask & ~region.analysis_mask)
                np.testing.assert_array_equal(codes == 128, region.analysis_mask)
                self.assertEqual(item["pixels"], int((codes == 64).sum()))
        back = dict(report, card_side="back", whitening=dict(regions={}))
        reverse = list(audit_items("x", source, self.root, back, boundary=True))
        self.assertEqual(len(reverse), 2)
        for item in reverse:
            self.assertEqual((item["side"], item["scope"]), ("back", "back_coverage"))
            region = edges[item["region"]]
            with Image.open(BytesIO(b64decode(item["band"].split(",")[1]))) as image:
                codes = np.rot90(np.asarray(image), -int(item["rotated"]))
                np.testing.assert_array_equal(codes == 64, region.boundary_mask & ~region.analysis_mask)
                np.testing.assert_array_equal(codes >= 128, region.analysis_mask)
                self.assertEqual(int((codes == 255).sum()), int(item["region"] == "left"))
        from card_grader.damage_review import export_back_masks
        review = self.root / "back.html"
        write_audit(review, reverse, 1, boundary=True)
        batch = review.read_text(encoding="utf-8").split('const batch="')[1].split('"')[0]
        labels = self.root / "labels.json"
        items = [dict({k: v for k, v in r.items() if k not in ("original", "band")}, answer=None)
                 for r in reverse]
        entry = next(r for r in items if r["region"] == "left")
        box = entry["box"]
        region = edges["left"]
        y1, x1 = map(int, np.argwhere(region.boundary_mask & ~region.analysis_mask)[0])
        entry["answer"] = dict(label="missed", points=[[box[0]+x1, box[1]+y1]], zones=["outside"])
        self.write(labels.name, dict(version=1, batch=batch, items=items))
        folder = self.root / "native"
        export_back_masks(review, labels, folder, hold_out=["x"])
        records = self.read("regions.csv", folder)
        self.assertTrue(all(r["fold"] == "" for r in records))
        row = next(r for r in records if r["region"] == "left")
        with Image.open(folder / row["annotations"]) as image:
            mask = np.asarray(image)
            self.assertEqual(mask[y1, x1], 2)
            self.assertEqual(mask[y, x], 255)
            self.assertEqual(int((mask != 255).sum()), 1)
        entry["answer"]["zones"] = ["inside"]
        self.write(labels.name, dict(version=1, batch=batch, items=items))
        with self.assertRaisesRegex(ValueError, "zone mismatch"):
            export_back_masks(review, labels, self.output)
        self.assertFalse(self.output.exists())
        entries["left"]["candidate_pixels"] = 0
        with self.assertRaisesRegex(ValueError, "mask mismatch"):
            list(audit_items("x", source, self.root, report))

    def test_centering_calibration_keeps_axes_paired_and_holds_out_labels(self):
        from card_grader.centering_calibration import calibrate_centering

        rows = []
        for i in range(10):
            front, back = face("front"), face("back")
            front["centering"]["horizontal"] = [49, 51] if i < 5 else [57, 43]
            front["centering"]["vertical"] = [48, 52]
            back["centering"]["horizontal"] = [55, 45]
            labels = dict(card_id=f"c{i}", grade="9", centering="9.5" if i < 5 else "9",
                          corners="9", edges="9")
            rows.append(compare_bgs_reports([back, front], labels))
        rows.append(compare_bgs_reports([back], dict(labels, card_id="partial")))

        def run(folder):
            with self.manifest.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            return calibrate_centering(self.manifest, folder)

        summary = run(self.output)
        self.assertEqual(summary["front_worst"]["n"], 10)
        self.assertEqual(summary["front_worst"]["mae"], 0)
        self.assertIsNone(summary["back_horizontal"]["spearman_rho"])
        first = self.read("centering_loo.csv")[0]
        self.assertEqual(float(first["front_worst"]), 52)
        self.assertEqual(float(first["back_worst"]), 55)
        self.assertEqual(float(first["mean_of_worst"]), 53.5)
        rows[0].update(centering_actual=7, centering_estimate=8)
        second = self.root / "other"
        run(second)
        for k, v in first.items():
            if k.startswith("loo_") or k == "median_loo":
                self.assertEqual(self.read("centering_loo.csv", second)[0][k], v)
        with self.assertRaises(ValueError):
            run(second)
        for change in ({"front_left_pct": "nan"}, {"front_top_pct": 100}, {"card_id": "C1"}):
            original = rows[0].copy()
            rows[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                run(self.root / "invalid")
            rows[0] = original

    def test_edge_thresholds_are_monotone_with_minimum_support(self):
        from card_grader.edge_calibration import _fit
        pairs = [(0, 10)] * 4 + [(2, 9)] * 4 + [(3, 7)] * 4
        model = _fit(pairs[::-1])
        self.assertEqual([b["grade"] for b in model], [10, 9, 7])
        self.assertEqual([b["max_inclusive"] for b in model], [1, 2.5, None])
        self.assertTrue(all(b["support"] >= 4 for b in model))
        self.assertEqual(len(_fit([(1, grade) for _, grade in pairs])), 1)
        self.assertEqual(len(_fit([(0, 7)] * 4 + [(1, 10)] * 4)), 1)

    def test_edge_calibration_holds_out_card_and_preserves_status(self):
        from card_grader.edge_calibration import calibrate_edges
        header = ("card_id,kind,metrics_complete,complete_regions,subgrade_actual,"
                  "estimate_status,subgrade_estimate,component_count,damaged_length_mm,damage_area_mm2")
        records = [f"c{i},edges,True,8,9,estimated,8,{i},{i},{i}" for i in range(9)]
        records += ["c0,corners,True,8,7,estimated,7,2,,1",
                    "a,edges,False,4,8,incomplete,,,,",
                    "b,edges,True,8,6,below_modeled_range,,15,12,2"]

        def run(folder):
            self.manifest.write_text("\n".join([header] + records), encoding="utf-8")
            return calibrate_edges(self.manifest, folder)

        summary = run(self.output)
        self.assertEqual(summary["loo"]["n"], 9)
        self.assertEqual(summary["loo"]["mae"], 0)
        self.assertEqual(summary["excluded"], {"incomplete": 1, "below_modeled_range": 1})
        original = self.read("edges_loo.csv")[0]
        records[0] = "c0,edges,True,8,7,estimated,10,0,0,0"
        other = self.root / "other"
        run(other)
        changed = self.read("edges_loo.csv", other)[0]
        for field in ("loo", "median_loo", "vote_component_count"):
            self.assertEqual(original[field], changed[field])
        for path in (self.output, other):
            fold = json.loads((path / "edges_thresholds.json").read_text())["folds"][0]
            self.assertEqual(fold["held_out"], "c0")
            self.assertEqual(fold["thresholds"]["component_count"], [
                {"grade": 9, "support": 8, "max_inclusive": None}])
        with self.assertRaises(ValueError):
            run(other)
        records.append(records[0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            run(self.root / "dup")

    def test_corner_calibration_compares_features_and_excludes_non_numeric_results(self):
        from card_grader.edge_calibration import calibrate_corners, predict_corners

        header = ("card_id,kind,metrics_complete,complete_regions,subgrade_actual,"
                  "estimate_status,subgrade_estimate,component_count,affected_regions,damage_ratio")
        records = [f"c{i},corners,True,8,{9 if i < 5 else 8},estimated,8,2,1,"
                   f"{.001 if i < 5 else .003}" for i in range(10)]
        records += ["c0,edges,True,8,10,estimated,9,0,0,0",
                    "a,corners,False,4,8,incomplete,,,,",
                    "b,corners,True,8,7.5,below_modeled_range,,15,6,.006"]

        def run(folder):
            self.manifest.write_text("\n".join([header] + records), encoding="utf-8")
            return calibrate_corners(self.manifest, folder)

        result = run(self.output)
        self.assertEqual(result["loo"]["n"], 10)
        self.assertEqual(result["below_range_actual_ge_7"], 1)
        self.assertEqual(result["by_feature"]["damage_ratio"]["mae"], 0)
        self.assertGreater(result["by_feature"]["affected_regions"]["mae"], 0)
        report = json.loads((self.output / "corners_thresholds.json").read_text())
        model = report["full_fit"]
        limit = model["damage_ratio"][0]["max_inclusive"]
        values = dict(affected_regions=1, component_count=2, damage_ratio=limit)
        self.assertEqual(predict_corners(model, values)[1]["damage_ratio"], 9)
        self.assertEqual(len(self.read("corners_loo.csv")), 10)
        records[0] = "c0,corners,True,8,7,estimated,10,2,1,.001"
        other = self.root / "other"
        run(other)
        alternate = json.loads((other / "corners_thresholds.json").read_text())
        self.assertEqual(report["folds"][0], alternate["folds"][0])
        for bad in ("2,3,.001", "2,1.5,.001", "9,9,.001", "2,1,1.1", "2,1,nan"):
            records[0] = "c0,corners,True,8,7,estimated,10," + bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run(self.root / "invalid")
            self.assertFalse((self.root / "invalid").exists())

    def test_wear_thresholds_hold_out_all_four_corners_and_keep_ties_clean(self):
        from card_grader.wear_audit import _select, threshold_audit

        self.write("summary.json", dict(reserved=["z"], batch="example", model="test",
                                        color_mode="grayscale", threshold=.5))
        rows = []
        for card in "abcz":
            for name, score in zip(REGIONS["corners"], (.8, .5, .2, .1)):
                rows.append(dict(card_id=card, region=name, reserved=card == "z",
                                 worn_probability=score, worn=score > .5, detected=False,
                                 reviewed_wear=False, review="missed" if score >= .5 else "clear"))
        with (self.root / "corners.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report = threshold_audit(self.root, self.output)
        self.assertEqual(report["corners"], 12)
        self.assertEqual(report["original"]["reported_worn"], 3)
        self.assertEqual(report["held_out"]["reported_worn"], 6)
        decisions = self.read("corner_decisions.csv")
        for r in decisions:
            r["score"] = float(r["score"])
        before = _select(decisions, "a")
        for r in decisions:
            if r["card_id"] == "a":
                r["score"] = 1 - r["score"]
        self.assertEqual(_select(decisions, "a"), before)

    def test_nested_damage_selection_excludes_held_out_label(self):
        from card_grader.edge_calibration import compare_measurements

        cards = [dict(card_id=str(i), actual=9 if i < 5 else 8, area=i, count=i % 2)
                 for i in range(10)]
        def held_out():
            result = compare_measurements(cards, ("area", "count"), ("count",))
            return result["folds"][0]
        before = held_out()
        cards[0]["actual"] = 7
        after = held_out()
        for key in ("selected", "nested", "reference", "area", "count"):
            self.assertEqual(before[key], after[key])
        self.assertEqual(before["selected"], "area")
        self.assertEqual(before["nested"], 9)
        cards[1]["card_id"] = "0"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            held_out()

    def test_joint_validation_uses_paired_folds_and_surface_only_for_audit(self):
        from unittest.mock import patch
        from card_grader.bgs_validation import validate_bgs, _combine

        self.assertEqual(_combine([10, 8, 9.5]),
                         dict(minimum=8, limited_uplift=8.5, middle=9.5))
        self.assertEqual(_combine([8, 9, 8])["limited_uplift"], 8)
        header = "card_id,grade,centering,corners,edges,surface,front_path,back_path"
        records = [header]
        for i in range(7):
            for side in "fb":
                (self.root / f"{side}{i}.png").touch()
            records.append(f"c{i},9,9,9,9,7,f{i}.png,b{i}.png")
        self.manifest.write_text("\n".join(records), encoding="utf-8")
        with patch("card_grader.analysis.analyze_card", side_effect=[
                face(side) for _ in range(7) for side in ("front", "back")]):
            compare_bgs(self.manifest, self.root, self.output)
        damage = self.read("bgs_damage.csv")
        def rewrite(entries):
            with (self.output / "bgs_damage.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(damage[0]))
                writer.writeheader()
                writer.writerows(entries)
        rewrite(damage[::-1])
        from card_grader.calibration_dataset import analyze_bgs_damage
        comparison = self.root / "measurements"
        analyze_bgs_damage(self.output / "bgs_damage.csv", comparison, compare=True)
        results = json.loads((comparison / "damage_loo.json").read_text(encoding="utf-8"))
        self.assertEqual(results["edges"]["scores"]["nested"]["mae"], 0)
        self.assertEqual(results["corners"]["scores"]["reference"]["n"], 7)
        self.assertEqual(len(self.read("bgs_correlations.csv", comparison)), 42)
        first = self.root / "joint"
        second = self.root / "joint2"
        result = validate_bgs(self.output, first, metadata=self.manifest)
        self.assertEqual(result["validation"]["minimum"]["n"], 7)
        self.assertEqual(result["validation"]["minimum"]["mae"], 0)
        self.assertEqual(result["surface_diagnostic"]["known"], 7)
        self.assertEqual(validate_bgs(self.output, second)["validation"], result["validation"])
        with self.assertRaises(ValueError):
            validate_bgs(self.output, first)
        rewrite(damage[1:])
        with self.assertRaisesRegex(ValueError, "Missing card"):
            validate_bgs(self.output, self.root / "missing")
        damage[0]["subgrade_actual"] = "8"
        rewrite(damage)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            validate_bgs(self.output, self.root / "conflict")

    def test_joint_audit_never_fills_below_range_or_incomplete_cards(self):
        from card_grader.bgs_validation import _audit, CRITERIA
        cards, tables = {}, {k: {} for k in CRITERIA}
        for i, status in enumerate(("estimated", "estimated", "below_modeled_range", "incomplete")):
            key = str(i)
            row = dict(card_status=status, card_actual="9", card_estimate="8",
                       strict_status="incomplete", used_review_preview="True", below_range_causes="")
            for kind in CRITERIA:
                row[kind + "_actual"] = "9"
                row[kind + "_status"] = status
                if i < 2:
                    tables[kind][key] = 9
            row["centering_estimate"] = "8" if i < 2 else ""
            cards[key] = row
        rows, numeric = _audit(cards, tables)
        self.assertEqual(rows[0]["minimum"], 9)
        self.assertEqual(rows[0]["fixed_minimum"], 8)
        self.assertEqual(rows[0]["fixed_limited_uplift"], 8.5)
        self.assertEqual(len(numeric), 2)
        for row in rows[2:]:
            self.assertIsNone(row["minimum"])
            self.assertIsNone(row["limited_uplift"])
            self.assertIsNone(row["fixed_minimum"])
        del tables["edges"]["0"]
        with self.assertRaisesRegex(ValueError, "Missing held-out"):
            _audit(cards, tables)

    def test_bgs_metadata_guards(self):
        for name in ("front.png", "back.png"):
            (self.root / name).touch()
        header = "card_id,grade,centering,corners,edges,front_path,back_path"
        for record in ("x,9,9,9,9,front.png,front.png", "x,9,9,9,9.3,front.png,back.png",
                       "x,9,,9,9,front.png,back.png"):
            self.manifest.write_text(header + "\n" + record, encoding="utf-8")
            with self.assertRaises(ValueError):
                compare_bgs(self.manifest, self.root, self.output)
            self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
