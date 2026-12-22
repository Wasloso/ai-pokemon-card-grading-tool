import copy
import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from card_grader.analysis import analyze_card
from card_grader.damage_metrics import CORNER_NAMES, EDGE_NAMES, METHOD
from card_grader.damage_severity import assess_damage_severity
from card_grader.severity_config import DEFAULT_SEVERITY_CONFIG, SeverityLimits


def entry(area=0., *, largest=None, length=None, status="measured", coverage=1., pixel=.001):
    return {"damage_metrics": dict(
        method=METHOD, status=status, coverage=coverage,
        damage_area_mm2=area, largest_component_mm2=area if largest is None else largest,
        damaged_length_mm=length, component_count=1 if area else 0,
        max_damage_depth_mm=.2 if area else 0.,
        evaluated_pixel_area_mm2_range=[pixel, pixel], review_reasons=[],
    )}


def report():
    return dict(geometry_status="supported", capture_quality={"issues": []},
                whitening={"regions": {n: entry() for n in CORNER_NAMES}},
                edge_whitening={"regions": {n: entry(length=0.) for n in EDGE_NAMES}})


def corner(result, name="top_left"):
    return result["corners"]["regions"][name]


@pytest.mark.parametrize("area,level", [(0.,0),(.01,1),(.010001,2),(.05,2),(.2,3),(.75,4),(2.,5),(2.001,6)])
def test_inclusive_component_thresholds(area, level):
    r = report()
    r["whitening"]["regions"]["top_left"] = entry(area)
    assert corner(assess_damage_severity(r))["observed_level"] == level


def test_accumulated_area_can_limit_severity():
    r = report()
    r["whitening"]["regions"]["top_left"] = entry(.5, largest=.05)
    m = r["whitening"]["regions"]["top_left"]["damage_metrics"]
    m["component_count"] = 10
    result = corner(assess_damage_severity(r))
    assert result["observed_level"] == 4
    assert result["limiting_metrics"] == ["damage_area_mm2"]


def test_long_thin_edge_defect():
    r = report()
    r["edge_whitening"]["regions"]["right"] = entry(.09, length=4.)
    result = assess_damage_severity(r)["edges"]
    assert result["worst_observed_level"] == 5
    assert result["limiting_regions"] == ["right"]
    assert result["regions"]["right"]["limiting_metrics"] == ["damaged_length_mm"]


def test_missing_or_partial_does_not_imply_clean():
    r = report()
    del r["whitening"]["regions"]["bottom_left"]
    r["whitening"]["regions"]["top_left"] = entry(status="partial", coverage=.5)
    result = assess_damage_severity(r)["corners"]
    assert result["status"] == "partial"
    assert result["candidate_presence"] == "unknown"
    assert result["regions"]["top_left"]["candidate_presence"] == "unknown"
    assert result["regions"]["bottom_left"]["observed_level"] is None
    assert assess_damage_severity({})["corners"]["affected_regions"] is None


def test_no_damage_is_provisional_and_sampling_limited():
    r = report()
    r["whitening"]["regions"]["top_left"] = entry(pixel=.008)
    result = corner(assess_damage_severity(r))
    assert result["status"] == "measured"
    assert result["observed_level"] == 0
    assert result["provisional"] is True
    assert result["micro_sampling_supported"] is False
    assert "micro_sampling_limited" in result["review_reasons"]


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), -1., True])
def test_invalid_metrics_not_zero(value):
    r = report()
    r["whitening"]["regions"]["top_left"]["damage_metrics"]["damage_area_mm2"] = value
    result = corner(assess_damage_severity(r))
    assert result["status"] == "unavailable"
    assert result["observed_level"] is None


def test_inconsistent_component_count_rejected():
    r = report()
    r["whitening"]["regions"]["top_left"]["damage_metrics"]["component_count"] = 2
    assert corner(assess_damage_severity(r))["status"] == "unavailable"


def test_quality_propagation():
    r = report()
    r["geometry_status"] = "needs_review"
    r["capture_quality"]["issues"] = [{"code": "possible_glare"}]
    r["whitening"]["regions"]["top_left"]["review_reasons"] = ["card_boundary_fit_unverified"]
    result = corner(assess_damage_severity(r))
    assert {"outer_geometry_needs_review", "capture_possible_glare", "card_boundary_fit_unverified"} <= set(result["review_reasons"])


def test_ai_comparison_never_changes_severity():
    r = report()
    r["whitening"]["regions"]["top_left"] = entry(.1)
    r["whitening"]["regions"]["top_right"] = entry(.1)
    before = assess_damage_severity(r)
    r["corner_wear"] = dict(task="binary_corner_wear_not_whitening", status="predicted", regions={
        name: dict(status="predicted", prediction=label, worn_probability=p)
        for name, label, p in zip(CORNER_NAMES, ["worn","clean","worn","clean"], [.99,.1,.8,.2])})
    after = assess_damage_severity(r)
    assert before["corners"] == after["corners"]
    assert before["edges"] == after["edges"]
    assert [a["relation"] for a in after["ai_comparison"]["regions"].values()] == [
        "both_indicate_possible_wear", "whitening_only", "ai_only", "neither_indicates_wear"]
    assert after["ai_comparison"]["changes_severity"] is False


def test_ai_only_and_no_whitening_are_not_a_clean_measurement():
    r = report()
    del r["whitening"]
    r["corner_wear"] = dict(task="binary_corner_wear_not_whitening", status="predicted", regions={
        "top_left": dict(status="predicted", prediction="worn", worn_probability=.9)})
    result = assess_damage_severity(r)
    assert result["ai_comparison"]["regions"]["top_left"]["relation"] == "whitening_incomplete_or_unavailable"
    assert result["corners"]["worst_observed_level"] is None
    assert result["ai_comparison"]["status"] == "partial"


def test_invalid_ai_probability():
    r = report()
    r["corner_wear"] = dict(task="binary_corner_wear_not_whitening", status="predicted", regions={
        "top_left": dict(status="predicted", prediction="worn", worn_probability=1.5)})
    assert assess_damage_severity(r)["ai_comparison"]["status"] == "unavailable"


def test_custom_version_and_config_without_input_mutation():
    r = report()
    r["whitening"]["regions"]["top_left"] = entry(.04)
    original = copy.deepcopy(r)
    c = replace(DEFAULT_SEVERITY_CONFIG, version="test_v2", corner=SeverityLimits(
        (.05,.1,.2,.75,2.), (.1,.2,.4,1.5,4.)))
    result = assess_damage_severity(r, c)
    assert result["config"]["version"] == "test_v2"
    assert corner(result)["observed_level"] == 1
    assert corner(assess_damage_severity(r))["observed_level"] == 2
    assert r == original


def test_invalid_thresholds_rejected():
    with pytest.raises(ValueError):
        SeverityLimits((.1,.1,.2,.3,.4), (.1,.2,.3,.4,.5))


def test_pipeline_integration_and_report_persistence(tmp_path):
    image = np.zeros((1000,800,3), dtype=np.uint8)
    image[60:940,80:710] = (40,65,110)
    image[92:908,112:678] = (170,120,100)
    image[68:71,248:254] = 245
    path = tmp_path / "card.png"
    Image.fromarray(image).save(path)
    output = tmp_path / "out"
    r = analyze_card(path, output, side="back", source_corners=[80,60,709,60,709,939,80,939],
                     whitening_enabled=True, edge_whitening=True)
    assert r == json.loads((output / "report.json").read_text())
    severity = r["damage_severity"]
    assert severity["edges"]["regions"]["top"]["observed_level"] > 0
    assert severity["calibrated"] is False
    assert severity["corners"]["expected_regions"] == 4
    assert severity["ai_comparison"]["status"] == "unavailable"


def fragmented(lengths, *, width=.1, area=.02, name="top"):
    data = report()
    item = entry(area * len(lengths), largest=area, length=sum(lengths))
    parts = []
    for length in lengths:
        w, h = (length, width) if name == "top" else (width, length)
        parts.append(dict(length_mm=length, area_mm2=area, max_depth_mm=width,
                          card_bounds_mm=[0., 0., w, h]))
    item["damage_metrics"].update(component_count=len(parts), components=parts,
                                  max_damage_depth_mm=width)
    data["edge_whitening"]["regions"][name] = item
    return data


def edge(data, name="top", config=DEFAULT_SEVERITY_CONFIG):
    return assess_damage_severity(data, config)["edges"]["regions"][name]


def test_distributed_damage_preserves_union_and_limits_adjustment():
    data = fragmented([.4] * 4)
    original = copy.deepcopy(data)
    detected = edge(data)
    assert detected["measurements"]["damaged_length_mm"] == pytest.approx(1.6)
    assert detected["measurements"]["effective_length_mm"] == pytest.approx(.7)
    assert detected["observed_level"] == 3
    assert detected["union_length_level"] == 4
    assert edge(fragmented([1.6]))["observed_level"] == 4
    assert edge(data, config=replace(DEFAULT_SEVERITY_CONFIG, edge_length_model="union"))["observed_level"] == 4
    assert data == original


@pytest.mark.parametrize("name", ["top", "left"])
def test_deep_contiguous_damage_does_not_get_discounted(name):
    assert edge(fragmented([.4] * 4, name=name, width=1.1), name)["observed_level"] == 4


def test_distributed_damage_preserves_other_signals():
    assert edge(fragmented([.84, .4, .35]))["observed_level"] == 4
    assert edge(fragmented([.12] * 11))["observed_level"] == 4
    assert edge(fragmented([.4] * 4, area=.12))["observed_level"] == 4
    data = fragmented([.4] * 4)
    for name in ("left", "right", "bottom"):
        data["edge_whitening"]["regions"][name] = entry(.06, length=.3)
    assert edge(data)["observed_level"] == 4
    assert "all_edges_affected_using_union" in edge(data)["review_reasons"]


@pytest.mark.parametrize("invalid", [None, [], [{}]*4, [{"length_mm": float("nan")}]*4])
def test_unverified_component_detail_keeps_union(invalid):
    data = fragmented([.4] * 4)
    data["edge_whitening"]["regions"]["top"]["damage_metrics"]["components"] = invalid
    assert edge(data)["observed_level"] == 4
    assert "edge_components_unverified_using_union" in edge(data)["review_reasons"]


def test_partial_edge_cannot_receive_adjustment():
    data = fragmented([.4] * 4)
    data["edge_whitening"]["regions"]["top"]["damage_metrics"].update(status="partial", coverage=.8)
    assert edge(data)["status"] == "partial"
    assert edge(data)["observed_level"] == 4
