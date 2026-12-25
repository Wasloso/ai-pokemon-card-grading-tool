import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from card_grader.cli import main
from card_grader.damage_regions import extract_damage_regions
from card_grader.whitening import detect_corner_whitening, draw_whitening


def sample_card(background=230):
    image = np.full((1000, 800, 3), background, dtype=np.uint8)
    y, x = np.ogrid[:880, :630]
    qx = 25 - np.minimum(x, 629 - x)
    qy = 25 - np.minimum(y, 879 - y)
    card = 25 >= np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
    patch = image[60:940, 80:710]
    patch[card] = (42, 63, 115)
    patch[32:848, 32:598] = (220, 220, 220)
    matrix = np.array([[1., 0, -80], [0, 1., -60], [0, 0, 1.]])
    return image, matrix


@pytest.mark.parametrize('background', [0, 230])
def test_clean_corner_ignores_background_and_artwork(background):
    image, matrix = sample_card(background)
    for region in extract_damage_regions(image, matrix).values():
        result = detect_corner_whitening(region)
        assert result.metrics['status'] == 'measured'
        assert result.metrics['whitening_ratio'] == 0
        assert not result.mask.any()


@pytest.mark.parametrize('name', ['top_left', 'top_right', 'bottom_left', 'bottom_right'])
def test_two_components_and_single_pixel_noise(name):
    image, matrix = sample_card()
    region = extract_damage_regions(image, matrix)[name]
    rgb = region.crop.image.copy()
    # Pick two separated clusters well inside the eligible band.
    candidates = np.argwhere(region.analysis_mask & ~region.boundary_mask)
    y, x = candidates[len(candidates)//4]
    y2, x2 = candidates[3*len(candidates)//4]
    expected = np.zeros(region.analysis_mask.shape, bool)
    for yy, xx in [(y, x), (y2, x2)]:
        expected[max(0, yy-2):yy+3, max(0, xx-2):xx+3] = True
    expected &= region.analysis_mask
    rgb[expected] = (205, 205, 205)
    noise = np.argwhere(region.analysis_mask & ~expected)[0]
    rgb[tuple(noise)] = 255
    result = detect_corner_whitening(replace(region, crop=replace(region.crop, image=rgb)))
    np.testing.assert_array_equal(result.mask, expected)
    assert result.metrics['component_count'] == 2
    assert result.metrics['candidate_pixels'] == int(expected.sum())
    assert result.metrics['whitening_ratio'] == pytest.approx(expected.sum()/region.analysis_mask.sum())
    preview = draw_whitening(rgb, result.mask)
    np.testing.assert_array_equal(preview[~expected], rgb[~expected])


def test_monochrome_reference_is_unavailable():
    image, matrix = sample_card()
    image[:] = 150
    result = detect_corner_whitening(extract_damage_regions(image, matrix)['top_left'])
    assert result.metrics['status'] == 'unavailable'
    assert result.metrics['reason'] == 'insufficient_blue_reference'
    assert result.metrics['whitening_ratio'] is None


def test_saturated_highlights_are_not_whitening():
    image, matrix = sample_card()
    region = extract_damage_regions(image, matrix)['top_left']
    rgb = region.crop.image.copy()
    rgb[region.analysis_mask] = (70, 120, 245)
    result = detect_corner_whitening(replace(region, crop=replace(region.crop, image=rgb)))
    assert result.metrics['candidate_pixels'] == 0


def test_cli_optional_analysis(tmp_path):
    image, _ = sample_card()
    image[60:65, 140:147] = 230  # white candidate near nominal boundary
    source = tmp_path / 'card.png'
    Image.fromarray(image).save(source)
    args = [str(source), '--corners', '80', '60', '709', '60', '709', '939', '80', '939', '--side', 'back']
    normal, wear = tmp_path / 'normal', tmp_path / 'wear'
    assert main(args + ['--output', str(normal)]) == 0
    assert main(args + ['--output', str(wear), '--whitening']) == 0
    before = json.loads((normal / 'report.json').read_text())
    after = json.loads((wear / 'report.json').read_text())
    report = after.pop('whitening')
    severity = after.pop('damage_severity')
    assert severity['corners']['worst_observed_level'] > 0
    assert severity['edges']['status'] == 'unavailable'
    assert before == after
    assert report['status'] == 'measured'
    assert report['calibrated'] is False
    top = report['regions']['top_left']
    assert top['candidate_pixels'] == 35
    assert top['provisional']
    assert 'candidates_near_nominal_boundary' in top['review_reasons']
    assert not (wear / 'damage_masks').exists()
    mask = np.array(Image.open(wear / top['mask']))
    assert (mask > 0).sum() == 35


def test_cli_front_not_supported(tmp_path):
    image, _ = sample_card()
    source = tmp_path / 'card.png'
    Image.fromarray(image).save(source)
    out = tmp_path / 'front'
    assert main([str(source), '--output', str(out), '--corners', '80', '60', '709', '60', '709', '939', '80', '939', '--side', 'front', '--whitening']) == 0
    report = json.loads((out / 'report.json').read_text())['whitening']
    assert report['status'] == 'unsupported_layout'
    assert report['regions'] == {}
    assert not (out / 'whitening').exists()


@pytest.mark.parametrize("slab", [False, True])
def test_pale_micro_chip_requires_multiple_pixels(slab):
    image, matrix = sample_card(background=0)
    region = extract_damage_regions(image, matrix)["top_left"]
    rgb = region.crop.image.copy()
    rgb[region.card_mask] = (96, 105, 120)
    inner = region.analysis_mask & ~region.boundary_mask
    y, x = np.argwhere(inner & np.roll(inner, -1, axis=1))[50]
    rgb[y, x] = (186, 198, 215)
    region = replace(region, crop=replace(region.crop, image=rgb))
    assert not detect_corner_whitening(region, version="v2", slab=slab).mask.any()
    rgb[y, x + 1] = rgb[y, x]
    result = detect_corner_whitening(region, version="v2", slab=slab)
    assert result.metrics["micro_candidate_pixels"] == 2


def test_slab_v2_keeps_compact_corner_chip_on_bright_rim():
    image, matrix = sample_card(background=20)
    region = extract_damage_regions(image, matrix)["top_left"]
    rgb = region.crop.image.copy()
    rim = region.boundary_mask & region.analysis_mask
    rgb[rim] = (140, 155, 170)
    y, x = np.where(rim)
    chip = rim & (np.abs(np.indices(rim.shape)[1] - x.max() + 20) <= 1)
    rgb[chip] = 240
    region = replace(region, crop=replace(region.crop, image=rgb))
    result = detect_corner_whitening(region, version="v2", slab=True)
    assert chip.sum() >= 3
    np.testing.assert_array_equal(result.mask, chip)
    assert result.metrics["slab_artifact_excluded_pixels"] > 0
    trace = {}
    replay = detect_corner_whitening(region, version="v2", slab=True, trace=trace)
    np.testing.assert_array_equal(result.mask, replay.mask)
    assert result.metrics == replay.metrics
    assert trace["slab_filter"].sum() == result.metrics["slab_artifact_excluded_pixels"]
    assert not (replay.mask & trace["slab_filter"]).any()


def test_slab_v2_silver_foil_speckles_use_reference_tail():
    image, matrix = sample_card(background=20)
    region = extract_damage_regions(image, matrix)["top_left"]
    rgb = region.crop.image.copy()
    rgb[region.card_mask] = 135
    y, x = np.indices(region.card_mask.shape)
    flecks = (x % 10 < 2) & (y % 10 < 2) & region.card_mask
    rgb[flecks] = 205
    rgb[20:23, 80:83] = 250
    region = replace(region, crop=replace(region.crop, image=rgb))
    result = detect_corner_whitening(region, layout="silver", version="v2", slab=True)
    assert result.metrics["slab_artifact_excluded_pixels"] > 0
    assert result.mask[20:23, 80:83].all()
    assert result.mask.sum() <= 16


def test_sparse_silver_glints_and_an_isolated_white_chip():
    image, matrix = sample_card(background=20)
    region = extract_damage_regions(image, matrix)["top_left"]
    rgb = region.crop.image.copy()
    rgb[region.card_mask] = 125
    y, x = np.indices(region.card_mask.shape)
    flecks = (x % 10 < 2) & (y % 10 < 2) & region.reference_mask
    rgb[flecks] = 170
    # A few reference glints are brighter than the 99th percentile.
    rows, cols = np.nonzero(flecks)
    rgb[rows[:8], cols[:8]] = 210
    rgb[19:22, 50:54] = 208
    rgb[19:22, 80:84] = 250
    region = replace(region, crop=replace(region.crop, image=rgb))
    result = detect_corner_whitening(region, layout="silver", version="v2", slab=True)
    assert result.mask[19:22, 80:84].all()
    assert not result.mask[19:22, 50:54].any()
    assert result.metrics["slab_artifact_excluded_pixels"] >= 12


def test_blue_streak_needs_reference_continuation_and_multiple_interior_fragments():
    from card_grader.whitening import _blue_streaks

    image, matrix = sample_card(background=20)
    region = extract_damage_regions(image, matrix)["top_left"]
    white = region.crop.image.min(axis=2).astype(np.float32)
    y, x = np.indices(white.shape)
    line = (x == 80) & region.card_mask & (region.analysis_mask | region.reference_mask)
    positions = np.flatnonzero((line & region.analysis_mask & ~region.boundary_mask)[:, 80])
    mask = np.zeros_like(line)
    mask[positions[:2], 80] = True
    mask[positions[-2:], 80] = True
    white[line] = 125
    np.testing.assert_array_equal(_blue_streaks(region, mask, white), mask)
    assert not _blue_streaks(region, mask & (y <= positions[1]), white).any()
    white[line & region.reference_mask] = 42
    assert not _blue_streaks(region, mask, white).any()


def test_slab_replay_recovers_compact_and_adjacent_but_rejects_streaks():
    from card_grader.whitening_audit import _recovery_masks

    detected = np.zeros((20, 20), bool)
    detected[2, 2:4] = True
    rejected = np.zeros_like(detected)
    rejected[2, 4] = True
    rejected[6:8, 6:8] = True
    rejected[12, 1:15] = True
    rejected[17, 1:4] = True
    reflection = np.zeros_like(rejected)
    reflection[17, 1:4] = True
    trace = dict(slab_contrast=rejected, slab_filter=rejected, reflection=reflection,
                 delta_l=np.full(rejected.shape, 24.))
    rgb = np.full((*detected.shape, 3), 205, np.uint8)
    before = detected.copy()
    masks = _recovery_masks(rgb, detected, trace)
    assert masks["adjacent"].sum() == 1 and masks["adjacent"][2, 4]
    assert masks["compact"].sum() == 4 and masks["compact"][6:8, 6:8].all()
    assert masks["combined"].sum() == 5
    assert not (masks["combined"] & (detected | reflection)).any()
    assert not masks["combined"][12].any()
    np.testing.assert_array_equal(detected, before)
    trace["delta_l"].fill(0)
    assert not _recovery_masks(rgb, detected, trace)["combined"].any()
