import numpy as np
import pytest

from card_grader.border_measurement import BorderProfile, measure_borders
from card_grader.centering import measure_centering


def sample_card(border=(225, 190, 45)):
    image = np.full((880, 630, 3), border, dtype=np.uint8)
    image[25:845, 20:600] = (85, 100, 145)
    return image


def test_shared_engine_does_not_require_blue():
    image = sample_card()
    result = measure_borders(
        image, profile=BorderProfile(), method="synthetic"
    )
    assert result["status"] == "measured"
    np.testing.assert_allclose(result["horizontal"], [40, 60], atol=1.5)
    np.testing.assert_allclose(result["vertical"], [41.67, 58.33], atol=1.5)
    assert measure_centering(image)["status"] == "unavailable"


def test_layout_rejection_skips_side_checks():
    def unexpected_check(rgb):
        pytest.fail("Side check must not run for a rejected layout")

    result = measure_borders(
        sample_card(),
        profile=BorderProfile(),
        method="synthetic",
        layout_check=lambda image: False,
        side_check=unexpected_check,
        rejection_reason="test_layout_rejected",
    )
    assert result["status"] == "unavailable"
    assert result["horizontal"] is None and result["vertical"] is None
    assert all(
        side["reason"] == "test_layout_rejected"
        for side in result["sides"].values()
    )


def test_local_rejection_preserves_other_axis():
    checks = iter((False, True, True, True))
    result = measure_borders(
        sample_card(),
        profile=BorderProfile(),
        method="synthetic",
        side_check=lambda rgb: next(checks),
    )
    assert result["status"] == "partial"
    assert result["sides"]["top"]["reason"] == "border_not_supported"
    assert result["vertical"] is None
    np.testing.assert_allclose(result["horizontal"], [40, 60], atol=1.5)


def test_profile_changes_search_range():
    image = sample_card()
    result = measure_borders(
        image,
        profile=BorderProfile(min_margin=15, max_margin=23),
        method="synthetic",
    )
    assert result["sides"]["left"]["status"] == "measured"
    assert result["sides"]["right"]["status"] == "unavailable"
    assert result["horizontal"] is None


@pytest.mark.parametrize("kwargs", [
    {"min_margin": 5},
    {"max_margin": 9},
    {"min_contrast": 0},
    {"min_coverage": 1.1},
])
def test_invalid_profile(kwargs):
    with pytest.raises(ValueError):
        BorderProfile(**kwargs)


def test_invalid_image_is_rejected_before_layout_check():
    def unexpected_check(image):
        pytest.fail("Invalid image must be rejected before layout check")

    with pytest.raises(ValueError, match="630 x 880"):
        measure_borders(
            np.zeros((10, 10, 3), dtype=np.uint8),
            profile=BorderProfile(),
            method="synthetic",
            layout_check=unexpected_check,
        )
