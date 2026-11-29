
import cv2
import numpy as np
import pytest

from card_grader.geometry import (
    detect_card_corners,
    order_corners,
    rectify_card,
)


def test_order_corners():
    expected = np.array([
        [80, 50],
        [250, 75],
        [270, 320],
        [60, 300],
    ])

    actual = order_corners(expected[[2, 0, 3, 1]])

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("scale", [1, 4])
def test_detect_card_corners(scale):
    image = np.zeros(
        (400 * scale, 400 * scale, 3),
        dtype=np.uint8,
    )

    expected = np.array([
        [80, 50],
        [250, 75],
        [270, 320],
        [60, 300],
    ]) * scale

    cv2.fillConvexPoly(
        image,
        expected.astype(np.int32),
        (220, 220, 220),
    )

    corners = detect_card_corners(image)

    np.testing.assert_allclose(
        corners,
        expected,
        atol=5 * scale,
    )

    rectified, _ = rectify_card(image, corners)

    assert rectified.shape == (880, 630, 3)


def test_no_card():
    image = np.zeros((400, 400, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="No plausible"):
        detect_card_corners(image)
