import cv2
import numpy as np
import pytest

from card_grader.geometry import rectify_card


def test_rectify_card():
    image = np.zeros(
        (400, 400, 3),
        dtype=np.uint8,
    )

    corners = np.array(
        [
            [70, 50],
            [310, 70],
            [340, 350],
            [50, 330],
        ],
        dtype=np.float32,
    )

    result, matrix = rectify_card(image, corners)

    mapped = cv2.perspectiveTransform(
        corners[None],
        matrix,
    )[0]

    expected = [
        [0, 0],
        [629, 0],
        [629, 879],
        [0, 879],
    ]

    assert result.shape == (880, 630, 3)

    np.testing.assert_allclose(
        mapped,
        expected,
        atol=0.01,
    )


def test_reject_degenerate_corners():
    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        rectify_card(image, np.zeros((4, 2)))
