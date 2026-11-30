
import cv2
import numpy as np
import pytest

from card_grader.geometry import _refine_native_outline


@pytest.mark.parametrize("sigma", [0, 3])
def test_weak_outer_edge_with_strong_inner_frame(sigma):
    image = np.full(
        (600, 650, 3), 100, dtype=np.uint8
    )

    cv2.rectangle(
        image,
        (140, 80),
        (460, 520),
        (140, 140, 140),
        -1,
    )

    cv2.rectangle(
        image,
        (160, 100),
        (440, 500),
        (240, 240, 240),
        -1,
    )

    if sigma:
        image = cv2.GaussianBlur(image, (0, 0), sigma)

    expected = np.array(
        [
            [140, 80],
            [460, 80],
            [460, 520],
            [140, 520],
        ],
        dtype=np.float32,
    )

    coarse = expected + np.array(
        [
            [6, 6],
            [-6, 6],
            [-6, -6],
            [6, -6],
        ],
        dtype=np.float32,
    )

    refined = _refine_native_outline(
        image, coarse, radius=16
    )

    np.testing.assert_allclose(
        refined, expected, atol=2
    )


def test_no_edge_evidence_keeps_outline():
    image = np.zeros(
        (600, 650, 3), dtype=np.uint8
    )

    coarse = np.array(
        [
            [140, 80],
            [460, 80],
            [460, 520],
            [140, 520],
        ],
        dtype=np.float32,
    )

    refined = _refine_native_outline(
        image, coarse, radius=16
    )

    np.testing.assert_allclose(
        refined, coarse, atol=1e-4
    )
