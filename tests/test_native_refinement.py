
import cv2
import numpy as np
import pytest

from card_grader.geometry import _refine_native_outline


@pytest.mark.parametrize("sigma", [0, 3])
def test_native_refinement_corrects_inset_outline(sigma):
    image = np.zeros((1000, 1200, 3), dtype=np.uint8)

    cv2.rectangle(
        image,
        (300, 120),
        (800, 820),
        (210, 210, 210),
        -1,
    )

    if sigma:
        image = cv2.GaussianBlur(image, (0, 0), sigma)

    expected = np.array(
        [[300, 120], [800, 120], [800, 820], [300, 820]],
        dtype=np.float32,
    )

    coarse = expected + np.array(
        [[5, 5], [-5, 5], [-5, -5], [5, -5]],
        dtype=np.float32,
    )

    refined = _refine_native_outline(
        image, coarse, radius=12
    )

    np.testing.assert_allclose(
        refined,
        expected,
        atol=2,
    )


def test_native_refinement_preserves_outline_without_edge_evidence():
    image = np.zeros((1000, 1200, 3), dtype=np.uint8)

    coarse = np.array(
        [[300, 120], [800, 120], [800, 820], [300, 820]],
        dtype=np.float32,
    )

    refined = _refine_native_outline(
        image, coarse, radius=12
    )

    np.testing.assert_array_equal(refined, coarse)
