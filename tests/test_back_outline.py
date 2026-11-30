import cv2
import numpy as np

from card_grader.geometry import _refine_native_outline


def test_back_refinement_recovers_skewed_top():
    image = np.full((1000, 900, 3), (190, 170, 130), dtype=np.uint8)
    expected = np.array([[180, 160], [680, 160], [680, 860], [180, 860]], dtype=np.float32)
    cv2.fillConvexPoly(image, expected.astype(np.int32), (30, 40, 65))
    cv2.rectangle(image, (210, 190), (650, 830), (100, 110, 130), -1)
    coarse = expected.copy()
    coarse[0, 1] += 35
    coarse[1, 1] -= 15
    refined = _refine_native_outline(image, coarse, 40, back=True)
    np.testing.assert_allclose(refined, expected, atol=2)


def test_back_refinement_preserves_outline_without_evidence():
    image = np.zeros((1000, 900, 3), dtype=np.uint8)
    coarse = np.array([[180, 195], [680, 145], [680, 860], [180, 860]], dtype=np.float32)
    refined = _refine_native_outline(image, coarse, 40, back=True)
    np.testing.assert_allclose(refined, coarse, atol=1e-4)
