import cv2
import numpy as np
import pytest
from card_grader.geometry import detect_card_corners, order_corners, rectify_card


def test_order_corners():
    expected = np.array([[80,50],[250,75],[270,320],[60,300]])
    np.testing.assert_array_equal(order_corners(expected[[2,0,3,1]]), expected)


@pytest.mark.parametrize('scale', [1,4])
def test_detect_card_corners(scale):
    image = np.zeros((400*scale,400*scale,3),dtype=np.uint8)
    expected = np.array([[80,50],[250,75],[270,320],[60,300]])*scale
    cv2.fillConvexPoly(image, expected.astype(np.int32),(220,220,220))
    corners = detect_card_corners(image)
    np.testing.assert_allclose(corners, expected, atol=5*scale)
    rectified,_=rectify_card(image,corners)
    assert rectified.shape==(880,630,3)


def test_no_card():
    with pytest.raises(ValueError, match='No plausible'):
        detect_card_corners(np.zeros((400,400,3),dtype=np.uint8))


def test_dark_low_contrast_horizontal_card():
    image = np.full((420,560,3), 34, dtype=np.uint8)
    cv2.rectangle(image,(125,100),(435,322),(65,65,65),-1)
    points=detect_card_corners(image)
    expected=np.array([[125,100],[435,100],[435,322],[125,322]])
    # Clockwise starting point may differ by 90 degrees on horizontal input.
    error=min(np.max(np.abs(np.roll(points,i,axis=0)-expected)) for i in range(4))
    assert error<=5


def test_rounded_card_outer_boundary():
    image=np.full((420,420,3),25,dtype=np.uint8)
    cv2.rectangle(image,(100,60),(310,360),(175,175,175),-1)
    # Make a rounded outer silhouette (12-pixel corner radius).
    mask=np.zeros((420,420),np.uint8)
    cv2.rectangle(mask,(112,60),(298,360),255,-1)
    cv2.rectangle(mask,(100,72),(310,348),255,-1)
    for p in ((112,72),(298,72),(298,348),(112,348)):
        cv2.circle(mask,p,12,255,-1)
    image[mask==0]=25
    cv2.rectangle(image,(115,75),(295,345),(90,140,210),-1)
    expected=np.array([[100,60],[310,60],[310,360],[100,360]])
    points=detect_card_corners(image)
    np.testing.assert_allclose(points,expected,atol=5)
