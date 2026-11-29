
import numpy as np

from card_grader.regions import extract_corner_regions


def test_extract_corner_regions():
    image = np.zeros((1000, 800, 3), dtype=np.uint8)
    image[100, 100] = (255, 0, 0)

    matrix = np.array(
        [
            [1, 0, -100],
            [0, 1, -100],
            [0, 0, 1],
        ],
        dtype=float,
    )

    regions = extract_corner_regions(image, matrix)

    assert set(regions) == {
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
    }

    corner = regions["top_left"]

    assert corner.bounds == (88, 88, 201, 201)
    assert corner.image[12, 12].tolist() == [255, 0, 0]
    assert not corner.clipped


def test_region_clipped_at_image_boundary():
    image = np.zeros((880, 630, 3), dtype=np.uint8)

    regions = extract_corner_regions(image, np.eye(3))

    assert all(
        region.clipped for region in regions.values()
    )

    assert regions["top_left"].bounds == (0, 0, 101, 101)
