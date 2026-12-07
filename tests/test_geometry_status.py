import json

import numpy as np
import pytest
from PIL import Image

from card_grader.cli import main


@pytest.mark.parametrize(
    "left,expected",
    [
        (80, "supported"),
        (86, "needs_review"),
    ],
)
def test_cli_geometry_status(tmp_path, left, expected):
    image = np.zeros((1000, 800, 3), dtype=np.uint8)

    image[60:940, 80:710] = (40, 65, 110)
    image[92:908, 112:678] = (170, 160, 140)

    source = tmp_path / "card.png"
    output = tmp_path / "result"

    Image.fromarray(image).save(source)

    assert main([
        str(source),
        "--output", str(output),
        "--side", "back",
        "--corners",
        str(left), "60",
        "709", "60",
        "709", "939",
        str(left), "939",
        "--whitening",
        "--damage-regions",
    ]) == 0

    report = json.loads(
        (output / "report.json").read_text()
    )

    assert report["edge_quality"]["status"] == expected
    assert report["geometry_status"] == expected
    assert report["centering"]["outer_edge_status"] == expected
    assert report["damage_regions"]["geometry_status"] == expected
    assert report["whitening"]["geometry_status"] == expected

    if expected == "needs_review":
        assert report["centering"]["provisional"] is True
