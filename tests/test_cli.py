
import json

import cv2
import numpy as np
from PIL import Image

from card_grader.cli import main


def test_cli_saves_geometry(tmp_path):
    image = np.zeros((400, 400, 3), dtype=np.uint8)

    points = np.array([
        [80, 50],
        [250, 75],
        [270, 320],
        [60, 300],
    ])

    cv2.fillConvexPoly(
        image,
        points,
        (220, 220, 220),
    )

    source = tmp_path / "card.png"
    output = tmp_path / "result"

    Image.fromarray(image).save(source)

    assert main([
        str(source),
        "--output",
        str(output),
    ]) == 0

    report = json.loads(
        (output / "report.json").read_text()
    )

    assert len(report["corners"]) == 4
    assert len(report["regions"]) == 4

    assert (output / "outline.png").is_file()
    assert (output / "rectified.png").is_file()

    assert all(
        (output / region["file"]).is_file()
        for region in report["regions"].values()
    )


def test_cli_no_card(tmp_path):
    source = tmp_path / "blank.png"
    output = tmp_path / "result"

    Image.new("RGB", (400, 400)).save(source)

    assert main([
        str(source),
        "--output",
        str(output),
    ]) == 1

    assert not output.exists()
