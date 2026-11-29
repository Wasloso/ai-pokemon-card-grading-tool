
from io import BytesIO

import pytest
from PIL import Image

from card_grader import images


def image_bytes(fmt="PNG", orientation=None):
    image = Image.new("RGB", (20, 10), "red")
    buffer = BytesIO()
    options = {}

    if orientation is not None:
        exif = image.getexif()
        exif[274] = orientation
        options["exif"] = exif.tobytes()

    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


def test_decode_rgb():
    result = images.decode_image(image_bytes())

    assert result.shape == (10, 20, 3)
    assert result[0, 0].tolist() == [255, 0, 0]


def test_exif_orientation():
    result = images.decode_image(image_bytes("JPEG", 6))

    assert result.shape == (20, 10, 3)


@pytest.mark.parametrize(
    "data",
    [b"", b"not an image", image_bytes("GIF")],
)
def test_invalid_image(data):
    with pytest.raises(ValueError):
        images.decode_image(data)


def test_pixel_limit(monkeypatch):
    monkeypatch.setattr(images, "MAX_PIXELS", 100)

    with pytest.raises(ValueError, match="resolution"):
        images.decode_image(image_bytes())


def test_byte_limit(monkeypatch):
    monkeypatch.setattr(images, "MAX_BYTES", 8)

    with pytest.raises(ValueError, match="size"):
        images.decode_image(image_bytes())
