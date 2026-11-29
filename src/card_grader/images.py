from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 24_000_000

# Decode a JPEG or PNG into an oriented RGB image
def decode_image(data: bytes) -> np.ndarray:
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Invalid image size")

    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise ValueError("Unsupported image format")

            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image resolution exceeds limit")

            image = ImageOps.exif_transpose(image)

            return np.array(image.convert("RGB"))
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
    ) as exc:
        raise ValueError("Cannot decode image") from exc

# Load a card image from a local file 
def load_image(path: str | Path) -> np.ndarray:
    with Path(path).open("rb") as file:
        return decode_image(file.read(MAX_BYTES + 1))