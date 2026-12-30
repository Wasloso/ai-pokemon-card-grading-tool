from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Pillow handles TIFF directly; the HEIF decoder is supplied by pillow-heif
try:
    from pillow_heif import register_heif_opener
except ModuleNotFoundError as exc:
    if exc.name != "pillow_heif":
        raise
    register_heif_opener = None

if register_heif_opener is not None:
    register_heif_opener()

MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 24_000_000

# Canonical extensions are selected from decoded contents, never upload names
IMAGE_SUFFIXES = {"JPEG": ".jpg", "PNG": ".png", "TIFF": ".tiff", "HEIF": ".heic", "WEBP": ".webp"}
SOURCE_FILENAMES = frozenset(f"source{suffix}" for suffix in IMAGE_SUFFIXES.values())

# Decode a supported still image into an oriented RGB image and its canonical extension
def decode_image_with_suffix(data: bytes) -> tuple[np.ndarray, str]:
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Invalid image size")

    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in IMAGE_SUFFIXES:
                raise ValueError("Unsupported image format")

            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image resolution exceeds limit")

            suffix = IMAGE_SUFFIXES[image.format]
            # New formats must represent one photo, not a document or image sequence.
            if image.format in {"TIFF", "HEIF", "WEBP"} and getattr(image, "n_frames", 1) != 1:
                raise ValueError("Multiple images are not supported; upload one photo per side")

            # The analysis thresholds assume 8-bit RGB. Reject high-bit-depth TIFF
            # instead of silently clipping or applying an arbitrary tone mapping.
            if image.format == "TIFF":
                bits = image.tag_v2.get(258, (1,))
                if isinstance(bits, int):
                    bits = (bits,)
                if any(bit > 8 for bit in bits) or image.mode in {
                    "I", "F", "I;16", "I;16B", "I;16L"
                }:
                    raise ValueError("TIFF must use at most 8 bits per channel")

            image = ImageOps.exif_transpose(image)

            return np.array(image.convert("RGB")), suffix
    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError,
    ) as exc:
        if register_heif_opener is None and data[4:8] == b"ftyp":
            brands = {data[8:12], *(data[i:i + 4] for i in range(16, min(len(data), 256), 4))}
            if (
                brands & {b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1"}
                and not brands & {b"avif", b"avis"}
            ):
                raise ValueError("HEIF decoder unavailable; install pillow-heif") from exc
        raise ValueError("Cannot decode image") from exc


# Keep the existing interface shared by the CLI and analysis pipeline.
def decode_image(data: bytes) -> np.ndarray:
    image, _ = decode_image_with_suffix(data)
    return image


# Load a card image from a local file
def load_image(path: str | Path) -> np.ndarray:
    with Path(path).open("rb") as file:
        return decode_image(file.read(MAX_BYTES + 1))
