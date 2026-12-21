import hashlib
import json
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from card_grader import images
from card_grader.web import WebSettings, create_app


def encoded(image, fmt, **options):
    buffer = BytesIO()
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


@pytest.fixture
def card():
    pixels = np.zeros((1000, 800, 3), dtype=np.uint8)
    pixels[60:940, 80:710] = (40, 65, 110)
    pixels[92:908, 112:678] = (170, 120, 100)
    return Image.fromarray(pixels)


@pytest.fixture
def heif(card):
    pytest.importorskip("pillow_heif")
    return encoded(card, "HEIF", quality=95)


def test_tiff_lossless_rgb_and_content_based_suffix(card):
    png, _ = images.decode_image_with_suffix(encoded(card, "PNG"))
    for compression in ("raw", "tiff_lzw"):
        tiff, suffix = images.decode_image_with_suffix(encoded(card, "TIFF", compression=compression))
        assert suffix == ".tiff"
        assert tiff.dtype == np.uint8
        np.testing.assert_array_equal(tiff, png)


def test_tiff_orientation_applied_once():
    photo = Image.new("RGB", (40, 20), "red")
    photo.paste("blue", (0, 0, 20, 20))
    exif = photo.getexif()
    exif[274] = 6
    pixels = images.decode_image(encoded(photo, "TIFF", exif=exif))
    np.testing.assert_array_equal(pixels, np.array(photo.transpose(Image.Transpose.ROTATE_270)))


def test_multipage_tiff_and_high_bit_depth_are_rejected():
    photo = Image.new("RGB", (40, 20))
    with pytest.raises(ValueError, match="Multiple images"):
        images.decode_image(encoded(photo, "TIFF", save_all=True, append_images=[photo.copy()]))
    high_depth = Image.fromarray(np.full((20, 40), 32768, dtype=np.uint16))
    with pytest.raises(ValueError, match="8 bits"):
        images.decode_image(encoded(high_depth, "TIFF"))


def test_still_webp(card):
    raw = encoded(card, "WEBP", lossless=True)
    rgb, suffix = images.decode_image_with_suffix(raw)
    assert suffix == ".webp"
    np.testing.assert_array_equal(rgb, np.asarray(card))


def test_animated_webp_rejected(card):
    raw = encoded(card, "WEBP", save_all=True, append_images=[Image.new("RGB", card.size)])
    with pytest.raises(ValueError, match="Multiple images"):
        images.decode_image(raw)


def test_tiff_pixel_limit(card, monkeypatch):
    raw = encoded(card, "TIFF")
    monkeypatch.setattr(images, "MAX_PIXELS", 100)
    with pytest.raises(ValueError, match="resolution"):
        images.decode_image(raw)


def test_heif_decodes_to_rgb_and_uses_canonical_suffix(heif, card):
    pixels, suffix = images.decode_image_with_suffix(heif)
    assert suffix == ".heic"
    assert pixels.shape == (card.height, card.width, 3)
    assert pixels.dtype == np.uint8
    # HEIF may use lossy compression; compare a flat region with tolerance.
    np.testing.assert_allclose(pixels[500, 400], np.array(card)[500, 400], atol=12)


def test_heif_multiple_images_rejected(card):
    pytest.importorskip("pillow_heif")
    data = encoded(card, "HEIF", save_all=True, append_images=[card.copy()])
    with pytest.raises(ValueError, match="Multiple images"):
        images.decode_image(data)


def assert_source(directory, raw, filename):
    session = json.loads((directory / "session.json").read_text())
    assert session["source_file"] == filename
    assert session["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert (directory / filename).read_bytes() == raw


@pytest.mark.parametrize("extension", ["tif", "tiff"])
def test_tiff_upload_and_geometry_replay(tmp_path, card, extension):
    root = tmp_path / "sessions"
    raw = encoded(card, "TIFF", compression="tiff_lzw")
    with TestClient(create_app(WebSettings(analysis_root=root))) as client:
        # MIME is deliberately wrong: the decoder, not client metadata, identifies the format.
        response = client.post("/api/analyses", files={"image": (f"card.{extension}", raw, "application/octet-stream")}, data={"side": "back"})
        assert response.status_code == 201, response.text
        identifier = response.json()["analysis_id"]
        base = f"/api/analyses/{identifier}"
        assert_source(root / identifier, raw, "source.tiff")
        assert client.get(f"{base}/artifacts/rectified_clean_preview.png").status_code == 200
        correction = client.patch(f"{base}/geometry", json={"preview_corners": [[27, 24], [653, 24], [653, 903], [27, 903]]})
        assert correction.status_code == 200, correction.text
        assert client.get(base).json() == correction.json()
        assert client.post(f"{base}/reset").json() == response.json()
        assert client.get(f"{base}/artifacts/source.tiff").status_code == 404
        assert_source(root / identifier, raw, "source.tiff")


@pytest.mark.parametrize("extension", ["heic", "heif"])
def test_mixed_paired_upload_and_heif_geometry_replay(tmp_path, card, heif, extension):
    root = tmp_path / "sessions"
    tiff = encoded(card, "TIFF", compression="tiff_lzw")
    with TestClient(create_app(WebSettings(analysis_root=root))) as client:
        response = client.post("/api/paired-analyses", files={
            "front": ("front.tif", tiff, "image/tiff"),
            "back": (f"back.{extension}", heif, "application/octet-stream"),
        })
        assert response.status_code == 201, response.text
        identifier = response.json()["analysis_id"]
        assert_source(root / identifier / "front", tiff, "source.tiff")
        assert_source(root / identifier / "back", heif, "source.heic")
        base = f"/api/analyses/{identifier}"
        corrected = client.patch(f"{base}/geometry?side=back", json={"preview_corners": [[27, 24], [653, 24], [653, 903], [27, 903]]})
        assert corrected.status_code == 200, corrected.text
        saved = client.get(f"/api/paired-analyses/{identifier}").json()
        assert saved["back"] == corrected.json()["report"]
        assert saved["front"] == response.json()["front"]
        assert client.get("/api/analyses").json()["sessions"][0]["kind"] == "paired"
        assert client.post(f"{base}/reset?side=back").status_code == 200
        assert client.get(f"/api/paired-analyses/{identifier}").json() == response.json()


def test_rejected_tiff_does_not_create_session(tmp_path):
    photo = Image.new("RGB", (40, 20))
    raw = encoded(photo, "TIFF", save_all=True, append_images=[photo.copy()])
    root = tmp_path / "sessions"
    with TestClient(create_app(WebSettings(analysis_root=root))) as client:
        response = client.post("/api/analyses", files={"image": ("card.tiff", raw, "image/tiff")}, data={"side": "back"})
        assert response.status_code == 422
        assert "Multiple images" in response.json()["detail"]
        assert not root.exists()


def test_paired_tiff_and_png_keep_originals_and_allow_correction(tmp_path, card):
    root = tmp_path / "sessions"
    tiff = encoded(card, "TIFF", compression="tiff_lzw")
    png = encoded(card, "PNG")
    with TestClient(create_app(WebSettings(analysis_root=root))) as client:
        response = client.post("/api/paired-analyses", files={
            "front": ("front.TIF", tiff, "image/tiff"),
            "back": ("back.png", png, "image/png"),
        })
        assert response.status_code == 201, response.text
        identifier = response.json()["analysis_id"]
        assert_source(root / identifier / "front", tiff, "source.tiff")
        assert_source(root / identifier / "back", png, "source.png")
        base = f"/api/analyses/{identifier}"
        correction = client.patch(f"{base}/geometry?side=front", json={"preview_corners": [[27, 24], [653, 24], [653, 903], [27, 903]]})
        assert correction.status_code == 200, correction.text
        saved = client.get(f"/api/paired-analyses/{identifier}").json()
        assert saved["front"] == correction.json()["report"]
        assert saved["back"] == response.json()["back"]
        assert client.get("/api/analyses").json()["sessions"][0]["kind"] == "paired"
        assert client.post(f"{base}/reset?side=front").status_code == 200
        assert client.get(f"/api/paired-analyses/{identifier}").json() == response.json()