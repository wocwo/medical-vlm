from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from medvlm.imaging import (
    ImageDecodeError,
    ImageTooLargeError,
    decode_image,
    image_fingerprint,
    image_stats,
    load_image,
)


def test_decode_jpeg(jpeg_bytes: bytes):
    image = decode_image(jpeg_bytes)
    assert image.mode == "RGB"
    assert image.size == (96, 96)


def test_decode_png(synthetic_image: Image.Image):
    buffer = io.BytesIO()
    synthetic_image.save(buffer, format="PNG")
    assert decode_image(buffer.getvalue()).size == (96, 96)


def test_reject_non_image():
    with pytest.raises(ImageDecodeError):
        decode_image(b"definitely not an image")


def test_reject_empty():
    with pytest.raises(ImageDecodeError):
        decode_image(b"")


def test_reject_oversized_payload():
    with pytest.raises(ImageTooLargeError):
        decode_image(b"x" * 2048, max_bytes=1024)


def test_downscale_large_image():
    image = Image.new("RGB", (1200, 800), color=(80, 80, 80))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    decoded = decode_image(buffer.getvalue(), max_pixels=10_000)
    assert decoded.size[0] * decoded.size[1] <= 12_000
    assert decoded.size[0] < 1200


def test_reject_dicom_hint():
    data = b"\x00" * 128 + b"DICM" + b"\x00" * 128
    with pytest.raises(ImageDecodeError):
        decode_image(data)


def test_load_image_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "nope.jpg")


def test_load_image_from_disk(tmp_path: Path, synthetic_image: Image.Image):
    path = tmp_path / "ok.png"
    synthetic_image.save(path)
    assert load_image(path).size == (96, 96)


def test_image_stats_and_fingerprint(synthetic_image: Image.Image):
    stats = image_stats(synthetic_image)
    assert 0.0 <= stats["mean"] <= 1.0
    assert stats["width"] == 96
    first = image_fingerprint(synthetic_image)
    assert first == image_fingerprint(synthetic_image)
    other = Image.new("RGB", (96, 96), color=(0, 0, 0))
    assert first != image_fingerprint(other)
