"""影像输入处理：格式校验、EXIF 纠正、超大图降采样。

医学项目里最常见的线上事故之一，是直接把用户上传的字节丢给 ``Image.open``：
- 动辄几万像素的“解压炸弹”会瞬间吃满内存；
- 带 EXIF 旋转的手机拍照会以错误方向送进模型；
- 非图像文件会抛出难以理解的 PIL 异常。

这里把这三件事集中处理，并给出可区分的异常类型，供 API 映射成 4xx。
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Union

from PIL import Image, ImageOps, UnidentifiedImageError

# 研究原型只接受常见栅格格式；DICOM 由 medvlm.dicom 单独处理
ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "TIFF", "WEBP"}

DEFAULT_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_PIXELS = 25_000_000


class ImageDecodeError(ValueError):
    """无法解码为受支持的图像。"""


class ImageTooLargeError(ImageDecodeError):
    """上传体积超过限制。"""


def decode_image(
    data: bytes,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Image.Image:
    """把字节解码成 RGB 图像；必要时按 ``max_pixels`` 等比缩小。"""

    if not data:
        raise ImageDecodeError("图像内容为空")
    if len(data) > max_bytes:
        raise ImageTooLargeError(f"图像体积 {len(data)} 字节超过上限 {max_bytes} 字节")

    try:
        with Image.open(io.BytesIO(data)) as probe:
            image_format = (probe.format or "").upper()
            if image_format not in ALLOWED_FORMATS:
                raise ImageDecodeError(f"不支持的图像格式: {image_format or 'unknown'}")
            width, height = probe.size
            if width <= 0 or height <= 0:
                raise ImageDecodeError("图像尺寸非法")
            probe.verify()
    except UnidentifiedImageError as exc:
        raise ImageDecodeError("文件不是可识别的图像（DICOM 请使用 /diagnose/dicom 接口）") from exc
    except ImageDecodeError:
        raise
    except Exception as exc:  # PIL 可能抛 OSError/ValueError 等
        raise ImageDecodeError(f"图像校验失败: {exc}") from exc

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:
        raise ImageDecodeError(f"图像解码失败: {exc}") from exc

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    if width * height > max_pixels:
        image = _downscale(image, max_pixels)
    return image


def load_image(
    path: Union[str, Path],
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Image.Image:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"图像不存在: {file_path}")
    return decode_image(file_path.read_bytes(), max_bytes=max_bytes, max_pixels=max_pixels)


def _downscale(image: Image.Image, max_pixels: int) -> Image.Image:
    import math

    width, height = image.size
    scale = math.sqrt(max_pixels / float(width * height))
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def image_fingerprint(image: Image.Image) -> str:
    """稳定的内容指纹，可用于缓存或审计（不含患者信息）。"""

    digest = hashlib.sha256()
    digest.update(f"{image.size[0]}x{image.size[1]}:{image.mode}".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()[:16]


def image_stats(image: Image.Image) -> dict[str, float]:
    """给 mock 后端用的轻量统计量（不依赖 torch）。"""

    import numpy as np

    gray = np.asarray(image.convert("L").resize((64, 64)), dtype=np.float32) / 255.0
    return {
        "width": float(image.size[0]),
        "height": float(image.size[1]),
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "dark_ratio": float((gray < 0.2).mean()),
        "bright_ratio": float((gray > 0.8).mean()),
    }
