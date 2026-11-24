"""共享测试夹具。

所有测试都跑在 mock 后端 + 临时索引上：不需要 GPU、不下载权重、彼此隔离。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from medvlm.config import PROJECT_ROOT, Settings


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    s = Settings()
    s.model.backend = "mock"
    s.rag.index_dir = tmp_path / "index"
    s.rag.kb_path = PROJECT_ROOT / "data" / "kb" / "seed_kb.jsonl"
    s.server.concurrency = 2
    s.server.api_key = None
    s.log_level = "WARNING"
    return s.validate()


@pytest.fixture()
def synthetic_image() -> Image.Image:
    image = Image.new("RGB", (96, 96), color=(110, 110, 110))
    draw = ImageDraw.Draw(image)
    draw.ellipse([24, 24, 72, 72], fill=(210, 210, 210), outline=(20, 20, 20))
    return image


@pytest.fixture()
def jpeg_bytes(synthetic_image: Image.Image) -> bytes:
    import io

    buffer = io.BytesIO()
    synthetic_image.save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture()
def pipeline(settings: Settings):
    from medvlm.factory import build_pipeline

    return build_pipeline(settings)
