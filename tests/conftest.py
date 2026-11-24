"""共享测试夹具。

所有测试都跑在 mock 后端 + 临时索引上：不需要 GPU、不下载权重、彼此隔离。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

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
    """CT 样 phantom：黑背景 + 颅骨环 + 脑实质噪声 + 脑室 + 高密度病灶。

    不能太“平滑”：质量闸门会把低对比度图判为不可判读，导致测试走拒答分支。
    """

    import numpy as np

    size = 96
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:size, 0:size]
    distance = np.sqrt((xx - 48) ** 2 + (yy - 48) ** 2)

    hu = np.full((size, size), -1000.0, dtype=np.float32)
    head = distance <= 44
    brain = distance <= 40
    hu[head] = 900 + rng.normal(0, 25, head.sum())
    hu[brain] = 35 + rng.normal(0, 3, brain.sum())
    for side in (-1, 1):
        ventricle = ((xx - (48 + side * 6)) / 5) ** 2 + ((yy - 47) / 8) ** 2 <= 1
        hu[ventricle] = 12
    hu[(np.abs(xx - 48) <= 1) & brain] = 55
    lesion = (xx - 64) ** 2 + (yy - 48) ** 2 <= 6**2
    hu[lesion] = 70

    low, high = 0.0, 80.0
    gray = (np.clip(hu, low, high) - low) / (high - low) * 255.0
    return Image.fromarray(gray.astype(np.uint8)).convert("RGB")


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
