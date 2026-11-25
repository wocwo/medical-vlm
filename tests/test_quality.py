from __future__ import annotations

import numpy as np
from PIL import Image

from medvlm.tools.imaging import assess_quality, measure_grid


def _blank() -> Image.Image:
    return Image.fromarray(np.zeros((128, 128), dtype=np.uint8)).convert("RGB")


def _noise() -> Image.Image:
    rng = np.random.default_rng(3)
    return Image.fromarray(rng.integers(0, 256, (128, 128), dtype=np.uint8)).convert("RGB")


def test_blank_image_refused_as_non_medical():
    assessment = assess_quality(_blank())
    assert assessment.ok is False
    assert assessment.action == "refuse_non_medical"


def test_noise_image_refused_as_non_medical():
    assessment = assess_quality(_noise())
    assert assessment.ok is False
    assert assessment.action == "refuse_non_medical"


def test_ct_phantom_passes_quality(synthetic_image):
    assessment = assess_quality(synthetic_image)
    assert assessment.ok is True
    assert assessment.metrics["std"] > 0.3


def _rings(size: int = 128, period: float = 12.0) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size]
    radius = np.sqrt((yy - (size - 1) / 2) ** 2 + (xx - (size - 1) / 2) ** 2)
    gray = np.clip(0.5 + 0.4 * np.sin(2 * np.pi * radius / period), 0, 1)
    return Image.fromarray((gray * 255).astype(np.uint8)).convert("RGB")


def test_concentric_ring_artifact_is_refused():
    assessment = assess_quality(_rings())
    assert assessment.ok is False
    assert assessment.action == "refuse_quality"
    assert any("环状" in reason for reason in assessment.reasons)


def test_measure_grid_on_blank_is_zero():
    facts = measure_grid(_blank())
    assert all(fact.max_hu == 0 for fact in facts)
    assert all(fact.high_area_mm2 == 0 for fact in facts)
