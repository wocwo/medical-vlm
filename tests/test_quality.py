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


def test_measure_grid_on_blank_is_zero():
    facts = measure_grid(_blank())
    assert all(fact.max_hu == 0 for fact in facts)
    assert all(fact.high_area_mm2 == 0 for fact in facts)
