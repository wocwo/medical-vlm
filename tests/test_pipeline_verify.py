from __future__ import annotations

from medvlm.config import Settings
from medvlm.pipeline import DiagnosisPipeline

GROUNDED_REPORT = """### 影像所见
- 右侧基底节区可见高密度影，CT 值约 70 HU。
### 鉴别诊断
- 考虑脑出血，需结合临床。
### 建议
- 建议急诊处理并复查。"""

HALLUCINATED_REPORT = """### 影像所见
- 可见高密度影，CT 值约 180 HU。
### 鉴别诊断
- 考虑出血。
### 建议
- 建议复查。"""


class FakeModel:
    name = "fake"

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def generate(self, image, prompt, **kwargs) -> str:
        self.calls += 1
        return self.text


def _pipeline(settings: Settings, text: str) -> tuple[DiagnosisPipeline, FakeModel]:
    model = FakeModel(text)
    return DiagnosisPipeline(model=model, rag=None, settings=settings), model


def test_hallucinated_number_triggers_safe_mode(settings: Settings, synthetic_image):
    settings.safety.repair_enabled = False  # 显式关闭修复，验证降级路径仍在
    pipeline, model = _pipeline(settings, HALLUCINATED_REPORT)
    result = pipeline.diagnose(synthetic_image, "有没有出血", use_rag=False)
    assert model.calls == 1
    assert result.safe_mode is True
    assert "仅列出可测量事实" in result.diagnosis
    assert result.verification["passed"] is False
    assert result.facts


def test_hallucination_repaired_without_safe_mode(settings: Settings, synthetic_image):
    pipeline, _ = _pipeline(settings, HALLUCINATED_REPORT)
    result = pipeline.diagnose(synthetic_image, "有没有出血", use_rag=False)
    assert result.repaired is True
    assert result.safe_mode is False
    assert "180 HU" not in result.diagnosis
    assert any(item["check"] == "numeric_grounding" for item in result.repairs)


def test_grounded_report_passes(settings: Settings, synthetic_image):
    pipeline, _ = _pipeline(settings, GROUNDED_REPORT)
    result = pipeline.diagnose(synthetic_image, "有没有出血", use_rag=False)
    assert result.safe_mode is False
    assert result.verification["passed"] is True


def test_blank_image_refused_without_model_call(settings: Settings):
    from PIL import Image

    pipeline, model = _pipeline(settings, GROUNDED_REPORT)
    blank = Image.new("RGB", (128, 128), color=(0, 0, 0))
    result = pipeline.diagnose(blank, "看看这张片子")
    assert model.calls == 0
    assert result.safe_mode is True
    assert result.refusal_reason
    assert "质量检查" in result.diagnosis
    assert result.references == []


def test_verification_can_be_disabled(settings: Settings, synthetic_image):
    settings.safety.verify_enabled = False
    pipeline, _ = _pipeline(settings, HALLUCINATED_REPORT)
    result = pipeline.diagnose(synthetic_image, "有没有出血", use_rag=False)
    assert result.safe_mode is False
    assert result.verification is None
    assert result.facts == []
    assert "本图实测数据" not in result.prompt_used
    assert "180 HU" in result.diagnosis
