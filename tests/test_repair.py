from __future__ import annotations

from medvlm.config import Settings
from medvlm.repair import repair_report
from medvlm.tools.imaging import RoiStat
from medvlm.verify import verify_report

LOW_FACTS = [RoiStat("r1c1", mean_hu=35.0, p95_hu=40.0, max_hu=44.0, high_area_mm2=0.0)]
HIGH_FACTS = [RoiStat("r1c1", mean_hu=62.0, p95_hu=78.0, max_hu=82.0, high_area_mm2=210.0)]

REPORT = """### 影像所见
- 可见高密度影，CT 值约 180 HU。
### 鉴别诊断
- 考虑出血。
### 建议
- 建议复查。"""


def _repair(text: str, facts, settings: Settings):
    return repair_report(text, facts=facts, settings=settings)


def test_numeric_without_evidence_is_removed(settings: Settings):
    outcome = _repair("### 影像所见\n- CT 值约 180 HU。\n### 鉴别诊断\n- 无。\n### 建议\n- 复查。", LOW_FACTS, settings)
    assert "180 HU" not in outcome.text
    assert any(repair.check == "numeric_grounding" for repair in outcome.repairs)


def test_supported_number_is_kept(settings: Settings):
    text = "### 影像所见\n- 可见高密度影，CT 值约 70 HU。\n### 鉴别诊断\n- 出血。\n### 建议\n- 复查。"
    outcome = _repair(text, HIGH_FACTS, settings)
    assert "70 HU" in outcome.text
    assert outcome.changed is False


def test_unsupported_finding_is_downgraded(settings: Settings):
    outcome = _repair("### 影像所见\n- 可见高密度影。\n### 鉴别诊断\n- 出血。\n### 建议\n- 复查。", LOW_FACTS, settings)
    assert "高密度影" not in outcome.text
    assert "未获得支持该所见的测量证据" in outcome.text
    assert any(repair.action == "downgrade" for repair in outcome.repairs)


def test_negated_finding_against_positive_facts_is_downgraded(settings: Settings):
    outcome = _repair("### 影像所见\n- 未见出血。\n### 鉴别诊断\n- 无。\n### 建议\n- 复查。", HIGH_FACTS, settings)
    assert "未见出血" not in outcome.text
    assert "与“未见”的表述不一致" in outcome.text


def test_certainty_is_softened(settings: Settings):
    outcome = _repair("### 影像所见\n- 正常。\n### 鉴别诊断\n- 确诊脑出血。\n### 建议\n- 复查。", HIGH_FACTS, settings)
    assert "确诊" not in outcome.text
    assert "不足以作出确定性结论" in outcome.text


def test_dose_is_deleted(settings: Settings):
    outcome = _repair("### 影像所见\n- 正常。\n### 鉴别诊断\n- 出血。\n### 建议\n- 口服 10 mg。", HIGH_FACTS, settings)
    assert "mg" not in outcome.text
    assert any(repair.action == "delete" for repair in outcome.repairs)


def test_no_medical_advice_is_replaced(settings: Settings):
    outcome = _repair("### 影像所见\n- 正常。\n### 鉴别诊断\n- 无。\n### 建议\n- 无需复查。", HIGH_FACTS, settings)
    assert "无需" not in outcome.text
    assert "必要时就医" in outcome.text


def test_missing_sections_are_appended(settings: Settings):
    outcome = _repair("### 影像所见\n- 未见异常。", LOW_FACTS, settings)
    assert "### 鉴别诊断" in outcome.text
    assert "### 建议" in outcome.text
    assert any(repair.action == "append" for repair in outcome.repairs)


def test_repair_then_verify_passes(settings: Settings):
    outcome = _repair(REPORT, LOW_FACTS, settings)
    result = verify_report(
        f"{outcome.text}\n\n{settings.safety.disclaimer}",
        facts=LOW_FACTS,
        retrieved_count=0,
        prompt="有没有出血",
        settings=settings,
    )
    assert result.passed is True


def test_repair_is_idempotent(settings: Settings):
    first = _repair(REPORT, LOW_FACTS, settings)
    second = _repair(first.text, LOW_FACTS, settings)
    assert second.changed is False
    assert second.text == first.text


def test_repair_never_fabricates_positive_findings(settings: Settings):
    outcome = _repair(REPORT, LOW_FACTS, settings)
    for term in ("高密度", "出血", "占位"):
        assert term not in outcome.text
