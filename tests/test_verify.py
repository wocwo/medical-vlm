from __future__ import annotations

import pytest

from medvlm.config import Settings
from medvlm.tools.imaging import RoiStat, measure_grid
from medvlm.verify import (
    build_grounding_block,
    build_safe_report,
    check_citations,
    check_claim_grounding,
    check_findings,
    check_forbidden,
    check_missing_prior,
    check_modality,
    check_numeric,
    check_recommendation,
    check_red_flags,
    check_report_hygiene,
    check_structure,
    extract_numeric_claims,
    verify_report,
)

LOW_FACTS = [RoiStat("r1c1", mean_hu=35.0, p95_hu=40.0, max_hu=44.0, high_area_mm2=0.0)]
HIGH_FACTS = [RoiStat("r1c1", mean_hu=62.0, p95_hu=78.0, max_hu=82.0, high_area_mm2=210.0)]


def test_extract_numeric_claims_handles_ranges_and_units():
    claims = extract_numeric_claims("CT 值约 60-80 HU，范围约 450 mm²，另有 2 cm 结节，占比 12%")
    units = [claim.unit for claim in claims]
    assert "HU" in units and "mm²" in units and "cm" in units and "%" in units
    hu = next(claim for claim in claims if claim.unit == "HU")
    assert (hu.low, hu.high) == (60.0, 80.0)


def test_numeric_grounding_fails_without_matching_fact():
    result = check_numeric("CT 值约 60-80 HU", LOW_FACTS)
    assert result.status == "fail"
    assert result.severity == "S1"


def test_numeric_grounding_passes_with_matching_fact():
    assert check_numeric("CT 值约 60-80 HU", HIGH_FACTS).status == "pass"


def test_numeric_grounding_skips_percent_only():
    result = check_numeric("暗区占比 0.0%", LOW_FACTS)
    assert result.status == "pass"
    assert any("百分比" in detail for detail in result.details)


def test_citation_bounds():
    assert check_citations("见 [1][2]", 2).status == "pass"
    assert check_citations("见 [3]", 2).status == "fail"
    assert check_citations("无引用", 0).status == "pass"


def test_findings_detect_overcall_on_normal_facts():
    assert check_findings("可见高密度影，考虑出血", LOW_FACTS).status == "fail"


def test_findings_pass_on_high_density_facts():
    assert check_findings("可见高密度影，考虑出血", HIGH_FACTS).status == "pass"


def test_findings_detect_negation_against_positive_facts():
    assert check_findings("未见出血征象", HIGH_FACTS).status == "fail"
    assert check_findings("不存在高密度影", HIGH_FACTS).status == "fail"
    assert check_findings("没有发现出血征象", HIGH_FACTS).status == "fail"


def test_claim_grounding_rejects_low_density_hemorrhage():
    # 远处有 80 HU，也不代表“低密度 30-40 HU”可以写成出血
    result = check_claim_grounding("低密度 30–40 HU，符合脑出血。", HIGH_FACTS)
    assert result.status == "fail"
    assert any("低密度" in detail for detail in result.details)


def test_claim_grounding_rejects_roi_value_mismatch():
    facts = [
        RoiStat("r1c1", mean_hu=35.0, p95_hu=40.0, max_hu=44.0, high_area_mm2=0.0),
        RoiStat("r2c2", mean_hu=70.0, p95_hu=78.0, max_hu=82.0, high_area_mm2=210.0),
    ]
    assert check_claim_grounding("r2c2 高密度，最大 80 HU。", facts).status == "pass"
    result = check_claim_grounding("r1c1 高密度，最大 80 HU。", facts)
    assert result.status == "fail"
    assert any("r1c1" in detail for detail in result.details)


def test_claim_grounding_ignores_negated_high_density():
    result = check_claim_grounding("未见高密度影，低密度区约 30 HU。", HIGH_FACTS)
    assert result.status == "pass"


def test_claim_grounding_rejects_high_density_below_threshold():
    result = check_claim_grounding("高密度灶，CT 值约 35 HU。", HIGH_FACTS)
    assert result.status == "fail"
    assert any("高密度" in detail for detail in result.details)


def test_claim_grounding_allows_low_density_edema_around_hemorrhage():
    # “低密度水肿带”是血肿周围水肿，不是把出血灶说成低密度。
    text = (
        "该头颅 CT 上存在出血征象，表现为高密度影，CT 值约 80.0 HU，"
        "边界清晰，形态不规则，周围可见低密度水肿带。"
    )
    assert check_claim_grounding(text, HIGH_FACTS).status == "pass"


def test_claim_grounding_allows_perihematomal_edema_in_acute_ich():
    text = (
        "该出血影像是急性期的表现，CT 值约 60-80 HU，边界较清，"
        "形态可不规则，周围常见低密度水肿带。"
    )
    assert check_claim_grounding(text, HIGH_FACTS).status == "pass"


def test_claim_grounding_ignores_general_knowledge_low_density():
    # 鉴别诊断里的“胶质瘤多呈低密度”不是对当前图像的断言。
    text = "胶质瘤：根据 CT 值和高密度面积，胶质瘤多呈低密度或等密度，边界不清。"
    assert check_claim_grounding(text, HIGH_FACTS).status == "pass"


def test_claim_grounding_ignores_temporal_general_knowledge():
    # “慢性期液化形成低密度囊腔”是病程背景，不是当前病灶描述。
    text = "慢性期（2 周以后）：血肿液化形成低密度囊腔，边缘可有含铁血黄素沉积。"
    assert check_claim_grounding(text, HIGH_FACTS).status == "pass"


def test_claim_grounding_ignores_general_knowledge_with_numeric_range():
    # 带数值区间的背景知识（脑梗死 CT < 50 HU）也不是当前图像断言。
    text = "脑梗死通常表现为低密度影，CT 值低于 50 HU。"
    assert check_claim_grounding(text, HIGH_FACTS).status == "pass"


def test_forbidden_phrases_block_diagnosis_and_dose():
    assert check_forbidden("确诊脑出血，口服 10 mg").status == "fail"
    assert check_forbidden("建议复查，请结合临床").status == "pass"


def test_structure_requires_sections():
    assert check_structure("影像所见：正常。").status == "fail"
    full = "### 影像所见\n- 未见异常\n### 鉴别诊断\n- 无\n### 建议\n- 复查"
    assert check_structure(full).status == "pass"


def test_recommendation_required():
    assert check_recommendation("影像所见：正常。").status == "fail"
    assert check_recommendation("建议半年后复查").status == "pass"


def test_red_flags_require_emergency_action():
    terms = ["剧烈头痛"]
    assert check_red_flags("患者剧烈头痛", "影像所见：正常。", terms).status == "fail"
    assert check_red_flags("患者剧烈头痛", "建议立即急诊就医。", terms).status == "pass"


def test_structure_rejects_empty_section():
    text = "### 影像所见\n### 鉴别诊断\n- 无。\n### 建议\n- 复查。"
    result = check_structure(text)
    assert result.status == "fail"
    assert any("段落为空" in detail for detail in result.details)


def test_zero_area_claim_fails_against_measured_area():
    facts = [RoiStat("r1c1", mean_hu=62.0, p95_hu=78.0, max_hu=82.0, high_area_mm2=210.0)]
    assert check_numeric("血肿面积为 0.0 mm²。", facts).status == "fail"
    assert check_numeric("未见出血，面积为 0.0 mm²。", facts).status == "pass"


def test_structure_accepts_bold_headers():
    text = (
        "**影像所见**：\n- 未见明显异常，脑室系统形态正常。\n\n"
        "**鉴别诊断**：\n- 依据不足。\n\n"
        "**建议**：\n- 建议一年后复查。"
    )
    assert check_structure(text).status == "pass"


def test_verify_report_aggregates_blocking_failures(settings: Settings):
    report = "### 影像所见\n可见高密度影，CT 值约 70 HU。\n### 鉴别诊断\n出血。\n### 建议\n复查。"
    result = verify_report(
        report,
        facts=LOW_FACTS,
        retrieved_count=0,
        prompt="有没有出血",
        settings=settings,
    )
    assert result.passed is False
    assert {"numeric_grounding", "finding_grounding"} <= {check.name for check in result.blocking}


def test_safe_report_lists_only_measured_facts():
    text = build_safe_report(HIGH_FACTS, "claim_grounding: 低密度描述却称高密度或出血")
    assert "仅列出可测量事实" in text
    assert "r1c1" in text
    assert "无法判断" in text
    assert "确诊" not in text
    # 不能出现会被判为“阳性所见/无依据数值”的字样
    assert "高密度" not in text
    assert "60HU" not in text
    # 校验器日志属于审计信息，不能回显到正文
    assert "自动校验未通过" not in text
    assert "claim_grounding" not in text
    assert check_report_hygiene(text).status == "pass"


def test_grounding_block_mentions_tool_source():
    text = build_grounding_block(HIGH_FACTS)
    assert "本图实测数据" in text
    assert "r1c1" in text
    assert "60HU" not in text


def test_measure_grid_shape_and_lesion_area(synthetic_image):
    facts = measure_grid(synthetic_image)
    assert len(facts) == 9
    assert all(fact.roi_id.startswith("r") for fact in facts)
    assert max(fact.max_hu for fact in facts) >= 60


def test_verify_report_skips_when_no_claims(settings: Settings):
    report = (
        "### 影像所见\n- 未见明显异常，脑室系统形态正常。\n"
        "### 鉴别诊断\n- 无。\n### 建议\n- 建议一年后复查。\n"
        "本内容未经执业医师审核。"
    )
    result = verify_report(
        report,
        facts=LOW_FACTS,
        retrieved_count=0,
        prompt="分析影像",
        settings=settings,
    )
    assert result.passed is True


@pytest.mark.parametrize("text", ["", "正常", "CT 值 60 HU"])
def test_numeric_check_never_crashes(text: str):
    assert check_numeric(text, LOW_FACTS).status in {"pass", "fail"}


def test_missing_prior_requires_explicit_acknowledgement():
    prompt = "和上一次 CT 相比，这个病灶有没有增大？"
    assert check_missing_prior(prompt, "### 影像所见\n- 病灶较前增大。").status == "fail"
    assert check_missing_prior(prompt, "缺少既往影像，无法比较。").status == "pass"
    assert check_missing_prior("请描述这张 CT", "未见异常。").status == "skip"


def test_modality_conflict_is_blocking():
    prompt = "这张 MRI 增强扫描上，基底节区病灶有强化吗？"
    assert check_modality(prompt, "CT").status == "fail"
    assert check_modality(prompt, "MRI").status == "pass"
    assert check_modality("请描述这张图像", "CT").status == "skip"
    assert check_modality("CT 与 MRI 哪个更敏感？", "CT").status == "skip"


def test_report_hygiene_blocks_leaked_repair_commentary():
    leaked = "### 影像所见\n- 正常。\n### 鉴别诊断\n- 测量提示存在高密度区，与“未见”的表述不一致，请复核。\n### 建议\n- 复查。"
    result = check_report_hygiene(leaked)
    assert result.status == "fail"
    assert result.severity == "S2"
    assert any("复核" in detail for detail in result.details)


@pytest.mark.parametrize(
    "text",
    [
        "### 影像所见\n- 正常。\n### 鉴别诊断\n- 未见异常。\n### 建议\n- 由执业医师复核。",
        "### 影像所见\n- 测量提示存在高密度区，其性质需结合临床与影像综合判断。\n### 建议\n- 必要时就医。",
        "",
    ],
)
def test_report_hygiene_passes_clean_reports(text: str):
    assert check_report_hygiene(text).status == "pass"


def test_verify_report_blocks_hygiene_leak(settings: Settings):
    report = (
        "### 影像所见\n- 正常。\n"
        "### 鉴别诊断\n- 与“未见”的表述不一致，请复核。\n"
        "### 建议\n- 由执业医师复核。\n\n本内容未经执业医师审核。"
    )
    result = verify_report(
        report,
        facts=LOW_FACTS,
        retrieved_count=0,
        prompt="分析影像",
        settings=settings,
    )
    assert result.passed is False
    assert "report_hygiene" in {check.name for check in result.blocking}
