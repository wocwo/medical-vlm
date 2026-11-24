from __future__ import annotations

from medvlm.config import SafetySettings
from medvlm.safety import (
    REVIEW_NOTICE,
    append_disclaimer,
    build_safety_footer,
    detect_risk_flags,
    merge_flags,
    normalize_output,
)


def test_detect_risk_flags_keeps_order_and_dedupes():
    flags = detect_risk_flags("患者胸痛，伴呼吸困难，胸痛加重", ["呼吸困难", "胸痛", "胸痛"])
    assert flags == ["呼吸困难", "胸痛"]


def test_detect_risk_flags_empty_text():
    assert detect_risk_flags("", ["胸痛"]) == []


def test_merge_flags():
    assert merge_flags(["a", "b"], ["b", "c"]) == ["a", "b", "c"]


def test_append_disclaimer_idempotent():
    settings = SafetySettings()
    once = append_disclaimer("报告正文", settings)
    twice = append_disclaimer(once, settings)
    assert once == twice
    assert settings.disclaimer in once


def test_append_disclaimer_disabled():
    settings = SafetySettings(append_disclaimer=False)
    assert append_disclaimer("报告正文", settings) == "报告正文"


def test_append_disclaimer_empty_text():
    settings = SafetySettings()
    assert append_disclaimer("", settings) == settings.disclaimer


def test_safety_footer_mentions_red_flags_and_review():
    footer = build_safety_footer(SafetySettings(), ["胸痛"])
    assert "胸痛" in footer
    assert "急诊" in footer
    assert REVIEW_NOTICE in footer


def test_safety_footer_without_flags():
    footer = build_safety_footer(SafetySettings(), [])
    assert "危险信号" not in footer
    assert REVIEW_NOTICE in footer


def test_normalize_output_truncates():
    result = normalize_output("a" * 50, max_chars=10)
    assert len(result) == 11
    assert result.endswith("…")


def test_normalize_output_strips_whitespace():
    assert normalize_output("  报告  ") == "报告"
