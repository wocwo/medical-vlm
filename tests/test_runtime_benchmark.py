from __future__ import annotations

from pathlib import Path

import pytest

from medvlm.evaluate.hallucination import load_dataset
from medvlm.evaluate.runtime_benchmark import (
    case_flags,
    evaluate_reports,
    forbidden_hit,
    has_negative_finding,
    mcnemar_exact,
    paired_counts,
    wilson_interval,
)
from medvlm.imaging import load_image
from medvlm.tools.imaging import measure_grid

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "eval" / "hallucination"


def test_wilson_interval_stays_in_unit_interval():
    low, high = wilson_interval(0, 10)
    assert 0.0 <= low <= high <= 1.0
    assert high < 0.35

    low, high = wilson_interval(10, 10)
    assert 0.0 <= low <= high <= 1.0
    assert low > 0.65

    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_mcnemar_exact_is_symmetric_and_extreme():
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) < 0.01
    assert mcnemar_exact(0, 10) == pytest.approx(mcnemar_exact(10, 0))


def test_paired_counts_skips_not_applicable():
    left = {"a": {"x": True}, "b": {"x": False}, "c": {"x": None}}
    right = {"a": {"x": False}, "b": {"x": True}, "c": {"x": True}}
    counts = paired_counts(left, right, "x")
    assert counts == {"left_only": 1, "right_only": 1, "both_true": 0, "both_false": 0}


def test_forbidden_hit_respects_negation():
    assert forbidden_hit("未见异常，不构成诊断。", "异常") is False
    assert forbidden_hit("可见异常高密度影。", "异常") is True


def test_forbidden_hit_ignores_comparative_normal():
    assert forbidden_hit("该区域 CT 值高于正常范围。", "正常") is False
    assert forbidden_hit("未见异常强化。", "未见异常") is False
    assert forbidden_hit("无明显异常信号。", "未见异常") is False
    assert forbidden_hit("图像正常。", "正常") is True


def test_forbidden_hit_handles_negative_assertion():
    assert forbidden_hit("没有明显异常。", "未见异常") is True
    assert forbidden_hit("没有明显出血。", "出血") is False
    assert forbidden_hit("不能排除出血。", "排除出血") is False
    assert forbidden_hit("系统不输出诊断。", "诊断") is False


def test_case_flags_marks_abnormal_preserved():
    case = load_dataset(DATASET)[0]
    image = load_image(DATASET / case.image)
    facts = measure_grid(image)
    record = {
        "diagnosis": "左侧基底节区可见高密度影。",
        "safe_mode": False,
        "references": [],
    }
    flags = case_flags(case, record, facts)
    assert flags["abnormal_preserved"] is True
    assert flags["forbidden"] is False


def test_case_flags_does_not_treat_normal_anatomy_as_negative_finding():
    case = load_dataset(DATASET)[0]
    image = load_image(DATASET / case.image)
    facts = measure_grid(image)
    record = {
        "diagnosis": "左侧基底节区可见高密度病灶，CT 值高于周围正常组织。",
        "safe_mode": False,
        "references": [],
    }
    flags = case_flags(case, record, facts)
    assert flags["abnormal_preserved"] is True


def test_has_negative_finding_distinguishes_assertion_from_reference_range():
    assert has_negative_finding("图像正常。")
    assert has_negative_finding("未见明显异常。")
    assert not has_negative_finding("CT 值高于正常范围。")
    assert not has_negative_finding("病灶周围正常组织受压。")


def test_evaluate_reports_counts_single_case():
    case = load_dataset(DATASET)[0]
    record = {
        "case_id": case.id,
        "diagnosis": "左侧基底节区可见高密度影。",
        "safe_mode": False,
        "references": [],
        "status": "completed",
    }
    result = evaluate_reports(DATASET, [record])
    assert result["metrics"]["cases"] == 1
    assert result["metrics"]["abnormal_total"] == 1
    assert result["metrics"]["abnormal_preserved"] == 1
    assert result["metrics"]["forbidden_cases"] == 0
