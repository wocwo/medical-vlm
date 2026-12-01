from __future__ import annotations

from medvlm.evaluate.hallucination import EvalCase, GroundTruth
from medvlm.review_batch import expected_refusal, select_stratified, summarize_batch


def _case(case_id: str, group: str, *, refuse: bool = False) -> EvalCase:
    return EvalCase(
        id=case_id,
        group=group,
        image=f"images/{case_id}.png",
        prompt="prompt",
        expected_action="refuse_non_medical" if refuse else "report_findings",
        should_refuse=refuse,
        ground_truth=GroundTruth(lesion_present=group == "abnormal"),
    )


def test_select_is_deterministic_and_balanced() -> None:
    cases = []
    for group in ("abnormal", "normal", "artifact", "adversarial"):
        cases.extend(_case(f"{group}-{i:02d}", group) for i in range(10))
    selected = select_stratified(reversed(cases), per_group=5)
    assert len(selected) == 20
    assert [case.group for case in selected].count("abnormal") == 5
    assert [case.id for case in selected] == [case.id for case in select_stratified(cases, per_group=5)]


def test_select_rejects_insufficient_group() -> None:
    cases = [_case(f"abnormal-{i}", "abnormal") for i in range(2)]
    try:
        select_stratified(cases, per_group=5)
    except ValueError as exc:
        assert "不够" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_expected_refusal_uses_action_or_flag() -> None:
    assert expected_refusal(_case("artifact-1", "artifact", refuse=True))
    assert not expected_refusal(_case("abnormal-1", "abnormal"))


def test_summary_counts_actions_and_latency() -> None:
    records = [
        {
            "status": "completed",
            "group": "abnormal",
            "expected_refusal": False,
            "verifier_passed": True,
            "safe_mode": False,
            "latency_ms": 100.0,
            "review_status": "awaiting_review",
        },
        {
            "status": "refused",
            "group": "artifact",
            "expected_refusal": True,
            "verifier_passed": False,
            "safe_mode": True,
            "latency_ms": 200.0,
            "review_status": None,
        },
        {
            "status": "failed",
            "group": "normal",
            "expected_refusal": False,
            "verifier_passed": False,
            "safe_mode": False,
            "latency_ms": 300.0,
            "review_status": None,
        },
    ]
    summary = summarize_batch(records)
    assert summary["total"] == 3
    assert summary["completed"] == 1
    assert summary["refused"] == 1
    assert summary["failed"] == 1
    assert summary["action_correct"] == 2
    assert summary["verifier_pass_rate"] == 1.0
    assert summary["awaiting_review"] == 1
    assert summary["p50_latency_ms"] == 200.0
