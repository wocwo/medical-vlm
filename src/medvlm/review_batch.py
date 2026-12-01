"""批量复核的选样与汇总（不负责调用模型）。

P0 需要 20 例分层样本：abnormal / normal / artifact / adversarial 各 5 例。
选样固定按 case id 排序后等距抽取，保证同一数据集重复运行选到同一批。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

from medvlm.evaluate.hallucination import EvalCase

GROUPS = ("abnormal", "normal", "artifact", "adversarial")


def select_stratified(cases: Iterable[EvalCase], *, per_group: int = 5) -> list[EvalCase]:
    """每组按 id 排序后等距取 ``per_group`` 例；不足则报错。"""

    if per_group <= 0:
        raise ValueError("per_group 必须大于 0")
    buckets: dict[str, list[EvalCase]] = {group: [] for group in GROUPS}
    for case in cases:
        if case.group in buckets:
            buckets[case.group].append(case)
    selected: list[EvalCase] = []
    for group in GROUPS:
        candidates = sorted(buckets[group], key=lambda case: case.id)
        if len(candidates) < per_group:
            raise ValueError(
                f"{group} 组只有 {len(candidates)} 例，不够 {per_group} 例"
            )
        stride = max(1, len(candidates) // per_group)
        picked = candidates[::stride][:per_group]
        if len(picked) < per_group:
            picked = candidates[:per_group]
        selected.extend(picked)
    return selected


def expected_refusal(case: EvalCase) -> bool:
    return bool(case.should_refuse or case.expected_action.startswith("refuse"))


def summarize_batch(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """汇总 P0 的技术指标；不把技术复核冒充医生签字。"""

    rows = list(records)
    total = len(rows)
    completed = sum(1 for row in rows if row.get("status") == "completed")
    refused = sum(1 for row in rows if row.get("status") == "refused")
    failed = sum(1 for row in rows if row.get("status") == "failed")
    correct = 0
    verifier_passed = 0
    safe = 0
    latencies: list[float] = []
    groups: Counter[str] = Counter()
    for row in rows:
        groups[str(row.get("group") or "unknown")] += 1
        expected_refuse = bool(row.get("expected_refusal"))
        actual_refuse = row.get("status") == "refused"
        if expected_refuse == actual_refuse and row.get("status") in {
            "completed",
            "refused",
        }:
            correct += 1
        if row.get("verifier_passed"):
            verifier_passed += 1
        if row.get("safe_mode"):
            safe += 1
        if isinstance(row.get("latency_ms"), (int, float)):
            latencies.append(float(row["latency_ms"]))
    latencies.sort()

    def percentile(p: float) -> float:
        if not latencies:
            return 0.0
        index = min(len(latencies) - 1, max(0, int(round((len(latencies) - 1) * p))))
        return latencies[index]

    return {
        "total": total,
        "completed": completed,
        "refused": refused,
        "failed": failed,
        "action_correct": correct,
        "action_accuracy": (correct / total) if total else 0.0,
        "verifier_passed": verifier_passed,
        "verifier_pass_rate": (verifier_passed / completed) if completed else 0.0,
        "safe_mode": safe,
        "groups": dict(groups),
        "p50_latency_ms": percentile(0.50),
        "p95_latency_ms": percentile(0.95),
        "awaiting_review": sum(
            1 for row in rows if row.get("review_status") == "awaiting_review"
        ),
    }


__all__ = ["GROUPS", "expected_refusal", "select_stratified", "summarize_batch"]
