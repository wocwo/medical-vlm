"""M2 工作流的状态契约。

State 里只放**可序列化**的数据：图片路径、ROI 数值、报告文本、复核决定。
PIL Image、模型对象、RAG 引擎都由节点临时加载，避免 checkpoint 序列化失败。
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

CaseStatus = Literal[
    "running",
    "awaiting_review",
    "completed",
    "refused",
    "rejected",
    "failed",
]

TERMINAL_STATUSES = ("completed", "refused", "rejected", "failed")


class CaseState(TypedDict, total=False):
    # 输入（来自 manifest）
    case_id: str
    patient_id: str
    current_image: str
    prior_image: str | None
    question: str
    modality: str
    current_date: str
    prior_date: str

    # 中间事实（全部是 dict，便于 SQLite checkpoint）
    current_quality: dict[str, Any]
    prior_quality: dict[str, Any]
    current_measure: dict[str, Any]
    prior_measure: dict[str, Any]
    comparison: dict[str, Any]
    rag: dict[str, Any]
    red_flags: dict[str, Any]

    # 输出
    report: str | None
    verification: dict[str, Any] | None
    safe_mode: bool

    # 人工复核
    review_required: bool
    review: dict[str, Any] | None

    # 运行控制
    status: CaseStatus
    attempts: int
    error: str | None


def initial_state(spec: dict[str, Any], *, review: bool, attempts: int) -> CaseState:
    return CaseState(
        case_id=str(spec["case_id"]),
        patient_id=str(spec["patient_id"]),
        current_image=str(spec["current_image"]),
        prior_image=str(spec["prior_image"]) if spec.get("prior_image") else None,
        question=str(spec.get("question") or "请分析这两次影像的变化。"),
        modality=str(spec.get("modality") or "CT"),
        current_date=str(spec.get("current_date") or ""),
        prior_date=str(spec.get("prior_date") or ""),
        review_required=bool(review),
        review=None,
        status="running",
        attempts=attempts,
        error=None,
        safe_mode=False,
    )


def state_result(state: CaseState) -> dict[str, Any]:
    """把 checkpoint state 转成稳定的 JSON 产物，不泄漏内部对象。"""

    keys = (
        "case_id",
        "patient_id",
        "status",
        "report",
        "safe_mode",
        "verification",
        "review",
        "review_required",
        "comparison",
        "current_quality",
        "prior_quality",
        "current_measure",
        "prior_measure",
        "rag",
        "red_flags",
        "attempts",
        "error",
        "current_image",
        "prior_image",
        "question",
        "modality",
    )
    return {key: state.get(key) for key in keys}
