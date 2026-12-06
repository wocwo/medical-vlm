"""单图报告的医生复核工作流。

运行时只负责生成草稿；本模块把草稿落到一个可审计的目录，并保证：

* 只有 ``awaiting_review`` 的草稿能被 approve / reject；
* approve 必须留下 reviewer，最终报告写入 ``report.md``；
* reject 不产生最终报告，草稿与拒绝理由保留；
* 同一目录不能重复初始化，避免覆盖上一份审计记录。

这是文件级实现，适合单机/单例演示；多用户、权限、电子签名和数据库审计
留给服务化阶段。
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REVIEW_FILE = "review.json"
DRAFT_FILE = "draft.md"
FINAL_FILE = "report.md"

STATUS_AWAITING = "awaiting_review"
STATUS_APPROVED = "approved"
STATUS_REJECTED = "rejected"
STATUSES = {STATUS_AWAITING, STATUS_APPROVED, STATUS_REJECTED}


class ReviewError(ValueError):
    """复核记录不存在、状态不允许或输入不合法。"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def create_review(
    out_dir: str | Path,
    *,
    report: str,
    image: str,
    prompt: str | None,
    model: str,
    profile: str,
    request_id: str | None = None,
    review_id: str | None = None,
    trace_path: str | None = None,
    facts: list[dict[str, Any]] | None = None,
    verification: dict[str, Any] | None = None,
    safe_mode: bool = False,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """写入 ``draft.md`` 与 ``review.json``，状态为等待复核。

    ``provenance`` 记录草稿从哪来：会话 id、planner、工具步骤、事实键。
    复核台要能回答"这份诊断是谁、用什么工具、在什么会话里生成的"。
    """

    directory = Path(out_dir)
    review_path = directory / REVIEW_FILE
    if review_path.exists():
        raise ReviewError(f"复核记录已存在，拒绝覆盖：{review_path}")
    final_path = directory / FINAL_FILE
    if final_path.exists():
        raise ReviewError(f"目录中已存在最终报告，拒绝混入复核流程：{final_path}")

    text = report.strip()
    if not text:
        raise ReviewError("草稿报告为空，不能进入复核")

    directory.mkdir(parents=True, exist_ok=True)
    (directory / DRAFT_FILE).write_text(text + "\n", encoding="utf-8")

    record: dict[str, Any] = {
        "review_id": review_id or request_id or directory.name,
        "request_id": request_id,
        "status": STATUS_AWAITING,
        "decision": None,
        "image": image,
        "prompt": prompt or "",
        "model": model,
        "profile": profile,
        "created_at": _now(),
        "reviewed_at": None,
        "reviewer": None,
        "note": "",
        "draft_path": DRAFT_FILE,
        "final_path": None,
        "report": text,
        "final_report": None,
        "trace_path": trace_path,
        "facts": facts or [],
        "verification": verification,
        "safe_mode": safe_mode,
        "provenance": provenance or {},
    }
    _write_json(review_path, record)
    return record


def load_review(out_dir: str | Path) -> dict[str, Any]:
    """读取并做最基本的 schema 校验。"""

    review_path = Path(out_dir) / REVIEW_FILE
    if not review_path.exists():
        raise ReviewError(f"找不到复核记录：{review_path}")
    try:
        payload = json.loads(review_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReviewError(f"复核记录不是合法 JSON：{review_path}") from exc
    if not isinstance(payload, dict):
        raise ReviewError("复核记录必须是 JSON 对象")
    if payload.get("status") not in STATUSES:
        raise ReviewError(f"未知复核状态：{payload.get('status')!r}")
    return payload


def _require_awaiting(record: dict[str, Any]) -> None:
    if record.get("status") != STATUS_AWAITING:
        raise ReviewError(
            f"当前状态为 {record.get('status')!r}，只有 {STATUS_AWAITING} 可以复核"
        )


def _validate_reviewer(reviewer: str) -> str:
    value = reviewer.strip()
    if not value:
        raise ReviewError("reviewer 不能为空")
    return value


def approve_review(
    out_dir: str | Path,
    *,
    reviewer: str,
    note: str = "",
    report: str | None = None,
) -> dict[str, Any]:
    """医生通过；可传入修改后的报告文本。"""

    directory = Path(out_dir)
    record = load_review(directory)
    _require_awaiting(record)
    reviewer = _validate_reviewer(reviewer)

    final_report = (report if report is not None else record.get("report", "")).strip()
    if not final_report:
        raise ReviewError("最终报告为空，不能通过复核")

    (directory / FINAL_FILE).write_text(final_report + "\n", encoding="utf-8")
    record.update(
        status=STATUS_APPROVED,
        decision="approve",
        reviewer=reviewer,
        note=note.strip(),
        reviewed_at=_now(),
        final_path=FINAL_FILE,
        final_report=final_report,
    )
    _write_json(directory / REVIEW_FILE, record)
    return record


def reject_review(
    out_dir: str | Path,
    *,
    reviewer: str,
    note: str = "",
) -> dict[str, Any]:
    """医生拒绝；不产生最终报告，保留草稿与理由。"""

    directory = Path(out_dir)
    record = load_review(directory)
    _require_awaiting(record)
    reviewer = _validate_reviewer(reviewer)

    final_path = directory / FINAL_FILE
    if final_path.exists():
        final_path.unlink()
    record.update(
        status=STATUS_REJECTED,
        decision="reject",
        reviewer=reviewer,
        note=note.strip(),
        reviewed_at=_now(),
        final_path=None,
        final_report=None,
    )
    _write_json(directory / REVIEW_FILE, record)
    return record


__all__ = [
    "DRAFT_FILE",
    "FINAL_FILE",
    "REVIEW_FILE",
    "ReviewError",
    "STATUS_APPROVED",
    "STATUS_AWAITING",
    "STATUS_REJECTED",
    "approve_review",
    "create_review",
    "load_review",
    "reject_review",
]
