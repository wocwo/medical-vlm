"""校内 pilot 的本地复核台。

这不是医院工作台：没有登录、权限、电子签名和并发锁。它只解决一个具体问题：
让参与 pilot 的同学不用记 CLI，也能按队列看草稿、改稿、approve/reject。

文件仍是 ``review.json`` / ``draft.md`` / ``report.md``；SQLite 只是队列索引。
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Form, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from pydantic import BaseModel

from medvlm.agent.events import EventSource, EventStore, EventType
from medvlm.auth import User
from medvlm.config import Settings
from medvlm.doctor_sim import (
    DoctorSimError,
    build_client,
    generate_review,
    load_simulated_review,
    write_simulated_review,
)
from medvlm.review import approve_review, load_review, reject_review
from medvlm.review_store import ReviewStore, ReviewStoreError
from medvlm.server.auth_api import require_doctor
from medvlm.storage import connect

_STATUSES = ("awaiting_review", "approved", "rejected")
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value))


_SCORE_LABELS = {
    "accuracy": "准确性",
    "evidence": "证据",
    "completeness": "完整性",
    "actionability": "可执行性",
}


def _record_review_decision(
    settings: Settings,
    record: dict[str, Any],
    *,
    decision: str,
    reviewer: str,
    note: str,
    review_id: str,
) -> None:
    """把复核结论写进产生这份草稿的 Agent 会话。

    事件流是审计的唯一事实来源；复核决定如果只落 SQLite，会话重放时就看不出
    医生后来是同意还是否掉了这版报告。
    """

    provenance = record.get("provenance") or {}
    session_id = str(provenance.get("session_id") or "")
    if not session_id:
        return
    root = Path(settings.workflow.review_db_path).parent / "agent_sessions"
    store = EventStore(root)
    if not store.session_dir(session_id).is_dir():
        return
    store.append(
        session_id,
        EventType.USER_DECISION,
        EventSource.REVIEWER,
        {
            "decision": decision,
            "reviewer": reviewer,
            "note": note,
            "review_id": review_id,
            "source": "pilot",
        },
    )


def _simulated_review_card(
    review_id: str,
    simulated: dict[str, Any] | None,
    *,
    error: str = "",
) -> str:
    """渲染 DeepSeek 模拟短评；没有 sidecar 时给一个显式生成按钮。"""

    head = '<div class="card sim"><h2>DeepSeek 模拟医生短评</h2>'
    synthetic = (
        '<p><span class="badge">合成评审 · 非真实医生</span> '
        '<span class="badge">不构成临床验证</span></p>'
    )
    if error:
        return (
            head
            + synthetic
            + f'<p class="warn">模拟短评读取失败：{_e(error)}</p>'
            + "</div>"
        )
    if not simulated:
        return (
            head
            + synthetic
            + '<p class="meta">生成时只发送报告文本、工具事实与校验结果，不上传原始影像；'
            "短评用于研究评估，不进入病历，也不代替医生签字。</p>"
            + f'<form method="post" action="/pilot/{_e(review_id)}/simulate-review">'
            + '<button type="submit">生成模拟医生短评（DeepSeek）</button></form>'
            + "</div>"
        )

    decision = str(simulated.get("decision") or "-")
    decision_label = {"approve": "可进入签字", "revise": "需退改", "reject": "不可用"}.get(
        decision, decision
    )
    scores = simulated.get("scores") or {}
    score_html = "".join(
        f'<span class="score">{_e(_SCORE_LABELS.get(key, key))} '
        f'<b>{_e(scores.get(key, "-"))}</b>/5</span>'
        for key in _SCORE_LABELS
    )
    override = "是" if simulated.get("would_override") is True else "否"
    comment = _e(simulated.get("short_comment") or "-")
    issue = _e(simulated.get("main_issue") or "-")
    confidence = simulated.get("confidence")
    confidence_text = f"{float(confidence):.2f}" if isinstance(confidence, (int, float)) else "-"
    return (
        head
        + synthetic
        + f'<p><span class="badge">{_e(decision_label)}</span> '
        f'<span class="badge">置信度 {_e(confidence_text)}</span> '
        f'<span class="badge">建议覆盖 AI 草稿：{_e(override)}</span></p>'
        + f'<p class="comment">“{comment}”</p>'
        + f"<p><b>主要问题</b> {issue}</p>"
        + f'<div class="scores">{score_html}</div>'
        + f'<p class="meta">模型 {_e(simulated.get("model") or "-")} · '
        f'角色 {_e(simulated.get("reviewer_role") or "模拟放射科主治医师")} · '
        f'生成于 {_e(simulated.get("generated_at") or "-")} · '
        f'rubric {_e(simulated.get("rubric_version") or "-")}</p>'
        + "</div>"
    )


def _provenance_card(record: dict[str, Any]) -> str:
    """草稿来源：会话、planner、工具步骤、事实键。没有记录就直说没有。"""

    provenance = record.get("provenance") or {}
    if not provenance:
        return (
            '<div class="card"><h2>草稿来源</h2>'
            f'<p>这条记录没有来源字段（0.19.0 之前的记录）· '
            f'模型 {_e(record.get("model") or "-")} · '
            f'配置 {_e(record.get("profile") or "-")}</p>'
            f'<p class="meta">trace：{_e(record.get("trace_path") or "-")}</p></div>'
        )

    session_id = provenance.get("session_id")
    if session_id:
        source = f"Agent 会话 <code>{_e(session_id)}</code>"
        replay = (
            f'<p class="meta">重放：<code>python -m medvlm agent replay '
            f'--session {_e(session_id)} --events data/workflow/agent_sessions</code></p>'
        )
    else:
        source = "Agent 单次运行（未开事件会话）"
        replay = ""

    rows = "".join(
        f'<li>#{_e(step.get("step"))} {_e(step.get("action"))}'
        + (f' <code>{_e(step.get("tool"))}</code>' if step.get("tool") else "")
        + (" 完成" if step.get("ok") is True else " 失败" if step.get("ok") is False else "")
        + f' — {_e(step.get("summary") or "")}</li>'
        for step in (provenance.get("steps") or [])
    )
    fact_keys = "、".join(str(key) for key in (provenance.get("fact_keys") or [])) or "-"
    return (
        '<div class="card"><h2>草稿来源</h2>'
        f"<p><b>来源</b> {source}</p>"
        f"<p><b>模型</b> {_e(provenance.get('model') or record.get('model') or '-')} · "
        f"<b>planner</b> {_e(provenance.get('planner') or '-')} · "
        f"<b>版本</b> {_e(provenance.get('version') or '-')}</p>"
        + replay
        + (f"<ol>{rows}</ol>" if rows else "")
        + f'<p class="meta">工具事实键：{_e(fact_keys)} · '
        f'trace：{_e(provenance.get("trace_path") or record.get("trace_path") or "-")}</p>'
        + "</div>"
    )


def _page(title: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(title)} · MedVLM pilot</title>
<style>
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;max-width:1100px;margin:2rem auto;
padding:0 1rem;color:#17202a;background:#f6f8fa;line-height:1.5}}
header{{display:flex;justify-content:space-between;align-items:baseline;gap:1rem}}
h1{{font-size:1.35rem;margin:.2rem 0}} a{{color:#0b57d0;text-decoration:none}}
.card{{background:#fff;border:1px solid #d8dee4;border-radius:10px;padding:1rem 1.2rem;margin:1rem 0}}
.stats{{display:flex;gap:1rem;flex-wrap:wrap}} .stat{{background:#fff;border:1px solid #d8dee4;
border-radius:10px;padding:.7rem 1rem;min-width:120px}} .num{{font-size:1.4rem;font-weight:700}}
table{{width:100%;border-collapse:collapse}} th,td{{text-align:left;padding:.5rem;border-bottom:1px solid #eaeef2;
vertical-align:top}} th{{color:#57606a;font-size:.85rem}}
.badge{{display:inline-block;padding:.1rem .45rem;border-radius:999px;background:#eaeef2;font-size:.8rem}}
.warn{{background:#fff8c5;border-color:#d4a72c}} .grid{{display:grid;grid-template-columns:1.1fr .9fr;gap:1rem}}
img{{max-width:100%;border-radius:6px;background:#000}} textarea{{width:100%;min-height:260px;font:inherit;
padding:.6rem;border:1px solid #d8dee4;border-radius:6px}} input{{font:inherit;padding:.45rem;border:1px solid #d8dee4;
border-radius:6px}} button{{font:inherit;padding:.5rem .9rem;border:1px solid #0b57d0;border-radius:6px;
background:#0b57d0;color:#fff;cursor:pointer}} button.secondary{{background:#fff;color:#b42318;border-color:#b42318}}
pre{{white-space:pre-wrap;background:#f6f8fa;padding:.7rem;border-radius:6px;max-height:320px;overflow:auto}}
.sim{{border-color:#9ec5fe;background:#f4f8ff}} .sim .comment{{font-size:1.02rem;margin:.55rem 0}}
.sim .meta{{color:#57606a;font-size:.9rem}} .sim .scores{{display:flex;gap:.5rem;flex-wrap:wrap}}
.sim .score{{background:#fff;border:1px solid #cfe2ff;border-radius:8px;padding:.35rem .6rem;font-size:.88rem}}
.sim .score b{{font-size:1.05rem;color:#0b57d0}}
@media(max-width:800px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body>
<header><div><h1>{_e(title)}</h1><div class="badge">研究原型 · 非医疗器械 · 必须人工复核</div></div>
<a href="/pilot">队列</a></header>{body}</body></html>"""


def create_pilot_router(
    settings: Settings, *, allowed_roots: tuple[Path, ...] | None = None
) -> APIRouter:
    """挂载 ``/pilot``；测试可传临时根目录，生产默认只允许 data/reports。"""

    db_path = settings.workflow.review_db_path
    roots = tuple(
        Path(root).resolve() for root in (allowed_roots or (Path("data"), Path("reports")))
    )
    router = APIRouter(prefix="/pilot", tags=["pilot"])

    def _store() -> ReviewStore:
        if settings.storage.backend == "mysql":
            return ReviewStore(conn=connect(settings, sqlite_path=db_path))
        return ReviewStore(db_path)

    def _row(review_id: str) -> dict[str, Any]:
        try:
            with _store() as store:
                return store.get(review_id)
        except ReviewStoreError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _record(row: dict[str, Any]) -> dict[str, Any]:
        try:
            return load_review(Path(row["out_dir"]))
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=f"复核记录不可读：{exc}") from exc

    def _image_path(record: dict[str, Any]) -> Path:
        image = Path(str(record.get("image") or "")).resolve()
        if not image.is_file() or image.suffix.lower() not in _IMAGE_SUFFIXES:
            raise HTTPException(status_code=404, detail="找不到可显示的影像")
        if roots and not any(image == root or root in image.parents for root in roots):
            raise HTTPException(status_code=403, detail="影像不在 pilot 允许的数据目录内")
        return image

    def _bad_request(message: str) -> HTMLResponse:
        return HTMLResponse(
            _page("操作失败", f'<div class="card warn"><p>{_e(message)}</p>'
                  '<p><a href="/pilot">返回队列</a></p></div>'),
            status_code=400,
        )

    @router.get("", response_class=HTMLResponse)
    def index(status: str = Query("awaiting_review")) -> HTMLResponse:
        if status not in _STATUSES:
            status = "awaiting_review"
        with _store() as store:
            rows = store.list(status=status, limit=100)
            stats = store.stats()
        body = [
            '<div class="stats">',
            f'<div class="stat"><div class="num">{stats["awaiting_review"]}</div>待复核</div>',
            f'<div class="stat"><div class="num">{stats["approved"]}</div>已通过</div>',
            f'<div class="stat"><div class="num">{stats["rejected"]}</div>已拒绝</div>',
            f'<div class="stat"><div class="num">{stats["total"]}</div>总数</div>',
            "</div>",
        ]
        if not rows:
            body.append('<div class="card">当前队列为空。</div>')
        else:
            body.append('<div class="card"><table><thead><tr><th>病例</th><th>分组</th>'
                        '<th>模型</th><th>延迟</th><th>状态</th><th></th></tr></thead><tbody>')
            for row in rows:
                latency = (
                    f"{row['latency_ms']:.0f} ms"
                    if row["latency_ms"] is not None
                    else "-"
                )
                body.append(
                    "<tr>"
                    f"<td>{_e(row['review_id'])}</td>"
                    f"<td>{_e(row['group_name'] or '-')}</td>"
                    f"<td>{_e(row['model'] or '-')}</td>"
                    f"<td>{_e(latency)}</td>"
                    f"<td><span class=\"badge\">{_e(row['status'])}</span></td>"
                    f"<td><a href=\"/pilot/{_e(row['review_id'])}\">打开</a></td>"
                    "</tr>"
                )
            body.append("</tbody></table></div>")
        body.append(
            '<p><a href="/pilot?status=approved">看已通过</a> · '
            '<a href="/pilot?status=rejected">看已拒绝</a></p>'
        )
        return HTMLResponse(_page("复核队列", "".join(body)))

    @router.get("/{review_id}", response_class=HTMLResponse)
    def detail(review_id: str) -> HTMLResponse:
        row = _row(review_id)
        record = _record(row)
        status = str(record.get("status"))
        report = str(record.get("report") or "")
        facts = json.dumps(record.get("facts") or [], ensure_ascii=False, indent=2)
        verification = json.dumps(record.get("verification") or {}, ensure_ascii=False, indent=2)
        simulated = None
        sim_error = ""
        try:
            simulated = load_simulated_review(Path(row["out_dir"]))
        except DoctorSimError as exc:
            sim_error = str(exc)
        image = f"/pilot/{_e(review_id)}/image"
        body = [
            '<div class="card">',
            f'<p><b>病例</b> {_e(review_id)} · <b>状态</b> {_e(status)} · '
            f'<b>模型</b> {_e(record.get("model") or "-")}</p>',
            f'<p><b>问题</b> {_e(record.get("prompt") or "-")}</p>',
            "</div>",
            '<div class="grid">',
            '<div class="card">',
            f'<img src="{image}" alt="case image">',
            "</div>",
            '<div class="card">',
            "<h2>AI 草稿</h2>",
        ]
        if status == "awaiting_review":
            body.extend(
                [
                    f'<form method="post" action="/pilot/{_e(review_id)}/review">',
                    f'<textarea name="edited_report">{_e(report)}</textarea>',
                    '<p><label>复核人 <input name="reviewer" required placeholder="姓名/工号"></label></p>',
                    '<p><label>备注 <input name="note" placeholder="可选"></label></p>',
                    '<p><button name="action" value="approve" type="submit">通过并生成报告</button> '
                    '<button class="secondary" name="action" value="reject" type="submit">拒绝</button></p>',
                    "</form>",
                    '<p class="badge">通过时可直接在上面的文本框改稿；不改则使用 AI 草稿原文。</p>',
                ]
            )
        else:
            body.append(f"<pre>{_e(record.get('final_report') or report)}</pre>")
            body.append(
                f'<p><b>复核人</b> {_e(record.get("reviewer") or "-")} · '
                f'<b>备注</b> {_e(record.get("note") or "-")}</p>'
            )
        body.extend(
            [
                "</div></div>",
                _simulated_review_card(review_id, simulated, error=sim_error),
                _provenance_card(record),
                '<div class="card"><h2>工具事实 / 校验</h2>',
                f"<pre>{_e(facts)}</pre>",
                f"<pre>{_e(verification)}</pre>",
                "</div>",
            ]
        )
        return HTMLResponse(_page(f"复核 {review_id}", "".join(body)))

    @router.get("/{review_id}/image")
    def image(review_id: str) -> FileResponse:
        row = _row(review_id)
        record = _record(row)
        return FileResponse(_image_path(record))

    @router.post("/{review_id}/simulate-review")
    def simulate_review(review_id: str) -> Any:
        row = _row(review_id)
        record = _record(row)
        try:
            client = build_client()
            simulated = generate_review(
                record,
                client=client,
                review_id=review_id,
                case_meta={
                    "case_id": row.get("case_id"),
                    "group": row.get("group_name"),
                    "expected_action": row.get("expected_action"),
                },
            )
            write_simulated_review(Path(row["out_dir"]), simulated)
        except DoctorSimError as exc:
            return _bad_request(str(exc))
        except Exception as exc:  # 网络/API 错误统一显示，不把 traceback 暴露给页面
            return _bad_request(f"DeepSeek 调用失败：{exc}")
        return RedirectResponse(f"/pilot/{review_id}", status_code=303)

    @router.post("/{review_id}/review")
    def review(
        review_id: str,
        action: Annotated[str, Form()],
        reviewer: Annotated[str, Form()] = "",
        note: Annotated[str, Form()] = "",
        edited_report: Annotated[str, Form()] = "",
    ) -> Any:
        row = _row(review_id)
        record = _record(row)
        if record.get("status") != "awaiting_review":
            return _bad_request(f"当前状态是 {record.get('status')}，不能重复复核")
        if not reviewer.strip():
            return _bad_request("复核人不能为空")
        out_dir = Path(row["out_dir"])
        try:
            if action == "approve":
                report = edited_report.strip() or None
                record = approve_review(out_dir, reviewer=reviewer, note=note, report=report)
                new_status = "approved"
            elif action == "reject":
                record = reject_review(out_dir, reviewer=reviewer, note=note)
                new_status = "rejected"
            else:
                return _bad_request("action 只能是 approve 或 reject")
            with _store() as store:
                store.decide(
                    review_id,
                    status=new_status,
                    reviewer=reviewer,
                    note=note,
                )
            try:
                _record_review_decision(
                    settings,
                    record,
                    decision=action,
                    reviewer=reviewer,
                    note=note,
                    review_id=review_id,
                )
            except (OSError, ValueError) as exc:  # 审计写入失败不应吞掉已完成的复核
                print(f"警告：复核决定未能写入 Agent 会话（{exc}）", file=sys.stderr)
        except (ValueError, ReviewStoreError) as exc:
            return _bad_request(str(exc))
        return RedirectResponse(f"/pilot?status={new_status}", status_code=303)

    return router


class ReviewDecision(BaseModel):
    """SPA 提交的复核决定；字段与 HTML 表单保持一致。"""

    action: str
    reviewer: str = ""
    note: str = ""
    edited_report: str = ""


def _public_row(row: dict[str, Any]) -> dict[str, Any]:
    """给前端用的行数据；不暴露本地绝对路径。"""

    hidden = {"out_dir"}
    return {key: value for key, value in row.items() if key not in hidden}


def create_pilot_api(
    settings: Settings, *, allowed_roots: tuple[Path, ...] | None = None
) -> APIRouter:
    """复核台的 JSON 接口，供 SPA 使用；与 HTML 版共用同一套 review.json / SQLite。"""

    db_path = settings.workflow.review_db_path
    roots = tuple(
        Path(root).resolve() for root in (allowed_roots or (Path("data"), Path("reports")))
    )
    router = APIRouter(prefix="/api", tags=["pilot-api"])

    def _store() -> ReviewStore:
        if settings.storage.backend == "mysql":
            return ReviewStore(conn=connect(settings, sqlite_path=db_path))
        return ReviewStore(db_path)

    def _row(review_id: str) -> dict[str, Any]:
        try:
            with _store() as store:
                return store.get(review_id)
        except ReviewStoreError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _record(row: dict[str, Any]) -> dict[str, Any]:
        try:
            return load_review(Path(row["out_dir"]))
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=f"复核记录不可读：{exc}") from exc

    def _image_path(record: dict[str, Any]) -> Path:
        image = Path(str(record.get("image") or "")).resolve()
        if not image.is_file() or image.suffix.lower() not in _IMAGE_SUFFIXES:
            raise HTTPException(status_code=404, detail="找不到可显示的影像")
        if roots and not any(image == root or root in image.parents for root in roots):
            raise HTTPException(status_code=403, detail="影像不在 pilot 允许的数据目录内")
        return image

    @router.get("/reviews")
    def list_reviews(
        status: str | None = Query(None),
        mine: bool = Query(False),
        limit: int = Query(100, ge=1, le=500),
        user: User = Depends(require_doctor),
    ) -> dict[str, Any]:
        if status is not None and status not in _STATUSES:
            raise HTTPException(status_code=400, detail=f"status 只能是 {list(_STATUSES)}")
        with _store() as store:
            rows = store.list(status=status, limit=limit)
            stats = store.stats()
        if mine:
            who = user.display_name or user.username
            rows = [row for row in rows if (row.get("reviewer") or "") == who]
        return {
            "reviews": [_public_row(row) for row in rows],
            "stats": stats,
            "statuses": list(_STATUSES),
        }

    @router.get("/reviews/{review_id}")
    def review_detail(review_id: str, user: User = Depends(require_doctor)) -> dict[str, Any]:
        row = _row(review_id)
        record = _record(row)
        try:
            simulated = load_simulated_review(Path(row["out_dir"]))
        except (OSError, ValueError):
            simulated = None
        return {
            "row": _public_row(row),
            "record": {
                "review_id": record.get("review_id"),
                "status": record.get("status"),
                "model": record.get("model"),
                "profile": record.get("profile"),
                "prompt": record.get("prompt"),
                "report": record.get("report") or "",
                "final_report": record.get("final_report") or "",
                "created_at": record.get("created_at"),
                "reviewed_at": record.get("reviewed_at"),
                "reviewer": record.get("reviewer"),
                "note": record.get("note"),
                "verification": record.get("verification") or {},
                "provenance": record.get("provenance") or {},
                "facts": record.get("facts") or [],
                "safe_mode": bool(record.get("safe_mode")),
                "image_name": Path(str(record.get("image") or "")).name,
            },
            "simulated": simulated,
        }

    @router.get("/reviews/{review_id}/image")
    def review_image(review_id: str, user: User = Depends(require_doctor)) -> FileResponse:
        row = _row(review_id)
        record = _record(row)
        return FileResponse(_image_path(record))

    @router.post("/reviews/{review_id}/decision")
    def review_decision(
        review_id: str, payload: ReviewDecision, user: User = Depends(require_doctor)
    ) -> dict[str, Any]:
        row = _row(review_id)
        record = _record(row)
        if record.get("status") != "awaiting_review":
            raise HTTPException(
                status_code=409,
                detail=f"当前状态是 {record.get('status')}，不能重复复核",
            )
        reviewer = payload.reviewer.strip()
        if not reviewer and user.uid != 0:
            # 登录后不再手填复核人：用当前账号的显示名，审计里仍然有 uid 可查。
            reviewer = user.display_name or user.username
        if not reviewer:
            raise HTTPException(status_code=400, detail="复核人不能为空")
        out_dir = Path(row["out_dir"])
        try:
            if payload.action == "approve":
                report = payload.edited_report.strip() or None
                record = approve_review(out_dir, reviewer=reviewer, note=payload.note, report=report)
                new_status = "approved"
            elif payload.action == "reject":
                record = reject_review(out_dir, reviewer=reviewer, note=payload.note)
                new_status = "rejected"
            else:
                raise HTTPException(status_code=400, detail="action 只能是 approve 或 reject")
            with _store() as store:
                store.decide(
                    review_id,
                    status=new_status,
                    reviewer=reviewer,
                    note=payload.note,
                )
            try:
                _record_review_decision(
                    settings,
                    record,
                    decision=payload.action,
                    reviewer=reviewer,
                    note=payload.note,
                    review_id=review_id,
                )
            except (OSError, ValueError) as exc:
                print(f"警告：复核决定未能写入 Agent 会话（{exc}）", file=sys.stderr)
        except (ValueError, ReviewStoreError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"review_id": review_id, "status": new_status}

    return router


__all__ = ["create_pilot_api", "create_pilot_router"]
