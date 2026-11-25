"""工作流执行器：单例、批量、人工复核恢复。"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from langgraph.types import Command

from medvlm.agent.trace import TraceRecorder
from medvlm.config import Settings
from medvlm.workflow.artifacts import (
    archive_existing,
    case_dir,
    write_artifacts,
)
from medvlm.workflow.graph import build_case_graph
from medvlm.workflow.nodes import WorkflowDeps
from medvlm.workflow.state import (
    TERMINAL_STATUSES,
    CaseState,
    initial_state,
    state_result,
)
from medvlm.workflow.store import CaseRecord, CaseStore

logger = logging.getLogger(__name__)

_UNSET = object()


class CaseRunner:
    def __init__(
        self,
        settings: Settings,
        *,
        model: Any | None = None,
        rag: Any = _UNSET,
        store: CaseStore | None = None,
    ) -> None:
        settings.validate()
        self.settings = settings
        self.model = model
        if rag is _UNSET:
            from medvlm.factory import build_rag

            self.rag = build_rag(settings)
        else:
            self.rag = rag
        self.store = store or CaseStore(settings.workflow.db_path)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> CaseRunner:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def _checkpointer(self):
        from langgraph.checkpoint.sqlite import SqliteSaver

        path = Path(self.settings.workflow.checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with SqliteSaver.from_conn_string(str(path)) as saver:
            yield saver

    def _thread_id(self, case_id: str, attempts: int) -> str:
        return f"{case_id}#{attempts}"

    def _trace(
        self, case_id: str, *, append: bool
    ) -> tuple[TraceRecorder, Path]:
        path = case_dir(self.settings.workflow.artifacts_dir, case_id) / "trace.jsonl"
        return TraceRecorder(path, case_id, append=append), path

    def run_case(
        self,
        spec: dict[str, Any],
        *,
        review: bool | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        case_id = str(spec["case_id"])
        existing = self.store.get(case_id)
        if existing and not force:
            # running/failed 先尝试从 checkpoint 恢复；只有真正的终态才直接返回。
            if existing.status in {"running", "failed"}:
                if (
                    existing.status == "failed"
                    and existing.attempts >= self.settings.workflow.max_attempts
                ):
                    return existing.result or self._record_payload(existing)
                return self.resume_case(case_id)
            if existing.status in TERMINAL_STATUSES or existing.status == "awaiting_review":
                return existing.result or self._record_payload(existing)

        self.store.upsert(spec)
        attempts = self.store.mark_attempt(case_id)
        if force and existing:
            archive_existing(case_dir(self.settings.workflow.artifacts_dir, case_id))

        review_required = (
            self.settings.workflow.review_required if review is None else review
        )
        state = initial_state(spec, review=review_required, attempts=attempts)
        trace, trace_path = self._trace(case_id, append=force)
        trace.event("case_start", case_id=case_id, attempts=attempts, review=review_required)

        try:
            with self._checkpointer() as saver:
                graph = build_case_graph(
                    WorkflowDeps(
                        settings=self.settings, model=self.model, rag=self.rag
                    ),
                    checkpointer=saver,
                    trace=trace,
                )
                config = {
                    "configurable": {
                        "thread_id": self._thread_id(case_id, attempts)
                    }
                }
                graph.invoke(state, config)
                snapshot = graph.get_state(config)
                values: CaseState = snapshot.values or state
                interrupted = bool(snapshot.next)
                payload = self._payload(values, interrupted=interrupted)
                trace.event("case_end", case_id=case_id, status=payload.get("status"))
        except Exception as exc:  # noqa: BLE001 - 单例失败不能拖垮批量
            logger.exception("case %s 执行失败", case_id)
            payload = self._failed_payload(spec, attempts, exc)
            trace.event("case_failed", case_id=case_id, error=str(exc))
            trace.event("case_end", case_id=case_id, status="failed")
        finally:
            trace.close()

        self.store.save_result(case_id, payload)
        write_artifacts(
            case_dir(self.settings.workflow.artifacts_dir, case_id),
            payload,
            trace_path=trace_path,
        )
        return payload

    def resume_case(
        self,
        case_id: str,
        *,
        decision: str | None = None,
        reviewer: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        record = self.store.get(case_id)
        if record is None:
            raise KeyError(f"未知病例: {case_id}")
        # failed 是可恢复的：保留 checkpoint，允许从失败节点继续；
        # 只有 completed/refused/rejected 是真正不可变的终态。
        if record.status in {"completed", "refused", "rejected"}:
            return record.result or self._record_payload(record)

        attempts = max(1, record.attempts)
        trace, trace_path = self._trace(case_id, append=True)
        trace.event("resume_start", case_id=case_id, attempts=attempts)
        try:
            with self._checkpointer() as saver:
                graph = build_case_graph(
                    WorkflowDeps(
                        settings=self.settings, model=self.model, rag=self.rag
                    ),
                    checkpointer=saver,
                    trace=trace,
                )
                config = {
                    "configurable": {
                        "thread_id": self._thread_id(case_id, attempts)
                    }
                }
                snapshot = graph.get_state(config)
                if not snapshot.values:
                    # checkpoint 不存在（例如手工删了 DB）：从注册表重建输入
                    trace.event("checkpoint_missing", case_id=case_id)
                    return self.run_case(record.spec(), review=True, force=True)
                if snapshot.next:
                    if "review" in snapshot.next:
                        if decision is None:
                            return record.result or self._payload(
                                snapshot.values, interrupted=True
                            )
                        if decision not in {"approve", "reject"}:
                            raise ValueError("decision 只能是 approve 或 reject")
                        graph.invoke(
                            Command(
                                resume={
                                    "decision": decision,
                                    "reviewer": reviewer,
                                    "note": note,
                                }
                            ),
                            config,
                        )
                        self.store.add_review(
                            case_id, decision, reviewer=reviewer, note=note
                        )
                    else:
                        graph.invoke(None, config)
                else:
                    graph.invoke(None, config)
                snapshot = graph.get_state(config)
                values: CaseState = snapshot.values or record.spec()
                payload = self._payload(values, interrupted=bool(snapshot.next))
                trace.event(
                    "resume_end",
                    case_id=case_id,
                    status=payload.get("status"),
                )
        except Exception as exc:  # noqa: BLE001
            logger.exception("case %s 恢复失败", case_id)
            payload = self._failed_payload(record.spec(), attempts, exc)
            trace.event("resume_failed", case_id=case_id, error=str(exc))
            trace.event("resume_end", case_id=case_id, status="failed")
        finally:
            trace.close()

        self.store.save_result(case_id, payload)
        write_artifacts(
            case_dir(self.settings.workflow.artifacts_dir, case_id),
            payload,
            trace_path=trace_path,
        )
        return payload

    def run_batch(
        self,
        specs: Iterable[dict[str, Any]],
        *,
        resume: bool = False,
        force: bool = False,
        review: bool | None = None,
        max_cases: int | None = None,
    ) -> dict[str, Any]:
        limit = max_cases or self.settings.workflow.max_cases
        summary: dict[str, Any] = {
            "total": 0,
            "completed": 0,
            "refused": 0,
            "rejected": 0,
            "failed": 0,
            "awaiting_review": 0,
            "skipped": 0,
            "results": [],
        }
        for spec in specs:
            if summary["total"] >= limit:
                break
            case_id = str(spec["case_id"])
            record = self.store.get(case_id)
            resumable = record is not None and record.status in {"running", "failed"}
            if record and not force:
                if resumable and resume:
                    pass  # 交给下面的 resume_case
                elif record.status in TERMINAL_STATUSES:
                    summary["skipped"] += 1
                    summary["total"] += 1
                    summary["results"].append(record.result or self._record_payload(record))
                    continue
                elif record.status == "awaiting_review" and not resume:
                    summary["awaiting_review"] += 1
                    summary["total"] += 1
                    summary["results"].append(
                        record.result or self._record_payload(record)
                    )
                    continue
            if resume and record and record.status in {"running", "failed"}:
                payload = self.resume_case(case_id)
            else:
                payload = self.run_case(spec, review=review, force=force)
            summary["total"] += 1
            summary["results"].append(payload)
            status = str(payload.get("status") or "failed")
            if status in summary:
                summary[status] += 1
        return summary

    def review_case(
        self,
        case_id: str,
        decision: str,
        *,
        reviewer: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        if decision not in {"approve", "reject"}:
            raise ValueError("decision 只能是 approve 或 reject")
        record = self.store.get(case_id)
        if record is None:
            raise KeyError(f"未知病例: {case_id}")
        if record.status != "awaiting_review":
            raise ValueError(f"病例 {case_id} 不在待复核状态: {record.status}")
        return self.resume_case(
            case_id, decision=decision, reviewer=reviewer, note=note
        )

    def status(self, case_id: str | None = None) -> dict[str, Any] | list[dict[str, Any]]:
        if case_id:
            record = self.store.get(case_id)
            if record is None:
                raise KeyError(f"未知病例: {case_id}")
            return self._record_payload(record)
        return [self._record_payload(record) for record in self.store.list()]

    def _payload(self, state: CaseState, *, interrupted: bool) -> dict[str, Any]:
        payload = state_result(state)
        payload["status"] = "awaiting_review" if interrupted else payload.get("status")
        payload["review_required"] = interrupted
        if payload["status"] == "rejected":
            # 复核拒绝是终态：草稿不进入最终产物，也不对外返回。
            payload["report"] = None
        return payload

    def _failed_payload(
        self, spec: dict[str, Any], attempts: int, exc: Exception
    ) -> dict[str, Any]:
        return {
            "case_id": spec.get("case_id"),
            "patient_id": spec.get("patient_id"),
            "status": "failed",
            "report": None,
            "safe_mode": False,
            "error": f"{type(exc).__name__}: {exc}",
            "attempts": attempts,
        }

    def _record_payload(self, record: CaseRecord) -> dict[str, Any]:
        if record.result:
            return record.result
        return {
            "case_id": record.case_id,
            "patient_id": record.patient_id,
            "status": record.status,
            "report": None,
            "error": record.error,
            "attempts": record.attempts,
        }
