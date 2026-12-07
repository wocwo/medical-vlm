"""Evented agent controller.

The runtime owns *how* to execute one decision.  This controller owns the
session lifecycle:

    prepare -> step* -> (optional human confirmation) -> finish
              |
              +-> every action / observation / state change is persisted

That separation is what makes a run inspectable and resumable instead of a
single synchronous call whose state disappears when the HTTP request ends.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from PIL import Image

from medvlm.agent.actions import Action, Observation
from medvlm.agent.budget import Budget, BudgetExceeded
from medvlm.agent.contract import AgentReply
from medvlm.agent.delegate import DelegateError, DelegateOutcome, DelegateSpec
from medvlm.agent.events import Event, EventSource, EventStore, EventType, new_session_id
from medvlm.agent.planner import Planner, RulePlanner, ScriptedPlanner
from medvlm.agent.runtime import AgentRuntime, RuntimeSession, StepOutcome
from medvlm.agent.types import AgentResult, Decision, Fact, Phase, StepRecord, ToolResult


class ControllerState(str, Enum):
    RUNNING = "running"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    PAUSED = "paused"
    FINISHED = "finished"
    ERROR = "error"
    REJECTED = "rejected"


@dataclass
class ControllerSnapshot:
    """Serializable projection of a controller's state."""

    session_id: str
    state: str
    confirmation_mode: bool
    request_id: str
    question: str
    modality: str | None
    step: int
    tool_counts: dict[str, int]
    stall: int
    status: str
    report: str
    safe_mode: bool
    verification: dict | None
    refusal_reason: str | None
    facts: list[dict]
    steps: list[dict]
    pending_decision: dict | None
    trace_path: str | None
    created_at: str
    updated_at: str
    rejections: int = 0
    last_rejection: str | None = None


class AgentController:
    """Drive one :class:`AgentRuntime` session step by step."""

    def __init__(
        self,
        runtime: AgentRuntime,
        store: EventStore,
        *,
        session_id: str | None = None,
        confirmation_mode: bool = False,
        allow_delegate: bool = True,
        max_rejections: int = 1,
    ) -> None:
        self.runtime = runtime
        self.store = store
        self.session_id = session_id or new_session_id()
        self.confirmation_mode = confirmation_mode
        self.allow_delegate = allow_delegate
        # 复核拒绝后允许重规划的次数；超过就按“复核拒绝”终态收口。
        self.max_rejections = max(0, max_rejections)
        self.session: RuntimeSession | None = None
        self._state = ControllerState.RUNNING
        self._pending_decision: Decision | None = None
        self._pending_action_event_id: int | None = None
        self._safety: dict[str, Any] = {}
        self._created_at = _now()
        self._saved = False

    # ------------------------------------------------------------------ lifecycle
    def start(
        self,
        image: Image.Image,
        question: str,
        *,
        modality: str | None = None,
        request_id: str | None = None,
        parent_session: str | None = None,
    ) -> AgentController:
        if self.session is not None:
            raise RuntimeError("controller already started")
        self.store.ensure_session(self.session_id)
        # 事件流是唯一事实来源：再写一份 trace.jsonl 只会造成“两份日志不一致”。
        # 需要单文件调试时用 CLI 的非 --events 模式（那里才写 trace）。
        trace_path = None
        self.session = self.runtime.prepare(
            image,
            question,
            modality=modality,
            request_id=request_id,
            trace_path=trace_path,
        )
        self._save_image(image)
        self.store.append(
            self.session_id,
            EventType.SESSION_STARTED,
            EventSource.SYSTEM,
            {
                "question": question,
                "modality": modality,
                "model": getattr(self.runtime.model, "name", "unknown"),
                "planner": type(self.runtime.planner).__name__,
                "confirmation_mode": self.confirmation_mode,
                "parent_session": parent_session,
            },
        )
        self.save()
        return self

    @classmethod
    def restore(
        cls,
        runtime: AgentRuntime,
        store: EventStore,
        session_id: str,
    ) -> AgentController:
        session_dir = store.session_dir(session_id)
        state_path = session_dir / "state.json"
        image_path = session_dir / "image.png"
        if not state_path.exists() or not image_path.exists():
            raise FileNotFoundError(f"no persisted controller state for {session_id}")
        data = json.loads(state_path.read_text(encoding="utf-8"))
        image = Image.open(image_path)
        image.load()
        facts = [
            Fact(
                key=str(item["key"]),
                kind=str(item.get("kind") or ""),
                summary=str(item.get("summary") or ""),
                data=dict(item.get("data") or {}),
                source=str(item.get("source") or ""),
                step=int(item.get("step") or 0),
            )
            for item in data.get("facts") or []
        ]
        steps = [
            StepRecord(
                step=int(item["step"]),
                phase=str(item.get("phase") or "gather"),
                decision=dict(item.get("decision") or {}),
                result=dict(item["result"]) if item.get("result") is not None else None,
                new_facts=list(item.get("new_facts") or []),
                elapsed_ms=float(item.get("elapsed_ms") or 0.0),
            )
            for item in data.get("steps") or []
        ]
        pending = data.get("pending_decision")
        pending_decision = _decision_from_dict(pending) if pending else None
        session = runtime.restore_session(
            image=image,
            question=str(data.get("question") or ""),
            modality=data.get("modality"),
            facts=facts,
            steps=steps,
            step=int(data.get("step") or 0),
            tool_counts=dict(data.get("tool_counts") or {}),
            stall=int(data.get("stall") or 0),
            status=str(data.get("status") or "running"),
            report=str(data.get("report") or ""),
            safe_mode=bool(data.get("safe_mode")),
            verification=data.get("verification"),
            refusal_reason=data.get("refusal_reason"),
            request_id=str(data.get("request_id") or ""),
            trace_path=data.get("trace_path"),
        )
        controller = cls(
            runtime,
            store,
            session_id=session_id,
            confirmation_mode=bool(data.get("confirmation_mode")),
        )
        controller.session = session
        controller._state = ControllerState(str(data.get("state") or ControllerState.RUNNING.value))
        controller._pending_decision = pending_decision
        controller.max_rejections = max(0, int(data.get("max_rejections", 1) or 0))
        session.state.rejections = int(data.get("rejections") or 0)
        session.state.last_rejection = data.get("last_rejection")
        controller._created_at = str(data.get("created_at") or _now())
        controller._saved = True
        store.append(
            session_id,
            EventType.STATE_CHANGED,
            EventSource.SYSTEM,
            {"state": controller._state.value, "restored": True},
        )
        return controller

    # ------------------------------------------------------------------ stepping
    def step(self) -> StepOutcome | None:
        if self.session is None:
            raise RuntimeError("controller not started")
        if self._state is not ControllerState.RUNNING:
            return None
        session = self.session
        action_event: Event | None = None
        try:
            outcome = self.runtime.step(
                session,
                defer_finalize=self.confirmation_mode,
                delegate=self._run_child if self.allow_delegate else None,
            )
        except BudgetExceeded as exc:
            self.runtime.fail(session, f"预算耗尽：{exc}", "budget_exceeded")
            self._state = ControllerState.ERROR
            self._record_state("budget_exceeded")
            self.save()
            return StepOutcome(terminal=True)
        except Exception as exc:  # noqa: BLE001 - controller must preserve failure state
            self.runtime.fail(session, f"运行时异常：{type(exc).__name__}: {exc}", "failed")
            self._state = ControllerState.ERROR
            self._record_state("failed")
            self.save()
            return StepOutcome(terminal=True)

        if outcome.decision is not None:
            action_event = self.store.append(
                self.session_id,
                EventType.ACTION,
                EventSource.AGENT,
                Action.from_decision(outcome.decision).to_dict(),
            )
        if outcome.result is not None:
            self._record_observation(outcome.result, cause=action_event.id if action_event else None)

        if outcome.requires_confirmation:
            self._pending_decision = outcome.decision
            self._pending_action_event_id = action_event.id if action_event else None
            self._state = ControllerState.AWAITING_CONFIRMATION
            self._record_state("awaiting_confirmation")
            self.save()
            return outcome

        if outcome.terminal:
            self._finish_from_runtime()
        else:
            self.save()
        return outcome

    def run(self) -> AgentResult:
        if self.session is None:
            raise RuntimeError("controller not started")
        while self._state is ControllerState.RUNNING:
            self.step()
        return self.result()

    # ------------------------------------------------------------------ human gates
    def confirm(self) -> StepOutcome | None:
        if self._state is not ControllerState.AWAITING_CONFIRMATION or self._pending_decision is None:
            raise RuntimeError("no pending confirmation")
        decision = self._pending_decision
        self.store.append(
            self.session_id,
            EventType.USER_DECISION,
            EventSource.REVIEWER,
            {"decision": "confirm", "tool": decision.tool},
            cause=self._pending_action_event_id,
        )
        outcome = self.runtime.execute_decision(
            self.session,  # type: ignore[arg-type]
            decision,
            delegate=self._run_child if self.allow_delegate else None,
        )
        if outcome.result is not None:
            self._record_observation(
                outcome.result,
                cause=self._pending_action_event_id,
            )
        self._pending_decision = None
        self._pending_action_event_id = None
        if outcome.terminal:
            self._finish_from_runtime()
        else:
            self._state = ControllerState.RUNNING
            self._record_state("running")
            self.save()
        return outcome

    def reject(self, reason: str = "reviewer rejected the pending action") -> None:
        """把“被拒绝”作为一条 observation 回灌给 Planner，而不是直接终止。

        拒绝次数用尽（默认 1 次）才进入 ``REJECTED`` 终态。这样医生否掉一版结论后，
        Agent 下一轮能看到“上一版被否决、原因是什么”，再决定重写还是收口。
        """

        if self._state is not ControllerState.AWAITING_CONFIRMATION:
            raise RuntimeError("no pending confirmation")
        if self.session is None:
            raise RuntimeError("controller not started")
        action_id = self._pending_action_event_id
        decision = self._pending_decision
        self.store.append(
            self.session_id,
            EventType.USER_DECISION,
            EventSource.REVIEWER,
            {"decision": "reject", "reason": reason, "tool": decision.tool if decision else None},
            cause=action_id,
        )
        state = self.session.state
        state.rejections += 1
        state.last_rejection = reason
        # 回灌：让下一轮的 Planner 通过状态看到“这一步被人工否决”。
        self.store.append(
            self.session_id,
            EventType.OBSERVATION,
            EventSource.REVIEWER,
            Observation(
                cause=action_id,
                tool="reviewer",
                ok=False,
                summary=f"复核拒绝：{reason}",
                error="user_rejected",
            ).to_dict(),
            cause=action_id,
        )
        self.session.trace.event("user_rejected", reason=reason, step=state.step)
        self._pending_decision = None
        self._pending_action_event_id = None
        if state.rejections > self.max_rejections:
            state.finish("rejected", reason=reason)
            self._state = ControllerState.REJECTED
            self._record_state("rejected")
            self.save()
            return
        self._state = ControllerState.RUNNING
        self._record_state("running")
        self.save()

    def pause(self) -> None:
        if self._state is ControllerState.RUNNING:
            self._state = ControllerState.PAUSED
            self._record_state("paused")
            self.save()

    def resume(self) -> None:
        if self._state is ControllerState.PAUSED:
            self._state = ControllerState.RUNNING
            self._record_state("running")
            self.save()

    # ------------------------------------------------------------------ result/save
    def result(self) -> AgentResult:
        if self.session is None:
            raise RuntimeError("controller not started")
        return self.runtime.result(self.session)

    def set_safety(self, safety: dict[str, Any] | None) -> None:
        """Attach the input-gate decision without persisting free text."""
        self._safety = dict(safety or {})

    def reply(self, *, safety: dict[str, Any] | None = None) -> AgentReply:
        """Return the strict, versioned reply contract for this session."""
        if self.session is None:
            raise RuntimeError("controller not started")
        return AgentReply.from_result(
            self.result(),
            session_id=self.session_id,
            safety=safety if safety is not None else self._safety,
        )

    def events(self) -> list[Event]:
        return self.store.list(self.session_id)

    def save(self) -> ControllerSnapshot:
        if self.session is None:
            raise RuntimeError("controller not started")
        session = self.session
        state = session.state
        session_dir = self.store.ensure_session(self.session_id)
        self._save_image(session.ctx.image)
        snapshot = ControllerSnapshot(
            session_id=self.session_id,
            state=self._state.value,
            confirmation_mode=self.confirmation_mode,
            request_id=session.request_id,
            question=session.ctx.question,
            modality=session.ctx.modality,
            step=state.step,
            tool_counts=dict(state.tool_counts),
            stall=state.stall,
            status=state.status,
            report=state.report,
            safe_mode=state.safe_mode,
            verification=state.verification,
            refusal_reason=state.refusal_reason,
            facts=[fact.to_dict() for fact in state.facts.values()],
            steps=[item.to_dict() for item in state.steps],
            pending_decision=self._pending_decision.to_dict() if self._pending_decision else None,
            trace_path=str(session.trace.path) if session.trace.path else None,
            created_at=self._created_at,
            updated_at=_now(),
            rejections=state.rejections,
            last_rejection=state.last_rejection,
        )
        _atomic_write_json(session_dir / "state.json", _asdict(snapshot))
        self._saved = True
        return snapshot

    def close(self) -> None:
        if self.session is not None:
            self.save()
            self.session.trace.close()

    @property
    def state(self) -> ControllerState:
        return self._state

    # ------------------------------------------------------------------ helpers
    def _run_child(self, spec: DelegateSpec) -> DelegateOutcome:
        """Run one bounded child session and hand back only its outcome.

        The child gets its own session id, event directory, trace and budget;
        it is **not** allowed to delegate again, so the depth is exactly one.
        """

        if self.session is None:
            raise DelegateError("controller not started")
        if not self.allow_delegate:
            raise DelegateError("nested delegation is not allowed")

        parent = self.runtime
        registry = parent.registry
        tools = tuple(spec.tools)
        if tools:
            missing = [name for name in tools if name not in registry.names()]
            if missing:
                raise DelegateError(f"未知子工具：{'、'.join(missing)}")
            child_registry = registry.subset([*tools, "finalize"])
            decisions = [
                Decision(action="tool", tool=name, reason="委托脚本", phase=Phase.GATHER)
                for name in tools
            ]
            decisions.append(
                Decision(
                    action="finalize",
                    tool="finalize",
                    reason="子任务结束",
                    phase=Phase.REPORT,
                )
            )
            child_planner: Planner = ScriptedPlanner(decisions)
        else:
            child_registry = registry.subset(registry.names())
            child_planner = RulePlanner()

        child_budget = Budget(
            max_steps=max(1, min(spec.max_steps, parent.budget.max_steps)),
            max_tool_calls=max(len(tools) + 2, parent.budget.max_per_tool, 2),
            max_per_tool=parent.budget.max_per_tool,
            max_wall_time_s=min(60.0, parent.budget.max_wall_time_s),
        )
        child_runtime = AgentRuntime(
            parent.model,
            parent.rag,
            parent.settings,
            planner=child_planner,
            registry=child_registry,
            budget=child_budget,
            reporter=parent.reporter,
        )
        child_id = new_session_id("child")
        child = AgentController(
            child_runtime,
            self.store,
            session_id=child_id,
            confirmation_mode=False,
            allow_delegate=False,
        )
        child.start(
            self.session.ctx.image,
            spec.question or self.session.ctx.question,
            parent_session=self.session_id,
        )
        started = time.perf_counter()
        try:
            result = child.run()
            tool_calls = child.session.state.tool_calls if child.session else 0
        finally:
            child.save()
            child.close()
        latency_ms = (time.perf_counter() - started) * 1000
        return DelegateOutcome(
            child_session_id=child_id,
            status=result.status,
            report=result.report,
            safe_mode=result.safe_mode,
            steps=len(result.steps),
            tool_calls=tool_calls,
            latency_ms=latency_ms,
            error=None if result.status in {"completed", "refused"} else result.status,
            metadata={"label": spec.label} if spec.label else {},
        )

    def _finish_from_runtime(self) -> None:
        status = self.session.state.status if self.session else "failed"  # type: ignore[union-attr]
        if status in {"completed", "refused", "budget_exceeded"}:
            self._state = ControllerState.FINISHED
        elif status == "rejected":
            self._state = ControllerState.REJECTED
        else:
            self._state = ControllerState.ERROR
        self._record_state(self._state.value)
        reply = self.reply() if self.session is not None else None
        self.store.append(
            self.session_id,
            EventType.FINISHED,
            EventSource.AGENT,
            {
                "status": status,
                "safe_mode": bool(self.session.state.safe_mode) if self.session else False,
                "report_chars": len(self.session.state.report) if self.session else 0,
                "reply": reply.to_dict() if reply is not None else None,
            },
        )

    def _record_observation(self, result: ToolResult, *, cause: int | None) -> None:
        observation = Observation.from_tool_result(result, cause=cause)
        self.store.append(
            self.session_id,
            EventType.OBSERVATION,
            EventSource.RUNTIME,
            observation.to_dict(),
            cause=cause,
        )

    def _record_state(self, state: str) -> None:
        self.store.append(
            self.session_id,
            EventType.STATE_CHANGED,
            EventSource.SYSTEM,
            {"state": state},
        )

    def _save_image(self, image: Image.Image) -> None:
        path = self.store.session_dir(self.session_id) / "image.png"
        if path.exists():
            return
        rgb = image.convert("RGB")
        rgb.save(path, format="PNG")


def _decision_from_dict(data: dict[str, Any]) -> Decision:
    phase_raw = str(data.get("phase") or Phase.GATHER.value)
    try:
        phase = Phase(phase_raw)
    except ValueError:
        phase = Phase.GATHER
    return Decision(
        action=str(data.get("action") or "tool"),  # type: ignore[arg-type]
        tool=data.get("tool"),
        arguments=dict(data.get("arguments") or {}),
        reason=str(data.get("reason") or ""),
        phase=phase,
    )


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _asdict(snapshot: ControllerSnapshot) -> dict[str, Any]:
    return {
        "session_id": snapshot.session_id,
        "state": snapshot.state,
        "confirmation_mode": snapshot.confirmation_mode,
        "request_id": snapshot.request_id,
        "question": snapshot.question,
        "modality": snapshot.modality,
        "step": snapshot.step,
        "tool_counts": snapshot.tool_counts,
        "stall": snapshot.stall,
        "status": snapshot.status,
        "report": snapshot.report,
        "safe_mode": snapshot.safe_mode,
        "verification": snapshot.verification,
        "refusal_reason": snapshot.refusal_reason,
        "facts": snapshot.facts,
        "steps": snapshot.steps,
        "pending_decision": snapshot.pending_decision,
        "trace_path": snapshot.trace_path,
        "created_at": snapshot.created_at,
        "updated_at": snapshot.updated_at,
    }


__all__ = ["AgentController", "ControllerSnapshot", "ControllerState"]
