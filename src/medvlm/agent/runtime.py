"""有界工具循环：Planner 决策 → 执行一个工具 → 事实回灌 → 再决策。

与 ``pipeline.py`` 的区别：
* pipeline 的顺序写死在代码里；
* Agent 的顺序由 Planner 决定，Runtime 只保证“一次一步、有预算、可审计”。

M1 不做多 Agent、不做反思循环、不做写入型工具——先把“可控的单 Agent”跑通。
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from medvlm.agent.budget import Budget, BudgetExceeded
from medvlm.agent.delegate import DelegateOutcome, DelegateSpec
from medvlm.agent.planner import Planner, RulePlanner
from medvlm.agent.registry import ToolRegistry
from medvlm.agent.state import AgentContext, AgentState
from medvlm.agent.tools import build_default_registry
from medvlm.agent.trace import TraceRecorder
from medvlm.agent.types import AgentResult, Decision, Fact, Phase, StepRecord, ToolResult
from medvlm.config import Settings
from medvlm.models.base import VisionLanguageModel
from medvlm.ports.models import VisionModel
from medvlm.rag.engine import RagEngine
from medvlm.safety import append_disclaimer


@dataclass
class RuntimeSession:
    """Mutable state for one agent run.

    The runtime no longer owns the loop; a controller can drive one step at a
    time while the same session is inspected, paused or restored.
    """

    ctx: AgentContext
    state: AgentState
    trace: TraceRecorder
    request_id: str
    started: float


@dataclass
class StepOutcome:
    """What one controller step produced."""

    decision: Decision | None = None
    result: ToolResult | None = None
    new_facts: list[str] = field(default_factory=list)
    terminal: bool = False
    requires_confirmation: bool = False


_STALL_LIMIT = 2
_REPEAT_WINDOW = 2


def _signature(record: StepRecord) -> str:
    decision = record.decision or {}
    return json.dumps(
        [decision.get("action"), decision.get("tool"), decision.get("arguments") or {}],
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def _repeated_decision(state: AgentState) -> str:
    """最近两步是同一决策且都没产生新事实 → 返回重复的工具/动作名。"""

    steps = state.steps
    if len(steps) < _REPEAT_WINDOW:
        return ""
    recent = steps[-_REPEAT_WINDOW:]
    if any(step.new_facts for step in recent):
        return ""
    if len({_signature(step) for step in recent}) != 1:
        return ""
    decision = recent[-1].decision or {}
    return str(decision.get("tool") or decision.get("action") or "?")


def _repeated_failure(state: AgentState) -> str:
    """同一个工具连续失败 → 返回工具名；换工具或有一次成功就不算。"""

    steps = state.steps
    if len(steps) < _REPEAT_WINDOW:
        return ""
    results = [step.result or {} for step in steps[-_REPEAT_WINDOW:]]
    tools = {item.get("tool") for item in results}
    if len(tools) != 1 or None in tools:
        return ""
    if any(item.get("ok") for item in results):
        return ""
    return str(tools.pop())


#: 由 controller 注入：收一个子任务描述，跑完一个子会话，交回结果。
DelegateRunner = Callable[[DelegateSpec], DelegateOutcome]


class AgentRuntime:
    def __init__(
        self,
        model: VisionLanguageModel,
        rag: RagEngine | None,
        settings: Settings,
        *,
        planner: Planner | None = None,
        registry: ToolRegistry | None = None,
        budget: Budget | None = None,
        reporter: VisionModel | None = None,
    ) -> None:
        self.model = model
        self.rag = rag
        self.settings = settings
        self.planner = planner or RulePlanner()
        self.registry = registry or build_default_registry()
        self.reporter = reporter or model
        self.budget = budget or Budget(
            max_steps=settings.agent.max_steps,
            max_tool_calls=settings.agent.max_tool_calls,
            max_per_tool=settings.agent.max_per_tool,
            max_wall_time_s=settings.agent.max_wall_time_s,
        )

    def prepare(
        self,
        image: Image.Image,
        question: str | None = None,
        *,
        modality: str | None = None,
        request_id: str | None = None,
        trace_path: str | Path | None = None,
    ) -> RuntimeSession:
        """Build the immutable context + mutable state for one run."""
        started = time.perf_counter()
        request_id = request_id or uuid.uuid4().hex[:12]
        ctx = AgentContext(
            image=image,
            question=(question or "").strip() or "请分析这张医学影像。",
            settings=self.settings,
            model=self.model,
            rag=self.rag,
            modality=modality,
            reporter=self.reporter,
        )
        state = AgentState(ctx)
        ctx.facts = state.facts
        trace = TraceRecorder(trace_path, request_id)
        attach_trace = getattr(self.planner, "attach_trace", None)
        if callable(attach_trace):
            attach_trace(trace)
        trace.event(
            "start",
            question=ctx.question,
            modality=modality,
            model=getattr(self.model, "name", "unknown"),
            reporter=getattr(self.reporter, "name", "unknown"),
            profile=getattr(self.settings.deployment, "profile", "local"),
            planner=type(self.planner).__name__,
            tools=self.registry.names(),
        )
        return RuntimeSession(
            ctx=ctx,
            state=state,
            trace=trace,
            request_id=request_id,
            started=started,
        )

    def run(
        self,
        image: Image.Image,
        question: str | None = None,
        *,
        modality: str | None = None,
        request_id: str | None = None,
        trace_path: str | Path | None = None,
    ) -> AgentResult:
        session = self.prepare(
            image,
            question,
            modality=modality,
            request_id=request_id,
            trace_path=trace_path,
        )
        try:
            while True:
                outcome = self.step(session)
                if outcome.terminal or outcome.requires_confirmation:
                    break
        except BudgetExceeded as exc:
            session.trace.event("budget_exceeded", code=exc.code, message=str(exc))
            self._finalize(
                session.state,
                session.trace,
                Decision(
                    action="finalize",
                    tool="finalize",
                    reason=f"预算耗尽：{exc}",
                    phase=Phase.REPORT,
                ),
                status_override="budget_exceeded",
            )
        except Exception as exc:  # noqa: BLE001 - 运行时必须给出可解释的失败结果
            session.trace.event("error", error=type(exc).__name__, message=str(exc))
            self._fallback(
                session.state,
                f"运行时异常：{type(exc).__name__}: {exc}",
                "failed",
            )
        finally:
            latency_ms = (time.perf_counter() - session.started) * 1000
            session.trace.event(
                "end",
                status=session.state.status,
                steps=session.state.step,
                latency_ms=round(latency_ms, 1),
            )
            session.trace.close()

        if not session.state.report:
            self._fallback(
                session.state,
                session.state.refusal_reason or "未生成报告",
                session.state.status or "failed",
            )
        return self.result(session)

    def result(self, session: RuntimeSession) -> AgentResult:
        state = session.state
        latency_ms = (time.perf_counter() - session.started) * 1000
        return AgentResult(
            request_id=session.request_id,
            status=state.status,
            report=state.report,
            facts=list(state.facts.values()),
            steps=state.steps,
            model=getattr(self.model, "name", "unknown"),
            latency_ms=latency_ms,
            trace_path=str(session.trace.path) if session.trace.path else None,
            safe_mode=state.safe_mode,
            refusal_reason=state.refusal_reason,
            verification=state.verification,
            planner_fallback=getattr(self.planner, "fallback_count", 0),
        )

    # ------------------------------------------------------------------ 单步执行
    def step(
        self,
        session: RuntimeSession,
        *,
        defer_finalize: bool = False,
        delegate: DelegateRunner | None = None,
    ) -> StepOutcome:
        """Run exactly one planner decision.

        ``defer_finalize`` lets a controller pause before report synthesis and
        ask a human to confirm.  The controller can then call
        :meth:`execute_decision` with the returned decision.
        ``delegate`` is the child-session runner; without it a ``delegate``
        decision fails closed instead of silently doing nothing.
        """
        state = session.state
        trace = session.trace
        if state.status != "running":
            return StepOutcome(terminal=True)

        self.budget.check(
            steps=state.step,
            tool_calls=state.tool_calls,
            per_tool=state.tool_counts,
            elapsed_s=state.elapsed_s,
        )
        decision = self.planner.decide(state)
        trace.event("decision", step=state.step, decision=decision.to_dict())

        if (decision.action == "finalize" or decision.tool == "finalize") and defer_finalize:
            return StepOutcome(decision=decision, requires_confirmation=True)

        outcome = self.execute_decision(session, decision, delegate=delegate)
        if outcome.terminal:
            return outcome

        state.stall = 0 if outcome.new_facts else state.stall + 1
        stuck = self._stuck_reasons(state)
        if stuck:
            trace.event("stalled", step=state.step, stall=state.stall, reasons=stuck)
            forced = Decision(
                action="finalize",
                tool="finalize",
                reason=f"{'；'.join(stuck)}，强制收尾",
                phase=Phase.REPORT,
            )
            result = self._finalize(
                state,
                trace,
                forced,
                status_override="stalled",
            )
            return StepOutcome(decision=forced, result=result, terminal=True)
        return outcome

    def execute_decision(
        self,
        session: RuntimeSession,
        decision: Decision,
        *,
        delegate: DelegateRunner | None = None,
    ) -> StepOutcome:
        """Execute an already-decided step (also used after human confirmation)."""
        state = session.state
        trace = session.trace

        if decision.action == "refuse":
            state.step += 1
            state.finish("refused", reason=decision.reason)
            trace.event("refused", step=state.step, reason=decision.reason)
            return StepOutcome(decision=decision, terminal=True)

        if decision.action == "finalize" or decision.tool == "finalize":
            result = self._finalize(state, trace, decision)
            return StepOutcome(decision=decision, result=result, terminal=True)

        if decision.action == "delegate":
            result = self._execute_delegate(state, decision, trace, delegate)
        else:
            result = self._execute_tool(state, decision, trace)
        new_facts = state.add_facts(result.facts, step=state.step)
        state.record_step(decision, result, new_facts, result.latency_ms)
        state.step += 1
        trace.event(
            "step_end",
            step=state.step - 1,
            tool=result.tool,
            ok=result.ok,
            new_facts=new_facts,
        )

        if result.terminal:
            state.finish("refused", reason=result.summary)
            trace.event("terminal_tool", tool=result.tool, summary=result.summary)
            return StepOutcome(decision=decision, result=result, new_facts=new_facts, terminal=True)
        return StepOutcome(decision=decision, result=result, new_facts=new_facts)

    def restore_session(
        self,
        *,
        image: Image.Image,
        question: str,
        modality: str | None,
        facts: list[Fact],
        steps: list[StepRecord],
        step: int,
        tool_counts: dict[str, int],
        stall: int,
        status: str,
        report: str,
        safe_mode: bool,
        verification: dict | None,
        refusal_reason: str | None,
        request_id: str,
        trace_path: str | Path | None,
    ) -> RuntimeSession:
        """Rebuild a RuntimeSession from a persisted controller state."""
        ctx = AgentContext(
            image=image,
            question=question,
            settings=self.settings,
            model=self.model,
            rag=self.rag,
            modality=modality,
            reporter=self.reporter,
        )
        state = AgentState(ctx)
        state.facts = {fact.key: fact for fact in facts}
        ctx.facts = state.facts
        state.steps = list(steps)
        state.step = step
        state.tool_counts = dict(tool_counts)
        state.stall = stall
        state.status = status
        state.report = report
        state.safe_mode = safe_mode
        state.verification = verification
        state.refusal_reason = refusal_reason
        trace = TraceRecorder(trace_path, request_id, append=True)
        trace.event(
            "resumed",
            step=step,
            status=status,
            facts=len(facts),
            message="controller restored from persisted state",
        )
        return RuntimeSession(
            ctx=ctx,
            state=state,
            trace=trace,
            request_id=request_id,
            started=time.perf_counter(),
        )

    def fail(self, session: RuntimeSession, reason: str, status: str = "failed") -> None:
        """Public failure hook used by a controller."""
        session.trace.event("runtime_failure", status=status, reason=reason)
        self._fallback(session.state, reason, status)

    # ------------------------------------------------------------------ 工具
    def _execute_delegate(
        self,
        state: AgentState,
        decision: Decision,
        trace: TraceRecorder,
        delegate: DelegateRunner | None,
    ) -> ToolResult:
        """把一次子任务交给 controller 起的子会话；父会话只收一条摘要事实。"""

        started = time.perf_counter()
        if delegate is None:
            return ToolResult(
                tool="delegate",
                ok=False,
                summary="当前运行时不支持委托（没有注入子会话执行器）",
                error="delegate_unavailable",
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        if state.tool_calls >= self.budget.max_tool_calls:
            raise BudgetExceeded("tool_calls", f"已达到工具调用上限 {self.budget.max_tool_calls}")
        count = state.tool_counts.get("delegate", 0)
        if count >= self.budget.max_per_tool:
            return ToolResult(
                tool="delegate",
                ok=False,
                summary=f"委托超过上限 {self.budget.max_per_tool} 次",
                error="per_tool_limit",
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        state.tool_counts["delegate"] = count + 1
        try:
            spec = DelegateSpec.from_arguments(
                decision.arguments,
                fallback_question=state.ctx.question,
            )
            outcome = delegate(spec)
        except Exception as exc:  # noqa: BLE001 - 子会话失败不能拖垮父会话
            result = ToolResult(
                tool="delegate",
                ok=False,
                summary=f"子会话失败：{type(exc).__name__}: {exc}",
                error="delegate_failed",
                latency_ms=(time.perf_counter() - started) * 1000,
            )
            trace.event("delegate", step=state.step, ok=False, error=result.error)
            return result
        fact = outcome.to_fact()
        result = ToolResult(
            tool="delegate",
            ok=outcome.ok,
            summary=outcome.summary(),
            data=outcome.to_dict(),
            error=outcome.error,
            latency_ms=outcome.latency_ms or (time.perf_counter() - started) * 1000,
            facts=[fact],
        )
        trace.event(
            "delegate",
            step=state.step,
            ok=result.ok,
            child_session_id=outcome.child_session_id,
            status=outcome.status,
            child_steps=outcome.steps,
        )
        return result

    def _execute_tool(
        self,
        state: AgentState,
        decision: Decision,
        trace: TraceRecorder,
    ) -> ToolResult:
        name = decision.tool
        if not name:
            return ToolResult(
                tool="",
                ok=False,
                summary="Planner 未给出工具名",
                error="missing_tool",
            )
        if state.tool_calls >= self.budget.max_tool_calls:
            raise BudgetExceeded("tool_calls", f"已达到工具调用上限 {self.budget.max_tool_calls}")
        count = state.tool_counts.get(name, 0)
        if count >= self.budget.max_per_tool:
            result = ToolResult(
                tool=name,
                ok=False,
                summary=f"工具 {name} 超过单工具上限 {self.budget.max_per_tool}",
                error="per_tool_limit",
            )
        else:
            state.tool_counts[name] = count + 1
            result = self.registry.execute(
                name,
                decision.arguments,
                state.ctx,
                timeout_s=self.settings.agent.tool_timeout_s,
            )
        trace.event(
            "tool_result",
            step=state.step,
            tool=result.tool,
            ok=result.ok,
            summary=result.summary,
            error=result.error,
            latency_ms=round(result.latency_ms, 1),
        )
        return result

    # ------------------------------------------------------------------ stuck
    def _stuck_reasons(self, state: AgentState) -> list[str]:
        """会话是否在原地打转；返回非空就强制收尾并记进 trace。

        三类信号：连续无新事实、连续相同决策、同一工具连续失败。
        """

        reasons: list[str] = []
        if state.stall >= _STALL_LIMIT:
            reasons.append(f"连续 {state.stall} 步没有新事实")
        repeated = _repeated_decision(state)
        if repeated:
            reasons.append(f"决策原地重复：{repeated}")
        failing = _repeated_failure(state)
        if failing:
            reasons.append(f"工具 {failing} 连续失败")
        return reasons

    # ------------------------------------------------------------------ 收尾
    def _finalize(
        self,
        state: AgentState,
        trace: TraceRecorder,
        decision: Decision,
        *,
        status_override: str | None = None,
    ) -> ToolResult | None:
        if state.tool_calls >= self.budget.max_tool_calls:
            self._fallback(state, "工具调用预算已耗尽，无法生成完整报告", status_override or "budget_exceeded")
            return None
        state.tool_counts["finalize"] = state.tool_counts.get("finalize", 0) + 1
        result = self.registry.execute("finalize", decision.arguments, state.ctx)
        state.record_step(decision, result, [], result.latency_ms)
        state.step += 1
        trace.event(
            "finalize",
            step=state.step - 1,
            ok=result.ok,
            summary=result.summary,
            error=result.error,
        )
        if not result.ok:
            self._fallback(state, result.error or result.summary, status_override or "failed")
            return result
        state.report = str(result.data.get("report") or "")
        state.verification = result.data.get("verification")
        state.safe_mode = bool(result.data.get("safe_mode"))
        if status_override:
            state.finish(status_override)
        else:
            state.finish("refused" if state.safe_mode else "completed")
        trace.event("completed", safe_mode=state.safe_mode, report_chars=len(state.report))
        return result

    def _fallback(self, state: AgentState, reason: str, status: str) -> None:
        body = (
            "### 影像所见\n"
            f"- 未能完成自动分析：{reason}。\n\n"
            "### 无法判断\n"
            "- 为避免在证据不足时生成结论，系统已降级为说明，不输出诊断。\n\n"
            "### 建议\n"
            "- 请由执业医师结合原始影像复核；必要时重新采集或补充检查。"
        )
        state.report = append_disclaimer(body, self.settings.safety)
        state.safe_mode = True
        state.finish(status, reason=reason)


__all__ = ["AgentRuntime"]
