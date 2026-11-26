"""有界工具循环：Planner 决策 → 执行一个工具 → 事实回灌 → 再决策。

与 ``pipeline.py`` 的区别：
* pipeline 的顺序写死在代码里；
* Agent 的顺序由 Planner 决定，Runtime 只保证“一次一步、有预算、可审计”。

M1 不做多 Agent、不做反思循环、不做写入型工具——先把“可控的单 Agent”跑通。
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from PIL import Image

from medvlm.agent.budget import Budget, BudgetExceeded
from medvlm.agent.planner import Planner, RulePlanner
from medvlm.agent.registry import ToolRegistry
from medvlm.agent.state import AgentContext, AgentState
from medvlm.agent.tools import build_default_registry
from medvlm.agent.trace import TraceRecorder
from medvlm.agent.types import AgentResult, Decision, Phase, ToolResult
from medvlm.config import Settings
from medvlm.models.base import VisionLanguageModel
from medvlm.ports.models import VisionModel
from medvlm.rag.engine import RagEngine
from medvlm.safety import append_disclaimer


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

    def run(
        self,
        image: Image.Image,
        question: str | None = None,
        *,
        modality: str | None = None,
        request_id: str | None = None,
        trace_path: str | Path | None = None,
    ) -> AgentResult:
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
        try:
            self._loop(state, trace)
        except BudgetExceeded as exc:
            trace.event("budget_exceeded", code=exc.code, message=str(exc))
            self._finalize(
                state,
                trace,
                Decision(
                    action="finalize",
                    tool="finalize",
                    reason=f"预算耗尽：{exc}",
                    phase=Phase.REPORT,
                ),
                status_override="budget_exceeded",
            )
        except Exception as exc:  # noqa: BLE001 - 运行时必须给出可解释的失败结果
            trace.event("error", error=type(exc).__name__, message=str(exc))
            self._fallback(state, f"运行时异常：{type(exc).__name__}: {exc}", "failed")
        finally:
            latency_ms = (time.perf_counter() - started) * 1000
            trace.event("end", status=state.status, steps=state.step, latency_ms=round(latency_ms, 1))
            trace.close()

        if not state.report:
            self._fallback(state, state.refusal_reason or "未生成报告", state.status or "failed")

        return AgentResult(
            request_id=request_id,
            status=state.status,
            report=state.report,
            facts=list(state.facts.values()),
            steps=state.steps,
            model=getattr(self.model, "name", "unknown"),
            latency_ms=latency_ms,
            trace_path=str(trace.path) if trace.path else None,
            safe_mode=state.safe_mode,
            refusal_reason=state.refusal_reason,
            verification=state.verification,
            planner_fallback=getattr(self.planner, "fallback_count", 0),
        )

    # ------------------------------------------------------------------ 主循环
    def _loop(self, state: AgentState, trace: TraceRecorder) -> None:
        while True:
            self.budget.check(
                steps=state.step,
                tool_calls=state.tool_calls,
                per_tool=state.tool_counts,
                elapsed_s=state.elapsed_s,
            )
            decision = self.planner.decide(state)
            trace.event("decision", step=state.step, decision=decision.to_dict())

            if decision.action == "refuse":
                state.step += 1
                state.finish("refused", reason=decision.reason)
                trace.event("refused", step=state.step, reason=decision.reason)
                return

            if decision.action == "finalize" or decision.tool == "finalize":
                self._finalize(state, trace, decision)
                return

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
                return

            state.stall = 0 if new_facts else state.stall + 1
            if state.stall >= 2:
                trace.event("stalled", step=state.step, stall=state.stall)
                self._finalize(
                    state,
                    trace,
                    Decision(
                        action="finalize",
                        tool="finalize",
                        reason="连续两步没有新事实，强制收尾",
                        phase=Phase.REPORT,
                    ),
                    status_override="stalled",
                )
                return

    # ------------------------------------------------------------------ 工具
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
            result = self.registry.execute(name, decision.arguments, state.ctx)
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

    # ------------------------------------------------------------------ 收尾
    def _finalize(
        self,
        state: AgentState,
        trace: TraceRecorder,
        decision: Decision,
        *,
        status_override: str | None = None,
    ) -> None:
        if state.tool_calls >= self.budget.max_tool_calls:
            self._fallback(state, "工具调用预算已耗尽，无法生成完整报告", status_override or "budget_exceeded")
            return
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
            return
        state.report = str(result.data.get("report") or "")
        state.verification = result.data.get("verification")
        state.safe_mode = bool(result.data.get("safe_mode"))
        if status_override:
            state.finish(status_override)
        else:
            state.finish("refused" if state.safe_mode else "completed")
        trace.event("completed", safe_mode=state.safe_mode, report_chars=len(state.report))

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
