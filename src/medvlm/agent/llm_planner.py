"""LLM Planner：让模型在工具目录里选择下一步，而不是写死顺序。

约束是刻意的：
* 模型只输出一个 JSON 决策，不输出自由文本；
* 工具必须在注册表白名单里，参数必须是对象；
* 解析失败只修复一次，再失败回退到 ``RulePlanner``，不能让 2B 模型把运行时卡死；
* 每次原始输出、解析错误、回退都写 trace，方便复盘“为什么走了这一步”。
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from medvlm.agent.planner import Planner, RulePlanner
from medvlm.agent.registry import ToolRegistry
from medvlm.agent.state import AgentState
from medvlm.agent.tools import build_default_registry
from medvlm.agent.trace import TraceRecorder
from medvlm.agent.types import Decision, Phase
from medvlm.models.base import VisionLanguageModel

PLANNER_SYSTEM = """你是医学影像 Agent 的规划器。你只能输出一个 JSON 对象，不要输出解释、Markdown 或代码块。

可用动作：
1. {"action":"tool","tool":"<工具名>","arguments":{...},"reason":"<一句话>"}
2. {"action":"finalize","reason":"<为什么证据已经足够>"}
3. {"action":"refuse","reason":"<为什么不能继续>"}

规则：
- 第一步必须先 imaging.quality；没有 quality 事实时不能 refuse，也不能 finalize。
- 只有 quality.ok=false 才能直接 refuse；quality.ok=true 时必须先 imaging.measure，再完成 safety.red_flags，之后才能 finalize 或 refuse。rag.search 可选。
- action 只能是 "tool" / "finalize" / "refuse"；工具名必须放在 tool 字段，不能省略，也不能直接写进 action。
- 不要重复调用同一个工具超过 3 次；没有新信息时 finalize。
- 只有已经拿到 measure 事实才能 finalize；没有测量事实时不要编造数值。
- 工具名必须来自下面的目录；arguments 必须是对象。

正确示例：{"action":"tool","tool":"imaging.quality","arguments":{},"reason":"先检查图像质量"}
错误示例：{"action":"tool","arguments":{"grid":3}}  （缺少 tool 字段，无法判断调用哪个工具）"""


class LLMPlanner:
    """用视觉语言模型做一步决策；失败时回退到 RulePlanner。"""

    def __init__(
        self,
        model: VisionLanguageModel,
        registry: ToolRegistry | None = None,
        *,
        fallback: Planner | None = None,
        max_attempts: int = 2,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts 至少为 1")
        self.model = model
        self.registry = registry or build_default_registry()
        self.fallback = fallback or RulePlanner()
        self.max_attempts = max_attempts
        self.fallback_count = 0
        self._trace: TraceRecorder | None = None

    def attach_trace(self, trace: TraceRecorder) -> None:
        self._trace = trace

    def decide(self, state: AgentState) -> Decision:
        prompt = self._build_prompt(state)
        last_error = ""
        for attempt in range(self.max_attempts):
            self._event(
                "planner_request",
                attempt=attempt,
                prompt_chars=len(prompt),
                remaining_steps=max(0, state.ctx.settings.agent.max_steps - state.step),
            )
            try:
                raw = self.model.generate(
                    state.ctx.image,
                    prompt,
                    max_new_tokens=state.ctx.settings.agent.planner_max_tokens,
                    temperature=0.0,
                    do_sample=False,
                )
            except Exception as exc:  # noqa: BLE001 - 模型失败必须可降级
                last_error = f"{type(exc).__name__}: {exc}"
                self._event("planner_error", attempt=attempt, error=last_error)
                break

            self._event("planner_raw", attempt=attempt, raw=raw[:2000])
            try:
                decision = parse_decision(raw, self.registry)
            except ValueError as exc:
                last_error = str(exc)
                self._event("planner_parse_error", attempt=attempt, error=last_error)
                if attempt + 1 < self.max_attempts:
                    prompt = self._repair_prompt(prompt, raw, last_error)
                continue
            if decision.action == "finalize" and "measure" not in state.facts:
                last_error = "finalize 之前必须先获得 measure 事实"
                self._event("planner_guard_error", attempt=attempt, error=last_error)
                if attempt + 1 < self.max_attempts:
                    prompt = self._repair_prompt(prompt, raw, last_error)
                continue
            guard = self._order_guard(state, decision) or self._refuse_guard(state, decision)
            if guard:
                last_error = guard
                self._event("planner_guard_error", attempt=attempt, error=last_error)
                if attempt + 1 < self.max_attempts:
                    prompt = self._repair_prompt(prompt, raw, last_error)
                continue
            return decision

        self.fallback_count += 1
        self._event("planner_fallback", error=last_error or "unknown")
        decision = self.fallback.decide(state)
        return Decision(
            action=decision.action,
            tool=decision.tool,
            arguments=decision.arguments,
            reason=f"LLM Planner 回退：{last_error or '解析失败'}；{decision.reason}",
            phase=decision.phase,
        )

    @staticmethod
    def _order_guard(state: AgentState, decision: Decision) -> str:
        """先质量、后测量；已有事实的工具不重复调用。"""

        if decision.action != "tool" or not decision.tool:
            return ""
        if decision.tool == "imaging.measure" and "quality" not in state.facts:
            return "imaging.measure 之前必须先获得 quality 事实"
        fact_key = {
            "imaging.quality": "quality",
            "imaging.measure": "measure",
            "rag.search": "rag",
            "safety.red_flags": "red_flags",
        }.get(decision.tool)
        if fact_key and fact_key in state.facts:
            return (
                f"{decision.tool} 已执行并有 {fact_key} 事实，不要重复调用；"
                "请选择下一项未完成的工具（rag.search / safety.red_flags）或 finalize"
            )
        return ""

    @staticmethod
    def _refuse_guard(state: AgentState, decision: Decision) -> str:
        """拒答也必须以证据为前提：先看质量，质量合格后至少完成测量。"""

        if decision.action != "refuse":
            return ""
        quality = state.facts.get("quality")
        if quality is None:
            return "refuse 之前必须先获得 quality 事实"
        if quality.data.get("ok", True) and "measure" not in state.facts:
            return "quality 合格时，refuse 之前必须先获得 measure 事实"
        if quality.data.get("ok", True) and "red_flags" not in state.facts:
            return "measure 完成后、refuse 之前必须先完成 safety.red_flags"
        if quality.data.get("ok", True):
            return "质量、测量与安全检查都已完成，证据已齐，不能 refuse；请 finalize"
        return ""

    # ------------------------------------------------------------------ prompt
    def _build_prompt(self, state: AgentState) -> str:
        tools = "\n".join(
            f"- {item['name']}: {item['description']} 参数：{item['parameters']}"
            for item in self.registry.describe()
        )
        facts = "\n".join(
            f"- {fact.key}: {fact.summary}" for fact in state.facts.values()
        ) or "- （还没有事实）"
        return "\n".join(
            [
                PLANNER_SYSTEM,
                "",
                "【工具目录】",
                tools,
                "",
                f"【用户问题】{state.ctx.question}",
                f"【模态】{state.ctx.modality or '未指定'}",
                f"【已有事实】\n{facts}",
                f"【预算】已用 {state.step} 步、{state.tool_calls} 次工具调用；"
                f"上限 {state.ctx.settings.agent.max_steps} 步、"
                f"{state.ctx.settings.agent.max_tool_calls} 次。",
                "",
                "输出下一个 JSON 决策：",
            ]
        )

    def _repair_prompt(self, prompt: str, raw: str, error: str) -> str:
        return "\n".join(
            [
                prompt,
                "",
                "【上一次输出】",
                raw[:1000],
                f"【错误】{error}",
                "请只输出一个合法 JSON 对象，不要代码块，不要解释。",
            ]
        )

    def _event(self, kind: str, **payload: Any) -> None:
        if self._trace is not None:
            self._trace.event(kind, **payload)


def parse_decision(raw: str, registry: ToolRegistry) -> Decision:
    """把模型输出解析成受约束的 Decision；任何不合规都抛 ValueError。"""

    payload = _extract_json_object(raw)
    if not isinstance(payload, Mapping):
        raise ValueError("决策必须是 JSON 对象")

    action = str(payload.get("action") or "").strip().lower()
    tool = payload.get("tool")
    reason = str(payload.get("reason") or "").strip()
    arguments = payload.get("arguments") or {}

    # 2B 模型经常把工具名直接写进 action（例如 {"action":"imaging.measure"}），
    # 这是同一语义的格式变体，归一化后再做白名单与参数校验。
    if not tool and action in registry.names():
        tool = action
        action = "tool"

    if action == "finalize" or tool == "finalize":
        return Decision(action="finalize", tool="finalize", arguments={}, reason=reason, phase=Phase.REPORT)
    if action == "refuse":
        return Decision(action="refuse", reason=reason or "模型选择拒答", phase=Phase.REFUSED)
    if action != "tool":
        raise ValueError(f"未知 action: {action!r}")
    if not isinstance(tool, str) or not tool.strip():
        raise ValueError("tool 必须是非空字符串")
    tool = tool.strip()
    spec = registry.get(tool)
    if spec is None:
        raise ValueError(f"未知工具: {tool}")
    if not isinstance(arguments, Mapping):
        raise ValueError("arguments 必须是对象")
    extra = set(arguments) - set(spec.parameters)
    if extra:
        raise ValueError(f"工具 {tool} 不支持参数: {sorted(extra)}")
    return Decision(
        action="tool",
        tool=tool,
        arguments=dict(arguments),
        reason=reason,
        phase=Phase.GATHER,
    )


def _extract_json_object(raw: str) -> Any:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("没有找到 JSON 对象")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON 解析失败: {exc.msg}") from exc


__all__ = ["LLMPlanner", "PLANNER_SYSTEM", "parse_decision"]
