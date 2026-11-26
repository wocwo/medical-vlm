"""LLM Planner：让模型在工具目录里选择下一步，而不是写死顺序。

约束是刻意的：
* 模型只输出一个 JSON 决策，不输出自由文本；
* 工具必须在注册表白名单里，参数必须是对象；
* 解析失败只修复一次，再失败回退到 ``RulePlanner``；no-fallback 模式则直接失败，
  用于测量模型真实自主完成率；
* 每次原始输出、解析错误、回退都写 trace，方便复盘“为什么走了这一步”。
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from medvlm.agent.planner import Planner, RulePlanner
from medvlm.agent.policy import (
    FINALIZE,
    REFUSE,
    allowed_actions,
    describe_actions,
    guard_decision,
    memory_lines,
    tool_count_line,
)
from medvlm.agent.registry import ToolRegistry
from medvlm.agent.state import AgentState
from medvlm.agent.tools import build_default_registry
from medvlm.agent.trace import TraceRecorder
from medvlm.agent.types import Decision, Phase
from medvlm.models.base import VisionLanguageModel
from medvlm.ports.models import TextModel

PLANNER_SYSTEM = """你是医学影像 Agent 的规划器。你只能输出一个 JSON 对象，不要输出解释、Markdown 或代码块。

输出格式：
1. {"action":"tool","tool":"<工具名>","arguments":{...},"reason":"<一句话>"}
2. {"action":"finalize","reason":"<为什么证据已经足够>"}
3. {"action":"refuse","reason":"<为什么不能继续>"}

规则：
- 只能从【当前允许动作】里选一个；不在列表里的动作会被运行时拒绝。
- 工具事实一旦产生就不会改变，不要重复调用同一个工具。
- 只有列表里出现 finalize 才能 finalize；只有列表里出现 refuse 才能 refuse。
- 如果上一步被拒绝，先读【工作记忆】里的错误，再换一个允许的动作。
- 不要编造数值；报告里的数值只能来自已有事实。
- arguments 必须是对象；工具名必须放在 tool 字段。

正确示例：{"action":"tool","tool":"imaging.quality","arguments":{},"reason":"先检查图像质量"}
错误示例：{"action":"tool","arguments":{"grid":3}}  （缺少 tool 字段）"""


class PlannerUnavailable(RuntimeError):
    """no-fallback 模式下，模型没有给出可执行决策。"""


class LLMPlanner:
    """用文本模型做一步决策；失败时按配置回退到 RulePlanner。

    ``model`` 优先实现 ``TextModel.complete``，此时 Planner 完全不接触影像；
    为了兼容 M1 的本地视觉模型，仍保留旧 ``generate(image, prompt)`` 路径。
    """

    def __init__(
        self,
        model: TextModel | VisionLanguageModel,
        registry: ToolRegistry | None = None,
        *,
        fallback: Planner | None = None,
        max_attempts: int = 2,
        allow_fallback: bool = True,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts 至少为 1")
        self.model = model
        self.registry = registry or build_default_registry()
        self.fallback = fallback or RulePlanner()
        self.max_attempts = max_attempts
        self.allow_fallback = allow_fallback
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
                raw = self._complete(state, prompt)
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
            error = guard_decision(state, decision.action, decision.tool)
            if error:
                last_error = error
                self._event("planner_guard_error", attempt=attempt, error=last_error)
                if attempt + 1 < self.max_attempts:
                    prompt = self._repair_prompt(prompt, raw, last_error)
                continue
            return decision

        if not self.allow_fallback:
            self._event("planner_abort", error=last_error or "unknown")
            raise PlannerUnavailable(
                f"LLM Planner 没有给出可执行决策：{last_error or '未知错误'}"
            )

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

    # ------------------------------------------------------------------ model
    def _complete(self, state: AgentState, prompt: str) -> str:
        complete = getattr(self.model, "complete", None)
        if callable(complete):
            return complete(
                prompt,
                max_new_tokens=state.ctx.settings.agent.planner_max_tokens,
                temperature=0.0,
                do_sample=False,
            )
        # 兼容 M1 的视觉模型：Planner 仍会看到原图，仅用于 local profile。
        return self.model.generate(
            state.ctx.image,
            prompt,
            max_new_tokens=state.ctx.settings.agent.planner_max_tokens,
            temperature=0.0,
            do_sample=False,
        )

    # ------------------------------------------------------------------ prompt
    def _build_prompt(self, state: AgentState) -> str:
        allowed = allowed_actions(state)
        tool_names = [name for name in allowed if name not in {FINALIZE, REFUSE}]
        tools = "\n".join(
            f"- {name}: {self.registry.get(name).description} 参数："
            f"{self.registry.get(name).parameters}"
            for name in tool_names
        ) or f"- 无（当前只能：{describe_actions(allowed)}）"
        facts = self._facts_text(state)
        memory = "\n".join(memory_lines(state))
        return "\n".join(
            [
                PLANNER_SYSTEM,
                "",
                "【当前允许动作】",
                describe_actions(allowed),
                "",
                "【当前可用工具】",
                tools,
                "",
                f"【用户问题】{state.ctx.question}",
                f"【模态】{state.ctx.modality or '未指定'}",
                f"【已有事实】\n{facts}",
                "",
                "【工作记忆：最近 3 步】",
                memory,
                f"【工具调用次数】{tool_count_line(state)}",
                f"【预算】已用 {state.step} 步、{state.tool_calls} 次工具调用；"
                f"上限 {state.ctx.settings.agent.max_steps} 步、"
                f"{state.ctx.settings.agent.max_tool_calls} 次。",
                "",
                f"下一步只能从这些动作中选一个：{describe_actions(allowed)}。",
                "只输出一个 JSON 对象，不要代码块，不要解释：",
            ]
        )

    @staticmethod
    def _facts_text(state: AgentState) -> str:
        if not state.facts:
            return "- （还没有事实）"
        lines: list[str] = []
        for fact in state.facts.values():
            lines.append(f"- {fact.key}: {fact.summary}")
            if fact.key == "measure":
                rois = fact.data.get("rois") or []
                if isinstance(rois, list) and rois:
                    top = sorted(
                        (item for item in rois if isinstance(item, dict)),
                        key=lambda item: float(item.get("max_hu") or 0.0),
                        reverse=True,
                    )[:3]
                    details = "；".join(
                        f"{item.get('roi')} max={item.get('max_hu')}HU "
                        f"area={item.get('high_area_mm2')}mm²"
                        for item in top
                    )
                    lines.append(
                        f"  - 共 {len(rois)} 个 ROI，这里只列最高 3 个：{details}"
                    )
        return "\n".join(lines)

    def _repair_prompt(self, prompt: str, raw: str, error: str) -> str:
        return "\n".join(
            [
                prompt,
                "",
                "【上一次输出】",
                raw[:1000],
                f"【错误】{error}",
                "你上一次选的动作不在【当前允许动作】里。",
                "请只从【当前允许动作】中选一个，输出合法 JSON，不要代码块，不要解释。",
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
