"""Planner：决定下一步做什么。

M1 提供两个可替换实现：
* ``RulePlanner``：固定优先级（质量 → 测量 → 检索 → 危险信号 → 报告），
  用来证明运行时是通的，也是离线评估的基线；
* ``ScriptedPlanner``：按脚本执行，用来做确定性测试 / 演示 / 回放故障。

真正的 LLM Planner（TASK-002）只需实现 ``decide(state) -> Decision``，
运行时与工具层一行都不用改。
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Protocol

from medvlm.agent.state import AgentState
from medvlm.agent.types import Decision, Phase


class Planner(Protocol):
    def decide(self, state: AgentState) -> Decision:  # pragma: no cover - protocol
        ...


class RulePlanner:
    """确定性基线：先保证图能看，再量，再查，再收尾。"""

    def decide(self, state: AgentState) -> Decision:
        if not state.has("quality"):
            return Decision(
                action="tool",
                tool="imaging.quality",
                reason="先确认图像可用，避免在坏图上生成报告",
                phase=Phase.GATHER,
            )
        quality = state.get("quality")
        assert quality is not None
        if not quality.data.get("ok", False):
            return Decision(
                action="refuse",
                reason="质量闸门拒绝：" + "；".join(quality.data.get("reasons") or []),
                phase=Phase.REFUSED,
            )
        if not state.has("measure"):
            return Decision(
                action="tool",
                tool="imaging.measure",
                arguments={"grid": 3},
                reason="需要定量事实，不能凭肉眼描述",
                phase=Phase.GATHER,
            )
        if (
            state.ctx.rag is not None
            and state.ctx.settings.rag.enabled
            and not state.has("rag")
        ):
            return Decision(
                action="tool",
                tool="rag.search",
                arguments={"query": state.ctx.question},
                reason="查知识库，给鉴别诊断找可引用依据",
                phase=Phase.GATHER,
            )
        if not state.has("red_flags"):
            return Decision(
                action="tool",
                tool="safety.red_flags",
                arguments={"text": state.ctx.question},
                reason="检查题干中的危险信号，决定是否需要急诊提示",
                phase=Phase.GATHER,
            )
        reason = "质量、测量、检索与安全检查已完成"
        if state.last_rejection:
            # 上一版被复核否掉：明确带着原因重写，而不是原样再交一版。
            reason = f"按复核意见重写：{state.last_rejection}"
        return Decision(
            action="finalize",
            tool="finalize",
            arguments={"reason": reason},
            reason=reason,
            phase=Phase.REPORT,
        )


class ScriptedPlanner:
    """按预设脚本返回决策；脚本耗尽后自动 finalize。"""

    def __init__(self, decisions: Iterable[Decision]) -> None:
        self._queue: list[Decision] = list(decisions)

    @classmethod
    def from_script(cls, raw: str | Path) -> ScriptedPlanner:
        return cls(parse_script(raw))

    def decide(self, state: AgentState) -> Decision:
        if self._queue:
            return self._queue.pop(0)
        return Decision(
            action="finalize",
            tool="finalize",
            arguments={"reason": "脚本已执行完"},
            reason="脚本结束，收尾",
            phase=Phase.REPORT,
        )


def parse_script(raw: str | Path) -> list[Decision]:
    """支持三种写法：

    * ``"imaging.quality,imaging.measure,finalize"``（逗号分隔工具名）
    * ``'[{"tool": "imaging.measure"}, {"action": "finalize"}]'``（JSON 列表）
    * 指向上述内容的 ``.json`` / ``.txt`` 文件路径
    """

    text = str(raw).strip()
    if len(text) < 240 and "\n" not in text:
        path = Path(text)
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()

    if not text:
        return []
    if text.startswith("{"):
        raise ValueError("脚本 JSON 必须是列表，不能是单个对象")
    if text.startswith("["):
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError("脚本 JSON 必须是列表")
        return [_decision_from_mapping(item) for item in payload]

    decisions: list[Decision] = []
    for part in text.replace("\n", ",").split(","):
        name = part.strip()
        if not name:
            continue
        if name in {"finalize", "report"}:
            decisions.append(
                Decision(action="finalize", tool="finalize", reason="脚本指定收尾", phase=Phase.REPORT)
            )
        elif name in {"refuse", "stop"}:
            decisions.append(Decision(action="refuse", reason="脚本指定拒答", phase=Phase.REFUSED))
        else:
            decisions.append(Decision(action="tool", tool=name, reason="脚本指定调用"))
    return decisions


def _decision_from_mapping(item: object) -> Decision:
    if isinstance(item, str):
        return Decision(action="tool", tool=item, reason="脚本指定调用")
    if not isinstance(item, Mapping):
        raise ValueError(f"无法解析脚本项: {item!r}")
    action = str(item.get("action") or ("finalize" if item.get("tool") == "finalize" else "tool"))
    tool = item.get("tool")
    arguments = item.get("arguments") or {}
    if not isinstance(arguments, Mapping):
        raise ValueError("arguments 必须是对象")
    if action == "refuse":
        return Decision(action="refuse", reason=str(item.get("reason") or "脚本指定拒答"), phase=Phase.REFUSED)
    if action == "delegate":
        return Decision(
            action="delegate",
            arguments=dict(arguments),
            reason=str(item.get("reason") or "脚本指定委托"),
            phase=Phase.GATHER,
        )
    if action == "finalize":
        return Decision(
            action="finalize",
            tool="finalize",
            arguments=dict(arguments),
            reason=str(item.get("reason") or "脚本指定收尾"),
            phase=Phase.REPORT,
        )
    return Decision(
        action="tool",
        tool=str(tool) if tool else None,
        arguments=dict(arguments),
        reason=str(item.get("reason") or "脚本指定调用"),
        phase=Phase.GATHER,
    )


__all__ = ["Planner", "RulePlanner", "ScriptedPlanner", "parse_script"]
