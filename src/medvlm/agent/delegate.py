"""父子会话：把一段有界子任务委托给独立的会话执行。

P2 的最小委托闭环，刻意做小：

* **一个 delegate 动作**：Planner 给出 ``{"question": ..., "tools": [...]}``；
* **一个子会话**：子会话有自己的 ``session_id``、事件目录、trace 和预算，
  入口事件 ``session_started`` 里带 ``parent_session``，父会话的观察里带
  ``child_session_id``，两边可以互相找到；
* **一条事实**：子会话结束后，父会话只拿到一条 ``kind="delegate"`` 的事实
  （摘要 + 子报告 + 步数），不再把子会话的每一步塞进父上下文；
* **不嵌套**：子会话的 controller 关掉了委托，避免 A→B→C 的递归。

为什么不是“多 Agent 框架”：这里没有消息总线、没有角色编排、没有共享内存。
子会话只是“带独立审计轨迹的一次函数调用”，父会话仍然只有一个 Planner、
一条事件流。等真的需要两个 Agent 互相讨论，再谈下一层。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from medvlm.agent.types import Fact

DELEGATE = "delegate"

#: 子会话最多跑几步；再大就说明子任务没被切好。
DEFAULT_CHILD_STEPS = 4
MAX_CHILD_STEPS = 8
#: 子报告最多留多少字符进父事实，避免 state.json 被一份长报告撑大。
MAX_CHILD_REPORT_CHARS = 2000


class DelegateError(ValueError):
    """委托参数不合法，或当前运行时不允许委托。"""


@dataclass(frozen=True)
class DelegateSpec:
    """一次委托的输入：问什么、用哪些工具、跑多少步。"""

    question: str = ""
    tools: tuple[str, ...] = ()
    label: str = ""
    max_steps: int = DEFAULT_CHILD_STEPS

    @classmethod
    def from_arguments(
        cls,
        arguments: Mapping[str, Any] | None,
        *,
        fallback_question: str = "",
    ) -> DelegateSpec:
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            raise DelegateError("delegate 参数必须是对象")
        question = str(arguments.get("question") or fallback_question or "").strip()
        if not question:
            raise DelegateError("delegate 需要 question（子任务要回答什么）")
        raw_tools = arguments.get("tools") or ()
        if isinstance(raw_tools, str):
            raw_tools = (raw_tools,)
        if not isinstance(raw_tools, (list, tuple)):
            raise DelegateError("delegate.tools 必须是字符串列表")
        tools: list[str] = []
        for item in raw_tools:
            name = str(item).strip()
            if not name:
                raise DelegateError("delegate.tools 不能包含空工具名")
            if name not in tools:
                tools.append(name)
        raw_steps = arguments.get("max_steps", DEFAULT_CHILD_STEPS)
        try:
            max_steps = int(raw_steps)
        except (TypeError, ValueError) as exc:
            raise DelegateError("delegate.max_steps 必须是整数") from exc
        max_steps = max(1, min(max_steps, MAX_CHILD_STEPS))
        return cls(
            question=question,
            tools=tuple(tools),
            label=str(arguments.get("label") or "").strip(),
            max_steps=max_steps,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "tools": list(self.tools),
            "label": self.label,
            "max_steps": self.max_steps,
        }


@dataclass(frozen=True)
class DelegateOutcome:
    """子会话跑完之后，交回父会话的那一小包结果。"""

    child_session_id: str
    status: str
    report: str = ""
    safe_mode: bool = False
    steps: int = 0
    tool_calls: int = 0
    latency_ms: float = 0.0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """子会话到达了一个可用的终态才算成功；失败/预算耗尽不算。"""

        return self.error is None and self.status in {"completed", "refused"}

    def summary(self) -> str:
        head = f"子会话 {self.child_session_id} {self.status}"
        extra = f"{self.steps} 步 / {self.tool_calls} 次工具 / {self.latency_ms:.0f}ms"
        if self.error:
            return f"{head}：{self.error}（{extra}）"
        return f"{head}（{extra}）"

    def to_dict(self) -> dict[str, Any]:
        return {
            "child_session_id": self.child_session_id,
            "status": self.status,
            "report": self.report,
            "safe_mode": self.safe_mode,
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "latency_ms": round(self.latency_ms, 1),
            "error": self.error,
            **self.metadata,
        }

    def to_fact(self) -> Fact:
        key = f"delegate:{self.child_session_id}"
        return Fact(
            key=key,
            kind="delegate",
            summary=self.summary(),
            data={
                "child_session_id": self.child_session_id,
                "status": self.status,
                "safe_mode": self.safe_mode,
                "steps": self.steps,
                "tool_calls": self.tool_calls,
                "latency_ms": round(self.latency_ms, 1),
                "report": self.report[:MAX_CHILD_REPORT_CHARS],
                "error": self.error,
            },
            source="delegate",
        )


__all__ = [
    "DELEGATE",
    "DEFAULT_CHILD_STEPS",
    "MAX_CHILD_REPORT_CHARS",
    "MAX_CHILD_STEPS",
    "DelegateError",
    "DelegateOutcome",
    "DelegateSpec",
]
