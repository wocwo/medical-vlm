"""Agent 的数据契约：决策、工具结果、事实、步骤记录。

这里刻意只放**可序列化的数据**，不放业务逻辑：
* Planner 只读 ``AgentState``，返回 ``Decision``；
* Runtime 只负责“执行一个 Decision → 写入 Fact → 再问 Planner”；
* Trace / CLI / 测试都消费同一份 ``to_dict()`` 输出。

这样做的好处是：换 Planner（规则 / Fake / 真 LLM）时，运行时和评测代码不用改。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


class Phase(str, Enum):
    """一个请求在状态机里的阶段。"""

    PLAN = "plan"
    GATHER = "gather"
    ANALYZE = "analyze"
    REPORT = "report"
    DONE = "done"
    REFUSED = "refused"


@dataclass
class Fact:
    """工具产出的、可被后续决策与报告引用的事实。

    ``key`` 是幂等键：同一个 key 重复写入只更新内容，不重复计数。
    """

    key: str
    kind: str
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    step: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "kind": self.kind,
            "summary": self.summary,
            "data": self.data,
            "source": self.source,
            "step": self.step,
        }


@dataclass
class ToolResult:
    """一次工具调用的结果。"""

    tool: str
    ok: bool
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    latency_ms: float = 0.0
    terminal: bool = False
    facts: list[Fact] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "ok": self.ok,
            "summary": self.summary,
            "data": self.data,
            "error": self.error,
            "latency_ms": round(self.latency_ms, 1),
            "terminal": self.terminal,
            "facts": [fact.to_dict() for fact in self.facts],
        }


@dataclass
class Decision:
    """Planner 的下一步：调用工具 / 生成报告 / 拒答 / 委托子任务。

    ``delegate`` 是 P2 引入的第四个动作：父会话把一段有界子任务交给子会话，
    子会话有自己的事件流、预算和 trace；父会话只拿回一条摘要事实。
    """

    action: Literal["tool", "finalize", "refuse", "delegate"]
    tool: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    phase: Phase = Phase.GATHER

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "tool": self.tool,
            "arguments": self.arguments,
            "reason": self.reason,
            "phase": self.phase.value,
        }


@dataclass
class StepRecord:
    """一步的审计记录，供 trace 与“哪一步引入了错误事实”的复盘。"""

    step: int
    phase: str
    decision: dict[str, Any]
    result: dict[str, Any] | None
    new_facts: list[str]
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "phase": self.phase,
            "decision": self.decision,
            "result": self.result,
            "new_facts": self.new_facts,
            "elapsed_ms": round(self.elapsed_ms, 1),
        }


@dataclass
class AgentResult:
    """一次 Agent 运行的最终产物。"""

    request_id: str
    status: str
    report: str
    facts: list[Fact]
    steps: list[StepRecord]
    model: str
    latency_ms: float
    trace_path: str | None = None
    safe_mode: bool = False
    refusal_reason: str | None = None
    verification: dict[str, Any] | None = None
    planner_fallback: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "report": self.report,
            "facts": [fact.to_dict() for fact in self.facts],
            "steps": [step.to_dict() for step in self.steps],
            "model": self.model,
            "latency_ms": round(self.latency_ms, 1),
            "trace_path": self.trace_path,
            "safe_mode": self.safe_mode,
            "refusal_reason": self.refusal_reason,
            "verification": self.verification,
            "planner_fallback": self.planner_fallback,
        }

    def to_markdown(self) -> str:
        body = self.report.strip()
        lines = [
            f"> Agent: `{self.status}` ｜ 模型: `{self.model}` ｜ 步骤: {len(self.steps)}"
            f" ｜ 耗时: {self.latency_ms:.0f} ms",
        ]
        if self.trace_path:
            lines.append(f"> Trace: `{self.trace_path}`")
        if self.refusal_reason and self.refusal_reason not in body:
            lines.append(f"> 拒答原因: {self.refusal_reason}")
        return "\n".join(lines) + "\n\n" + body
