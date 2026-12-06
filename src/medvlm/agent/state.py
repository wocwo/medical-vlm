"""运行时状态：上下文 + 事实存储 + 步骤记录。

事实以 ``key`` 去重，Planner 只通过 ``has(key)`` / ``get(key)`` 判断“还缺什么”，
不需要知道工具内部实现。这样 Planner 可以是规则，也可以是 LLM。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from PIL import Image

from medvlm.agent.types import Decision, Fact, Phase, StepRecord, ToolResult
from medvlm.config import Settings
from medvlm.models.base import VisionLanguageModel
from medvlm.ports.models import VisionModel
from medvlm.rag.engine import RagEngine


@dataclass
class AgentContext:
    """一次请求里不会变的东西（图像、问题、模型、检索器）。"""

    image: Image.Image
    question: str
    settings: Settings
    model: VisionLanguageModel
    rag: RagEngine | None = None
    modality: str | None = None
    # Reporter 负责读图写报告；hybrid/cloud 下它可能与 planner 不同源。
    reporter: VisionModel | None = None
    # Runtime 会把它指向 AgentState.facts（同一个 dict 的引用），
    # 这样 finalize 工具不需要额外参数就能读到已收集的事实。
    facts: dict[str, Fact] = field(default_factory=dict)


@dataclass
class AgentState:
    ctx: AgentContext
    facts: dict[str, Fact] = field(default_factory=dict)
    steps: list[StepRecord] = field(default_factory=list)
    tool_counts: dict[str, int] = field(default_factory=dict)
    step: int = 0
    stall: int = 0
    # 复核拒绝会作为一条 observation 回灌，Planner 下一轮能看到；
    # 拒绝次数受限，避免和规则 Planner 无限拉锯。
    rejections: int = 0
    last_rejection: str | None = None
    status: str = "running"
    refusal_reason: str | None = None
    report: str = ""
    safe_mode: bool = False
    verification: dict | None = None
    started: float = field(default_factory=time.perf_counter)

    # ------------------------------------------------------------------ 事实
    def add_facts(self, facts: list[Fact] | tuple[Fact, ...], *, step: int | None = None) -> list[str]:
        """写入事实；返回本次**新增**的 key（重复 key 不算进展）。"""

        new_keys: list[str] = []
        for fact in facts:
            is_new = fact.key not in self.facts
            if step is not None:
                fact.step = step
            self.facts[fact.key] = fact
            if is_new and fact.key not in new_keys:
                new_keys.append(fact.key)
        return new_keys

    def has(self, key: str) -> bool:
        return key in self.facts

    def get(self, key: str) -> Fact | None:
        return self.facts.get(key)

    # ------------------------------------------------------------------ 步骤
    def record_step(
        self,
        decision: Decision,
        result: ToolResult | None,
        new_facts: list[str],
        elapsed_ms: float,
    ) -> None:
        self.steps.append(
            StepRecord(
                step=self.step,
                phase=decision.phase.value,
                decision=decision.to_dict(),
                result=result.to_dict() if result is not None else None,
                new_facts=new_facts,
                elapsed_ms=elapsed_ms,
            )
        )

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self.started

    @property
    def tool_calls(self) -> int:
        return sum(self.tool_counts.values())

    # ------------------------------------------------------------------ 收尾
    def finish(self, status: str, *, reason: str | None = None) -> None:
        self.status = status
        if reason is not None:
            self.refusal_reason = reason
        if status == "refused":
            self.safe_mode = True

    def phase(self) -> Phase:
        if self.has("measure") and self.has("rag"):
            return Phase.ANALYZE
        if self.has("quality") and self.has("measure"):
            return Phase.ANALYZE
        return Phase.GATHER
