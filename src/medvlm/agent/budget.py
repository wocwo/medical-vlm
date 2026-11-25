"""预算：步数、工具调用次数、单工具次数、墙钟时间。

预算不是“防止程序崩溃”，而是产品约束：
* 单次请求最多 16 次工具调用，避免一个坏 Planner 把 GPU 时间烧光；
* 同一工具最多 3 次，避免“检索 → 改词 → 再检索”无限循环；
* 连续 2 步没有新事实就强制收尾（由 Runtime 判断）。

超预算抛 ``BudgetExceeded``，Runtime 负责降级成“事实清单 + 说明”，
而不是把半截报告当成功结果返回。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


class BudgetExceeded(RuntimeError):
    """预算耗尽。``code`` 便于测试与日志分类。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Budget:
    max_steps: int = 12
    max_tool_calls: int = 16
    max_per_tool: int = 3
    max_wall_time_s: float = 180.0

    def validate(self) -> Budget:
        if self.max_steps <= 0:
            raise ValueError("agent.max_steps 必须为正数")
        if self.max_tool_calls <= 0:
            raise ValueError("agent.max_tool_calls 必须为正数")
        if self.max_per_tool <= 0:
            raise ValueError("agent.max_per_tool 必须为正数")
        if self.max_per_tool > self.max_tool_calls:
            raise ValueError("agent.max_per_tool 不能大于 agent.max_tool_calls")
        if self.max_wall_time_s <= 0:
            raise ValueError("agent.max_wall_time_s 必须为正数")
        return self

    def check(
        self,
        *,
        steps: int = 0,
        tool_calls: int = 0,
        per_tool: Mapping[str, int] | None = None,
        elapsed_s: float = 0.0,
    ) -> None:
        self.validate()
        if steps >= self.max_steps:
            raise BudgetExceeded("steps", f"已达到步数上限 {self.max_steps}")
        if tool_calls >= self.max_tool_calls:
            raise BudgetExceeded("tool_calls", f"已达到工具调用上限 {self.max_tool_calls}")
        if elapsed_s >= self.max_wall_time_s:
            raise BudgetExceeded("wall_time", f"已超过墙钟预算 {self.max_wall_time_s:.0f}s")
        for name, count in (per_tool or {}).items():
            if count > self.max_per_tool:
                raise BudgetExceeded("per_tool", f"工具 {name} 调用次数超过 {self.max_per_tool}")
