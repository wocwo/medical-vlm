"""工具注册表：名称 → 描述 → 处理函数。

只做三件事：查表、校验参数类型、把异常包成 ``ToolResult(ok=False)``。
**不**在这里做权限/预算，预算属于 Runtime，工具保持“纯只读”。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from medvlm.agent.state import AgentContext
from medvlm.agent.types import ToolResult

Handler = Callable[[AgentContext, dict[str, Any]], ToolResult]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    handler: Handler
    parameters: dict[str, str] = field(default_factory=dict)


class ToolRegistry:
    def __init__(self, specs: Iterable[ToolSpec]) -> None:
        self._specs: dict[str, ToolSpec] = {}
        for spec in specs:
            if spec.name in self._specs:
                raise ValueError(f"工具重复注册: {spec.name}")
            self._specs[spec.name] = spec

    def names(self) -> list[str]:
        return sorted(self._specs)

    def subset(self, names: Iterable[str]) -> ToolRegistry:
        """按名称取子集，给子会话用；名字必须都存在，避免“静默少一个工具”。"""

        specs: list[ToolSpec] = []
        for name in names:
            spec = self._specs.get(name)
            if spec is None:
                raise KeyError(f"未知工具: {name}")
            specs.append(spec)
        return ToolRegistry(specs)

    def register(self, spec: ToolSpec) -> None:
        """注册一个工具；重复名称直接报错，避免 Planner 看到两个同名工具。"""
        if spec.name in self._specs:
            raise ValueError(f"工具重复注册: {spec.name}")
        self._specs[spec.name] = spec

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            }
            for spec in sorted(self._specs.values(), key=lambda item: item.name)
        ]

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def execute(self, name: str, arguments: dict[str, Any] | None, ctx: AgentContext) -> ToolResult:
        started = time.perf_counter()
        spec = self.get(name)
        if spec is None:
            return ToolResult(
                tool=name,
                ok=False,
                summary=f"未知工具: {name}",
                error="unknown_tool",
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return ToolResult(
                tool=name,
                ok=False,
                summary="工具参数必须是对象",
                error="invalid_arguments",
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        try:
            result = spec.handler(ctx, arguments)
        except Exception as exc:  # noqa: BLE001 - 工具失败不能拖垮整个 Agent
            return ToolResult(
                tool=name,
                ok=False,
                summary=f"工具执行失败: {type(exc).__name__}: {exc}",
                error="tool_exception",
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        result.latency_ms = (time.perf_counter() - started) * 1000
        return result


__all__ = ["Handler", "ToolRegistry", "ToolSpec"]
