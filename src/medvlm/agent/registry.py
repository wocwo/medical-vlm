"""工具注册表：名称 → 描述 → 处理函数。

只做三件事：查表、校验参数类型、把异常包成 ``ToolResult(ok=False)``。
**不**在这里做权限/预算，预算属于 Runtime，工具保持“纯只读”。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any

from medvlm.agent.state import AgentContext
from medvlm.agent.types import ToolResult

Handler = Callable[[AgentContext, dict[str, Any]], ToolResult]

# 工具是同步函数，超时后无法真正 kill；这里只负责“不再等它”，
# 让会话继续走预算/收尾，后台线程跑到结束自然回收。
_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="medvlm-tool")


class _ToolTimeout(RuntimeError):
    pass


def _run_with_timeout(
    handler: Handler, ctx: AgentContext, arguments: dict[str, Any], timeout_s: float
) -> ToolResult:
    future = _EXECUTOR.submit(handler, ctx, arguments)
    # 用 wait 判断“是否跑完”，而不是靠 TimeoutError 类型：工具自己也可能抛
    # TimeoutError（Python 3.11 起它就是 concurrent.futures 的超时类）。
    done, _ = wait([future], timeout=timeout_s)
    if not done:
        future.cancel()
        raise _ToolTimeout(f"{timeout_s:.1f}s")
    return future.result()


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

    def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None,
        ctx: AgentContext,
        *,
        timeout_s: float | None = None,
    ) -> ToolResult:
        """执行工具；``timeout_s`` 到了就停止等待并返回 ``tool_timeout``。

        工具是只读同步函数，无法强杀：超时只是让会话不再被这一步拖住，
        后台线程会自己跑完。最终的兜底仍是 Runtime 的总墙钟预算。
        """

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
            if timeout_s is None:
                result = spec.handler(ctx, arguments)
            else:
                result = _run_with_timeout(spec.handler, ctx, arguments, timeout_s)
        except _ToolTimeout as exc:
            return ToolResult(
                tool=name,
                ok=False,
                summary=f"工具 {name} 超时（{exc}），已放弃等待",
                error="tool_timeout",
                latency_ms=(time.perf_counter() - started) * 1000,
            )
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
