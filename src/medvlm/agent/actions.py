"""Action / Observation 协议与轨迹重建。

事件流已经是会话的事实来源，但事件 payload 之前只是“随手拼的 dict”：
没有类型、没有和 action 的因果关系检查，UI/评测想知道“每一步发生了什么”
还得再写一遍 controller 的逻辑。

这里把 payload 收成一个很小的协议：

* :class:`Action` —— planner 决定的下一步（tool / finalize / refuse）；
* :class:`Observation` —— runtime 对该 action 的观察（结果、错误、耗时）；
* :func:`build_trajectory` —— 把事件列表还原成“动作-观察”配对，并报告
  孤儿 observation、缺观察的 action 等一致性问题。

它不重新执行任何工具，也不依赖 PIL / 模型，所以可以在测试、CLI、Web 里复用。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from medvlm.agent.events import Event, EventStore, EventType
from medvlm.agent.types import Decision, Phase, ToolResult

ActionType = Literal["tool", "finalize", "refuse"]


@dataclass(frozen=True)
class Action:
    """一次 planner 决策的类型化视图。"""

    type: str
    tool: str | None = None
    arguments: Mapping[str, Any] = field(default_factory=dict)
    reason: str = ""
    phase: str = Phase.GATHER.value

    @classmethod
    def from_decision(cls, decision: Decision) -> Action:
        return cls(
            type=decision.action,
            tool=decision.tool,
            arguments=dict(decision.arguments),
            reason=decision.reason,
            phase=decision.phase.value,
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> Action:
        return cls(
            type=str(payload.get("action") or payload.get("type") or "tool"),
            tool=payload.get("tool"),
            arguments=dict(payload.get("arguments") or {}),
            reason=str(payload.get("reason") or ""),
            phase=str(payload.get("phase") or Phase.GATHER.value),
        )

    def to_dict(self) -> dict[str, Any]:
        """与历史 payload 保持同形，避免旧事件/旧测试失效。"""
        return {
            "action": self.type,
            "tool": self.tool,
            "arguments": dict(self.arguments),
            "reason": self.reason,
            "phase": self.phase,
        }


@dataclass(frozen=True)
class Observation:
    """一次工具执行结果的类型化视图。"""

    cause: int | None = None
    tool: str = ""
    ok: bool = False
    summary: str = ""
    error: str | None = None
    latency_ms: float = 0.0
    facts: tuple[str, ...] = ()
    data_keys: tuple[str, ...] = ()

    @classmethod
    def from_tool_result(cls, result: ToolResult, *, cause: int | None) -> Observation:
        return cls(
            cause=cause,
            tool=result.tool,
            ok=result.ok,
            summary=result.summary,
            error=result.error,
            latency_ms=round(result.latency_ms, 1),
            facts=tuple(fact.key for fact in result.facts),
            data_keys=tuple(sorted(result.data)),
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], *, cause: int | None = None) -> Observation:
        return cls(
            cause=cause,
            tool=str(payload.get("tool") or ""),
            ok=bool(payload.get("ok")),
            summary=str(payload.get("summary") or ""),
            error=payload.get("error"),
            latency_ms=float(payload.get("latency_ms") or 0.0),
            facts=tuple(str(item) for item in payload.get("facts") or ()),
            data_keys=tuple(str(item) for item in payload.get("data_keys") or ()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "ok": self.ok,
            "summary": self.summary,
            "error": self.error,
            "latency_ms": self.latency_ms,
            "facts": list(self.facts),
            "data_keys": list(self.data_keys),
        }


@dataclass(frozen=True)
class TrajectoryStep:
    """一个 action 加上它对应的 observation（可能尚未出现）。"""

    index: int
    action_event_id: int
    action: Action
    observation: Observation | None = None
    confirmed: bool = False
    rejected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "action_event_id": self.action_event_id,
            "action": self.action.to_dict(),
            "observation": self.observation.to_dict() if self.observation else None,
            "confirmed": self.confirmed,
            "rejected": self.rejected,
        }


@dataclass(frozen=True)
class Trajectory:
    """一次会话的“动作-观察”序列 + 终态 + 一致性问题。"""

    session_id: str
    state: str
    status: str
    steps: tuple[TrajectoryStep, ...]
    event_count: int
    problems: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "state": self.state,
            "status": self.status,
            "event_count": self.event_count,
            "ok": self.ok,
            "problems": list(self.problems),
            "steps": [step.to_dict() for step in self.steps],
        }


def build_trajectory(events: Sequence[Event]) -> Trajectory:
    """把事件列表还原成逐步的 action/observation 配对。

    一致性规则（也是 P3 轨迹评测的种子）：

    * 每个 observation 的 ``cause`` 必须指向本会话中的一个 action；
    * 每个未拒绝的 action 最终应当有且只有一个 observation；
    * 同一个 action 出现第二个 observation 记为 ``duplicate_observation``。
    """
    session_id = events[0].session_id if events else ""
    state = ""
    status = ""
    problems: list[str] = []
    steps: list[TrajectoryStep] = []
    by_action: dict[int, int] = {}  # action_event_id -> index in steps
    confirmed: set[int] = set()
    rejected: set[int] = set()

    for event in events:
        if event.type == EventType.STATE_CHANGED:
            state = str(event.payload.get("state") or state)
        elif event.type == EventType.FINISHED:
            status = str(event.payload.get("status") or status)
        elif event.type == EventType.ACTION:
            steps.append(
                TrajectoryStep(
                    index=len(steps),
                    action_event_id=event.id,
                    action=Action.from_payload(event.payload),
                )
            )
            by_action[event.id] = len(steps) - 1
        elif event.type == EventType.OBSERVATION:
            cause = event.cause
            if cause is None or cause not in by_action:
                problems.append(f"orphan_observation:{event.id}")
                continue
            index = by_action[cause]
            step = steps[index]
            if step.observation is not None:
                problems.append(f"duplicate_observation:{event.id}")
                continue
            steps[index] = _replace(
                step,
                observation=Observation.from_payload(event.payload, cause=cause),
            )
        elif event.type == EventType.USER_DECISION:
            cause = event.cause
            if cause is None or cause not in by_action:
                continue
            index = by_action[cause]
            decision = str(event.payload.get("decision") or "")
            if decision == "confirm":
                confirmed.add(index)
            elif decision == "reject":
                rejected.add(index)

    final_steps: list[TrajectoryStep] = []
    for index, step in enumerate(steps):
        marked = _replace(step, confirmed=index in confirmed, rejected=index in rejected)
        final_steps.append(marked)
        if marked.observation is None and not marked.rejected:
            problems.append(f"action_without_observation:{step.action_event_id}")

    if not status and state == "rejected":
        status = "rejected"

    return Trajectory(
        session_id=session_id,
        state=state,
        status=status,
        steps=tuple(final_steps),
        event_count=len(events),
        problems=tuple(problems),
    )


def load_trajectory(store: EventStore, session_id: str) -> Trajectory:
    """从事件目录读取并重建一次会话。"""
    return build_trajectory(store.list(session_id))


def _replace(step: TrajectoryStep, **changes: Any) -> TrajectoryStep:
    data = {
        "index": step.index,
        "action_event_id": step.action_event_id,
        "action": step.action,
        "observation": step.observation,
        "confirmed": step.confirmed,
        "rejected": step.rejected,
    }
    data.update(changes)
    return TrajectoryStep(**data)


__all__ = [
    "Action",
    "ActionType",
    "Observation",
    "Trajectory",
    "TrajectoryStep",
    "build_trajectory",
    "load_trajectory",
]
