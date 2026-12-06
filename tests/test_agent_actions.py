"""Action / Observation 协议与轨迹重建的测试。"""

from __future__ import annotations

from pathlib import Path

from medvlm.agent.actions import (
    Action,
    Observation,
    build_trajectory,
    load_trajectory,
)
from medvlm.agent.controller import AgentController, ControllerState
from medvlm.agent.events import EventStore, EventType
from medvlm.agent.planner import RulePlanner, ScriptedPlanner
from medvlm.agent.runtime import AgentRuntime
from medvlm.agent.types import Decision, Phase, ToolResult
from medvlm.config import Settings
from medvlm.models.mock import MockVLM


def _runtime(settings: Settings, planner=None) -> AgentRuntime:
    return AgentRuntime(MockVLM(), None, settings, planner=planner or RulePlanner())


def _scripted() -> ScriptedPlanner:
    return ScriptedPlanner(
        [
            Decision(action="tool", tool="imaging.quality", phase=Phase.GATHER),
            Decision(
                action="tool",
                tool="imaging.measure",
                arguments={"grid": 3},
                phase=Phase.GATHER,
            ),
        ]
    )


def _controller(
    tmp_path: Path,
    settings: Settings,
    image,
    *,
    confirmation_mode: bool = False,
    planner=None,
) -> AgentController:
    controller = AgentController(
        _runtime(settings, planner),
        EventStore(tmp_path / "sessions"),
        confirmation_mode=confirmation_mode,
    )
    controller.start(image, "这张 CT 有没有出血？")
    return controller


def test_action_round_trips_through_payload() -> None:
    decision = Decision(
        action="tool",
        tool="imaging.measure",
        arguments={"grid": 3},
        reason="需要量化高密度",
        phase=Phase.GATHER,
    )
    action = Action.from_decision(decision)
    assert Action.from_payload(action.to_dict()) == action
    assert action.to_dict()["action"] == "tool"
    assert action.to_dict()["phase"] == "gather"


def test_action_from_payload_accepts_legacy_type_key() -> None:
    action = Action.from_payload({"type": "finalize", "reason": "信息够了"})
    assert action.type == "finalize"
    assert action.tool is None
    assert action.arguments == {}


def test_observation_from_tool_result_keeps_keys() -> None:
    result = ToolResult(
        tool="imaging.quality",
        ok=True,
        summary="质量可评估",
        data={"metrics": {"snr": 12.0}},
        latency_ms=12.34,
    )
    observation = Observation.from_tool_result(result, cause=7)
    assert observation.cause == 7
    assert observation.latency_ms == 12.3
    assert observation.data_keys == ("metrics",)
    assert Observation.from_payload(observation.to_dict(), cause=7) == observation


def test_build_trajectory_pairs_action_with_observation(
    tmp_path: Path, settings: Settings, synthetic_image
) -> None:
    controller = _controller(tmp_path, settings, synthetic_image, planner=_scripted())
    controller.run()

    trajectory = load_trajectory(controller.store, controller.session_id)
    assert trajectory.ok, trajectory.problems
    assert trajectory.state == ControllerState.FINISHED.value or trajectory.state == "finished"
    assert trajectory.status == "completed"
    assert len(trajectory.steps) == 3
    assert all(step.observation is not None for step in trajectory.steps)
    assert trajectory.steps[0].action.tool == "imaging.quality"
    assert trajectory.steps[0].observation is not None
    assert trajectory.steps[0].observation.ok is True


def test_build_trajectory_flags_orphan_and_missing_observations(tmp_path: Path) -> None:
    store = EventStore(tmp_path / "sessions")
    session_id = "sess-orphan"
    store.ensure_session(session_id)
    action = store.append(
        session_id,
        EventType.ACTION,
        "agent",
        Action(type="tool", tool="imaging.quality").to_dict(),
    )
    store.append(
        session_id,
        EventType.OBSERVATION,
        "runtime",
        Observation(tool="imaging.quality", ok=True, summary="ok").to_dict(),
        cause=999,
    )

    trajectory = build_trajectory(store.list(session_id))
    assert "orphan_observation:" in " ".join(trajectory.problems)
    assert f"action_without_observation:{action.id}" in trajectory.problems
    assert trajectory.ok is False


def test_build_trajectory_flags_duplicate_observation(tmp_path: Path) -> None:
    store = EventStore(tmp_path / "sessions")
    session_id = "sess-duplicate"
    store.ensure_session(session_id)
    action = store.append(
        session_id,
        EventType.ACTION,
        "agent",
        Action(type="tool", tool="imaging.quality").to_dict(),
    )
    payload = Observation(tool="imaging.quality", ok=True, summary="ok").to_dict()
    store.append(session_id, EventType.OBSERVATION, "runtime", payload, cause=action.id)
    store.append(session_id, EventType.OBSERVATION, "runtime", payload, cause=action.id)

    trajectory = build_trajectory(store.list(session_id))
    assert len(trajectory.problems) == 1
    assert "duplicate_observation:" in trajectory.problems[0]
    assert trajectory.steps[0].observation is not None


def test_build_trajectory_marks_confirmation(
    tmp_path: Path, settings: Settings, synthetic_image
) -> None:
    controller = _controller(
        tmp_path,
        settings,
        synthetic_image,
        confirmation_mode=True,
        planner=_scripted(),
    )
    while controller.state is ControllerState.RUNNING:
        controller.step()
    assert controller.state is ControllerState.AWAITING_CONFIRMATION

    pending = build_trajectory(controller.events())
    last = pending.steps[-1]
    assert last.action.type == "finalize"
    assert last.observation is None
    assert not pending.ok  # 最终决策还没执行：缺观察是预期内的

    controller.confirm()
    finished = build_trajectory(controller.events())
    assert finished.ok, finished.problems
    assert finished.steps[-1].confirmed is True
    assert finished.steps[-1].observation is not None


def test_build_trajectory_marks_rejection(
    tmp_path: Path, settings: Settings, synthetic_image
) -> None:
    controller = _controller(
        tmp_path,
        settings,
        synthetic_image,
        confirmation_mode=True,
        planner=_scripted(),
    )
    while controller.state is ControllerState.RUNNING:
        controller.step()
    controller.reject("需要重新测量")

    trajectory = build_trajectory(controller.events())
    assert trajectory.ok, trajectory.problems
    assert trajectory.steps[-1].rejected is True
    # 拒绝会回灌成一条 observation，而不是一个没有下文的 action。
    feedback = trajectory.steps[-1].observation
    assert feedback is not None
    assert feedback.error == "user_rejected"
    assert feedback.summary.startswith("复核拒绝")
    assert trajectory.status != "rejected"

    while controller.state is ControllerState.RUNNING:
        controller.step()
    controller.reject("二次驳回")

    final = build_trajectory(controller.events())
    assert final.ok, final.problems
    assert final.status == "rejected"


def test_session_ids_lists_only_valid_sessions(tmp_path: Path) -> None:
    store = EventStore(tmp_path / "sessions")
    store.ensure_session("sess-a")
    store.ensure_session("sess-b")
    (store.root / "not a session").mkdir()

    assert store.session_ids() == ["sess-a", "sess-b"]
