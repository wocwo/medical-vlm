"""Controller lifecycle tests: stepwise execution, events, confirmation, restore."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from medvlm.agent.actions import build_trajectory
from medvlm.agent.controller import AgentController, ControllerState
from medvlm.agent.events import EventSource, EventStore, EventType
from medvlm.agent.planner import RulePlanner, ScriptedPlanner
from medvlm.agent.runtime import AgentRuntime
from medvlm.agent.types import Decision, Phase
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
    image: Image.Image,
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


def test_controller_runs_and_records_action_observation(tmp_path: Path, settings, synthetic_image):
    controller = _controller(tmp_path, settings, synthetic_image, planner=_scripted())
    result = controller.run()

    assert controller.state is ControllerState.FINISHED
    assert result.report
    assert result.status in {"completed", "refused"}

    events = controller.events()
    types = [event.type for event in events]
    assert types[0] == EventType.SESSION_STARTED
    assert EventType.ACTION in types
    assert EventType.OBSERVATION in types
    assert types[-1] == EventType.FINISHED

    actions = [event for event in events if event.type == EventType.ACTION]
    observations = [event for event in events if event.type == EventType.OBSERVATION]
    assert actions and observations
    assert observations[0].cause == actions[0].id
    assert actions[0].payload["tool"] == "imaging.quality"


def test_controller_confirmation_defers_finalize(tmp_path: Path, settings, synthetic_image):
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
    assert controller.result().report == ""
    assert any(event.type == EventType.ACTION for event in controller.events())

    controller.confirm()
    assert controller.state is ControllerState.FINISHED
    assert controller.result().report
    assert any(event.type == EventType.USER_DECISION for event in controller.events())


def test_controller_reject_stops_without_report(tmp_path: Path, settings, synthetic_image):
    controller = _controller(
        tmp_path,
        settings,
        synthetic_image,
        confirmation_mode=True,
        planner=_scripted(),
    )
    while controller.state is ControllerState.RUNNING:
        controller.step()
    controller.reject("reviewer wants a re-read")
    # 第一次拒绝只是回灌给 Planner，会话还能再规划一轮。
    assert controller.state is ControllerState.RUNNING

    while controller.state is ControllerState.RUNNING:
        controller.step()
    assert controller.state is ControllerState.AWAITING_CONFIRMATION
    controller.reject("still wrong")
    assert controller.state is ControllerState.REJECTED
    assert controller.result().status == "rejected"
    decisions = [event for event in controller.events() if event.type == EventType.USER_DECISION]
    assert [event.payload["decision"] for event in decisions] == ["reject", "reject"]


def test_rejection_is_fed_back_to_the_planner(
    tmp_path: Path, settings, synthetic_image
) -> None:
    controller = _controller(
        tmp_path,
        settings,
        synthetic_image,
        confirmation_mode=True,
        planner=RulePlanner(),
    )
    while controller.state is ControllerState.RUNNING:
        controller.step()
    assert controller.state is ControllerState.AWAITING_CONFIRMATION
    rejected_action = [e for e in controller.events() if e.type == EventType.ACTION][-1]

    controller.reject("报告把正常说成出血")
    assert controller.state is ControllerState.RUNNING
    state = controller.session.state  # type: ignore[union-attr]
    assert state.rejections == 1
    assert state.last_rejection == "报告把正常说成出血"

    feedback = [
        event
        for event in controller.events()
        if event.type == EventType.OBSERVATION and event.source == EventSource.REVIEWER
    ]
    assert feedback
    assert feedback[-1].payload["error"] == "user_rejected"
    assert feedback[-1].cause == rejected_action.id

    outcome = controller.step()
    assert outcome is not None
    assert outcome.requires_confirmation
    assert outcome.decision is not None
    # 重写的 finalize 带着复核意见，而不是原样再交一版。
    assert "按复核意见重写" in outcome.decision.reason
    assert "报告把正常说成出血" in outcome.decision.reason
    assert controller.state is ControllerState.AWAITING_CONFIRMATION


def test_event_session_does_not_duplicate_trace_file(
    tmp_path: Path, settings, synthetic_image
) -> None:
    """事件流已经是事实来源，会话目录里不该再有一份 trace.jsonl。"""

    controller = _controller(tmp_path, settings, synthetic_image, planner=RulePlanner())
    result = controller.run()

    session_dir = controller.store.session_dir(controller.session_id)
    assert (session_dir / "events").is_dir()
    assert not (session_dir / "trace.jsonl").exists()
    assert result.trace_path is None
    assert build_trajectory(controller.events()).ok


def test_controller_save_and_restore(tmp_path: Path, settings, synthetic_image):
    controller = _controller(tmp_path, settings, synthetic_image, planner=RulePlanner())
    first = controller.step()
    assert first is not None
    assert controller.state is ControllerState.RUNNING
    controller.save()
    session_id = controller.session_id

    restored = AgentController.restore(
        _runtime(settings, RulePlanner()),
        EventStore(tmp_path / "sessions"),
        session_id,
    )
    assert restored.state is ControllerState.RUNNING
    assert "quality" in restored.session.state.facts  # type: ignore[union-attr]

    result = restored.run()
    assert restored.state is ControllerState.FINISHED
    assert result.report
    assert len(restored.events()) >= 4
