"""P2: one bounded child session, linked by events and summarised as one fact."""

from __future__ import annotations

from pathlib import Path

import pytest

from medvlm.agent.actions import build_trajectory
from medvlm.agent.budget import Budget
from medvlm.agent.controller import AgentController, ControllerState
from medvlm.agent.delegate import DelegateError, DelegateSpec
from medvlm.agent.events import EventStore, EventType
from medvlm.agent.planner import RulePlanner, ScriptedPlanner
from medvlm.agent.runtime import AgentRuntime
from medvlm.agent.types import Decision, Phase
from medvlm.config import Settings
from medvlm.models.mock import MockVLM


def _delegate_decision(**arguments) -> Decision:
    return Decision(
        action="delegate",
        arguments={"question": "只量一次右额叶", "tools": ["imaging.measure"], **arguments},
        reason="把测量交给子会话",
        phase=Phase.GATHER,
    )


def _controller(
    tmp_path: Path,
    settings: Settings,
    *,
    decisions: list[Decision],
    budget: Budget | None = None,
) -> tuple[AgentController, EventStore]:
    runtime = AgentRuntime(
        MockVLM(),
        None,
        settings,
        planner=ScriptedPlanner(decisions),
        budget=budget,
    )
    store = EventStore(tmp_path / "sessions")
    controller = AgentController(runtime, store)
    return controller, store


def test_delegate_runs_child_session_and_returns_one_fact(tmp_path: Path, settings, synthetic_image):
    controller, store = _controller(
        tmp_path, settings, decisions=[_delegate_decision(), Decision(action="finalize", tool="finalize", phase=Phase.REPORT)]
    )
    controller.start(synthetic_image, "这张 CT 有没有出血？")
    result = controller.run()

    assert controller.state is ControllerState.FINISHED
    children = [sid for sid in store.session_ids() if sid != controller.session_id]
    assert len(children) == 1
    child_id = children[0]
    assert child_id.startswith("child-")

    child_events = store.list(child_id)
    assert child_events[0].type == EventType.SESSION_STARTED
    assert child_events[0].payload["parent_session"] == controller.session_id
    assert EventType.FINISHED in {event.type for event in child_events}
    child_actions = [event.payload["tool"] for event in child_events if event.type == EventType.ACTION]
    assert child_actions == ["imaging.measure", "finalize"]

    facts = [fact for fact in result.facts if fact.kind == "delegate"]
    assert len(facts) == 1
    fact = facts[0]
    assert fact.key == f"delegate:{child_id}"
    assert fact.data["child_session_id"] == child_id
    assert fact.data["status"] == "completed"
    assert fact.data["report"]
    assert fact.data["steps"] == 2

    parent_events = store.list(controller.session_id)
    action = next(event for event in parent_events if event.type == EventType.ACTION)
    assert action.payload["action"] == "delegate"
    observation = next(event for event in parent_events if event.type == EventType.OBSERVATION)
    assert observation.payload["ok"] is True
    assert "child_session_id" in observation.payload["data_keys"]
    assert build_trajectory(parent_events).problems == ()


def test_delegate_without_runner_fails_closed(tmp_path: Path, settings, synthetic_image):
    runtime = AgentRuntime(MockVLM(), None, settings, planner=RulePlanner())
    session = runtime.prepare(synthetic_image, "这张 CT 有没有出血？", trace_path=tmp_path / "trace.jsonl")
    direct = runtime.execute_decision(session, _delegate_decision(), delegate=None)
    assert direct.result is not None
    assert direct.result.ok is False
    assert direct.result.error == "delegate_unavailable"
    assert direct.new_facts == []


def test_delegate_unknown_child_tool_does_not_create_a_fact(tmp_path: Path, settings, synthetic_image):
    controller, store = _controller(
        tmp_path,
        settings,
        decisions=[
            _delegate_decision(tools=["imaging.nope"]),
            Decision(action="finalize", tool="finalize", phase=Phase.REPORT),
        ],
    )
    controller.start(synthetic_image, "这张 CT 有没有出血？")
    result = controller.run()

    assert [fact for fact in result.facts if fact.kind == "delegate"] == []
    observations = [event for event in store.list(controller.session_id) if event.type == EventType.OBSERVATION]
    assert observations[0].payload["ok"] is False
    assert "未知子工具" in observations[0].payload["summary"]
    assert len([sid for sid in store.session_ids() if sid != controller.session_id]) == 0


def test_delegate_counts_against_parent_per_tool_budget(tmp_path: Path, settings, synthetic_image):
    budget = Budget(max_steps=8, max_tool_calls=8, max_per_tool=1, max_wall_time_s=60.0)
    controller, store = _controller(
        tmp_path,
        settings,
        decisions=[
            _delegate_decision(),
            _delegate_decision(),
            Decision(action="finalize", tool="finalize", phase=Phase.REPORT),
        ],
        budget=budget,
    )
    controller.start(synthetic_image, "这张 CT 有没有出血？")
    result = controller.run()

    observations = [event for event in store.list(controller.session_id) if event.type == EventType.OBSERVATION]
    assert observations[0].payload["ok"] is True
    assert observations[1].payload["ok"] is False
    assert observations[1].payload["error"] == "per_tool_limit"
    assert len([fact for fact in result.facts if fact.kind == "delegate"]) == 1


def test_child_controller_cannot_delegate_again(tmp_path: Path, settings, synthetic_image):
    runtime = AgentRuntime(MockVLM(), None, settings, planner=RulePlanner())
    store = EventStore(tmp_path / "sessions")
    child = AgentController(runtime, store, allow_delegate=False)
    child.start(synthetic_image, "子任务")
    with pytest.raises(DelegateError, match="nested delegation"):
        child._run_child(DelegateSpec(question="再来一层"))  # noqa: SLF001 - 这是 P2 的边界，直接验证
    child.close()
