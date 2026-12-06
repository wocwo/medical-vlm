"""黄金轨迹回归：断言“每一步都对”，而不只是“最后有报告”。

这些用例是 M1 的合同测试：工具顺序、失败恢复、拒答、委托子会话。任何一条变了，
都意味着 Planner/Runtime 的行为变了，需要先解释再改断言。
"""

from __future__ import annotations

import json
from pathlib import Path

from medvlm.agent.actions import build_trajectory
from medvlm.agent.controller import AgentController
from medvlm.agent.events import EventStore
from medvlm.agent.planner import RulePlanner, ScriptedPlanner, parse_script
from medvlm.agent.registry import ToolRegistry, ToolSpec
from medvlm.agent.runtime import AgentRuntime
from medvlm.agent.tools import build_default_registry
from medvlm.config import Settings
from medvlm.models.mock import MockVLM


def _controller(
    tmp_path: Path,
    settings: Settings,
    planner,
    *,
    registry: ToolRegistry | None = None,
) -> AgentController:
    runtime = AgentRuntime(MockVLM(), None, settings, planner=planner, registry=registry)
    return AgentController(
        runtime,
        EventStore(tmp_path / "sessions"),
        confirmation_mode=False,
    )


def _observations(controller: AgentController) -> list[tuple[str, bool]]:
    return [
        (event.payload.get("tool") or "-", bool(event.payload.get("ok")))
        for event in controller.events()
        if event.type == "observation"
    ]


def test_golden_rule_planner_sequence(settings: Settings, synthetic_image, tmp_path: Path) -> None:
    controller = _controller(tmp_path, settings, RulePlanner())
    controller.start(synthetic_image, "这张 CT 有没有出血？")
    result = controller.run()

    assert result.status == "completed"
    assert not result.planner_fallback
    assert _observations(controller) == [
        ("imaging.quality", True),
        ("imaging.measure", True),
        ("safety.red_flags", True),
        ("finalize", True),
    ]
    assert build_trajectory(controller.events()).problems == ()


def test_golden_recovers_from_one_failing_tool(
    settings: Settings, synthetic_image, tmp_path: Path
) -> None:
    def flaky(ctx, args):
        raise RuntimeError("temporary failure")

    registry = build_default_registry()
    registry.register(ToolSpec("flaky", "always fails", flaky))
    script = parse_script("flaky,imaging.quality,imaging.measure,finalize")
    controller = _controller(tmp_path, settings, ScriptedPlanner(script), registry=registry)
    controller.start(synthetic_image, "这张 CT 有没有出血？")
    result = controller.run()

    assert result.status == "completed"
    assert _observations(controller) == [
        ("flaky", False),
        ("imaging.quality", True),
        ("imaging.measure", True),
        ("finalize", True),
    ]
    assert "measure" in {fact.key for fact in result.facts}
    assert build_trajectory(controller.events()).problems == ()


def test_golden_blank_image_refuses_before_the_model(
    settings: Settings, tmp_path: Path
) -> None:
    from PIL import Image

    blank = Image.new("L", (96, 96), 0)
    controller = _controller(tmp_path, settings, RulePlanner())
    controller.start(blank, "看看这张图")
    result = controller.run()

    assert result.status == "refused"
    # 工具本身成功，但质量闸门判定不可判读——拒答发生在第一次模型调用之前。
    assert _observations(controller) == [("imaging.quality", True)]
    assert build_trajectory(controller.events()).problems == ()


def test_golden_delegate_parent_and_child_sequences(
    settings: Settings, synthetic_image, tmp_path: Path
) -> None:
    script = parse_script(
        json.dumps(
            [
                {
                    "action": "delegate",
                    "arguments": {"question": "只量一次右额叶", "tools": ["imaging.measure"]},
                },
                {"action": "finalize", "reason": "子会话已交回测量"},
            ],
            ensure_ascii=False,
        )
    )
    controller = _controller(tmp_path, settings, ScriptedPlanner(script))
    controller.start(synthetic_image, "这张 CT 有没有出血？")
    controller.run()

    parent = _observations(controller)
    assert parent[0][0] == "delegate" and parent[0][1] is True
    assert parent[-1] == ("finalize", True)

    child_fact = next(fact for fact in controller.session.state.facts.values() if fact.kind == "delegate")
    child_id = child_fact.data["child_session_id"]
    child_events = EventStore(tmp_path / "sessions").list(child_id)
    child = [
        (event.payload.get("tool") or "-", bool(event.payload.get("ok")))
        for event in child_events
        if event.type == "observation"
    ]
    assert child == [("imaging.measure", True), ("finalize", True)]
    started = next(event for event in child_events if event.type == "session_started")
    assert started.payload["parent_session"] == controller.session_id
    assert build_trajectory(controller.events()).problems == ()
