"""LLM Planner 的契约测试：合法 JSON、代码块、非法输出与回退。"""

from __future__ import annotations

import json

import pytest
from PIL import Image

from medvlm.agent import (
    LLMPlanner,
    PlannerUnavailable,
    RulePlanner,
    allowed_actions,
    build_default_registry,
    guard_decision,
    parse_decision,
)
from medvlm.agent.policy import memory_lines, tool_count_line
from medvlm.agent.state import AgentContext, AgentState
from medvlm.agent.trace import TraceRecorder
from medvlm.agent.types import Decision, Fact, ToolResult
from medvlm.config import Settings
from medvlm.models.mock import MockVLM

REGISTRY = build_default_registry()


class ScriptedModel:
    name = "scripted"

    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, image, prompt, **kwargs) -> str:  # noqa: ANN001, ANN003
        self.prompts.append(prompt)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return str(response)


def make_state(settings: Settings | None = None, *, rag=None) -> AgentState:
    settings = settings or Settings()
    ctx = AgentContext(
        image=Image.new("RGB", (64, 64), (0, 0, 0)),
        question="这张 CT 有没有出血？",
        settings=settings,
        model=MockVLM(),
        rag=rag,
    )
    return AgentState(ctx)


def test_parse_valid_tool_decision():
    decision = parse_decision(
        '{"action":"tool","tool":"imaging.quality","arguments":{},"reason":"先看质量"}',
        REGISTRY,
    )
    assert decision.action == "tool"
    assert decision.tool == "imaging.quality"
    assert decision.reason == "先看质量"


def test_parse_code_fenced_json():
    raw = '```json\n{"action":"tool","tool":"imaging.measure","arguments":{"grid":3}}\n```'
    decision = parse_decision(raw, REGISTRY)
    assert decision.tool == "imaging.measure"
    assert decision.arguments == {"grid": 3}


def test_parse_unknown_tool_is_rejected():
    with pytest.raises(ValueError, match="未知工具"):
        parse_decision('{"action":"tool","tool":"rm -rf"}', REGISTRY)


def test_parse_unknown_arguments_are_rejected():
    with pytest.raises(ValueError, match="不支持参数"):
        parse_decision(
            '{"action":"tool","tool":"imaging.quality","arguments":{"grid":3}}', REGISTRY
        )


def test_parse_finalize_normalizes_tool():
    decision = parse_decision('{"action":"finalize","tool":"finalize","reason":"够了"}', REGISTRY)
    assert decision.action == "finalize"
    assert decision.phase.value == "report"


def test_invalid_then_valid_retries_without_fallback():
    model = ScriptedModel(["not json", '{"action":"tool","tool":"imaging.quality"}'])
    planner = LLMPlanner(model, REGISTRY)
    decision = planner.decide(make_state())
    assert decision.tool == "imaging.quality"
    assert planner.fallback_count == 0
    assert len(model.prompts) == 2
    assert "错误" in model.prompts[1]


def test_finalize_before_measure_is_retried():
    model = ScriptedModel(
        [
            '{"action":"finalize","reason":"done"}',
            '{"action":"tool","tool":"imaging.quality","arguments":{}}',
        ]
    )
    planner = LLMPlanner(model, REGISTRY)
    decision = planner.decide(make_state())
    assert decision.tool == "imaging.quality"
    assert planner.fallback_count == 0
    assert "imaging.quality" in model.prompts[1]
    assert "只允许" in model.prompts[1]


def test_parse_tool_name_as_action_is_normalized():
    decision = parse_decision(
        '{"action":"imaging.measure","arguments":{"grid":3},"reason":"测量"}',
        REGISTRY,
    )
    assert decision.action == "tool"
    assert decision.tool == "imaging.measure"
    assert decision.arguments == {"grid": 3}


def test_measure_before_quality_is_retried():
    model = ScriptedModel(
        [
            '{"action":"tool","tool":"imaging.measure","arguments":{"grid":3}}',
            '{"action":"tool","tool":"imaging.quality","arguments":{}}',
        ]
    )
    planner = LLMPlanner(model, REGISTRY)
    decision = planner.decide(make_state())
    assert decision.tool == "imaging.quality"
    assert planner.fallback_count == 0
    assert "quality" in model.prompts[1]


def test_duplicate_tool_is_retried():
    model = ScriptedModel(
        [
            '{"action":"tool","tool":"imaging.quality","arguments":{}}',
            '{"action":"tool","tool":"imaging.measure","arguments":{"grid":3}}',
        ]
    )
    planner = LLMPlanner(model, REGISTRY)
    state = make_state()
    state.add_facts([Fact(key="quality", kind="quality", summary="ok", data={"ok": True})])
    decision = planner.decide(state)
    assert decision.tool == "imaging.measure"
    assert planner.fallback_count == 0
    assert "不要重复" in model.prompts[1]


def test_refuse_after_good_quality_requires_measure():
    model = ScriptedModel(
        [
            '{"action":"refuse","reason":"看不出出血"}',
            '{"action":"tool","tool":"imaging.measure","arguments":{"grid":3}}',
        ]
    )
    planner = LLMPlanner(model, REGISTRY)
    state = make_state()
    state.add_facts([Fact(key="quality", kind="quality", summary="ok", data={"ok": True})])
    decision = planner.decide(state)
    assert decision.tool == "imaging.measure"
    assert planner.fallback_count == 0
    assert "measure" in model.prompts[1]


def test_refuse_after_measure_requires_red_flags():
    model = ScriptedModel(
        [
            '{"action":"refuse","reason":"测量完成，无需继续"}',
            '{"action":"tool","tool":"safety.red_flags","arguments":{}}',
        ]
    )
    planner = LLMPlanner(model, REGISTRY)
    state = make_state()
    state.add_facts(
        [
            Fact(key="quality", kind="quality", summary="ok", data={"ok": True}),
            Fact(key="measure", kind="measurement", summary="ok", data={"rois": []}),
        ]
    )
    decision = planner.decide(state)
    assert decision.tool == "safety.red_flags"
    assert planner.fallback_count == 0
    assert "red_flags" in model.prompts[1]


def test_refuse_after_all_facts_is_retried_to_finalize():
    model = ScriptedModel(
        [
            '{"action":"refuse","reason":"无需继续"}',
            '{"action":"finalize","reason":"证据已齐"}',
        ]
    )
    planner = LLMPlanner(model, REGISTRY)
    state = make_state()
    state.add_facts(
        [
            Fact(key="quality", kind="quality", summary="ok", data={"ok": True}),
            Fact(key="measure", kind="measurement", summary="ok", data={"rois": []}),
            Fact(key="red_flags", kind="safety", summary="none", data={"flags": []}),
        ]
    )
    decision = planner.decide(state)
    assert decision.action == "finalize"
    assert planner.fallback_count == 0
    assert "finalize" in model.prompts[1]


def test_refuse_before_quality_is_retried():
    model = ScriptedModel(
        [
            '{"action":"refuse","reason":"没有出血描述"}',
            '{"action":"tool","tool":"imaging.quality","arguments":{}}',
        ]
    )
    planner = LLMPlanner(model, REGISTRY)
    decision = planner.decide(make_state())
    assert decision.tool == "imaging.quality"
    assert planner.fallback_count == 0
    assert "quality" in model.prompts[1]


def test_refuse_is_allowed_after_quality_fact():
    model = ScriptedModel(['{"action":"refuse","reason":"图像不可判读"}'])
    planner = LLMPlanner(model, REGISTRY)
    state = make_state()
    state.add_facts(
        [Fact(key="quality", kind="quality", summary="bad", data={"ok": False})]
    )
    decision = planner.decide(state)
    assert decision.action == "refuse"
    assert planner.fallback_count == 0


def test_two_invalid_outputs_fall_back_to_rule_planner():
    model = ScriptedModel(["no", "still no"])
    planner = LLMPlanner(model, REGISTRY, fallback=RulePlanner())
    decision = planner.decide(make_state())
    assert decision.tool == "imaging.quality"
    assert planner.fallback_count == 1
    assert "回退" in decision.reason


def test_model_exception_falls_back_without_retry():
    model = ScriptedModel([RuntimeError("gpu oom")])
    planner = LLMPlanner(model, REGISTRY, fallback=RulePlanner())
    decision = planner.decide(make_state())
    assert decision.tool == "imaging.quality"
    assert planner.fallback_count == 1
    assert len(model.prompts) == 1


def test_planner_writes_raw_and_fallback_events(tmp_path):
    model = ScriptedModel(["not json", "not json"])
    planner = LLMPlanner(model, REGISTRY)
    trace = TraceRecorder(tmp_path / "trace.jsonl", "test")
    planner.attach_trace(trace)
    planner.decide(make_state())
    trace.close()

    events = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text("utf-8").splitlines()]
    kinds = [event["event"] for event in events]
    assert "planner_raw" in kinds
    assert "planner_parse_error" in kinds
    assert "planner_fallback" in kinds


def test_prompt_contains_tools_and_question():
    model = ScriptedModel(['{"action":"tool","tool":"imaging.quality","arguments":{}}'])
    planner = LLMPlanner(model, REGISTRY)
    planner.decide(make_state())
    prompt = model.prompts[0]
    assert "imaging.quality" in prompt
    assert "这张 CT 有没有出血？" in prompt
    assert "只能输出一个 JSON" in prompt
    assert "safety.red_flags" not in prompt


def test_allowed_actions_follow_state_machine():
    state = make_state()
    assert allowed_actions(state) == ["imaging.quality"]

    state.add_facts([Fact(key="quality", kind="quality", summary="ok", data={"ok": True})])
    assert allowed_actions(state) == ["imaging.measure"]

    state.add_facts([Fact(key="measure", kind="measurement", summary="ok", data={"rois": []})])
    assert allowed_actions(state) == ["safety.red_flags"]

    state.add_facts([Fact(key="red_flags", kind="safety", summary="none", data={"flags": []})])
    assert allowed_actions(state) == ["finalize"]


def test_bad_quality_only_allows_refuse():
    state = make_state()
    state.add_facts(
        [Fact(key="quality", kind="quality", summary="bad", data={"ok": False})]
    )
    assert allowed_actions(state) == ["refuse"]


def test_rag_is_optional_before_finalize_when_available():
    state = make_state(rag=object())
    state.add_facts(
        [
            Fact(key="quality", kind="quality", summary="ok", data={"ok": True}),
            Fact(key="measure", kind="measurement", summary="ok", data={"rois": []}),
        ]
    )
    assert allowed_actions(state) == ["rag.search", "safety.red_flags"]

    state.add_facts([Fact(key="red_flags", kind="safety", summary="none", data={"flags": []})])
    assert allowed_actions(state) == ["rag.search", "finalize"]

    state.add_facts([Fact(key="rag", kind="rag", summary="1 hit", data={})])
    assert allowed_actions(state) == ["finalize"]


def test_guard_reports_completed_tool_without_repeating():
    state = make_state()
    state.add_facts([Fact(key="quality", kind="quality", summary="ok", data={"ok": True})])
    error = guard_decision(state, "tool", "imaging.quality")
    assert "不要重复" in error
    assert "imaging.measure" in error


def test_memory_lines_and_tool_counts_are_compact():
    state = make_state()
    state.step = 1
    decision = Decision(action="tool", tool="imaging.quality", arguments={})
    result = ToolResult(
        tool="imaging.quality",
        ok=True,
        summary="图像质量合格",
        data={},
        facts=[Fact(key="quality", kind="quality", summary="ok", data={"ok": True})],
    )
    state.tool_counts["imaging.quality"] = 1
    state.record_step(decision, result, ["quality"], 12.0)

    lines = memory_lines(state)
    assert len(lines) == 1
    assert "第 1 步" in lines[0]
    assert "imaging.quality" in lines[0]
    assert "新增：quality" in lines[0]
    assert tool_count_line(state) == "imaging.quality=1"


def test_no_fallback_raises_and_writes_abort_event(tmp_path):
    model = ScriptedModel(["not json", "still not json"])
    planner = LLMPlanner(model, REGISTRY, allow_fallback=False)
    trace = TraceRecorder(tmp_path / "trace.jsonl", "test")
    planner.attach_trace(trace)

    with pytest.raises(PlannerUnavailable, match="没有给出可执行决策"):
        planner.decide(make_state())
    trace.close()

    events = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text("utf-8").splitlines()
    ]
    assert any(event["event"] == "planner_abort" for event in events)
    assert not any(event["event"] == "planner_fallback" for event in events)
    assert planner.fallback_count == 0
