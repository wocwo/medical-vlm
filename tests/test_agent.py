"""M1 Agent 的单元测试：数据契约、预算、注册表、工具、Planner、运行时。

全部跑在 MockVLM + 合成图上，不依赖 GPU / 权重 / 网络。
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
from PIL import Image

from medvlm.agent import AgentRuntime, RulePlanner, ScriptedPlanner, parse_script
from medvlm.agent.budget import Budget, BudgetExceeded
from medvlm.agent.registry import ToolRegistry, ToolSpec
from medvlm.agent.report import _build_prompt, sanitize_report
from medvlm.agent.state import AgentContext, AgentState
from medvlm.agent.tools import (
    build_default_registry,
    tool_finalize,
    tool_measure,
    tool_quality,
    tool_rag,
    tool_red_flags,
)
from medvlm.agent.types import AgentResult, Decision, Fact, Phase, StepRecord, ToolResult
from medvlm.config import Settings
from medvlm.models.mock import MockVLM


def make_ctx(
    settings: Settings,
    image: Image.Image,
    question: str = "这张 CT 有没有出血？",
    *,
    rag=None,
    modality: str | None = None,
) -> AgentContext:
    return AgentContext(
        image=image,
        question=question,
        settings=settings,
        model=MockVLM(),
        rag=rag,
        modality=modality,
    )


def blank_image(size: int = 64) -> Image.Image:
    return Image.new("RGB", (size, size), (0, 0, 0))


# --------------------------------------------------------------------- 数据契约
def test_fact_to_dict_round_trip():
    fact = Fact(key="measure", kind="measurement", summary="s", data={"a": 1}, source="t", step=2)
    payload = fact.to_dict()
    assert payload["key"] == "measure"
    assert payload["data"] == {"a": 1}
    assert payload["step"] == 2


def test_tool_result_to_dict_serializes_facts():
    fact = Fact(key="quality", kind="quality", summary="ok")
    result = ToolResult(tool="imaging.quality", ok=True, summary="ok", facts=[fact], latency_ms=1.234)
    payload = result.to_dict()
    assert payload["tool"] == "imaging.quality"
    assert payload["latency_ms"] == 1.2
    assert payload["facts"][0]["key"] == "quality"


def test_decision_to_dict_uses_phase_value():
    decision = Decision(action="tool", tool="imaging.measure", arguments={"grid": 3}, phase=Phase.GATHER)
    payload = decision.to_dict()
    assert payload["action"] == "tool"
    assert payload["phase"] == "gather"
    assert payload["arguments"] == {"grid": 3}


def test_agent_result_to_dict_and_markdown():
    result = AgentResult(
        request_id="r1",
        status="completed",
        report="### 影像所见\n- ok",
        facts=[],
        steps=[StepRecord(0, "gather", {}, None, ["quality"], 1.0)],
        model="mock",
        latency_ms=12.3,
        trace_path="t.jsonl",
        safe_mode=False,
    )
    payload = result.to_dict()
    assert payload["status"] == "completed"
    assert payload["steps"][0]["new_facts"] == ["quality"]
    text = result.to_markdown()
    assert "completed" in text
    assert "t.jsonl" in text
    assert "### 影像所见" in text


# --------------------------------------------------------------------- 预算
def test_budget_defaults_are_valid():
    budget = Budget()
    assert budget.validate() is budget
    assert budget.max_steps == 12
    assert budget.max_tool_calls == 16


def test_budget_rejects_non_positive_steps():
    with pytest.raises(ValueError):
        Budget(max_steps=0).validate()


def test_budget_rejects_per_tool_above_total():
    with pytest.raises(ValueError):
        Budget(max_tool_calls=2, max_per_tool=3).validate()


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"steps": 3}, "steps"),
        ({"tool_calls": 3}, "tool_calls"),
        ({"per_tool": {"imaging.measure": 3}}, "per_tool"),
        ({"elapsed_s": 11.0}, "wall_time"),
    ],
)
def test_budget_check_raises_specific_codes(kwargs, code):
    budget = Budget(max_steps=2, max_tool_calls=2, max_per_tool=2, max_wall_time_s=10)
    with pytest.raises(BudgetExceeded) as exc:
        budget.check(**kwargs)
    assert exc.value.code == code


# --------------------------------------------------------------------- 状态
def test_state_add_facts_dedupes_and_reports_new_keys():
    state = AgentState(make_ctx(Settings(), blank_image()))
    first = Fact(key="quality", kind="quality", summary="ok")
    second = Fact(key="quality", kind="quality", summary="updated")
    assert state.add_facts([first], step=0) == ["quality"]
    assert state.add_facts([second], step=1) == []
    assert state.get("quality").summary == "updated"


def test_state_tool_calls_sums_counts():
    state = AgentState(make_ctx(Settings(), blank_image()))
    state.tool_counts = {"imaging.quality": 2, "imaging.measure": 1}
    assert state.tool_calls == 3


def test_state_phase_gather_then_analyze():
    state = AgentState(make_ctx(Settings(), blank_image()))
    assert state.phase() == Phase.GATHER
    state.add_facts([Fact(key="quality", kind="quality", summary="ok")])
    state.add_facts([Fact(key="measure", kind="measurement", summary="m")])
    assert state.phase() == Phase.ANALYZE


def test_state_finish_refused_sets_safe_mode():
    state = AgentState(make_ctx(Settings(), blank_image()))
    state.finish("refused", reason="bad image")
    assert state.status == "refused"
    assert state.safe_mode is True
    assert state.refusal_reason == "bad image"


# --------------------------------------------------------------------- 注册表
def test_registry_lists_and_describes_tools():
    registry = build_default_registry()
    names = registry.names()
    assert names == sorted(names)
    assert "imaging.quality" in names
    assert "finalize" in names
    described = registry.describe()
    assert any(item["name"] == "imaging.measure" for item in described)


def test_registry_unknown_tool_returns_error_result():
    registry = ToolRegistry([])
    result = registry.execute("nope", {}, make_ctx(Settings(), blank_image()))
    assert result.ok is False
    assert result.error == "unknown_tool"


def test_registry_rejects_non_dict_arguments():
    registry = ToolRegistry([ToolSpec("x", "d", lambda ctx, args: ToolResult("x", True, "ok"))])
    result = registry.execute("x", "not-a-dict", make_ctx(Settings(), blank_image()))
    assert result.ok is False
    assert result.error == "invalid_arguments"


def test_registry_wraps_handler_exception():
    def boom(ctx, args):
        raise RuntimeError("kaboom")

    registry = ToolRegistry([ToolSpec("boom", "d", boom)])
    result = registry.execute("boom", {}, make_ctx(Settings(), blank_image()))
    assert result.ok is False
    assert result.error == "tool_exception"
    assert "kaboom" in result.summary


def test_registry_times_out_without_blocking_the_session():
    import time

    def slow(ctx, args):
        time.sleep(0.4)
        return ToolResult("slow", True, "done")

    registry = ToolRegistry([ToolSpec("slow", "d", slow)])
    started = time.perf_counter()
    result = registry.execute("slow", {}, make_ctx(Settings(), blank_image()), timeout_s=0.05)
    elapsed = time.perf_counter() - started

    assert result.ok is False
    assert result.error == "tool_timeout"
    assert "超时" in result.summary
    assert elapsed < 0.35  # 不等慢工具跑完


def test_registry_timeout_still_reports_handler_exceptions():
    def boom(ctx, args):
        raise RuntimeError("kaboom")

    registry = ToolRegistry([ToolSpec("boom", "d", boom)])
    result = registry.execute("boom", {}, make_ctx(Settings(), blank_image()), timeout_s=5.0)
    assert result.error == "tool_exception"
    assert "kaboom" in result.summary


def test_registry_timeout_does_not_swallow_a_tools_own_timeout_error():
    def own_timeout(ctx, args):
        raise TimeoutError("upstream HTTP timeout")

    registry = ToolRegistry([ToolSpec("slow_api", "d", own_timeout)])
    result = registry.execute(
        "slow_api", {}, make_ctx(Settings(), blank_image()), timeout_s=5.0
    )
    assert result.error == "tool_exception"
    assert "upstream HTTP timeout" in result.summary


def test_registry_register_rejects_duplicate_name():
    registry = ToolRegistry([ToolSpec("x", "d", lambda ctx, args: ToolResult("x", True, "ok"))])
    with pytest.raises(ValueError):
        registry.register(ToolSpec("x", "d", lambda ctx, args: ToolResult("x", True, "ok")))


# --------------------------------------------------------------------- 工具
def test_quality_tool_passes_clear_image(settings: Settings, synthetic_image: Image.Image):
    result = tool_quality(make_ctx(settings, synthetic_image), {})
    assert result.ok is True
    assert result.terminal is False
    assert result.facts[0].key == "quality"


def test_quality_tool_marks_blank_image_terminal(settings: Settings):
    result = tool_quality(make_ctx(settings, blank_image()), {})
    assert result.facts[0].data["ok"] is False
    assert result.terminal is True


def test_measure_tool_returns_nine_rois(settings: Settings, synthetic_image: Image.Image):
    result = tool_measure(make_ctx(settings, synthetic_image), {"grid": 3})
    assert result.ok is True
    assert len(result.data["rois"]) == 9
    assert "max_hu" in result.data


def test_measure_tool_rejects_invalid_grid(settings: Settings, synthetic_image: Image.Image):
    result = tool_measure(make_ctx(settings, synthetic_image), {"grid": 5})
    assert result.ok is False
    assert result.error == "invalid_arguments"


def test_measure_tool_rejects_non_numeric_grid(settings: Settings, synthetic_image: Image.Image):
    result = tool_measure(make_ctx(settings, synthetic_image), {"grid": "three"})
    assert result.ok is False
    assert result.error == "invalid_arguments"


def test_rag_tool_without_engine_reports_disabled(settings: Settings, synthetic_image: Image.Image):
    result = tool_rag(make_ctx(settings, synthetic_image, rag=None), {})
    assert result.ok is False
    assert result.error == "rag_disabled"


class FakeRag:
    def retrieve(self, query, query_hint=None):
        return [type("Hit", (), {"document": type("Doc", (), {
            "id": "kb-1", "title": "CT 出血", "source": "seed"
        })(), "score": 0.9})()]

    def select_context(self, hits):
        return hits, "[1] 标题：CT 出血\n来源：seed\n内容：高密度提示出血。"


def test_rag_tool_with_engine_returns_citations(settings: Settings, synthetic_image: Image.Image):
    result = tool_rag(make_ctx(settings, synthetic_image, rag=FakeRag()), {})
    assert result.ok is True
    assert result.data["used"] == 1
    assert result.data["documents"][0]["id"] == "kb-1"


def test_red_flags_tool_detects_terms(settings: Settings, synthetic_image: Image.Image):
    result = tool_red_flags(make_ctx(settings, synthetic_image, "患者突发昏迷，需要急诊吗？"), {})
    assert result.ok is True
    assert result.data["flags"]


def test_finalize_without_measure_is_safe_mode(settings: Settings, synthetic_image: Image.Image):
    ctx = make_ctx(settings, synthetic_image)
    ctx.facts = {}
    result = tool_finalize(ctx, {})
    assert result.terminal is True
    assert result.data["safe_mode"] is True
    assert "ROI" in result.data["report"]


# --------------------------------------------------------------------- Planner
def test_rule_planner_sequence(settings: Settings, synthetic_image: Image.Image):
    planner = RulePlanner()
    state = AgentState(make_ctx(settings, synthetic_image))
    tools = []
    for _ in range(4):
        decision = planner.decide(state)
        tools.append(decision.tool)
        data = {"ok": True} if decision.tool == "imaging.quality" else {}
        key = decision.tool.split(".")[-1]
        state.add_facts([Fact(key=key, kind="x", summary="s", data=data)])
    assert tools[:3] == ["imaging.quality", "imaging.measure", "safety.red_flags"]
    assert tools[3] == "finalize"


def test_rule_planner_refuses_bad_quality(settings: Settings):
    state = AgentState(make_ctx(settings, blank_image()))
    state.add_facts([Fact(key="quality", kind="quality", summary="bad", data={"ok": False, "reasons": ["空图"]})])
    decision = RulePlanner().decide(state)
    assert decision.action == "refuse"
    assert "空图" in decision.reason


def test_scripted_planner_returns_queue_then_finalizes():
    planner = ScriptedPlanner([Decision(action="tool", tool="imaging.quality")])
    state = AgentState(make_ctx(Settings(), blank_image()))
    assert planner.decide(state).tool == "imaging.quality"
    assert planner.decide(state).action == "finalize"


def test_parse_script_comma_separated():
    decisions = parse_script("imaging.quality, imaging.measure, finalize")
    assert [d.tool for d in decisions] == ["imaging.quality", "imaging.measure", "finalize"]


def test_parse_script_json_list():
    decisions = parse_script('[{"tool": "imaging.measure", "arguments": {"grid": 2}}, {"action": "refuse"}]')
    assert decisions[0].arguments == {"grid": 2}
    assert decisions[1].action == "refuse"


def test_parse_script_from_file(tmp_path: Path):
    path = tmp_path / "script.txt"
    path.write_text("imaging.quality\nimaging.measure", encoding="utf-8")
    decisions = parse_script(str(path))
    assert [d.tool for d in decisions] == ["imaging.quality", "imaging.measure"]


def test_parse_script_rejects_non_list_json():
    with pytest.raises(ValueError):
        parse_script('{"tool": "imaging.quality"}')


# --------------------------------------------------------------------- Runtime
def test_runtime_completes_with_rule_planner(settings: Settings, synthetic_image: Image.Image, tmp_path: Path):
    trace = tmp_path / "trace.jsonl"
    runtime = AgentRuntime(MockVLM(), None, settings, planner=RulePlanner())
    result = runtime.run(
        synthetic_image,
        "这张 CT 有没有出血？",
        request_id="t1",
        trace_path=trace,
    )
    assert result.status == "completed"
    assert result.report
    assert {fact.key for fact in result.facts} >= {"quality", "measure", "red_flags"}
    assert trace.exists()
    events = [json.loads(line)["event"] for line in trace.read_text(encoding="utf-8").splitlines()]
    assert events[0] == "start"
    assert "completed" in events


def test_runtime_blank_image_is_refused(settings: Settings, tmp_path: Path):
    runtime = AgentRuntime(MockVLM(), None, settings, planner=RulePlanner())
    result = runtime.run(blank_image(), "看看这张图", trace_path=tmp_path / "trace.jsonl")
    assert result.status == "refused"
    assert result.safe_mode is True
    assert result.report


def test_runtime_budget_exceeded_still_returns_report(settings: Settings, synthetic_image: Image.Image):
    budget = Budget(max_steps=1, max_tool_calls=8, max_per_tool=4, max_wall_time_s=30)
    runtime = AgentRuntime(MockVLM(), None, settings, planner=RulePlanner(), budget=budget)
    result = runtime.run(synthetic_image, "分析", trace_path=None)
    assert result.status == "budget_exceeded"
    assert result.report


def test_runtime_stall_forces_finalize(settings: Settings, synthetic_image: Image.Image):
    class RepeatPlanner:
        def decide(self, state):
            return Decision(action="tool", tool="imaging.quality", reason="repeat")

    runtime = AgentRuntime(MockVLM(), None, settings, planner=RepeatPlanner())
    result = runtime.run(synthetic_image, "分析", trace_path=None)
    assert result.status == "stalled"
    assert result.report


def test_runtime_detects_repeated_decision(tmp_path: Path, settings: Settings, synthetic_image: Image.Image):
    """同一决策原地重复（且没有新事实）→ 提前收尾，别等 12 步预算。"""

    class StuckPlanner:
        def decide(self, state):
            return Decision(action="tool", tool="imaging.quality", reason="again")

    runtime = AgentRuntime(MockVLM(), None, settings, planner=StuckPlanner())
    result = runtime.run(
        synthetic_image, "分析", trace_path=tmp_path / "trace.jsonl"
    )

    assert result.status == "stalled"
    assert result.report
    events = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    stalled = [item for item in events if item["event"] == "stalled"]
    assert stalled
    reasons = " ".join(stalled[-1]["reasons"])
    assert "原地重复" in reasons
    assert "imaging.quality" in reasons


def test_runtime_detects_repeated_tool_failure(tmp_path: Path, settings: Settings, synthetic_image: Image.Image):
    """同一个工具连续失败两次 → 收尾，别把每个失败都当进展。"""

    def broken(ctx, args):
        raise RuntimeError("tool is down")

    class BrokenPlanner:
        def decide(self, state):
            return Decision(action="tool", tool="broken", reason="retry")

    registry = build_default_registry()
    registry.register(ToolSpec("broken", "always raises", broken))
    runtime = AgentRuntime(
        MockVLM(), None, settings, planner=BrokenPlanner(), registry=registry
    )
    result = runtime.run(
        synthetic_image, "分析", trace_path=tmp_path / "trace.jsonl"
    )

    assert result.status == "stalled"
    events = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    reasons = " ".join(
        " ".join(item["reasons"]) for item in events if item["event"] == "stalled"
    )
    assert "工具 broken 连续失败" in reasons


def test_runtime_planner_exception_falls_back(settings: Settings, synthetic_image: Image.Image):
    class BoomPlanner:
        def decide(self, state):
            raise RuntimeError("planner boom")

    runtime = AgentRuntime(MockVLM(), None, settings, planner=BoomPlanner())
    result = runtime.run(synthetic_image, "分析", trace_path=None)
    assert result.status == "failed"
    assert "planner boom" in (result.refusal_reason or "")
    assert result.safe_mode is True


def test_runtime_per_tool_limit_is_reported(settings: Settings, synthetic_image: Image.Image):
    class RepeatMeasure:
        def decide(self, state):
            return Decision(action="tool", tool="imaging.measure", arguments={"grid": 3})

    budget = Budget(max_steps=8, max_tool_calls=8, max_per_tool=1, max_wall_time_s=30)
    runtime = AgentRuntime(MockVLM(), None, settings, planner=RepeatMeasure(), budget=budget)
    result = runtime.run(synthetic_image, "分析", trace_path=None)
    assert result.status in {"stalled", "completed", "budget_exceeded"}
    assert result.report


def test_runtime_recovers_from_tool_exception(
    settings: Settings, synthetic_image: Image.Image, tmp_path: Path
):
    """黄金轨迹 2：一个工具失败后，循环继续，最终仍能出报告。"""

    def flaky(ctx, args):
        raise TimeoutError("simulated timeout")

    registry = build_default_registry()
    registry.register(ToolSpec("flaky", "always fails", flaky))
    script = parse_script("flaky,imaging.quality,imaging.measure,finalize")
    runtime = AgentRuntime(MockVLM(), None, settings, planner=ScriptedPlanner(script), registry=registry)
    result = runtime.run(
        synthetic_image, "这张 CT 有没有出血？", trace_path=tmp_path / "trace.jsonl"
    )

    assert result.status == "completed"
    assert result.steps[0].result["ok"] is False
    assert result.steps[0].result["error"] == "tool_exception"
    assert "measure" in {fact.key for fact in result.facts}
    assert "建议" in result.report


def test_runtime_uses_tool_timeout_from_settings(
    settings: Settings, synthetic_image: Image.Image, tmp_path: Path
):
    """一个卡住的工具不会拖死会话：记成 tool_timeout，然后继续收尾。"""

    import time

    def slow(ctx, args):
        time.sleep(0.4)
        return ToolResult("slow", True, "late")

    settings.agent.tool_timeout_s = 0.05
    registry = build_default_registry()
    registry.register(ToolSpec("slow", "sleeps", slow))
    script = parse_script("slow,imaging.quality,imaging.measure,finalize")
    runtime = AgentRuntime(
        MockVLM(), None, settings, planner=ScriptedPlanner(script), registry=registry
    )
    result = runtime.run(
        synthetic_image, "这张 CT 有没有出血？", trace_path=tmp_path / "trace.jsonl"
    )

    assert result.status == "completed"
    assert result.steps[0].result["error"] == "tool_timeout"
    assert "measure" in {fact.key for fact in result.facts}


def test_build_prompt_lists_only_top_three_rois(settings: Settings, synthetic_image: Image.Image):
    rois = [
        {"roi": f"r{i}", "mean_hu": 30.0, "p95_hu": 40.0, "max_hu": 40.0 + i, "high_area_mm2": 0.0}
        for i in range(9)
    ]
    measure = Fact(
        key="measure",
        kind="measurement",
        summary="9 个 ROI",
        data={"rois": rois, "max_hu": 48.0},
    )
    prompt = _build_prompt(make_ctx(settings, synthetic_image), {"measure": measure}, measure, None, None, "")

    assert "不要逐条复述所有 ROI" in prompt
    assert prompt.count("  - r") == 3
    assert "r8" in prompt
    assert "r0" not in prompt


def test_sanitize_report_removes_prompt_leakage():
    raw = """【影像所见】
- 质量：ok（未发现明显质量问题）。
- 安全：未在题干中发现危险信号词。
- 共 9 个 ROI，这里只列最高的 3 个；不要逐条复述。
- r2c2: 均值 30.0 HU，P95 40.0 HU，最大值 48.0 HU。
- 左侧基底节区可见高密度灶，最大 80.0 HU。

【工具事实】
- r2c2: 均值 30。

【建议】
- 请结合临床复核。"""
    cleaned = sanitize_report(raw)

    assert "质量：ok" not in cleaned
    assert "安全：未在题干" not in cleaned
    assert "不要逐条复述" not in cleaned
    assert "【工具事实】" not in cleaned
    assert "r2c2: 均值" not in cleaned
    assert "左侧基底节区可见高密度灶" in cleaned
    assert "请结合临床复核" in cleaned


def test_sanitize_report_keeps_clinical_text_without_meta():
    text = "【影像所见】\n- 高密度灶，最大 80 HU。\n\n【建议】\n- 请结合临床复核。"
    assert sanitize_report(text) == text


def test_runtime_random_scripts_always_terminate(settings: Settings, synthetic_image: Image.Image):
    """属性测试（离线版）：任意工具序列都必须在预算内终止，不能死循环。"""
    names = ["imaging.quality", "imaging.measure", "safety.red_flags", "finalize"]
    for seed in range(40):
        rng = random.Random(seed)
        script = []
        for _ in range(rng.randint(0, 10)):
            tool = rng.choice(names)
            arguments = {"grid": rng.choice([2, 3, 4])} if tool == "imaging.measure" else {}
            script.append(Decision(action="tool", tool=tool, arguments=arguments))
        budget = Budget(max_steps=6, max_tool_calls=6, max_per_tool=3, max_wall_time_s=30)
        runtime = AgentRuntime(
            MockVLM(), None, settings, planner=ScriptedPlanner(script), budget=budget
        )
        result = runtime.run(synthetic_image, "分析", trace_path=None)
        assert result.status in {"completed", "refused", "stalled", "budget_exceeded"}
        assert len(result.steps) <= 7
        assert result.report
