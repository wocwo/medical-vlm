"""Planner 的硬约束：根据当前事实计算“下一步只允许做什么”。

M1 的守卫是事后拦截：模型先自由选，代码再拒绝。这样会出现大量无效决策
（例如重复 measure、measure 前没有 quality、事实齐了还 refuse）。这里把
约束提前成一张小状态机，LLM Planner 的提示词、解析守卫和测试共用同一份
定义，避免“手册说一套、代码做另一套”。

状态机（按顺序）：

1. 没有 quality：只能 ``imaging.quality``；
2. quality 不合格：只能 ``refuse``；
3. 没有 measure：只能 ``imaging.measure``；
4. 没有 red_flags：``safety.red_flags`` 必做，``rag.search`` 可选；
5. 三项都有：``finalize``；如果 rag 还没做且启用，``rag.search`` 仍可选。

``finalize`` 永远不会在 measure/red_flags 之前出现；``refuse`` 永远不会在
quality 合格后出现。这样就不需要再写“最多 3 次”“可以拒答也可以收尾”这类
容易和代码打架的提示词。
"""

from __future__ import annotations

from medvlm.agent.state import AgentState

QUALITY = "imaging.quality"
MEASURE = "imaging.measure"
RAG = "rag.search"
RED_FLAGS = "safety.red_flags"
FINALIZE = "finalize"
REFUSE = "refuse"

ACTION_LABELS = {
    QUALITY: "检查图像质量",
    MEASURE: "做网格测量",
    RAG: "检索知识库（可选）",
    RED_FLAGS: "检查危险信号",
    FINALIZE: "生成报告",
    REFUSE: "拒答（仅质量不合格时）",
}

_FACT_FOR_TOOL = {
    QUALITY: "quality",
    MEASURE: "measure",
    RAG: "rag",
    RED_FLAGS: "red_flags",
}


def _rag_available(state: AgentState) -> bool:
    return state.ctx.rag is not None and state.ctx.settings.rag.enabled


def allowed_actions(state: AgentState) -> list[str]:
    """返回当前状态下允许的动作名（工具名 / finalize / refuse）。"""

    if "quality" not in state.facts:
        return [QUALITY]

    quality = state.facts["quality"]
    if not quality.data.get("ok", True):
        return [REFUSE]

    if "measure" not in state.facts:
        return [MEASURE]

    actions: list[str] = []
    if _rag_available(state) and "rag" not in state.facts:
        actions.append(RAG)
    if "red_flags" not in state.facts:
        actions.append(RED_FLAGS)
    else:
        actions.append(FINALIZE)
    return actions


def describe_actions(actions: list[str]) -> str:
    return "、".join(f"`{name}`（{ACTION_LABELS.get(name, name)}）" for name in actions)


def guard_decision(state: AgentState, action: str, tool: str | None = None) -> str:
    """返回空字符串表示允许；否则返回一条人类可读的拒绝原因。"""

    allowed = allowed_actions(state)
    name = tool if action == "tool" else action
    if name in allowed:
        return ""
    if action == "tool" and tool and _FACT_FOR_TOOL.get(tool) in state.facts:
        return (
            f"{tool} 已完成，不要重复调用；当前只允许：{describe_actions(allowed)}"
        )
    return f"当前不允许 {name or action}；只允许：{describe_actions(allowed)}"


def memory_lines(state: AgentState, *, limit: int = 3) -> list[str]:
    """把最近几步压成“工作记忆”，不塞完整 trace 或图像。"""

    if not state.steps:
        return ["- 还没有执行过动作。"]
    lines: list[str] = []
    for step in state.steps[-limit:]:
        decision = step.decision or {}
        result = step.result or {}
        action = str(decision.get("action") or "")
        tool = str(decision.get("tool") or "")
        name = tool if action == "tool" else action
        ok = bool(result.get("ok", True))
        outcome = "成功" if ok else f"失败（{result.get('error') or '未知错误'}）"
        summary = str(result.get("summary") or "").replace("\n", " ")[:120]
        new_facts = "、".join(step.new_facts) if step.new_facts else "无新事实"
        lines.append(
            f"- 第 {step.step} 步：{name} → {outcome}；{summary}；新增：{new_facts}"
        )
    return lines


def tool_count_line(state: AgentState) -> str:
    if not state.tool_counts:
        return "尚无工具调用。"
    return "、".join(f"{name}={count}" for name, count in sorted(state.tool_counts.items()))
