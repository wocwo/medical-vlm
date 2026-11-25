"""把节点接成 LangGraph 状态图。

图本身就是“长程任务”的骨架：checkpoint 绑定 thread_id，interrupt 让 review
可以跨进程暂停/恢复，条件边把拒绝/降级/复核分支显式化。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from medvlm.agent.trace import TraceRecorder
from medvlm.workflow import nodes
from medvlm.workflow.state import CaseState


def _trace_node(
    name: str, fn: Callable[[CaseState], dict[str, Any]], trace: TraceRecorder | None
) -> Callable[[CaseState], dict[str, Any]]:
    def run(state: CaseState) -> dict[str, Any]:
        if trace is not None:
            trace.event("node_start", node=name, case_id=state.get("case_id"))
        update = fn(state)
        if trace is not None:
            trace.event(
                "node_end",
                node=name,
                case_id=state.get("case_id"),
                update=sorted(update),
                status=update.get("status"),
            )
        return update

    return run


def route_after_quality(state: CaseState) -> str:
    return "finalize" if state.get("status") == "refused" else "measure"


def route_after_draft(state: CaseState) -> str:
    if state.get("safe_mode"):
        return "finalize"
    return "review" if state.get("review_required") else "finalize"


def route_after_review(state: CaseState) -> str:
    return END if state.get("status") == "rejected" else "finalize"


def build_case_graph(
    deps: nodes.WorkflowDeps,
    checkpointer: Any | None = None,
    trace: TraceRecorder | None = None,
):
    graph = StateGraph(CaseState)

    graph.add_node(
        "load_case", _trace_node("load_case", lambda s: nodes.load_case(s, deps), trace)
    )
    graph.add_node("quality", _trace_node("quality", lambda s: nodes.quality(s, deps), trace))
    graph.add_node("measure", _trace_node("measure", lambda s: nodes.measure(s, deps), trace))
    graph.add_node("compare", _trace_node("compare", lambda s: nodes.compare(s, deps), trace))
    graph.add_node(
        "retrieve", _trace_node("retrieve", lambda s: nodes.retrieve(s, deps), trace)
    )
    graph.add_node("draft", _trace_node("draft", lambda s: nodes.draft(s, deps), trace))
    graph.add_node("review", _trace_node("review", lambda s: nodes.review(s, deps), trace))
    graph.add_node(
        "finalize", _trace_node("finalize", lambda s: nodes.finalize(s, deps), trace)
    )

    graph.add_edge(START, "load_case")
    graph.add_edge("load_case", "quality")
    graph.add_conditional_edges(
        "quality",
        route_after_quality,
        {"finalize": "finalize", "measure": "measure"},
    )
    graph.add_edge("measure", "compare")
    graph.add_edge("compare", "retrieve")
    graph.add_edge("retrieve", "draft")
    graph.add_conditional_edges(
        "draft",
        route_after_draft,
        {"review": "review", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "review",
        route_after_review,
        {"finalize": "finalize", END: END},
    )
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)
