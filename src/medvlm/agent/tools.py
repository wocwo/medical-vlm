"""M1 的 5 个只读工具。

工具边界刻意做得很窄：只返回“可核对的事实”，不写报告、不做诊断。
报告由 ``finalize`` 统一生成，这样“查事实”和“下结论”在代码里是分开的，
也方便以后把最终生成换成 LLM Planner 或人工审核。
"""

from __future__ import annotations

from typing import Any

from medvlm.agent.registry import ToolRegistry, ToolSpec
from medvlm.agent.state import AgentContext
from medvlm.agent.types import Fact, ToolResult
from medvlm.safety import detect_risk_flags
from medvlm.tools.imaging import assess_quality, grounded_findings, measure_grid


def tool_quality(ctx: AgentContext, arguments: dict[str, Any]) -> ToolResult:
    assessment = assess_quality(ctx.image)
    reasons = "；".join(assessment.reasons) if assessment.reasons else "未发现明显质量问题"
    fact = Fact(
        key="quality",
        kind="quality",
        summary=f"质量检查：{assessment.action}（{reasons}）",
        data={
            "ok": assessment.ok,
            "action": assessment.action,
            "reasons": list(assessment.reasons),
            "metrics": dict(assessment.metrics),
        },
        source="imaging.quality",
    )
    return ToolResult(
        tool="imaging.quality",
        ok=True,
        summary=fact.summary,
        data=fact.data,
        terminal=not assessment.ok,
        facts=[fact],
    )


def tool_measure(ctx: AgentContext, arguments: dict[str, Any]) -> ToolResult:
    raw_grid = arguments.get("grid", 3)
    try:
        grid = int(raw_grid)
    except (TypeError, ValueError):
        return ToolResult(
            tool="imaging.measure",
            ok=False,
            summary=f"grid 参数不合法: {raw_grid!r}",
            error="invalid_arguments",
        )
    if grid not in (2, 3, 4):
        return ToolResult(
            tool="imaging.measure",
            ok=False,
            summary="grid 只支持 2/3/4",
            error="invalid_arguments",
        )

    stats = measure_grid(ctx.image, grid=grid)
    summary = grounded_findings(stats)
    rois = [stat.to_dict() for stat in stats]
    fact = Fact(
        key="measure",
        kind="measurement",
        summary=(
            f"测量 {len(stats)} 个 ROI：最高 CT 值 {summary['max_hu']:.1f} HU，"
            f"是否存在高密度：{'是' if summary['high_density'] else '否'}"
        ),
        data={
            "rois": rois,
            "high_density": summary["high_density"],
            "max_hu": round(summary["max_hu"], 1),
            "grid": grid,
        },
        source="imaging.measure",
    )
    return ToolResult(
        tool="imaging.measure",
        ok=True,
        summary=fact.summary,
        data=fact.data,
        facts=[fact],
    )


def tool_rag(ctx: AgentContext, arguments: dict[str, Any]) -> ToolResult:
    if ctx.rag is None:
        return ToolResult(
            tool="rag.search",
            ok=False,
            summary="当前未启用知识库检索",
            error="rag_disabled",
        )
    query = str(arguments.get("query") or ctx.question).strip()
    hits = ctx.rag.retrieve(query, query_hint=ctx.modality)
    used, context = ctx.rag.select_context(hits)
    documents = [
        {
            "id": hit.document.id,
            "title": hit.document.title,
            "source": hit.document.source,
            "score": round(float(hit.score), 4),
        }
        for hit in used
    ]
    fact = Fact(
        key="rag",
        kind="retrieval",
        summary=f"检索到 {len(hits)} 条，按预算选用 {len(used)} 条",
        data={"query": query, "used": len(used), "documents": documents, "context": context},
        source="rag.search",
    )
    return ToolResult(
        tool="rag.search",
        ok=True,
        summary=fact.summary,
        data=fact.data,
        facts=[fact],
    )


def tool_red_flags(ctx: AgentContext, arguments: dict[str, Any]) -> ToolResult:
    text = str(arguments.get("text") or ctx.question)
    flags = detect_risk_flags(text, ctx.settings.safety.red_flag_terms)
    fact = Fact(
        key="red_flags",
        kind="safety",
        summary=("发现危险信号：" + "、".join(flags)) if flags else "未在题干中发现危险信号词",
        data={"flags": flags, "checked_text": text[:500]},
        source="safety.red_flags",
    )
    return ToolResult(
        tool="safety.red_flags",
        ok=True,
        summary=fact.summary,
        data=fact.data,
        facts=[fact],
    )


def tool_finalize(ctx: AgentContext, arguments: dict[str, Any]) -> ToolResult:
    # 局部导入：report 会用到 verify/repair，避免模块级循环依赖
    from medvlm.agent.report import compose_report

    facts = ctx.facts
    reason = str(arguments.get("reason") or "")
    outcome = compose_report(ctx, facts, reason=reason)
    return ToolResult(
        tool="finalize",
        ok=True,
        summary="已生成报告",
        data={
            "report": outcome.report,
            "verification": outcome.verification,
            "safe_mode": outcome.safe_mode,
            "retrieved": outcome.retrieved,
        },
        terminal=True,
        facts=[],
    )


def build_default_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ToolSpec(
                name="imaging.quality",
                description="检查图像是否为空、噪声、伪影或对比度过低；不合格应直接拒答。",
                handler=tool_quality,
                parameters={},
            ),
            ToolSpec(
                name="imaging.measure",
                description="在中心圆形 ROI 内做 3×3（可配 2/4）网格测量，返回 CT 近似值与高密度面积。",
                handler=tool_measure,
                parameters={"grid": "int，默认 3"},
            ),
            ToolSpec(
                name="rag.search",
                description="检索知识库，返回带编号的参考资料；不检索则报告不能引用文献。",
                handler=tool_rag,
                parameters={"query": "str，默认使用用户问题"},
            ),
            ToolSpec(
                name="safety.red_flags",
                description="在题干中匹配危险信号词，用于提示急诊流程。",
                handler=tool_red_flags,
                parameters={"text": "str，默认使用用户问题"},
            ),
            ToolSpec(
                name="finalize",
                description="基于已收集事实生成三段式报告；调用后结束。",
                handler=tool_finalize,
                parameters={"reason": "str，收尾原因"},
            ),
        ]
    )


__all__ = [
    "build_default_registry",
    "tool_finalize",
    "tool_measure",
    "tool_quality",
    "tool_rag",
    "tool_red_flags",
]
