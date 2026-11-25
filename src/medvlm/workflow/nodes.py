"""LangGraph 节点：每个节点只做一件事，并把结果写回可序列化的 state。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph.types import interrupt
from PIL import Image

from medvlm.agent.report import compose_report
from medvlm.agent.state import AgentContext
from medvlm.agent.types import Fact
from medvlm.config import Settings
from medvlm.safety import detect_risk_flags
from medvlm.tools.imaging import (
    assess_quality,
    grounded_findings,
    measure_grid,
)
from medvlm.verify import build_safe_report
from medvlm.workflow.compare import compare_measurements
from medvlm.workflow.state import CaseState


@dataclass
class WorkflowDeps:
    """图节点共享的运行时依赖（不进入 checkpoint）。"""

    settings: Settings
    model: Any | None = None
    rag: Any | None = None


def _open_image(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def _quality_dict(result: Any) -> dict[str, Any]:
    return {
        "ok": bool(result.ok),
        "action": str(result.action),
        "reasons": list(result.reasons),
        "metrics": dict(result.metrics),
    }


def _measure_dict(stats: list[Any]) -> dict[str, Any]:
    summary = grounded_findings(stats)
    return {
        "rois": [stat.to_dict() for stat in stats],
        "high_density": bool(summary["high_density"]),
        "max_hu": round(float(summary["max_hu"]), 1),
    }


def _measure_fact(data: dict[str, Any]) -> Fact:
    high = "存在高密度区" if data["high_density"] else "未见明确高密度区"
    return Fact(
        key="measure",
        kind="measurement",
        summary=f"{high}，最高 {data['max_hu']:.1f} HU（近似脑窗反算）",
        data=data,
        source="imaging.measure",
        step=0,
    )


def _quality_fact(data: dict[str, Any]) -> Fact:
    summary = (
        "图像质量可用"
        if data["ok"]
        else "图像质量不合格：" + "；".join(data["reasons"])
    )
    return Fact(
        key="quality",
        kind="quality",
        summary=summary,
        data=data,
        source="imaging.quality",
        step=0,
    )


def load_case(state: CaseState, deps: WorkflowDeps) -> dict[str, Any]:
    del deps
    current = Path(str(state["current_image"]))
    if not current.is_file():
        raise FileNotFoundError(f"本次影像不存在: {current}")
    prior_raw = state.get("prior_image")
    if prior_raw and not Path(str(prior_raw)).is_file():
        raise FileNotFoundError(f"既往影像不存在: {prior_raw}")
    return {"status": "running", "error": None}


def quality(state: CaseState, deps: WorkflowDeps) -> dict[str, Any]:
    current = _open_image(str(state["current_image"]))
    current_quality = _quality_dict(assess_quality(current))

    prior_quality: dict[str, Any] | None = None
    prior_raw = state.get("prior_image")
    if prior_raw:
        prior = _open_image(str(prior_raw))
        prior_quality = _quality_dict(assess_quality(prior))

    update: dict[str, Any] = {
        "current_quality": current_quality,
        "prior_quality": prior_quality,
    }
    if not current_quality["ok"]:
        reasons = "本次影像质量不合格：" + "；".join(current_quality["reasons"])
        update.update(
            report=build_safe_report(
                [], reasons, disclaimer=deps.settings.safety.disclaimer
            ),
            safe_mode=True,
            status="refused",
            verification=None,
        )
    return update


def measure(state: CaseState, deps: WorkflowDeps) -> dict[str, Any]:
    del deps
    current = _open_image(str(state["current_image"]))
    current_measure = _measure_dict(measure_grid(current, 3))

    prior_measure: dict[str, Any] | None = None
    prior_raw = state.get("prior_image")
    prior_quality = state.get("prior_quality") or {}
    if prior_raw and prior_quality.get("ok"):
        prior = _open_image(str(prior_raw))
        prior_measure = _measure_dict(measure_grid(prior, 3))

    return {
        "current_measure": current_measure,
        "prior_measure": prior_measure,
    }


def compare(state: CaseState, deps: WorkflowDeps) -> dict[str, Any]:
    del deps
    comparison = compare_measurements(
        state.get("current_measure"), state.get("prior_measure")
    )
    return {"comparison": comparison}


def retrieve(state: CaseState, deps: WorkflowDeps) -> dict[str, Any]:
    if deps.rag is None:
        return {
            "rag": {
                "used": 0,
                "query": str(state.get("question") or ""),
                "documents": [],
                "context": "",
            }
        }

    query = str(state.get("question") or "")
    comparison = state.get("comparison") or {}
    if comparison.get("available"):
        query = f"{query} 纵向变化：{comparison.get('summary', '')}"
    hits = deps.rag.retrieve(query, query_hint=str(state.get("modality") or "CT"))
    used, context = deps.rag.select_context(hits)
    return {
        "rag": {
            "used": len(used),
            "query": query,
            "documents": [
                {
                    "id": hit.document.id,
                    "title": hit.document.title,
                    "source": hit.document.source,
                    "score": round(float(hit.score), 4),
                }
                for hit in used
            ],
            "context": context,
        }
    }


def draft(state: CaseState, deps: WorkflowDeps) -> dict[str, Any]:
    if deps.model is None:
        raise RuntimeError("draft 节点需要模型；review/resume 场景不应执行 draft")

    facts: dict[str, Fact] = {}
    current_quality = state.get("current_quality")
    if current_quality:
        facts["quality"] = _quality_fact(current_quality)
    current_measure = state.get("current_measure")
    if current_measure:
        facts["measure"] = _measure_fact(current_measure)
    comparison = state.get("comparison")
    if comparison:
        facts["comparison"] = Fact(
            key="comparison",
            kind="comparison",
            summary=str(comparison.get("summary") or ""),
            data=comparison,
            source="workflow.compare",
            step=0,
        )
    rag = state.get("rag")
    if rag and rag.get("used"):
        facts["rag"] = Fact(
            key="rag",
            kind="retrieval",
            summary=f"检索到 {rag['used']} 条参考资料",
            data=rag,
            source="rag.search",
            step=0,
        )
    flags = detect_risk_flags(
        str(state.get("question") or ""), deps.settings.safety.red_flag_terms
    )
    if flags:
        facts["red_flags"] = Fact(
            key="red_flags",
            kind="safety",
            summary="题干含危险信号：" + "、".join(flags),
            data={"flags": flags},
            source="safety.red_flags",
            step=0,
        )

    ctx = AgentContext(
        image=_open_image(str(state["current_image"])),
        question=str(state.get("question") or ""),
        settings=deps.settings,
        model=deps.model,
        rag=deps.rag,
        modality=str(state.get("modality") or "CT"),
        facts=facts,
    )
    outcome = compose_report(
        ctx,
        facts,
        reason="纵向病例工作流",
        has_prior=state.get("prior_measure") is not None,
    )
    update: dict[str, Any] = {
        "report": outcome.report,
        "verification": outcome.verification,
        "safe_mode": outcome.safe_mode,
    }
    if flags:
        update["red_flags"] = {"flags": flags}
    return update


def review(state: CaseState, deps: WorkflowDeps) -> dict[str, Any]:
    del deps
    decision = interrupt(
        {
            "case_id": state.get("case_id"),
            "patient_id": state.get("patient_id"),
            "report": state.get("report") or "",
            "comparison": (state.get("comparison") or {}).get("summary", ""),
            "verification_passed": (
                state.get("verification") or {}
            ).get("passed", None),
            "safe_mode": state.get("safe_mode", False),
        }
    )
    if not isinstance(decision, dict):
        raise ValueError("复核决定必须是对象")
    action = str(decision.get("decision") or "").lower()
    if action not in {"approve", "reject"}:
        raise ValueError("复核决定只能是 approve 或 reject")
    review_data = {
        "decision": action,
        "reviewer": str(decision.get("reviewer") or ""),
        "note": str(decision.get("note") or ""),
    }
    return {
        "review": review_data,
        "review_required": False,
        "status": "running" if action == "approve" else "rejected",
    }


def finalize(state: CaseState, deps: WorkflowDeps) -> dict[str, Any]:
    del deps
    if state.get("status") == "rejected":
        return {"status": "rejected"}
    status = "refused" if state.get("safe_mode") else "completed"
    return {"status": status}
