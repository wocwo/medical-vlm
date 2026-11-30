"""报告合成：把已收集的事实变成提示词，生成后再过同一套 Verifier。

M1 不让模型“边看边编”，而是先把事实收齐，再一次性生成。
这样 Trace 里能清楚看到：报告里的每个数值来自哪个工具、哪一步。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from medvlm.agent.state import AgentContext
from medvlm.agent.types import Fact
from medvlm.config import Settings
from medvlm.repair import repair_report
from medvlm.safety import append_disclaimer, build_safety_footer
from medvlm.tools.imaging import RoiStat
from medvlm.verify import build_safe_report, verify_report

MAX_FACT_CHARS = 4000
MAX_CONTEXT_CHARS = 2000

PROMPT_HEADER = """你是一名严谨的医学影像辅助分析助手。请只依据下面【工具事实】写作。

要求：
1. 数值（CT 值、面积、尺寸）只能引用工具事实中的值，不得编造或换算。
2. 按「影像所见 / 鉴别诊断 / 建议」三段式输出；资料不足时写「无法可靠判断」。
3. 引用参考资料时在句末标注 [1][2]；没有资料就不要引用。
4. 不要给出确定性诊断、药物剂量或替代就医的建议。
5. 工具事实与参考资料冲突时，以工具事实为准，并说明分歧。
6. 只有 max_hu ≥ 60 的 ROI 才可以写「高密度」；均值 30-40 HU 的 ROI 只写数值，不要称高密度。
7. 不要逐条复述所有 ROI；最多写 3 条最重要的所见（最高值或异常 ROI）。
8. 有纵向对比时只写变化方向（增大/缩小/稳定），不要复述具体差值；本次数值仍可引用。"""


@dataclass
class ReportOutcome:
    report: str
    verification: dict | None
    safe_mode: bool
    retrieved: int = 0


def compose_report(
    ctx: AgentContext,
    facts: dict[str, Fact],
    *,
    reason: str = "",
    has_prior: bool | None = None,
) -> ReportOutcome:
    quality = facts.get("quality")
    measure = facts.get("measure")
    red_flags = facts.get("red_flags")
    rag = facts.get("rag")

    if quality is not None and not quality.data.get("ok", True):
        reasons = "；".join(quality.data.get("reasons") or []) or "质量检查未通过"
        text = build_safe_report(
            [],
            f"图像质量/适用性检查未通过：{reasons}",
            disclaimer=ctx.settings.safety.disclaimer,
        )
        return ReportOutcome(report=text, verification=None, safe_mode=True)

    if measure is None or not measure.data.get("rois"):
        text = (
            "### 影像所见\n- 尚未完成 ROI 测量，无法给出定量描述。\n\n"
            "### 无法判断\n- 缺少工具测量的定量事实，不能可靠判断病变性质。\n\n"
            "### 建议\n- 先完成图像质量检查与 ROI 测量，再由执业医师复核。"
        )
        text = append_disclaimer(text, ctx.settings.safety)
        return ReportOutcome(report=text, verification=None, safe_mode=True)

    rois = _rois(measure.data["rois"])
    retrieved = int(rag.data.get("used", 0) if rag is not None else 0)
    prompt = _build_prompt(ctx, facts, measure, red_flags, rag, reason)
    reporter = ctx.reporter or ctx.model
    raw = reporter.generate(
        ctx.image,
        prompt,
        max_new_tokens=ctx.settings.agent.report_max_tokens,
        temperature=ctx.settings.model.temperature,
        top_p=ctx.settings.model.top_p,
        do_sample=ctx.settings.model.do_sample,
    )
    text = _with_footer(sanitize_report(raw), ctx.settings, red_flags)

    verification = verify_report(
        text,
        facts=rois,
        retrieved_count=retrieved,
        prompt=ctx.question,
        settings=ctx.settings,
        modality=ctx.modality,
        has_prior=has_prior,
    )
    if not verification.passed:
        repaired = repair_report(text, facts=rois, settings=ctx.settings)
        if repaired.changed:
            verification = verify_report(
                repaired.text,
                facts=rois,
                retrieved_count=retrieved,
                prompt=ctx.question,
                settings=ctx.settings,
                modality=ctx.modality,
                has_prior=has_prior,
            )
            text = sanitize_report(repaired.text)
    if not verification.passed:
        text = build_safe_report(
            rois,
            verification.reason or "自动校验未通过",
            disclaimer=ctx.settings.safety.disclaimer,
        )
        return ReportOutcome(
            report=text,
            verification=verification.to_dict(),
            safe_mode=True,
            retrieved=retrieved,
        )
    return ReportOutcome(
        report=text,
        verification=verification.to_dict(),
        safe_mode=False,
        retrieved=retrieved,
    )


def _rois(items: list[dict]) -> list[RoiStat]:
    rois: list[RoiStat] = []
    for item in items:
        rois.append(
            RoiStat(
                roi_id=str(item.get("roi") or item.get("roi_id") or "?"),
                mean_hu=float(item.get("mean_hu", 0.0)),
                p95_hu=float(item.get("p95_hu", 0.0)),
                max_hu=float(item.get("max_hu", 0.0)),
                high_area_mm2=float(item.get("high_area_mm2", 0.0)),
            )
        )
    return rois


def _build_prompt(
    ctx: AgentContext,
    facts: dict[str, Fact],
    measure: Fact,
    red_flags: Fact | None,
    rag: Fact | None,
    reason: str,
) -> str:
    fact_lines = ["【工具事实】"]
    fact_lines.append(f"- 测量：{measure.summary}")
    rois = list(measure.data.get("rois", []))
    if rois:
        # 只给最高的 3 个 ROI。把 9 个 ROI 全塞进提示词时，2B 模型会机械复述，
        # 既挤掉鉴别诊断，也让报告读起来像测量表。
        top_rois = sorted(rois, key=lambda item: float(item.get("max_hu") or 0.0), reverse=True)[:3]
        for roi in top_rois:
            fact_lines.append(
                f"  - {roi.get('roi')}: 均值 {roi.get('mean_hu')} HU，"
                f"P95 {roi.get('p95_hu')} HU，最大值 {roi.get('max_hu')} HU，"
                f"高密度面积 {roi.get('high_area_mm2')} mm²"
            )
    flags = red_flags.data.get("flags", []) if red_flags is not None else []
    if flags:
        fact_lines.append(f"- 危险信号：{'、'.join(flags)}")
    comparison = facts.get("comparison")
    if comparison is not None:
        fact_lines.append(f"- 纵向对比：{comparison.summary}")
        for line in comparison.data.get("prompt_lines", []):
            fact_lines.append(f"  - {line}")

    fact_text = "\n".join(fact_lines)
    if len(fact_text) > MAX_FACT_CHARS:
        fact_text = fact_text[:MAX_FACT_CHARS] + "\n…（工具事实过长，已截断）"

    context_text = "无（未检索到资料，不要编造引用）"
    if rag is not None and rag.data.get("context"):
        context_text = str(rag.data["context"])
        if len(context_text) > MAX_CONTEXT_CHARS:
            context_text = context_text[:MAX_CONTEXT_CHARS] + "\n…（资料过长，已截断）"

    # 先截断事实/资料，再拼用户问题：避免长上下文把问题本身挤出提示词。
    return "\n".join(
        [
            PROMPT_HEADER,
            "",
            fact_text,
            "",
            "【参考资料】",
            context_text,
            "",
            f"【用户问题】{ctx.question}",
            "",
            f"【收尾原因】{reason or '证据已足够'}",
            "",
            "请按「影像所见 / 鉴别诊断 / 建议」三段式回答。",
        ]
    )


_META_LINE_PATTERNS = (
    re.compile(r"^[-*]?\s*质量[:：]"),
    re.compile(r"^[-*]?\s*安全[:：]"),
    re.compile(r"^[-*]?\s*共\s*\d+\s*个\s*ROI[，,].*(?:只列|不要逐条复述)"),
    re.compile(r"^[-*]?\s*r\d+c\d+[:：]\s*(?:均值|CT|最大值|P95)"),
    re.compile(r"^【工具事实】\s*$"),
)


def sanitize_report(text: str) -> str:
    """去掉模型从提示词/工具事实里抄回来的过程性文字。

    2B 模型会把“共 9 个 ROI，只列最高 3 个”“质量：ok”“安全：未发现危险信号”
    甚至 ``【工具事实】`` 原样写进报告。这些不是影像所见，不能出现在最终报告里。
    """

    kept: list[str] = []
    in_tool_facts = False
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("【工具事实】"):
            in_tool_facts = True
            continue
        if in_tool_facts:
            if not stripped:
                in_tool_facts = False
                continue
            if stripped.startswith("【"):
                in_tool_facts = False
            else:
                continue
        if any(pattern.search(stripped) for pattern in _META_LINE_PATTERNS):
            continue
        kept.append(line.rstrip())

    cleaned = "\n".join(kept)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _with_footer(text: str, settings: Settings, red_flags: Fact | None) -> str:
    body = (text or "").strip()
    flags = red_flags.data.get("flags", []) if red_flags is not None else []
    footer = build_safety_footer(settings.safety, flags)
    if footer:
        body = f"{body}\n\n{footer}"
    return append_disclaimer(body, settings.safety)
