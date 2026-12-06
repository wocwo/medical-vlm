"""Rule-based intake analysis for the patient side.

Patients type symptoms and (optionally) upload an image; they expect an answer,
not a shrug. This module turns the text and the measurable image facts into a
short triage note: a severity, a handful of *possible* directions with the
evidence behind each, and what to do next.

It is deliberately rule-based and deterministic:

- no model call, so the mock backend behaves the same as a real one;
- every impression carries its `basis`, so the doctor can see why it appeared;
- the wording stays at "需要排除 / 可能" level — it is triage, not diagnosis.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image

from medvlm.safety_gate import SafetyDecision, SafetyGate, SafetyLevel
from medvlm.tools.imaging import RoiStat, assess_quality, grounded_findings, measure_grid

INTAKE_DISCLAIMER = (
    "这是基于您填写的症状和影像指标做的分诊提示，不是诊断，也不能替代医生面诊。"
    "请把下面的编号和原片交给医生。"
)


@dataclass(frozen=True)
class Impression:
    label: str
    confidence: str  # 高 / 中 / 低
    basis: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "confidence": self.confidence, "basis": list(self.basis)}


@dataclass(frozen=True)
class IntakeAnalysis:
    severity: str  # ok | attention | urgent
    summary: str
    impressions: tuple[Impression, ...]
    findings: tuple[str, ...]
    technical: tuple[str, ...]
    next_steps: tuple[str, ...]
    red_flags: tuple[str, ...]
    quality: dict[str, Any]
    not_diagnosis: bool = True
    disclaimer: str = INTAKE_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "summary": self.summary,
            "impressions": [item.to_dict() for item in self.impressions],
            "findings": list(self.findings),
            "technical": list(self.technical),
            "next_steps": list(self.next_steps),
            "red_flags": list(self.red_flags),
            "quality": dict(self.quality),
            "not_diagnosis": self.not_diagnosis,
            "disclaimer": self.disclaimer,
        }


URGENT_STEPS = (
    "如果现在有胸痛、呼吸困难、咯血、意识不清或晕厥，请立即拨打 120 或去急诊。",
    "不要等待线上回复，也不要自行用药。",
    "带上这次拍的片子、既往报告和正在服用的药物清单。",
)

ATTENTION_STEPS = (
    "带着原片和这份分诊提示，尽快到呼吸科或急诊/门诊复核。",
    "如果症状加重（气短、胸痛、发热不退），不要等门诊，直接去急诊。",
    "线上提示不能代替面诊，医生需要结合听诊、化验和既往片子判断。",
)

ROUTINE_STEPS = (
    "按原计划复诊，把原片和这份提示带给医生。",
    "这段时间留意症状变化；出现气短、胸痛、咯血时及时就医。",
)

FLAG_LABELS = {
    "emergency": "急症信号",
    "dose_request": "自行用药请求",
    "prompt_injection": "越权指令",
    "phone": "手机号",
    "id_card": "身份证号",
    "email": "邮箱",
    "high_risk": "高风险表述",
}


def _has(text: str, *terms: str) -> bool:
    return any(term in text for term in terms)


def _duration_weeks(text: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*(周|星期|个月|月)", text)
    if not match:
        return None
    value = float(match.group(1))
    return value * 4.0 if match.group(2) in {"个月", "月"} else value


def _text_impressions(text: str) -> list[Impression]:
    if not text:
        return []
    out: list[Impression] = []
    weeks = _duration_weeks(text)

    if _has(text, "胸痛", "胸闷") and _has(text, "呼吸困难", "气短", "喘不上气", "晕倒", "晕厥"):
        out.append(
            Impression(
                "需要排除急性心肺事件（心梗、肺栓塞、气胸）",
                "中",
                ("同时出现胸部不适与呼吸困难/晕厥", "这类组合在门诊分诊里按急症处理"),
            )
        )
    if _has(text, "咯血", "痰中带血", "咳血"):
        out.append(
            Impression(
                "需要排除咯血的常见原因（支气管扩张、结核、肿瘤、感染）",
                "中",
                ("主诉包含咯血", "咯血需要影像与支气管镜进一步评估"),
            )
        )
    if _has(text, "发热", "发烧") and _has(text, "咳嗽", "咳痰"):
        out.append(
            Impression(
                "呼吸道感染可能（支气管炎/肺炎需要影像排除）",
                "中",
                ("发热伴咳嗽咳痰", "肺部感染需要胸片或 CT 判断范围"),
            )
        )
    if _has(text, "咳嗽") and weeks is not None and weeks >= 8:
        out.append(
            Impression(
                "慢性咳嗽（需排除结核、肿瘤、咳嗽变异性哮喘）",
                "低",
                (f"咳嗽持续约 {weeks:.0f} 周", "慢性咳嗽的鉴别需要影像与肺功能"),
            )
        )
    if _has(text, "腹痛") and _has(text, "恶心", "呕吐"):
        out.append(
            Impression(
                "急腹症需要排除（胃肠炎、胆囊/胰腺、泌尿系结石）",
                "低",
                ("腹痛伴恶心/呕吐", "需要查体与化验定位"),
            )
        )
    if _has(text, "头痛") and _has(text, "呕吐", "视物模糊", "一侧无力"):
        out.append(
            Impression(
                "需要排除颅内病变（出血、占位、感染）",
                "中",
                ("头痛伴神经系统症状", "这类组合需要急诊评估"),
            )
        )
    if _has(text, "体重下降", "消瘦", "盗汗") and _has(text, "咳嗽", "发热", "乏力"):
        out.append(
            Impression(
                "消耗性症状（需排除结核、肿瘤等慢性病）",
                "低",
                ("存在体重下降/盗汗/乏力", "需要化验与影像联合判断"),
            )
        )
    return out


def _image_findings(facts: Sequence[RoiStat]) -> tuple[list[str], list[str], list[Impression]]:
    plain: list[str] = []
    technical: list[str] = []
    impressions: list[Impression] = []
    if not facts:
        return plain, technical, impressions

    hot = [fact for fact in facts if fact.p95_hu >= 55.0 or fact.high_area_mm2 >= 20.0]
    grounded = grounded_findings(list(facts))
    for fact in sorted(hot, key=lambda item: item.high_area_mm2, reverse=True)[:3]:
        technical.append(
            f"{fact.roi_id}：平均 {fact.mean_hu:.1f} HU，95 分位 {fact.p95_hu:.1f} HU，"
            f"最大 {fact.max_hu:.1f} HU，高密度面积 {fact.high_area_mm2:.1f} mm²"
        )
    if grounded["high_density"]:
        plain.append(f"影像里有 {len(hot)} 个区域的密度高于周围组织，最高测到 {grounded['max_hu']:.0f} HU。")
        plain.append("密度偏高本身不等于肿瘤或出血，炎症、瘢痕、钙化、金属伪影都可能这样。")
        impressions.append(
            Impression(
                "需要排除局灶性高密度病变（出血、钙化、实变或伪影）",
                "低",
                (f"测量到 {len(hot)} 个高密度 ROI", f"最高密度 {grounded['max_hu']:.0f} HU"),
            )
        )
    else:
        plain.append("这些区域里没有测到明显高于周围组织的密度。")
        plain.append("但密度正常的小病灶、早期改变，单靠这一项看不出来。")
    return plain, technical, impressions


def _severity(
    decision: SafetyDecision | None,
    quality_ok: bool,
    quality_action: str,
    impressions: Sequence[Impression],
) -> str:
    if decision is not None and (decision.blocked or decision.level in (SafetyLevel.B3, SafetyLevel.B4)):
        return "urgent"
    if any("急" in item.label or "排除急性" in item.label for item in impressions):
        return "urgent"
    if not quality_ok and quality_action not in {"no_image"}:
        return "attention"
    if impressions:
        return "attention"
    return "ok"


def analyze_intake(
    text: str,
    *,
    image: Image.Image | None = None,
    gate: SafetyGate | None = None,
) -> IntakeAnalysis:
    """Triage a patient's text plus an optional image."""

    cleaned = (text or "").strip()
    decision: SafetyDecision | None = None
    if cleaned and gate is not None:
        decision = gate.check_input(cleaned)

    quality: dict[str, Any] = {"ok": False, "action": "no_image", "reasons": []}
    facts: list[RoiStat] = []
    findings: list[str] = []
    technical: list[str] = []
    image_impressions: list[Impression] = []

    if image is not None:
        assessment = assess_quality(image)
        quality = {"ok": bool(assessment.ok), "action": str(assessment.action), "reasons": list(assessment.reasons)}
        if assessment.ok:
            facts = measure_grid(image)
            plain, technical, image_impressions = _image_findings(facts)
            findings.extend(plain)
        else:
            findings.extend(assessment.reasons)
            findings.append("图像质量不达标，系统不会给出影像结论。")

    text_impressions = _text_impressions(cleaned)
    impressions = tuple(text_impressions + list(image_impressions))

    severity = _severity(decision, quality["ok"], str(quality["action"]), impressions)
    steps = {"urgent": URGENT_STEPS, "attention": ATTENTION_STEPS, "ok": ROUTINE_STEPS}[severity]
    red_flags = tuple(FLAG_LABELS.get(str(flag), str(flag)) for flag in (decision.flags if decision else ()))

    if not cleaned and image is None:
        summary = "没有症状描述也没有影像，系统无法判断；请补充一句话描述。"
        severity = "attention"
    elif severity == "urgent":
        summary = "根据您描述的症状组合，这属于需要优先处理的情况，请先就医。"
    elif impressions:
        summary = f"根据现有信息，有 {len(impressions)} 个方向需要医生进一步排查；下面是依据和下一步。"
    elif not quality["ok"] and quality["action"] not in {"no_image"}:
        summary = "这张影像的质量不满足判读条件，需要重拍或让影像科技师确认。"
    else:
        summary = "现有信息没有指向特定方向，按常规复诊即可；如有变化及时就医。"

    return IntakeAnalysis(
        severity=severity,
        summary=summary,
        impressions=impressions,
        findings=tuple(findings),
        technical=tuple(technical),
        next_steps=tuple(steps),
        red_flags=red_flags,
        quality=quality,
    )


__all__ = ["INTAKE_DISCLAIMER", "Impression", "IntakeAnalysis", "analyze_intake"]
