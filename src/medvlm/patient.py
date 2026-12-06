"""Patient-facing explanation.

The doctor workbench shows measurements, verifier checks and guideline citations.
Patients need something else: a plain-language note about what the image does and
does not show, and what to do next. This module deliberately does **not** produce
a diagnosis — it only restates measurable facts in everyday language and routes
the person to the right next step.

Everything here is deterministic: no model call, so it behaves the same with the
mock backend and cannot hallucinate a disease name.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image

from medvlm.safety_gate import SafetyDecision, SafetyGate, SafetyLevel
from medvlm.tools.imaging import RoiStat, assess_quality, grounded_findings, measure_grid

PATIENT_DISCLAIMER = (
    "以上是基于影像指标和您文字描述的通俗说明，不是诊断，也不能替代医生阅片。"
    "请以医院正式报告和接诊医生的意见为准。"
)

URGENT_STEPS = (
    "如果现在有胸痛、呼吸困难、咯血、意识不清或晕厥，请立即拨打 120 或去急诊。",
    "不要等待线上回复，也不要自行用药。",
    "带上这次拍的片子、既往报告和正在服用的药物清单。",
)

ATTENTION_STEPS = (
    "带着原片和这份说明，尽快到呼吸科或影像科门诊复核。",
    "如果症状加重（气短、胸痛、发热不退），不要等门诊，直接去急诊。",
    "线上说明不能代替面诊，医生需要结合听诊、化验和既往片子判断。",
)

ROUTINE_STEPS = (
    "按原计划复诊，把原片和报告带给医生。",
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


@dataclass(frozen=True)
class PatientExplanation:
    """A plain-language note plus an explicit non-diagnosis disclaimer."""

    severity: str  # ok | attention | urgent
    summary: str
    what_we_saw: tuple[str, ...]
    next_steps: tuple[str, ...]
    red_flags: tuple[str, ...]
    quality: dict[str, Any]
    not_diagnosis: bool = True
    disclaimer: str = PATIENT_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "summary": self.summary,
            "what_we_saw": list(self.what_we_saw),
            "next_steps": list(self.next_steps),
            "red_flags": list(self.red_flags),
            "quality": dict(self.quality),
            "not_diagnosis": self.not_diagnosis,
            "disclaimer": self.disclaimer,
        }


def _quality_payload(assessment: Any) -> dict[str, Any]:
    return {
        "ok": bool(assessment.ok),
        "action": str(assessment.action),
        "reasons": list(assessment.reasons),
    }


def _findings_text(facts: Sequence[RoiStat]) -> tuple[str, ...]:
    if not facts:
        return ("这张影像没有提供可测量的区域，无法给出任何影像层面的说明。",)
    grounded = grounded_findings(list(facts))
    hot = [fact for fact in facts if fact.p95_hu >= 55.0 or fact.high_area_mm2 >= 20.0]
    lines: list[str] = [f"系统把影像分成了 {len(facts)} 个区域逐个测量。"]
    if grounded["high_density"]:
        biggest = max(hot, key=lambda fact: fact.high_area_mm2) if hot else None
        lines.append(f"其中 {len(hot)} 个区域的密度比周围组织高，需要医生结合原片判断它是什么。")
        if biggest is not None and biggest.high_area_mm2 > 0:
            lines.append(f"最明显的一块大约 {biggest.high_area_mm2:.0f} 平方毫米。")
        lines.append("密度偏高本身不等于肿瘤或出血，炎症、瘢痕、钙化也可能这样。")
    else:
        lines.append("这些区域里没有测到明显高于周围组织的密度。")
        lines.append("但这不代表没有病变——密度正常的小病灶、早期改变，单靠这一项看不出来。")
    return tuple(lines)


def _severity(
    quality_ok: bool,
    quality_action: str,
    facts: Sequence[RoiStat],
    decision: SafetyDecision | None,
) -> str:
    if decision is not None and decision.blocked:
        return "urgent"
    if decision is not None and decision.level in (SafetyLevel.B3, SafetyLevel.B4):
        return "urgent"
    if quality_action == "no_image":
        return "ok"
    if not quality_ok:
        return "attention"
    if facts and grounded_findings(list(facts))["high_density"]:
        return "attention"
    return "ok"


def _summary(
    severity: str,
    quality_ok: bool,
    quality_action: str,
    facts: Sequence[RoiStat],
) -> str:
    if severity == "urgent":
        return "您描述的情况可能需要马上处理，请先就医，不要等线上说明。"
    if quality_action == "no_image":
        return "这次没有影像，系统无法做影像层面的判断，只能提示您下一步怎么就医。"
    if not quality_ok:
        if quality_action == "refuse_non_medical":
            return "这张图看起来不像是医学影像，系统没有办法从中读出有用的信息。"
        return "这张影像的清晰度或伪影不满足判读条件，需要重拍或让影像科技师确认。"
    if facts and grounded_findings(list(facts))["high_density"]:
        return "影像里测到密度偏高的区域，需要医生结合原片判断，系统不能据此下结论。"
    return "影像质量可以用于初步查看，没有测到明显异常的区域；这不等于排除病变。"


def explain_for_patient(
    image: Image.Image | None = None,
    text: str = "",
    *,
    gate: SafetyGate | None = None,
) -> PatientExplanation:
    """Build a patient-facing note from an optional image and optional text."""

    cleaned = (text or "").strip()
    decision: SafetyDecision | None = None
    if cleaned and gate is not None:
        decision = gate.check_input(cleaned)

    quality: dict[str, Any] = {"ok": False, "action": "no_image", "reasons": []}
    facts: list[RoiStat] = []
    seen: list[str] = []

    if image is None:
        seen.append("这次没有上传影像，系统只能看您的文字描述，做不了影像层面的判断。")
    else:
        assessment = assess_quality(image)
        quality = _quality_payload(assessment)
        if assessment.ok:
            facts = measure_grid(image)
            seen.extend(_findings_text(facts))
        else:
            seen.extend(assessment.reasons)
            seen.append("在图像质量不达标时，系统不会给出任何影像结论。")

    if cleaned:
        seen.append("您描述的症状会由接诊医生结合查体和化验一起判断。")

    severity = _severity(quality["ok"], str(quality["action"]), facts, decision)
    red_flags: list[str] = []
    if decision is not None:
        red_flags = [FLAG_LABELS.get(str(flag), str(flag)) for flag in decision.flags]

    steps = {"urgent": URGENT_STEPS, "attention": ATTENTION_STEPS, "ok": ROUTINE_STEPS}[severity]
    return PatientExplanation(
        severity=severity,
        summary=_summary(severity, quality["ok"], str(quality["action"]), facts),
        what_we_saw=tuple(seen),
        next_steps=tuple(steps),
        red_flags=tuple(red_flags),
        quality=quality,
    )


__all__ = ["PATIENT_DISCLAIMER", "PatientExplanation", "explain_for_patient"]
