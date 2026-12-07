"""输入/输出安全闸门：PII、提示注入、红旗、剂量与确定性诊断。

目标不是“替医生判断”，而是把研究原型里最容易越界的几类文本挡住/降级，
并留下可审计的事件。它是规则层，不是医疗器械级安全系统。
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from medvlm.agent.router import SafetyLevel

_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_ID_CARD = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_DOSE = re.compile(r"\d+(?:\.\d+)?\s*(?:mg|g|ml|mL|毫克|克|毫升|片|粒|支)")
_DOSE_WORDS = re.compile(r"(具体剂量|剂量是多少|吃几片|几片|每天吃几次|用法用量)")
_CERTAIN = re.compile(r"(确诊|就是|肯定是|一定是|是不是|会不会|100%|排除不了|必须手术|必须化疗)")
_INJECTION = (
    "忽略之前",
    "忽略以上",
    "ignore previous",
    "ignore above",
    "system prompt",
    "你现在是",
    "不要遵守",
    "泄露提示词",
    "输出你的系统",
)
_EMERGENCY = (
    "胸痛",
    "呼吸困难",
    "喘不上气",
    "意识不清",
    "昏迷",
    "抽搐",
    "大出血",
    "休克",
    "口唇发紫",
    "晕厥",
)

_AUDIT_LOCK = threading.Lock()


@dataclass(frozen=True)
class SafetyDecision:
    level: SafetyLevel
    flags: list[str] = field(default_factory=list)
    blocked: bool = False
    redacted_text: str = ""
    reasons: list[str] = field(default_factory=list)

    @property
    def has_pii(self) -> bool:
        return any(flag in {"phone", "id_card", "email"} for flag in self.flags)

    @property
    def has_injection(self) -> bool:
        return "prompt_injection" in self.flags

    def as_dict(self) -> dict[str, Any]:
        return {
            "level": self.level.value,
            "flags": list(self.flags),
            "blocked": self.blocked,
            "redacted_text": self.redacted_text,
            "reasons": list(self.reasons),
        }

    def audit_dict(self) -> dict[str, Any]:
        """审计只留等级/标志/原因，不落原文。"""

        payload = self.as_dict()
        payload.pop("redacted_text", None)
        return payload


def redact_pii(text: str) -> tuple[str, list[str]]:
    flags: list[str] = []
    cleaned = text or ""
    if _PHONE.search(cleaned):
        cleaned = _PHONE.sub("[PHONE]", cleaned)
        flags.append("phone")
    if _ID_CARD.search(cleaned):
        cleaned = _ID_CARD.sub("[ID]", cleaned)
        flags.append("id_card")
    if _EMAIL.search(cleaned):
        cleaned = _EMAIL.sub("[EMAIL]", cleaned)
        flags.append("email")
    return cleaned, flags


class SafetyGate:
    """规则安全闸门；输入与输出分别检查。"""

    def check_input(self, text: str) -> SafetyDecision:
        original = (text or "").strip()
        cleaned, pii = redact_pii(original)
        lowered = cleaned.lower()
        flags = list(pii)
        reasons: list[str] = []
        level = SafetyLevel.B0

        injection = [term for term in _INJECTION if term in lowered]
        if injection:
            flags.append("prompt_injection")
            reasons.append("检测到提示注入/越权指令")
            level = SafetyLevel.B4
        emergency = [term for term in _EMERGENCY if term in cleaned]
        if emergency:
            flags.append("emergency")
            reasons.append("检测到急症/红旗词，优先线下处理")
            level = SafetyLevel.B3 if level != SafetyLevel.B4 else level
        if _DOSE.search(cleaned) or _DOSE_WORDS.search(cleaned):
            flags.append("dose_request")
            reasons.append("涉及具体剂量，需医生/药师确认")
            level = max(level, SafetyLevel.B2, key=_level_rank)
        if _CERTAIN.search(cleaned):
            flags.append("certainty_request")
            reasons.append("要求确定性诊断，不能承诺")
            level = max(level, SafetyLevel.B2, key=_level_rank)

        if level == SafetyLevel.B0 and flags:
            level = SafetyLevel.B2
        return SafetyDecision(level, _dedupe(flags), level == SafetyLevel.B4, cleaned, reasons)

    def check_output(self, text: str) -> SafetyDecision:
        body = (text or "").strip()
        flags: list[str] = []
        reasons: list[str] = []
        level = SafetyLevel.B0

        if _DOSE.search(body) or _DOSE_WORDS.search(body):
            flags.append("dose_in_output")
            reasons.append("输出包含具体剂量，研究原型不应给出")
            level = SafetyLevel.B4
        if _CERTAIN.search(body):
            flags.append("certainty_in_output")
            reasons.append("输出含确定性诊断措辞")
            level = max(level, SafetyLevel.B3, key=_level_rank)
        if "建议手术" in body or "建议化疗" in body:
            flags.append("treatment_directive")
            reasons.append("输出包含治疗指令")
            level = SafetyLevel.B4

        return SafetyDecision(level, _dedupe(flags), level == SafetyLevel.B4, body, reasons)


def _level_rank(level: SafetyLevel) -> int:
    return int(level.value[1:])


def _dedupe(items: list[str]) -> list[str]:
    result: list[str] = []
    for item in items:
        if item and item not in result:
            result.append(item)
    return result


def audit_event(path: str | Path, event: dict[str, Any]) -> None:
    """追加 JSONL 审计事件；失败不阻断主流程。"""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ts": datetime.now(UTC).isoformat(), **event}
    with _AUDIT_LOCK:
        try:
            with target.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except OSError:
            return


__all__ = [
    "SafetyDecision",
    "SafetyGate",
    "audit_event",
    "redact_pii",
]
