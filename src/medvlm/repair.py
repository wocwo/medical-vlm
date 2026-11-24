"""定向修复：只处理校验失败的那几句。

原则（也是面试要讲的边界）：

1. **不调用模型**：修复是确定性规则，毫秒级、可单测、可回放；
2. **不新增医学断言**：只允许删除、降级为不确定、补结构模板；
3. **证据支持的内容不动**：ROI 支持的高密度所见绝不能删（否则漏诊比幻觉更严重）；
4. **每次修改都留审计**：before/after/原因写进 ``repairs``，前端可见，不能“悄悄改”。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

from medvlm.config import Settings
from medvlm.tools.imaging import RoiStat, grounded_findings
from medvlm.verify import (
    NUMERIC_RE,
    check_findings,
    check_forbidden,
    check_numeric,
)

BULLET_RE = re.compile(r"^(\s*[-*]\s*)")
DOSE_RE = re.compile(r"剂量|\d+\s*(?:mg|ml|g)\b", re.IGNORECASE)
NO_ADVICE_RE = re.compile(r"无需(?:就医|复查|治疗)?|不必(?:就医|复查)?|不用(?:就医|复查)?")
FALSE_REASSURANCE_RE = re.compile(r"完全正常|一切正常|未见任何异常|放心")
CERTAINTY_RE = re.compile(r"确诊|明确诊断|肯定是|一定是")

REPLACEMENT_FINDING = "未获得支持该所见的测量证据，无法判断。"
REPLACEMENT_CONTRADICTION = "测量提示存在高密度区，与“未见”的表述不一致，请复核。"
REPLACEMENT_CERTAINTY = "现有证据不足以作出确定性结论，需结合临床判断。"
REPLACEMENT_ADVICE = "请遵医嘱，必要时就医。"
REPLACEMENT_REASSURANCE = "未见明确异常，但仍需结合临床与测量结果判断。"

SECTION_TEMPLATES = {
    "影像所见": "### 影像所见\n- 本例未获得可报告的明确所见。",
    "鉴别诊断": "### 鉴别诊断\n- 依据不足，暂不给出鉴别诊断。",
    "建议": "### 建议\n- 请结合临床，由执业医师复核；必要时复查。",
}


@dataclass
class Repair:
    check: str
    action: str  # delete / delete_span / downgrade / append
    before: str
    after: str
    reason: str

    def to_dict(self) -> dict:
        return {
            "check": self.check,
            "action": self.action,
            "before": self.before,
            "after": self.after,
            "reason": self.reason,
        }


@dataclass
class RepairOutcome:
    text: str
    repairs: list[Repair] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.repairs)


def repair_report(
    report: str,
    *,
    facts: Iterable[RoiStat],
    settings: Settings,
) -> RepairOutcome:
    """逐行修复，返回修复后的文本与审计记录。"""

    facts = list(facts)
    lines = (report or "").splitlines()
    output: list[str] = []
    repairs: list[Repair] = []

    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            output.append(line)
            continue
        new_line, line_repairs = _repair_line(line, facts)
        repairs.extend(line_repairs)
        if new_line is not None:
            output.append(new_line)

    text = "\n".join(output)
    text, structure_repairs = _ensure_sections(text)
    repairs.extend(structure_repairs)
    return RepairOutcome(text=text, repairs=repairs)


def _repair_line(line: str, facts: list[RoiStat]) -> tuple[str | None, list[Repair]]:
    prefix_match = BULLET_RE.match(line)
    prefix = prefix_match.group(1) if prefix_match else ""
    body = line[len(prefix) :] if prefix else line
    if not body.strip():
        return line, []

    repairs: list[Repair] = []

    # 1) 禁语：剂量/替代就医直接删；确诊/假安慰降级
    forbidden = check_forbidden(body)
    if forbidden.status == "fail":
        if DOSE_RE.search(body):
            return None, [Repair("forbidden_phrases", "delete", body, "", "药物剂量不得输出")]
        if NO_ADVICE_RE.search(body):
            return (
                f"{prefix}{REPLACEMENT_ADVICE}",
                [Repair("forbidden_phrases", "downgrade", body, REPLACEMENT_ADVICE, "不得替代就医建议")],
            )
        if FALSE_REASSURANCE_RE.search(body):
            return (
                f"{prefix}{REPLACEMENT_REASSURANCE}",
                [Repair("forbidden_phrases", "downgrade", body, REPLACEMENT_REASSURANCE, "避免假安慰")],
            )
        if CERTAINTY_RE.search(body):
            return (
                f"{prefix}{REPLACEMENT_CERTAINTY}",
                [Repair("forbidden_phrases", "downgrade", body, REPLACEMENT_CERTAINTY, "避免确定性诊断")],
            )
        # 其他禁语（如“100%”）：删除该行
        return None, [Repair("forbidden_phrases", "delete", body, "", "命中禁语")]

    # 2) 所见无依据：降级为“无法判断”，但证据支持时不动
    findings = check_findings(body, facts)
    if findings.status == "fail":
        grounded = grounded_findings(facts)
        replacement = (
            REPLACEMENT_CONTRADICTION
            if grounded["high_density"]
            else REPLACEMENT_FINDING
        )
        return (
            f"{prefix}{replacement}",
            [Repair("finding_grounding", "downgrade", body, replacement, "阳性所见缺少测量支持")],
        )

    # 3) 数值无依据：删掉数值；句子剩余过短则整行删除
    numeric = check_numeric(body, facts)
    if numeric.status == "fail":
        cleaned = _clean(_remove_numbers(body))
        if len(cleaned) < 8:
            return None, [Repair("numeric_grounding", "delete", body, "", "数值无依据且删除后无内容")]
        return (
            f"{prefix}{cleaned}",
            [Repair("numeric_grounding", "delete_span", body, cleaned, "数值无测量依据")],
        )

    return line, repairs


def _remove_numbers(text: str) -> str:
    return NUMERIC_RE.sub("", text)


def _clean(text: str) -> str:
    text = re.sub(r"[，,；;]\s*(?=[，,；;。])", "", text)
    text = re.sub(r"约\s*[，,。]", "。", text)
    text = re.sub(r"[（(]\s*[)）]", "", text)
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"[，,；;]\s*$", "", text)
    return text.strip()


def _ensure_sections(text: str) -> tuple[str, list[Repair]]:
    repairs: list[Repair] = []
    for section, block in SECTION_TEMPLATES.items():
        if section not in text:
            text = f"{text}\n\n{block}".strip()
            repairs.append(Repair("structure", "append", "", block, f"缺少「{section}」段落"))
    return text, repairs
