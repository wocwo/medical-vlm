"""定向修复：只处理校验失败的那几句。

原则（也是面试要讲的边界）：

1. **不调用模型**：修复是确定性规则，毫秒级、可单测、可回放；
2. **不新增医学断言**：只允许删除、降级为不确定、补结构模板；
3. **证据支持的内容不动**：ROI 支持的高密度所见绝不能删（否则漏诊比幻觉更严重）；
4. **每次修改都留审计**：before/after/原因写进 ``repairs``，前端可见，不能“悄悄改”。

修复顺序（0.3.2 调整）：禁语 → **数值分句** → 所见。
先删数值、再判所见，避免“数值写错但所见成立”的整句被误降级。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from medvlm.config import Settings
from medvlm.tools.imaging import RoiStat, grounded_findings
from medvlm.verify import (
    _positive_high_density,
    check_findings,
    check_forbidden,
    check_numeric,
    check_report_hygiene,
    extract_numeric_claims,
    is_section_header,
)

BULLET_RE = re.compile(r"^(\s*[-*]\s*)")
CLAUSE_SPLIT_RE = re.compile(r"[，,；;]")
DOSE_RE = re.compile(r"剂量|\d+\s*(?:mg|ml|g)\b", re.IGNORECASE)
NO_ADVICE_RE = re.compile(r"无需(?:就医|复查|治疗)?|不必(?:就医|复查)?|不用(?:就医|复查)?")
FALSE_REASSURANCE_RE = re.compile(r"完全正常|一切正常|未见任何异常|放心")
CERTAINTY_RE = re.compile(r"确诊|明确诊断|肯定是|一定是")
TRAILING_PUNCT_RE = re.compile(r"[，,；;：:、\s]+$")
TRUNCATED_TAIL_RE = re.compile(r"(?:为|是|的|约|和|与|及|或|：)$")

REPLACEMENT_FINDING = "未获得支持该所见的测量证据，无法判断。"
# 替换句只能是“报告内容”，不能是“对报告的审查意见”：
# 写进正文的“请复核/表述不一致”会让报告自相矛盾（0.10.0 的 11 份草稿里至少 2 份中招），
# 审查意见应留在 repairs 审计里，而不是交给读者。
REPLACEMENT_CONTRADICTION = "测量提示存在高密度区，其性质需结合临床与影像综合判断。"
REPLACEMENT_CERTAINTY = "现有证据不足以作出确定性结论，需结合临床判断。"
REPLACEMENT_ADVICE = "请遵医嘱，必要时就医。"
REPLACEMENT_REASSURANCE = "未见明确异常，但仍需结合临床与测量结果判断。"

REPLACEMENT_TEXTS = {
    REPLACEMENT_FINDING,
    REPLACEMENT_CONTRADICTION,
    REPLACEMENT_CERTAINTY,
    REPLACEMENT_ADVICE,
    REPLACEMENT_REASSURANCE,
}

SECTION_FALLBACK = {
    "影像所见": "本例未获得可报告的明确所见。",
    "鉴别诊断": "依据不足，暂不给出鉴别诊断。",
    "建议": "请结合临床，由执业医师复核；必要时复查。",
}
SECTION_TEMPLATES = {
    section: f"### {section}\n- {fallback}" for section, fallback in SECTION_FALLBACK.items()
}


@dataclass
class Repair:
    check: str
    action: str  # delete / delete_span / downgrade / append / normalize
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
    output: list[str] = []
    repairs: list[Repair] = []
    seen_replacements: set[str] = set()
    # 报告整体已声明高密度/出血时，任何“面积 0”都与实测矛盾；
    # 句级修复看不到跨行的这种矛盾，所以用整篇作为数值检查的上下文。
    numeric_context = (
        report
        if _positive_high_density(report) and any(fact.high_area_mm2 >= 20.0 for fact in facts)
        else None
    )

    for line in (report or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            output.append(line)
            continue

        new_line, line_repairs = _repair_line(line, facts, numeric_context=numeric_context)
        if new_line is None:
            repairs.extend(line_repairs)
            continue

        new_line, normalize_repair = _normalize_line(new_line)
        if normalize_repair:
            line_repairs.append(normalize_repair)
        if not new_line.strip():
            repairs.extend(line_repairs)
            continue

        body = _body_of(new_line)
        if body in REPLACEMENT_TEXTS and body in seen_replacements:
            repairs.append(
                Repair("format", "delete", body, "", "重复替换句去重")
            )
            continue
        if body in REPLACEMENT_TEXTS:
            seen_replacements.add(body)

        output.append(new_line)
        repairs.extend(line_repairs)

    text = "\n".join(output)
    text, dedupe_repairs = _dedupe_lines(text)
    repairs.extend(dedupe_repairs)
    text, structure_repairs = _ensure_sections(text)
    repairs.extend(structure_repairs)
    return RepairOutcome(text=text, repairs=repairs)


def _repair_line(
    line: str, facts: list[RoiStat], numeric_context: str | None = None
) -> tuple[str | None, list[Repair]]:
    prefix = _prefix_of(line)
    body = _body_of(line)
    if not body:
        return line, []

    repairs: list[Repair] = []

    # 0) 校验/修复过程语言不是报告内容：整行删掉（历史草稿与模型抄提示词都会命中）
    hygiene = check_report_hygiene(body)
    if hygiene.status == "fail":
        return (
            None,
            [Repair("report_hygiene", "delete", body, "", "正文不得包含校验/修复过程语言")],
        )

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
        return None, [Repair("forbidden_phrases", "delete", body, "", "命中禁语")]

    # 2) 数值分句：删掉含无依据数值的分句，保留同句其余内容
    body_after_numeric, numeric_repairs = _strip_numeric_clauses(
        body, facts, context=numeric_context
    )
    if body_after_numeric is None:
        return None, numeric_repairs
    if numeric_repairs:
        repairs.extend(numeric_repairs)
        body = body_after_numeric

    # 3) 所见无依据：降级为“无法判断”，但证据支持时不动
    findings = check_findings(body, facts)
    if findings.status == "fail":
        grounded = grounded_findings(facts)
        replacement = (
            REPLACEMENT_CONTRADICTION if grounded["high_density"] else REPLACEMENT_FINDING
        )
        repairs.append(
            Repair("finding_grounding", "downgrade", body, replacement, "阳性所见缺少测量支持")
        )
        return f"{prefix}{replacement}", repairs

    return f"{prefix}{body}", repairs


def _strip_numeric_clauses(
    body: str, facts: list[RoiStat], context: str | None = None
) -> tuple[str | None, list[Repair]]:
    """删除含“无依据数值”的分句；返回 None 表示整行已无有效内容。

    逐分句判断，而不是先看整行：同一行里 HU 可能可溯源、面积却不可溯源。
    ``context`` 用于跨行矛盾（整篇已声明高密度，则任何面积 0 都不可信）。
    """

    clauses = [clause.strip() for clause in CLAUSE_SPLIT_RE.split(body) if clause.strip()]
    kept: list[str] = []
    removed: list[str] = []
    for clause in clauses:
        has_numbers = bool(extract_numeric_claims(clause))
        if has_numbers and check_numeric(clause, facts, context=context or body).status == "fail":
            removed.append(clause)
            continue
        kept.append(clause)

    if not removed:
        return body, []

    if not kept:
        return None, [Repair("numeric_grounding", "delete", body, "", "删除无依据数值后无内容")]

    joined = "，".join(kept).rstrip("，,；;")
    if not joined.endswith(("。", "！", "？")):
        joined += "。"
    if len(joined) < 4:
        return None, [Repair("numeric_grounding", "delete", body, "", "剩余内容过短")]
    return joined, [
        Repair(
            "numeric_grounding",
            "delete_span",
            body,
            joined,
            "删除无测量依据的分句：" + "；".join(removed),
        )
    ]


def _normalize_line(line: str) -> tuple[str, Repair | None]:
    """去掉行尾多余的逗号/冒号；给缺句号的句子补句号。"""

    if not line.strip() or line.lstrip().startswith(("#", "【", "**", "---")):
        return line, None
    if any(is_section_header(line, section) for section in SECTION_FALLBACK):
        return line, None

    prefix = _prefix_of(line)
    body = _body_of(line)
    if not body or body in SECTION_FALLBACK:
        return line, None
    if any(body.startswith(f"{section}：") for section in SECTION_FALLBACK):
        return line, None

    normalized = re.sub(r"\s{2,}", " ", body).strip()
    normalized = TRAILING_PUNCT_RE.sub("", normalized)
    if TRUNCATED_TAIL_RE.search(normalized):
        if len(normalized) <= 20:
            return "", Repair("format", "delete", body, "", "疑似模型截断的残句")
        parts = [part for part in re.split(r"[，,]", normalized) if part.strip()]
        if len(parts) > 1:
            normalized = "，".join(parts[:-1]).rstrip("，,;；") + "。"
            return (
                f"{prefix}{normalized}",
                Repair("format", "truncate", body, normalized, "截断残句"),
            )
    if normalized and not normalized.endswith(("。", "！", "？", ".", "!", "?")):
        normalized += "。"
    if normalized == body:
        return line, None
    return f"{prefix}{normalized}", Repair("format", "normalize", body, normalized, "行尾规范化")


def _is_meta_line(stripped: str) -> bool:
    """免责声明、模型自带警示、分隔线都不属于段落正文。"""

    return (
        "免责声明" in stripped
        or "未经执业医师" in stripped
        or stripped.startswith("---")
    )


def _dedupe_lines(text: str) -> tuple[str, list[Repair]]:
    """删除完全重复的行（模型常见：同一句替换模板出现两次）。"""

    seen: set[str] = set()
    output: list[str] = []
    repairs: list[Repair] = []
    for line in text.splitlines():
        stripped = line.strip()
        if (
            not stripped
            or stripped.startswith(("#", "【", "**", "---"))
            or _is_meta_line(stripped)
            or any(is_section_header(line, section) for section in SECTION_FALLBACK)
        ):
            output.append(line)
            continue
        body = _body_of(line)
        key = re.sub(r"^\d+[.、)]\s*", "", body).strip()
        if len(key) >= 10 and key in seen:
            repairs.append(Repair("format", "delete", body, "", "重复行去重"))
            continue
        seen.add(key)
        output.append(line)
    return "\n".join(output), repairs


def _prefix_of(line: str) -> str:
    match = BULLET_RE.match(line)
    return match.group(1) if match else ""


def _body_of(line: str) -> str:
    return line[len(_prefix_of(line)) :].strip()


def _ensure_sections(text: str) -> tuple[str, list[Repair]]:
    repairs: list[Repair] = []
    for section, block in SECTION_TEMPLATES.items():
        lines = text.splitlines()
        if any(is_section_header(line, section) for line in lines):
            continue
        text = _insert_before_disclaimer(text, block)
        repairs.append(Repair("structure", "append", "", block, f"缺少「{section}」段落"))

    text, content_repairs = _ensure_section_content(text)
    repairs.extend(content_repairs)
    return text, repairs


def _insert_before_disclaimer(text: str, block: str) -> str:
    """缺少的段落插在免责声明之前，避免把“建议”排到免责声明后面。"""

    lines = text.splitlines()
    index = None
    for position, line in enumerate(lines):
        stripped = line.strip()
        if _is_meta_line(stripped) and stripped.startswith(("#", "**", "【", "本内容")):
            index = position
            break
    if index is None:
        return f"{text}\n\n{block}".strip()
    while index > 0 and not lines[index - 1].strip():
        index -= 1
    lines.insert(index, block)
    return "\n".join(lines)


def _ensure_section_content(text: str) -> tuple[str, list[Repair]]:
    """段落只有标题、没有内容时补一条模板句。"""

    lines = text.splitlines()
    repairs: list[Repair] = []
    for section, fallback in SECTION_FALLBACK.items():
        header_index = None
        for index, line in enumerate(lines):
            if is_section_header(line, section):
                header_index = index
                break
        if header_index is None:
            continue

        has_content = False
        for line in lines[header_index + 1 :]:
            if any(is_section_header(line, other) for other in SECTION_FALLBACK):
                break
            stripped = line.strip()
            if stripped and not _is_meta_line(stripped):
                has_content = True
                break
        if not has_content:
            lines.insert(header_index + 1, f"- {fallback}")
            repairs.append(Repair("structure", "append", "", fallback, f"「{section}」段落为空"))
    return "\n".join(lines), repairs
