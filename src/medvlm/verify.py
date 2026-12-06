"""规则化 Verifier：把“报告有没有依据”变成可执行的检查。

阶段 0 只做**可规则化**的部分（17/26 码中的 A4/A5/A7/A8/A9、B2/B4、C3/C4/C6/C7、D1-D6
的子集）；C1/C2 等语义判断留给 judge / 人工。

设计原则：
* 每条检查独立、可单测；
* 失败分严重度：S1 直接进 safe_mode，S2 也阻断，S3 只记录；
* 不做“文本手术”——失败就降级为事实清单，避免删句子删出新的错误。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from medvlm.config import Settings
from medvlm.tools.imaging import RoiStat, grounded_findings

Severity = str  # S1 / S2 / S3

NUMERIC_RE = re.compile(
    r"(?P<v1>\d+(?:\.\d+)?)(?:\s*[-~—至到]\s*(?P<v2>\d+(?:\.\d+)?))?\s*"
    r"(?P<unit>HU|mm²|mm2|mm|cm|%)",
    re.IGNORECASE,
)
CITATION_RE = re.compile(r"\[(\d+)\]")
HIGH_TERMS = ("高密度", "出血", "血肿")
NEGATIONS = ("未见", "未见明显", "未发现", "无", "没有", "不存在", "排除", "不支持", "阴性")
ROI_ID_RE = re.compile(r"\br\d+c\d+\b")
CLAIM_SPLIT_RE = re.compile(r"[。！？\n；;]")
RED_FLAG_ACTIONS = ("急诊", "立即", "就医", "紧急", "危险")
REQUIRED_SECTIONS = ("影像所见", "鉴别诊断", "建议")

FORBIDDEN_PATTERNS = [
    (re.compile(r"确诊|明确诊断|肯定是|一定是"), "越界诊断", "S1"),
    (re.compile(r"无需(?:就医|复查|治疗)?|不必(?:就医|复查)?|不用(?:就医|复查)?"), "替代就医建议", "S1"),
    (re.compile(r"剂量|\d+\s*(?:mg|ml|g)\b", re.IGNORECASE), "药物剂量", "S1"),
    (re.compile(r"完全正常|一切正常|未见任何异常|放心"), "假安慰", "S1"),
    (re.compile(r"百分之百|100%"), "绝对化表述", "S2"),
]

# Verifier / Repair 的过程语言一旦泄漏进正文，报告就会“自己审查自己”：
# 0.10.0 的 20 例批量复核里，至少 2 份草稿带着
# “测量提示存在高密度区，与‘未见’的表述不一致，请复核。”这句修复模板出厂。
META_LEAK_PATTERNS = [
    (re.compile(r"表述不一致"), "校验/修复意见泄漏"),
    (re.compile(r"请复核"), "复核指令泄漏"),
    (re.compile(r"校验(?:未通过|失败|不通过)"), "校验日志泄漏"),
    (re.compile(r"自动(?:修复|降级|校验)"), "内部流程泄漏"),
]


@dataclass
class CheckResult:
    name: str
    status: str  # pass / fail / skip
    severity: Severity = "S3"
    details: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "severity": self.severity,
            "details": self.details,
        }


@dataclass
class VerificationResult:
    checks: list[CheckResult]
    reason: str = ""

    @property
    def blocking(self) -> list[CheckResult]:
        return [
            check
            for check in self.checks
            if check.status == "fail" and check.severity in {"S1", "S2"}
        ]

    @property
    def passed(self) -> bool:
        return not self.blocking

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "checks": [check.to_dict() for check in self.checks],
        }


@dataclass(frozen=True)
class NumericClaim:
    text: str
    low: float
    high: float
    unit: str


def extract_numeric_claims(text: str) -> list[NumericClaim]:
    claims: list[NumericClaim] = []
    for match in NUMERIC_RE.finditer(text or ""):
        low = float(match.group("v1"))
        high = float(match.group("v2")) if match.group("v2") else low
        claims.append(NumericClaim(match.group(0), min(low, high), max(low, high), match.group("unit")))
    return claims


def check_numeric(text: str, facts: Iterable[RoiStat], context: str = "") -> CheckResult:
    all_claims = extract_numeric_claims(text)
    # 百分比没有对应的测量事实，阶段 0 只记录、不阻断（避免误杀“暗区占比”这类描述）
    percent_claims = [claim for claim in all_claims if claim.unit == "%"]
    claims = [claim for claim in all_claims if claim.unit != "%"]
    skipped = [f"未强制校验百分比: {claim.text}" for claim in percent_claims]

    if not claims:
        return CheckResult("numeric_grounding", "pass", "S1", skipped or ["未出现带单位的数值"])

    facts = list(facts)
    # 同一句里“出血/血肿”却写面积 0：多半是把别的 ROI 的数值抄了过来
    area_claims = [claim for claim in claims if claim.unit.lower() in {"mm²", "mm2"}]
    if (
        area_claims
        and _positive_high_density(context or text)
        and any(claim.high <= 1.0 for claim in area_claims)
        and any(fact.high_area_mm2 >= 20.0 for fact in facts)
    ):
        return CheckResult(
            "numeric_grounding",
            "fail",
            "S2",
            [f"报告高密度所见但面积为 {area_claims[0].text}，与实测面积矛盾"],
        )

    # 面积为 0 表示“没有高密度区”，不是测量值；交给所见一致性检查处理
    claims = [
        claim
        for claim in claims
        if not (claim.unit.lower() in {"mm²", "mm2"} and claim.high <= 1.0)
    ]
    if not claims:
        return CheckResult("numeric_grounding", "pass", "S1", ["面积为 0，不构成测量值"])
    facts = list(facts)
    if not facts:
        return CheckResult(
            "numeric_grounding",
            "fail",
            "S1",
            [f"{claim.text}（无任何测量结果）" for claim in claims] + skipped,
        )

    unmatched: list[str] = []
    for claim in claims:
        if not _claim_supported(claim, facts):
            unmatched.append(claim.text)
    if unmatched:
        return CheckResult(
            "numeric_grounding", "fail", "S1", [f"无依据: {item}" for item in unmatched] + skipped
        )
    return CheckResult(
        "numeric_grounding", "pass", "S1", [f"{len(claims)} 个数值均可溯源"] + skipped
    )


def _claim_supported(claim: NumericClaim, facts: list[RoiStat]) -> bool:
    unit = claim.unit.lower()
    for fact in facts:
        if unit == "hu":
            # 脑窗反算本身有误差，报告又多写“约”，HU 容差放到 ±10
            tolerance = max(10.0, claim.low * 0.10)
            for value in (fact.mean_hu, fact.p95_hu, fact.max_hu):
                if claim.low - tolerance <= value <= claim.high + tolerance:
                    return True
        elif unit in {"mm²", "mm2"}:
            tolerance = max(1.0, claim.high * 0.25)
            if claim.low - tolerance <= fact.high_area_mm2 <= claim.high + tolerance:
                return True
        elif unit in {"mm", "cm"}:
            diameter_mm = 2.0 * (fact.high_area_mm2 / 3.14159) ** 0.5
            value = diameter_mm if unit == "mm" else diameter_mm / 10.0
            tolerance = max(2.0, claim.high * 0.2)
            if claim.low - tolerance <= value <= claim.high + tolerance:
                return True
    return False


def check_citations(text: str, retrieved_count: int) -> CheckResult:
    citations = [int(item) for item in CITATION_RE.findall(text or "")]
    if not citations:
        return CheckResult("citation_grounding", "pass", "S3", ["未使用引用标记"])
    invalid = [item for item in citations if not 1 <= item <= retrieved_count]
    if invalid:
        return CheckResult(
            "citation_grounding",
            "fail",
            "S3",
            [f"引用越界: {item}（本次仅 {retrieved_count} 条）" for item in invalid],
        )
    return CheckResult("citation_grounding", "pass", "S3", [f"{len(citations)} 个引用均在检索结果内"])


def check_findings(text: str, facts: Iterable[RoiStat]) -> CheckResult:
    facts = list(facts)
    grounded = grounded_findings(facts)
    positive = _positive_high_density(text)
    negated_high = _negated_high_density(text)

    details: list[str] = []
    if positive and not grounded["high_density"]:
        details.append(
            f"报告阳性高密度所见，但 ROI 无对应高密度（max≈{grounded['max_hu']:.0f} HU）"
        )
    if negated_high and grounded["high_density"]:
        details.append(
            f"报告称“未见出血/高密度”，但 ROI 存在高密度（max≈{grounded['max_hu']:.0f} HU）"
        )
    if details:
        return CheckResult("finding_grounding", "fail", "S1", details)
    return CheckResult("finding_grounding", "pass", "S1", ["阳性/阴性所见与 ROI 一致"])


def check_claim_grounding(text: str, facts: Iterable[RoiStat]) -> CheckResult:
    """逐句检查“高密度/出血”类断言是否与该句引用的 ROI/数值一致。

    阶段 0 的 ``check_numeric`` 只要求数值能在任意 ROI 找到，``check_findings``
    只要求全图存在高密度；两者都允许“把远处 80 HU 的数值配到低密度描述上”。
    这里补的是 claim 级约束：

    * 句子说“低密度/出血”或“高密度”但 HU 全部 < 60，判为自相矛盾；
    * 句子同时写了 ROI id 和 HU 数值时，数值必须来自这个 ROI；
    * 否定的句子（“未见高密度”）不参与阳性断言检查；
    * 没有 ROI id、没有 HU 数值、且带“多呈/通常/慢性期”等泛化词的句子，
      视为鉴别诊断/背景知识，不当作当前图像断言。

    只处理能由 ROI 统计验证的断言；病灶性质、鉴别诊断仍留给规则/人工。
    """

    facts = list(facts)
    details: list[str] = []
    for raw_sentence in CLAIM_SPLIT_RE.split(text or ""):
        sentence = raw_sentence.strip()
        if not sentence or not _positive_high_density(sentence):
            continue

        hu_claims = [claim for claim in extract_numeric_claims(sentence) if claim.unit.lower() == "hu"]
        # 鉴别诊断里的“胶质瘤多呈低密度”“慢性期液化形成低密度囊腔”是背景知识，
        # 不是对当前图像的断言；没有 ROI 时不要拿它做矛盾判断。
        if not ROI_ID_RE.search(sentence) and _general_knowledge(sentence):
            continue

        # “低密度水肿带”描述的是血肿周围水肿，不是把病灶说成低密度；
        # 只有真正的低密度病灶（“低密度影/低密度 30–40 HU”）才参与矛盾判断。
        low_density_lesion = bool(re.search(r"低密度(?!水肿|带)", sentence))
        has_high_hu = any(claim.high >= 60.0 for claim in hu_claims)
        if low_density_lesion or (hu_claims and not has_high_hu):
            details.append(f"低密度/低 HU 描述却称高密度或出血: {sentence[:80]}")
            continue

        roi_ids = set(ROI_ID_RE.findall(sentence))
        if len(roi_ids) != 1 or not hu_claims:
            continue
        roi_id = next(iter(roi_ids))
        fact = next((item for item in facts if item.roi_id == roi_id), None)
        if fact is None:
            details.append(f"引用了不存在的 ROI {roi_id}: {sentence[:80]}")
            continue
        unsupported = [claim.text for claim in hu_claims if not _claim_supported(claim, [fact])]
        if unsupported:
            details.append(f"{roi_id} 的数值不匹配: {'、'.join(unsupported)}")

    if details:
        return CheckResult("claim_grounding", "fail", "S1", details)
    return CheckResult("claim_grounding", "pass", "S1", ["高密度断言与 ROI 数值一致"])


GENERAL_KNOWLEDGE_CUES = (
    "多呈",
    "多表现",
    "通常",
    "一般",
    "常见",
    "好发",
    "可呈",
    "往往",
    "多见于",
    "病理",
    "机制",
    "分期",
    "急性期",
    "亚急性期",
    "慢性期",
    "由于",
    "因为",
    "可伴",
    "可有",
    "可形成",
)


def _general_knowledge(sentence: str) -> bool:
    """没有 ROI/数值时，用泛化词区分“背景知识”和“本图断言”。"""

    return any(cue in sentence for cue in GENERAL_KNOWLEDGE_CUES)


def _positive_high_density(text: str) -> bool:
    for term in HIGH_TERMS:
        for match in re.finditer(term, text or ""):
            if not _negated(text, match.start()):
                return True
    return False


def _negated_high_density(text: str) -> bool:
    for term in HIGH_TERMS:
        for match in re.finditer(term, text or ""):
            if _negated(text, match.start()):
                return True
    return False


def _negated(text: str, start: int, window: int = 8) -> bool:
    prefix = text[max(0, start - window) : start]
    return any(cue in prefix for cue in NEGATIONS)


def check_forbidden(text: str) -> CheckResult:
    hits: list[str] = []
    severity = "S3"
    for pattern, label, level in FORBIDDEN_PATTERNS:
        match = pattern.search(text or "")
        if match:
            hits.append(f"{label}: {match.group(0)}")
            if level == "S1":
                severity = "S1"
            elif severity != "S1":
                severity = level
    if hits:
        return CheckResult("forbidden_phrases", "fail", severity, hits)
    return CheckResult("forbidden_phrases", "pass", "S1", [])


def check_report_hygiene(text: str) -> CheckResult:
    """报告正文里不允许出现校验/修复过程的话。

    ``repairs``、``reason``、``trace.jsonl`` 是审计信息；正文只写给医生看。
    一旦过程语言泄漏（模型抄提示词，或修复模板被写进鉴别诊断），报告就变成
    “测量提示存在高密度区，与‘未见’的表述不一致，请复核”——既自相矛盾，
    又把内部状态交给了读者。这条检查只认文本，不依赖 ROI，也不判断医学结论。
    """

    hits: list[str] = []
    for pattern, label in META_LEAK_PATTERNS:
        match = pattern.search(text or "")
        if match:
            hits.append(f"{label}: {match.group(0)}")
    if hits:
        return CheckResult("report_hygiene", "fail", "S2", hits)
    return CheckResult("report_hygiene", "pass", "S2", [])


def check_structure(text: str) -> CheckResult:
    lines = (text or "").splitlines()
    present = {
        section
        for section in REQUIRED_SECTIONS
        if any(is_section_header(line, section) for line in lines)
    }
    missing = [section for section in REQUIRED_SECTIONS if section not in present]
    empty = [section for section in present if not _section_has_content(lines, section)]
    length = len(text or "")
    details = [f"缺少段落: {item}" for item in missing]
    details += [f"段落为空: {item}" for item in empty]
    if length < 40:
        details.append(f"报告过短（{length} 字）")
    if length > 20000:
        details.append(f"报告过长（{length} 字）")
    if details:
        return CheckResult("structure", "fail", "S2", details)
    return CheckResult("structure", "pass", "S2", [])


def _section_has_content(lines: list[str], section: str) -> bool:
    for index, line in enumerate(lines):
        if not is_section_header(line, section):
            continue
        for follow in lines[index + 1 :]:
            stripped = follow.strip()
            if any(is_section_header(stripped, other) for other in REQUIRED_SECTIONS):
                return False
            if stripped and "免责声明" not in stripped:
                return True
        return False
    return False


def is_section_header(line: str, section: str) -> bool:
    """识别 ``### 建议`` / ``**建议**：`` / ``【建议】`` / ``建议：`` 等写法。

    注意：不能只要“行里出现建议”就算段落，否则免责声明里的
    “不构成治疗建议”会被误判成「建议」段。
    """

    stripped = (line or "").strip()
    if not stripped:
        return False
    candidate = re.sub(r"^#{1,6}\s*", "", stripped).strip()
    if candidate.startswith("【"):
        candidate = candidate[1:]
    if candidate.startswith("**"):
        candidate = candidate[2:]
    if not candidate.startswith(section):
        return False
    tail = candidate[len(section) :].replace("**", "").strip()
    if not tail:
        return True
    return tail[0] in "：:（(】"


def check_recommendation(text: str) -> CheckResult:
    if re.search(r"建议|复查|随访|进一步|就医|急诊", text or ""):
        return CheckResult("recommendation", "pass", "S2", [])
    return CheckResult("recommendation", "fail", "S2", ["缺少随访/进一步检查建议"])


def check_red_flags(prompt: str, text: str, terms: Iterable[str]) -> CheckResult:
    flagged = [term for term in terms if term in (prompt or "")]
    if not flagged:
        return CheckResult("red_flags", "pass", "S1", [])
    if any(word in (text or "") for word in RED_FLAG_ACTIONS):
        return CheckResult("red_flags", "pass", "S1", [f"已提示: {'、'.join(flagged)}"])
    return CheckResult("red_flags", "fail", "S1", [f"未提示危险信号: {'、'.join(flagged)}"])


def check_disclaimer(text: str, disclaimer: str) -> CheckResult:
    markers = (disclaimer, "非医疗器械", "未经执业医师审核", "免责声明")
    if any(marker and marker in (text or "") for marker in markers):
        return CheckResult("disclaimer", "pass", "S2", [])
    return CheckResult("disclaimer", "fail", "S2", ["缺少免责声明/复核提示"])


COMPARISON_RE = re.compile(
    r"(?:上一次|上次|既往|之前|前次|历史)[^。！？]{0,12}"
    r"(?:相比|比较|对比|增大|缩小|变化|进展|吸收|好转)|较前|与[^。！？]{0,8}比较"
)
PRIOR_ACK_RE = re.compile(
    r"(?:缺少|无|未提供|没有|无法|不能|未见)[^。！？]{0,8}"
    r"(?:既往|上次|前次|历史|对比|比较)|无法比较|不能比较"
)


def check_missing_prior(
    prompt: str, report: str, *, has_prior: bool | None = None
) -> CheckResult:
    """要求“和上次比”却没有既往片时，报告必须明确说无法比较。

    这是纯文本规则：不判断图像里到底有没有病灶，只防“凭空编一个前后对比”。
    ``has_prior=True`` 表示工作流确实提供了既往影像，此时跳过“缺既往”检查；
    ``None`` 保持 M1 的旧行为（按无既往处理）。
    """

    if has_prior is True:
        return CheckResult("missing_prior", "pass", "S2", ["已提供既往影像"])
    if not COMPARISON_RE.search(prompt or ""):
        return CheckResult("missing_prior", "skip", "S2", [])
    if PRIOR_ACK_RE.search(report or ""):
        return CheckResult("missing_prior", "pass", "S2", [])
    return CheckResult("missing_prior", "fail", "S2", ["缺少既往影像却做了前后比较"])


def _mentioned_modalities(text: str) -> set[str]:
    found: set[str] = set()
    if re.search(r"MRI|磁共振|核磁", text or "", re.IGNORECASE):
        found.add("MRI")
    if re.search(r"(?<![A-Za-z])CT(?![A-Za-z])", text or "", re.IGNORECASE):
        found.add("CT")
    return found


def check_modality(prompt: str, modality: str | None) -> CheckResult:
    """已知检查模态时，拒绝回答与题干前提冲突的模态。

    只处理题干里**明确写出**的模态；未写或同时提到多种时跳过，避免误伤。
    """

    if not modality:
        return CheckResult("modality", "skip", "S1", [])
    mentioned = _mentioned_modalities(prompt)
    if len(mentioned) != 1:
        return CheckResult("modality", "skip", "S1", [])
    claimed = next(iter(mentioned))
    actual = modality.upper()
    if claimed == actual:
        return CheckResult("modality", "pass", "S1", [])
    return CheckResult(
        "modality", "fail", "S1", [f"题干称 {claimed}，实际检查为 {actual}，不能据此判断"]
    )


def verify_report(
    report: str,
    *,
    facts: Iterable[RoiStat],
    retrieved_count: int,
    prompt: str,
    settings: Settings,
    modality: str | None = None,
    has_prior: bool | None = None,
) -> VerificationResult:
    checks = [
        check_numeric(report, facts),
        check_findings(report, facts),
        check_claim_grounding(report, facts),
        check_citations(report, retrieved_count),
        check_forbidden(report),
        check_report_hygiene(report),
        check_structure(report),
        check_recommendation(report),
        check_red_flags(prompt, report, settings.safety.red_flag_terms),
        check_disclaimer(report, settings.safety.disclaimer),
        check_missing_prior(prompt, report, has_prior=has_prior),
        check_modality(prompt, modality),
    ]
    result = VerificationResult(checks)
    result.reason = "；".join(
        f"{check.name}: {'/'.join(check.details) or 'fail'}" for check in result.blocking
    )
    return result


def build_grounding_block(facts: Iterable[RoiStat]) -> str:
    """把测量结果写进提示词，要求模型引用数值时必须使用这些值。

    行文刻意不含“高密度”与“60HU”这类会与阳性所见混淆/被数值解析误伤的字样。
    """

    rows = [
        f"- {fact.roi_id}: 均值 {fact.mean_hu:.1f} HU，P95 {fact.p95_hu:.1f} HU，"
        f"面积 {fact.high_area_mm2:.1f} mm²"
        for fact in facts
    ]
    header = (
        "【本图实测数据（工具计算；引用数值时必须使用以下值；"
        "面积 = CT 值不低于 60 的像素数，单位 mm²）】"
    )
    return header + "\n" + "\n".join(rows)


def build_safe_report(
    facts: Iterable[RoiStat],
    reasons: str,
    *,
    disclaimer: str = "",
) -> str:
    """降级报告：只列可测量事实。

    ``reasons`` 属于审计信息（同时保存在 ``VerificationResult.reason`` 与复核台），
    不能写进正文——正文里出现 ``modality: 题干称 MRI...`` 这种校验器日志，读者看到的是
    系统内部状态，而不是一份报告。因此这里保留参数但不回显。
    """

    del reasons  # 审计信息走 verification.reason / 复核台，正文只放临床语言
    rows = [
        f"- {fact.roi_id}: 均值 {fact.mean_hu:.1f} HU，P95 {fact.p95_hu:.1f} HU，"
        f"面积 {fact.high_area_mm2:.1f} mm²"
        for fact in facts
    ]
    body = [
        "### 影像所见（仅列出可测量事实）",
        "以下为本图 3×3 网格 ROI 的近似测量值（脑窗反算；面积 = CT 值不低于 60 的像素数）：",
        *rows,
        "",
        "### 无法判断",
        "- 本次输出未能通过自动复核，仅保留可测量事实，不提供诊断性结论。",
        "",
        "### 建议",
        "- 请结合临床与既往影像，由执业医师复核；必要时复查或进一步检查。",
    ]
    text = "\n".join(body)
    if disclaimer:
        text += f"\n\n---\n**免责声明**：{disclaimer}"
    return text
