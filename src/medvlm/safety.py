"""安全护栏：免责声明、危险信号提示、输出后处理。

医疗类项目最容易出问题的地方不是模型效果，而是**表述边界**：
把研究原型当诊断工具、把“考虑”写成“确诊”、把危险信号埋在长文里。
这里用最小、可测试的规则把边界固定下来。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from medvlm import DISCLAIMER
from medvlm.config import SafetySettings

REVIEW_NOTICE = "本内容未经执业医师审核，请勿据此做出临床决策。"
DEFAULT_DISCLAIMER = DISCLAIMER


def detect_risk_flags(text: str, terms: Iterable[str]) -> list[str]:
    """找出文本中出现的危险信号词（去重，按出现顺序）。"""

    if not text:
        return []
    flags: list[str] = []
    seen: set[str] = set()
    for term in terms:
        if not term or term in seen:
            continue
        if term in text:
            seen.add(term)
            flags.append(term)
    return flags


def merge_flags(*groups: Sequence[str]) -> list[str]:
    merged: list[str] = []
    for group in groups:
        for item in group:
            if item not in merged:
                merged.append(item)
    return merged


def append_disclaimer(text: str, settings: SafetySettings) -> str:
    """在结果末尾追加免责声明（幂等）。"""

    body = (text or "").strip()
    if not settings.append_disclaimer:
        return body
    if settings.disclaimer in body:
        return body
    if not body:
        return settings.disclaimer
    return f"{body}\n\n---\n**免责声明**：{settings.disclaimer}"


def build_safety_footer(settings: SafetySettings, flags: Sequence[str]) -> str:
    parts: list[str] = []
    if flags:
        parts.append(
            "⚠️ 检测到可能的危险信号："
            + "、".join(flags)
            + "。如为真实患者，请立即按急诊流程处理，不要依赖本结果。"
        )
    if settings.require_review_notice:
        parts.append(REVIEW_NOTICE)
    return "\n\n".join(parts)


def normalize_output(text: str, *, max_chars: int = 20_000) -> str:
    """裁掉异常长的输出，防止模型复读撑爆响应。"""

    cleaned = (text or "").strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + "…"
    return cleaned
