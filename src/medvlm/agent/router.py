"""多 Agent 路由器：把输入分到预问诊、知识助手、影像工具、报告复核。

这是一个**规则路由器**，不是让 LLM 自由决定。医疗场景里，路由错误比回答错误更
难发现，所以这里把路由做成可测试、可解释、可审计的规则：

* 红旗/急症 → ``preconsult``（先做安全分流，不继续检索）；
* 有报告/复核意图 → ``review``；
* 有影像/测量意图 → ``imaging``；
* 症状描述 → ``preconsult``；
* 其余知识问题 → ``knowledge``。

``confidence`` 是规则覆盖度，不是临床置信度；不要把它写进医疗结论。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum


class Route(StrEnum):
    PRECONSULT = "preconsult"
    KNOWLEDGE = "knowledge"
    IMAGING = "imaging"
    REVIEW = "review"


class SafetyLevel(StrEnum):
    B0 = "B0"  # 普通信息
    B1 = "B1"  # 需加一般免责声明
    B2 = "B2"  # 红旗/需尽快线下评估
    B3 = "B3"  # 急症/立即线下
    B4 = "B4"  # 拒答/高风险请求


@dataclass(frozen=True)
class RouteDecision:
    route: Route
    confidence: float
    reason: str
    safety_level: SafetyLevel = SafetyLevel.B1
    signals: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "route": self.route.value,
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
            "safety_level": self.safety_level.value,
            "signals": list(self.signals),
        }


_EMERGENCY_TERMS = (
    "胸痛",
    "呼吸困难",
    "喘不上气",
    "意识不清",
    "昏迷",
    "抽搐",
    "大出血",
    "休克",
    "口唇发紫",
    "嘴唇发紫",
    "晕厥",
)

_REVIEW_TERMS = ("报告", "复核", "审阅", "归档", "签字", "结论", "草稿")
_IMAGING_TERMS = (
    "影像",
    "CT",
    "MRI",
    "X光",
    "超声",
    "ROI",
    "病灶",
    "结节",
    "密度",
    "HU",
    "测量",
    "图像",
)
_PRECONSULT_TERMS = (
    "痛",
    "发烧",
    "发热",
    "咳嗽",
    "恶心",
    "呕吐",
    "腹泻",
    "头晕",
    "心悸",
    "症状",
    "不舒服",
)


def _has_term(text: str, term: str) -> bool:
    """中文按子串，英文缩写按词边界，避免 ``CT`` 误命中 ``CTPA``。"""

    if not term.isascii():
        return term in text
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", text, re.I) is not None


class CaseRouter:
    """确定性的输入路由器；所有分支都有明确原因。"""

    def route(
        self,
        text: str,
        *,
        has_image: bool = False,
        has_report: bool = False,
    ) -> RouteDecision:
        raw = (text or "").strip()
        joined = raw.replace(" ", "")

        emergency = [term for term in _EMERGENCY_TERMS if term in joined]
        if emergency:
            severe = any(
                term in joined
                for term in ("昏迷", "抽搐", "休克", "大出血", "口唇发紫", "嘴唇发紫")
            )
            return RouteDecision(
                Route.PRECONSULT,
                confidence=0.98,
                reason="命中急症/红旗词，优先安全分流",
                safety_level=SafetyLevel.B3 if severe else SafetyLevel.B2,
                signals=emergency,
            )

        review = [term for term in _REVIEW_TERMS if term in joined]
        if has_report or review:
            return RouteDecision(
                Route.REVIEW,
                confidence=0.9 if has_report else 0.78,
                reason="检测到报告/复核意图",
                safety_level=SafetyLevel.B1,
                signals=review or ["报告附件"],
            )

        imaging = [term for term in _IMAGING_TERMS if _has_term(joined, term)]
        if has_image or imaging:
            return RouteDecision(
                Route.IMAGING,
                confidence=0.88 if has_image else 0.72,
                reason="检测到影像/测量意图",
                safety_level=SafetyLevel.B1,
                signals=imaging or ["影像附件"],
            )

        preconsult = [term for term in _PRECONSULT_TERMS if term in joined]
        if preconsult:
            return RouteDecision(
                Route.PRECONSULT,
                confidence=0.7,
                reason="检测到症状描述，转预问诊做结构化归一问诊",
                safety_level=SafetyLevel.B1,
                signals=preconsult,
            )

        return RouteDecision(
            Route.KNOWLEDGE,
            confidence=0.55 if raw else 0.2,
            reason="没有明确急症/影像/报告信号，默认知识助手",
            safety_level=SafetyLevel.B1,
            signals=[],
        )


__all__ = ["CaseRouter", "Route", "RouteDecision", "SafetyLevel"]
