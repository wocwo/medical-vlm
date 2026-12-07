"""医院工作台 demo：预问诊 + 临床助手 + 知识库引用。

这里的“预问诊”和“临床助手”是研究原型，不是医疗器械，不做诊断、不开药、不替代医生。
它只做三件事：

* 把用户口语里的症状归一成结构化字段；
* 用规则识别需要立即线下处理的红旗；
* 从知识库检索可引用的指南/教材条目，并明确说“知识库有没有依据”。

不接 HIS/PACS，不做真实患者数据，不伪造多院试点。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol

MIN_CITATION_SCORE = 0.15

DISCLAIMER = (
    "研究原型，不是医疗器械。预问诊只做症状整理与就医提示，不构成诊断或治疗建议；"
    "如有胸痛、呼吸困难、意识改变、大出血等急症，请立即拨打 120 或去急诊。"
)

# 症状词表：只用于 demo 归一化，不追求覆盖全部医学表述。
SYMPTOM_TERMS: dict[str, tuple[str, ...]] = {
    "胸痛": ("胸痛", "胸口痛", "心前区痛", "胸部压榨"),
    "呼吸困难": ("呼吸困难", "喘不上气", "气短", "憋气"),
    "心悸": ("心悸", "心慌", "心跳快"),
    "发热": ("发热", "发烧", "体温高"),
    "咳嗽": ("咳嗽", "干咳", "咳痰"),
    "头痛": ("头痛", "头疼"),
    "头晕": ("头晕", "眩晕"),
    "腹痛": ("腹痛", "肚子痛", "腹部痛"),
    "恶心": ("恶心", "想吐"),
    "呕吐": ("呕吐", "吐了"),
    "腹泻": ("腹泻", "拉肚子"),
    "便血": ("便血", "黑便", "大便带血"),
    "血尿": ("血尿", "尿血"),
    "皮疹": ("皮疹", "起疹子", "红疹"),
    "意识改变": ("意识不清", "昏迷", "叫不醒", "意识模糊"),
    "肢体无力": ("肢体无力", "偏瘫", "一侧无力", "手脚没劲"),
    "言语不清": ("言语不清", "说话不清", "口齿不清"),
    "抽搐": ("抽搐", "抽风", "惊厥"),
}

# 红旗规则：满足任一即提示线下急诊；不是诊断，只是安全分流。
RED_FLAG_RULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("胸痛", ("胸痛", "呼吸困难", "大汗", "冷汗", "出汗", "晕厥", "放射痛"), "胸痛伴呼吸困难/大汗/晕厥，需立即急诊排除急症。"),
    ("呼吸困难", ("呼吸困难", "口唇发紫", "不能平卧"), "呼吸困难明显或不能平卧，需立即线下评估。"),
    ("意识改变", ("意识改变", "抽搐", "言语不清", "肢体无力"), "意识改变或突发神经症状，需立即急诊。"),
    ("发热", ("发热", "颈项强直", "皮疹", "意识改变"), "发热伴颈项强直/皮疹/意识改变，需尽快线下评估。"),
    ("腹痛", ("腹痛", "板状腹", "便血", "晕厥"), "腹痛剧烈伴板状腹/便血/晕厥，需立即急诊。"),
    ("便血", ("便血", "头晕", "心悸", "苍白"), "消化道出血伴头晕/心悸/苍白，需尽快急诊。"),
)

_NEXT_QUESTIONS = (
    "这个症状持续多久了？是突然出现还是逐渐加重？",
    "有没有伴随发热、胸痛、呼吸困难、呕吐或意识改变？",
    "有没有高血压、糖尿病、心脏病、肾病等基础病，或正在吃什么药？",
    "有没有做过相关检查/化验？结果方便说一下吗？",
)

_DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(小时|天|周|个月|月|年)")


class RagPort(Protocol):
    def retrieve(self, query: str, *, top_k: int = 3) -> list[Any]: ...


@dataclass
class PreconsultResult:
    reply: str
    structured: dict[str, Any]
    citations: list[dict[str, Any]] = field(default_factory=list)
    red_flags: list[str] = field(default_factory=list)
    disclaimer: str = DISCLAIMER

    def as_dict(self) -> dict[str, Any]:
        return {
            "reply": self.reply,
            "structured": self.structured,
            "citations": self.citations,
            "red_flags": self.red_flags,
            "disclaimer": self.disclaimer,
        }


def normalize_symptoms(text: str) -> list[str]:
    """把口语症状归一成固定词表；按出现顺序去重。"""

    found: list[str] = []
    for canonical, aliases in SYMPTOM_TERMS.items():
        if any(alias in text for alias in aliases):
            found.append(canonical)
    return found


def detect_red_flags(text: str, symptoms: list[str]) -> list[str]:
    flags: list[str] = []
    joined = f"{text} {' '.join(symptoms)}"
    for _, terms, message in RED_FLAG_RULES:
        # 主症状 + 至少一个伴随红旗才算命中；单独“胸痛”不直接升级。
        if (
            terms[0] in joined
            and any(term in joined for term in terms[1:])
            and message not in flags
        ):
            flags.append(message)
    return flags


def extract_duration(text: str) -> str:
    match = _DURATION_RE.search(text)
    return f"{match.group(1)} {match.group(2)}" if match else ""


def _messages_text(messages: list[dict[str, Any]]) -> str:
    parts = []
    for item in messages:
        if not isinstance(item, dict):
            continue
        content = str(item.get("content") or "").strip()
        if content:
            parts.append(content)
    return "\n".join(parts)


def _citation(hit: Any, index: int) -> dict[str, Any]:
    doc = getattr(hit, "document", None)
    return {
        "label": f"K{index}",
        "id": str(getattr(doc, "id", "") or ""),
        "title": str(getattr(doc, "title", "") or ""),
        "source": str(getattr(doc, "source", "") or ""),
        "score": round(float(getattr(hit, "score", 0.0) or 0.0), 4),
        "excerpt": str(getattr(doc, "text", "") or "")[:220],
        "doc_id": str(getattr(doc, "doc_id", "") or ""),
        "page": getattr(doc, "page", None),
        "section": str(getattr(doc, "section", "") or ""),
        "version": str(getattr(doc, "version", "") or ""),
    }


class ClinicEngine:
    """无状态 demo 引擎；多轮历史由调用方每次传入。"""

    def __init__(self, rag: RagPort | None = None) -> None:
        self.rag = rag

    def preconsult(self, messages: list[dict[str, Any]]) -> PreconsultResult:
        text = _messages_text(messages)
        symptoms = normalize_symptoms(text)
        red_flags = detect_red_flags(text, symptoms)
        duration = extract_duration(text)

        citations = self._citations(" ".join(symptoms) or text)
        if not symptoms:
            reply = "请先说说哪里不舒服、持续多久；如果症状很急，直接去急诊，不要等在线问答。"
        elif red_flags:
            reply = "你描述里有需要优先排除的情况：" + red_flags[0] + " 请立即线下就医，不要仅依赖线上问答。"
        elif not duration:
            reply = _NEXT_QUESTIONS[0]
        elif not re.search(r"(发热|呼吸困难|胸痛|呕吐|意识改变|晕厥)", text):
            reply = _NEXT_QUESTIONS[1]
        elif not re.search(r"(高血压|糖尿病|心脏病|肾病|手术|药)", text):
            reply = _NEXT_QUESTIONS[2]
        elif not re.search(r"(检查|化验|CT|B超|血常规|结果)", text):
            reply = _NEXT_QUESTIONS[3]
        else:
            reply = "信息已整理。预问诊不能替代医生，建议携带这些信息到门诊；如症状加重请及时就医。"

        missing = []
        if not duration:
            missing.append("持续时间")
        if not symptoms:
            missing.append("主要症状")
        if not re.search(r"(高血压|糖尿病|心脏病|肾病|手术|药)", text):
            missing.append("基础病/用药")
        if not re.search(r"(检查|化验|CT|B超|血常规|结果)", text):
            missing.append("已有检查")

        structured = {
            "chief_complaint": text[:120] if text else "",
            "symptoms": symptoms,
            "duration": duration,
            "red_flags": red_flags,
            "missing": missing,
            "summary": self._summary(text, symptoms, duration, red_flags),
        }
        return PreconsultResult(reply=reply, structured=structured, citations=citations, red_flags=red_flags)

    def assistant(self, question: str) -> dict[str, Any]:
        question = (question or "").strip()
        if not question:
            return {
                "answer": "请先输入一个医学知识问题。",
                "citations": [],
                "disclaimer": DISCLAIMER,
            }
        citations = self._citations(question)
        if not citations:
            return {
                "answer": "知识库没有检索到可引用条目。这个 demo 不编造指南；请换一个问法，或先导入相应指南。",
                "citations": [],
                "disclaimer": DISCLAIMER,
            }
        refs = "、".join(f"[{item['label']}]" for item in citations)
        lead = citations[0]
        answer = (
            f"知识库检索到 {len(citations)} 条相关内容，最相关的是《{lead['title']}》。"
            f" 可引用的原文要点：{lead['excerpt']}（{refs}）。"
            " 这只回答“知识库怎么说”，不替代医生结合病史、体征和影像做诊断；"
            "具体诊疗请由执业医师判断。"
        )
        return {"answer": answer, "citations": citations, "disclaimer": DISCLAIMER}

    def _citations(self, query: str, *, top_k: int = 3) -> list[dict[str, Any]]:
        """检索证据。

        策略：先取更宽的候选集，按分数降序；低于 ``MIN_CITATION_SCORE`` 的丢掉，
        但只要有命中就至少保留一条（阈值用于“去噪”，不用于“一刀切”）；
        同一文档同一页只留一条，最多 ``top_k`` 条。
        """
        if self.rag is None or not query.strip():
            return []
        hits = []
        v2 = getattr(self.rag, "retrieve_v2", None)
        attempts = [v2] if v2 is not None else []
        attempts.append(self.rag.retrieve)
        for retrieve in attempts:
            try:
                hits = retrieve(query, top_k=max(top_k * 2, 6)) or []
            except Exception:
                hits = []
            if hits:
                break
        if not hits:
            return []
        ranked = sorted(hits, key=lambda hit: float(getattr(hit, "score", 0.0) or 0.0), reverse=True)
        kept = [hit for hit in ranked if float(getattr(hit, "score", 0.0) or 0.0) >= MIN_CITATION_SCORE]
        if not kept and ranked:
            kept = ranked[:1]
        unique = []
        seen = set()
        for hit in kept:
            document = getattr(hit, "document", None)
            key = (getattr(document, "title", ""), getattr(document, "page", None))
            if key in seen:
                continue
            seen.add(key)
            unique.append(hit)
            if len(unique) == top_k:
                break
        return [_citation(hit, index + 1) for index, hit in enumerate(unique)]

    @staticmethod
    def _summary(text: str, symptoms: list[str], duration: str, red_flags: list[str]) -> str:
        symptom_text = "、".join(symptoms) if symptoms else "未识别"
        duration_text = duration or "未提供"
        flag_text = "；".join(red_flags) if red_flags else "未发现规则红旗"
        return (
            f"主诉：{text[:80] or '未提供'}。症状：{symptom_text}；持续时间：{duration_text}；"
            f"安全提示：{flag_text}。"
        )
