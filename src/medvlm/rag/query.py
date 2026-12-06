"""轻量 RAG 查询增强与重排。

参考项目里的“query expansion + hybrid + rerank”不需要一上来就上模型：
先把领域同义词、英文缩写、页码/章节线索补进查询，再用词面覆盖率做一次
可解释的 rerank；如果以后接 cross-encoder，只需替换 ``rerank_hits``。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]{1,}|[\u4e00-\u9fff]{2,}")

# 只做“检索用”的扩展，不改变用户问题本身，也不把扩展词写进答案引用。
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "肺栓塞": ("PE", "pulmonary embolism", "CTPA", "肺动脉栓塞"),
    "ctpa": ("CT肺动脉造影", "肺栓塞", "PE"),
    "脑梗": ("脑梗死", "缺血性卒中", "infarct"),
    "脑出血": ("颅内出血", "ICH", "hemorrhage"),
    "结节": ("nodule", "肺部结节", "lung nodule"),
    "肺炎": ("pneumonia", "肺部感染"),
    "气胸": ("pneumothorax", "胸膜腔积气"),
    "主动脉夹层": ("aortic dissection", "AD"),
    "剂量": ("dose", "给药", "用法用量"),
    "指南": ("guideline", "共识", "推荐"),
}


def expand_query(text: str) -> str:
    """追加领域同义词；幂等，不重复追加已有词。"""

    base = (text or "").strip()
    if not base:
        return ""
    lower = base.lower()
    additions: list[str] = []
    for key, values in _SYNONYMS.items():
        if key.lower() not in lower:
            continue
        for value in values:
            if value.lower() not in lower and value not in additions:
                additions.append(value)
    return " ".join([base, *additions]).strip()


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in _TOKEN_RE.findall(text or "")}


def lexical_overlap(query: str, document_text: str) -> float:
    """查询词在文档中的覆盖率；用于可解释的轻量 rerank。"""

    q = _tokens(query)
    if not q:
        return 0.0
    d = _tokens(document_text)
    return len(q & d) / len(q)


def rerank_hits(
    query: str,
    hits: Sequence[Any],
    *,
    lexical_weight: float = 0.3,
    top_k: int | None = None,
) -> list[Any]:
    """按 ``原分数 + 词面覆盖率`` 重排；保留原 Hit 对象与引用编号。"""

    weight = max(0.0, min(float(lexical_weight), 1.0))
    scored: list[tuple[float, int, Any]] = []
    for index, hit in enumerate(hits):
        document = getattr(hit, "document", None)
        text = " ".join(
            [
                str(getattr(document, "title", "") or ""),
                str(getattr(document, "text", "") or ""),
                str(getattr(document, "section", "") or ""),
                str(getattr(document, "page", "") or ""),
            ]
        )
        base = float(getattr(hit, "score", 0.0) or 0.0)
        score = base + weight * lexical_overlap(query, text)
        scored.append((score, index, hit))
    scored.sort(key=lambda item: (-item[0], item[1]))
    ranked = [item[2] for item in scored]
    return ranked[:top_k] if top_k is not None else ranked


__all__ = ["expand_query", "lexical_overlap", "rerank_hits"]
