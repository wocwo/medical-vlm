"""小型检索评测：只看“正确条目有没有被召回”，不调用 LLM。

这是种子知识库的回归测试，不是医学检索 benchmark。真实临床检索需要更大、去重、
按指南版本管理的语料和医生标注的 query-document 对，不能拿 12 条自造 query
外推召回率。
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol


class _Hit(Protocol):
    document: Any


class _Retriever(Protocol):
    def retrieve(self, query: str, *, top_k: int = 4) -> list[_Hit]: ...


def load_retrieval_cases(path: str | Path) -> list[dict[str, Any]]:
    """读取 JSONL；每条必须有 id/query/expected_ids。"""

    cases: list[dict[str, Any]] = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"第 {line_no} 行不是合法 JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"第 {line_no} 行必须是对象")
        query = str(payload.get("query") or "").strip()
        expected = payload.get("expected_ids") or []
        if not query or not isinstance(expected, list) or not expected:
            raise ValueError(f"第 {line_no} 行缺少 query 或 expected_ids")
        cases.append(
            {
                "id": str(payload.get("id") or f"case-{line_no}"),
                "query": query,
                "expected_ids": [str(item) for item in expected],
                "note": str(payload.get("note") or ""),
            }
        )
    if not cases:
        raise ValueError(f"评测集为空: {path}")
    return cases


def evaluate_retrieval(
    cases: Iterable[dict[str, Any]],
    retriever: _Retriever,
    *,
    top_k: int = 4,
) -> dict[str, Any]:
    """计算 seed 检索的 Hit@1/Hit@3/Hit@top_k/MRR。"""

    rows: list[dict[str, Any]] = []
    for case in cases:
        expected = [str(item) for item in case["expected_ids"]]
        hits = retriever.retrieve(str(case["query"]), top_k=top_k)
        retrieved = [str(getattr(hit.document, "id", "")) for hit in hits]
        rank = next(
            (index + 1 for index, doc_id in enumerate(retrieved) if doc_id in expected),
            None,
        )
        rows.append(
            {
                "id": case["id"],
                "query": case["query"],
                "expected_ids": expected,
                "retrieved_ids": retrieved,
                "rank": rank,
                "hit_at_1": rank == 1,
                "hit_at_3": rank is not None and rank <= 3,
                f"hit_at_{top_k}": rank is not None,
                "reciprocal_rank": 1.0 / rank if rank else 0.0,
            }
        )

    total = len(rows)
    summary = {
        "count": total,
        "top_k": top_k,
        "hit_at_1": round(sum(row["hit_at_1"] for row in rows) / total, 4),
        "hit_at_3": round(sum(row["hit_at_3"] for row in rows) / total, 4),
        f"hit_at_{top_k}": round(sum(row[f"hit_at_{top_k}"] for row in rows) / total, 4),
        "mrr": round(sum(row["reciprocal_rank"] for row in rows) / total, 4),
        "misses": [row["id"] for row in rows if not row[f"hit_at_{top_k}"]],
    }
    return {"summary": summary, "cases": rows}
