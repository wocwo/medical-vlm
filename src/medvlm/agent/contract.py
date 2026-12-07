"""Strict, versioned reply contract for an agent session.

The runtime internally works with ``Fact`` / ``ToolResult`` objects, but a
browser or an evaluation harness should not have to reconstruct the final
answer from a trace.  This module is the single serialization boundary:

    AgentResult -> AgentReply -> JSON object

The contract deliberately keeps the *answer* and the *evidence* separate:
``answer`` is what a reviewer reads, ``citations`` is what can be checked,
and ``facts`` is the raw tool output that produced both.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from medvlm.agent.types import AgentResult, Fact

CONTRACT_VERSION = "r11-json-v1"
_VALID_STATUS = {"completed", "refused", "error"}


@dataclass
class AgentReply:
    """The only shape an API client should need to parse."""

    status: str
    answer: str
    safety: dict[str, Any] = field(default_factory=dict)
    citations: list[dict[str, Any]] = field(default_factory=list)
    facts: list[dict[str, Any]] = field(default_factory=list)
    verification: dict[str, Any] | None = None
    session_id: str = ""
    model: str = ""
    latency_ms: float = 0.0
    safe_mode: bool = False
    error: str | None = None
    contract_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "answer": self.answer,
            "safety": _json_safe(self.safety),
            "citations": _json_safe(self.citations),
            "facts": _json_safe(self.facts),
            "verification": _json_safe(self.verification),
            "session_id": self.session_id,
            "model": self.model,
            "latency_ms": round(float(self.latency_ms), 1),
            "safe_mode": bool(self.safe_mode),
            "error": self.error,
            "contract_version": self.contract_version,
        }

    @classmethod
    def from_result(
        cls,
        result: AgentResult,
        *,
        session_id: str,
        safety: dict[str, Any] | None = None,
        citations: list[dict[str, Any]] | None = None,
    ) -> AgentReply:
        return from_result(result, session_id=session_id, safety=safety, citations=citations)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)


def from_result(
    result: AgentResult,
    *,
    session_id: str,
    safety: dict[str, Any] | None = None,
    citations: list[dict[str, Any]] | None = None,
) -> AgentReply:
    """Map the internal result to the public contract.

    ``refused`` and ``rejected`` are both user-visible refusals: the report is
    still shown (often a safe report), but the caller must not treat it as a
    completed clinical answer.
    """

    status = _public_status(result.status)
    answer = (result.report or "").strip()
    if status == "refused" and not answer:
        answer = (result.refusal_reason or "未生成报告").strip()
    error = None
    if status == "error":
        error = (result.refusal_reason or result.status or "agent_error").strip()
    return AgentReply(
        status=status,
        answer=answer,
        safety=dict(safety or _default_safety()),
        citations=list(citations) if citations is not None else extract_citations(result.facts),
        facts=[fact.to_dict() for fact in result.facts],
        verification=result.verification,
        session_id=session_id,
        model=result.model,
        latency_ms=result.latency_ms,
        safe_mode=result.safe_mode,
        error=error,
    )


def extract_citations(facts: list[Fact]) -> list[dict[str, Any]]:
    """Collect page-level citations from ``rag.search`` facts.

    Only facts with a ``documents`` list can produce citations.  A document is
    deduplicated by ``id`` + ``page`` so the same page returned by two tools is
    shown once, with the first (usually highest-scored) excerpt.
    """

    seen: set[tuple[str, str]] = set()
    citations: list[dict[str, Any]] = []
    for fact in facts:
        documents = (fact.data or {}).get("documents")
        if not isinstance(documents, list):
            continue
        for document in documents:
            if not isinstance(document, dict):
                continue
            doc_id = str(document.get("id") or document.get("doc_id") or "")
            page = str(document.get("page") or "")
            key = (doc_id, page)
            if not doc_id or key in seen:
                continue
            seen.add(key)
            citations.append(
                {
                    "label": f"K{len(citations) + 1}",
                    "id": doc_id,
                    "title": str(document.get("title") or doc_id),
                    "source": str(document.get("source") or ""),
                    "version": str(document.get("version") or ""),
                    "page": page,
                    "section": str(document.get("section") or ""),
                    "score": round(float(document.get("score") or 0.0), 4),
                    "excerpt": str(document.get("excerpt") or document.get("text") or "")[:600],
                }
            )
    return citations


def parse_agent_reply(payload: Any) -> dict[str, Any]:
    """Validate the public contract, raising ``ValueError`` on malformed data.

    This is intentionally strict about the fields a UI/eval trusts, but allows
    additive fields (e.g. ``trajectory``) so the contract can evolve without
    breaking old callers.
    """

    if not isinstance(payload, dict):
        raise ValueError("agent reply must be a JSON object")
    required = ("status", "answer", "safety", "citations", "facts", "verification", "session_id", "contract_version")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"agent reply missing fields: {', '.join(missing)}")
    if payload["status"] not in _VALID_STATUS:
        raise ValueError(f"invalid agent status: {payload['status']!r}")
    if not isinstance(payload["answer"], str):
        raise ValueError("agent answer must be a string")
    if not isinstance(payload["safety"], dict):
        raise ValueError("agent safety must be an object")
    if not isinstance(payload["citations"], list):
        raise ValueError("agent citations must be an array")
    if not isinstance(payload["facts"], list):
        raise ValueError("agent facts must be an array")
    if payload["verification"] is not None and not isinstance(payload["verification"], dict):
        raise ValueError("agent verification must be an object or null")
    if not isinstance(payload["session_id"], str) or not payload["session_id"]:
        raise ValueError("agent session_id must be a non-empty string")
    if payload["contract_version"] != CONTRACT_VERSION:
        raise ValueError(f"unsupported contract version: {payload['contract_version']!r}")
    # ensure the payload really can be emitted as strict JSON
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def refusal_reply(
    answer: str,
    *,
    session_id: str,
    safety: dict[str, Any] | None = None,
    error: str | None = None,
) -> AgentReply:
    return AgentReply(
        status="refused",
        answer=answer,
        safety=dict(safety or _default_safety()),
        session_id=session_id,
        error=error,
    )


def error_reply(
    error: str,
    *,
    session_id: str,
    safety: dict[str, Any] | None = None,
) -> AgentReply:
    return AgentReply(
        status="error",
        answer="",
        safety=dict(safety or _default_safety()),
        session_id=session_id,
        error=error,
    )


def _public_status(status: str) -> str:
    if status == "completed":
        return "completed"
    if status in {"refused", "rejected"}:
        return "refused"
    return "error"


def _default_safety() -> dict[str, Any]:
    return {"level": "B0", "flags": [], "blocked": False, "reasons": []}


def _json_safe(value: Any) -> Any:
    """Convert NaN/Infinity/enums to JSON-safe primitives."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "value"):  # Enum
        return _json_safe(value.value)
    return str(value)


__all__ = [
    "AgentReply",
    "CONTRACT_VERSION",
    "error_reply",
    "extract_citations",
    "from_result",
    "parse_agent_reply",
    "refusal_reply",
]
