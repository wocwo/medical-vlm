"""The public agent reply must be a strict JSON object, not a prose blob."""

from __future__ import annotations

import json
import math

import pytest

from medvlm.agent.contract import (
    CONTRACT_VERSION,
    AgentReply,
    error_reply,
    extract_citations,
    from_result,
    parse_agent_reply,
    refusal_reply,
)
from medvlm.agent.types import AgentResult, Fact


def _result(**overrides) -> AgentResult:
    defaults = dict(
        request_id="req-1",
        status="completed",
        report="ROI r2c1 平均 44 HU。",
        facts=[
            Fact(
                key="rag",
                kind="rag",
                summary="2 条证据",
                data={
                    "documents": [
                        {
                            "id": "kb-lung-pe",
                            "title": "肺栓塞 CTPA 征象",
                            "source": "影像学资料",
                            "version": "2018",
                            "page": 6,
                            "section": "1．CTPA",
                            "score": 0.501,
                            "excerpt": "直接征象为肺动脉内充盈缺损。",
                        },
                        {
                            "id": "kb-lung-pe",
                            "title": "肺栓塞 CTPA 征象",
                            "source": "影像学资料",
                            "version": "2018",
                            "page": 6,
                            "section": "1．CTPA",
                            "score": 0.2,
                            "excerpt": "重复页应去重。",
                        },
                    ]
                },
            )
        ],
        steps=[],
        model="mock",
        latency_ms=12.3456,
        trace_path=None,
        safe_mode=False,
        refusal_reason=None,
        verification={"passed": True},
        planner_fallback=0,
    )
    defaults.update(overrides)
    return AgentResult(**defaults)


def test_result_maps_to_contract_with_evidence_and_metadata() -> None:
    reply = from_result(_result(), session_id="sess-1", safety={"level": "B1", "flags": [], "blocked": False, "reasons": []})
    payload = reply.to_dict()

    assert payload["status"] == "completed"
    assert payload["answer"].startswith("ROI")
    assert payload["session_id"] == "sess-1"
    assert payload["contract_version"] == CONTRACT_VERSION
    assert payload["citations"] == [
        {
            "label": "K1",
            "id": "kb-lung-pe",
            "title": "肺栓塞 CTPA 征象",
            "source": "影像学资料",
            "version": "2018",
            "page": "6",
            "section": "1．CTPA",
            "score": 0.501,
            "excerpt": "直接征象为肺动脉内充盈缺损。",
        }
    ]
    assert parse_agent_reply(payload) is payload


def test_refusal_and_error_are_not_completed() -> None:
    refused = from_result(
        _result(status="refused", report="", refusal_reason="没有可引用的指南"),
        session_id="sess-2",
    )
    assert refused.status == "refused"
    assert refused.answer == "没有可引用的指南"
    assert refused.error is None

    error = from_result(_result(status="failed", report="", refusal_reason="planner exploded"), session_id="sess-3")
    assert error.status == "error"
    assert error.error == "planner exploded"

    assert refusal_reply("无依据", session_id="sess-4").status == "refused"
    assert error_reply("boom", session_id="sess-5").status == "error"


def test_contract_is_strict_json_and_sanitizes_non_finite() -> None:
    reply = AgentReply(
        status="completed",
        answer="ok",
        session_id="sess-6",
        verification={"score": 1.0, "nan": math.nan},
    )
    payload = reply.to_dict()
    assert payload["verification"]["nan"] is None
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    json.loads(reply.to_json())


@pytest.mark.parametrize(
    "payload",
    [
        {"answer": "缺少字段"},
        {"status": "weird", "answer": "x", "safety": {}, "citations": [], "facts": [], "verification": None, "session_id": "s", "contract_version": CONTRACT_VERSION},
        {"status": "completed", "answer": 1, "safety": {}, "citations": [], "facts": [], "verification": None, "session_id": "s", "contract_version": CONTRACT_VERSION},
        {"status": "completed", "answer": "x", "safety": {}, "citations": [], "facts": [], "verification": None, "session_id": "", "contract_version": CONTRACT_VERSION},
        {"status": "completed", "answer": "x", "safety": {}, "citations": [], "facts": [], "verification": None, "session_id": "s", "contract_version": "v0"},
    ],
)
def test_parse_rejects_malformed_replies(payload: dict) -> None:
    with pytest.raises(ValueError):
        parse_agent_reply(payload)


def test_extract_citations_ignores_non_rag_facts() -> None:
    facts = [
        Fact(key="quality", kind="quality", summary="ok", data={"ok": True}),
        Fact(key="rag", kind="rag", summary="ok", data={"documents": [{"id": "a", "page": 1}, {"id": "", "page": 2}]}),
    ]
    citations = extract_citations(facts)
    assert [item["id"] for item in citations] == ["a"]
    assert citations[0]["label"] == "K1"
