from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from medvlm.agent.events import EventSource, EventStore, EventType
from medvlm.config import Settings, WorkflowSettings
from medvlm.review import create_review, load_review
from medvlm.review_store import ReviewStore
from medvlm.server.pilot import create_pilot_router


def _client(
    tmp_path: Path,
    *,
    allowed_roots: tuple[Path, ...] | None = None,
    session_id: str | None = None,
) -> tuple[TestClient, str, Path]:
    image = tmp_path / "case.png"
    Image.new("RGB", (32, 32), "gray").save(image)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    provenance = None
    if session_id is not None:
        store = EventStore(tmp_path / "agent_sessions")
        store.ensure_session(session_id)
        store.append(session_id, EventType.SESSION_STARTED, EventSource.SYSTEM, {"question": "q"})
        provenance = {"source": "agent_session", "session_id": session_id, "planner": "rule"}
    record = create_review(
        out_dir,
        report="AI draft report",
        image=str(image),
        prompt="describe",
        model="api-vlm:test",
        profile="cloud",
        provenance=provenance,
    )
    db_path = tmp_path / "reviews.sqlite"
    with ReviewStore(db_path) as store:
        store.register(record, out_dir=out_dir, group="abnormal", latency_ms=1200)
    settings = Settings(workflow=WorkflowSettings(review_db_path=db_path))
    app = FastAPI()
    app.include_router(
        create_pilot_router(
            settings,
            allowed_roots=(tmp_path,) if allowed_roots is None else allowed_roots,
        )
    )
    return TestClient(app), record["review_id"], out_dir


def test_pilot_queue_lists_awaiting(tmp_path: Path) -> None:
    client, review_id, _ = _client(tmp_path)
    response = client.get("/pilot")
    assert response.status_code == 200
    assert review_id in response.text
    assert "待复核" in response.text


def test_pilot_detail_and_image(tmp_path: Path) -> None:
    client, review_id, _ = _client(tmp_path)
    detail = client.get(f"/pilot/{review_id}")
    assert detail.status_code == 200
    assert "AI draft report" in detail.text
    image = client.get(f"/pilot/{review_id}/image")
    assert image.status_code == 200
    assert image.headers["content-type"].startswith("image/")


def test_pilot_approve_with_edited_report(tmp_path: Path) -> None:
    client, review_id, out_dir = _client(tmp_path)
    response = client.post(
        f"/pilot/{review_id}/review",
        data={
            "action": "approve",
            "reviewer": "student-1",
            "note": "checked",
            "edited_report": "doctor edited final",
        },
        follow_redirects=False,
    )
    assert response.status_code == 303
    record = load_review(out_dir)
    assert record["status"] == "approved"
    assert record["final_report"] == "doctor edited final"
    assert (out_dir / "report.md").read_text(encoding="utf-8").strip() == "doctor edited final"
    with ReviewStore(tmp_path / "reviews.sqlite") as store:
        assert store.get(review_id)["status"] == "approved"


def test_pilot_decision_is_written_to_the_agent_session(tmp_path: Path) -> None:
    session_id = "sess-pilot-audit"
    client, review_id, _ = _client(tmp_path, session_id=session_id)
    response = client.post(
        f"/pilot/{review_id}/review",
        data={"action": "reject", "reviewer": "student-2", "note": "no evidence"},
        follow_redirects=False,
    )
    assert response.status_code == 303

    store = EventStore(tmp_path / "agent_sessions")
    decisions = [
        event for event in store.list(session_id) if event.type == EventType.USER_DECISION
    ]
    assert decisions
    assert decisions[-1].payload["decision"] == "reject"
    assert decisions[-1].payload["reviewer"] == "student-2"
    assert decisions[-1].payload["source"] == "pilot"
    assert decisions[-1].source == EventSource.REVIEWER


def test_pilot_reject_keeps_no_final_report(tmp_path: Path) -> None:
    client, review_id, out_dir = _client(tmp_path)
    response = client.post(
        f"/pilot/{review_id}/review",
        data={"action": "reject", "reviewer": "student-2", "note": "not acceptable"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    record = load_review(out_dir)
    assert record["status"] == "rejected"
    assert not (out_dir / "report.md").exists()


def test_pilot_requires_reviewer(tmp_path: Path) -> None:
    client, review_id, _ = _client(tmp_path)
    response = client.post(
        f"/pilot/{review_id}/review",
        data={"action": "approve", "reviewer": "", "edited_report": ""},
    )
    assert response.status_code == 400
    assert "复核人不能为空" in response.text


def test_pilot_rejects_image_outside_roots(tmp_path: Path) -> None:
    allowed = tmp_path / "data"
    allowed.mkdir()
    client, review_id, _ = _client(tmp_path, allowed_roots=(allowed,))
    response = client.get(f"/pilot/{review_id}/image")
    assert response.status_code == 403


def test_pilot_rejects_second_review(tmp_path: Path) -> None:
    client, review_id, _ = _client(tmp_path)
    first = client.post(
        f"/pilot/{review_id}/review",
        data={"action": "approve", "reviewer": "student-1"},
        follow_redirects=False,
    )
    assert first.status_code == 303
    second = client.post(
        f"/pilot/{review_id}/review",
        data={"action": "reject", "reviewer": "student-2"},
    )
    assert second.status_code == 400
    assert "不能重复复核" in second.text


@pytest.mark.parametrize("status", ["approved", "rejected"])
def test_pilot_filters_by_status(tmp_path: Path, status: str) -> None:
    client, review_id, _ = _client(tmp_path)
    action = "approve" if status == "approved" else "reject"
    client.post(
        f"/pilot/{review_id}/review",
        data={"action": action, "reviewer": "student-1"},
        follow_redirects=False,
    )
    response = client.get(f"/pilot?status={status}")
    assert response.status_code == 200
    assert review_id in response.text


def test_pilot_detail_shows_draft_provenance(tmp_path: Path) -> None:
    image = tmp_path / "case.png"
    Image.new("RGB", (32, 32), "gray").save(image)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    record = create_review(
        out_dir,
        report="AI draft report",
        image=str(image),
        prompt="describe",
        model="mock",
        profile="local",
        provenance={
            "source": "agent_session",
            "session_id": "sess-abc123",
            "planner": "rule",
            "model": "mock",
            "version": "0.19.0",
            "steps": [
                {
                    "step": 1,
                    "action": "tool",
                    "tool": "imaging.quality",
                    "ok": True,
                    "summary": "质量检查：ok",
                },
                {"step": 2, "action": "finalize", "tool": None, "ok": True, "summary": "已生成报告"},
            ],
            "fact_keys": ["quality", "measure"],
            "trace_path": "trace.jsonl",
        },
    )
    db_path = tmp_path / "reviews.sqlite"
    with ReviewStore(db_path) as store:
        store.register(record, out_dir=out_dir, group="abnormal", latency_ms=900)
    settings = Settings(workflow=WorkflowSettings(review_db_path=db_path))
    app = FastAPI()
    app.include_router(create_pilot_router(settings, allowed_roots=(tmp_path,)))
    client = TestClient(app)

    detail = client.get(f"/pilot/{record['review_id']}")
    assert detail.status_code == 200
    assert "草稿来源" in detail.text
    assert "sess-abc123" in detail.text
    assert "imaging.quality" in detail.text
    assert "agent replay" in detail.text
    assert "quality、measure" in detail.text


def test_pilot_detail_says_when_provenance_is_missing(tmp_path: Path) -> None:
    client, review_id, _ = _client(tmp_path)
    detail = client.get(f"/pilot/{review_id}")
    assert detail.status_code == 200
    assert "没有来源字段" in detail.text
