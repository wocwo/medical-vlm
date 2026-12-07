"""JSON API used by the React workbench under `/app`."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from medvlm.auth import AuthStore
from medvlm.config import Settings, WorkflowSettings
from medvlm.review import create_review, load_review
from medvlm.review_store import ReviewStore
from medvlm.server.auth_api import create_auth_router
from medvlm.server.pilot import create_pilot_api


def _api(
    tmp_path: Path,
    *,
    allowed_roots: tuple[Path, ...] | None = None,
    provenance: dict | None = None,
) -> tuple[TestClient, str, Path]:
    image = tmp_path / "case.png"
    Image.new("RGB", (32, 32), "gray").save(image)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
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
    settings.auth.enabled = False
    app = FastAPI()
    app.state.settings = settings
    app.include_router(
        create_pilot_api(
            settings,
            allowed_roots=(tmp_path,) if allowed_roots is None else allowed_roots,
        )
    )
    return TestClient(app), record["review_id"], out_dir


def test_list_returns_rows_and_stats(tmp_path: Path) -> None:
    client, review_id, _ = _api(tmp_path)
    response = client.get("/api/reviews")
    assert response.status_code == 200
    body = response.json()
    assert body["reviews"][0]["review_id"] == review_id
    assert "out_dir" not in body["reviews"][0]
    assert body["statuses"] == ["awaiting_review", "approved", "rejected"]
    assert body["stats"]["awaiting_review"] == 1


def test_list_rejects_unknown_status(tmp_path: Path) -> None:
    client, _, _ = _api(tmp_path)
    assert client.get("/api/reviews?status=nope").status_code == 400


def test_detail_carries_draft_provenance(tmp_path: Path) -> None:
    provenance = {
        "source": "agent_session",
        "session_id": "sess-api-1",
        "planner": "rule",
        "steps": [{"step": 0, "action": "tool", "tool": "imaging.quality", "ok": True}],
        "fact_keys": ["quality"],
    }
    client, review_id, _ = _api(tmp_path, provenance=provenance)
    response = client.get(f"/api/reviews/{review_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["record"]["report"] == "AI draft report"
    assert body["record"]["provenance"]["session_id"] == "sess-api-1"
    assert body["record"]["image_name"] == "case.png"
    assert body["simulated"] is None


def test_detail_and_image_404_for_unknown_review(tmp_path: Path) -> None:
    client, _, _ = _api(tmp_path)
    assert client.get("/api/reviews/missing").status_code == 404
    assert client.get("/api/reviews/missing/image").status_code == 404


def test_image_is_served_from_registered_record(tmp_path: Path) -> None:
    client, review_id, _ = _api(tmp_path)
    response = client.get(f"/api/reviews/{review_id}/image")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/")


def test_image_outside_allowed_roots_is_rejected(tmp_path: Path) -> None:
    client, review_id, _ = _api(tmp_path, allowed_roots=(tmp_path / "elsewhere",))
    assert client.get(f"/api/reviews/{review_id}/image").status_code == 403


def test_approve_writes_final_report(tmp_path: Path) -> None:
    client, review_id, out_dir = _api(tmp_path)
    response = client.post(
        f"/api/reviews/{review_id}/decision",
        json={"action": "approve", "reviewer": "student-1", "edited_report": "final text"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "approved"
    record = load_review(out_dir)
    assert record["final_report"] == "final text"
    assert (out_dir / "report.md").read_text(encoding="utf-8").strip() == "final text"


def test_reject_marks_record_and_records_reviewer(tmp_path: Path) -> None:
    client, review_id, out_dir = _api(tmp_path)
    response = client.post(
        f"/api/reviews/{review_id}/decision",
        json={"action": "reject", "reviewer": "student-2", "note": "not grounded"},
    )
    assert response.status_code == 200
    record = load_review(out_dir)
    assert record["status"] == "rejected"
    assert record["reviewer"] == "student-2"


def test_second_decision_conflicts(tmp_path: Path) -> None:
    client, review_id, _ = _api(tmp_path)
    payload = {"action": "approve", "reviewer": "student-1"}
    assert client.post(f"/api/reviews/{review_id}/decision", json=payload).status_code == 200
    again = client.post(f"/api/reviews/{review_id}/decision", json=payload)
    assert again.status_code == 409


def test_decision_requires_reviewer_and_known_action(tmp_path: Path) -> None:
    client, review_id, _ = _api(tmp_path)
    url = f"/api/reviews/{review_id}/decision"
    assert client.post(url, json={"action": "approve", "reviewer": " "}).status_code == 400
    assert client.post(url, json={"action": "sideways", "reviewer": "a"}).status_code == 400

def _login_client(tmp_path: Path) -> tuple[TestClient, str]:
    image = tmp_path / "case.png"
    Image.new("RGB", (32, 32), "gray").save(image)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    record = create_review(
        out_dir,
        report="AI draft report",
        image=str(image),
        prompt="describe",
        model="api-vlm:test",
        profile="cloud",
    )
    db_path = tmp_path / "reviews.sqlite"
    with ReviewStore(db_path) as store:
        store.register(record, out_dir=out_dir, group="abnormal", latency_ms=1200)
    settings = Settings(workflow=WorkflowSettings(review_db_path=db_path))
    app = FastAPI()
    app.state.settings = settings
    app.include_router(create_auth_router(settings))
    app.include_router(create_pilot_api(settings, allowed_roots=(tmp_path,)))
    AuthStore.from_settings(settings).ensure_demo_users(settings)
    return TestClient(app), str(record["review_id"])


def _login(client: TestClient, username: str, password: str) -> dict[str, str]:
    response = client.post("/api/auth/login", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['token']}"}


def test_decision_uses_login_identity_when_reviewer_is_blank(tmp_path: Path) -> None:
    client, review_id = _login_client(tmp_path)
    headers = _login(client, "doctor", "doctor-demo")
    response = client.post(
        f"/api/reviews/{review_id}/decision",
        json={"action": "approve", "reviewer": "", "note": "看过了"},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    row = client.get("/api/reviews?status=approved", headers=headers).json()["reviews"][0]
    assert row["reviewer"] == "doctor"


def test_mine_filter_only_returns_my_decisions(tmp_path: Path) -> None:
    client, review_id = _login_client(tmp_path)
    doctor = _login(client, "doctor", "doctor-demo")
    client.post(
        f"/api/reviews/{review_id}/decision",
        json={"action": "reject", "note": "证据不足"},
        headers=doctor,
    )
    mine = client.get("/api/reviews?mine=1", headers=doctor).json()
    assert [row["review_id"] for row in mine["reviews"]] == [review_id]

    other = AuthStore.from_settings(client.app.state.settings).create_user(
        "dr-li", "li-demo-1", role="doctor", display_name="李医生"
    )
    assert other.username == "dr-li"
    other_headers = _login(client, "dr-li", "li-demo-1")
    assert client.get("/api/reviews?mine=1", headers=other_headers).json()["reviews"] == []
