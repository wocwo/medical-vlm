"""Patient case round-trip: submit, look up by id, and the doctor's assessment."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from medvlm.config import Settings
from medvlm.server.cases_api import create_case_router


def _client(tmp_path: Path) -> TestClient:
    settings = Settings()
    settings.workflow.review_db_path = str(tmp_path / "reviews.sqlite")
    settings.auth.enabled = False
    app = FastAPI()
    app.state.settings = settings
    app.include_router(create_case_router(settings))
    return TestClient(app)


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _phantom() -> bytes:
    image = Image.new("L", (96, 96), 0)
    pixels = image.load()
    for x in range(96):
        for y in range(96):
            distance = ((x - 48) ** 2 + (y - 48) ** 2) ** 0.5
            if 38 <= distance <= 44:
                pixels[x, y] = 900
            elif distance < 38:
                pixels[x, y] = 35
                if (x - 70) ** 2 + (y - 40) ** 2 <= 144:
                    pixels[x, y] = 255
    return _png(image)


def test_patient_submission_returns_a_case_id_and_an_analysis(tmp_path: Path) -> None:
    client = _client(tmp_path)
    response = client.post("/clinic/patient/cases", data={"text": "咳嗽咳痰伴发热三天"})
    assert response.status_code == 200
    body = response.json()
    case = body["case"]
    assert case["case_id"].startswith("P-")
    assert case["status"] == "new"
    assert case["has_image"] is False
    assert body["analysis"]["severity"] == "attention"
    assert body["analysis"]["impressions"]
    assert body["disclaimer"]


def test_case_can_be_opened_by_id_and_listed_for_the_doctor(tmp_path: Path) -> None:
    client = _client(tmp_path)
    case_id = client.post("/clinic/patient/cases", data={"text": "胸痛伴呼吸困难"}).json()["case"]["case_id"]

    own = client.get(f"/clinic/patient/cases/{case_id}")
    assert own.status_code == 200
    assert own.json()["case"]["severity"] == "urgent"

    listing = client.get("/api/cases")
    assert listing.status_code == 200
    body = listing.json()
    assert [row["case_id"] for row in body["cases"]] == [case_id]
    assert body["stats"]["new"] == 1

    detail = client.get(f"/api/cases/{case_id}")
    assert detail.json()["analysis"]["severity"] == "urgent"


def test_image_case_stores_the_image_and_serves_it(tmp_path: Path) -> None:
    client = _client(tmp_path)
    body = client.post(
        "/clinic/patient/cases",
        files={"file": ("scan.png", _phantom(), "image/png")},
        data={"text": "体检发现异常"},
    ).json()
    case_id = body["case"]["case_id"]
    assert body["case"]["has_image"] is True
    assert body["analysis"]["technical"]

    image = client.get(f"/api/cases/{case_id}/image")
    assert image.status_code == 200
    assert image.content.startswith(b"\x89PNG")


def test_doctor_assessment_is_saved(tmp_path: Path) -> None:
    client = _client(tmp_path)
    case_id = client.post("/clinic/patient/cases", data={"text": "咳嗽两周"}).json()["case"]["case_id"]

    response = client.post(
        f"/api/cases/{case_id}/assessment",
        json={
            "doctor": "dr-li",
            "note": "右肺上叶可闻及湿啰音，建议胸片。",
            "impression": "考虑社区获得性肺炎可能，需影像确认。",
        },
    )
    assert response.status_code == 200
    case = response.json()["case"]
    assert case["status"] == "assessed"
    assert case["doctor"] == "dr-li"
    assert case["doctor_impression"].startswith("考虑社区获得性肺炎")
    assert case["assessed_at"]

    listed = client.get("/api/cases", params={"status": "assessed"}).json()
    assert [row["case_id"] for row in listed["cases"]] == [case_id]


def test_unknown_case_and_missing_fields_are_rejected(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert client.get("/api/cases/P-20000101-0000").status_code == 404
    assert client.get("/api/cases/P-20000101-0000/image").status_code == 404
    assert client.post("/clinic/patient/cases", data={"text": ""}).status_code == 400

    case_id = client.post("/clinic/patient/cases", data={"text": "头痛"}).json()["case"]["case_id"]
    assert client.get(f"/api/cases/{case_id}/image").status_code == 404
    assert client.post(f"/api/cases/{case_id}/assessment", json={"note": "x"}).status_code == 400
    assert client.get("/api/cases", params={"status": "nope"}).status_code == 400


def test_emergency_submission_is_marked_urgent_for_the_queue(tmp_path: Path) -> None:
    client = _client(tmp_path)
    body = client.post("/clinic/patient/cases", data={"text": "咯血，呼吸困难"}).json()
    assert body["analysis"]["severity"] == "urgent"
    assert body["case"]["severity"] == "urgent"
    listing = client.get("/api/cases").json()
    assert listing["cases"][0]["severity"] == "urgent"


def test_case_measurements_expose_quality_and_rois(tmp_path: Path) -> None:
    client = _client(tmp_path)
    case_id = client.post(
        "/clinic/patient/cases",
        files={"file": ("scan.png", _phantom(), "image/png")},
        data={"text": "体检发现异常"},
    ).json()["case"]["case_id"]

    response = client.get(f"/api/cases/{case_id}/measurements")
    assert response.status_code == 200
    body = response.json()
    assert body["quality"]["action"]
    assert len(body["rois"]) == 9
    hottest = max(body["rois"], key=lambda roi: roi["max_hu"])
    assert hottest["max_hu"] >= 55


def test_measurements_need_an_image(tmp_path: Path) -> None:
    client = _client(tmp_path)
    case_id = client.post("/clinic/patient/cases", data={"text": "咳嗽"}).json()["case"]["case_id"]
    assert client.get(f"/api/cases/{case_id}/measurements").status_code == 404
    assert client.post(f"/api/cases/{case_id}/draft").status_code == 404


def test_doctor_can_generate_a_traced_agent_draft(tmp_path: Path) -> None:
    client = _client(tmp_path)
    case_id = client.post(
        "/clinic/patient/cases",
        files={"file": ("scan.png", _phantom(), "image/png")},
        data={"text": "这张 CT 有异常吗"},
    ).json()["case"]["case_id"]

    response = client.post(f"/api/cases/{case_id}/draft")
    assert response.status_code == 200
    body = response.json()
    assert body["session_id"]
    assert body["status"] in {"completed", "refused"}
    assert body["trajectory"]["steps"]
    assert body["trajectory"]["ok"] is True

    opened = client.get(f"/api/cases/{case_id}").json()["case"]
    assert opened["agent_session_id"] == body["session_id"]
