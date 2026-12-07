"""登录与角色边界：医生看全部病例，患者只看自己的。"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from medvlm.auth import AuthStore
from medvlm.config import Settings
from medvlm.server.auth_api import create_auth_router
from medvlm.server.cases_api import create_case_router
from medvlm.server.pilot import create_pilot_api


def _app(tmp_path: Path) -> tuple[FastAPI, Settings]:
    settings = Settings()
    settings.workflow.review_db_path = str(tmp_path / "reviews.sqlite")
    settings.auth.enabled = True
    settings.auth.seed_demo = True
    app = FastAPI()
    app.state.settings = settings
    app.include_router(create_auth_router(settings))
    app.include_router(create_pilot_api(settings))
    app.include_router(create_case_router(settings))
    with AuthStore.from_settings(settings) as store:
        store.ensure_demo_users(settings)
    return app, settings


def _login(client: TestClient, username: str, password: str) -> dict[str, str]:
    response = client.post("/api/auth/login", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['token']}"}


def test_demo_accounts_can_log_in_and_are_identified(tmp_path: Path) -> None:
    app, _ = _app(tmp_path)
    client = TestClient(app)
    doctor = _login(client, "doctor", "doctor-demo")
    me = client.get("/api/auth/me", headers=doctor)
    assert me.status_code == 200
    assert me.json()["user"]["role"] == "doctor"
    patient = _login(client, "patient", "patient-demo")
    assert client.get("/api/auth/me", headers=patient).json()["user"]["role"] == "patient"


def test_wrong_password_and_missing_token_are_rejected(tmp_path: Path) -> None:
    app, _ = _app(tmp_path)
    client = TestClient(app)
    bad = client.post("/api/auth/login", json={"username": "doctor", "password": "nope"})
    assert bad.status_code == 401
    assert client.get("/api/cases").status_code == 401
    assert client.get("/api/reviews").status_code == 401


def test_patient_sees_only_their_own_cases(tmp_path: Path) -> None:
    app, _ = _app(tmp_path)
    client = TestClient(app)
    patient = _login(client, "patient", "patient-demo")
    doctor = _login(client, "doctor", "doctor-demo")

    created = client.post(
        "/clinic/patient/cases", data={"text": "咳嗽咳痰伴发热三天"}, headers=patient
    )
    assert created.status_code == 200, created.text
    case_id = created.json()["case"]["case_id"]

    mine = client.get("/clinic/patient/cases", headers=patient)
    assert [row["case_id"] for row in mine.json()["cases"]] == [case_id]

    # 患者不能翻别人的记录，也不能进医生端列表
    other = client.get(f"/clinic/patient/cases/{case_id}", headers=doctor)
    assert other.status_code == 200  # 医生可以看
    assert client.get("/api/cases", headers=patient).status_code == 403
    assert client.get(f"/api/cases/{case_id}", headers=patient).status_code == 403

    # 医生能列出并写诊断
    listed = client.get("/api/cases", headers=doctor).json()["cases"]
    assert [row["case_id"] for row in listed] == [case_id]
    assessed = client.post(
        f"/api/cases/{case_id}/assessment",
        json={"note": "结合症状考虑呼吸道感染", "impression": "肺炎待排"},
        headers=doctor,
    )
    assert assessed.status_code == 200
    assert assessed.json()["case"]["doctor"] == "doctor"


def test_doctor_registration_needs_an_invite_code(tmp_path: Path) -> None:
    app, _ = _app(tmp_path)
    client = TestClient(app)
    denied = client.post(
        "/api/auth/register",
        json={"username": "dr-wang", "password": "secret123", "role": "doctor"},
    )
    assert denied.status_code == 403
    allowed = client.post(
        "/api/auth/register",
        json={
            "username": "dr-wang",
            "password": "secret123",
            "role": "doctor",
            "invite_code": "MEDVLM-DOCTOR",
        },
    )
    assert allowed.status_code == 200
    assert allowed.json()["user"]["role"] == "doctor"
