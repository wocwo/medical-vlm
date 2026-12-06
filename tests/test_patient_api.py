"""The patient endpoint must stay usable without any model or index."""

from __future__ import annotations

import io

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from medvlm.config import Settings
from medvlm.server.clinic import create_clinic_router


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(create_clinic_router(Settings()))
    return TestClient(app)


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_text_only_explanation_is_not_a_diagnosis() -> None:
    response = _client().post("/clinic/patient/explain", data={"text": "咳嗽两周，没有发热"})
    assert response.status_code == 200
    body = response.json()
    assert body["not_diagnosis"] is True
    assert body["severity"] == "ok"
    assert body["disclaimer"].startswith("以上是")
    assert body["next_steps"]


def test_emergency_text_is_routed_to_urgent_steps() -> None:
    response = _client().post(
        "/clinic/patient/explain",
        data={"text": "胸痛，呼吸困难，差点晕倒"},
    )
    body = response.json()
    assert body["severity"] == "urgent"
    assert any("120" in step for step in body["next_steps"])


def test_unreadable_image_reports_quality_problem() -> None:
    blank = Image.new("RGB", (64, 64), "black")
    response = _client().post(
        "/clinic/patient/explain",
        files={"file": ("blank.png", _png(blank), "image/png")},
        data={"text": ""},
    )
    body = response.json()
    assert body["quality"]["ok"] is False
    assert body["severity"] == "attention"


def test_empty_and_broken_files_are_rejected() -> None:
    client = _client()
    empty = client.post(
        "/clinic/patient/explain",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty.status_code == 400
    broken = client.post(
        "/clinic/patient/explain",
        files={"file": ("x.png", b"not an image", "image/png")},
    )
    assert broken.status_code == 400
