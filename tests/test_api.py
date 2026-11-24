from __future__ import annotations

import base64
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from medvlm.config import Settings
from medvlm.server.app import create_app, multipart_available

MULTIPART = multipart_available()
requires_multipart = pytest.mark.skipif(not MULTIPART, reason="环境未安装 python-multipart")


@contextmanager
def client_for(settings: Settings):
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def client(settings: Settings):
    with client_for(settings) as test_client:
        yield test_client


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def test_root_and_health(client: TestClient):
    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["service"] == "medvlm"

    health = client.get("/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["ready"] is True
    assert payload["model"] == "mock"
    assert payload["knowledge_base"]["documents"] >= 20


def test_diagnose_json(client: TestClient, jpeg_bytes: bytes):
    response = client.post(
        "/diagnose/json",
        json={
            "image_base64": _b64(jpeg_bytes),
            "prompt": "请分析这张 CT，有没有出血？",
            "use_rag": True,
            "temperature": 0.2,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    assert payload["diagnosis"]
    assert payload["references"]
    assert payload["request_id"]
    assert response.headers["X-Request-ID"] == payload["request_id"]


def test_diagnose_json_accepts_data_url(client: TestClient, jpeg_bytes: bytes):
    response = client.post(
        "/diagnose/json",
        json={"image_base64": f"data:image/jpeg;base64,{_b64(jpeg_bytes)}", "use_rag": False},
    )
    assert response.status_code == 200
    assert response.json()["rag_enabled"] is False


def test_diagnose_json_rejects_bad_base64(client: TestClient):
    response = client.post("/diagnose/json", json={"image_base64": "!!!not-base64!!!"})
    assert response.status_code in (400, 422)


def test_diagnose_json_rejects_non_image(client: TestClient):
    response = client.post("/diagnose/json", json={"image_base64": _b64(b"not an image")})
    assert response.status_code == 400


def test_diagnose_json_validates_max_tokens(client: TestClient, jpeg_bytes: bytes):
    response = client.post(
        "/diagnose/json",
        json={"image_base64": _b64(jpeg_bytes), "max_new_tokens": 99999},
    )
    assert response.status_code == 422


def test_json_upload_size_limit(settings: Settings, jpeg_bytes: bytes):
    settings.server.max_upload_mb = 0.0005  # 约 524 字节
    with client_for(settings) as client:
        response = client.post("/diagnose/json", json={"image_base64": _b64(jpeg_bytes)})
    assert response.status_code == 413


def test_api_key_protection(settings: Settings, jpeg_bytes: bytes):
    settings.server.api_key = "s3cret"
    with client_for(settings) as client:
        unauthorized = client.post("/diagnose/json", json={"image_base64": _b64(jpeg_bytes)})
        assert unauthorized.status_code == 401

        authorized = client.post(
            "/diagnose/json",
            json={"image_base64": _b64(jpeg_bytes)},
            headers={"X-API-Key": "s3cret"},
        )
        assert authorized.status_code == 200


def test_rag_query_endpoint(client: TestClient):
    response = client.post("/rag/query", json={"query": "脑出血 CT", "top_k": 3})
    assert response.status_code == 200
    results = response.json()["results"]
    assert results
    assert results[0]["title"]


def test_rag_query_validates_payload(client: TestClient):
    assert client.post("/rag/query", json={"query": ""}).status_code == 422
    assert client.post("/rag/query", json={"query": "x", "top_k": 99}).status_code == 422


def test_rag_query_when_disabled(settings: Settings):
    settings.rag.enabled = False
    with client_for(settings) as client:
        assert client.post("/rag/query", json={"query": "脑出血"}).status_code == 503


def test_not_ready_returns_503(settings: Settings, jpeg_bytes: bytes, monkeypatch):
    import medvlm.factory as factory

    def _boom(*args, **kwargs):
        raise RuntimeError("模型加载失败（测试注入）")

    # 不真的去 import torch：本机 torch 安装损坏，且测试应保持轻量
    monkeypatch.setattr(factory, "build_pipeline", _boom)
    with client_for(settings) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["ready"] is False

        diagnose = client.post("/diagnose/json", json={"image_base64": _b64(jpeg_bytes)})
        assert diagnose.status_code == 503


def test_openapi_schema_available(client: TestClient):
    schema = client.get("/openapi.json").json()
    assert "/diagnose/json" in schema["paths"]
    assert "研究原型" in schema["info"]["description"]


# ---------------------------------------------------------------- 表单上传链路
@requires_multipart
def test_diagnose_with_upload(client: TestClient, jpeg_bytes: bytes):
    response = client.post(
        "/diagnose",
        files={"image": ("study.jpg", jpeg_bytes, "image/jpeg")},
        data={"prompt": "请分析这张 CT", "use_rag": "true"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    assert payload["diagnosis"]
    assert payload["references"]


@requires_multipart
def test_diagnose_without_rag(client: TestClient, jpeg_bytes: bytes):
    response = client.post(
        "/diagnose",
        files={"image": ("study.jpg", jpeg_bytes, "image/jpeg")},
        data={"use_rag": "false"},
    )
    assert response.status_code == 200
    assert response.json()["rag_enabled"] is False
    assert response.json()["references"] == []


@requires_multipart
def test_diagnose_rejects_non_image(client: TestClient):
    response = client.post(
        "/diagnose",
        files={"image": ("note.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400


@requires_multipart
def test_diagnose_rejects_empty_upload(client: TestClient):
    response = client.post("/diagnose", files={"image": ("empty.jpg", b"", "image/jpeg")})
    assert response.status_code == 400


@requires_multipart
def test_form_upload_size_limit(settings: Settings, jpeg_bytes: bytes):
    settings.server.max_upload_mb = 0.0005
    with client_for(settings) as client:
        response = client.post(
            "/diagnose", files={"image": ("big.jpg", jpeg_bytes, "image/jpeg")}
        )
    assert response.status_code == 413


@requires_multipart
def test_unknown_dicom_preset_rejected(client: TestClient, jpeg_bytes: bytes):
    response = client.post(
        "/diagnose/dicom",
        files={"image": ("scan.dcm", jpeg_bytes, "application/dicom")},
        data={"preset": "not-a-preset"},
    )
    assert response.status_code == 400


@requires_multipart
def test_dicom_endpoint_without_pydicom(client: TestClient, jpeg_bytes: bytes):
    pytest.importorskip("pydicom", reason="环境未安装 pydicom，跳过 DICOM 链路测试")
    response = client.post(
        "/diagnose/dicom", files={"image": ("scan.dcm", jpeg_bytes, "application/dicom")}
    )
    assert response.status_code == 400


@pytest.mark.skipif(MULTIPART, reason="仅在缺少 python-multipart 时验证降级提示")
def test_upload_endpoint_degrades_gracefully(client: TestClient):
    response = client.post("/diagnose", files={"image": ("x.jpg", b"x", "image/jpeg")})
    assert response.status_code == 501
    assert "python-multipart" in response.json()["detail"]
