from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from medvlm.config import Settings, WorkflowSettings
from medvlm.doctor_sim import (
    DoctorSimError,
    build_client,
    generate_review,
    load_simulated_review,
    parse_review_payload,
    summarize_reviews,
    write_simulated_review,
)
from medvlm.review import create_review
from medvlm.review_store import ReviewStore
from medvlm.server.pilot import create_pilot_router

_RECORD = {
    "review_id": "case-001",
    "status": "awaiting_review",
    "prompt": "左肺上叶结节，密度如何？",
    "report": "左肺上叶见磨玻璃结节，平均 CT 值约 -620 HU。",
    "facts": [
        {
            "key": "measure",
            "kind": "measurement",
            "summary": "ROI 均值 -620 HU",
            "data": {"roi": "left-upper", "mean_hu": -620},
        }
    ],
    "verification": {"passed": True, "checks": []},
    "safe_mode": False,
}


class FakeClient:
    name = "deepseek:test"

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[str] = []

    def complete(self, prompt: str, **kwargs: Any) -> str:
        self.calls.append(prompt)
        return self.responses.pop(0)


def _valid_payload(**overrides: Any) -> str:
    payload: dict[str, Any] = {
        "decision": "revise",
        "scores": {
            "accuracy": 3,
            "evidence": 4,
            "completeness": 3,
            "actionability": 4,
        },
        "short_comment": "结论方向可以，但磨玻璃结节的测量值需要与 ROI 对齐后再签字。",
        "main_issue": "CT 值与 ROI 来源没有在正文中对应清楚",
        "would_override": True,
        "confidence": 0.82,
    }
    payload.update(overrides)
    return json.dumps(payload, ensure_ascii=False)


def test_parse_review_payload_accepts_fenced_json() -> None:
    review = parse_review_payload(
        json.loads(_valid_payload()),
        review_id="case-001",
        model="deepseek:test",
    )
    assert review.synthetic is True
    assert review.decision == "revise"
    assert review.scores["evidence"] == 4
    assert review.would_override is True


def test_parse_review_payload_rejects_bad_decision() -> None:
    with pytest.raises(DoctorSimError, match="decision"):
        parse_review_payload(
            json.loads(_valid_payload(decision="ship-it")),
            review_id="case-001",
            model="deepseek:test",
        )


def test_generate_review_uses_repair_once() -> None:
    client = FakeClient(["不是 JSON", _valid_payload()])
    review = generate_review(_RECORD, client=client, review_id="case-001")
    assert review.decision == "revise"
    assert len(client.calls) == 2
    assert "上一次输出不合法" in client.calls[1]


def test_generate_review_prompt_has_boundary_notice() -> None:
    client = FakeClient([_valid_payload()])
    generate_review(_RECORD, client=client, review_id="case-001")
    prompt = client.calls[0]
    assert "研究用模拟评审" in prompt
    assert "不要假装看过原始影像" in prompt
    assert "左肺上叶" in prompt


def test_sidecar_always_marks_synthetic(tmp_path: Path) -> None:
    payload = {
        "review_id": "case-001",
        "decision": "approve",
        "scores": {key: 4 for key in ("accuracy", "evidence", "completeness", "actionability")},
        "short_comment": "记录完整，可进入签字流程。",
        "main_issue": "无明显问题",
        "would_override": False,
        "confidence": 0.9,
        "model": "deepseek:test",
        "synthetic": False,
    }
    path = write_simulated_review(tmp_path, payload)
    loaded = load_simulated_review(tmp_path)
    assert path.name == "simulated_review.json"
    assert loaded is not None
    assert loaded["synthetic"] is True
    assert "report" not in loaded


def test_summarize_ignores_non_synthetic() -> None:
    rows = [
        {
            "review_id": "a",
            "synthetic": True,
            "decision": "approve",
            "scores": {"accuracy": 5, "evidence": 4, "completeness": 4, "actionability": 5},
            "confidence": 0.9,
            "would_override": False,
        },
        {
            "review_id": "b",
            "synthetic": True,
            "decision": "reject",
            "scores": {"accuracy": 2, "evidence": 2, "completeness": 3, "actionability": 2},
            "confidence": 0.8,
            "would_override": True,
        },
        {
            "review_id": "real",
            "synthetic": False,
            "decision": "approve",
            "scores": {"accuracy": 5},
            "confidence": 1.0,
        },
    ]
    summary = summarize_reviews(rows)
    assert summary["total"] == 2
    assert summary["decisions"] == {"approve": 1, "revise": 0, "reject": 1}
    assert summary["mean_scores"]["accuracy"] == 3.5
    assert summary["would_override"] == 1
    assert summary["high_concern"] == ["b"]


def test_build_client_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEDVLM_TEST_DOCTOR_KEY", raising=False)
    with pytest.raises(DoctorSimError, match="MEDVLM_TEST_DOCTOR_KEY"):
        build_client(api_key_env="MEDVLM_TEST_DOCTOR_KEY")


def _client(tmp_path: Path) -> tuple[TestClient, str, Path]:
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
    app.include_router(
        create_pilot_router(settings, allowed_roots=(tmp_path,)),
    )
    return TestClient(app), record["review_id"], out_dir


def _sidecar() -> dict[str, Any]:
    return {
        "review_id": "case",
        "decision": "approve",
        "scores": {"accuracy": 4, "evidence": 4, "completeness": 4, "actionability": 4},
        "short_comment": "报告与 ROI 对得上，可以进入人工签字。",
        "main_issue": "无明显问题",
        "would_override": False,
        "confidence": 0.88,
        "model": "deepseek:test",
        "reviewer_role": "模拟放射科主治医师",
        "generated_at": "2026-12-06T00:00:00+00:00",
        "rubric_version": "doctor-sim-v1",
    }


def test_pilot_shows_button_without_sidecar(tmp_path: Path) -> None:
    client, review_id, _ = _client(tmp_path)
    response = client.get(f"/pilot/{review_id}")
    assert response.status_code == 200
    assert "生成模拟医生短评" in response.text
    assert "合成评审" in response.text


def test_pilot_shows_simulated_review(tmp_path: Path) -> None:
    client, review_id, out_dir = _client(tmp_path)
    write_simulated_review(out_dir, _sidecar())
    response = client.get(f"/pilot/{review_id}")
    assert response.status_code == 200
    assert "DeepSeek 模拟医生短评" in response.text
    assert "合成评审" in response.text
    assert "可进入签字" in response.text
    assert "报告与 ROI 对得上" in response.text
    assert "生成模拟医生短评" not in response.text


def test_simulate_route_writes_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, review_id, out_dir = _client(tmp_path)

    class Fake:
        name = "deepseek:test"

        def complete(self, prompt: str, **kwargs: Any) -> str:
            return _valid_payload()

    monkeypatch.setattr("medvlm.server.pilot.build_client", lambda: Fake())
    response = client.post(f"/pilot/{review_id}/simulate-review", follow_redirects=False)
    assert response.status_code == 303
    loaded = load_simulated_review(out_dir)
    assert loaded is not None
    assert loaded["review_id"] == review_id
    assert loaded["synthetic"] is True


def test_simulate_route_without_key_is_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, review_id, _ = _client(tmp_path)

    def _raise():
        raise DoctorSimError("未设置 DEEPSEEK_API_KEY")

    monkeypatch.setattr("medvlm.server.pilot.build_client", _raise)
    response = client.post(f"/pilot/{review_id}/simulate-review")
    assert response.status_code == 400
    assert "DEEPSEEK_API_KEY" in response.text
