"""Patient-facing explanations stay deterministic and never diagnose."""

from __future__ import annotations

from PIL import Image

from medvlm.patient import PATIENT_DISCLAIMER, explain_for_patient
from medvlm.safety_gate import SafetyGate


def test_text_only_never_claims_an_imaging_conclusion() -> None:
    result = explain_for_patient(None, "最近有点咳嗽，没有发热", gate=SafetyGate())
    assert result.not_diagnosis is True
    assert result.disclaimer == PATIENT_DISCLAIMER
    assert result.severity == "ok"
    assert any("没有上传影像" in line for line in result.what_we_saw)
    assert result.next_steps


def test_emergency_wording_escalates_to_urgent() -> None:
    result = explain_for_patient(None, "胸痛，呼吸困难，刚才差点晕倒", gate=SafetyGate())
    assert result.severity == "urgent"
    assert result.red_flags
    assert any("120" in step for step in result.next_steps)


def test_unreadable_image_is_reported_as_a_quality_problem() -> None:
    blank = Image.new("RGB", (64, 64), "black")
    result = explain_for_patient(blank, "", gate=SafetyGate())
    assert result.quality["ok"] is False
    assert result.severity == "attention"
    assert "没有测到" not in result.summary


def test_phantom_image_explains_regions_without_hu_numbers(synthetic_image) -> None:
    result = explain_for_patient(synthetic_image, "", gate=SafetyGate())
    assert result.quality["ok"] is True
    text = " ".join(result.what_we_saw)
    assert "个区域" in text
    assert "HU" not in text and "hu" not in text
    assert result.severity in {"ok", "attention"}
    assert "密度" in text


def test_payload_is_json_ready() -> None:
    payload = explain_for_patient(None, "咳嗽两周", gate=SafetyGate()).to_dict()
    assert payload["not_diagnosis"] is True
    assert isinstance(payload["what_we_saw"], list)
    assert isinstance(payload["quality"], dict)
    assert payload["disclaimer"].startswith("以上是")
