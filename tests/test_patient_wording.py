"""Tests for the patient wording layer: softening language, never facts."""

from __future__ import annotations

from typing import Any

from medvlm.intake import Impression, IntakeAnalysis
from medvlm.patient_wording import polish


class FakeTexter:
    name = "fake-texter"

    def __init__(self, reply: str) -> None:
        self.reply = reply

    def complete(self, prompt: str, **_: Any) -> str:
        assert "规则总结" in prompt
        return self.reply


class BrokenTexter:
    name = "broken-texter"

    def complete(self, *_args: Any, **_kwargs: Any) -> str:
        raise RuntimeError("network down")


def _analysis() -> IntakeAnalysis:
    return IntakeAnalysis(
        severity="attention",
        summary="症状提示需要近期评估：咳嗽已持续 9 周。",
        impressions=(
            Impression(label="慢性咳嗽可能", confidence="中", basis=("咳嗽持续 9 周",)),
        ),
        findings=("未见局灶性高密度病变。",),
        technical=("r1c1：平均 30.0 HU",),
        next_steps=("建议两周内到呼吸科就诊。",),
        red_flags=(),
        quality={"ok": True, "action": "none"},
    )


GOOD = (
    '{"summary": "咳嗽超过两个月，值得让呼吸科医生看看。", '
    '"directions": ["可能是慢性咳嗽，需要医生判断原因。"], '
    '"next_steps": ["两周内挂呼吸科。"]}'
)


def test_polish_returns_plain_language() -> None:
    plain = polish(_analysis(), FakeTexter(GOOD))
    assert plain is not None
    assert plain["summary"].startswith("咳嗽超过两个月")
    assert plain["directions"] == ["可能是慢性咳嗽，需要医生判断原因。"]
    assert plain["model"] == "fake-texter"


def test_polish_rejects_a_diagnosis() -> None:
    bad = '{"summary": "确诊为慢性支气管炎。", "directions": [], "next_steps": []}'
    assert polish(_analysis(), FakeTexter(bad)) is None


def test_polish_rejects_drug_doses() -> None:
    bad = (
        '{"summary": "可以吃点药。", "directions": [], '
        '"next_steps": ["每天 10mg 就可以。"]}'
    )
    assert polish(_analysis(), FakeTexter(bad)) is None


def test_polish_survives_broken_json_and_errors() -> None:
    assert polish(_analysis(), FakeTexter("不是 JSON")) is None
    assert polish(_analysis(), BrokenTexter()) is None
    assert polish(_analysis(), None) is None


def test_polish_strips_code_fences() -> None:
    fenced = "```json\n" + GOOD + "\n```"
    plain = polish(_analysis(), FakeTexter(fenced))
    assert plain is not None
    assert plain["next_steps"] == ["两周内挂呼吸科。"]
