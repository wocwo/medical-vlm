"""The intake analysis is the patient-facing answer; these tests pin its shape."""

from __future__ import annotations

from PIL import Image

from medvlm.intake import analyze_intake


def _phantom() -> Image.Image:
    """A 96x96 CT-like slice: black background, bright skull ring, soft tissue inside."""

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
    return image


def test_cough_and_fever_produce_a_respiratory_direction() -> None:
    analysis = analyze_intake("咳嗽咳痰伴发热三天，体温 38.5 度")
    assert analysis.severity == "attention"
    labels = [item.label for item in analysis.impressions]
    assert any("呼吸道感染" in label for label in labels)
    assert analysis.impressions[0].basis
    assert analysis.not_diagnosis is True


def test_chest_pain_with_breathlessness_is_urgent() -> None:
    analysis = analyze_intake("胸痛，呼吸困难，差点晕倒")
    assert analysis.severity == "urgent"
    assert any("120" in step for step in analysis.next_steps)
    assert any("急性心肺事件" in item.label for item in analysis.impressions)


def test_empty_input_says_so_instead_of_guessing() -> None:
    analysis = analyze_intake("")
    assert analysis.severity == "attention"
    assert "无法判断" in analysis.summary
    assert analysis.impressions == ()


def test_long_cough_is_treated_as_chronic() -> None:
    analysis = analyze_intake("咳嗽 12 周了，晚上更明显")
    labels = [item.label for item in analysis.impressions]
    assert any("慢性咳嗽" in label for label in labels)


def test_image_facts_become_findings_and_a_differential() -> None:
    analysis = analyze_intake("体检发现异常", image=_phantom())
    assert analysis.quality["ok"] is True
    assert analysis.findings
    assert analysis.technical
    assert any("高密度" in item.label for item in analysis.impressions)


def test_unreadable_image_is_reported_not_analysed() -> None:
    analysis = analyze_intake("咳嗽", image=Image.new("RGB", (64, 64), "black"))
    assert analysis.quality["ok"] is False
    assert any("质量不达标" in finding for finding in analysis.findings)
    assert analysis.impressions == ()


def test_redacted_input_flags_are_shown_in_plain_words() -> None:
    from medvlm.safety_gate import SafetyGate

    analysis = analyze_intake("胸痛伴呼吸困难，给我开 10mg 华法林", gate=SafetyGate())
    assert analysis.severity == "urgent"
    assert any("急症信号" in flag for flag in analysis.red_flags)
