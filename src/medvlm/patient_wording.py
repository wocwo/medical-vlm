"""Turn the rule-based intake note into plainer language for the patient.

The rules in :mod:`medvlm.intake` decide *what* to say (severity, directions,
next steps, red flags). This module only decides *how* to say it: a text model
rewrites three fields into everyday Chinese without being allowed to add a
diagnosis, a dose or a new direction.

Failure is always soft: any parse error, banned phrase or model error returns
``None`` and the caller falls back to the rule wording.
"""

from __future__ import annotations

import json
import re
from typing import Any

from medvlm.config import Settings
from medvlm.intake import IntakeAnalysis
from medvlm.ports.models import TextModel

PATIENT_WORDING_PROMPT = """你在帮一位患者读懂自己的检查结果。

只有下面这些事实可以依据：

{fact_block}

请把它们改写成患者能看懂的说法，规则：

1. 不许新增任何疾病结论，不写“确诊”“就是”“肯定是”。
2. 不许提到药物、剂量、毫克、处方。
3. 不许改变严重程度和下一步建议，只把它们说得更容易懂。
4. 每句话不超过 40 个字，不要用术语缩写。
5. 只输出 JSON，不要解释：
{{"summary": "一句话总结", "directions": ["方向一", "方向二"], "next_steps": ["下一步一"]}}

directions 最多 {max_directions} 条，next_steps 最多 {max_steps} 条。"""

BANNED = ("确诊", "一定是", "肯定是", "就是", "mg", "毫克", "处方", "剂量", "吃药")
MAX_SUMMARY = 120
MAX_ITEM = 60


def create_texter(settings: Settings) -> TextModel | None:
    """Return the cloud text model, or ``None`` when only local weights exist."""

    if settings.deployment.profile not in ("cloud", "hybrid"):
        return None
    from medvlm.adapters.router import resolve_models
    from medvlm.models.mock import MockVLM

    bundle = resolve_models(settings, MockVLM(name="cloud-placeholder"))
    return bundle.planner


def _fact_block(analysis: IntakeAnalysis) -> str:
    lines = [f"严重程度：{analysis.severity}", f"规则总结：{analysis.summary}"]
    for impression in analysis.impressions:
        basis = "；".join(impression.basis)
        lines.append(f"可能方向：{impression.label}（可信度 {impression.confidence}，依据：{basis}）")
    if analysis.findings:
        lines.append("影像所见：" + "；".join(analysis.findings))
    if analysis.next_steps:
        lines.append("下一步：" + "；".join(analysis.next_steps))
    if analysis.red_flags:
        lines.append("需要立刻就医的信号：" + "；".join(analysis.red_flags))
    return "\n".join(f"- {line}" for line in lines)


def _clean(text: str) -> str:
    return re.sub(r"\s+", "", text.strip())


def _banned(text: str) -> bool:
    return any(word in text for word in BANNED)


def _parse(raw: str) -> dict[str, Any] | None:
    body = raw.strip()
    if body.startswith("```"):
        body = re.sub(r"^```[a-z]*\n?", "", body)
        body = re.sub(r"\n?```$", "", body)
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(body[start : end + 1])
    except json.JSONDecodeError:
        return None


def polish(analysis: IntakeAnalysis, texter: TextModel | None) -> dict[str, Any] | None:
    """Rewrite the note in plain language; never raises."""

    if texter is None:
        return None
    prompt = PATIENT_WORDING_PROMPT.format(
        fact_block=_fact_block(analysis),
        max_directions=min(3, max(1, len(analysis.impressions))),
        max_steps=min(3, max(1, len(analysis.next_steps))),
    )
    try:
        raw = texter.complete(prompt, max_new_tokens=512, temperature=0.2)
    except Exception:  # noqa: BLE001 - wording must never break triage
        return None
    parsed = _parse(raw)
    if not parsed:
        return None

    summary = str(parsed.get("summary") or "").strip()
    directions = [str(item).strip() for item in parsed.get("directions") or [] if str(item).strip()]
    steps = [str(item).strip() for item in parsed.get("next_steps") or [] if str(item).strip()]
    if not summary or _banned(summary) or len(summary) > MAX_SUMMARY:
        return None
    if any(_banned(item) or len(item) > MAX_ITEM for item in directions + steps):
        return None
    if len(directions) > min(3, max(1, len(analysis.impressions))) or len(steps) > 3:
        return None
    return {
        "summary": summary,
        "directions": directions,
        "next_steps": steps,
        "model": getattr(texter, "name", "api-text"),
    }


__all__ = ["create_texter", "polish"]
