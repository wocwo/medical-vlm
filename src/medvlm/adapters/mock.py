"""测试/演示用文本模型，不联网。"""

from __future__ import annotations

from collections.abc import Sequence

DEFAULT_DECISION = (
    '{"action":"tool","tool":"imaging.quality","arguments":{},"reason":"mock 先看质量"}'
)


class MockTextModel:
    name = "mock-text"

    def __init__(self, responses: Sequence[str | Exception] | None = None) -> None:
        self._responses = list(responses) if responses is not None else None
        self.prompts: list[str] = []

    def complete(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
        do_sample: bool = False,
    ) -> str:
        del max_new_tokens, temperature, top_p, do_sample
        self.prompts.append(prompt)
        if self._responses is None:
            return DEFAULT_DECISION
        if not self._responses:
            raise RuntimeError("MockTextModel 没有剩余响应")
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


__all__ = ["DEFAULT_DECISION", "MockTextModel"]
