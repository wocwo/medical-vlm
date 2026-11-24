"""视觉语言模型的最小抽象。

刻意只用 ``Protocol``，不搞基类继承：
* 接入新模型（Qwen / InternVL / vLLM / 远程 HTTP）只需实现 ``generate``；
* 测试里可以注入几行代码的假模型，不必加载 7B 权重。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from PIL import Image


@runtime_checkable
class VisionLanguageModel(Protocol):
    name: str

    def generate(
        self,
        image: Image.Image,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.3,
        top_p: float = 0.9,
        do_sample: bool = False,
    ) -> str:  # pragma: no cover - protocol
        ...
