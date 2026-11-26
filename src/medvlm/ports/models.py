"""模型端口。

Planner 只应该看到文本事实，不应该看到原始影像；Reporter 才需要影像。
这两个协议把「谁来规划」和「谁来写报告」从具体模型实现里拆出来。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from PIL import Image


@runtime_checkable
class TextModel(Protocol):
    """纯文本补全端口。"""

    name: str

    def complete(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.9,
        do_sample: bool = False,
    ) -> str:  # pragma: no cover - protocol
        ...


@runtime_checkable
class VisionModel(Protocol):
    """视觉语言模型端口；Reporter 通过它读取影像。"""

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
