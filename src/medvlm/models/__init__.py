"""模型后端注册表。

新增后端只需在这里加一个分支；对外只暴露 ``create_model``。
"""

from __future__ import annotations

from medvlm.config import ModelSettings
from medvlm.models.base import VisionLanguageModel
from medvlm.models.mock import MockVLM


def create_model(settings: ModelSettings) -> VisionLanguageModel:
    backend = settings.backend
    if backend == "mock":
        return MockVLM()
    if backend == "qwen2_5_vl":
        # 延迟导入：只有真正选了这个后端才需要 torch
        from medvlm.models.qwen import QwenVLModel

        return QwenVLModel(settings)
    raise ValueError(f"未知模型后端: {backend!r}")


__all__ = ["MockVLM", "VisionLanguageModel", "create_model"]
