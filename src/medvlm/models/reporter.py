"""按部署形态选择前端模型。

``local`` 加载本地 VLM；``cloud`` 用 OpenAI 兼容的视觉接口，不加载本地权重
（配置里的 ``model.backend`` 只作为占位，``mock`` 也可以）；``hybrid`` 的
影像仍在本地，Reporter 仍是本地模型。
"""

from __future__ import annotations

from medvlm.config import Settings
from medvlm.models import create_model
from medvlm.models.base import VisionLanguageModel
from medvlm.models.mock import MockVLM


def create_reporter(settings: Settings) -> VisionLanguageModel:
    """返回真正读影像的那个模型。"""

    if settings.deployment.profile == "cloud":
        # 延迟导入：只有云端形态才需要 HTTP 客户端。
        from medvlm.adapters.router import resolve_models

        bundle = resolve_models(settings, MockVLM(name="cloud-placeholder"))
        return bundle.reporter
    return create_model(settings.model)


__all__ = ["create_reporter"]
