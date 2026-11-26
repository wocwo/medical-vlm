"""根据 deployment profile 选择模型 adapter。

Domain 层只看到 ``TextModel`` / ``VisionModel``；这里负责把配置翻译成实例。
"""

from __future__ import annotations

from dataclasses import dataclass

from medvlm.adapters.openai_compat import (
    OpenAICompatTextModel,
    OpenAICompatVisionModel,
)
from medvlm.config import Settings
from medvlm.ports.models import TextModel, VisionModel
from medvlm.privacy import deidentify_text


@dataclass(frozen=True)
class ModelBundle:
    profile: str
    planner: TextModel | None
    reporter: VisionModel

    def describe(self) -> dict[str, str]:
        return {
            "profile": self.profile,
            "planner": getattr(self.planner, "name", "rule"),
            "reporter": getattr(self.reporter, "name", "unknown"),
        }


def resolve_models(settings: Settings, local_model: VisionModel) -> ModelBundle:
    """按 profile 返回 planner/reporter。

    ``local`` 不构造任何 API 客户端；``hybrid`` 只构造文本客户端；
    ``cloud`` 才会构造云端 Reporter。
    """

    deployment = settings.deployment
    profile = deployment.profile
    transform = deidentify_text if deployment.text_upload == "deidentified" else None

    if profile == "local":
        return ModelBundle(profile=profile, planner=None, reporter=local_model)

    planner = OpenAICompatTextModel(deployment, transform=transform)
    if profile == "hybrid":
        return ModelBundle(profile=profile, planner=planner, reporter=local_model)

    reporter = OpenAICompatVisionModel(deployment, transform=transform)
    return ModelBundle(profile=profile, planner=planner, reporter=reporter)


__all__ = ["ModelBundle", "resolve_models"]
