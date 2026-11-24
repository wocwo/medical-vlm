"""依赖组装：把配置变成一条可用的诊断流水线。

CLI、HTTP 服务、Gradio、离线评估都调用这里，保证“同一份配置 → 同一个行为”。
"""

from __future__ import annotations

import logging

from medvlm.config import Settings
from medvlm.models import VisionLanguageModel, create_model
from medvlm.pipeline import DiagnosisPipeline
from medvlm.rag.engine import RagEngine

logger = logging.getLogger(__name__)


def build_rag(settings: Settings) -> RagEngine | None:
    if not settings.rag.enabled:
        return None
    return RagEngine.open(settings.rag)


def build_pipeline(
    settings: Settings,
    *,
    model: VisionLanguageModel | None = None,
    rag: RagEngine | None = None,
    build_rag_if_enabled: bool = True,
) -> DiagnosisPipeline:
    """构造流水线。``rag=None`` 表示“按配置自动决定”。"""

    settings.validate()
    rag_engine: RagEngine | None = rag
    if rag_engine is None and build_rag_if_enabled:
        rag_engine = build_rag(settings)

    if model is None:
        logger.info("初始化模型后端: %s", settings.model.backend)
        model = create_model(settings.model)

    return DiagnosisPipeline(model=model, rag=rag_engine, settings=settings)
