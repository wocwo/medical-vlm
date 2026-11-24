"""诊断流水线：检索 → 提示词 → 生成 → 安全后处理。

它是整个项目的“业务核心”，与 HTTP / Gradio / CLI 解耦，
所以三种入口、测试和离线评估用的都是同一条路径。
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

from PIL import Image

from medvlm.config import Settings
from medvlm.models.base import VisionLanguageModel
from medvlm.rag.engine import RagEngine
from medvlm.rag.store import Hit
from medvlm.safety import (
    append_disclaimer,
    build_safety_footer,
    detect_risk_flags,
    merge_flags,
    normalize_output,
)
from medvlm.schemas import Reference

logger = logging.getLogger(__name__)

DEFAULT_PROMPT = "请分析这张医学影像，给出影像所见、鉴别诊断与建议。"
MAX_NEW_TOKENS_LIMIT = 2048
MAX_TEMPERATURE = 2.0


class PipelineError(RuntimeError):
    """流水线内的可预期错误。"""


class BusyError(PipelineError):
    """并发已满，排队超时。"""


@dataclass
class DiagnosisResult:
    diagnosis: str
    prompt_used: str
    references: list[Reference] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)
    rag_enabled: bool = False
    model: str = "unknown"
    latency_ms: float = 0.0
    disclaimer: str = ""

    def to_markdown(self) -> str:
        """给 CLI / Gradio 用的完整文本（含免责声明）。"""

        body = self.diagnosis
        # 模型（如 mock 后端）可能已经在正文里列了参考资料，避免重复追加
        if self.references and "参考资料" not in body:
            body += "\n\n### 参考资料\n" + "\n".join(
                f"- [{index}] {ref.title}（{ref.source}，相似度 {ref.score:.2f}）"
                for index, ref in enumerate(self.references, start=1)
            )
        if self.disclaimer:
            body += f"\n\n---\n**免责声明**：{self.disclaimer}"
        return body


class DiagnosisPipeline:
    def __init__(
        self,
        model: VisionLanguageModel,
        rag: RagEngine | None,
        settings: Settings,
        *,
        gate: threading.BoundedSemaphore | None = None,
    ) -> None:
        self.model = model
        self.rag = rag
        self.settings = settings
        self._gate = gate or threading.BoundedSemaphore(max(1, settings.server.concurrency))

    # ------------------------------------------------------------------ 主流程
    def diagnose(
        self,
        image: Image.Image,
        prompt: str | None = None,
        *,
        use_rag: bool | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        query_hint: str | None = None,
    ) -> DiagnosisResult:
        started = time.perf_counter()
        question = (prompt or DEFAULT_PROMPT).strip() or DEFAULT_PROMPT
        rag_enabled = self.settings.rag.enabled if use_rag is None else bool(use_rag)
        rag_enabled = rag_enabled and self.rag is not None

        max_new_tokens = int(
            _clamp(
                max_new_tokens
                if max_new_tokens is not None
                else self.settings.model.max_new_tokens,
                1,
                MAX_NEW_TOKENS_LIMIT,
            )
        )
        temperature = _clamp(
            temperature if temperature is not None else self.settings.model.temperature,
            0.0,
            MAX_TEMPERATURE,
        )
        top_p = _clamp(
            top_p if top_p is not None else self.settings.model.top_p,
            0.01,
            1.0,
        )

        used_hits: list[Hit] = []
        prompt_used = question
        if rag_enabled and self.rag is not None:
            hits = self.rag.retrieve(question, query_hint=query_hint)
            used_hits, context = self.rag.select_context(hits)
            prompt_used = self.rag.build_prompt(question, used_hits, context)
            logger.info("RAG 命中 %d 条（候选 %d 条）", len(used_hits), len(hits))

        if not self._gate.acquire(timeout=self.settings.server.request_timeout_s):
            raise BusyError("服务繁忙：并发请求已满，请稍后重试")
        try:
            raw = self.model.generate(
                image,
                prompt_used,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=self.settings.model.do_sample,
            )
        finally:
            self._gate.release()

        diagnosis = normalize_output(raw)
        if not diagnosis:
            raise PipelineError("模型返回空结果")

        flags = merge_flags(
            detect_risk_flags(diagnosis, self.settings.safety.red_flag_terms),
            detect_risk_flags(question, self.settings.safety.red_flag_terms),
        )
        footer = build_safety_footer(self.settings.safety, flags)
        if footer:
            diagnosis = f"{diagnosis}\n\n{footer}"

        latency_ms = (time.perf_counter() - started) * 1000.0
        return DiagnosisResult(
            diagnosis=diagnosis,
            prompt_used=prompt_used,
            references=[_to_reference(hit, excerpt_chars=240) for hit in used_hits],
            risk_flags=flags,
            rag_enabled=rag_enabled,
            model=self.model.name,
            latency_ms=round(latency_ms, 1),
            disclaimer=self.settings.safety.disclaimer,
        )

    # ------------------------------------------------------------------ 知识库
    def rag_query(self, query: str, top_k: int = 5) -> list[Reference]:
        if self.rag is None:
            return []
        hits = self.rag.retrieve(query, top_k=top_k, min_score=self.settings.rag.min_score)
        return [_to_reference(hit, excerpt_chars=400) for hit in hits]

    # ------------------------------------------------------------------ 状态
    def health(self) -> dict:
        return {
            "ready": True,
            "model": self.model.name,
            "rag_enabled": self.rag is not None,
            "knowledge_base": self.rag.stats() if self.rag else {},
        }

    def render(self, text: str) -> str:
        """给 CLI 输出补免责声明。"""

        return append_disclaimer(text, self.settings.safety)


def _to_reference(hit: Hit, *, excerpt_chars: int) -> Reference:
    document = hit.document
    excerpt = " ".join(document.text.split())
    if len(excerpt) > excerpt_chars:
        excerpt = excerpt[: excerpt_chars - 1].rstrip() + "…"
    return Reference(
        id=document.id,
        title=document.title,
        source=document.source,
        score=round(min(1.0, max(0.0, hit.score)), 4),
        excerpt=excerpt,
    )


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
