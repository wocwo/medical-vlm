"""HTTP 层的数据契约（Pydantic v2）。

把请求/响应模型单独放一个模块，好处是：
- API 文档（OpenAPI）与内部数据结构解耦；
- 测试可以直接构造响应对象做断言，不必启动服务；
- 未来接 gRPC / 消息队列时可以复用同一批模型。
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class Reference(BaseModel):
    """一条被引用的知识库条目。"""

    id: str
    title: str
    source: str
    score: float = Field(ge=0.0, le=1.0)
    excerpt: str


class DiagnosisResponse(BaseModel):
    request_id: str
    success: bool
    diagnosis: str
    references: list[Reference] = Field(default_factory=list)
    prompt_used: str = ""
    risk_flags: list[str] = Field(default_factory=list)
    disclaimer: str
    model: str
    rag_enabled: bool
    latency_ms: float = 0.0
    error: str | None = None
    safe_mode: bool = False
    refusal_reason: str | None = None
    verification: dict | None = None
    facts: list[dict] = Field(default_factory=list)
    repairs: list[dict] = Field(default_factory=list)
    repaired: bool = False


class RAGQueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query 不能为空白")
        return value


class DiagnosisJSONRequest(BaseModel):
    """Base64 图像诊断请求（不依赖 multipart，前端/脚本更容易调用）。"""

    image_base64: str = Field(min_length=1, description="图像的 base64 编码（可含 data URL 前缀）")
    prompt: str | None = None
    use_rag: bool | None = None
    max_new_tokens: int | None = Field(default=None, ge=1, le=2048)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.01, le=1.0)
    modality: str | None = Field(default=None, description="已知检查模态，如 CT/MRI；用于题干一致性校验")

    @field_validator("image_base64")
    @classmethod
    def _strip_prefix(cls, value: str) -> str:
        value = value.strip()
        if value.startswith("data:") and "," in value:
            value = value.split(",", 1)[1]
        return value


class RAGQueryResponse(BaseModel):
    success: bool
    query: str
    results: list[Reference] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    ready: bool
    version: str
    model: str
    rag_enabled: bool
    knowledge_base: dict = Field(default_factory=dict)
