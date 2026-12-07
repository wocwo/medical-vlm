"""FastAPI 应用工厂。

相对原实现修复的问题：
* 生成任务放到线程池执行，不再阻塞事件循环（原 ``async def`` 里直接跑 GPU 推理）；
* 用**请求级** ``use_rag`` 参数，不再改共享对象的 ``rag_enabled``（并发串扰）；
* 上传大小 / 像素数有硬限制，错误映射为 4xx 而不是 200 + success=false；
* 可选 API Key、CORS 默认关闭、响应带 ``X-Request-ID``；
* 模型加载失败时服务仍是“未就绪”，``/health`` 返回 503 而不是直接崩掉进程；
* 提供不依赖 multipart 的 ``/diagnose/json`` 接口，方便前端与脚本调用。
"""

from __future__ import annotations

import base64
import binascii
import importlib.util
import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from medvlm import __version__
from medvlm.auth import AuthStore
from medvlm.config import Settings
from medvlm.dicom import DicomUnavailableError, bytes_to_image
from medvlm.imaging import ImageDecodeError, ImageTooLargeError, decode_image
from medvlm.observability import (
    configure_logging,
    current_request_id,
    new_request_id,
    reset_request_id,
    set_request_id,
)
from medvlm.pipeline import BusyError, DiagnosisPipeline, PipelineError
from medvlm.schemas import (
    DiagnosisJSONRequest,
    DiagnosisResponse,
    HealthResponse,
    RAGQueryRequest,
    RAGQueryResponse,
)
from medvlm.server.auth_api import create_auth_router
from medvlm.server.cases_api import create_case_router
from medvlm.server.clinic import create_clinic_router
from medvlm.server.pilot import create_pilot_api, create_pilot_router

logger = logging.getLogger(__name__)

DICOM_PRESETS = {
    "auto",
    "brain",
    "subdural",
    "stroke",
    "lung",
    "bone",
    "abdomen",
    "liver",
    "mediastinum",
}
MAX_NEW_TOKENS_LIMIT = 2048


def multipart_available() -> bool:
    """FastAPI 解析 multipart 表单需要 python-multipart。"""

    return (
        importlib.util.find_spec("multipart") is not None
        or importlib.util.find_spec("python_multipart") is not None
    )


def create_app(
    settings: Settings | None = None,
    pipeline: DiagnosisPipeline | None = None,
) -> FastAPI:
    settings = settings or Settings.load()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal pipeline
        if settings.auth.enabled and settings.auth.seed_demo:
            try:
                with AuthStore.from_settings(settings) as store:
                    store.ensure_demo_users(settings)
            except Exception as exc:  # 数据层不可用不应阻塞 /health
                logger.warning("演示账号初始化失败：%s", exc)
        if pipeline is None:
            try:
                from medvlm.factory import build_pipeline

                pipeline = await run_in_threadpool(build_pipeline, settings)
                logger.info("服务就绪: model=%s rag=%s", pipeline.model.name, bool(pipeline.rag))
            except Exception as exc:  # 启动失败不退出进程，便于 /health 暴露原因
                app.state.startup_error = str(exc)
                logger.exception("模型初始化失败，服务以未就绪状态运行: %s", exc)
        app.state.pipeline = pipeline
        yield
        app.state.pipeline = None

    app = FastAPI(
        title="MedVLM API",
        description=(
            "医学影像视觉语言模型的检索增强推理服务（研究原型）。"
            "**不是医疗器械**，不得用于临床诊断。"
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.startup_error = None
    # 复核台是独立于模型加载的本地页面，模型未就绪时也应能打开队列。
    app.include_router(create_auth_router(settings))
    app.include_router(create_pilot_router(settings))
    app.include_router(create_pilot_api(settings))
    app.include_router(create_case_router(settings))
    app.include_router(create_clinic_router(settings))

    spa_dir = Path(__file__).resolve().parents[3] / "web" / "dist"
    if spa_dir.is_dir():
        app.mount("/app", StaticFiles(directory=spa_dir, html=True), name="spa")

        @app.get("/app", include_in_schema=False)
        async def spa_root() -> RedirectResponse:
            return RedirectResponse("/app/", status_code=307)

    if settings.server.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.server.cors_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def request_context(request, call_next):
        request_id = request.headers.get("X-Request-ID") or new_request_id()
        token = set_request_id(request_id)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            reset_request_id(token)

    def get_pipeline() -> DiagnosisPipeline:
        current: DiagnosisPipeline | None = getattr(app.state, "pipeline", None)
        if current is None:
            detail = getattr(app.state, "startup_error", None) or "模型尚未加载"
            raise HTTPException(status_code=503, detail=f"服务未就绪: {detail}")
        return current

    def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
        expected = settings.server.api_key
        if not expected:
            return
        if not x_api_key or not secrets.compare_digest(x_api_key, expected):
            raise HTTPException(status_code=401, detail="缺少或错误的 X-API-Key")

    ready = Depends(get_pipeline)
    authorized = Depends(require_api_key)
    max_bytes = int(settings.server.max_upload_mb * 1024 * 1024)

    # ------------------------------------------------------------------ 基础
    @app.get("/")
    async def root() -> dict:
        return {
            "service": "medvlm",
            "version": __version__,
            "docs": "/docs",
            "endpoints": [
                "/health",
                "/diagnose",
                "/diagnose/json",
                "/diagnose/dicom",
                "/rag/query",
                "/models/info",
                "/pilot",
                "/clinic",
                "/clinic/route",
                "/clinic/imaging",
            ],
            "disclaimer": settings.safety.disclaimer,
        }

    @app.get("/health", response_model=None)
    async def health() -> Any:
        current: DiagnosisPipeline | None = getattr(app.state, "pipeline", None)
        if current is None:
            payload = HealthResponse(
                status="not_ready",
                ready=False,
                version=__version__,
                model=settings.model.backend,
                rag_enabled=settings.rag.enabled,
            )
            return JSONResponse(status_code=503, content=payload.model_dump())
        info = current.health()
        model_name = info["model"]
        if settings.deployment.profile in ("cloud", "hybrid") and settings.deployment.api_model:
            model_name = f"api-vlm:{settings.deployment.api_model}"
        return HealthResponse(
            status="ok",
            ready=True,
            version=__version__,
            model=model_name,
            rag_enabled=info["rag_enabled"],
            knowledge_base=info["knowledge_base"],
        )

    @app.get("/models/info")
    async def model_info(current: DiagnosisPipeline = ready) -> dict:
        return current.health()

    # ------------------------------------------------------------------ 诊断
    @app.post("/diagnose/json", response_model=DiagnosisResponse)
    async def diagnose_json(
        request: DiagnosisJSONRequest,
        current: DiagnosisPipeline = ready,
        _: Any = authorized,
    ) -> DiagnosisResponse:
        try:
            payload = base64.b64decode(request.image_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail="image_base64 不是合法的 base64") from exc
        image = await _decode_or_400(payload, settings, max_bytes)
        return await _run_diagnosis(
            current,
            image,
            prompt=request.prompt,
            use_rag=request.use_rag,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            modality=request.modality,
        )

    if multipart_available():

        @app.post("/diagnose", response_model=DiagnosisResponse)
        async def diagnose(
            image: Annotated[UploadFile, File(description="医学影像（JPEG/PNG/BMP/TIFF/WEBP）")],
            prompt: Annotated[str | None, Form()] = None,
            use_rag: Annotated[bool | None, Form()] = None,
            max_new_tokens: Annotated[int | None, Form()] = None,
            temperature: Annotated[float | None, Form()] = None,
            top_p: Annotated[float | None, Form()] = None,
            modality: Annotated[str | None, Form(description="已知检查模态，如 CT/MRI")] = None,
            current: DiagnosisPipeline = ready,
            _: Any = authorized,
        ) -> DiagnosisResponse:
            payload = await _read_upload(image, max_bytes)
            pil_image = await _decode_or_400(payload, settings, max_bytes)
            return await _run_diagnosis(
                current,
                pil_image,
                prompt=prompt,
                use_rag=use_rag,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                modality=modality,
            )

        @app.post("/diagnose/dicom", response_model=DiagnosisResponse)
        async def diagnose_dicom(
            image: Annotated[UploadFile, File(description="DICOM 文件（.dcm）")],
            prompt: Annotated[str | None, Form()] = None,
            use_rag: Annotated[bool | None, Form()] = None,
            preset: Annotated[str, Form(description="窗宽窗位预设，或 auto")] = "auto",
            current: DiagnosisPipeline = ready,
            _: Any = authorized,
        ) -> DiagnosisResponse:
            if preset not in DICOM_PRESETS:
                raise HTTPException(status_code=400, detail=f"未知窗宽预设: {preset}")
            payload = await _read_upload(image, max_bytes)
            return await _run_dicom(current, payload, preset, prompt, use_rag)

    else:

        @app.post("/diagnose")
        async def diagnose_unavailable() -> Any:
            raise HTTPException(
                status_code=501,
                detail=(
                    "表单上传需要 python-multipart；请执行 pip install python-multipart，"
                    "或改用 /diagnose/json（base64）接口"
                ),
            )

        @app.post("/diagnose/dicom")
        async def diagnose_dicom_unavailable() -> Any:
            raise HTTPException(status_code=501, detail="表单上传需要 python-multipart")

    # ------------------------------------------------------------------ 知识库
    @app.post("/rag/query", response_model=RAGQueryResponse)
    async def rag_query(
        request: RAGQueryRequest,
        current: DiagnosisPipeline = ready,
        _: Any = authorized,
    ) -> RAGQueryResponse:
        if current.rag is None:
            raise HTTPException(status_code=503, detail="RAG 未启用")
        results = await run_in_threadpool(current.rag_query, request.query, request.top_k)
        return RAGQueryResponse(success=True, query=request.query, results=results)

    return app


async def _read_upload(upload: UploadFile, max_bytes: int) -> bytes:
    # 多读 1 字节用于判断是否超限，避免把超大文件整个读进内存
    payload = await upload.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise HTTPException(status_code=413, detail=f"文件超过 {max_bytes // 1024} KB 上限")
    if not payload:
        raise HTTPException(status_code=400, detail="上传内容为空")
    return payload


async def _decode_or_400(payload: bytes, settings: Settings, max_bytes: int):
    if len(payload) > max_bytes:
        raise HTTPException(status_code=413, detail=f"图像超过 {max_bytes // 1024} KB 上限")
    try:
        return await run_in_threadpool(
            decode_image,
            payload,
            max_bytes=max_bytes,
            max_pixels=settings.model.max_image_pixels,
        )
    except ImageTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ImageDecodeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _run_dicom(
    pipeline: DiagnosisPipeline,
    payload: bytes,
    preset: str,
    prompt: str | None,
    use_rag: bool | None,
) -> DiagnosisResponse:
    try:
        converted = await run_in_threadpool(
            bytes_to_image, payload, preset=None if preset == "auto" else preset
        )
    except DicomUnavailableError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"DICOM 解析失败: {exc}") from exc

    logger.info("DICOM 去标识化移除字段: %d 个", len(converted.removed_tags))
    hint = " ".join(
        part for part in (converted.modality, converted.body_part) if part != "unknown"
    )
    return await _run_diagnosis(
        pipeline,
        converted.image,
        prompt=prompt,
        use_rag=use_rag,
        query_hint=hint or None,
    )


async def _run_diagnosis(
    pipeline: DiagnosisPipeline,
    image,
    *,
    prompt: str | None,
    use_rag: bool | None,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    query_hint: str | None = None,
    modality: str | None = None,
) -> DiagnosisResponse:
    if max_new_tokens is not None and not 1 <= max_new_tokens <= MAX_NEW_TOKENS_LIMIT:
        raise HTTPException(
            status_code=422, detail=f"max_new_tokens 必须在 1-{MAX_NEW_TOKENS_LIMIT}"
        )

    try:
        result = await run_in_threadpool(
            pipeline.diagnose,
            image,
            prompt,
            use_rag=use_rag,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            query_hint=query_hint,
            modality=modality,
        )
    except BusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except PipelineError as exc:
        logger.warning("诊断失败: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("诊断异常")
        raise HTTPException(status_code=500, detail="推理服务内部错误") from exc

    return DiagnosisResponse(
        request_id=current_request_id() or new_request_id(),
        success=True,
        diagnosis=result.diagnosis,
        references=result.references,
        prompt_used=result.prompt_used,
        risk_flags=result.risk_flags,
        disclaimer=result.disclaimer,
        model=result.model,
        rag_enabled=result.rag_enabled,
        latency_ms=result.latency_ms,
        safe_mode=result.safe_mode,
        refusal_reason=result.refusal_reason,
        verification=result.verification,
        facts=result.facts,
        repairs=result.repairs,
        repaired=result.repaired,
    )


# uvicorn medvlm.server.app:create_app --factory
app = create_app
