"""
RAG增强的FastAPI推理服务
"""
import os
import io
import base64
from pathlib import Path
from typing import Optional, List, Dict
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from PIL import Image
import uvicorn
import logging

# 导入RAG模型
try:
    from rag_model import RAGMedicalVLM, load_rag_model
except ImportError:
    from inference.rag_model import RAGMedicalVLM, load_rag_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 全局模型实例
model: Optional[RAGMedicalVLM] = None


# 请求/响应模型
class DiagnosisRequest(BaseModel):
    prompt: str = Field(default="请描述这张医学图像并给出诊断分析")
    max_new_tokens: int = Field(default=512, ge=128, le=2048)
    temperature: float = Field(default=0.7, ge=0.1, le=2.0)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)
    use_rag: bool = Field(default=True)
    image_base64: Optional[str] = None


class DiagnosisResponse(BaseModel):
    success: bool
    diagnosis: str
    prompt_used: str
    rag_enabled: bool
    rag_info: Optional[Dict] = None
    error: Optional[str] = None


class RAGQueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)


class RAGQueryResponse(BaseModel):
    success: bool
    results: List[Dict]
    query: str


# Lifespan管理器
@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global model
    
    model_path = os.getenv("MODEL_PATH", "models/pretrained/Qwen/Qwen2.5-VL-7B-Instruct")
    adapter_path = os.getenv("ADAPTER_PATH", None)
    rag_enabled = os.getenv("RAG_ENABLED", "true").lower() == "true"
    rag_store_path = os.getenv("RAG_STORE_PATH", "rag/vector_store/medical_kb")
    load_in_4bit = os.getenv("LOAD_IN_4BIT", "false").lower() == "true"
    
    logger.info("=" * 60)
    logger.info("启动RAG增强医疗VLM服务")
    logger.info("=" * 60)
    logger.info(f"模型: {model_path}")
    logger.info(f"RAG: {'启用' if rag_enabled else '禁用'}")
    if rag_enabled:
        logger.info(f"知识库: {rag_store_path}")
    
    try:
        model = load_rag_model(
            model_path=model_path,
            adapter_path=adapter_path,
            rag_enabled=rag_enabled,
            rag_store_path=rag_store_path,
            load_in_4bit=load_in_4bit,
        )
        logger.info("模型加载完成!")
    except Exception as e:
        logger.error(f"模型加载失败: {e}")
        raise
    
    yield
    
    logger.info("关闭服务...")
    model = None


# 创建FastAPI应用
app = FastAPI(
    title="RAG Medical VLM API",
    description="RAG-enhanced Medical Image Diagnosis API",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """API根路径"""
    return {
        "service": "RAG Medical VLM API",
        "version": "2.0.0",
        "features": ["vision-language", "rag-enhancement", "medical-kb"],
        "endpoints": {
            "health": "/health",
            "diagnose": "/diagnose (POST, multipart)",
            "diagnose_json": "/diagnose/json (POST)",
            "rag_query": "/rag/query (POST)",
            "rag_status": "/rag/status (GET)",
        }
    }


@app.get("/health")
async def health():
    """健康检查"""
    global model
    
    if model is None:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "message": "Model not loaded"}
        )
    
    info = model.get_system_info()
    return {
        "status": "healthy",
        "model_loaded": True,
        "rag_enabled": info.get("rag_enabled", False),
        "knowledge_base": info.get("rag_status", {}),
    }


@app.post("/diagnose", response_model=DiagnosisResponse)
async def diagnose(
    image: UploadFile = File(...),
    prompt: str = Form("请描述这张医学图像并给出诊断分析。"),
    max_new_tokens: int = Form(512),
    temperature: float = Form(0.7),
    use_rag: bool = Form(True),
):
    """
    医学图像诊断接口 (multipart/form-data)
    
    - **image**: 医学图像文件
    - **prompt**: 诊断提示词
    - **use_rag**: 是否使用RAG增强
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # 读取图像
        contents = await image.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # 临时禁用RAG如果用户选择
        original_rag_state = model.rag_enabled
        if not use_rag:
            model.rag_enabled = False
        
        try:
            # 生成诊断
            result = model.diagnose_with_rag(
                image=img,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                return_rag_info=True,
            )
        finally:
            model.rag_enabled = original_rag_state
        
        return DiagnosisResponse(
            success=True,
            diagnosis=result["diagnosis"],
            prompt_used=result["prompt_used"],
            rag_enabled=result["rag_enabled"],
            rag_info=result.get("rag_info"),
        )
        
    except Exception as e:
        logger.error(f"Diagnosis failed: {e}")
        return DiagnosisResponse(
            success=False,
            diagnosis="",
            prompt_used=prompt,
            rag_enabled=use_rag,
            error=str(e),
        )


@app.post("/diagnose/json", response_model=DiagnosisResponse)
async def diagnose_json(request: DiagnosisRequest):
    """
    医学图像诊断接口 (JSON + Base64)
    
    适用于前端直接传输base64编码的图像
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not request.image_base64:
        raise HTTPException(status_code=400, detail="image_base64 is required")
    
    try:
        # 解码base64图像
        image_data = base64.b64decode(request.image_base64)
        img = Image.open(io.BytesIO(image_data)).convert("RGB")
        
        # 临时禁用RAG如果用户选择
        original_rag_state = model.rag_enabled
        if not request.use_rag:
            model.rag_enabled = False
        
        try:
            # 生成诊断
            result = model.diagnose_with_rag(
                image=img,
                prompt=request.prompt,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                return_rag_info=True,
            )
        finally:
            model.rag_enabled = original_rag_state
        
        return DiagnosisResponse(
            success=True,
            diagnosis=result["diagnosis"],
            prompt_used=result["prompt_used"],
            rag_enabled=result["rag_enabled"],
            rag_info=result.get("rag_info"),
        )
        
    except Exception as e:
        logger.error(f"Diagnosis failed: {e}")
        return DiagnosisResponse(
            success=False,
            diagnosis="",
            prompt_used=request.prompt,
            rag_enabled=request.use_rag,
            error=str(e),
        )


@app.post("/rag/query", response_model=RAGQueryResponse)
async def rag_query(request: RAGQueryRequest):
    """
    直接查询RAG知识库 (无需图像)
    
    可用于检索相关医学知识
    """
    if model is None or not model.rag_enabled or model.rag_engine is None:
        raise HTTPException(status_code=503, detail="RAG not available")
    
    try:
        results = model.rag_engine.retrieve(
            query=request.query,
            top_k=request.top_k,
        )
        
        return RAGQueryResponse(
            success=True,
            results=results,
            query=request.query,
        )
        
    except Exception as e:
        logger.error(f"RAG query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/rag/status")
async def rag_status():
    """获取RAG知识库状态"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    info = model.get_system_info()
    return {
        "rag_enabled": info.get("rag_enabled", False),
        "knowledge_base": info.get("rag_status", {}),
    }


@app.get("/models/info")
async def model_info():
    """获取模型信息"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return model.get_system_info()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Start RAG Medical VLM API")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--rag_enabled", action="store_true", default=True)
    parser.add_argument("--rag_store_path", type=str, default="rag/vector_store/medical_kb")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    
    args = parser.parse_args()
    
    # 设置环境变量
    os.environ["MODEL_PATH"] = args.model_path
    if args.adapter_path:
        os.environ["ADAPTER_PATH"] = args.adapter_path
    os.environ["RAG_ENABLED"] = str(args.rag_enabled).lower()
    os.environ["RAG_STORE_PATH"] = args.rag_store_path
    os.environ["LOAD_IN_4BIT"] = str(args.load_in_4bit).lower()
    
    print(f"Starting RAG Medical VLM API at http://{args.host}:{args.port}")
    
    uvicorn.run(
        "rag_api:app",
        host=args.host,
        port=args.port,
        reload=False,
    )
