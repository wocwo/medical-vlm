"""
FastAPI推理服务
提供HTTP API接口用于医学图像诊断
"""
import os
import io
import base64
from pathlib import Path
from typing import Optional, Union
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
import uvicorn
import logging

# 导入模型加载器
try:
    from model_loader import MedicalVLM, load_model
except ImportError:
    from inference.model_loader import MedicalVLM, load_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 全局模型实例
model: Optional[MedicalVLM] = None

# 请求/响应模型
class DiagnosisRequest(BaseModel):
    prompt: str = "Please describe this medical image and provide diagnostic analysis."
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    image_base64: Optional[str] = None  # 可选: base64编码的图像


class DiagnosisResponse(BaseModel):
    success: bool
    diagnosis: str
    prompt: str
    model: str
    error: Optional[str] = None


# Lifespan管理器 (FastAPI >= 0.93)
@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时加载模型
    global model
    model_path = os.getenv("MODEL_PATH", "models/pretrained/Qwen/Qwen2.5-VL-7B-Instruct")
    adapter_path = os.getenv("ADAPTER_PATH", None)
    load_in_4bit = os.getenv("LOAD_IN_4BIT", "false").lower() == "true"
    
    logger.info(f"Loading model from: {model_path}")
    if adapter_path:
        logger.info(f"Using LoRA adapter: {adapter_path}")
    
    try:
        model = load_model(
            model_path=model_path,
            adapter_path=adapter_path,
            load_in_4bit=load_in_4bit,
        )
        logger.info("Model loaded successfully!")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise
    
    yield
    
    # 关闭时清理
    logger.info("Shutting down...")
    model = None


# 创建FastAPI应用
app = FastAPI(
    title="Medical VLM API",
    description="Medical Image Diagnosis API based on Vision Language Models",
    version="1.0.0",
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
        "service": "Medical VLM API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "diagnose": "/diagnose (POST)",
            "diagnose_base64": "/diagnose/base64 (POST)",
        }
    }


@app.get("/health")
async def health():
    """健康检查"""
    return {
        "status": "healthy" if model is not None else "model_not_loaded",
        "model_loaded": model is not None,
    }


@app.post("/diagnose", response_model=DiagnosisResponse)
async def diagnose(
    image: UploadFile = File(...),
    prompt: str = Form("Please describe this medical image and provide diagnostic analysis."),
    max_new_tokens: int = Form(512),
    temperature: float = Form(0.7),
):
    """
    医学图像诊断接口
    
    Args:
        image: 上传的医学图像文件 (支持jpg, png, dicom等)
        prompt: 提示词
        max_new_tokens: 最大生成token数
        temperature: 温度参数
    
    Returns:
        诊断结果
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # 读取图像
        contents = await image.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # 生成诊断
        result = model.generate(
            image=img,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        
        return DiagnosisResponse(
            success=True,
            diagnosis=result,
            prompt=prompt,
            model=os.getenv("MODEL_PATH", "unknown"),
        )
        
    except Exception as e:
        logger.error(f"Diagnosis failed: {e}")
        return DiagnosisResponse(
            success=False,
            diagnosis="",
            prompt=prompt,
            model=os.getenv("MODEL_PATH", "unknown"),
            error=str(e),
        )


@app.post("/diagnose/base64", response_model=DiagnosisResponse)
async def diagnose_base64(request: DiagnosisRequest):
    """
    Base64图像诊断接口
    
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
        
        # 生成诊断
        result = model.generate(
            image=img,
            prompt=request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )
        
        return DiagnosisResponse(
            success=True,
            diagnosis=result,
            prompt=request.prompt,
            model=os.getenv("MODEL_PATH", "unknown"),
        )
        
    except Exception as e:
        logger.error(f"Diagnosis failed: {e}")
        return DiagnosisResponse(
            success=False,
            diagnosis="",
            prompt=request.prompt,
            model=os.getenv("MODEL_PATH", "unknown"),
            error=str(e),
        )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Start Medical VLM API server")
    parser.add_argument("--model_path", type=str, default=os.getenv("MODEL_PATH", "models/pretrained/Qwen/Qwen2.5-VL-7B-Instruct"))
    parser.add_argument("--adapter_path", type=str, default=os.getenv("ADAPTER_PATH", None))
    parser.add_argument("--load_in_4bit", action="store_true", help="Use 4-bit quantization")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--workers", type=int, default=1)
    
    args = parser.parse_args()
    
    # 设置环境变量
    os.environ["MODEL_PATH"] = args.model_path
    if args.adapter_path:
        os.environ["ADAPTER_PATH"] = args.adapter_path
    os.environ["LOAD_IN_4BIT"] = str(args.load_in_4bit).lower()
    
    print(f"Starting server at http://{args.host}:{args.port}")
    print(f"Model: {args.model_path}")
    
    uvicorn.run(
        "api:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        reload=False,
    )
