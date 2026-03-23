#!/bin/bash
# RAG增强服务一键启动脚本

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}"
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║         RAG增强医疗VLM服务启动脚本                           ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# 默认配置
MODEL_PATH=${MODEL_PATH:-""}
ADAPTER_PATH=${ADAPTER_PATH:-""}
RAG_STORE_PATH=${RAG_STORE_PATH:-"rag/vector_store/medical_kb"}
USE_4BIT=${USE_4BIT:-"false"}
API_PORT=${API_PORT:-8081}
WEB_PORT=${WEB_PORT:-8080}
MODE=${MODE:-"both"}  # api / web / both

# 检查参数
if [ -z "$MODEL_PATH" ]; then
    echo -e "${RED}错误: 请设置 MODEL_PATH 环境变量${NC}"
    echo "示例: MODEL_PATH=models/merged/qwen2.5-vl-7b-medical $0"
    exit 1
fi

if [ ! -d "$MODEL_PATH" ]; then
    echo -e "${RED}错误: 模型路径不存在: $MODEL_PATH${NC}"
    exit 1
fi

echo -e "${YELLOW}配置信息:${NC}"
echo "  模型路径: $MODEL_PATH"
echo "  适配器路径: ${ADAPTER_PATH:-未使用}"
echo "  RAG存储: $RAG_STORE_PATH"
echo "  4bit量化: $USE_4BIT"
echo "  启动模式: $MODE"
echo ""

# 检查RAG知识库
if [ ! -d "$RAG_STORE_PATH" ] || [ -z "$(ls -A $RAG_STORE_PATH 2>/dev/null)" ]; then
    echo -e "${YELLOW}警告: RAG知识库为空，将使用默认知识库${NC}"
    echo "建议先运行: python scripts/build_knowledge_base.py --source default"
    echo ""
    read -p "是否继续? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# 构建启动命令
API_CMD="python inference/rag_api.py \\
    --model_path $MODEL_PATH \\
    --rag_store_path $RAG_STORE_PATH \\
    --port $API_PORT"

if [ -n "$ADAPTER_PATH" ]; then
    API_CMD="$API_CMD --adapter_path $ADAPTER_PATH"
fi

if [ "$USE_4BIT" = "true" ]; then
    API_CMD="$API_CMD --load_in_4bit"
fi

WEB_CMD="python inference/rag_gradio_app.py \\
    --model_path $MODEL_PATH \\
    --rag_store_path $RAG_STORE_PATH \\
    --port $WEB_PORT"

if [ -n "$ADAPTER_PATH" ]; then
    WEB_CMD="$WEB_CMD --adapter_path $ADAPTER_PATH"
fi

if [ "$USE_4BIT" = "true" ]; then
    WEB_CMD="$WEB_CMD --load_in_4bit"
fi

# 启动服务
echo -e "${GREEN}启动服务...${NC}"
echo ""

if [ "$MODE" = "api" ] || [ "$MODE" = "both" ]; then
    echo -e "${BLUE}启动API服务 (端口: $API_PORT)...${NC}"
    echo "访问: http://localhost:$API_PORT"
    echo "文档: http://localhost:$API_PORT/docs"
    
    if [ "$MODE" = "both" ]; then
        # 后台启动API
        eval "$API_CMD &"
        API_PID=$!
        echo "API进程PID: $API_PID"
        sleep 5
    else
        eval "$API_CMD"
        exit 0
    fi
fi

if [ "$MODE" = "web" ] || [ "$MODE" = "both" ]; then
    echo ""
    echo -e "${BLUE}启动Web界面 (端口: $WEB_PORT)...${NC}"
    echo "访问: http://localhost:$WEB_PORT"
    eval "$WEB_CMD"
fi

# 捕获Ctrl+C
trap 'echo -e "${RED}\n停止服务...${NC}"; kill $API_PID 2>/dev/null; exit 0' INT

# 等待
if [ "$MODE" = "both" ]; then
    wait
fi
