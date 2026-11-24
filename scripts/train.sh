#!/bin/bash
# VLM医疗模型训练启动脚本

set -e

# 默认配置
CONFIG=${1:-"configs/qwen2.5_vl_7b_lora.yaml"}
GPU_IDS=${2:-"0"}

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  医疗VLM模型训练启动脚本${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# 检查配置文件
if [ ! -f "$CONFIG" ]; then
    echo -e "${RED}错误: 配置文件不存在: $CONFIG${NC}"
    echo "可用配置:"
    ls -1 configs/*.yaml 2>/dev/null || echo "  无配置文件"
    exit 1
fi

echo -e "${YELLOW}配置文件: $CONFIG${NC}"
echo -e "${YELLOW}使用GPU: $GPU_IDS${NC}"
echo ""

# 设置CUDA_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES=$GPU_IDS

# 检查GPU
if command -v nvidia-smi &> /dev/null; then
    echo -e "${GREEN}GPU信息:${NC}"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
    echo ""
fi

# 检查依赖
echo -e "${YELLOW}检查依赖...${NC}"
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')" || {
    echo -e "${RED}错误: PyTorch未安装${NC}"
    exit 1
}

# 检查llamafactory
if ! command -v llamafactory-cli &> /dev/null; then
    echo -e "${RED}错误: LLaMA Factory未安装${NC}"
    echo "安装命令: pip install llamafactory[torch,metrics]"
    exit 1
fi

echo -e "${GREEN}依赖检查通过!${NC}"
echo ""

# 创建输出目录
OUTPUT_DIR=$(grep "^output_dir:" $CONFIG | awk '{print $2}')
if [ -n "$OUTPUT_DIR" ]; then
    mkdir -p "$OUTPUT_DIR"
    echo -e "${YELLOW}输出目录: $OUTPUT_DIR${NC}"
fi

# 启动训练
echo -e "${GREEN}启动训练...${NC}"
echo "========================================"

llamafactory-cli train "$CONFIG"

# 检查训练结果
if [ $? -eq 0 ]; then
    echo ""
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}  训练完成!${NC}"
    echo -e "${GREEN}========================================${NC}"
    echo ""
    echo "模型保存在: $OUTPUT_DIR"
    echo ""
    echo "下一步操作:"
    echo "  1. 查看训练日志: tensorboard --logdir=$OUTPUT_DIR"
    echo "  2. 启动推理服务: python -m medvlm serve --backend qwen2_5_vl --model-path $OUTPUT_DIR --adapter-path $OUTPUT_DIR"
    echo "  3. 运行评估:     python -m medvlm evaluate --backend qwen2_5_vl --model-path $OUTPUT_DIR --dataset data/eval/sample_eval.jsonl"
else
    echo -e "${RED}训练失败，请检查错误信息${NC}"
    exit 1
fi
