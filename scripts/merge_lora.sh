#!/bin/bash
# LoRA权重合并脚本
# 将LoRA权重合并到基础模型中，便于部署

set -e

LORA_PATH=${1:-"outputs/qwen2.5-vl-7b-medical-lora"}
BASE_MODEL=${2:-"models/pretrained/Qwen/Qwen2.5-VL-7B-Instruct"}
OUTPUT_PATH=${3:-"models/merged/qwen2.5-vl-7b-medical-merged"}

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  LoRA权重合并脚本${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# 检查路径
if [ ! -d "$LORA_PATH" ]; then
    echo -e "${RED}错误: LoRA路径不存在: $LORA_PATH${NC}"
    exit 1
fi

if [ ! -d "$BASE_MODEL" ]; then
    echo -e "${RED}错误: 基础模型路径不存在: $BASE_MODEL${NC}"
    exit 1
fi

echo -e "${YELLOW}LoRA路径: $LORA_PATH${NC}"
echo -e "${YELLOW}基础模型: $BASE_MODEL${NC}"
echo -e "${YELLOW}输出路径: $OUTPUT_PATH${NC}"
echo ""

# 创建输出目录
mkdir -p "$OUTPUT_PATH"

# 执行合并
python -m llamafactory.cli export \
    --model_name_or_path "$BASE_MODEL" \
    --adapter_name_or_path "$LORA_PATH" \
    --template qwen2_vl \
    --finetuning_type lora \
    --export_dir "$OUTPUT_PATH" \
    --export_size 2 \
    --export_device cpu \
    --export_legacy_format false

if [ $? -eq 0 ]; then
    echo ""
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}  合并完成!${NC}"
    echo -e "${GREEN}========================================${NC}"
    echo ""
    echo "合并后的模型保存在: $OUTPUT_PATH"
    echo ""
    echo "模型大小:"
    du -sh "$OUTPUT_PATH"
else
    echo -e "${RED}合并失败${NC}"
    exit 1
fi
