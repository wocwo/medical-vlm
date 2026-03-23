#!/bin/bash
# Medical VLM 项目一键设置脚本

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}"
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║         Medical VLM - 医疗多模态大模型项目设置               ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# 检查Python版本
echo -e "${YELLOW}检查Python版本...${NC}"
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python版本: $python_version"

# 检查CUDA
if command -v nvidia-smi &> /dev/null; then
    echo -e "${GREEN}CUDA可用${NC}"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo -e "${YELLOW}警告: 未检测到CUDA，将使用CPU运行${NC}"
fi

# 创建虚拟环境
echo ""
echo -e "${YELLOW}创建虚拟环境...${NC}"
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo -e "${GREEN}虚拟环境已创建${NC}"
else
    echo -e "${GREEN}虚拟环境已存在${NC}"
fi

# 激活虚拟环境
source venv/bin/activate

# 升级pip
echo ""
echo -e "${YELLOW}升级pip...${NC}"
pip install --upgrade pip

# 安装PyTorch (根据CUDA版本)
echo ""
echo -e "${YELLOW}安装PyTorch...${NC}"
if command -v nvidia-smi &> /dev/null; then
    cuda_version=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d'.' -f1-2)
    echo "检测到CUDA版本: $cuda_version"
    
    if [[ "$cuda_version" == "12.1" ]] || [[ "$cuda_version" == "12.2" ]]; then
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    elif [[ "$cuda_version" == "11.8" ]]; then
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
    else
        echo -e "${YELLOW}使用默认CUDA 12.1安装${NC}"
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    fi
else
    pip install torch torchvision
fi

# 安装依赖
echo ""
echo -e "${YELLOW}安装项目依赖...${NC}"
pip install -r requirements.txt

# 创建必要的目录
echo ""
echo -e "${YELLOW}创建项目目录...${NC}"
mkdir -p data/{raw,processed,cache}
mkdir -p models/{pretrained,merged}
mkdir -p outputs logs

echo -e "${GREEN}目录结构已创建${NC}"

# 设置脚本权限
echo ""
echo -e "${YELLOW}设置脚本权限...${NC}"
chmod +x scripts/*.sh
chmod +x setup.sh

# 检查安装
echo ""
echo -e "${YELLOW}验证安装...${NC}"
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
python -c "import transformers; print(f'Transformers版本: {transformers.__version__}')"

echo ""
echo -e "${GREEN}══════════════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}  设置完成!${NC}"
echo -e "${GREEN}══════════════════════════════════════════════════════════════${NC}"
echo ""
echo "激活虚拟环境:"
echo "  source venv/bin/activate"
echo ""
echo "下一步:"
echo "  1. 下载数据:   python scripts/download_data.py --subset 25M_demo"
echo "  2. 下载模型:   python scripts/download_model.py --model qwen2.5-vl-7b"
echo "  3. 开始训练:   bash scripts/train.sh configs/qwen2.5_vl_7b_lora.yaml"
echo ""
echo "查看帮助:"
echo "  python scripts/download_model.py --list"
echo ""
