# 🚀 快速开始指南

本指南帮助你在15分钟内启动并运行Medical VLM项目。

## 环境要求

- **OS**: Linux (Ubuntu 20.04+) / macOS / Windows (WSL2)
- **Python**: 3.10+
- **GPU**: NVIDIA GPU with CUDA 11.8+ (推荐RTX 4080或更高)
- **显存**: 最低8GB (QLoRA) / 推荐16GB (LoRA)

## 5分钟极速开始 (标准版)

### 1. 一键设置

```bash
cd medical_vlm
bash setup.sh
source venv/bin/activate
```

### 2. 下载数据 (演示版)

```bash
# 下载16万条演示数据
python scripts/download_data.py \
    --subset 25M_demo \
    --output_dir data/processed \
    --max_samples 1000  # 先下载1000条用于测试
```

### 3. 下载模型

```bash
# 查看可用模型
python scripts/download_model.py --list

# 下载7B模型 (推荐)
python scripts/download_model.py --model qwen2.5-vl-7b

# 或3B模型 (显存不足)
python scripts/download_model.py --model qwen2.5-vl-3b
```

### 4. 开始训练

```bash
# 单卡训练 (16GB显存)
bash scripts/train.sh configs/qwen2.5_vl_7b_lora.yaml 0
```

训练日志将显示在终端，同时会保存到 `logs/` 目录。

### 5. 启动推理服务

训练完成后，启动API服务：

```bash
# 方法1: 使用合并后的模型
python inference/api.py \
    --model_path models/merged/qwen2.5-vl-7b-medical \
    --port 8080

# 方法2: 直接使用LoRA适配器 (无需合并)
python inference/api.py \
    --model_path models/pretrained/Qwen/Qwen2.5-VL-7B-Instruct \
    --adapter_path outputs/qwen2.5-vl-7b-medical-lora \
    --load_in_4bit \
    --port 8080
```

### 6. 测试API

```bash
# 使用curl测试
curl -X POST "http://localhost:8081/diagnose" \
    -F "image=@/path/to/your/medical_image.jpg" \
    -F "prompt=请描述这张医学图像并给出诊断分析"
```

或使用Python:

```python
import requests

url = "http://localhost:8081/diagnose"
files = {"image": open("medical_image.jpg", "rb")}
data = {"prompt": "请描述这张医学图像"}

response = requests.post(url, files=files, data=data)
print(response.json()["diagnosis"])
```

### 7. Web界面 (可选)

```bash
python inference/gradio_app.py \
    --model_path outputs/qwen2.5-vl-7b-medical-lora \
    --port 8080
```

访问 http://localhost:8080

---

## 🧠 3分钟启动 RAG增强版 (推荐)

RAG (检索增强生成) 让AI诊断时可以参考医学知识库，提供更专业、有据可依的分析。

```bash
# 1. 构建医学知识库
python scripts/build_knowledge_base.py --source default

# 2. 启动RAG-API服务
python inference/rag_api.py \
    --model_path models/pretrained/Qwen/Qwen2.5-VL-7B-Instruct \
    --rag_enabled \
    --load_in_4bit \
    --port 8080

# 或启动RAG-Web界面
python inference/rag_gradio_app.py \
    --model_path models/pretrained/Qwen/Qwen2.5-VL-7B-Instruct \
    --rag_enabled \
    --load_in_4bit \
    --port 8080
```

### RAG-API测试

```bash
# 启用RAG的诊断
curl -X POST "http://localhost:8081/diagnose" \
    -F "image=@medical_image.jpg" \
    -F "prompt=分析这张CT图像" \
    -F "use_rag=true"

# 查询知识库
curl -X POST "http://localhost:8081/rag/query" \
    -H "Content-Type: application/json" \
    -d '{"query": "脑出血CT表现", "top_k": 5}'
```

### RAG功能特点

- ✅ **诊断有据可查**: 显示参考的医学知识来源
- ✅ **知识库查询**: 独立的医学知识检索接口
- ✅ **灵活开关**: 可自由选择是否启用RAG
- ✅ **可扩展**: 支持自定义医学文献知识库

## 常见问题速查

### Q: 显存不足怎么办?

```bash
# 使用3B模型 + 4bit量化
python inference/api.py \
    --model_path models/pretrained/Qwen/Qwen2.5-VL-3B-Instruct \
    --load_in_4bit
```

### Q: 如何加快训练速度?

```yaml
# 在配置文件中调整
dataloader_num_workers: 8  # 增加数据加载线程
preprocessing_num_workers: 8
gradient_accumulation_steps: 4  # 减小以加快迭代
```

### Q: 如何评估模型效果?

```bash
# 运行评估脚本
python -c "
from evaluation.metrics import evaluate_medical_report
scores = evaluate_medical_report('生成文本', '参考文本')
print(scores)
"
```

### Q: 支持哪些图像格式?

- 普通格式: JPG, PNG, BMP
- 医学格式: DICOM (.dcm)

```python
from utils.dicom_handler import dicom_to_pil
image = dicom_to_pil("scan.dcm")
```

## 下一步

- 查看完整文档: [README.md](README.md)
- 自定义训练配置: [configs/](configs/)
- 添加自定义数据集: 参考 `scripts/download_data.py`

## 获取帮助

遇到问题? 检查:
1. GPU驱动和CUDA是否正确安装: `nvidia-smi`
2. 虚拟环境是否激活: `which python`
3. 依赖是否正确安装: `pip list | grep transformers`
