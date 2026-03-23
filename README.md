# 🏥 Medical VLM - 医疗多模态大模型诊断系统

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Gradio](https://img.shields.io/badge/Gradio-4.0+-orange.svg)](https://gradio.app/)

基于 Qwen2.5-VL 的医疗影像诊断系统，支持 RAG 检索增强、多模态理解和交互式诊断。

## 🌟 核心特性

- 🔬 **医学影像分析**：支持 CT、MRI、X-ray、超声等多种模态
- 🧠 **RAG 知识增强**：结合医学知识库提供专业诊断
- 💬 **交互式诊断**：多轮对话式诊断咨询
- ⚡ **高效推理**：4-bit 量化，降低硬件门槛
- 🌐 **双模态服务**：RESTful API + Web 界面

## 🚀 快速开始

### 环境要求

- Python 3.10+
- CUDA 11.8+ (推荐)
- 显存：8GB+ (4-bit 量化)

### 安装

```bash
# 克隆仓库
git clone https://github.com/yourusername/medical-vlm.git
cd medical-vlm

# 创建虚拟环境
conda create -n medical_vlm python=3.10
conda activate medical_vlm

# 安装依赖
pip install -r requirements.txt
```

### 下载模型

```bash
export HF_ENDPOINT=https://hf-mirror.com
python scripts/download_model.py --model qwen2.5-vl-3b
```

### 构建知识库

```bash
python scripts/build_knowledge_base.py --source default
```

### 启动服务

```bash
# 启动 API 服务
python inference/rag_api.py \
    --model_path models/pretrained/Qwen/Qwen2.5-VL-3B-Instruct \
    --rag_enabled \
    --port 8081

# 启动 Web 界面
python inference/rag_gradio_app.py \
    --model_path models/pretrained/Qwen/Qwen2.5-VL-3B-Instruct \
    --rag_enabled \
    --port 8080
```

访问 http://localhost:8080 使用 Web 界面。

## 📖 文档

- [技术文档](TECHNICAL_DOCUMENTATION.md) - 详细的技术架构、API 文档和部署指南
- [快速开始指南](QUICKSTART.md) - 5 分钟快速上手

## 🏗️ 项目结构

```
medical_vlm/
├── configs/                    # 训练配置
├── data/                       # 数据目录
├── inference/                  # 推理服务
│   ├── api.py                  # FastAPI 服务
│   ├── gradio_app.py          # Web 界面
│   ├── rag_api.py             # RAG API
│   └── rag_gradio_app.py      # RAG Web 界面
├── models/                     # 模型目录
├── rag/                        # RAG 模块
│   ├── rag_engine.py          # RAG 引擎
│   └── vector_store.py        # 向量存储
├── scripts/                    # 实用脚本
├── utils/                      # 工具函数
├── requirements.txt            # 依赖
└── README.md                   # 本文件
```

## 🎯 使用示例

### API 调用

```python
import requests

# 图像诊断
with open('ct_scan.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8081/diagnose',
        files={'image': f},
        data={
            'prompt': '请分析这张CT图像',
            'use_rag': 'true'
        }
    )

print(response.json()['diagnosis'])
```

### 命令行测试

```bash
python scripts/test_rag.py
```

## 🐳 Docker 部署

```bash
# 构建镜像
docker build -t medical-vlm .

# 启动服务
docker-compose up -d
```

详见 [技术文档 - Docker 部署](TECHNICAL_DOCUMENTATION.md#12-docker部署配置)

## 🎓 模型微调

```bash
# 使用 LLaMA Factory 微调
llamafactory-cli train configs/qwen2.5_vl_7b_lora.yaml
```

详见 [技术文档 - 微调最佳实践](TECHNICAL_DOCUMENTATION.md#13-模型微调最佳实践)

## 📊 性能指标

| 指标 | 数值 |
|------|------|
| BLEU-4 | 0.35-0.45 |
| ROUGE-L | 0.40-0.50 |
| 医学实体召回 | 75%+ |
| 推理速度 | 5-10 tokens/s (4-bit) |

## ⚠️ 免责声明

本项目仅供研究和教育使用。模型输出的诊断结果仅供参考，**不构成医疗建议**。任何医疗决策都应由专业医生做出。

## 📄 许可证

[MIT License](LICENSE)

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系方式

- 项目主页：[GitHub](https://github.com/yourusername/medical-vlm)
- 问题反馈：[Issues](https://github.com/yourusername/medical-vlm/issues)

---

⭐ 如果这个项目对您有帮助，请点个 Star！
