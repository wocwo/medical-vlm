# Medical VLM - 技术文档

## 1. 项目概述

### 1.1 项目背景
Medical VLM 是一个基于多模态大模型的医疗影像诊断系统，结合了视觉-语言模型(Vision-Language Model)和检索增强生成(RAG)技术，为医学影像提供智能诊断辅助。

### 1.2 核心目标
- **影像理解**：自动分析CT、MRI、X-ray等医学影像
- **知识增强**：结合医学知识库提供专业诊断建议
- **交互诊断**：支持多轮对话式诊断咨询
- **高效部署**：支持量化推理，降低硬件门槛

---

## 2. 技术架构

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                        用户交互层                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │   Web界面    │  │   API服务    │  │  命令行工具   │          │
│  │   (Gradio)   │  │  (FastAPI)   │  │   (CLI)      │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
└─────────┼────────────────┼────────────────┼────────────────────┘
          │                │                │
          └────────────────┴────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                      推理服务层                                   │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                   RAG Medical VLM                        │   │
│  │  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐  │   │
│  │  │  VLM模型    │◄──►│   RAG引擎   │◄──►│  知识库     │  │   │
│  │  │(Qwen2.5-VL)│    │(FAISS+BGE)  │    │(医学文档)   │  │   │
│  │  └─────────────┘    └─────────────┘    └─────────────┘  │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                      模型层                                       │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │   Base Model    │  │   LoRA适配器    │  │   量化配置      │  │
│  │(Qwen2.5-VL-3B) │  │  (医疗领域微调)  │  │ (4bit/8bit)    │  │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 数据流架构

```
医学影像输入
     │
     ▼
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  图像预处理  │───►│  VLM编码器  │───►│  文本生成器  │
│ (DICOM/PNG) │    │(Vision Enc) │    │ (LLM Decoder)│
└─────────────┘    └─────────────┘    └──────┬──────┘
                                              │
                         ┌────────────────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │      RAG检索        │
              │  1. 查询向量化(BGE)  │
              │  2. FAISS相似度搜索  │
              │  3. 相关知识召回     │
              └──────────┬──────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │   增强提示词构建     │
              │   (Prompt + Context) │
              └──────────┬──────────┘
                         │
                         ▼
              ┌─────────────────────┐
              │     诊断报告生成     │
              │  - 影像描述          │
              │  - 诊断分析          │
              │  - 参考文献          │
              └─────────────────────┘
```

---

## 3. 技术栈详解

### 3.1 核心AI/ML技术栈

| 技术 | 版本 | 用途 |
|------|------|------|
| **PyTorch** | 2.1.0+ | 深度学习框架 |
| **Transformers** | 4.47.0+ | 大模型加载与推理 |
| **Qwen2.5-VL** | 3B/7B/72B | 视觉语言基础模型 |
| **Sentence-Transformers** | 2.5.0+ | 文本Embedding |
| **BGE-Large-Zh** | v1.5 | 中文医学文本向量化 |
| **FAISS** | 1.7.4+ | 向量相似度检索 |
| **PEFT** | 0.11.0+ | LoRA微调 |
| **BitsAndBytes** | 0.43.0+ | 模型量化 |

### 3.2 数据与训练技术栈

| 技术 | 用途 |
|------|------|
| **LLaMA-Factory** | 统一训练框架 (SFT/DPO/RLHF) |
| **MedTrinity-25M** | 医学影像-文本对数据集 |
| **Datasets** | HuggingFace数据加载 |
| **Pydicom** | DICOM医学影像处理 |
| **SimpleITK** | 医学图像处理 |

### 3.3 服务部署技术栈

| 技术 | 用途 |
|------|------|
| **FastAPI** | 高性能API服务 |
| **Gradio** | 交互式Web界面 |
| **Uvicorn** | ASGI服务器 |
| **Docker** | 容器化部署 |

---

## 4. 核心模块详解

### 4.1 VLM模型模块 (inference/model_loader.py)

**功能**：加载和管理视觉语言模型

**关键技术点**：
```python
# 动态模型类选择
if model_type == 'qwen2_5_vl':
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
    ModelClass = Qwen2_5_VLForConditionalGeneration

# 4-bit量化配置
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)
```

**性能优化**：
- 支持4-bit/8-bit量化，显存占用降低75%
- 梯度检查点(Gradient Checkpointing)
- FlashAttention 2加速

### 4.2 RAG检索模块 (rag/)

#### 4.2.1 向量存储 (vector_store.py)

**技术选型**：
- **后端**：FAISS (Facebook AI Similarity Search)
- **Embedding模型**：BAAI/bge-large-zh-v1.5 (1024维)
- **相似度度量**：余弦相似度

**性能指标**：
- 索引构建速度：~1000条/秒
- 检索延迟：<50ms (20万条文档)
- 内存占用：~100MB/万条文档

#### 4.2.2 RAG引擎 (rag_engine.py)

**工作流程**：
1. **查询向量化**：用户查询 → BGE编码 → 1024维向量
2. **相似度检索**：FAISS Top-K检索 (默认K=3)
3. **结果重排序**：基于相似度阈值过滤 (默认0.5)
4. **提示词增强**：原始Prompt + 检索到的医学知识

**提示词模板**：
```
以下是相关的医学参考资料：

[1] {参考资料1}
   (来源: {source})
[2] {参考资料2}
   (来源: {source})

---

基于以上参考资料，请回答以下问题：
{用户问题}

请注意：
1. 结合参考资料和图像进行综合分析
2. 如果参考资料与图像不符，以图像为准
3. 说明诊断依据
```

### 4.3 训练模块 (configs/)

#### 4.3.1 LoRA配置

```yaml
finetuning_type: lora
lora_target: all          # 训练所有线性层
lora_rank: 64             # LoRA秩
lora_alpha: 128           # 缩放因子
lora_dropout: 0.05        # Dropout率
```

**显存需求对比**：

| 模型 | 全量微调 | LoRA | QLoRA(4bit) |
|------|----------|------|-------------|
| Qwen2.5-VL-3B | 24GB | 12GB | 8GB |
| Qwen2.5-VL-7B | 56GB | 20GB | 16GB |
| Qwen2.5-VL-72B | 500GB+ | 160GB | 80GB |

#### 4.3.2 训练参数

```yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 8    # 有效batch_size = 8
learning_rate: 2.0e-4             # LoRA使用较大学习率
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.03
bf16: true                        # RTX 40系列支持
gradient_checkpointing: true      # 节省显存
```

---

## 5. 数据流程

### 5.1 训练数据格式 (LLaMA Factory)

```json
[
  {
    "id": "medical_001",
    "images": ["ct_scan/brain_001.jpg"],
    "messages": [
      {
        "role": "user",
        "content": "<image>请分析这张脑部CT图像"
      },
      {
        "role": "assistant",
        "content": "图像显示右侧基底节区可见高密度影，CT值约65HU，边界清晰..."
      }
    ],
    "metadata": {
      "modality": "CT",
      "body_part": "brain",
      "disease": "intracranial_hemorrhage"
    }
  }
]
```

### 5.2 知识库数据格式

```json
[
  {
    "content": "脑出血(ICH)的CT表现：急性期(0-3天)呈高密度影...",
    "metadata": {
      "source": "放射学诊断学",
      "category": "脑部疾病",
      "keywords": ["脑出血", "CT", "高密度"],
      "language": "zh"
    }
  }
]
```

---

## 6. 预期结果与性能指标

### 6.1 模型性能

| 指标 | 数值 | 说明 |
|------|------|------|
| **BLEU-4** | 0.35-0.45 | 生成报告与医生报告相似度 |
| **ROUGE-L** | 0.40-0.50 | 长文本重叠度 |
| **Entity Recall** | 0.75+ | 医学实体(病灶/疾病)召回率 |
| **推理速度** | 5-10 tokens/s | 4bit量化，RTX 4080 |
| **首token延迟** | 2-5s | 包含图像编码时间 |

### 6.2 RAG检索性能

| 指标 | 数值 |
|------|------|
| **检索准确率** | 85%+ (Top-3) |
| **平均响应时间** | <100ms |
| **知识库规模** | 支持100万+文档 |
| **Embedding维度** | 1024 (BGE-large) |

### 6.3 系统性能

| 场景 | 并发 | 响应时间 | 显存占用 |
|------|------|----------|----------|
| API服务 | 10 req/s | <5s | ~8GB |
| Web界面 | 单用户 | 实时流式 | ~10GB |
| 批处理 | 32 images | 2-3 min | ~12GB |

---

## 7. API接口文档

### 7.1 健康检查
```http
GET /health

Response:
{
  "status": "healthy",
  "model_loaded": true,
  "rag_enabled": true,
  "knowledge_base": {
    "total_documents": 20,
    "embedding_model": "BAAI/bge-large-zh-v1.5"
  }
}
```

### 7.2 图像诊断
```http
POST /diagnose
Content-Type: multipart/form-data

Parameters:
- image: File (医学影像)
- prompt: String (诊断问题)
- use_rag: Boolean (是否使用RAG)
- max_new_tokens: Integer (默认512)
- temperature: Float (默认0.7)

Response:
{
  "success": true,
  "diagnosis": "诊断报告文本...",
  "rag_enabled": true,
  "rag_info": {
    "references_used": 3,
    "references": [
      {
        "source": "放射学诊断学",
        "similarity": 0.85,
        "content": "..."
      }
    ]
  }
}
```

### 7.3 知识库查询
```http
POST /rag/query
Content-Type: application/json

Body:
{
  "query": "脑出血CT表现",
  "top_k": 5
}

Response:
{
  "success": true,
  "results": [
    {
      "content": "...",
      "score": 0.85,
      "metadata": {...}
    }
  ]
}
```

---

## 8. 部署架构

### 8.1 单机部署

```yaml
# docker-compose.yml
version: '3.8'
services:
  medical-vlm-api:
    image: medical-vlm:latest
    ports:
      - "8081:8081"
    environment:
      - MODEL_PATH=/models/qwen2.5-vl-3b
      - RAG_ENABLED=true
    volumes:
      - ./models:/models
      - ./rag_data:/app/rag
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
  
  medical-vlm-web:
    image: medical-vlm:latest
    ports:
      - "8080:8080"
    environment:
      - API_URL=http://medical-vlm-api:8081
    depends_on:
      - medical-vlm-api
```

### 8.2 分布式部署

```
┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
│   Load Balancer │─────►│   VLM Service   │◄────►│   RAG Service   │
│     (Nginx)     │      │   (GPU Node)    │      │  (CPU Node)     │
└─────────────────┘      └─────────────────┘      └─────────────────┘
                                │
                                ▼
                         ┌─────────────────┐
                         │  Model Storage  │
                         │   (NFS/MinIO)   │
                         └─────────────────┘
```

---

## 9. 安全性与合规性

### 9.1 数据安全
- **DICOM去标识化**：自动移除患者隐私信息
- **传输加密**：HTTPS/TLS 1.3
- **访问控制**：API Key认证

### 9.2 医疗合规
- **免责声明**：模型输出仅供参考，非医疗建议
- **置信度提示**：低置信度时建议人工复核
- **审计日志**：记录所有诊断请求和结果

---

## 10. 扩展性规划

### 10.1 模型扩展
- 支持多模态：整合EHR电子病历数据
- 多语言支持：英文、中文医学术语对齐
- 专科模型：放射科、病理科、皮肤科专科版

### 10.2 功能扩展
- **多轮对话**：支持追问和澄清
- **报告对比**：历史影像对比分析
- **3D可视化**：VTK/ITK集成

---

## 11. 故障排查

### 11.1 常见问题

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| CUDA Out of Memory | 显存不足 | 启用4bit量化或减少batch size |
| Model not found | 路径错误 | 检查MODEL_PATH环境变量 |
| RAG检索为空 | 知识库未加载 | 运行build_knowledge_base.py |
| Gradio启动失败 | 端口冲突 | 修改--port参数 |

### 11.2 性能调优

```bash
# 启用Flash Attention
export FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE

# 优化CUDA内存分配
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# 多GPU训练
CUDA_VISIBLE_DEVICES=0,1,2,3 llamafactory-cli train ...
```

---

## 12. Docker部署配置

### 12.1 单节点部署（开发环境）

#### Dockerfile

```dockerfile
# Medical VLM - Dockerfile
FROM nvidia/cuda:12.1.0-devel-ubuntu22.04

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV HF_ENDPOINT=https://hf-mirror.com
ENV CUDA_HOME=/usr/local/cuda

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    python3.11 python3-pip python3.11-dev \
    git git-lfs wget curl \
    libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 设置Python3.11为默认
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

# 升级pip
RUN python -m pip install --upgrade pip

# 设置工作目录
WORKDIR /app

# 复制项目文件
COPY requirements.txt .
COPY inference/ ./inference/
COPY rag/ ./rag/
COPY configs/ ./configs/
COPY scripts/ ./scripts/
COPY utils/ ./utils/

# 安装Python依赖
RUN pip install -r requirements.txt --no-cache-dir

# 安装Flash Attention（可选，加速推理）
RUN pip install flash-attn --no-build-isolation || echo "Flash Attention安装失败，使用标准注意力"

# 创建模型目录
RUN mkdir -p models/pretrained models/merged
RUN mkdir -p data/raw data/processed
RUN mkdir -p rag/vector_store rag/knowledge_base
RUN mkdir -p outputs logs

# 暴露端口
EXPOSE 8080 8081

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8081/health || exit 1

# 默认启动命令
CMD ["python3", "inference/rag_api.py", "--model_path", "models/pretrained", \
     "--rag_enabled", "--port", "8081"]
```

#### docker-compose.yml（单节点）

```yaml
version: '3.8'

services:
  # API服务
  medical-vlm-api:
    build:
      context: .
      dockerfile: Dockerfile
    image: medical-vlm:latest
    container_name: medical-vlm-api
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
      - CUDA_VISIBLE_DEVICES=0
      - MODEL_PATH=/app/models/pretrained/Qwen/Qwen2.5-VL-3B-Instruct
      - RAG_ENABLED=true
      - RAG_STORE_PATH=/app/rag/vector_store/medical_kb
      - LOAD_IN_4BIT=true
      - HF_ENDPOINT=https://hf-mirror.com
      - PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
    volumes:
      # 模型挂载（避免重复下载）
      - ./models:/app/models:rw
      # 数据目录
      - ./data:/app/data:rw
      # RAG知识库
      - ./rag/vector_store:/app/rag/vector_store:rw
      - ./rag/knowledge_base:/app/rag/knowledge_base:rw
      # 输出目录
      - ./outputs:/app/outputs:rw
      - ./logs:/app/logs:rw
    ports:
      - "8081:8081"
    networks:
      - medical-vlm-network
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8081/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 120s

  # Web界面服务
  medical-vlm-web:
    build:
      context: .
      dockerfile: Dockerfile
    image: medical-vlm:latest
    container_name: medical-vlm-web
    environment:
      - API_URL=http://medical-vlm-api:8081
      - MODEL_PATH=/app/models/pretrained/Qwen/Qwen2.5-VL-3B-Instruct
      - RAG_ENABLED=true
      - RAG_STORE_PATH=/app/rag/vector_store/medical_kb
      - LOAD_IN_4BIT=true
      - PORT=8080
    volumes:
      - ./models:/app/models:ro
      - ./rag/vector_store:/app/rag/vector_store:ro
    ports:
      - "8080:8080"
    networks:
      - medical-vlm-network
    depends_on:
      medical-vlm-api:
        condition: service_healthy
    restart: unless-stopped
    command: >
      python3 inference/rag_gradio_app.py
      --model_path /app/models/pretrained/Qwen/Qwen2.5-VL-3B-Instruct
      --rag_enabled
      --rag_store_path /app/rag/vector_store/medical_kb
      --load_in_4bit
      --port 8080

  # 可选：知识库构建服务（一次性运行）
  knowledge-base-builder:
    build:
      context: .
      dockerfile: Dockerfile
    image: medical-vlm:latest
    container_name: medical-vlm-kb-builder
    environment:
      - HF_ENDPOINT=https://hf-mirror.com
    volumes:
      - ./rag/knowledge_base:/app/rag/knowledge_base:rw
      - ./rag/vector_store:/app/rag/vector_store:rw
    networks:
      - medical-vlm-network
    profiles:
      - build-kb
    command: >
      python3 scripts/build_knowledge_base.py
      --source default
      --output_dir /app/rag/vector_store/medical_kb

networks:
  medical-vlm-network:
    driver: bridge

volumes:
  model-cache:
  rag-data:
```

#### 部署脚本

```bash
#!/bin/bash
# deploy.sh - Docker部署脚本

set -e

echo "================================"
echo "Medical VLM Docker部署脚本"
echo "================================"

# 检查NVIDIA Docker运行时
if ! docker info | grep -q "nvidia"; then
    echo "错误：未检测到NVIDIA Docker运行时"
    echo "请先安装："
    echo "  distribution=$(. /etc/os-release;echo $ID$VERSION_ID)"
    echo "  curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -"
    echo "  curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list"
    echo "  sudo apt-get update && sudo apt-get install -y nvidia-docker2"
    echo "  sudo systemctl restart docker"
    exit 1
fi

# 检查模型文件
if [ ! -d "models/pretrained/Qwen" ]; then
    echo "下载模型..."
    mkdir -p models/pretrained
    export HF_ENDPOINT=https://hf-mirror.com
    python3 scripts/download_model.py --model qwen2.5-vl-3b --output_dir models/pretrained
fi

# 构建知识库（如不存在）
if [ ! -f "rag/vector_store/medical_kb/index_faiss.pkl" ]; then
    echo "构建知识库..."
    docker-compose --profile build-kb run --rm knowledge-base-builder
fi

# 启动服务
echo "启动服务..."
docker-compose up -d

echo "================================"
echo "部署完成！"
echo "API地址: http://localhost:8081"
echo "Web界面: http://localhost:8080"
echo "================================"

# 等待服务就绪
echo "等待服务就绪..."
sleep 30

# 健康检查
if curl -s http://localhost:8081/health > /dev/null; then
    echo "✅ API服务运行正常"
else
    echo "⚠️ API服务可能尚未就绪，请稍后检查"
fi
```

### 12.2 生产环境部署（Kubernetes）

#### medical-vlm-deployment.yaml

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: medical-vlm-api
  namespace: medical-ai
  labels:
    app: medical-vlm-api
spec:
  replicas: 2  # 根据GPU数量调整
  selector:
    matchLabels:
      app: medical-vlm-api
  template:
    metadata:
      labels:
        app: medical-vlm-api
    spec:
      nodeSelector:
        accelerator: nvidia-gpu  # 选择GPU节点
      containers:
      - name: api
        image: medical-vlm:latest
        imagePullPolicy: Always
        ports:
        - containerPort: 8081
          name: http
        resources:
          limits:
            nvidia.com/gpu: 1  # 每个Pod使用1个GPU
            memory: "16Gi"
            cpu: "4"
          requests:
            memory: "8Gi"
            cpu: "2"
        env:
        - name: MODEL_PATH
          value: "/app/models/pretrained/Qwen/Qwen2.5-VL-3B-Instruct"
        - name: RAG_ENABLED
          value: "true"
        - name: RAG_STORE_PATH
          value: "/app/rag/vector_store/medical_kb"
        - name: LOAD_IN_4BIT
          value: "true"
        - name: CUDA_VISIBLE_DEVICES
          value: "0"
        volumeMounts:
        - name: model-volume
          mountPath: /app/models
          readOnly: true
        - name: rag-volume
          mountPath: /app/rag/vector_store
          readOnly: true
        livenessProbe:
          httpGet:
            path: /health
            port: 8081
          initialDelaySeconds: 120
          periodSeconds: 30
        readinessProbe:
          httpGet:
            path: /health
            port: 8081
          initialDelaySeconds: 60
          periodSeconds: 10
      volumes:
      - name: model-volume
        persistentVolumeClaim:
          claimName: model-pvc
      - name: rag-volume
        persistentVolumeClaim:
          claimName: rag-pvc
---
apiVersion: v1
kind: Service
metadata:
  name: medical-vlm-api-service
  namespace: medical-ai
spec:
  selector:
    app: medical-vlm-api
  ports:
  - port: 80
    targetPort: 8081
    name: http
  type: ClusterIP
---
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: medical-vlm-ingress
  namespace: medical-ai
  annotations:
    nginx.ingress.kubernetes.io/ssl-redirect: "true"
    nginx.ingress.kubernetes.io/proxy-body-size: "100m"
spec:
  tls:
  - hosts:
    - medical-vlm.example.com
    secretName: medical-vlm-tls
  rules:
  - host: medical-vlm.example.com
    http:
      paths:
      - path: /
        pathType: Prefix
        backend:
          service:
            name: medical-vlm-api-service
            port:
              number: 80
```

### 12.3 模型存储优化

#### 使用NFS共享模型

```yaml
# nfs-storage.yaml
apiVersion: v1
kind: PersistentVolume
metadata:
  name: model-pv
spec:
  capacity:
    storage: 100Gi
  accessModes:
    - ReadOnlyMany
  nfs:
    server: nfs-server.example.com
    path: /data/models
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: model-pvc
  namespace: medical-ai
spec:
  accessModes:
    - ReadOnlyMany
  resources:
    requests:
      storage: 100Gi
```

---

## 13. 模型微调最佳实践

### 13.1 数据准备

#### 数据质量控制

```python
# data_quality_check.py
import json
from typing import List, Dict

class MedicalDataQualityChecker:
    """医学数据质量检查器"""
    
    def __init__(self):
        self.min_caption_length = 50  # 最小描述长度
        self.max_caption_length = 2000  # 最大描述长度
        self.required_modalities = ['CT', 'MRI', 'X-ray', '超声']
    
    def check(self, sample: Dict) -> Dict:
        """检查单个样本质量"""
        issues = []
        
        # 检查图像
        image_path = sample.get('images', [''])[0]
        if not image_path:
            issues.append("缺少图像路径")
        
        # 检查描述
        messages = sample.get('messages', [])
        assistant_msgs = [m for m in messages if m.get('role') == 'assistant']
        if not assistant_msgs:
            issues.append("缺少assistant回复")
        else:
            caption = assistant_msgs[0].get('content', '')
            if len(caption) < self.min_caption_length:
                issues.append(f"描述过短({len(caption)}字符)")
            if len(caption) > self.max_caption_length:
                issues.append(f"描述过长({len(caption)}字符)")
            
            # 检查医学实体
            medical_terms = ['病灶', '结节', '肿块', '密度', '强化']
            if not any(term in caption for term in medical_terms):
                issues.append("缺少医学术语")
        
        return {
            'is_valid': len(issues) == 0,
            'issues': issues,
            'sample_id': sample.get('id', 'unknown')
        }
    
    def filter_dataset(self, dataset: List[Dict]) -> List[Dict]:
        """过滤低质量数据"""
        valid_samples = []
        for sample in dataset:
            result = self.check(sample)
            if result['is_valid']:
                valid_samples.append(sample)
            else:
                print(f"过滤样本 {result['sample_id']}: {result['issues']}")
        
        print(f"原始数据: {len(dataset)}, 有效数据: {len(valid_samples)}")
        return valid_samples

# 使用示例
if __name__ == "__main__":
    with open('data/processed/train.json', 'r') as f:
        dataset = json.load(f)
    
    checker = MedicalDataQualityChecker()
    clean_dataset = checker.filter_dataset(dataset)
    
    with open('data/processed/train_clean.json', 'w') as f:
        json.dump(clean_dataset, f, ensure_ascii=False, indent=2)
```

#### 数据增强策略

```python
# data_augmentation.py
import random
from typing import List

class MedicalPromptAugmenter:
    """医学指令增强器"""
    
    def __init__(self):
        self.prompt_templates = {
            'description': [
                "请描述这张{modality}图像的主要发现",
                "详细描述这张{body_part}的{modality}影像",
                "这张{modality}显示了什么异常？",
                "请给出这张医学影像的详细描述",
            ],
            'diagnosis': [
                "基于这张{modality}图像，你的诊断是什么？",
                "这张{body_part}的{modality}最可能的诊断是？",
                "请分析这张影像并给出诊断意见",
                "从影像学专业角度分析这张{modality}",
            ],
            'differential': [
                "这张{modality}的鉴别诊断有哪些？",
                "需要与哪些疾病进行鉴别？",
                "可能的诊断方向有哪些？",
            ]
        }
        
        self.modality_map = {
            'CT': 'CT扫描',
            'MRI': '磁共振成像',
            'X-ray': 'X光片',
            '超声': '超声影像',
        }
    
    def augment(self, sample: dict) -> List[dict]:
        """为单个样本生成多个变体"""
        variants = [sample]  # 保留原始样本
        
        modality = sample.get('metadata', {}).get('modality', 'CT')
        body_part = sample.get('metadata', {}).get('body_part', '头部')
        
        # 生成不同指令类型的变体
        for task_type, templates in self.prompt_templates.items():
            for template in random.sample(templates, min(2, len(templates))):
                variant = sample.copy()
                user_msg = variant['messages'][0]
                user_msg['content'] = f"<image>" + template.format(
                    modality=self.modality_map.get(modality, modality),
                    body_part=body_part
                )
                variants.append(variant)
        
        return variants

# 使用示例
augmenter = MedicalPromptAugmenter()
augmented_dataset = []
for sample in clean_dataset:
    augmented_dataset.extend(augmenter.augment(sample))
```

### 13.2 训练策略

#### 渐进式微调

```yaml
# configs/stage1_pretrain.yaml
# 第一阶段：预训练（冻结视觉编码器）

model_name_or_path: Qwen/Qwen2.5-VL-3B-Instruct
stage: sft
finetuning_type: lora
lora_target: q_proj,v_proj,k_proj,o_proj,gate_proj,up_proj,down_proj
lora_rank: 64
lora_alpha: 128

# 冻结视觉编码器
freeze_vision_tower: true

# 数据配置
dataset: medical_pretrain
cutoff_len: 2048

# 训练参数
per_device_train_batch_size: 4
gradient_accumulation_steps: 4
learning_rate: 1.0e-4
num_train_epochs: 1.0
warmup_ratio: 0.1

output_dir: outputs/stage1_pretrain
```

```yaml
# configs/stage2_finetune.yaml
# 第二阶段：微调（解冻视觉编码器）

model_name_or_path: outputs/stage1_pretrain
stage: sft
finetuning_type: lora
lora_target: all  # 训练所有层
lora_rank: 128
lora_alpha: 256

# 解冻视觉编码器
freeze_vision_tower: false

# 使用更高质量的数据
dataset: medical_finetune
cutoff_len: 4096

# 更小的学习率
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 5.0e-5
num_train_epochs: 3.0

output_dir: outputs/stage2_finetune
```

#### 学习率调度策略

```python
# lr_scheduler.py
from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

def get_medical_lr_scheduler(optimizer, num_training_steps, warmup_ratio=0.1):
    """
    医学领域推荐的学习率调度：
    - 较长的warmup（10-15%），适应医学术语
    - Cosine退火，避免过拟合
    """
    num_warmup_steps = int(num_training_steps * warmup_ratio)
    
    return get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        num_cycles=0.5,  # 半个余弦周期
    )

# 分层学习率（可选）
def get_layer_wise_lr(model, base_lr=2e-4):
    """
    不同层使用不同学习率：
    - 视觉编码器：较小学习率（预训练充分）
    - 语言模型：标准学习率
    - LoRA层：较大学习率
    """
    parameter_groups = []
    
    # 视觉编码器
    vision_params = list(model.visual.parameters())
    parameter_groups.append({
        'params': vision_params,
        'lr': base_lr * 0.1,
        'name': 'vision_encoder'
    })
    
    # 语言模型（非LoRA部分）
    llm_params = []
    for name, param in model.language_model.named_parameters():
        if 'lora' not in name.lower():
            llm_params.append(param)
    parameter_groups.append({
        'params': llm_params,
        'lr': base_lr,
        'name': 'language_model'
    })
    
    # LoRA参数
    lora_params = []
    for name, param in model.named_parameters():
        if 'lora' in name.lower() and param.requires_grad:
            lora_params.append(param)
    parameter_groups.append({
        'params': lora_params,
        'lr': base_lr * 2,
        'name': 'lora'
    })
    
    return parameter_groups
```

### 13.3 训练监控

#### WandB集成

```yaml
# configs/training_with_wandb.yaml

# 日志配置
report_to: wandb
run_name: medical-vlm-7b-lora  # 实验名称

# WandB项目
wandb_project: medical-vlm
wandb_tags: [qwen2.5-vl, lora, medical]
wandb_notes: "7B模型在MedTrinity-25M上的微调"

# 其他训练参数...
```

#### 自定义回调

```python
# training_callbacks.py
from transformers import TrainerCallback
import json

class MedicalEvalCallback(TrainerCallback):
    """医学领域评估回调"""
    
    def __init__(self, eval_dataset, tokenizer, output_dir):
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.best_bleu = 0.0
    
    def on_evaluate(self, args, state, control, **kwargs):
        """评估时计算医学指标"""
        model = kwargs.get('model')
        
        # 选取几个样本进行生成测试
        sample_results = []
        for sample in self.eval_dataset[:10]:
            # 生成诊断报告
            output = model.generate(**sample['inputs'])
            prediction = self.tokenizer.decode(output[0])
            reference = sample['reference']
            
            sample_results.append({
                'prediction': prediction,
                'reference': reference
            })
        
        # 保存结果
        with open(f"{self.output_dir}/eval_step_{state.global_step}.json", 'w') as f:
            json.dump(sample_results, f, ensure_ascii=False, indent=2)
        
        # 如果指标提升，保存最佳模型
        current_bleu = kwargs.get('metrics', {}).get('eval_bleu', 0)
        if current_bleu > self.best_bleu:
            self.best_bleu = current_bleu
            print(f"🎉 新的最佳BLEU分数: {current_bleu:.4f}")

# 在训练配置中使用
training_args = TrainingArguments(
    # ...其他参数
    callbacks=[MedicalEvalCallback(eval_dataset, tokenizer, output_dir)]
)
```

### 13.4 超参数调优指南

| 超参数 | 推荐范围 | 调优建议 |
|--------|----------|----------|
| **LoRA Rank** | 64-256 | 数据量大用256，小数据集用64 |
| **LoRA Alpha** | 128-512 | 通常是Rank的2-4倍 |
| **Learning Rate** | 1e-4 ~ 5e-4 | LoRA可用较大学习率 |
| **Batch Size** | 4-16 | 根据显存调整，用梯度累积达到有效batch |
| **Epochs** | 2-5 | 医学数据通常3个epoch最佳 |
| **Warmup Ratio** | 0.05-0.1 | 医学术语复杂，建议0.1 |
| **Max Length** | 2048-4096 | 长报告用4096 |

### 13.5 训练 checklist

```markdown
## 训练前检查清单

- [ ] 数据质量检查通过（过滤低质量样本）
- [ ] 数据分布均衡（各科室/病种比例合理）
- [ ] 训练/验证/测试集划分（推荐8:1:1）
- [ ] 基座模型已下载并可正常加载
- [ ] 知识库已构建（用于RAG评估）
- [ ] 显存足够（4bit量化后单卡<10GB）
- [ ] WandB或TensorBoard已配置
- [ ] 检查点保存策略已设置（每500步）

## 训练中监控

- [ ] Loss持续下降（前100步应明显下降）
- [ ] 学习率按调度器变化
- [ ] GPU利用率>80%
- [ ] 无OOM错误
- [ ] 生成样本质量随步数提升

## 训练后验证

- [ ] 在测试集上评估BLEU/ROUGE
- [ ] 人工检查10+生成报告质量
- [ ] 对比基座模型和微调模型
- [ ] RAG增强效果验证
- [ ] 量化后精度损失<5%
```

---

## 14. 参考文献

1. Qwen2.5-VL Technical Report (2024)
2. MedTrinity-25M: A Large-scale Medical Multimodal Dataset
3. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks
4. LLaMA-Factory: A Unified Framework for Fine-Tuning Large Language Models
5. BGE: BAAI General Embedding Models
6. LoRA: Low-Rank Adaptation of Large Language Models
7. QLoRA: Efficient Finetuning of Quantized LLMs

---

**文档版本**: v2.0  
**最后更新**: 2024-03-23  
**维护者**: Medical VLM Team

