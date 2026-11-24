# RAG (检索增强生成) 模块

本模块为医疗VLM提供检索增强功能，让模型在生成诊断报告时可以参考医学知识库。

## 核心组件

### 1. Vector Store (`vector_store.py`)

医学知识向量存储，支持：
- **FAISS**: 高效的相似度搜索 (默认)
- **Chroma**: 易于使用的向量数据库 (可选)
- **Embedding模型**: 支持中文医疗文本的向量化

### 2. RAG Engine (`rag_engine.py`)

RAG核心引擎，提供：
- 医学知识检索
- 提示词增强
- 诊断结果增强

### 3. 默认知识库

预置20条常见医学影像诊断知识，涵盖：
- 脑部疾病：脑出血、脑梗死、脑肿瘤、垂体瘤
- 胸部疾病：肺结节、肺炎、肺栓塞
- 腹部疾病：肝血管瘤、肝癌、急性胰腺炎
- 其他：骨折、椎间盘突出、主动脉夹层等

## 使用方式

### 方式一: 编程使用

```python
from rag.vector_store import MedicalVectorStore

# 创建向量存储
store = MedicalVectorStore(
    store_path="rag/vector_store/my_kb",
    embedding_model="BAAI/bge-large-zh-v1.5",
    backend="faiss",
)

# 添加文档
docs = [
    {"content": "脑出血CT表现为高密度影...", "metadata": {"source": "教材"}},
]
store.add_documents(docs)
store.save()

# 检索
results = store.search("高密度影", top_k=3)
```

### 方式二: 构建知识库

```bash
python scripts/build_knowledge_base.py --source default
```

### 方式三: 在推理中使用

```python
from inference.rag_model import load_rag_model

model = load_rag_model(
    model_path="path/to/model",
    rag_enabled=True,
)

result = model.diagnose_with_rag(image, prompt)
```

## 添加自定义知识

### 从文本文件

```bash
python scripts/build_knowledge_base.py \
    --source directory \
    --input /path/to/medical/texts \
    --output_dir rag/vector_store/custom_kb
```

### 从JSON

创建 `knowledge.json`:
```json
[
  {
    "content": "知识内容",
    "metadata": {"source": "来源", "category": "分类"}
  }
]
```

然后:
```bash
python scripts/build_knowledge_base.py \
    --source directory \
    --input knowledge.json
```

## 支持的Embedding模型

| 模型 | 语言 | 特点 |
|------|------|------|
| BAAI/bge-large-zh-v1.5 | 中文 | 推荐，MTEB榜首 |
| BAAI/bge-small-zh | 中文 | 快速，资源占用低 |
| sentence-transformers/all-MiniLM-L6-v2 | 英文 | 轻量级 |

## 性能优化

- **GPU加速**: 自动检测并使用GPU进行embedding
- **批处理**: 默认32条文档一批，可调整
- **增量更新**: 支持向已有索引添加新文档

## 注意事项

1. **首次运行**: 需要下载embedding模型 (~1-2GB)
2. **存储空间**: 向量索引会占用较多磁盘空间
3. **相似度阈值**: 默认0.5，可根据需要调整
