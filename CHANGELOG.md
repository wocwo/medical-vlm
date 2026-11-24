# 变更记录

## 0.2.0 — 工程化重构

目标：把「看起来像项目」变成「能跑、能测、能审」的项目。核心指标是——
在没有 GPU、没有模型权重的机器上，`pip install -e ".[dev]" && pytest` 全绿。

### 修复的真实缺陷（原代码）

| # | 位置 | 问题 | 现在 |
| --- | --- | --- | --- |
| 1 | `evaluation/metrics.py` | 中英文都用 `text.split()` 分词，中文无空格 → BLEU/ROUGE 恒为 0，与 README 的「BLEU-4 0.35-0.45」自相矛盾 | 中文按字、英文按词切分；BLEU 加平滑并支持短语料 |
| 2 | `inference/rag_model.py` | `chat_with_rag` 调用不存在的 `self.vlm.chat()`，一用就 `AttributeError` | 删除死代码；测试覆盖全部调用路径 |
| 3 | `inference/rag_api.py` | 按请求修改共享的 `model.rag_enabled`，并发请求互相串扰 | `use_rag` 改为请求级参数，无共享可变状态（含回归测试） |
| 4 | `inference/api.py` | `async def` 里直接同步跑 GPU 推理，阻塞事件循环；异常返回 HTTP 200 + `success=false` | 线程池 + 信号量；错误映射 400/413/422/429/500/503 |
| 5 | `inference/rag_api.py` | `--rag_enabled action="store_true" default=True`，永远无法关闭 | 统一由配置/`--no-rag` 控制 |
| 6 | `rag/vector_store.py` | 用 `pickle` 持久化 FAISS 索引（反序列化即任意代码执行）；索引与文档数量错位时静默返回错文档 | 改为 `manifest.json + documents.jsonl + vectors.npy`，加载时强校验维度/条数 |
| 7 | `scripts/build_knowledge_base.py` | 新建索引时直接覆盖，无法增量更新；重复导入会产生重复条目 | 按内容哈希去重，支持增量 upsert |
| 8 | `configs/*.yaml` | `dataset: train` 但从不生成 `dataset_info.json`，LLaMA-Factory 实际找不到数据集 | 数据准备脚本生成 `dataset_info.json`，配置改用 `medvlm_train` |
| 9 | `utils/dicom_handler.py` | 把 `PatientName/PatientID` 等 PHI 读入内存并随元数据返回，没有任何脱敏 | 去标识化（PHI + 私有标签），CLI 可导出脱敏副本 |
| 10 | 全项目 | 入口是 4 个脚本 + 环境变量 + `sys.path` 拼接，`uvicorn "api:app"` 依赖当前工作目录 | 统一的 `medvlm` CLI + `Settings`（默认值 < YAML < 环境变量） |
| 11 | 全项目 | 音频/视频/多帧 DICOM、超大图、非图像文件均无输入校验 | 体积/像素/格式三重校验，超大图等比降采样 |
| 12 | `README.md` / 技术文档 | 「BLEU 0.35-0.45」「检索准确率 85%+」「<50ms」均无来源；Docker 章节引用了不存在的 Dockerfile | 删除未经验证的指标，改为可复现的评估流程与真实测量口径 |

### 新增能力

- **离线可跑**：`hashing` 向量后端（NumPy 实现，含中文单字/二字切分 + 停用词 + 混合检索），无需下载 embedding 模型。
- **mock 后端**：无 GPU 也能验证 API、RAG、评估与 UI 链路，输出显著标注「非真实推理」。
- **混合检索**：向量余弦 + 词面覆盖率加权（`rag.hybrid_alpha`），短查询阈值更稳。
- **安全护栏**：免责声明、危险信号提示、参考资料提示注入防护、输出长度上限。
- **DICOM**：窗宽窗位预设（脑窗/肺窗/骨窗…）+ 去标识化 + 脱敏副本导出。
- **评估**：中文可用的 BLEU/ROUGE-L/实体召回（含否定词处理）、分组对比、JSON+Markdown 报告。
- **工程化**：`pyproject.toml`（可选 extras）、pytest 测试套件、GitHub Actions、Docker/Compose、Makefile、`.env.example`。

### 移除 / 归档

- 删除重复实现：`model_loader_backup.py`、`model_loader_simple.py`、`gradio_app.py`（与 `rag_gradio_app.py` 重复）、`auto_test.py`、`interactive_test.py`、`scripts/test_rag.py`、`scripts/quick_test.py`、`setup.sh`。
- 旧版 36KB 技术文档与快速开始移入 `docs/archive/`，保留历史但不再维护（其中含未经验证的性能数字）。
- `requirements.txt` 由 `pyproject.toml` 取代，避免两处依赖声明漂移。
