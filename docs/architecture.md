# 架构与设计取舍

本文记录「为什么是这样写」，而不是复述代码。想快速上手请看 [README](../README.md)。

## 1. 分层

```
config  ──►  factory  ──►  pipeline  ──►  server / cli / ui
                │             ▲
                ├── models ───┘
                └── rag ──────┘
```

* **config**：唯一配置来源（dataclass + YAML + 环境变量）。没有任何模块自己读 `os.environ`。
* **factory**：把配置变成对象图；测试可以只替换其中一层。
* **pipeline**：业务主流程，不知道 HTTP 的存在；CLI、API、Gradio、评估都调用它。
* **server / cli / ui**：只做输入输出编排、错误码映射与展示。

这样做的直接收益：`tests/test_pipeline.py` 不需要启动服务或加载模型，就能覆盖 RAG 开关、
参数钳制、危险信号、免责声明这些最容易被改坏的行为。

## 2. 配置优先级

默认值 → YAML（`--config`）→ 环境变量（`MEDVLM_<SECTION>_<FIELD>`）。

选择这种「显式三层」而不是 `pydantic-settings` 自动绑定，是因为：

* 旧版项目同时存在 `MODEL_PATH`、`LOAD_IN_4BIT`、`--rag_enabled`、`--rag_store` 等
  命名不一致的入口，排查问题时无法确认生效值；
* 显式合并便于在 `/models/info`、日志和测试里精确断言；
* 未知配置项直接报错，避免拼写错误被静默忽略。

旧变量名（`MODEL_PATH` 等）保留映射，见 `config.ENV_OVERRIDES`。

## 3. 检索：为什么不是单纯的 FAISS + 余弦

原实现的问题不是「FAISS 不好」，而是：

1. 索引用 `pickle` 存整个 FAISS 对象——公开项目里反序列化不可信文件等于远程代码执行；
2. 文档与向量分两个文件存，条数不匹配时不会报错，会静默返回**错位的文档**；
3. 纯余弦 + 固定阈值 0.5，在短查询（「这张 CT 有出血吗」）上分数普遍在 0.1-0.3，
   导致要么全过滤、要么放进不相关资料；
4. 知识库重建会覆盖而不是增量更新。

因此 `rag/store.py` 改成：

```
data/index/seed/
├── manifest.json    # 版本、维度、embedder、条数、构建时间
├── documents.jsonl  # 一行一条，可读可 diff
└── vectors.npy      # float32，L2 归一化
```

* 加载时校验 `version / dim / embedder / count`，不一致提示重建而不是继续跑；
* 写入用「临时文件 + rename」，避免半个索引；
* 文档 id 取自内容哈希，重复导入幂等（`add()` 返回新增条数）；
* 检索分数 = `(1-α)·余弦 + α·IDF 加权词面覆盖率`，`α` 由 `rag.hybrid_alpha` 控制。
  覆盖率只奖励“有区分度”的命中：`征象/显示/表现` 这类报告套话在停用表里，
  二字词必须相邻且两侧都不是停用字；知识库里不存在的词按中位 IDF 计入分母，
  避免长问句被无关词稀释成“看起来都相关”。
* manifest 里记录 `tokenizer` 版本：分词规则一改就必须重建索引，否则向量与查询不同分布。

规模上限：NumPy 全量矩阵乘法适合几万条以内。再大应换 FAISS/HNSW，`VectorStore` 的
`add/search/save/load` 接口保持不变即可。

## 4. 为什么默认 embedding 是 `hashing`

为了「克隆即跑」：`sentence-transformers` 首次使用要下载几百 MB 权重，CI 与评审机器上
经常不可用。`HashingEmbedder` 是纯 NumPy 的确定性实现：

* 中文单字 + 相邻二字、英文词、数字；
* 去停用词，二字权重高于单字；
* 带符号哈希（signed hashing）→ 冲突在期望上相互抵消；
* sqrt-TF + L2 归一化。

代价是对同义改写不敏感（「脑溢血」≠「脑出血」）。生产或论文场景请换
`BAAI/bge-*`：`--embedding-model BAAI/bge-small-zh-v1.5`。索引会记录 embedder 名称，
切换后必须 `--rebuild`，否则启动时直接报错。

## 5. 生成与并发

* HF `generate` 是同步阻塞调用。API 里用 `run_in_threadpool` 执行，避免卡住事件循环；
* `threading.BoundedSemaphore(server.concurrency)` 限制同时进行的生成数，超时返回 429，
  而不是把显存打爆；
* `QwenVLModel` 内部再加一把锁：同一模型实例上的并发 `generate` 会争抢 KV cache；
* `use_rag` 是**请求参数**，不再是共享对象上的可变状态。

## 6. 输入处理

`imaging.decode_image` 的校验顺序有意如此：

1. 字节数上限（避免读入巨大文件）；
2. `Image.open` 只读文件头，先拿格式与尺寸；
3. 像素数超限则等比降采样，而不是直接拒绝（临床影像动辄 3000×3000）；
4. `verify()` 后重新打开再 `load()`（PIL 的 `verify` 会使对象不可用）；
5. `exif_transpose` 纠正手机拍摄方向；
6. 统一转 RGB。

DICOM 走 `medvlm/dicom.py`：pydicom 可选；去标识化删除 PHI 标签与全部私有标签，
返回**被删除的字段名**（不含值）用于审计日志。多帧仅取第一帧，这是已知限制。

## 7. 安全护栏

见 [safety.md](safety.md)。代码上只有三件事：

* `safety.append_disclaimer`：幂等追加免责声明；
* `safety.detect_risk_flags` + `build_safety_footer`：危险信号必须出现在结果正文里，
  而不是埋在元数据字段；
* `rag.engine.SYSTEM_INSTRUCTIONS`：把参考资料标注为数据；限制输出结构；禁止确定性诊断、
  禁止剂量建议。

护栏是规则，不是保证。它降低「输出被误读为诊断」的概率，不提供任何合规认证。

## 8. 测试策略

* 全部测试跑在 `mock` 后端 + 临时索引上：**无 GPU、无网络、无模型权重**；
* 关键是回归测试而非覆盖率数字：RAG 开关不串扰、中文 BLEU 非零、索引错位报错、
  401/413/422/429/503 映射、否定词不误计实体；
* 需要 `python-multipart` 的表单链路在没有该包时自动跳过，并另有一条降级测试；
* 不测「模型答得对不对」——那属于评估（`medvlm evaluate`），不属于单元测试。

## 9. 扩展点

| 想加什么 | 改哪里 |
| --- | --- |
| 新模型后端（InternVL / vLLM / 远程 HTTP） | 实现 `models/base.py` 的 `VisionLanguageModel`，在 `models/__init__.py` 注册 |
| 新向量后端（FAISS / pgvector） | 保持 `VectorStore` 的 `add/search/save/load` 语义 |
| 新知识库格式 | 在 `rag/kb.py` 的 `load_documents` 增加分支 |
| 新指标 | `evaluate/metrics.py` + `evaluate/benchmark.py` 的 `run_benchmark` |
| 新部署形态 | `server/app.py` 的 `create_app` 已经支持注入现成的 `pipeline` |

## 10. 没有做的事（以及为什么）

* **没有塞进 vLLM**：本地 `transformers` 足够验证链路；vLLM 会引入新的版本约束，
  等真正需要吞吐时再作为独立后端加入。
* **没有做多卡 / 分布式**：单实例单模型是当前最清晰的边界。
* **没有做「自动医学审核」**：任何自动审核都不能替代医师签名，宁可显式留白。
* **没有保留旧脚本的兼容层**：双入口会让配置和行为再次分叉；旧文档已归档，迁移路径写在
  [CHANGELOG](../CHANGELOG.md)。
