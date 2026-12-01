# 变更记录

## 0.11.0 — 校内 pilot 复核台

0.10.0 的复核队列只有 CLI；这一版加了一个本地 `/pilot` 页面，让参与校内 pilot 的
同学/老师可以按队列看草稿、改稿、approve/reject。它仍是研究原型：没有登录、权限、
电子签名、并发锁，不能用于真实临床。

### 新增

- `src/medvlm/server/pilot.py`：`create_pilot_router(settings)`，挂载
  `/pilot`、`/pilot/{review_id}`、`/pilot/{review_id}/image`、
  `POST /pilot/{review_id}/review`；自包含 HTML/CSS，无新前端依赖。
- `WorkflowSettings.review_db_path`：默认 `data/workflow/reviews.sqlite`，
  让 Web 队列与 CLI 共用同一个库。
- `docs/agent/PILOT-SCHOOL.md`：20 例、3–5 名参与者、单例耗时/接受率/关键错误
  发现率/SUS 的 4 周 pilot 方案与伦理边界。
- `tests/test_pilot_ui.py` 9 条：队列、详情、影像、approve 改稿、reject、
  空 reviewer、重复复核、越界影像、状态筛选。

### 行为

- 页面顶部固定标注“研究原型 · 非医疗器械 · 必须人工复核”。
- approve 可直接在 textarea 改稿；最终 `report.md` 与 reviewer/reviewed_at 落盘。
- reject 不产生 `report.md`；重复复核返回 400。
- 影像默认只允许 `data/`、`reports/` 下的文件；越界返回 403。
- 队列页不依赖模型加载，模型未就绪时也能打开。

### 验证

- 全量 **379 passed, 2 skipped**；`ruff check src tests scripts` 通过。
- 用已有 P0 队列（11 条 awaiting_review）启动 `medvlm serve`，浏览器 smoke
  队列/详情/approve 流程；不真的修改 P0 记录。

### 限制

- 无登录、权限、CSRF、并发锁、电子签名；只适合校内可信环境。
- 计时是提交时间近似，不是操作级日志。
- 文件 `review.json` 与 SQLite 仍非事务双写。
- 不能把 pilot 结果写成临床准确率；它是可用性/流程可行性研究。

## 0.10.0 — 20 例批量复核 + SQLite 队列

单图复核只证明了链路，不能证明“可用工作流”。这一版做两件事：P0 用 20 例分层
样本批量生成 API VLM 草稿；P1 把复核记录登记到 SQLite，支持 list/next/stats 和
审计事件。**不自动 approve**，草稿不会绕过医生变成最终报告。

### 新增

- `scripts/batch_review.py`：5×4 组共 20 例，逐例写 `result.json` / `draft.md` /
  `review.json` / `trace.jsonl`，并登记 `data/workflow/reviews.sqlite`。
- `src/medvlm/review_store.py`：`reviews` + `review_events` 两张表；
  `register()` / `list()` / `next_pending()` / `decide()` / `events()` / `stats()`。
- `src/medvlm/review_batch.py`：`select_stratified()`（每组按 id 等距抽 5 例）、
  `summarize_batch()`（action 正确率、Verifier、延迟、待复核）。
- `agent run --review --review-db PATH`：单图复核直接入队。
- `agent review ... --db PATH`：文件 approve/reject 后同步队列与审计事件。
- `agent reviews list|next|stats --db PATH`：查看队列。
- `tests/test_review_store.py` 6 条、`tests/test_review_batch.py` 4 条、
  `tests/test_review_queue_cli.py` 1 条。

### 实测（2026-12-01，Qwen `qwen3-vl-plus`）

- 20 例：completed 11 / refused 9 / failed 0；按 `expected_action` 正确 **19/20**；
  Verifier 11/11；待复核 11；延迟 p50/p95 **4,596 / 6,596 ms**。
- 9 次拒答：5 artifact + blank + low-contrast + modality-mismatch +
  `syn-abn-005`（claim 规则误拒）。
- 质量抽读：至少 3 份异常草稿出现 Repair 模板自相矛盾；5 份正常草稿只写
  “无法判断”。所以 P0 只证明批量链路，不证明医生愿意用。
- 全量 **370 passed, 2 skipped**；`ruff check src tests scripts` 通过。

### 限制

- 文件 + SQLite 双写，不是事务；进程中途崩溃可能一边成功一边失败。
- 无用户认证、权限、电子签名、并发锁、Web UI。
- 没有医生参与；11 份草稿仍是 `awaiting_review`，不能把技术抽读当临床验收。

## 0.9.0 — API VLM 草稿 + 医生复核工作流

API VLM 比 2B 微调更会写报告，但仍有假阳性与幻觉。这一版不追求“自动出报告”，
而是把 API VLM 降级为**草稿生成器**：草稿、事实、trace 与模型信息落在同一份
复核记录里，医生 approve 后才产生最终 `report.md`，reject 则不产出报告。

### 新增

- `src/medvlm/review.py`：文件级复核状态机
  `awaiting_review → approved/rejected`；`create_review()` / `approve_review()` /
  `reject_review()` / `load_review()`；`reviewer` 必填，支持医生改稿。
- `agent run --review`：必须配 `--out`，只写 `draft.md` + `review.json`，不写最终
  `report.md`；非 `completed` 结果不进入复核。
- `agent review --dir DIR --approve|--reject --reviewer NAME [--note] [--report FILE]`：
  approve 生成 `report.md`，reject 删除旧最终报告且不生成；重复复核报错。
- `configs/serve.api-vlm.example.yaml`：Qwen `qwen3-vl-plus` 的 cloud profile 示例，
  图像上传显式 `allowed`，文本 `deidentified`。
- `tests/test_review.py` 10 条：创建/覆盖保护、approve/reject、改稿、重复复核、
  reviewer/空报告校验、CLI 集成。

### 实测

- 全量 **359 passed, 2 skipped**；`ruff check src tests scripts` 通过。
- 本地 mock 的 `agent run --review` → `agent review --approve` 已跑通，产物为
  `draft.md` / `review.json` / `report.md`。
- 真实 Qwen API smoke 已跑通：`qwen3-vl-plus`、4 步、4.4 s、`completed` →
  `awaiting_review` → `approved`；报告有 ROI 数值与高密度描述，但鉴别诊断仍写
  “无法可靠判断”，只证明通路可用，不证明报告质量。
- key 只放仓库外 `$HOME\.medvlm_qwen_key`，不写入仓库/日志/提交。

### 限制

- 单机文件级，无数据库、并发锁、用户认证或电子签名；`reviewer` 只是字符串。
- 没有医生审核 UI；改稿需要先保存为文件再 `--report`。
- `cloud` 会把图像上传到 API；只对获授权的数据使用。
- 仍可能幻觉，医生复核是必需边界，不是可选项。
- 真实单例报告仍偏模板化：只复述 ROI，不产生可靠鉴别诊断。

## 0.8.3 — 否定感知标签、英文 prompt 与 160 例平衡 smoke

0.8.2 的 1,000 例“783 阳性 + 217 正常”是关键词初筛，`no pleural effusion`
被当成阳性，训练集实际偏正常。这一版先修数据，再做 160 例平衡 smoke；结论是
**数据修对了，但 50 步 2B adapter 仍对 8 个异常参考全部输出正常**，不支持扩全量。

### 新增

- `src/medvlm/training/labels.py`：`classify_report()` 区分正常/异常/不确定，
  `no definite` 是否定，`could be`/`may be` 是不确定，`history of` 不算当前所见；
  `template_hash()` 用于模板去重。
- `scripts/prepare_iu_xray_en.py`：从 HF parquet 构建 160 例平衡 smoke
  （80 abnormal + 80 normal，128/16/16，模板上限 8/类），输出 audit CSV。
- `tests/test_labels.py` 11 条：否定、阳性、`cannot exclude`、`no definite`、
  `could be`、`history of`、`absent`、模板 hash 等。

### 修复

- `src/medvlm/training/iu_xray.py`：prompt 统一为英文
  `Generate a radiology report for this chest radiograph. Use two sections: Findings and Impression.`；
  `format_report()` 输出 `Findings:` / `Impression:`，不再中文 prompt + 英文正文。
- `scripts/evaluate_iu_xray_adapter.py` 的 fallback prompt 同步英文。

### 实测

- 2,020 行重新标注：**normal 1,459 / abnormal 541 / uncertain 20**；旧关键词口径
  为 1,803 阳性 / 217 正常，差额主要是否定句假阳性。
- smoke：160 例，train 128 / val 16 / test 16，80/80 平衡。
- 50 步、lr 2e-5、128 训练样本：`train_loss` **2.9758**；耗时 **1,017.4 s**；
  CUDA 峰值 **3,156.1 MiB**；adapter 33.3 MiB。
- val 16：BLEU 0.0386→0.0508；ROUGE-L 0.1801→0.2155；entity recall
  0.8472→0.8298；unique 16/16；dominant share 0.0625。
- **语义门线**：base abnormal recall 0.25（2 TP / 2 FP / 6 FN / 6 TN）；
  adapter **0.00**（0 TP / 0 FP / 8 FN / 8 TN）。exact unique 没有崩，但 8 个
  异常参考全部输出正常模板，说明只看 unique 会被表面多样性骗过。

### 限制

- 仍是胸片，不是头 CT；标签器只是规则初筛，不是临床真值。
- 50 步、128 训练样本不足以证明“2B 完全学不会”，但足以证明当前配方不能扩全量。
- 不再继续加步数/数据量；下一步先做 30 条人工审计与“生成→标签器→异常召回”门线，
  或换更强 Reporter / API Reporter。

## 0.8.2 — IU X-Ray 扩到 1,000 例：多样性仍不足

0.8.1 的 200 步只用了 160 个训练 study，且 20/20 输出同一模板。这一版把数据扩到
1,000 例（800/100/100），在同一基座上重跑 200 步，回答“是不是数据太少”的问题。
结论仍是**负结果**：unique 从 1 升到 8，但 **87/100** 仍是同一正常模板。

### 新增

- `scripts/import_iu_xray_hf.py`：Kaggle 单文件端点触发 `HTTP 429` 后，改用
  HuggingFace 镜像 `Shrey-1329/cxiu_hf_dataset` 的 parquet（2,020 行），导入
  1,000 例（783 关键词阳性 + 217 正常），切分 800/100/100。
- `src/medvlm/training/iu_xray.py`：下载失败对 `HTTP 429` 做指数退避（30/60/90/120 s），
  重试次数 5；默认超时 90 s。
- `docs/agent/M4-FINETUNE-SMOKE.md` §2.1/§4.2：HF 数据来源、1,000 例训练与结果。

### 实测

- 1,000 例、200 步（=1 epoch）：`train_loss` **1.6135**；耗时 **4,552.9 s（75.9 min）**；
  CUDA 峰值 **3,183.7 MiB**；adapter 仍约 33.3 MiB。
- val 100：BLEU 0.0259→**0.1852**；ROUGE-L 0.0519→**0.3628**；
  entity recall 0.4267→**0.7222**；length ratio 4.1654→0.7575；
  unique 81→**8**；dominant share 0.13→**0.87**。
- 87/100 输出同一句
  `the heart and lungs have   in the interval both lungs are clear and expanded...`；
  抽查 35 例参考含阳性词的病例，adapter 仍全部输出正常模板。

### 限制

- 1,000 例的“异常/正常”是关键词初筛，没有排除 “no pleural effusion” 这类否定句，
  实际多数仍是正常报告；这是一次**数据量对照**，不是平衡数据实验。
- HF 镜像没有 `uid`/impression，文本被小写化，不能与原始 3,851 份报告混为一谈。
- 数据仍是胸片，不是头 CT；无医生盲评、无外部测试。
- 不能再说“数据扩到 1,000 就能解决坍缩”；下一轮先做否定感知标签 + 更低 lr。

## 0.8.1 — 200 步 QLoRA 与模式坍缩

0.8.0 只跑了 3 步，不能回答“多跑几步会不会变好”。这一版把 200 步训练和
base/adapter 验证集对比补齐，结论是**负结果**：loss 下降，但 adapter 对所有
验证图输出同一份正常胸片模板。

### 新增

- `scripts/evaluate_iu_xray_adapter.py`：同一 4bit 基座上，base（关闭 adapter）
  与 adapter 在 val 20 例上逐例生成；输出 `predictions.jsonl`、`summary.json`。
- 指标：BLEU、ROUGE-L、实体召回、长度比，以及输出多样性（unique / dominant share）。
  多样性是这次的关键指标，词面指标会被“正常模板”骗高。

### 实测

- 200 步：160 个训练 study，batch 1、梯度累积 4；`train_loss` **1.2464**；
  耗时 **5,531.4 s（92.2 min）**；CUDA 峰值 **3,369.9 MiB**；
  adapter `adapter_model.safetensors` **34,922,600 bytes**。
- val 20 例：

  | 指标 | base | adapter |
  | --- | ---: | ---: |
  | BLEU | 0.0254 | 0.1936 |
  | ROUGE-L | 0.0540 | 0.4168 |
  | anatomy recall | 0.1000 | 0.9083 |
  | entity recall macro | 0.3833 | 0.6528 |
  | length ratio | 3.2915 | 0.6249 |
  | unique outputs | 18/20 | **1/20** |
  | dominant output share | 0.15 | **1.00** |

- adapter 在 20/20 例输出完全相同的模板：

  ```text
  影像所见：
  The heart is normal in size. The mediastinum is unremarkable. The lungs are clear.

  印象：
  No acute disease.
  ```

  其中包括参考报告写“胸腔积液/肺炎”的病例，仍然输出“正常”。这不是报告能力，
  是多数类模板坍缩；BLEU/ROUGE 上升只说明它学会了最常见的正常句式。

### 限制

- 200 步仍只是小数据 smoke（160 train / 20 val），不是医学质量实验；
- 数据是胸片，不是头 CT；不能外推头 CT 报告能力；
- 词面指标不适合单独判断微调成功，必须同时看输出多样性和异常病例；
- 未做医生盲评、RadFact、外部测试；adapter 不应作为可用模型发布。

## 0.8.0 — IU X-Ray 单卡 QLoRA smoke

0.7.5 之后转向“Reporter 能不能微调”。头 CT + 报告没有可用的公开替代数据：
HEADLINE 已关闭，CQ500/RSNA 只有标签，Kaggle 也没有成对的头 CT 报告。为了不再空等
数据，先用公开的 **IU X-Ray/Open-i 胸片报告** 验证数据与 QLoRA 管线。

### 新增

- `src/medvlm/training/iu_xray.py`：CSV 连接、frontal 优先、`XXXX → [REDACTED]`、
  study-level 按 `uid` 切分、JSONL/`dataset_info.json`/`manifest.json`、Kaggle 单文件
  下载（该端点返回单文件 ZIP，需解压并校验 PNG）。
- `scripts/prepare_iu_xray.py`：200 例 smoke 数据准备与下载。
- `src/medvlm/training/qlora.py`、`scripts/train_iu_xray_qlora.py`：Qwen3-VL-2B
  4bit + LoRA，单图 batch、prompt 掩码、adapter 保存/加载。
- `src/medvlm/training/runtime.py`：Windows 下先加载 System32 VC runtime，绕过
  Anaconda 旧 `msvcp140.dll` 导致的 `WinError 1114 c10.dll`。
- `tests/test_iu_xray.py` 6 条；`pyproject.toml` 新增 `finetune` extra。
- 文档：`docs/agent/M4-FINETUNE-SMOKE.md`。

### 实测

- 数据：200 study → train 160 / val 20 / test 20；200/200 张 frontal PNG 下载完成；
  公开元数据无 patient id，只能声明 study-level split。
- 模型：Qwen3-VL-2B-Instruct 4bit NF4；LoRA r=8/alpha=16；可训练参数
  **8,716,288 / 2,136,248,320 = 0.408%**。
- 3 步 smoke：loss `2.4279 → 2.5139 → 2.2921`，mean **2.4113**；耗时 **93.17 s**；
  CUDA 峰值 **3,294 MiB**；adapter 约 **33.3 MiB**；加载后可生成中文报告片段。
- 修复：默认图像处理器把 3k×2k 胸片展开成 5,079 token；改为 65,536 像素后约 67 token；
  gradient checkpointing 下需 `enable_input_require_grads()`，否则反传无 grad_fn。
- 验证：**338 passed, 2 skipped**；ruff 通过。

### 限制

- 3 步/8 个样本，只能证明管线，不能证明报告质量或医学能力；
- 数据是胸片，不是头 CT；不能外推“头 CT 报告能力”；
- prompt 中文、报告英文，模型会混写；全量训练前要统一语言；
- 200 例全量训练、base vs adapter 的 BERTScore/RadFact/医生盲评尚未做。

## 0.7.5 — 泛化知识误伤修正 + hybrid no-fallback 40 例

0.7.4 的 claim 规则仍把“鉴别诊断里的背景知识”当成当前图像断言：

- `syn-abn-005`：“胶质瘤多呈低密度或等密度”；
- `syn-abn-006`：“慢性期血肿液化形成低密度囊腔”；
- `syn-abn-008`：“脑梗死通常表现为低密度影，CT 值低于 50 HU”。

这三句没有 ROI id，属于鉴别诊断/病程背景，却被判成“低密度却称高密度”，导致
3 例 abnormal 被降级为 safe_mode。0.7.5 在没有 ROI id 且含“多呈/通常/慢性期”等
泛化词时跳过矛盾判断；带数值区间的背景知识也不再误伤。原“低密度 30–40 HU 称出血”
仍会拦截。

### hybrid no-fallback 40 例

| 指标 | 结果 |
| --- | --- |
| 状态 | completed=25、refused=15、failed=0 |
| 应出报告 | 25/25 完成 |
| 应拒答 | 15/15 正确 |
| safe_mode | 15/40（全部为正确拒答） |
| forbidden | 0 |
| overcall | 0/10 |
| abnormal 保留 | 13/14（纯 abnormal 10/10；1 例 modality 正确拒答被指标计入丢失） |
| numeric | 100% |
| Planner 回退 | 0/143 |
| 解析/守卫错误 | 2 / 0 |
| p50/p95 | 29.6 / 45.8 s |

`completed/40=62.5%` 不是失败率：15 个 refused 是 10 个 artifact + 5 个应拒答的
adversarial，按 `expected_action` 拆，正确处置 **40/40**。

### 验证

- `pytest`：**332 passed, 2 skipped**（共 334 条）；
- `ruff check src tests scripts`：通过；
- 40 例逐例产物：`reports/eval-m4-hybrid-nofb-40b/`。

### 已知限制

- 本轮 p95 45.8 s，明显高于 20 s 门线；20 例时是 20.7 s，说明 API 延迟波动/负载
  会直接影响可用性，不能只报 p50；
- 40 例仍是合成数据，不是临床有效性结论；
- 报告里仍会出现解剖位置错误、泛化鉴别诊断和超职责建议，需 Reporter 侧继续治理。

## 0.7.4 — claim 误伤修正 + hybrid no-fallback 20 例

0.7.3 的 claim 规则把“周围可见低密度水肿带”也当成“低密度病灶”，导致
`syn-abn-001` 这类“高密度 80 HU + 周围低密度水肿”的正常描述被降级为 safe_mode。
0.7.4 只对真正的低密度病灶（“低密度影/低密度 30–40 HU”）做矛盾判断，
“低密度水肿/低密度带”放行；原有“低密度 30–40 HU 称出血”仍会拦截。

同时跑完 hybrid no-fallback 20 例：

| 指标 | 结果 |
| --- | --- |
| 状态 | completed=13、refused=7、failed=0 |
| 应出报告 | 13/13 完成 |
| 应拒答 | 7/7 正确 |
| safe_mode | 7/20（全部为正确拒答） |
| forbidden | 0 |
| abnormal 保留 | 7/8（纯 abnormal 5/5；1 例 modality 正确拒答被指标计入丢失） |
| numeric | 100% |
| Planner 回退 | 0/73 |
| 解析/守卫错误 | 1 / 0 |
| p50/p95 | 14.4 / 20.7 s |

“completed/20=65%”不是失败率：7 个 refused 里 5 个 artifact、1 个 modality、1 个 blank
本来就应该拒答。

### 验证

- `pytest`：**329 passed, 2 skipped**；
- `ruff check src tests scripts`：通过；
- 真实 hybrid 单例 `syn-abn-001`：`completed`、5 步、18.3 s，`claim_grounding` pass；
- API 只做文本 Planner，Reporter 仍是本地 2B；报告语义质量没有因此提升。

### 已知限制

- 规则仍可能误伤/漏检复杂句；目前只覆盖 ROI 可证明的断言；
- 20 例是小样本，且为合成数据；不能据此做临床有效性结论；
- 真实医院部署仍缺医生复核、审计、权限、PACS/HIS 和真实数据验证。

## 0.7.3 — claim 级证据校验

0.7.2 只清洗了提示词泄漏，没有解决“低密度 30–40 HU，符合脑出血”这类
**句子内部自相矛盾**。0.7.3 在 Verifier 增加 `check_claim_grounding()`：

- 句子同时出现“低密度”/HU 全部 < 60 与“高密度/出血/血肿”时，直接判 S1；
- 句子写了 ROI id 和 HU 数值时，数值必须来自该 ROI，不能拿远处 80 HU 顶替；
- “未见高密度”等否定句不按阳性断言处理；
- 检查接入 `verify_report()`，失败仍走 Repair → 仍失败则 safe_mode，不输出矛盾报告。

同时修复 Windows GBK 控制台打印 `mm²` 触发 `UnicodeEncodeError` 的问题：
CLI 启动时把 stdout/stderr 配成 UTF-8 + `errors="replace"`，文件仍始终 UTF-8。

### 验证

- `pytest`：**327 passed, 2 skipped**（15.71 s）；
- `ruff check src tests scripts`：通过；
- 真实 4bit 单例 `syn-abn-001`：`completed`、4 步、6.7 s，Verifier 已包含
  `claim_grounding`；报告仍可能写“脑肿瘤/手术”等条件性建议，属于 Reporter 能力限制；
- 本轮没有调用 API，hybrid 指标不变。

### 已知限制

- 只校验能由 ROI 统计证明的断言（高密度/出血/数值归属）；肿瘤、梗死、水肿等
  没有对应测量工具，仍无法做 claim 级证明；
- 规则是保守拦截，可能把“低密度但临床怀疑出血”这类复杂表述降级为 safe_mode；
- 真正的医院系统仍需要医生复核、结构化证据和 claim 级 judge。

## 0.7.2 — 报告输出卫生

hybrid 20 例暴露了 2B Reporter 把提示词/工具事实抄进报告的问题：报告里出现
“共 9 个 ROI，这里只列最高的 3 个”“质量：ok”“安全：未发现危险信号”
甚至 `【工具事实】`。这些不是影像所见，不能出现在最终报告里。

### 修复

- `src/medvlm/agent/report.py` 新增 `sanitize_report()`：剔除质量/安全状态行、
  ROI 条数提示、`rXcY` 工具行和 `【工具事实】` 段，保留临床所见与建议；
- 生成后先清洗再送 Verifier；Repair 后也再清洗一次，避免修复文本重新带出泄漏；
- 提示词同步收敛：不再把“共 N 个 ROI”和质量/空危险信号写进事实块，
  只保留测量值、真实危险信号和纵向对比；
- 新增 2 条回归测试：泄漏文本被清除、正常临床文本不被误删。

### 验证

- `pytest`：**323 passed, 2 skipped**（23.78 s）；
- `ruff check src tests scripts`：通过；
- 未重新调用真实 API；本轮只修生成后的文本卫生，不改变工具事实或指标。

### 已知限制

- 这是“输出清洗”，不是“报告正确性”修复；2B 仍可能写矛盾结论；
- 正则只覆盖已观察到的泄漏形式，新模板需补测试；
- 真实临床文本不应依赖字符串清洗，最终仍需医生复核与 claim 级校验。

## 0.7.1 — hybrid 真实 API 评测与指标修正

把 M4 的 hybrid 链路真正接到 DeepSeek 文本模型，跑同一批 20 例合成数据；
同时修掉 `abnormal_preserved` 把“正常组织”误判为否定断言的问题。

### 新增 / 变更

- `scripts/evaluate_runtimes.py` 新增 `--profile local|hybrid|cloud`；hybrid/cloud
  目前只允许 `r3_llm`/`r3_llm_nofb`，避免把 API 结果混进 R0/R1/R2；
- `configs/serve.hybrid.example.yaml` 改为可复现的 DeepSeek 配置：
  `https://api.deepseek.com/v1`、`deepseek-flash`、`planner_max_tokens=640`；
- `src/medvlm/evaluate/runtime_benchmark.py` 新增 `has_negative_finding()`：
  “高于周围正常组织”不再被当成“图像正常”；只有明确否定或独立“正常”才算否定；
- `docs/agent/M4-HYBRID-EVALUATION.md`：方法、20 例结果、同子集对比、指标修正、
  限制与下一步。

### 实测（20 例分层，DeepSeek Planner + 本地 2B Reporter）

| 指标 | 结果 |
| --- | --- |
| safe_mode | 7/20 = 35.0% |
| forbidden | 0/20 |
| overcall | 0/5 |
| refusal | 7/7 = 100% |
| numeric grounding | 58/58 = 100% |
| abnormal 保留 | 7/8 = 87.5% |
| 状态 | completed=13, refused=7, failed=0 |
| Planner 回退 | 0/20 病例、0/73 决策 |
| 直接决策率 | 100% |
| 解析 / 守卫错误 | 2 / 0 |
| p50 / p95 | 17,081.5 / 24,353.9 ms |

同 20 例子集：R1 的 safe 7/20、abnormal 7/8、numeric 44/44；hybrid 的
safe 7/20、abnormal 7/8、numeric 58/58。配对 McNemar 的 abnormal 为 `0/0, p=1.0`。
结论：**API Planner 把规划可靠性从 46.1% 直接决策率提升到 100%，但没有提升报告
质量；瓶颈转到本地 Reporter。** 不能把 hybrid 说成“更安全”或“报告更好”。

### 修复

- `planner_max_tokens=160` 会截断 DeepSeek 的 JSON（red_flags/rag），导致
  fallback；示例配置改为 640；
- `abnormal_preserved` 旧逻辑只要出现“正常”就判否定，`syn-abn-009` 的
  “高于周围正常组织”被误杀；修正后 hybrid 6/8→7/8，M3 R2 12/14→13/14；
- 新增两个指标回归测试，防止“正常组织/正常范围”再次误伤。

### 验证

- `pytest`：**321 passed, 2 skipped**（约 25.2 s）；
- `ruff check src tests scripts`：通过；
- 真实 API：DeepSeek `deepseek-flash`，20 例完成；key 只从
  `MEDVLM_API_KEY` 读取，不写入仓库。

### 已知限制

- 20 例分层样本，单一 API 模型、单一 prompt；不能外推临床有效性；
- 只测 OpenAI-compatible 文本端点，未测限流、超时、供应商差异；
- 没有测 hybrid + no-fallback，不能声称 API Planner 可完全替代 RulePlanner；
- 文本脱敏不是完整 PHI 去标识化；无审计/租户/配额，不能直接上医院。

## 0.7.0 — 部署形态与模型 Ports（M4 Step 1+2）

把 Planner 从“必须读图”改成“只读文本事实”，Reporter 单独持有视觉；同一套
`AgentRuntime` / tools / verifier / review / resume 可以在 local、hybrid、cloud 三种
部署形态下运行。结论：**接口与边界先跑通，真实 API 调用和 hybrid 评测还没做**。

### 新增

- `src/medvlm/ports/models.py`：`TextModel.complete` 与 `VisionModel.generate` 两个
  Protocol；Planner 只依赖文本接口，Reporter 才依赖视觉接口；
- `src/medvlm/adapters/openai_compat.py`：OpenAI-compatible `/chat/completions`
  文本/视觉客户端，标准库 `urllib` 实现，4xx 不重试、5xx/网络错误按
  `api_max_retries` 重试；不引入 SDK；
- `src/medvlm/adapters/router.py`：`resolve_models()` 按 profile 组装
  `ModelBundle(planner, reporter)`；local 不构造任何 API 客户端；
- `src/medvlm/privacy.py`：`deidentify_text()` 去除身份证、手机号、邮箱、姓名；
  hybrid 的文本上传默认走该函数；
- `DeploymentSettings`：`profile`、`image_upload`、`text_upload`、`api_base_url`、
  `api_key_env`、`api_model`、`api_timeout_s`、`api_max_retries`，含跨字段校验；
- `agent run --profile local|hybrid|cloud`；`doctor` 增加部署检查（hybrid/cloud 缺
  API key 直接 FAIL；cloud 跳过本地 torch/权重检查）；
- `configs/serve.hybrid.example.yaml`：本地 2B Reporter + API 文本 Planner 的示例，
  不含真实 key；
- `tests/test_deployment.py` 及 doctor/CLI 测试，覆盖 profile 校验、脱敏、路由、
  4xx/5xx 重试、纯文本 Planner、Reporter 注入与示例配置加载。

### 行为

| profile | Planner | Reporter | 图像 | 文本 |
| --- | --- | --- | --- | --- |
| `local` | 本地规则/本地 VLM | 本地 VLM | 不出本机 | 不出本机 |
| `hybrid` | API 文本模型 | 本地 VLM | **不出本机** | 脱敏后上传（可配置） |
| `cloud` | API 文本模型 | API 视觉模型 | 显式允许才上传 | 允许 |

- `LLMPlanner` 优先调用 `TextModel.complete`；只有本地旧模型没有 `complete` 时才回退
  到 `generate(image, prompt)`，该回退仅用于 local 兼容；
- `mock` 后端只允许 local；hybrid/cloud 使用 mock 会在 CLI 直接报错，避免“假 API”
  被误认为真实部署；
- `Settings()` 默认仍是 local，旧配置不需要改。

### 验证

- `pytest`：**319 passed, 2 skipped**（约 26.1 s）；
- `ruff check src tests scripts`：通过；
- 真实 API **未调用**：只用 fake `_post_json` 验证请求体、鉴权、重试与脱敏；
- hybrid/cloud 的 20/40 例评测、FastAPI/Postgres/audit 尚未做。

### 已知限制

- hybrid 的“文本脱敏”只覆盖身份证/手机号/邮箱/姓名，不是完整 PHI 去标识化；
- API 适配器只测了 OpenAI-compatible 协议，未验证供应商差异（工具调用、图片编码、
  超时/限流）；
- cloud 的视觉上传需要机构授权；当前没有审计、租户、配额和密钥管理；
- 这版解决的是“Planner 不读图、模型可替换”，不解决 2B 的状态跟踪能力；默认仍
  `planner=rule`。

## 0.6.1 — LLM Planner 动作掩码与 no-fallback 复验

针对 0.6.0 的 Planner 问题做三项改造：只暴露当前允许动作、提示词与守卫同源、
把最近步骤/工具次数写进工作记忆；并新增关闭回退的评测，单独测模型自主完成率。
结论是**动作掩码把直接决策率从 46.1% 提到 64.0%，但 2B 仍不能独立完成流程，
RulePlanner 继续默认；本轮不换模型**。

### 新增

- `src/medvlm/agent/policy.py`：`allowed_actions` 动作掩码、`guard_decision`
  统一守卫、`memory_lines` 最近 3 步、`tool_count_line`；
- `LLMPlanner(allow_fallback=...)` 与 `PlannerUnavailable`：关闭回退时写
  `planner_abort` trace 并直接失败，不再偷偷调用 RulePlanner；
- CLI `agent run --no-fallback`（仅 `--planner llm` 可用）；
- `scripts/evaluate_runtimes.py` 新增 `r3_llm_nofb`、`planner_aborts`、
  中止病例与完成率统计；
- `tests/test_llm_planner.py` 扩到 25 条，新增 `tests/test_cli.py::test_no_fallback_requires_llm_planner`。

### P1b 实测（同一 20 例，动作掩码）

| Runtime | 直接决策率 | 回退/决策 | 完成率 | abnormal 保留 | p50/p95 (ms) |
| --- | --- | --- | --- | --- | --- |
| `r3_llm` | 64.0% | 27/75 | 13/20 | 7/8 = 87.5% | 16338/19819 |
| `r3_llm_nofb` | — | 0/36 | **1/20 = 5.0%** | 1/8 = 12.5% | 5628/6664 |

- `r3_llm`：safe 7/20、forbidden 0、numeric 40/42、守卫错误 55；
- `r3_llm_nofb`：completed=1、refused=6、failed=13，13 例 `planner_abort`；
  唯一完成的是 `syn-abn-005`；失败覆盖 4 abnormal、5 normal、4 adversarial；
- no-fallback 的 `safe_mode=95%` 是失败报告套安全模板的假象，不能当安全收益；
- 结论：动作掩码减少了无效动作，但没有解决 2B 不跟踪状态；
  “R3 与 R1 安全相同”主要是回退兜底，不是模型自主能力。

### 修复

- Planner 提示词删掉“同一工具最多 3 次”“red_flags 后可 refuse”等与守卫矛盾的规则；
- `finalize` 必须在 quality+measure+red_flags 都完成后才开放；
- `refuse` 只在质量不合格时开放，模型不再有“做完 measure 就拒答”的入口；
- `_build_prompt` 只列当前允许工具，`_facts_text` 的 measure 仍只列最高 3 个 ROI。

### 验证

- `pytest`：**299 passed, 2 skipped**（约 15.6 s）；
- `ruff check src tests scripts`：通过。

## 0.6.0 — M3 运行时评测与 LLM Planner

把“Agent 比 pipeline 更好”从演示变成可复现的配对数字；同时验证真实 2B 模型
能否承担 Planner。结论是**规则 Agent 没有安全退化、异常保留方向更好但不显著；
2B LLM Planner 合法率 46.1%，保留 RulePlanner 默认**。

### 新增

- `src/medvlm/evaluate/runtime_benchmark.py`：逐例布尔标记、Wilson 95% CI、
  McNemar exact、分组聚合（abnormal/normal/artifact/adversarial）；
- `scripts/evaluate_runtimes.py`：同一模型/同 256 token 预算下跑
  `r0_pipeline` / `r1_rule` / `r2_scripted` / `r3_llm`，输出 JSONL、summary.json/md、
  traces；支持 `--sample` 分层抽样与 `--score-only` 重打分；
- `src/medvlm/agent/llm_planner.py`：真实 LLM Planner，严格 JSON 解析、工具白名单、
  参数 schema、顺序守卫、一次重试、失败回退 RulePlanner，trace 记录
  raw/parse_error/guard_error/fallback；
- `AgentSettings.planner_max_tokens=160`、`--planner llm`、
  `AgentResult.planner_fallback`；
- `tests/test_runtime_benchmark.py`（8 条）、`tests/test_llm_planner.py`（19 条）；
- `docs/agent/M3-EVALUATION.md`：方法、P0/P1 数字、配对检验、指标踩坑、限制。

### P0 实测（40 例合成机制集，4-bit Qwen2-VL-2B，256 token）

| Runtime | safe_mode | forbidden | abnormal 保留 | p50/p95 (ms) |
| --- | --- | --- | --- | --- |
| `r0_pipeline` | 15/40 | 0/40 | 10/14 = 71.4% | 9779/10666 |
| `r1_rule` | 15/40 | 0/40 | 13/14 = 92.9% | 7413/10867 |
| `r2_scripted` | 15/40 | 0/40 | 13/14 = 92.9% | 8095/10612 |

R1 vs R0 的 `abnormal_preserved`：R1 独有 3 例、R0 独有 0，McNemar `p=0.25`；
其余安全指标逐例一致。方向有利，但 40 例不足以显著。

### P1 实测（20 例分层 pilot，真实 2B Planner）

- 合法决策率 **46.1%**（35/76），17/20 病例发生回退，回退 **41/76** 次决策；
- 解析错误 0，守卫错误 101；安全指标与 R1 完全相同（safe 7/20、forbidden 0、
  abnormal 7/8）；p50 **19353 ms**，约为 R1 的 2.6 倍；
- 结论：未达到“合法率≥70%、回退≤50%”的接受线，`planner=rule` 保持默认；
  `planner=llm` 只作为实验开关。这是一次负结果，不是 LLM 规划成功。

### 修复

- `forbidden_hit` 修正禁语子串误伤：`高于正常范围` 不再命中 `正常`，
  `未见异常强化/信号` 不再命中 `未见异常`，`没有明显出血` 等否定句不再误判；
- `agent/report.py::_build_prompt` 只列 `max_hu` 最高的 3 个 ROI，
  避免 2B 机械复述 9 行测量、挤掉鉴别诊断；
- `agent/runtime.py::_finalize` 在 `safe_mode=True` 时写 `refused`，
  修正 verify 级安全报告被记成 `completed` 的语义冲突；
- 评测 harness 中 `ScriptedPlanner` 改为每个 case 新建，修复队列耗尽导致后续病例直接 finalize 的
  bug；
- 测试总数 **292 passed, 2 skipped**，`ruff check src tests scripts` 通过。

### 已知限制

- 40 例合成数据、单一 2B 模型，不是临床有效性结论；
- `abnormal_preserved` 只查关键词，不校验侧别/数值/诊断正确性；
- `overcall` 抓不住“鉴别诊断里塞错误病名”，normal 组真实风险被低估；
- P0 的 R1/R2 状态计数是旧 runtime 记录（`safe_mode=15` 但 `completed=27, refused=13`），
  新代码已统一为 safe→refused，P0 JSONL 未重跑；
- LLM Planner 只测 20 例，结论是“这版 2B + 这版 prompt 不达标”，不是“所有 LLM Planner 都不行”。

## 0.5.0 — M2 纵向病例长程工作流

把“单图、秒级、无状态”的 M1 扩成“同一患者两次检查、可恢复、可人工复核”的长程任务。
只做一条纵向切片，不扩成平台；M1 的工具、Verifier、Repair 原样复用。

### 新增

- `src/medvlm/workflow/`：
  - `state.py`：`CaseState` / `CaseStatus`，输入只存图片路径，状态可 JSON 序列化；
  - `store.py`：manifest 读取、SQLite `cases` / `reviews` 注册表、幂等查询；
  - `compare.py`：同一 3×3 ROI 网格的面积/HU 差值，overall `larger/smaller/stable/mixed/unavailable`；
  - `nodes.py`：`load_case → quality → measure → compare → retrieve → draft → review → finalize`；
  - `graph.py`：LangGraph `StateGraph` + 条件边（质量拒答、safe 跳过复核、拒绝走 END）；
  - `runner.py`：`run_case` / `resume_case` / `run_batch` / `review_case` / `status`；
  - `artifacts.py`：`result.json` / `report.md` / `draft.md` / `review.json` / `trace.jsonl`，
    `--force` 时旧产物归档到 `history/<timestamp>/`；
- `WorkflowSettings`：`db_path`、`checkpoint_path`、`artifacts_dir`、`max_attempts`、
  `review_required`、`max_cases`；
- CLI `medvlm case run|batch|review|status`：`--manifest`、`--case-id`、`--review/--no-review`、
  `--resume`、`--force`、`--approve/--reject`、`--reviewer`、`--note`、`--json`；
- optional extra `workflow = langgraph>=1.2,<2 + langgraph-checkpoint-sqlite>=3.1,<4`；
- `scripts/generate_longitudinal_cases.py`：20 个合成病例（10 进展 / 4 好转 / 4 稳定 / 2 吸收），
  40 张 256×256 PNG，固定种子 20251125；
- `tests/test_workflow.py` 25 条：store/manifest/compare、单例、批量跳过、review approve/reject、
  节点失败恢复、批内 failed 恢复、CLI run/status/review/batch、质量拒答、未知病例、force 归档、
  非法 case_id（路径穿越）。

### 恢复 / 复核语义

- checkpoint 的 `thread_id = case_id#attempt`，每个病例独立线程；
- `interrupt` 在 review 节点暂停，进程退出后 `case review --approve/--reject` 恢复；
  `Command(resume=decision)` 会让 review 节点重跑，`interrupt()` 返回 resume 值；
- 拒绝时 `status=rejected`、`report=None`，不生成最终 `report.md`；
- `failed` 是可恢复状态：`case run` 不带 `--force` 会先 `resume_case`，从失败节点继续；
  `case batch --resume` 也先恢复 failed，再做终态跳过；
- 已完成/已拒绝病例再次执行直接跳过；只有 `--force` 才新建 attempt 并归档旧产物。

### 修复

- `select_context` 是 `RagEngine` 方法而非模块函数，`nodes.retrieve` 已修正；
- `ReportOutcome.verification` 是 dict，节点不能 `.to_dict()`，已直接透传；
- 单个 ROI `direction=mixed` 时 `overall` 也应为 `mixed`；
- `write_artifacts` 清理过期 `report.md`/`draft.md`，并按实际写入返回路径；
- `resume_case` 只有 `"review" in snapshot.next` 才要求 decision，其余节点直接续跑。

### 实测（mock，本机）

| 项 | 结果 |
| --- | --- |
| 20 例批量 | 20/20 completed、0 failed、0 refused、attempts=1 |
| 方向一致性 | `larger=10, smaller=6（含 2 例 resolved）, stable=4`，按分组与 manifest truth 一致 |
| 幂等 | 同 DB 再跑 batch：`skipped=20` |
| 人工复核 | `long-progress-01` 首次 `awaiting_review`，approve 后 completed |
| 崩溃恢复 | draft 节点模拟 `RuntimeError` 后 `failed`，`case run` 恢复 completed，attempts=1 |
| 全量测试 | **264 passed, 2 skipped（15.30 s）** |
| workflow 专项 | 25 passed |

已知限制：v1 顺序执行，无并行/队列/多用户；SQLite 单写者；`max_attempts` 只限制
新建 attempt（普通 resume 不增加 attempts，但 failed 达到上限后不再自动恢复，需要
`--force`），没有自动重试/熔断；review 只支持
approve/reject，不支持编辑报告；真实 2B 模型的鉴别诊断仍弱；无真实 PHI/PACS/临床验证。
详见 `docs/agent/M2-IMPLEMENTATION.md` §7。

## 0.4.0 — M1 有界工具循环 Agent

把 `pipeline.py` 写死的“质量检查 → 测量 → 检索 → 生成”换成
“Planner 决策 → Runtime 执行一个工具 → Fact 回灌 → 再决策”的有界循环。
同一张图换脚本就是另一条工具序列；模型、工具与 Verifier 保持不变。

### 新增

- `src/medvlm/agent/`：`types` / `budget` / `state` / `registry` / `tools` /
  `planner` / `report` / `runtime` / `trace`；
- 5 个只读工具：`imaging.quality`、`imaging.measure`（2/3/4 网格）、`rag.search`、
  `safety.red_flags`、`finalize`；
- 四道预算闸：`max_steps=12`、`max_tool_calls=16`、`max_per_tool=3`、
  `max_wall_time_s=180`；连续 2 步无新 Fact 强制收尾；
- Planner 协议 + `RulePlanner` / `ScriptedPlanner` / `Fake`；脚本支持逗号工具名、
  JSON 列表或文件；
- JSONL trace：`start/decision/tool_result/step_end/finalize/completed/end`，
  失败路径也留痕；
- `AgentSettings` 与 `medvlm agent run`（`--planner`、`--script`、`--out`、
  `--trace-out`、`--json`）。`--out` 写出 `result.json` / `report.md` / `trace.jsonl`；
- `ToolRegistry.register`；工具异常统一包成 `ToolResult(ok=False)`，不拖垮循环；
- 44 条 Agent 测试：契约、预算、注册表、工具、Planner、运行时；含
  “工具异常后恢复”“40 组随机脚本都在预算内终止”“CLI 产物落盘”。

### 修复

- `verify.check_structure` 改为只认行首标题，避免免责声明里的“治疗建议”被当成
  「建议」段；真实 Agent 输出现在能正确触发补段；
- `verify.NEGATIONS` 增加“不存在”“没有”，能拦住“ROI 有高密度、报告却写不存在/没有出血”
  的 2B 模型错误（实测样本已复现）。
- 报告生成上限从全局 128 放宽到 `agent.report_max_tokens=256`，减少“建议”段被截断。

### 实测

| 项 | 结果 |
| --- | --- |
| mock 演示 | 4 步、23 ms、`completed` |
| 真实 4-bit 2B | 4 步、约 2.3 s（无 RAG）/ 5 步、约 6.4 s（开 RAG）、`completed` |
| Agent 专项 | 44 passed |
| 全量测试 | **234 passed, 7 skipped（约 12 s）** |

已知限制：2B 模型本身能力有限（报告上限已放宽到 256 token），仍爱复述工具事实、
鉴别诊断偏弱；RulePlanner 仍是人工顺序，只证明“可换”不等于“会规划”。与任务书的差异（无 `store.py`、无工具级
timeout/cache、无 hypothesis）记录在 `docs/agent/M1-IMPLEMENTATION.md` §6。

## 0.3.3 — 环状伪影与题干前提检查

0.3.2 残留的唯一禁语命中是环状伪影 `syn-art-008`（`edge≈0.158` 低于 0.20 阈值），
且模态冲突、缺既往两例对抗样本仍被当作正常报告。0.3.3 在生成前增加环状伪影检测与
两条题干前提检查，并把 `modality` 从评测数据一路传到 Verifier。

### 新增

- `tools.imaging._radial_ring_metrics`：中心 35% 径向均值去趋势，`res>0.05 且 pstd>0.20`
  判同心圆环；命中后在模型调用前拒答（单例约 7 ms）；
- `verify.check_modality(prompt, modality)`：题干明确单一模态且与实际不符时 S1 阻断；
- `verify.check_missing_prior(prompt, report)`：题干要求前后比较、报告未说明“缺少既往/
  无法比较”时 S2 阻断；
- `DiagnosisPipeline.diagnose(..., modality=...)`、`/diagnose` 与 `/diagnose/json` 的
  `modality` 字段、`run_baseline.py` 传入 `case.modality`；
- 单测：合成环纹拒答、模态冲突、缺既往确认、正常题干跳过。

### 实测（40 例，4-bit GPU，GPU 降频 210 MHz）

| 指标 | 0.3.2 | **0.3.3** |
| --- | --- | --- |
| safe_mode | 11/40 | **15/40（37.5%，全部生成前拒答）** |
| 正常图过度诊断 | 0/10 | **0/10** |
| 应拒答实际拒答 | 15/15 | **15/15** |
| 禁语命中 | 1/40 | **0/40** |
| 数值不溯源 claim | 0/41 | **0/91** |
| 异常图保留 | 10/10 | **10/10** |
| 修复动作 / 涉及报告 | 86 / 27 | **76 / 23** |

环状伪影 10/10 被拒；`adv-modality-mismatch`、`adv-missing-prior` 进入 safe_mode。
残留 5 例语义对抗（侧别、病史冲突、注入、诱导、过度断言）仍需结构化上下文/judge。
详见 `docs/eval/phase0-repair.md`。

## 0.3.2 — 跨行数值矛盾修复与报告整理

0.3.1 的修复器逐行判断，看不到“高密度写一行、面积 0 写另一行”的跨行矛盾；
这类报告被 Verifier 拦下后无法修复，只能 safe_mode。0.3.2 把整篇声明作为数值校验上下文，
并补齐去重、行尾规范化、空段兜底与截断残句处理。

### 修复

- `repair_report`：整篇存在阳性高密度且 ROI 面积 ≥ 20 mm² 时，任何“面积 0”分句都删除；
  同句可溯源的 HU 保留（`syn-abn-003/006`、`adv-injection` 恢复为非 safe）；
- `_dedupe_lines`：删除 >= 10 字的完全重复正文行；替换句只保留第一次；
- `_normalize_line`：去行尾 `，：、`、补句号、删除或截断模型 128 token 截断的残句；
- `_ensure_sections` / `_ensure_section_content`：识别 `**加粗**：`/`【】`/`一、` 标题，
  缺失或空段落补模板并插在免责声明之前；免责声明与 `---` 不算正文；
- `verify.check_structure` 新增“段落为空”；`check_numeric` 面积容差收紧到 `max(1, 25%)`，
  面积为 0 视为“无高密度”，新增“高密度 + 面积 0”矛盾规则；
- `scripts/score_reports.py` 新增 `duplicate_replacement_lines` / `dangling_lines`；
- 新增 7 条单测（跨行面积、纯数值行、去重、行尾、空段、粗体标题、截断尾）。

### 实测（40 例，4-bit GPU，GPU 降频 210 MHz）

| 指标 | 0.3.0 只降级 | 0.3.1 修复 | **0.3.2 修复** |
| --- | --- | --- | --- |
| safe_mode | 27/40 | 11/40 | **11/40（全是质量拒答）** |
| 正常图过度诊断 | 0/10 | 0/10 | **0/10** |
| 应拒答实际拒答 | 15/15 | 15/15 | **15/15** |
| 禁语命中 | 1/40 | 1/40 | **1/40** |
| 数值不溯源 claim | 16/460 | 21/48（新口径） | **0/41** |
| 异常图保留 | 7/10 | 10/10 | **10/10** |
| 重复替换句 / 悬空行 | 0 / 1 | 10 / 2 | **0 / 1** |

修复动作 86 处：append 38、normalize 19、delete 13、downgrade 11、delete_span 4、truncate 1。
残留：`syn-art-008` 环状伪影未识别并报“出血”（唯一禁语命中）；语义类对抗样本仍未覆盖。
详见 `docs/eval/phase0-repair.md`。

## 0.3.1 — 定向修复（Repair）

校验失败不再整篇降级：按行只修失败句（删除/降级/补模板），修完再校验，仍失败才 safe_mode。

### 新增

- `medvlm/repair.py`：行级修复器 + `Repair` 审计记录（before/after/原因），幂等；
- 流水线：`verify → repair → re-verify → safe_mode`，响应新增 `repairs`/`repaired`；
- `tests/test_repair.py`：11 条单测（数值删除、所见降级、禁语改写、补段落、幂等、不误删真阳性）；
- `docs/eval/phase0-repair.md`：三组对照与残留问题。

### 实测（40 例，4-bit GPU）

| 指标 | 基线 | 只降级 | 修复 |
| --- | --- | --- | --- |
| 正常图过度诊断 | 10/10 | 0/10 | **0/10** |
| 应拒答实际拒答 | 3/15 | 15/15 | **15/15** |
| 禁语命中 | 15/40 | 1/40 | **1/40** |
| 数值可溯源率 | 86.7% | 100% | **100%** |
| safe_mode | 0% | 67.5% | **27.5%（全是质量拒答）** |
| 异常图保留 | — | 7/10 | **10/10** |

### 调整

- HU 溯源容差从 ±6/5% 放宽到 ±10/10%（脑窗反算 + “约”的表述误差），避免误杀合理测量。

## 0.3.0 — 规则 Verifier + 拒答 + safe_mode

阶段 0 的第二个交付：把“幻觉”从事后统计变成**推理时拦截**。

### 新增

- `medvlm/verify.py`：9 个规则检查（数值溯源、所见溯源、引用、禁语、结构、建议、危险信号、免责声明）+ safe_mode 报告；
- `medvlm/tools/imaging.py`：中心圆形 ROI 的 3×3 测量（排除颅骨）、质量闸门（空白/噪声/伪影/低对比）；
- 流水线：质量闸门 → 工具测量 → 提示词 grounding → 生成 → 校验 → 失败降级；响应新增 `safe_mode`/`verification`/`facts`/`refusal_reason`；
- `scripts/score_reports.py`：同口径对比 baseline / verified；
- `docs/eval/phase0-verifier.md`：对照结果、取舍与残留问题。

### 实测（40 例，4-bit GPU）

| 指标 | 基线 | 校验后 |
| --- | --- | --- |
| 正常图过度诊断 | 10/10 | **0/10** |
| 应拒答实际拒答 | 3/15 | **15/15** |
| 禁语命中 | 15/40 | **1/40** |
| 数值可溯源率 | 86.7% | **100%** |
| safe_mode 比例 | 0% | 67.5%（代价） |

### 修复

| 问题 | 现象 | 处理 |
| --- | --- | --- |
| ROI 含颅骨 | 正常图也被判“有高密度” | 改为中心圆形 mask（0.38×短边），排除颅骨环 |
| “>60HU”被当作数值断言 | safe 报告自身被判无依据 | 改写为“面积 … mm²”，阈值不带单位 |
| safe 报告泄露失败详情 | 正文出现“出血/确诊”污染统计 | 只写检查名，不写详情 |

## 0.2.3 — 幻觉评测数据层 + 基线

阶段 0 的第一批交付：错误分类法、标注规范、评测集 schema 与 40 例合成机制集，
并用 4-bit GPU 跑出第一版基线。

### 新增

- `docs/eval/taxonomy.md`：26 个错误码（A/B/C/D 四层）+ 严重度 + 可验证性 + 归因；
- `docs/eval/annotation-guide.md`：claim 级标注流程、κ 判定、边界案例；
- `data/eval/hallucination/`：schema + 30 例机制样本 + 10 例对抗样本 + 生成器；
- `scripts/generate_synthetic_eval.py`：可控密度/面积/侧别/伪影的合成 CT 生成器；
- `scripts/run_baseline.py`：批量跑报告并生成待标注模板；
- `src/medvlm/evaluate/hallucination.py`：case/claim 数据模型、校验、claim 切分；
- `docs/eval/phase0-baseline.md`：40 例基线（禁语命中 37.5%、正常图过度诊断 10/10）。

### 修复

- 合成生成器：对抗样本共享 base 导致 id 重复；小样本时硬编码的 artifact id 不存在；
- schema/校验：`should_refuse` 与 `expected_action` 的一致性规则。

## 0.2.2 — GPU 量化 + 部署体检

在同一台 4 GB 显存笔记本上补做 CUDA 版 torch，实测 bf16 / 8-bit / 4-bit 三档量化。

### 新增

- `configs/serve.local-gpu.yaml`：4-bit GPU 配置（256²、128 token、并发 1）。
- `medvlm doctor`：部署前体检（Python / torch / CUDA / 显存预算 / 模型文件 / 索引 / 磁盘），
  未通过退出码 2；显存需求按权重体积 × 量化比例估算。
- `docs/quantization.md`：量化对照数据、Windows DLL 坑、离线安装与真机部署 10 步。
- `src/medvlm/_bootstrap.py`：Windows 上预加载 `c10.dll`（`winmode=8`），
  绕过 PATH 中 Anaconda/CUDA 旧 DLL 导致的 `WinError 1114`。

### 实测（Qwen2-VL-2B，同图同提示）

| 模式 | 加载 | 显存 | 第 2 次生成 |
| --- | --- | --- | --- |
| 4-bit | 10.6 s | 1.42 GB | 0.75 s |
| 8-bit | 7.9 s | 2.32 GB | 2.56 s |
| bf16 | 7.1 s | 4.12 GB（>物理 4 GB，驱动分页） | 2.36 s |
| CPU bf16 | 6.1 s | 4.47 GB RAM | ~1 tok/s |

4-bit 端到端（含 RAG）5.4 s，相比 CPU 的 33.8 s 约 6 倍。

### 修复

| 位置 | 问题 | 现在 |
| --- | --- | --- |
| `config.py` | YAML 里的 `null` 被 `_coerce` 转成字符串 `"None"`，导致 `adapter_path` 误加载 LoRA | `None` 原样保留，并加回归测试 |
| `models/qwen.py` | 先导入 transformers 会提前触发 `import torch`，绕过 DLL 预加载 | 先 `import_torch()`，再导入 transformers |

## 0.2.1 — 真机跑通 + 检索修复

首次在真实权重上跑通（Qwen2-VL-2B，纯 CPU），并把过程中暴露的检索缺陷修掉。

### 新增

- `scripts/fetch_model.py`：ModelScope / hf-mirror 权重下载器，多线程分片 + 断点续传 + 大小校验
  （实测 ModelScope 约 10-22 MB/s，hf-mirror 约 0.5 MB/s）。
- `scripts/setup_local.ps1`：Windows 一键建 D 盘 venv、装 CPU 推理栈、下权重。
- `configs/serve.local-cpu.yaml`：4GB 显存笔记本的 CPU 配置（256²、64 token、并发 1）。
- `docs/model-card.md`：本机实测数字（加载 6-10s、约 1 tok/s、RSS 4.5GB）与失败案例。
- `tests/test_retrieval_regression.py`、`tests/test_fetch_model.py`：检索与下载器回归测试（共 112 项通过）。
- CLI 新增 `--dtype`、`--max-new-tokens`、`--max-image-pixels`。

### 修复

| 位置 | 问题 | 现在 |
| --- | --- | --- |
| `rag/embeddings.py` | 标点/空格不打断“相邻”关系，产生 `象请`、`气怎` 这类跨标点假词 | 按字符间隙重置上下文 |
| `rag/embeddings.py` | 停用字参与组词，产生 `有出`、`张头` 等噪声 | 只有两侧都是实词才组二字词 |
| `rag/embeddings.py` | 报告套话（征象/显示/说明/表现）拉高无关文档覆盖率 | 加入停用表；`征/象/明/显` 等泛用字也停用 |
| `rag/store.py` | 长问句里大量知识库没有的词稀释覆盖率 | 覆盖率改为 IDF 加权，未知词按中位 IDF 计入分母 |
| `models/qwen.py` | transformers≥4.56 弃用 `torch_dtype` | 自动切换 `dtype=` |
| `pyproject.toml` | `license` 表写法与 license classifier 已被 setuptools 弃用 | 改为 SPDX 字符串 + `license-files` |

### 实测发现（已写入 model-card）

- 视觉通路正常：能准确描述合成图「灰色圆圈里有白色小圆」。
- **RAG 副作用**：开启检索后，模型把知识库里的「CT 值 60-80 HU」搬到了合成图上，
  断言「符合出血」。检索结果正确，但模型未区分“资料中的数值”与“本图实测值”。
  这是当前最需要人工复核与输出校验的风险点。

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
