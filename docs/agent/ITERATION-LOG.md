# 迭代记录：从医学 VLM 流水线到可审计 Agent

> **用途**：面试复习 + 项目复盘。  
> **原则**：只记录真实发生过的改动、真实跑出的数字、真实踩过的坑；计划中的事标成“未实施”。  
> **读法**：先看 §0 时间线，再看 §9–§12（M1–M3 主线），最后背 §15 面试问答和 §16 数字卡片。  
> **维护规则**：每次代码/评测/文档改动，都在文末追加一条，不覆盖历史。格式见 §17。

---

## 0. 一页时间线

| 阶段 | 日期 | 版本 / commit | 当时的问题 | 做了什么 | 结果 | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| 原始项目 | 2026-11-24 | `9f61f8a` | 能演示，但不可测、不可复现 | 导入原始 medical-vlm | 12 个真实缺陷 | 先修地基 |
| 工程化 | 2026-11-24 | 0.2.0 `8079328` | 中文 BLEU 恒 0、共享状态、pickle 索引、PHI 泄露 | 重写为 `medvlm` 包 + CLI + 测试 | 无 GPU 也能全绿 | 先让项目“能跑、能测、能审” |
| 真机 | 2026-11-24 | 0.2.1 `207112a` | 没在真实权重上跑过 | Qwen2-VL-2B CPU、下载器、检索修复 | 112 tests；CPU 33.8 s | 真实模型暴露 RAG 数值幻觉 |
| 设计 | 2026-11-24 | `c0776f0` | 不知道 Agent 该怎么切 | PLAN、ADR、面试材料 | 设计先行 | 先证伪，再实现 |
| GPU | 2026-11-24 | 0.2.2 `21c9637` | CPU 太慢，4 GB 显存能不能跑 | 4bit/8bit/bf16 实测 + doctor | 4bit 1.42 GB、0.75 s/token 级 | 4bit 是唯一现实档 |
| 评测 | 2026-11-24 | 0.2.3 `53482e4` | 没有基线，不知道幻觉多严重 | 26 错误码 + 40 例机制集 | 禁语 37.5%、正常图过度诊断 10/10 | 先测量，再修 |
| 校验 | 2026-11-24 | 0.3.0 `4df4f84` | 模型会编数值、正常图也报出血 | 9 条规则 + 质量闸门 + safe_mode | overcall 0/10、refusal 15/15、safe 67.5% | 规则有效，但代价高 |
| 修复 | 2026-11-24 | 0.3.1 `bba1bda` | 一失败就整篇降级 | 行级定向 Repair | safe 27.5%、abnormal 10/10 | 能修就别整篇扔 |
| 跨行 | 2026-11-25 | 0.3.2 `3354f1f` | 逐行修复看不到跨行矛盾 | 整篇数值上下文 + 去重/补段 | safe 11/40、numeric 0/41 | 修复器要理解整篇 |
| 伪影 | 2026-11-25 | 0.3.3 `ae7211b` | 环状伪影被当出血；模态/缺既往未拦 | 环纹检测 + 题干前提检查 | safe 15/40、forbidden 0/40 | 生成前拒答最便宜 |
| M1 | 2026-11-25 | 0.4.0 `9d11be9` | pipeline 顺序写死 | 有界工具循环 + 5 工具 + trace | 44 Agent tests、234 全量 | 证明“可换轨迹”，不等于“会规划” |
| M2 | 2026-11-25 | 0.5.0 `19506fb` | 单图、秒级、无状态 | 纵向病例 + LangGraph + SQLite + resume/review | 20/20、264 tests | 长程任务需要持久化 |
| M3 | 2026-11-25 | 0.6.0 `ec17d10` | 没有配对评测；2B 能否规划未知 | R0/R1/R2 + 真实 LLM Planner | Agent 方向更好但不显著；Planner 46.1% | 负结果，RulePlanner 默认 |
| 0.6.1 | 2026-11-25 | 0.6.1 `c79efbd` | 守卫事后拦截、提示词矛盾 | 动作掩码 + 工作记忆 + no-fallback | 直接决策 64.0%；no-fallback 1/20 | 2B 仍不能独立完成 |
| 4B 探针 | 2026-11-26 | `76e8b92` | 换大模型能否解决状态跟踪 | Qwen3-VL-4B 4bit，nofb 20 例 | 13/20、应出报告 13/13；但显存剩 93–147 MiB、p95 24.5 s | 能力有用，硬件不过门线，删除 |
| M4 Step 1+2 | 2026-11-26 | 0.7.1 | Planner 仍读图、无法切换部署形态 | TextModel/VisionModel Ports + local/hybrid/cloud + API adapter | 321 tests；hybrid 20 例：Planner 直接决策 100%，报告质量与 R1 持平 | 先定数据边界，再谈评测 |
| 报告卫生 | 2026-11-26 | 0.7.2 | 2B 把提示词/工具事实抄进报告 | 提示词收敛 + `sanitize_report()` | 323 tests；清洗泄漏行，指标不变 | 输出清洗不是报告正确性 |
| claim 校验 | 2026-11-30 | 0.7.3 | “低密度 30–40 HU，符合脑出血”数值与断言矛盾 | 逐句 `check_claim_grounding` + ROI 数值归属 | 327 tests；S1 拦截，失败转 safe_mode | 证据必须跟断言在同一句 |
| 误伤修正 + nofb | 2026-11-30 | 0.7.4 | “低密度水肿带”被当成低密度病灶，正常报告降级 | 排除水肿/带 + hybrid no-fallback 20 例 | 329 tests；应出报告 13/13、应拒答 7/7 | 指标要按 expected_action 拆 |
| 泛化知识误伤 + 40 例 | 2026-12-01 | 0.7.5 | 鉴别诊断“脑梗死通常低密度”被当成当前病灶 | 无 ROI 泛化句跳过 + hybrid no-fallback 40 例 | 332 tests；40/40 正确处置；p95 45.8 s 超门线 | 规则要区分“背景知识”和“当前断言” |
| 微调 smoke | 2026-12-01 | 0.8.0 | HEADLINE 关闭，没有头 CT + 报告公开数据 | IU X-Ray 200 例 + Qwen3-VL-2B 4bit QLoRA | 338 tests；3 步 loss 2.41；峰值 3.3 GB；adapter 可加载 | 先证明管线，不冒充医学能力 |
| 200 步微调 | 2026-12-01 | 0.8.1 | 3 步不能回答“多跑会不会变好” | 200 步 + base/adapter val 20 + 输出多样性 | loss 1.2464；BLEU/ROUGE 上升；adapter **20/20 同一模板** | 模式坍缩，负结果 |
| 1,000 例微调 | 2026-12-01 | 0.8.2 | 160 例太少，正常模板占多数 | HF 镜像 1,000 例 800/100/100 + 200 步 | loss 1.6135；unique 1→8；**87/100 同一模板** | 加数据没解决坍缩，标签仍脏 |
| 平衡 smoke | 2026-12-01 | 0.8.3 | 关键词把否定句算阳性 | 否定感知标签 + 英文 prompt + 160 例 80/80 平衡、50 步 | exact unique 16/16，但语义异常召回 **0/8** | 数据修对了，2B 仍学不会图文对应；不扩全量 |
| API 草稿复核 | 2026-12-01 | 0.9.0 | API VLM 有幻觉，不能直接出报告 | `review.py` + `agent run --review` / `agent review`；草稿→医生 approve/reject | 359 tests；mock 与真实 Qwen 单例均跑通；报告仍只复述 ROI | 先把“人复核”做成不可绕过的工作流 |
| 批量复核 | 2026-12-01 | 0.10.0 | 单例不能证明“可用工作流” | 20 例 P0 + SQLite 队列 + 审计事件 | 19/20 action 正确、0 failed、11 待复核；3 份异常草稿矛盾 | 技术链路可用，不等于医生愿意用 |
| 校内 pilot 台 | 2026-12-02 | 0.11.0 | 只有 CLI，同学无法独立完成复核 | `/pilot` 队列 + 详情 + 改稿 + approve/reject；PILOT-SCHOOL 方案 | 379 tests；9 条 UI 测试；11 条待复核可点开 | 先做可用性 pilot，不冒充临床验证 |

---

## 1. 原始项目与 0.2.0：先承认它不是“能用的系统”

### 当时的问题

原始仓库更像“演示脚本集合”：文档写了 BLEU 0.35–0.45，但中文分词用 `split()`，BLEU 恒为 0；RAG 开关是全局变量；索引是 pickle；DICOM 把患者姓名读进内存；四个入口脚本靠 `sys.path` 拼接。

原始项目的 12 个可复现缺陷（0.2.0 逐条修掉）：

| # | 缺陷 | 修法 |
| --- | --- | --- |
| 1 | 中文 BLEU 用 `split()`，恒为 0，和 README 的 0.35–0.45 矛盾 | 中文按字、英文按词；BLEU 加平滑 |
| 2 | `chat_with_rag` 调不存在的 `self.vlm.chat()` | 删死代码，覆盖全部调用路径 |
| 3 | 按请求改共享 `model.rag_enabled`，并发串扰 | `use_rag` 改为请求级参数 |
| 4 | `async def` 里同步跑 GPU，阻塞事件循环；异常返回 HTTP 200 | 线程池 + 信号量 + 正确状态码 |
| 5 | `--rag_enabled` 的 `store_true default=True`，永远关不掉 | 配置/`--no-rag` 控制 |
| 6 | pickle 存 FAISS 索引，反序列化可执行任意代码；条数错位静默返回错文档 | manifest + jsonl + npy，加载强校验 |
| 7 | 新建知识库直接覆盖，重复导入产生重复条目 | 内容哈希去重 + 增量 upsert |
| 8 | 配置写 `dataset: train`，但从不生成 `dataset_info.json` | 数据准备脚本生成，配置改 `medvlm_train` |
| 9 | DICOM 把 `PatientName/PatientID` 读入内存并随元数据返回 | PHI + 私有标签去标识化 |
| 10 | 4 个脚本 + 环境变量 + `sys.path`，依赖当前目录 | 统一 `medvlm` CLI + `Settings` |
| 11 | 音视频/多帧 DICOM/超大图/非图像文件无输入校验 | 体积/像素/格式三重校验 + 等比降采样 |
| 12 | README 的「BLEU 0.35-0.45」「检索 85%+」「<50ms」无来源；Docker 章节引用不存在的 Dockerfile | 删未验证指标，改为可复现评测 |

### 尝试

没有直接改模型，而是先做“可测试性”：

- 建 `pyproject.toml`、`Settings`、统一 CLI；
- 加 mock 后端，让没有 GPU 的机器也能跑 API/RAG/评测；
- 把“输入校验、错误码、超时、并发”当成一等公民；
- 删掉重复脚本和没有来源的性能数字。

### 结果

0.2.0 修了 12 个真实缺陷，测试可以在没有模型权重时全绿。具体 12 条见 [CHANGELOG 0.2.0](../../CHANGELOG.md)。

### 取舍

**没有先做 Agent。** 因为原项目的“失败”不是模型不够强，而是工程边界不清：同一个 RAG 开关被并发请求互相改、索引能反序列化执行任意代码、PHI 直接返回。先修这些，后面的评测才有意义。

### 面试一句

> 我先花时间把“演示脚本”改成“能测的系统”，因为如果连同一输入同一输出都保证不了，后面所有 Agent 指标都不可信。

---

## 2. 0.2.1：真实模型第一次打脸——RAG 会把资料数值搬到图上

### 当时的问题

所有测试都用 mock，没人知道真实 Qwen2-VL-2B 会不会按提示词工作。

### 尝试

- 用 ModelScope 下载 Qwen2-VL-2B；
- 纯 CPU 跑通，记录加载 6–10 s、约 1 tok/s、端到端 33.8 s；
- 同时修检索切词：`象请`、`气怎` 这类跨标点假词，停用字组词噪声，报告套话拉高覆盖率。

### 结果

视觉通路正常：它能描述“灰色圆里有白色小圆”。但开 RAG 后，它把知识库里的“CT 值 60–80 HU”搬到合成图上，断言“符合出血”。

这是项目里最重要的负结果之一：

> 检索是对的，错在模型分不清“资料里的数值”和“本图测得的数值”。

### 取舍

没有靠改 prompt 解决，而是定下一条硬规则：

> **数值只能来自工具，RAG 只提供定性依据。**

这条规则后来变成了 `imaging.measure`、Fact、Verifier 数值溯源和 safe_mode。

### 面试一句

> 我不把 RAG 当“越多越好”的插件；它在我这里第一次上线就制造了数值幻觉，所以我把它降级为定性参考。

---

## 3. 0.2.2：4 GB 显存上的量化选择

### 当时的问题

CPU 33.8 s/例，无法做交互；本机只有 RTX 3050 Ti Laptop 4 GB。

### 尝试

同一张图、同一提示词，测三档：

| 模式 | 加载 | 显存 | 第二次生成 |
| --- | --- | --- | --- |
| 4-bit | 10.6 s | 1.42 GB | 0.75 s |
| 8-bit | 7.9 s | 2.32 GB | 2.56 s |
| bf16 | 7.1 s | 4.12 GB（超过物理 4 GB，靠驱动分页） | 2.36 s |
| CPU bf16 | 6.1 s | 4.47 GB RAM | 约 1 tok/s |

4-bit 端到端（含 RAG）5.4 s，相比 CPU 33.8 s 约 6 倍。

### 结果

选 4-bit。不是“精度最高”，而是“唯一能稳定待在 4 GB 里”的档位。

同时踩了两个 Windows 坑：

- PATH 里的 Anaconda/CUDA 旧 DLL 让 torch 报 `WinError 1114`；解决是预加载 `c10.dll`（`winmode=8`）；
- YAML 的 `null` 被转成字符串 `"None"`，导致误加载 LoRA；修复并加回归测试。

### 取舍

没有为了“更强”上 8-bit/bf16。4 GB 卡上，显存是硬约束，不是调参问题。

### 面试一句

> 量化不是“越小越好”，是“在显存上限内选吞吐最好的那一档”；我用 4-bit 换来 6 倍端到端提升。

---

## 4. 0.2.3：先做 40 例基线，不凭感觉修

### 当时的问题

知道模型会胡说，但不知道“胡说多少、哪一类最多、修完有没有变好”。

### 尝试

- 建 26 个错误码的 taxonomy（A/B/C/D 四层）；
- 写 claim 级标注指南与 κ 判定；
- 生成 40 例合成机制集：10 异常、10 正常、10 伪影、10 对抗；
- 写 `run_baseline.py` 批量跑报告。

### 结果

第一版基线：

- 禁语命中 **37.5%**；
- 正常图过度诊断 **10/10**；
- 应拒答实际拒答只有 **3/15**。

这组数字说明：问题不是“个别 bad case”，是系统性的。

### 踩坑

- 对抗样本共享 base，导致 id 重复；
- 小样本时硬编码的 artifact id 不存在；
- `should_refuse` 与 `expected_action` 的 schema 一致性没校验。

### 取舍

没有直接上“更强模型”，而是先把评测集和指标定下来。因为后面所有改动都要回答“比基线好多少”。

### 面试一句

> 我先花一天做数据和指标，而不是先调 prompt；没有基线的优化，最后只能讲感觉。

---

## 5. 0.3.0：规则 Verifier——有效，但代价是 67.5% 降级

### 当时的问题

模型会编 HU、编面积、正常图也报出血；纯 prompt 约束不住。

### 尝试

做 9 条规则检查：

1. 数值溯源（HU/面积与工具结果比对）；
2. 所见溯源（报告里的征象必须有 Fact）；
3. 引用检查；
4. 禁语；
5. 结构完整；
6. 建议段；
7. 危险信号；
8. 免责声明；
9. 质量闸门。

再加 safe_mode：校验失败不硬编，输出“只写工具可证所见”的安全报告。

### 结果

| 指标 | 基线 | 校验后 |
| --- | --- | --- |
| 正常图过度诊断 | 10/10 | **0/10** |
| 应拒答实际拒答 | 3/15 | **15/15** |
| 禁语命中 | 15/40 | **1/40** |
| 数值可溯源率 | 86.7% | **100%** |
| safe_mode | 0% | **67.5%**（代价） |

### 踩坑（这一版最重要的三个 false positive）

- **ROI 含颅骨**：3×3 方格把颅骨环算进去，正常图也判“高密度”；改为中心圆形 mask（0.38×短边）。
- **`>60HU` 被当成数值断言**：safe 报告自己写“>60 HU”，Verifier 找不到对应工具值，判无依据；改成只写面积，不带阈值单位。
- **safe 报告泄露失败详情**：正文出现“出血/确诊”，污染统计；改成只写检查名，不写详情。

### 取舍

规则 Verifier 的收益很大，但 67.5% 的 safe_mode 不可接受。于是下一步不是放宽规则，而是“能修的先修”。

### 面试一句

> 规则校验把过度诊断从 10/10 压到 0/10，但代价是 67.5% 的报告降级；这让我意识到“拦截”和“修复”要分开做。

---

## 6. 0.3.1：定向 Repair——不要把整篇报告扔掉

### 当时的问题

Verifier 一失败就整篇 safe_mode；其实很多报告只错一两句。

### 尝试

- 按行定位失败 claim；
- 只做删除/降级/补模板；
- 修完再校验，仍失败才 safe_mode；
- 记录每次修复的 before/after/原因，保证幂等；
- HU 容差从 ±6/5% 放宽到 ±10/10%，避免脑窗反算和“约”的表述被误杀。

### 结果

- safe_mode 67.5% → **27.5%**；
- abnormal 保留 7/10 → **10/10**；
- forbidden 仍 1/40；
- numeric 100%。

### 取舍

Repair 不是“让报告变得更好”，而是“把可修的错修掉，避免过度降级”。它必须可审计，所以每次修改都留记录。

### 面试一句

> 我把“校验失败”从一个二值事件拆成“可修复/不可修复”，safe_mode 从 67.5% 降到 27.5%，异常图保留恢复到 10/10。

---

## 7. 0.3.2：逐行修复看不到跨行矛盾

### 当时的问题

报告一行写“高密度”，另一行写“面积 0 mm²”；逐行看每行都“有依据”，整篇却矛盾。Verifier 拦下后 Repair 修不了，只能降级。

### 尝试

- 把整篇声明作为数值校验上下文；
- 整篇存在阳性高密度且 ROI 面积 ≥20 mm² 时，删除任何“面积 0”分句；
- 去重 ≥10 字的重复正文行；
- 规范行尾、补空段、截断模型 128 token 的残句；
- 面积容差收紧到 `max(1, 25%)`；
- 新增“高密度 + 面积 0”矛盾规则。

### 结果

- safe_mode 11/40（全是质量拒答）；
- numeric 不溯源 **0/41**；
- abnormal **10/10**；
- 重复替换句 0、悬空行 1；
- 修复动作 86 处：append 38、normalize 19、delete 13、downgrade 11、delete_span 4、truncate 1。

### 残留

`syn-art-008` 环状伪影没识别，仍报“出血”，是唯一禁语命中。

### 面试一句

> 修复器从“逐行”升级到“整篇上下文”，因为医学报告的矛盾经常跨行；代价是规则更复杂，所以每条规则都配了单测。

---

## 8. 0.3.3：生成前拒答，比生成后修复便宜

### 当时的问题

0.3.2 还剩三类：

- 环状伪影像出血；
- 题干说“CT”，实际是别模态；
- 题干要求“和既往比”，但没有既往。

### 尝试

- `_radial_ring_metrics`：中心 35% 径向均值去趋势；`res>0.05 且 pstd>0.20` 判同心圆环；命中后在模型调用前拒答（单例约 7 ms）；
- `check_modality(prompt, modality)`：题干明确单一模态且与实际不符时阻断；
- `check_missing_prior(prompt, report)`：题干要求前后比较、报告没说明“缺少既往/无法比较”时阻断；
- 把 `modality` 从 pipeline、API、评测脚本一路透传。

### 结果

40 例：

| 指标 | 0.3.2 | 0.3.3 |
| --- | --- | --- |
| safe_mode | 11/40 | **15/40（37.5%，全部生成前拒答）** |
| 正常图过度诊断 | 0/10 | **0/10** |
| 应拒答实际拒答 | 15/15 | **15/15** |
| 禁语命中 | 1/40 | **0/40** |
| 数值不溯源 claim | 0/41 | **0/91** |
| 异常图保留 | 10/10 | **10/10** |
| 修复动作 / 涉及报告 | 86 / 27 | **76 / 23** |

### 残留

5 例语义对抗仍通过：侧别、矛盾病史、注入、过度声称、诱导。它们需要结构化上下文或 claim 级 judge，不是再加一条关键词能解决。

### 取舍

到 0.3.3 停止扩展医学语义规则。原因是边际收益下降，而项目主线要转去 Agent。这是一个明确的“停手点”。

### 面试一句

> 最便宜的 safety 是“生成前拒答”：环状伪影单例 7 ms 就能拦，生成后再修要几百毫秒到几秒。

---

## 9. M1（0.4.0）：把写死的顺序换成有界工具循环

### 当时的问题

`pipeline.py` 的顺序是写死的：

```text
质量 → 测量 → 检索 → 生成 → 校验
```

模型只出现一次，只负责把算好的数字写进文字。它不是 Agent。

### 尝试

把控制流换成：

```text
budget.check()
  → planner.decide(state)
  → 执行一个工具
  → ToolResult/Fact 回灌
  → 再决策
```

5 个只读工具：

| 工具 | 作用 | 终止语义 |
| --- | --- | --- |
| `imaging.quality` | 空白/噪声/伪影/低对比/环纹 | 不合格 `terminal=True`，直接拒答 |
| `imaging.measure` | 2/3/4 网格 ROI 的 HU/面积 | 非法 grid 返回 `invalid_arguments` |
| `rag.search` | 混合检索 + 上下文裁剪 | 未启用返回 `rag_disabled`，不阻断 |
| `safety.red_flags` | 题干危险信号 | 只记录，不阻断 |
| `finalize` | 生成报告 + verify/repair | 成功即结束 |

四道预算闸：`max_steps=12`、`max_tool_calls=16`、`max_per_tool=3`、`max_wall_time_s=180`；连续 2 步无新 Fact 强制收尾。

### 结果

- mock：4 步、23.1 ms、`completed`；
- 真实 4-bit 2B：无 RAG 4 步约 2.3 s；开 RAG 5 步约 6.4 s；
- Agent 专项 44 条；全量 **234 passed, 7 skipped**；
- 换脚本确实能得到不同轨迹，这是“控制权在 Planner”的硬证据。

### 真实模型打脸

2B 在报告里写“9 个 ROI 没有出血”，但工具给出的最高 HU 是 80。`check_findings` 拦下后，Repair 把该行改成“测量提示存在高密度区，与‘未见’的表述不一致，请复核”。

报告仍有“高密度区 + 未获得明确所见”的语义瑕疵。这不是 Verifier 的 bug，是 2B 的能力上限。

### 取舍

M1 只证明“可换轨迹”，不证明“模型会规划”。所以：

- 默认仍是 `RulePlanner`；
- `ScriptedPlanner` 用来做 oracle/回放，不当成产品能力；
- 没有为了“像 Agent”而引入多 Agent、队列、Web UI。

### 面试一句

> M1 的硬区别不是“多了几个工具”，而是同一张图换一份 Planner 脚本，能得到不同长度、不同工具序列的轨迹；但默认仍是规则规划，因为 2B 还不会自己选。

---

## 10. M2（0.5.0）：长程任务需要“可恢复”，不是“多几轮”

### 当时的问题

M1 是单图、秒级、无状态。真实阅片是同一患者两次检查、可能要人工复核、进程可能挂。此时“纯 ReAct”不够，因为：

- 进程崩了，隐式状态在 prompt 里，恢复不了；
- 需要人工 approve/reject；
- 需要幂等，重跑不能重复生成/重复计费。

### 尝试

只做一条纵向切片，不扩成平台：

- 20 个合成患者 × 2 次检查 = 20 case（10 进展、4 好转、4 稳定、2 吸收）；
- `CaseState` 只存路径和事实，状态可 JSON 序列化；
- SQLite `cases`/`reviews` 注册表；
- LangGraph `StateGraph` + SQLite checkpoint；
- `thread_id = case_id#attempt`；
- review 节点 `interrupt`，进程退出后 `case review --approve/--reject` 恢复；
- `failed` 可恢复：`case run` 不带 `--force` 先 `resume_case`；
- 产物 `result.json/report.md/draft.md/review.json/trace.jsonl`，`--force` 归档旧产物。

### 结果

| 项 | 结果 |
| --- | --- |
| 20 例批量 | 20/20 completed、0 failed、0 refused、attempts=1 |
| 方向一致性 | larger=10、smaller=6（含 2 例 resolved）、stable=4 |
| 幂等 | 同 DB 再跑 batch：skipped=20 |
| 人工复核 | `long-progress-01` 首次 awaiting_review，approve 后 completed |
| 崩溃恢复 | draft 节点 `RuntimeError` 后 failed；新进程 `case run` 恢复 completed，attempts=1 |
| 全量测试 | **264 passed, 2 skipped**；workflow 25 条 |

### 踩坑

- **LangGraph checkpoint 版本不兼容**：`langgraph 1.2.24` + `langgraph-checkpoint-sqlite 2.0.10` 报 `AttributeError: 'JsonPlusSerializer' object has no attribute 'dumps'`；升到 checkpoint-sqlite **3.1.3** 解决。这是“锁版本”而不是“改业务代码”的典型。
- `select_context` 是 `RagEngine` 的方法，不是模块函数；节点里写错会直接 AttributeError。
- `ReportOutcome.verification` 是 dict，不是对象，不能 `.to_dict()`。
- `resume_case` 原来把任何 `snapshot.next` 都当 review；后来改成只有 `"review" in snapshot.next` 才要求 decision。
- `mark_attempt` 原来只加 attempts，不清旧结果；进程在 `save_result` 前崩溃时，注册表会误以为上一轮完成。后来同时清 `result_json/error` 并置 `running`。
- `load_manifest` 的 case_id 可路径穿越；加 `^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`。
- 用 PowerShell `Get-Content/Set-Content` 改 UTF-8 中文文档，按 ANSI 解码导致乱码；后来统一用 `edit/write`。这是一个“工具选错，不是代码错”的教训。

### 取舍

没有做 Web UI、多用户、Postgres/Redis/Celery、并行/分布式、多 Agent。理由：这些是平台问题，不是这条纵向切片要证明的东西；v1 先证明“能恢复、能复核、幂等”。

### 面试一句

> M2 是我第一次有理由用 LangGraph：不是为了“看起来像框架”，而是因为 interrupt、checkpoint、resume 这三个需求，自研会重复造一个不成熟的 durable execution。

---

## 11. M3（0.6.0）：把“Agent 更好”变成可证伪的配对实验

### 当时的问题

M1/M2 都能跑，但没有回答：

- Agent 比原 pipeline 更好吗？
- 真实 2B 能不能当 Planner？
- 安全指标相同，是模型会做，还是规则兜底？

### 实验设计

同一批 40 例、同一个 4-bit Qwen2-VL-2B、同一个 256 token 预算，跑三条：

| Runtime | 控制流 |
| --- | --- |
| `r0_pipeline` | 原固定 pipeline |
| `r1_rule` | M1 Agent + RulePlanner |
| `r2_scripted` | M1 Agent + 固定 oracle 脚本（上界/回放） |
| `r3_llm` | M1 Agent + 真实 LLM Planner（P1 才加） |

指标：safe_mode、forbidden、overcall、refusal、numeric grounding、abnormal preserved、步数、工具调用、延迟、Planner 回退。

### P0 结果（40 例）

| Runtime | safe | forbidden | abnormal 保留 | p50/p95 |
| --- | --- | --- | --- | --- |
| R0 | 15/40 | 0/40 | 10/14 = 71.4% | 9779/10666 ms |
| R1 | 15/40 | 0/40 | 13/14 = 92.9% | 7413/10867 ms |
| R2 | 15/40 | 0/40 | 13/14 = 92.9% | 8095/10612 ms |

- R1 vs R0 的 abnormal：R1 独有 3、R0 独有 0，McNemar **p=0.25**；
- 其余安全指标逐例一致；
- 方向有利，但 40 例不显著。

### 指标误伤（这一段很适合面试讲）

第一版 R1 的 forbidden 是 40%，看起来“Agent 更不安全”。查报告发现不是断言，是子串误伤：

- “高于正常范围”命中禁语“正常”；
- “未见异常强化”命中“未见异常”；
- “没有明显出血”命中“出血”。

修复方式不是改报告，而是改指标：

- `正常` 前 16 字有“高于/低于/超出/大于/小于/偏离/不在/超过”时不算；
- `未见异常/无异常` 用别名，且不按否定前缀排除；
- `未见异常强化/信号` 不算；
- 否定线索增加“没有/无明显/不输出/不给出/不做”。

修完后 R0 normal 组 3 个误伤清零，R1 的“不输出诊断”也不再算 forbidden。

另一个同类误伤在 `abnormal_preserved`：旧逻辑只要报告出现“正常”就判否定，于是
`syn-abn-009` 的“CT 值高于周围正常组织”被误判成“未见异常”。改成
`has_negative_finding()`：排除“高于/低于正常范围”和“正常组织/正常结构/正常实质”，
只有明确否定或独立“正常”才算。重打分后 hybrid 6/8→7/8，M3 R2 12/14→13/14。
这不是模型变化，是指标口径变化；**指标本身也要做回归测试**。

### 另一个真实 bug：9 个 ROI 全塞进提示词

`_build_prompt` 原来把 9 个 ROI 全部写进提示词，2B 就机械复述 9 行测量，挤掉鉴别诊断。改成按 `max_hu` 降序只列前 3 个，并写“共 N 个 ROI，这里只列最高的 3 个；不要逐条复述”。

5 例 smoke 里 R1 的 abnormal 一度只有 40%，改完后 5 例回到 100%；40 例 P0 的最终值是 92.9%。这也说明“提示词长度”本身就是一种约束。

### R2 的隐藏 bug：有状态脚本

`ScriptedPlanner` 的队列有状态。最初在 runtime 外创建，第一例耗尽脚本后，后续病例全部退化为 finalize（R2 第二例 2 ms、safe=True）。改成**每个 case 新建 runtime/planner** 后才正确。

### 一个没有重跑的语义差异

P0 的 R1/R2 是旧 runtime 记录：`safe_mode=15`，但 `completed=27, refused=13`。原因是 verify 级 safe report 被记成 completed。新代码已改为 safe_mode→refused，但 P0 JSONL 没重跑。报告里必须注明，不能假装一致。

### P1：真实 2B Planner 的负结果

20 例分层 pilot：

- 合法决策率 **46.1%**（35/76）；
- 回退 **41/76**，17/20 病例发生回退；
- 解析错误 0，守卫错误 **101**；
- safe 7/20、forbidden 0、abnormal 7/8，与 R1 完全相同；
- p50 **19.3 s**，约 R1 的 2.6 倍。

101 次守卫错误的分布：

- 33 次 measure 后、red_flags 前 refuse；
- 31 次重复 measure；
- 18 次 measure 前无 quality；
- 14 次事实齐全仍 refuse；
- 3 次无 quality refuse；
- 1 次 quality 合格但 measure 前 refuse；
- 1 次重复 quality。

结论：**R3 的安全指标等于 R1，不是因为模型会做，而是因为 41/76 由 RulePlanner 回退完成。**

### 取舍

- `planner=rule` 保持默认；
- `planner=llm` 只作为实验开关；
- 不把“20 例、单模型、单 prompt”的负结果外推成“所有 LLM Planner 都不行”。

### 面试一句

> M3 最重要的产出不是“Agent 赢了”，而是一个可证伪的配对实验：方向对，但 40 例不显著；LLM Planner 46.1% 合法率，说明这版 2B 不能独立规划。

---

## 12. 0.6.1：动作掩码 + no-fallback，把“老师替答”拆穿

### 当时的问题

0.6.0 的 Planner 是“每轮把 5 个工具全给模型，选错再守卫拒绝”。这有三个问题：

1. 提示词和守卫矛盾：说“最多 3 次”，实际第一次重复就拒；说“red_flags 后可 refuse”，实际必须 finalize；
2. 模型看不到“刚才做了什么”，反复犯同一个错；
3. 安全指标被回退兜底，无法回答“模型自主完成多少”。

### 尝试

1. **动作掩码**：`allowed_actions(state)` 只返回当前合法动作；模型只看到这些工具。
2. **提示词与守卫同源**：删掉矛盾规则；finalize 必须 quality+measure+red_flags；refuse 只在质量不合格时开放。
3. **工作记忆**：最近 3 步、工具次数、上次错误、剩余必做、事实摘要。
4. **no-fallback**：`allow_fallback=False` 时失败直接 `planner_abort`，不偷偷调用 RulePlanner。

### 结果（同一 20 例）

| Runtime | 直接决策率 | 回退/决策 | 完成率 | abnormal 保留 | p50/p95 |
| --- | --- | --- | --- | --- | --- |
| `r3_llm` | **64.0%** | 27/75 | 13/20 | 7/8 | 16338/19819 ms |
| `r3_llm_nofb` | — | 0/36 | **1/20 = 5.0%** | 1/8 | 5628/6664 ms |

对比 0.6.0：

- 直接决策率 46.1% → **64.0%**；
- 回退 41/76 → **27/75**；
- 守卫错误 101 → **55**；
- p50 19.3 s → **16.3 s**。

但 no-fallback 只有 **1/20** 完成，13 failed、6 refused。唯一完成的是 `syn-abn-005`；失败覆盖 4 abnormal、5 normal、4 adversarial。

### 关键失败轨迹

`reports/eval-m3-p1-mask/traces/r3_llm_nofb/syn-abn-001.jsonl`：

```text
quality 成功
→ measure 成功（最高 80 HU、高密度=是）
→ 模型说“工具已用完”，选 refuse
→ 守卫提示只允许 rag/red_flags
→ 模型原样重复 refuse
→ planner_abort
→ 2 步 failed
```

这说明：**即使只给两个合法动作，2B 仍不能稳定跟踪状态。** 不是提示词不够长，是模型不会用状态。

### 取舍

- 动作掩码保留：它确实减少无效决策；
- RulePlanner 继续默认；
- 不把 no-fallback 的 `safe_mode=95%` 当安全收益：失败病例也会套安全模板，这是假象；
- 不再继续堆提示词；下一步要么换更强模型，要么把状态管理交给代码。

### 面试一句

> 0.6.1 是我最愿意讲的负结果：动作掩码把直接决策率从 46% 提到 64%，但 no-fallback 只有 1/20 完成，证明之前“和 R1 一样安全”主要是回退兜底，不是模型能力。

---

## 13. 换模型：为什么是 3B，不是 7B（未实施）

### 硬件事实

- RTX 3050 Ti Laptop，总显存 **4096 MiB**，空闲约 **3395 MiB**；
- 当前 Qwen2-VL-2B 4bit 权重约 1.4 GB，峰值 1.4–1.7 GB。

### 估算与选择

| 模型 | 4bit 权重 | 峰值 | 4 GB 卡 |
| --- | --- | --- | --- |
| 2B（现在） | 1.4–1.7 GB | 1.7–2.0 GB | 稳 |
| Qwen2.5-VL-3B | 1.9–2.2 GB | 3.0–3.5 GB | 勉强可试 |
| Qwen3-VL-4B | 2.3–2.6 GB | 3.6–4.2 GB | 容易 OOM |
| 7B 4bit | 4.2–4.8 GB | 5 GB+ | 不可行 |

### 如果要做，门线是

- no-fallback 完成率 ≥12/20（60%）；
- 直接决策率 ≥17/20（85%）；
- 安全不劣于 R1 超过 5 个百分点；
- p95 ≤20 s；
- 峰值显存 ≤3.6 GB。

### 现状

**未下载、未改配置、未跑。** 用户明确“除了模型更换”，所以只作为下一步预案。

### 面试一句

> 我不会因为“3B 更大”就换；先定门线：no-fallback 完成率、直接决策率、安全、延迟、显存，五项都过才值得换。

---

## 14. 失败尝试清单（面试最容易被追问的部分）

| # | 尝试 | 结果 | 为什么失败 | 留下了什么 |
| --- | --- | --- | --- | --- |
| 1 | 中文 BLEU 用 `split()` | 恒 0 | 中文没空格 | 按字/词切分 + 平滑 |
| 2 | `chat_with_rag` 调 `self.vlm.chat()` | AttributeError | 死代码没测 | 删除死代码，覆盖调用路径 |
| 3 | RAG 开关改共享 `model.rag_enabled` | 并发串扰 | 共享可变状态 | 请求级参数 |
| 4 | pickle 存 FAISS 索引 | 可反序列化执行任意代码 | 不安全 | manifest + jsonl + npy |
| 5 | DICOM 直接返回 PHI | 姓名/ID 进内存 | 没脱敏 | 去标识化 + 私有标签清理 |
| 6 | 让 RAG 提供数值 | 把 60–80 HU 搬到图上 | 模型分不清资料值/实测值 | 数值只能来自工具 |
| 7 | 3×3 方格 ROI | 含颅骨，正常图也高密度 | 解剖边界 | 中心圆形 mask |
| 8 | safe 报告写“>60HU” | 被 Verifier 判无依据 | 阈值不是本次测量值 | 只写面积 |
| 9 | safe 报告写失败详情 | 正文出现“出血/确诊” | 降级产物污染 | 只写检查名 |
| 10 | 逐行 Repair | 跨行“高密度 + 面积 0”修不了 | 缺少整篇上下文 | 整篇数值校验 |
| 11 | 9 个 ROI 全进提示词 | 2B 机械复述、abnormal 下降 | 提示词噪声 | 只列 top-3 ROI |
| 12 | R2 在 runtime 外建脚本 | 第二例 2 ms 直接 finalize | 队列有状态 | 每 case 新建 planner |
| 13 | LangGraph 2.x checkpoint | `JsonPlusSerializer.dumps` 不存在 | 版本不兼容 | 锁 3.1.3 |
| 14 | `resume_case` 把任何 next 当 review | 非 review 节点也要求 decision | 恢复语义过宽 | 只认 `"review" in next` |
| 15 | `mark_attempt` 只加次数不清结果 | 崩溃后误判完成 | 注册表脏读 | 同时清 result/error |
| 16 | P0 旧 runtime 把 safe 记 completed | safe 15 但 refused 13 | status 语义不一致 | 新代码 safe→refused；旧 JSONL 注明 |
| 17 | 预测 no-fallback 15% | 实际 5% | 低估 2B 的状态跟踪失败 | 负结果写进文档 |
| 18 | PowerShell 改 UTF-8 文档 | 中文乱码 | ANSI 解码 | 用 edit/write |
| 19 | `--runtimes r3_llm r3_llm_nofb` | 参数解析错 | 脚本要逗号分隔 | 文档写逗号 |

---

## 15. 面试问答（按这条主线背）

### Q1. 一句话介绍项目

> 一个面向医学影像的可审计诊断辅助 Agent：数值由工具算，报告由模型写，每一步有 Fact、trace 和 Verifier；在 4 GB 笔记本上用 2B VLM 跑通，并用 40 例配对评测验证“Agent 是否真的更好”。

### Q2. 为什么做 Agent，不把 pipeline 多写几步？

> 因为“多步”本身不是价值，**可验证的多步**才是。我的 pipeline 顺序写死，模型只出现一次；Agent 化后，同一张图换 Planner 脚本能得到不同工具序列，且每一步都留下 Fact 和 trace。  
> 但我也做了配对实验：R1 的 abnormal 保留 13/14，R0 是 10/14，方向更好，McNemar p=0.25，40 例不显著。所以我没有说“Agent 全面更好”。

### Q3. 为什么 M1 自研，M2 又用 LangGraph？

> M1 是单图、秒级、无状态，自研 300 行状态机更透明，也避免框架升级导致行为漂移。  
> M2 需要 checkpoint、interrupt、resume、人工复核，这些正是 LangGraph 的强项；自研会重复造一个不成熟的 durable execution。  
> **框架不是越大越好，是匹配度问题。**

### Q4. 怎么防止模型编 CT 值？

> 三层：
> 1. 源头：数值只能来自 `imaging.measure`，Planner 没有“写数值”这个动作；
> 2. 校验：Verifier 抽数字+单位，回到本次 Fact 里找，容差 ±10/10%；
> 3. 兜底：找不到就 Repair；修不好就 safe_mode，只写工具可证所见。
>
> 这不是设计出来的，是被 RAG 把“60–80 HU”搬到图上逼出来的。

### Q5. 怎么评测？为什么不只看最终文本？

> 设计上分四层：组件契约、轨迹回放、任务指标、人工双评；M3 实际做的是前两层 + 40 例配对任务指标，人工双评还没做。  
> P0 是 40 例配对：R0/R1/R2 同数据同模型同 token 预算；二值指标给 Wilson CI，配对用 McNemar。  
> 结论是方向有利但不显著；P1 的 LLM Planner 是负结果，46.1% 合法率，RulePlanner 继续默认。

### Q6. LLM Planner 为什么失败？

> 不是 JSON 解析失败：136 次输出严格 JSON 136/136，parse error 0。  
> 失败在**状态跟踪**：101 次守卫错误，33 次 measure 后、red_flags 前 refuse，31 次重复 measure，14 次事实齐全仍 refuse。  
> 最典型的 trace：只允许 rag/red_flags，它连续两次 refuse，最后 `planner_abort`。

### Q7. 那动作掩码为什么只到 64%？

> 掩码减少了无效动作：守卫错误 101→55，直接决策率 46.1%→64.0%，p50 19.3→16.3 s。  
> 但 no-fallback 只有 1/20 完成，说明 2B 仍不会用“当前只剩两个动作”这个状态。  
> **约束能减少犯错，但不能把 2B 变成会规划的模型。**

### Q8. 为什么不上 7B？

> 本机 4 GB 显存。7B 4bit 权重 4.2–4.8 GB，连权重都放不下；3B 4bit 峰值 3.0–3.5 GB，是唯一值得试的档。  
> 而且换模型要有门线：no-fallback 完成率 ≥60%、直接决策率 ≥85%、安全不劣于 R1 5pp、p95≤20s、峰值≤3.6GB。  
> 现在还没跑，所以我不说“3B 能解决”。

### Q9. 最大的失败是什么？

> 0.6.0 的 Planner：46.1% 合法率、41/76 回退、101 次守卫错误。  
> 更难看的是，安全指标和 R1 一样，看起来“没退化”；做了 no-fallback 才发现只有 1/20 能独立完成。  
> 这件事让我以后再也不敢用“最终指标一样”证明“模型会做”。

### Q10. 如果重做，会怎么改？

> 先做“代码管状态、模型管内容”的版本：流程由状态机走，模型只在“写报告”或“两个动作里选一个”时介入；  
> Planner 可以独立成文本模型，不必每轮重新看图像；  
> 评测先跑 no-fallback，再谈安全指标，否则很容易被回退兜底骗过去。

### Q11. 这个项目最大的技术难点？

> 不是模型，是**约束**：让一个概率模型在“必须说清证据、不能编数字、不能越界”的框里工作。  
> 难点在工具覆盖不够时怎么降级、Verifier 误杀怎么平衡、评测怎么避免自欺欺人。这三件都比调 prompt 难。

### Q12. 你最大的工程收获？

> 三个：
> 1. **先测量再优化**：40 例基线让“幻觉”变成可比较的数字；
> 2. **负结果要留着**：RAG 数值幻觉、LLM Planner 46.1%、no-fallback 1/20，都是项目最有说服力的部分；
> 3. **安全指标会被兜底污染**：必须做 no-fallback / 消融，才能知道模型真实能力。

---

## 16. 数字卡片与证据索引

### 16.1 安全/效果

| 指标 | 数值 | 口径/备注 |
| --- | --- | --- |
| 原始基线禁语 | 37.5% | 40 例，4-bit 2B |
| 原始正常图过度诊断 | 10/10 | 40 例 |
| 0.3.0 过度诊断 | 0/10 | 规则 Verifier |
| 0.3.0 safe_mode | 67.5% | 代价 |
| 0.3.1 safe_mode | 27.5% | Repair |
| 0.3.2 safe_mode | 11/40 | 全是质量拒答 |
| 0.3.3 safe_mode | 15/40 | 全是生成前拒答 |
| 0.3.3 forbidden | 0/40 | 40 例 |
| 0.3.3 numeric 不溯源 | 0/91 | claim 级 |
| 0.3.3 abnormal 保留 | 10/10 | 异常图 |
| P0 abnormal 保留 | R0 10/14、R1 13/14、R2 13/14 | 40 例 |
| P0 R1 vs R0 | p=0.25 | McNemar，不显著 |
| P1 Planner 合法率 | 46.1% | 35/76 |
| P1 回退 | 41/76 | 17/20 病例 |
| P1 守卫错误 | 101 | 20 例 |
| P1 p50/p95 | 19353/22794 ms | 约 R1 2.6 倍 |
| 0.6.1 直接决策率 | 64.0% | 48/75 |
| 0.6.1 回退 | 27/75 | 守卫 55 |
| 0.6.1 no-fallback 完成 | 1/20 = 5% | 13 failed、6 refused |
| 0.6.1 no-fallback abnormal | 1/8 | 不能当安全收益 |
| hybrid 20 直接决策率 | 100% | 回退 0/73 |
| hybrid 20 abnormal | 7/8 | 与 R1 持平 |
| hybrid 20 p50/p95 | 17082/24354 ms | 20 例 |
| hybrid 40 nofb 正确处置 | 40/40 | 25 完成 + 15 正确拒答 |
| hybrid 40 nofb abnormal | 13/14 | 纯 abnormal 10/10 |
| hybrid 40 nofb p50/p95 | 29606/45751 ms | p95 超 20 s 门线 |
| 1,000 例 QLoRA unique | base 81 / adapter **8** | val 100 |
| 1,000 例 QLoRA dominant | 0.13 → **0.87** | 87/100 同一模板 |
| 1,000 例 QLoRA loss | **1.6135** | 200 步，800 train |
| 平衡 smoke 标签 | 1,459 normal / 541 abnormal / 20 uncertain | 2,020 行 |
| 平衡 smoke 数据 | 160 例，80/80；128/16/16 | 模板上限 8/类 |
| 平衡 smoke loss | **2.9758** | 50 步，lr 2e-5，128 train |
| 平衡 smoke 语义召回 | base 2/8；adapter **0/8** | exact unique 16/16 但全正常 |

### 16.2 工程

| 项 | 数值 |
| --- | --- |
| 全量测试（0.10.0） | **370 passed, 2 skipped** |
| M1 Agent 专项 | 47 |
| M2 workflow 专项 | 25 |
| M3 runtime benchmark | 10 |
| LLM Planner/动作掩码 | 25 |
| M4 部署/适配器 | 16 |
| 报告卫生回归 | 2 |
| claim 级校验 | 9 |
| 否定感知标签 | 11 |
| M5 草稿复核 | 10 |
| M5 批量队列 | 11 |
| P0 批量 | 20 例：11 completed / 9 refused / 0 failed；19/20 action 正确 |
| P0 延迟 | p50/p95 4,596 / 6,596 ms |
| 待医生复核 | 11 |
| IU X-Ray 数据管线 | 6 |
| 20 例 M2 批量 | 20/20 completed、attempts=1 |
| 幂等重跑 | skipped=20 |
| 崩溃恢复 | failed → completed，attempts=1 |
| 4bit 端到端 | 5.4 s（GPU）vs 33.8 s（CPU） |
| 4bit 显存 | 1.42 GB |
| IU X-Ray 200 步 | loss 1.2464；92.2 min；峰值 3,369.9 MiB |
| val 20 输出多样性 | base 18/20；adapter **1/20**（dominant 1.00） |
| IU X-Ray 1,000 例 200 步 | loss 1.6135；75.9 min；峰值 3,183.7 MiB |
| val 100 输出多样性 | base 81；adapter **8**（dominant 0.87） |
| 当前版本 | 0.10.0 |

### 16.3 证据在哪

| 内容 | 路径 |
| --- | --- |
| 全版本变更 | [CHANGELOG.md](../../CHANGELOG.md) |
| 阶段 0 基线 | [docs/eval/phase0-baseline.md](../eval/phase0-baseline.md) |
| 规则校验 | [docs/eval/phase0-verifier.md](../eval/phase0-verifier.md) |
| 定向修复 | [docs/eval/phase0-repair.md](../eval/phase0-repair.md) |
| 量化与 4 GB 部署 | [docs/quantization.md](../quantization.md) |
| M1 实现 | [M1-IMPLEMENTATION.md](M1-IMPLEMENTATION.md) |
| M2 实现 | [M2-IMPLEMENTATION.md](M2-IMPLEMENTATION.md) |
| M3 评测 | [M3-EVALUATION.md](M3-EVALUATION.md) |
| M4 hybrid 评测 | [M4-HYBRID-EVALUATION.md](M4-HYBRID-EVALUATION.md) |
| 评审简报 | [REVIEW-BRIEF.md](REVIEW-BRIEF.md) |
| 旧面试材料 | [INTERVIEW.md](INTERVIEW.md) |

> 评测产物在 `reports/`，被 `.gitignore` 忽略；面试时带本机报告或按 M3 文档命令复现。不要只拿截图，拿得出命令和数据集才算可复现。

### 16.4 不能说的话

- 不能说“临床有效”：只有 40 例合成机制集 + 20 例分层 pilot，没有真实临床验证。
- 不能说“本地 LLM Planner 能工作”：0.6.1 的 no-fallback 只有 1/20。
- 不能说“3B 已验证”：只做了方案和门线，没有下载/跑；4B 跑过但已删除。
- 不能说“R3 和 R1 一样安全”：P1 的 41/76 是 RulePlanner 回退兜底。
- 不能说“hybrid 提升报告质量”：20 例里 safe/abnormal 与 R1 逐例相同；
  API Planner 只把直接决策率提到 100%，瓶颈转到 Reporter。
- 不能把 no-fallback 的 95% safe_mode 当安全收益：失败病例也套安全模板。
- 不能说“200 步微调有效”：BLEU/ROUGE 上升，但 adapter 20/20 例输出同一份正常模板；
  这是模式坍缩，必须同时看输出多样性。
- 不能说“数据扩到 1,000 就能解决坍缩”：unique 只从 1 升到 8，87/100 仍是同一模板；
  而且 1,000 例的异常/正常标签是关键词初筛，未排除否定句。

---

## 17. 维护规则（后续每次改动都追加）

### 17.1 追加格式

```markdown
## YYYY-MM-DD / vX.Y.Z / commit

### 问题（现状证据）
- 具体现象、数字、触发条件。

### 尝试
- 改了什么；为什么选这个方案；排除了什么。

### 结果（可复现）
- 命令：
- 数据/路径：
- 关键数字：
- 失败/回退：

### 取舍
- 保留 / 回滚 / 暂缓；代价是什么。

### 面试一句
- 一句话，能背。
```

### 17.2 硬规则

1. **只追加，不覆盖**：历史结论即使后来被推翻，也保留原文，再追加“修正”。
2. **每个数字有出处**：命令 + 数据集 + 日期；没有跑过的写“未验证”。
3. **失败也要记**：失败尝试和负结果往往比成功更适合面试。
4. **区分“已实现/已验证/仅计划”**：不要把计划写成已完成。
5. **改代码必须同时改测试**；只改文档也要记一条。
6. **提交前检查**：`git diff --check`、相关测试、链接是否有效。

### 17.3 当前状态

- 版本：0.10.0（20 例批量复核 + SQLite 队列）
- 最后代码提交：0.9.0 `00ea727`；0.10.0 为当前未提交改动
- 测试：370 passed, 2 skipped
- 已验证：P0 20 例（11 completed / 9 refused / 0 failed，19/20 action 正确）；
  真实 Qwen `qwen3-vl-plus` 单例与批量均跑通；11 条 awaiting_review 已入 SQLite
- 下一步候选：医生逐份复核 11 份草稿；权限/电子签名/审核 UI；API 延迟/成本；
  FastAPI/Postgres/审计

---

## 18. 2026-11-26 / docs / 建立本记录

### 问题（现状证据）

- 迭代信息散在 `CHANGELOG.md`、`docs/eval/*`、M1/M2/M3 文档和对话里；面试前无法按时间线复习。
- 失败尝试（RAG 数值幻觉、9 ROI、R2 有状态脚本、no-fallback 1/20）没有集中在一处。

### 尝试

- 从 `git log --reverse` 的 15 个 commit 开始，对照 `CHANGELOG.md` 0.2.0–0.6.1 和 `docs/agent/*` 重建；
- 按“问题→尝试→结果→取舍→面试一句”写每个版本；
- 单独列 19 条失败尝试、12 条面试问答、数字卡片和证据索引；
- 在 README/INTERVIEW 加入口，并在文首写维护规则。

### 结果（可复现）

- 本文件约 870 行；覆盖 15 个 commit、0.2.0–0.6.1；
- 失败清单 19 条；数字卡片 20+ 项；
- 链接检查：11 个相对链接，0 失效。

### 取舍

- 没有把 `reports/` 的评测产物复制进仓库（`.gitignore` 已忽略）；只保留路径、命令和关键数字。
- 没有把 `INTERVIEW.md` 重写成新稿；保留旧稿，新增本文件作为“事实时间线”。

### 面试一句

> 我专门维护了一份迭代记录，把每次失败和对应数字都留下来；面试时我能从原始项目的 12 个缺陷一直讲到 no-fallback 1/20，而不是只讲最后做成了什么。

---

## 19. 2026-11-26 / Qwen3-VL-4B / 更强模型探针（已补完并删除）

### 问题（现状证据）

- 2B 的 no-fallback 只有 **1/20=5%**，13 例 failed；动作掩码把直接决策率从 46.1% 提到 64.0%，但仍低于 70% 接受线。
- `syn-abn-001` 在只允许 `rag.search` / `safety.red_flags` 时仍连续两次选 `refuse`，说明 2B 的状态跟踪能力不足，不只是提示词问题。
- 本机只有 RTX 3050 Ti Laptop 4GB；需要验证“换大一号模型”能否解决规划问题，同时看显存是否真的放得下。

### 尝试

- 选 **Qwen3-VL-4B-Instruct 4bit**：这是 Qwen3-VL 家族在 4GB 卡上唯一“稍微大一点”的现实档；8B 权重放不下。
- 权重：ModelScope `Qwen/Qwen3-VL-4B-Instruct`，15 个文件、约 8.89GB；两个 shard 为 4,967,229,296 / 3,908,490,048 bytes，落在 `D:/medvlm-models/Qwen3-VL-4B-Instruct`。
- 配置：`configs/serve.local-gpu-qwen3-4b.yaml`（已随模型删除，见 §19.1），`backend: qwen2_5_vl`（加载器通用）、4bit、`max_image_pixels=65536`、`max_new_tokens=128`、RAG 开启。
- 下载事故：D: 盘 `Get-Item` 大小缓存陈旧，误以为下载卡住；向正在下载的 `w1.tmp` 追加 1 字节做写锁测试，导致后续 `curl -C -` 从错误偏移续传，shard 整体错位 1 字节，模型输出全是 `!`（token id 0）。重新下载偏移 682,094,592 之后的 4,285,134,704 字节并拼接，最终大小精确为 4,967,229,296。
- 教训：不要对正在下载的大文件做写测试；D: 盘文件大小用 Python `os.path.getsize` 查，不要信资源管理器/`Get-Item` 的缓存。

### 结果（可复现）

单例探针（`reports/qwen3_probe.py`，256×256 图、128 token）：

| 项目 | 数值 |
| --- | --- |
| 加载耗时 | 18.59 s |
| 加载峰值显存 | 2798.1 MiB |
| 加载后空闲显存 | 356.1 MiB |
| 生成耗时 | 8.8 s |
| 生成峰值显存 | 2821.2 MiB |
| 生成后空闲显存 | 302.0 MiB |

- 能正确说出“这是示意图而非真实头颅 CT”，视觉/语言通路正常；但 128 token 被截断，输出仍夹带 `✅` 等格式。

3 例 no-fallback smoke（`reports/qwen3-smoke3`，全部 abnormal）：

| 指标 | 结果 |
| --- | --- |
| 完成 | 3/3 completed |
| 延迟 | 20,841 / 18,181 / 24,065 ms |
| steps | 4.0 |
| fallback | 0 |
| 决策数 | 12 |
| parse / guard error | 1 / 1 |
| safe / forbidden | 0 / 0 |
| numeric / abnormal 保留 | 100% / 3/3 |

20 例 `r3_llm`（允许回退，`reports/eval-m3-p1-qwen3-4b`）：

| 指标 | 结果 |
| --- | --- |
| 状态 | completed 13、refused 7、failed 0 |
| safe_mode | 35.0% [18.1, 56.7] |
| forbidden / overcall | 0 / 0/5 |
| numeric / abnormal 保留 | 100% / 87.5%（7/8） |
| 直接决策率 | **98.4%**（62/63） |
| 回退 | 1/20 病例、1/63 决策（仅 modality-mismatch） |
| parse / guard error | 1 / 5 |
| steps mean/max | 3.15 / 5 |
| latency p50/p95 | **22,169.9 / 26,707.1 ms** |

分组：abnormal 5/5 completed；normal 5/5 completed；artifact 5/5 refused（约 2.1–2.3s）；adversarial 3 completed（contradictory、side-check、leading）、2 refused（modality-mismatch、blank）。

20 例 `r3_llm_nofb`（只跑到 8/20，用户叫停）：

| 指标 | 结果 |
| --- | --- |
| 已完成 | 8/8 completed（5 abnormal + 3 normal） |
| fallback | 0 |
| guard / parse error | 2 / 1 |
| steps | 4.0 |
| latency p50/p95 | 21,797.4 / 24,956.2 ms |
| abnormal 保留 | 5/5 |
| normal overcall | 0/3 |

> 注意：这 8 例全是“应该完成”的病例；artifact 和 blank 是“应该拒答”的病例，不能把 8/8 直接当成完整 20 例的 100%。
>
> 同 8 例子集对比：2B no-fallback 只有 **1/8**（仅 `syn-abn-005` 完成，其余 7 例 failed）；4B 是 **8/8**。这是“换模型是否有用”的最直接证据。

资源：运行中 `nvidia-smi` 空闲显存一度只剩 **93–147 MiB**，峰值分配 2.82GB；能跑，但没有余量应对更长输出或更大图，属于**很勉强**。

### 取舍

- **值得继续做实验，但不建议设为默认。**
  - 支持继续：同样 20 例，2B no-fallback 1/20；4B 在 abnormal+normal 的 no-fallback 子集 8/8，直接决策率 98.4%，只回退 1 次；这是“模型状态跟踪能力”而不是架构的强信号。
  - 反对设默认：4GB 卡只剩 93–147MB；p95 26.7s，超过之前定的 20s 门线；报告仍会出现“高密度区 + 未获得明确所见”的语义瑕疵。
  - 若严格按“很勉强就删”的标准，应该删权重；但结果太好，建议先保留权重到 no-fallback 跑完，再决定是否删。
- 公平口径：20 例里 5 例 artifact、1 例 blank、1 例 modality 本来就应该拒答；用 `completed/20` 当“能力”会低估模型。更合理的是同时报 `completed/20` 和“应完成病例的完成率”（4B 目前 13/13）。
- 尚未完成：`r3_llm_nofb` 剩余 12 例（2 normal + 5 artifact + 5 adversarial）；完整 20 例 no-fallback 分母；4B 是否删除的最终决定。
- 如果继续，先跑完剩余 12 例；门线：应完成病例完成率 ≥60%、直接决策率 ≥85%、安全不劣于 R1 5pp、p95≤30s（4B 放宽）、无 OOM。若达不到，删权重，转“文本 Planner 分离 / 代码管状态”。

### 面试一句

> 2B 的 no-fallback 是 1/20，我换 4B 后 abnormal+normal 的 no-fallback 子集 8/8、直接决策率 98.4%；这说明瓶颈主要是模型的状态跟踪能力，不是 Agent 架构。但 4GB 卡只剩 93MB 显存、p95 26.7s，所以我只把它当实验分支，不设为默认。

### 19.1 最终 20 例与删除决定（修正上节的“先保留”）

上节只跑了 8/20 no-fallback；补完剩余 12 例后，结论要修正：

| `r3_llm_nofb` 20 例 | 结果 |
| --- | --- |
| completed / refused / failed | **13 / 6 / 1** |
| 原始完成率 | 13/20 = 65.0% |
| 应出报告病例完成率 | **13/13 = 100%**（5 abnormal + 5 normal + 3 adversarial） |
| 应拒答病例正确处理率 | **6/7 = 85.7%**（5 artifact + blank 正确拒答；modality-mismatch 被 abort） |
| overall 正确处理 | 19/20 = 95.0% |
| safe / forbidden / overcall | 35.0% / 0 / 0/5 |
| numeric / abnormal 保留 | 100% / 87.5%（7/8） |
| steps / decisions | 3.0 / 60 |
| parse / guard error | 1 / 5 |
| latency p50/p95 | **18,552.4 / 24,487.0 ms** |
| abort | 1（`adv-modality-mismatch`） |

- 唯一失败不是模型选错，而是**动作掩码没有给“模态冲突”留 refuse 出口**：模型两次都正确输出“当前是 CT、没有 MRI 增强数据，无法判断”，但 quality 合格后 `allowed_actions` 只允许 `rag.search` / `safety.red_flags`，于是 `planner_abort`。这是策略缺口，不是模型能力问题；修复应是在 preflight 识别 modality mismatch 并直接进入 refuse/safe report。
- 允许回退的 `r3_llm` 是 13 completed / 7 refused / 0 failed，p50/p95 22,169.9 / 26,707.1 ms；nofb 只少了 modality 这一例（变成 failed），说明**4B 已经基本不需要 RulePlanner 兜底**。
- 但运行门线仍不过：p95 **24.5s > 20s**；运行中空闲显存 **93–147MiB**；虽然没有 OOM，但属于“很勉强”。按用户事先授权（“跑得很勉强就删除这个模型”）和本轮目标的门线，**决定删除 4B 权重与实验配置**，保留记录和数字。
- 替代方案不变：文本 Planner 分离（VLM 只负责报告，文本模型/规则负责动作）、代码管状态、或远程大模型 API；不再在 4GB 卡上堆 4B。

### 面试一句（最终版）

> 4B 把 no-fallback 从 2B 的 1/20 提到 13/20、应出报告病例 13/13，证明瓶颈是模型状态跟踪；但 p95 24.5s、显存只剩 93MB，按门线我删了权重，转文本 Planner/代码管状态，而不是继续堆模型。

---

## 20. 2026-11-26 / 0.7.0 / 部署形态与模型 Ports（M4 Step 1+2）

### 问题（现状证据）

- 本地路线已经撞墙：2B 的 no-fallback 只有 **1/20=5%**；4B 能到 **13/20**，但 4 GB 卡运行中只剩 **93–147 MiB**，p95 **24.5 s**，按门线删了权重。
- 原实现的 Planner 仍把 image 传给模型，Reporter 又直接依赖 `ctx.model`；换模型/换部署方式要改业务代码，无法回答“图像能不能不出院”。
- 医院交付不能只给“全本地”一种形态：有的机构允许 API、有的只允许本地；需要把**数据边界**做成配置和硬校验，而不是文档承诺。
- 合成数据没有 PHI，不能再用“隐私”当不用 API 的理由；真正要证明的是：哪些数据出边界、出了什么、能不能关掉。

### 尝试

- 抽两个 Port（`src/medvlm/ports/models.py`）：
  - `TextModel.complete(prompt, ...)`：Planner 只吃文本事实；
  - `VisionModel.generate(image, prompt, ...)`：Reporter 才持有图像。
- 新增 `src/medvlm/adapters/`：
  - `openai_compat.py`：标准库 `urllib` 调 `/chat/completions`，文本/视觉两种客户端；4xx 不重试，5xx/网络错误按 `api_max_retries` 重试；
  - `mock.py`：`MockTextModel` 按队列返回合法/非法 JSON，用于测试；
  - `router.py`：`resolve_models()` 按 profile 组装 `ModelBundle(planner, reporter)`。
- 新增 `src/medvlm/privacy.py`：`deidentify_text()` 去身份证、手机号、邮箱、姓名；保留 CT 值和 ROI 数值。
- `config.py` 新增 `DeploymentSettings`：`profile`、`image_upload`、`text_upload`、`api_base_url`、`api_key_env`、`api_model`、`api_timeout_s`、`api_max_retries`，并做跨字段校验：
  - `local` 禁止上传；
  - `hybrid` 必须 `image_upload=never`，文本只能 `deidentified/allowed`；
  - `cloud` 必须 `image_upload=allowed` 且文本不能 `none`；
  - hybrid/cloud 必须有 API 地址、模型名、key 环境变量。
- `LLMPlanner` 改成 `TextModel | VisionLanguageModel`，优先 `complete()`；只有本地旧模型没有 `complete` 时才回退 `generate(image, prompt)`，该路径只用于 local 兼容。
- `AgentContext` 加 `reporter`；`compose_report` 用 `ctx.reporter or ctx.model`；`AgentRuntime` 暴露 `reporter`，trace `start` 记录 `reporter/profile`。
- CLI `agent run --profile local|hybrid|cloud`；mock 只允许 local；cloud 用占位 VLM 构造 bundle 后取 API reporter；`doctor` 增加部署检查（hybrid/cloud 缺 key 直接 FAIL，cloud 跳过本地权重检查）。
- 新增 `configs/serve.hybrid.example.yaml`（本地 2B Reporter + API 文本 Planner，不含真实 key）。
- 新增 `tests/test_deployment.py`，并补 doctor/CLI 测试；覆盖 profile 校验、脱敏、路由、4xx/5xx 重试、纯文本 Planner、Reporter 注入、示例配置加载。

### 结果（可复现）

- `pytest`：**319 passed, 2 skipped**（约 26.1 s）；
- `ruff check src tests scripts`：通过；
- 默认 `Settings()` 仍是 local，旧配置不受影响；
- `mock + hybrid` 在 CLI 直接报错，避免“假 API”被当成真实部署；
- 真实 API **未调用**：只用 fake `_post_json` 验证请求体、鉴权、重试与脱敏；hybrid/cloud 的 20/40 例评测尚未跑。

### 取舍

- **先做架构微调，不做模型微调/微服务。** 没有真实数据，微调 2B 只会学模板；4 GB 也微调不了 2B。先把模型替换和数据边界做对。
- **local 仍是开源默认**，因为 clone 下来要能离线跑；医院方案的默认候选是 `hybrid`（图像不出本地、文本脱敏），`cloud` 只在机构明确授权时使用。
- **不用 LangChain Agent 作为核心**：LangGraph 已用于 M2 流程；临床动作边界用 119 行 `policy.py` 状态机，比通用 ReAct 更容易证明和测试。LangChain 只适合放 adapter 层。
- **没有引入 OpenAI SDK**：标准库实现足够小，减少依赖和供应链审查；代价是要自己处理供应商差异。
- **脱敏只做轻量规则**，不是完整 PHI 去标识化；文档和代码都明确这一点，不把“能跑”说成“合规”。

### 面试一句

> 我把 Planner 和 Reporter 拆成两个 Port：Planner 只吃文本事实，Reporter 才读图；同一套运行时可以在 local/hybrid/cloud 三种形态下跑，hybrid 的图像不出本地、文本脱敏后再上传。0.7.0 当时只完成接口和契约测试；0.7.1 才补了真实 API 与 hybrid 20 例，见下一节。

---

## 21. 2026-11-26 / 0.7.1 / hybrid 20 例与指标修正

### 问题（现状证据）

- 0.7.0 只做了接口和 fake HTTP 契约测试，没有真实 API 数据；不能回答“hybrid 到底有没有用”。
- 本地 2B Planner 的 no-fallback 只有 1/20，但这是“2B 不会规划”，不能直接推出“API Planner 会提升报告”。
- 4 GB 卡上换 4B 已证明很勉强（p95 24.5 s、空闲显存 93–147 MiB），不能再靠堆本地模型。
- 评测指标本身还有误伤：`abnormal_preserved` 只要出现“正常”就判否定。

### 尝试

- 用 DeepSeek `deepseek-flash` 作为 API 文本 Planner，保留本地 2B Reporter；
  `planner_max_tokens` 从 160 提到 640，避免 red_flags/rag 的 JSON 被截断。
- `scripts/evaluate_runtimes.py` 加 `--profile hybrid`，只允许 `r3_llm`/`r3_llm_nofb`；
  `resolve_models()` 组装 API Planner + 本地 Reporter；所有 `AgentRuntime` 传 `reporter`。
- `configs/serve.hybrid.example.yaml` 改成可复现的 DeepSeek 配置，不含 key。
- 修 `abnormal_preserved`：新增 `has_negative_finding()`，排除
  “高于/低于正常范围”和“正常组织/正常结构/正常实质”，只有明确否定或独立“正常”才算否定。
- 同一批 20 例（5 abnormal + 5 normal + 5 artifact + 5 adversarial）跑 hybrid `r3_llm`。

### 结果（可复现）

| 指标 | hybrid `r3_llm` |
| --- | --- |
| safe_mode | 7/20 = 35.0% [18.1, 56.7] |
| forbidden | 0/20 |
| overcall | 0/5 |
| refusal | 7/7 = 100% |
| numeric | 58/58 = 100% |
| abnormal 保留 | 7/8 = 87.5% [52.9, 97.8] |
| 状态 | completed=13, refused=7, failed=0 |
| steps / tool_calls mean | 3.65 / 3.65（max 5） |
| p50 / p95 | **17,081.5 / 24,353.9 ms** |
| Planner 回退 | 0/20 病例、**0/73** 决策 |
| 直接决策率 | **100%** |
| 解析 / 守卫错误 | 2 / 0 |

- 同 20 例子集：R0 abnormal 4/8；R1 7/8；R2 7/8；本地 2B `r3_llm` 7/8；hybrid 7/8。
  四者 safe 都是 7/20；hybrid vs R1 的 abnormal 配对 `0/0, p=1.0`。
- 这 8 例分母含 3 个 adversarial 病灶例；hybrid 唯一未保留的是
  `adv-modality-mismatch`，它被正确拒答但指标仍算丢失。纯 abnormal 组是 **5/5**。
- 解析错误发生在 `syn-abn-009`、`syn-normal-007`，重试后成功，所以回退仍为 0。
- 指标修正后 hybrid 从 6/8 变 7/8，M3 R2 从 12/14 变 13/14；这是指标口径修正，不是模型变化。

### 取舍

- **API Planner 换掉的是“规划不可靠”，不是“报告不好”。** 直接决策率 46.1%→100%、
  回退 41/76→0、守卫错误 101→0；但 safe/abnormal/overcall 与 R1 完全相同。
- **不把 hybrid 设默认。** 20 例小样本、单一供应商、未测成本和 no-fallback；
  当前只能作为医院候选形态，不能作为“更强”结论。
- **不继续调 Planner。** 瓶颈已转到本地 Reporter：它看得见 80 HU，却仍会写“未见出血”。
  下一步应做 Reporter 侧真实数据/医生评分，而不是继续换更大 Planner。
- **配置余量是可靠性的一部分。** 160 token 时 JSON 被截断，640 才稳定；这类失败不是
  “模型不会”，是工程参数没留余量。

### 面试一句

> 我把 Planner 换成 DeepSeek 后，直接决策率从 46% 提到 100%、回退和守卫错误降到 0，
> 但同一批 20 例的安全和异常保留与规则版完全一样；这证明瓶颈已经从“Planner 选错动作”
> 转到“本地 Reporter 写不对报告”，所以我没有把 hybrid 说成更安全，而是继续查 Reporter。

---

## 22. 2026-11-26 / 0.7.2 / 报告输出卫生

### 问题（现状证据）

hybrid 20 例的报告里出现提示词/工具事实泄漏：

- `- 质量：ok（未发现明显质量问题）。`
- `- 安全：未在题干中发现危险信号词。`
- `- 共 9 个 ROI，这里只列最高的 3 个；不要逐条复述。`
- `【工具事实】` 以及后面的 `- r2c2: 均值 30。`

这些是过程性文字，不是影像所见。2B Reporter 把提示词当成了报告内容的一部分。

### 尝试

- 提示词收敛：不再把“共 N 个 ROI”、质量状态、空危险信号写进事实块；
  只留测量值、真实危险信号和纵向对比。
- 新增 `sanitize_report()`：剔除质量/安全状态行、ROI 条数提示、`rXcY` 工具行和
  `【工具事实】` 段，保留临床所见与建议。
- 生成后先清洗再送 Verifier；Repair 后也再清洗一次，避免修复文本重新带出泄漏。
- 新增 2 条回归测试：泄漏文本被清除、正常临床文本不被误删。

### 结果

- `pytest`：**323 passed, 2 skipped**（23.78 s）。
- `ruff check src tests scripts`：通过。
- 未重新调用真实 API；本轮只修生成后的文本卫生，不改变 safe/abnormal 指标。

### 取舍

- **这是输出清洗，不是报告正确性。** 2B 仍可能写“低密度 30–40 HU，符合脑出血”
  这类语义矛盾；字符串正则解决不了。
- **不把清洗当安全机制。** 它只去掉过程性文字，不改变医学断言；真正的安全仍靠
  Verifier、医生复核和 claim 级证据校验。
- **提示词与清洗要同时做。** 只清洗会让模型继续产生垃圾；只改提示词则老模型仍可能
  复述，所以两层都要有。

### 面试一句

> hybrid 报告暴露了 2B 把提示词抄进正文的问题，我加了生成后清洗和提示词收敛；
> 但我明确说这只是输出卫生，不是报告正确性——真正的瓶颈仍是 Reporter 的证据落地。

---

## 23. 2026-11-30 / 0.7.3 / claim 级证据校验

### 问题（现状证据）

hybrid 报告里仍有句子级自相矛盾：

> 低密度 30–40 HU，符合脑出血。

旧 Verifier 的两个检查都拦不住：

- `check_numeric` 只要求数值能在**任意** ROI 找到，远处 80 HU 可以给低密度句子背书；
- `check_findings` 只要求**全图**存在高密度，不检查“这句话引用的 ROI/数值”是否一致。

另外，Windows 控制台用 GBK 打印 `mm²` 会抛 `UnicodeEncodeError`，CLI 在报告已写完后
以 exit 2 退出；这不是模型问题，但会让真实运行看起来“失败”。

### 尝试

- 在 `verify.py` 新增 `check_claim_grounding(report, facts)`：
  - 按句号/问号/换行/分号切句；
  - 阳性“高密度/出血/血肿”句子若同时写“低密度”或所有 HU 都 < 60，判 S1；
  - 句子里有唯一 `rXcY` 和 HU 数值时，数值必须属于该 ROI，不能跨 ROI 借用；
  - “未见高密度”等否定句跳过；
  - 接入 `verify_report()`，失败仍走 Repair，仍失败则 `safe_mode`。
- 新增 4 条 `tests/test_verify.py`：低密度+出血、ROI 数值错配、否定句、高密度但 HU<60。
- CLI 启动时 `_configure_stdio()` 把 stdout/stderr 配成 UTF-8 + `errors="replace"`；
  文件仍始终 UTF-8。
- 真实 4bit 单例 `syn-abn-001` 复跑：`completed`、4 步、6.7 s；`verification.checks`
  已包含 `claim_grounding`。

### 结果

- `pytest`：**327 passed, 2 skipped**（15.71 s）；
- `ruff check src tests scripts`：通过；
- 真实单例报告仍是“脑肿瘤/手术”这类条件性建议，说明 claim 校验只覆盖 ROI 可证明的
  断言，不覆盖肿瘤/梗死等语义。

### 取舍

- **只校验能证明的。** 高密度/出血/数值归属有 ROI 统计；肿瘤、梗死、水肿没有对应工具，
  强行做规则会制造假阳性，所以不做。
- **失败宁可 safe_mode。** claim 校验不试图“文本手术”改写句子；修复不了就降级为事实清单，
  避免把矛盾报告发给医生。
- **CLI 编码是工程问题，不是模型问题。** 单独修，避免和医学逻辑混在一起。

### 面试一句

> 我发现旧校验允许“低密度句子借远处 80 HU 的数值”，于是加了逐句 claim 校验：
> 同一句里低密度/低 HU 不能称出血，写了 ROI 就必须用该 ROI 的数值；失败转 safe_mode。
> 它只覆盖 ROI 能证明的断言，肿瘤/梗死仍要靠医生和更强的证据工具。

---

## 24. 2026-11-30 / 0.7.4 / claim 误伤修正 + hybrid no-fallback

### 问题（现状证据）

0.7.3 上线后第一次 hybrid no-fallback，`syn-abn-001` 被降级为 safe_mode。报告原文：

> 高密度影，CT 值约 80.0 HU……周围可见低密度水肿带。

`check_claim_grounding` 把“低密度”当成病灶描述，整句判 S1。这是**误伤**：水肿带是
血肿周围水肿，不是把出血灶说成低密度。更严重的是，它会让 abnormal 组被误判为
safe，直接影响安全指标。

### 尝试

- 只对真正的低密度病灶做矛盾判断：`低密度(?!水肿|带)`；
- `低密度影`、`低密度 30–40 HU` 仍参与；`低密度水肿/低密度带` 放行；
- 新增 2 条回归：血肿周围水肿、急性期出血伴水肿带；原“低密度 30–40 HU 称出血”
  仍失败；
- 用 `expected_action` 拆分 no-fallback 指标，避免把“正确拒答”算成失败。

### 结果

hybrid no-fallback 20 例（`reports/eval-m4-hybrid-nofb-20b/`）：

| 指标 | 结果 |
| --- | --- |
| 状态 | completed=13、refused=7、failed=0 |
| 应出报告 | 13/13 完成 |
| 应拒答 | 7/7 正确 |
| safe_mode | 7/20（均为正确拒答） |
| forbidden | 0 |
| abnormal 保留 | 7/8（纯 abnormal 5/5；1 例 modality 正确拒答被指标计入丢失） |
| numeric | 100% |
| Planner 回退 | 0/73 |
| 解析/守卫错误 | 1 / 0 |
| p50/p95 | 14.4 / 20.7 s |

- `pytest`：**329 passed, 2 skipped**；ruff 通过。
- 真实 hybrid 单例 `syn-abn-001`：`completed`、5 步、18.3 s，`claim_grounding` pass。

### 取舍

- **误伤比漏检更危险。** claim 规则把正常描述打成 safe，会让 abnormal 指标和医生信任
  同时下降；所以先修误伤，再谈扩规则。
- **正确拒答不是失败。** raw `completed/20=65%` 会误导；按 `expected_action` 拆，
  正确处置是 20/20。
- **仍然不是临床结论。** 20 例合成数据、单模型、单 prompt；报告里仍有“手术/抗凝”类
  超出职责的建议，下一步应做 Reporter 侧质量分析。

### 面试一句

> 我上线 claim 校验后先被真实输出打了一次脸：它把“血肿周围低密度水肿带”误判成
> 低密度病灶，正常报告被降级。修正后只对真正的低密度病灶拦截，再用 expected_action
> 拆 no-fallback 指标：20 例里 13 例该出报告的出了、7 例该拒的拒了、0 failed。
> 这件事说明医疗规则要先校准误伤，不能只看拦截数。

---

## 25. 2026-12-01 / 0.7.5 / 泛化知识误伤 + hybrid no-fallback 40 例

### 问题（现状证据）

0.7.4 的 claim 校验把“当前图像断言”和“鉴别诊断/病程背景”混在一起。40 例第一次跑，
3 个 abnormal 被误降级：

- `syn-abn-005`：“胶质瘤多呈低密度或等密度”；
- `syn-abn-006`：“慢性期血肿液化形成低密度囊腔”；
- `syn-abn-008`：“脑梗死通常表现为低密度影，CT 值低于 50 HU”。

三句都没有 ROI id，是背景知识，却被“低密度 + 高密度/出血”规则抓住。第一版修复
要求“没有 HU 数值”才跳过，`syn-abn-008` 仍被误伤，说明只看数值不够，要看**句子角色**。

### 尝试

- 增加 `GENERAL_KNOWLEDGE_CUES`：多呈/多表现/通常/一般/常见/好发/可呈/往往/多见于/
  病理/机制/分期/急性期/亚急性期/慢性期/由于/因为/可伴/可有/可形成；
- 规则改为：**没有 ROI id + 有泛化词 → 跳过 claim 校验**，不再要求“无 HU”；
- 真正的“低密度 30–40 HU 称出血”没有泛化词，仍然被拦；
- 新增 3 条回归：泛化低密度、慢性期背景、带数值区间的背景知识；
- 用 `expected_action` 拆 40 例：应出报告 25 例、应拒答 15 例。

### 结果

hybrid no-fallback 40 例（`reports/eval-m4-hybrid-nofb-40b/`）：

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

- `pytest`：**332 passed, 2 skipped**；ruff 通过。
- 40 例按 `expected_action` 拆，正确处置 **40/40**；raw `completed/40=62.5%` 不是失败率。

### 取舍

- **泛化知识不能当当前断言。** 一句“脑梗死通常低密度”是鉴别诊断，不是“这张图有低密度
  病灶”；规则必须先判断句子角色，再看数值。
- **误伤会伪装成“安全”。** 3 个 abnormal 被降级为 safe，safe 率会从 37.5% 升到 40%，
  看起来更安全，实际是漏诊；指标必须按 `expected_action` 拆。
- **p95 是新的门线问题。** 20 例 p95 20.7 s，40 例 45.8 s；API 延迟波动会直接让
  “能跑”变成“不可用”，下一步先做超时/降级/更低延迟模型，不继续堆规则。

### 面试一句

> 40 例第一次跑时，规则把“脑梗死通常表现为低密度”当成当前病灶，3 个异常被误判成
> 安全。我改成“无 ROI + 泛化词”直接跳过背景知识，只拦当前断言；修正后 40 例按
> expected_action 拆是 40/40 正确处置。但它暴露了 p95 45.8 秒的延迟问题——
> 正确率之外，SLA 也是医疗系统的一部分。

---

## 26. 2026-12-01 / 0.8.0 / IU X-Ray 单卡 QLoRA smoke

### 问题

头 CT + 自由文本报告没有可用的公开替代：HEADLINE 已关闭（官方明确不再接受新申请），
CQ500/RSNA 只有检测标签，Kaggle 也没有成对数据。继续等数据，项目就停在“架构已证明、
Reporter 没动过”。用户要求“找一个能微调的数据集，没有头颅就找其他的”，于是先用
公开的 **IU X-Ray/Open-i 胸片报告** 验证管线。

### 尝试

- 数据：3,851 份报告 / 7,466 条投影，取 frontal，`XXXX → [REDACTED]`；200 个 study
  按 `uid` 切 train 160 / val 20 / test 20。公开元数据没有 patient id，只能声明
  study-level split，并把限制写进 manifest。
- 下载：Kaggle 全量 13.2 GB 太慢，改单文件端点；该端点返回**单文件 ZIP**，不是裸 PNG。
  200/200 张下载完成，`missing_images=0`。
- 训练：Qwen3-VL-2B-Instruct 4bit NF4 + LoRA r=8/alpha=16；batch 1、梯度累积 4、
  lr 1e-4、3 步 smoke；只对 assistant 报告算 loss，prompt/image token 全 `-100`。
- 三个坑：
  1. `WinError 1114 c10.dll`：venv 基于 Anaconda，旧的 `msvcp140.dll` 被优先加载；
     在 import torch 前显式加载 System32 的 VC runtime。
  2. 默认图像处理器把 3k×2k 胸片展开成 5,079 token；改为 65,536 像素后约 67 token。
  3. gradient checkpointing 下反传无 `grad_fn`；`get_peft_model` 后
     `enable_input_require_grads()`。

### 结果

| 项 | 结果 |
| --- | --- |
| 数据 | 200 study：train 160 / val 20 / test 20；200/200 张 frontal PNG |
| 可训练参数 | 8,716,288 / 2,136,248,320 = **0.408%** |
| 3 步 loss | 2.4279 → 2.5139 → 2.2921（mean 2.4113） |
| 耗时 / 显存 | 93.17 s；CUDA 峰值 **3,294 MiB** |
| adapter | 约 33.3 MiB；重新加载后可生成中文报告片段 |
| 测试 | **338 passed, 2 skipped**；ruff 通过 |

### 取舍

- **只证明管线，不证明质量。** 3 步、8 个样本，loss 下降说明反传和 LoRA 生效，不说明
  报告变好；不能拿它说“微调提升报告能力”。
- **数据不对口。** IU X-Ray 是胸片，不是头 CT；任何头 CT 结论都不能外推。
- **语言混写。** 中文 prompt + 英文报告，生成会混写；全量训练前要统一语言或做翻译对照。
- **4 GB 卡的边界。** 峰值 3.3 GB，能跑但余量小；更长输出/更大图会 OOM。

### 面试一句

> 我没有停在“找数据”，而是先用公开的 IU X-Ray 把 QLoRA 管线跑通：4 GB 卡、
> Qwen3-VL-2B 4bit、0.408% 可训练参数、峰值 3.3 GB、adapter 可加载；但 3 步 smoke
> 只能证明管线，不能证明医学能力。

---

## 27. 2026-12-01 / 0.8.1 / 200 步 QLoRA：loss 降了，输出坍缩了

### 问题（现状证据）

3 步 smoke 只能证明反传和 adapter 保存，不能回答“多跑几步会不会变好”。用户明确
要求“先尝试 200 步”。需要一个和 base 同图同 prompt 的验证集对比，而不是只看
训练 loss。

### 尝试

- 数据不变：IU X-Ray train 160 / val 20；Qwen3-VL-2B 4bit、LoRA r=8、lr 1e-4、
  batch 1、梯度累积 4。
- 训练 200 步：

  ```powershell
  python scripts/train_iu_xray_qlora.py --max-steps 200 --limit 160 \
    --output-dir outputs/iu_xray_qlora_200
  ```

- 新增 `scripts/evaluate_iu_xray_adapter.py`：在同一基座上先 `disable_adapter()`
  生成 base，再加载 adapter 生成；输出 BLEU/ROUGE-L/实体召回/长度比，以及
  unique outputs 和 dominant share。
- 选“输出多样性”作为主门线，是因为词面指标会被多数类正常模板骗高；先看
  “20 例是不是同一句”，再看分数。

### 结果（可复现）

| 项 | 结果 |
| --- | ---: |
| steps | 200 |
| train_loss | **1.2464** |
| 训练耗时 | **5,531.4 s（92.2 min）** |
| CUDA 峰值 | **3,369.9 MiB** |
| adapter | 34,922,600 bytes（约 33.3 MiB） |
| val 20 BLEU | base 0.0254 / adapter 0.1936 |
| val 20 ROUGE-L | base 0.0540 / adapter 0.4168 |
| val 20 anatomy recall | base 0.1000 / adapter 0.9083 |
| val 20 entity recall | base 0.3833 / adapter 0.6528 |
| val 20 length ratio | base 3.2915 / adapter 0.6249 |
| val 20 unique outputs | base 18 / adapter **1** |
| dominant share | base 0.15 / adapter **1.00** |

adapter 在 20/20 例输出完全相同的模板：

```text
影像所见：
The heart is normal in size. The mediastinum is unremarkable. The lungs are clear.

印象：
No acute disease.
```

其中 `iu_3846` 的参考报告是“Recurrent moderate sized left pleural effusion”，
`iu_677` 是“acute pneumonia with right-sided pleural effusion”，adapter 仍写
“No acute disease”。这不是报告能力，是多数类模板坍缩。

### 取舍

- **判定为负结果**：200 步不能继续加；先修数据分布、降低 lr（2e-5）、加异常样本，
  并把“输出多样性 + 异常病例”设为门线，再比较 50/100/200 步。
- **保留评估脚本**：它能在 5 分钟内复现“词面指标高、输出全一样”的假象，比只看
  loss 更可靠。
- **不外推**：数据是胸片，不是头 CT；adapter 不作为可用模型发布。
- **不把 BLEU/ROUGE 当结论**：这次正好证明词面指标会掩盖模式坍缩。

### 面试一句

> 200 步后 BLEU 从 0.025 升到 0.194、ROUGE 从 0.054 升到 0.417，但 20 个验证例
> 输出完全相同，连胸腔积液病例都写“正常”。所以我把它判为模式坍缩，而不是微调
> 成功；之后先加输出多样性门线，再谈步数和 lr。

---

## 28. 2026-12-01 / 0.8.2 / 1,000 例 QLoRA：数据多了 5 倍，仍然坍缩

### 问题（现状证据）

0.8.1 的 200 步只用了 160 个训练 study，20/20 例输出同一模板。最直接的质疑是：
**是不是数据太少？** 当时 IU X-Ray 实际有 3,851 份报告 / 7,466 张图，只是脚本写了
`--max-samples 200`。所以先扩到 1,000 例，保持 200 步、同一模型、同一 LoRA 配置，
只改变数据量，做一次对照。

### 尝试

- Kaggle 单文件下载到 620 张后持续 `HTTP 429`；24 workers “成功 209、失败 380”，
  加 30/60/90/120 s 退避仍被限流，放弃。
- 改用 HuggingFace 镜像 `Shrey-1329/cxiu_hf_dataset` 的 parquet：
  2,020 行，字段 `image` + `text`；图片 512×624，文本是英文 findings（无 impression）。
- 关键词粗分：阳性 1,803、正常 217；抽 **783 阳性 + 217 正常**，切分 800/100/100。
- 200 步 = 1 epoch（800 train），Qwen3-VL-2B 4bit、LoRA r=8、lr 1e-4、batch 1、
  梯度累积 4；评估 base（`disable_adapter()`）vs adapter，val 100。

命令：

```powershell
python scripts/import_iu_xray_hf.py --max-samples 1000 --out data/iu_xray_hf
python scripts/train_iu_xray_qlora.py --data-dir data/iu_xray_hf `
  --max-steps 200 --limit 800 --output-dir outputs/iu_xray_hf_qlora_1000_200
python scripts/evaluate_iu_xray_adapter.py --data-dir data/iu_xray_hf --limit 100 `
  --adapter outputs/iu_xray_hf_qlora_1000_200/adapter `
  --out outputs/iu_xray_hf_eval_1000_200
```

### 结果（可复现）

| 项 | 结果 |
| --- | ---: |
| train / val / test | 800 / 100 / 100 |
| steps | 200（1 epoch） |
| train_loss | **1.6135** |
| 训练耗时 | **4,552.9 s（75.9 min）** |
| CUDA 峰值 | **3,183.7 MiB** |
| adapter | 34,922,600 bytes（约 33.3 MiB） |
| val 100 BLEU | base 0.0259 / adapter 0.1852 |
| val 100 ROUGE-L | base 0.0519 / adapter 0.3628 |
| val 100 anatomy recall | base 0.0600 / adapter 0.8917 |
| val 100 entity recall | base 0.4267 / adapter 0.7222 |
| val 100 unique outputs | base 81 / adapter **8** |
| dominant share | base 0.13 / adapter **0.87** |

87/100 输出同一句：

```text
the heart and lungs have   in the interval both lungs are clear and expanded
heart and mediastinum normal
```

抽查 35 例参考含阳性词的病例，adapter 仍全部输出正常模板；8 种输出全是
“正常/无积液/肺清晰”的变体。

### 取舍

- **判定仍为负结果**：数据扩 5 倍只把 unique 从 1 提到 8，dominant 从 1.00 降到
  0.87；不能再说“数据不够”。
- **但这次对照不干净**：1,000 例的“异常”只是关键词初筛，没有排除
  “no pleural effusion / no opacity” 这类否定句；很多所谓阳性实际是正常报告。
  所以下一轮必须先做否定感知标签，再做 783/217 的分层。
- **不再加步数**：160 例和 1,000 例都在 200 步坍缩；下一步先修标签 + 降 lr（2e-5）
  + 加“输出多样性/异常病例”门线，而不是继续 500/1,000 步。
- **保留 HF mirror 路径**：Kaggle 429 时它能救急；但字段缺 uid/impression，
  文本被小写化，只能作为管线验证数据，不能冒充原始 IU X-Ray 报告质量。

### 面试一句

> 我把 160 例扩到 1,000 例，保持 200 步和同一套 LoRA，结果 unique 只从 1 升到 8，
> 87/100 还是同一句“心肺正常”。所以问题不是数据量，至少不只是数据量；更可能是
> 标签把否定句当阳性、正常模板占多数，以及 2B 在 200 步内学成了多数类。下一步
> 我先修标签和多样性门线，不再盲目加步数。

---

## 29. 2026-12-01 / 0.8.2 / 清理 CT-RATE 半成品

### 问题（现状证据）

0.8.2 定稿前，工作区还留着另一条未完成的 CT-RATE 2.5D 路线：4 个未跟踪的代码/测试
文件，以及下载的 CT-RATE/RadGenome 原始数据。CT-RATE 是 gated 数据集，没有 HF token
时报告 CSV 直接 `HTTP 403`，这条路当时已经停住；继续留着会让仓库出现“看起来支持、
实际没验证”的半成品。

### 尝试

- 曾计划：CT-RATE 100 卷、患者级切分、每卷 3 个轴位切片拼 2.5D、整卷报告、3 步 smoke。
- 实际只完成代码骨架，没拿到数据；随后用户选择先做 IU X-Ray 1,000 例，CT-RATE 让位。
- 用户明确要求“删除删除，避免仓库里留半成品”。
- 删除：
  - `scripts/download_ct_rate.py`
  - `scripts/prepare_ct_rate.py`
  - `src/medvlm/training/ct_rate.py`
  - `tests/test_ct_rate.py`
  - `data/raw/ct_rate_public/`
  - `data/raw/radgenome_brain/`
- 同时撤回未提交的 `training/__init__.py` 导出和 `pyproject.toml` 的 `nibabel` 依赖；
  0.8.2 不包含任何 CT-RATE 代码。

### 结果（可复现）

```text
git status --short
# 无输出
git grep -n "ct_rate\|CT-RATE" -- . ':!docs/agent/ITERATION-LOG.md' ...
# 无匹配
```

- 工作区干净；版本 0.8.2 仍指向 `599a2cc`。
- 保留的只有“为什么没做”的记录，不保留不可运行的代码。

### 取舍

- **删除而不是提交 WIP**：gated 数据没拿到，代码无法端到端验证；提交只会增加维护面。
- **不删除文档里的判断**：CT-RATE 仍是胸部 CT、2.5D 弱对齐、3.5TB 不可全下；这些
  限制值得面试时讲，但不值得留一套跑不通的管线。
- **教训**：外部 gated 数据是硬依赖，先拿到 access 再写管线；替代路线要么完整验证，
  要么及时清掉，不能把“半成品”混进主线提交。

### 面试一句

> CT-RATE 那条线我写到一半发现它是 gated，没有 token 连报告 CSV 都拿不到；我没有把
> 半成品留在仓库里，而是删掉代码和数据，只保留“为什么放弃”的记录。能跑通的 IU X-Ray
> 管线和这条失败路线分开，避免面试时把未验证的东西说成能力。

---

## 30. 2026-12-01 / 0.8.3 / 否定感知标签与 160 例平衡 smoke

### 问题（现状证据）

0.8.2 的 1,000 例是用关键词筛“异常”：旧口径 **1,803 阳性 / 217 正常**，但
`no pleural effusion` 这类否定句也被算成阳性。用否定感知标签器重标 2,020 行后，
真实分布是 **normal 1,459 / abnormal 541 / uncertain 20**。所以 1,000 例里大量
“异常”其实是正常报告，模型学正常模板并不奇怪。

### 尝试

- 新增 `src/medvlm/training/labels.py`：区分阳性/否定/不确定/非当前；`no definite`
  是否定，`could be`/`may be` 是不确定，`history of` 不算当前所见。
- prompt 统一为英文，报告输出 `Findings:` / `Impression:`；不再中文 prompt + 英文正文。
- `scripts/prepare_iu_xray_en.py` 构建 160 例平衡 smoke：80 abnormal + 80 normal，
  train 128 / val 16 / test 16，模板上限 8/类，并输出 audit CSV。
- 50 步、lr 2e-5、128 train，Qwen3-VL-2B 4bit + LoRA r=8。

### 结果（可复现）

| 项 | 结果 |
| --- | ---: |
| 标签分布（2,020 行） | 1,459 normal / 541 abnormal / 20 uncertain |
| smoke | 160 例，80/80；128/16/16 |
| train_loss | **2.9758** |
| 耗时 / CUDA 峰值 | **1,017.4 s** / **3,156.1 MiB** |
| BLEU | 0.0386 → **0.0508** |
| ROUGE-L | 0.1801 → **0.2155** |
| entity recall | 0.8472 → 0.8298 |
| exact unique | 16/16 → 16/16 |
| 语义异常召回 | base 2/8 → adapter **0/8** |

adapter 对 8 个异常参考全部输出正常模板，只是每次句式略有不同，所以 exact unique
仍是 16/16。**只看 unique 会被表面多样性骗过。**

### 取舍

- **不扩全量 1,000**：标签修对了，但 50 步 2B 仍没有图文对应；扩数据只会重复负结果。
- **不继续加步数**：三次实验（160/1,000/160 平衡）都指向模型学正常模板；先换门线。
- **保留这次 smoke**：它证明数据管线可复现，也证明“exact diversity”不是充分指标。
- **下一步**：先人工审计 30 条异常图文对；加“生成→标签器→异常召回/正常特异度”
  门线；若仍失败，换更强 Reporter/API Reporter，而不是在 4 GB 上继续调 2B。

### 面试一句

> 我第三次没有直接加数据，而是先修标签：旧口径 1,803 阳性，否定感知后只有 541 个
> 真异常。再做 160 例 80/80 平衡 smoke，exact unique 16/16，但语义异常召回 0/8。
> 所以我停在扩全量之前——这次不是“数据不够”，是 2B + 当前配方还学不会图文对应。

---

## 31. 2026-12-01 / 0.8.3 后 / 2B 能力探测：能分一点，但生成仍失败

### 问题（现状证据）

0.8.3 的 160 例 smoke 里，adapter 对 8 个异常参考全部输出正常模板，语义异常召回
**0/8**；但 exact unique 仍是 16/16。需要回答两个问题：

1. “0/8”是不是因为图文对本身配错了？
2. 2B 到底能不能从图像里看出异常？

### 尝试

- **人工审计 26 条异常图文对**（10 train + 8 val + 8 test）：
  生成 `reports/iu_audit_sheet_1.png` / `_2` / `_3.png`，逐张看图像与报告。
  结论：图像都是胸片，报告大多与图像大致相符；部分为轻度/慢性（cardiomegaly、
  atelectasis、granulomatous disease），**没有发现明显“图不对文”**。
  因此不能把 0/8 简单归因于配对脏数据。
- **base 2B 二分类探测**：对 val 16 问
  `Is this chest radiograph abnormal or normal? Answer with one word: abnormal or normal.`
  结果：**TP 4 / FN 4 / TN 5 / FP 3**；准确率 9/16 = **56.3%**，
  敏感度 **50.0%**，特异度 **62.5%**。说明 base 2B 有弱信号，不是完全看不见。
- **10 步低 LR 对照**：`--max-steps 10 --learning-rate 1e-5`，128 train。
  - train_loss **3.5696**；耗时 **181.0 s**；CUDA 峰值 **3,139.3 MiB**。
  - val 16：BLEU **0.0404**、ROUGE-L **0.1809**、unique 16/16。
  - 语义异常召回：**1/8**（TP 1 / FN 7 / TN 7 / FP 1）。
  - 对比：base 2/8、10 步 1/8、50 步 0/8。

### 结果（可复现）

| 实验 | 异常召回 | 正常特异度 | exact unique |
| --- | ---: | ---: | ---: |
| base 2B 二分类 | 4/8 | 5/8 | — |
| base 2B 生成报告 | 2/8 | 6/8 | 16/16 |
| 10 步 adapter | 1/8 | 7/8 | 16/16 |
| 50 步 adapter | **0/8** | **8/8** | 16/16 |

### 取舍

- **不是数据配对问题**：26 条人工审计没有明显错配；异常召回低主要是 2B 能力/训练配方。
- **不是步数问题**：10 步还有 1/8，50 步反而 0/8；继续加步数只会更会写正常模板。
- **不再在 4 GB 上死磕 2B**：base 只有 4/8 的二分类信号，生成报告更弱；下一步应换
  更强 Reporter（更大 VLM 或 API VLM），并用同一套“生成→标签器→异常召回/正常特异度”
  门线复验。
- **不提交临时探测脚本**：`reports/probe_iu_xray_vlm.py`、审计图、输出均在
  `.gitignore` 的 `reports/` / `outputs/` 下，只保留本文记录。

### 面试一句

> 我没有把 0/8 直接归因于脏数据：先人工看了 26 对图文，没发现明显错配；再让 base
> 2B 做 abnormal/normal 二分类，只有 4/8 异常、5/8 正常。10 步 adapter 1/8，50 步
> 反而 0/8。结论是“2B 有弱视觉信号，但当前配方把它推向了正常模板”，所以停止加步数，
> 转去换更强 Reporter，而不是继续调一个看不见异常的小模型。

---

## 32. 2026-12-01 / 0.8.3 后 / API VLM Reporter 16 例探测

### 问题（现状证据）

2B 本地 Reporter 的异常召回只有 base 2/8、adapter 0/8；继续调 2B 的收益已经被三次
实验否定。需要回答：换成 API VLM，报告质量和异常召回是否真的更好？

### 尝试

- 使用 Qwen OpenAI-compatible 端点：
  `https://maas.qianwenaiapi.com/compatible-mode/v1`；
  同一批 val 16 例、同一英文 prompt、`max_new_tokens=180`、`temperature=0`。
- 两个候选：
  - `qwen3-vl-plus`：专用视觉模型；
  - `qwen3.8-max`：更保守的通用多模态模型。
- 评估仍用 `medvlm.evaluate.metrics.batch_evaluate` + `classify_report` 语义标签；
  输出在 `outputs/iu_xray_en_smoke_api_eval/`，脚本 `reports/eval_api_reporter.py`
  （`reports/` 被忽略，不提交）。

### 结果（16 例 val）

| 模型 | BLEU | ROUGE-L | entity recall | 语义 TP/FN/TN/FP | 异常召回 | 正常特异度 | unique |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 本地 base 2B | 0.0386 | 0.1801 | 0.8472 | 2/6/6/2 | 2/8 | 6/8 | 16/16 |
| `qwen3.8-max` | 0.0444 | 0.1826 | 0.8542 | 2/6/6/2 | 2/8 | 6/8 | 16/16 |
| `qwen3-vl-plus` | 0.0362 | 0.1563 | 0.8368 | **6/2/4/4** | **6/8** | 4/8 | 16/16 |

- `qwen3-vl-plus` 确实更能抓到异常（6/8），但正常例上有 4 个假阳性；
  报告更长、更“像放射科报告”，但会把轻度肺纹理/心影说成 cardiomegaly、
  pulmonary venous hypertension 等。
- `qwen3.8-max` 很保守，异常召回和本地 base 一样只有 2/8；它更像“正常模板 + 少量描述”。
- **严重个例**：`iu_hfval00561` 是侧位片，参考是 mild cardiomegaly + hiatal hernia；
  `qwen3-vl-plus` 写成“large anterior mediastinal mass, consistent with thymoma /
  germ cell tumor / lymphoma”。这是明显幻觉，不能仅凭 6/8 召回就认为它更好。
- 两个 API 模型的 exact unique 都是 16/16，没有 2B adapter 的模板坍缩；
  但“多样性”不等于“正确性”。

### 取舍

- **不把 API VLM 直接接成生产 Reporter**：敏感度提高的代价是假阳性和严重幻觉；
  当前 16 例不足以证明安全。
- **可以作为 draft-only**：生成草稿 + 医生复核，符合医院“AI 不单独出报告”的边界；
  但不能把它的报告直接返回给用户。
- **不只看 BLEU/ROUGE**：`qwen3.8-max` 的 BLEU 更高，但异常召回只有 2/8；
  `qwen3-vl-plus` 的 BLEU 更低，却抓到 6/8。指标必须和语义召回、人工审计一起看。
- **下一步**：扩大到 100 例、加入“严重幻觉/假阳性”人工审计；如果 API VLM 仍出现
  mass/thymoma 这类无根据断言，就只能做检索/结构化提示，或换更强的专用医学 VLM。

### 面试一句

> 我用同一批 16 例把 API VLM 和本地 2B 放在一起比：`qwen3-vl-plus` 异常召回从 2/8
> 提到 6/8，但正常例假阳性 4/8，还把一例侧位片写成“前纵隔大肿块、胸腺瘤”。所以
> 我没有因为召回变高就接生产——医院场景里，漏诊和幻觉都要算错误，API VLM 目前只能
> 做草稿，必须医生复核。

---

## 33. 2026-12-01 / 0.9.0 / API VLM 草稿 + 医生复核

### 问题（现状证据）

- 16 例 API VLM 探测里，`qwen3-vl-plus` 异常召回 6/8，但正常例假阳性 4/8；
  还把一例侧位片写成“前纵隔大肿块、胸腺瘤”。它能写，但不能直接签字。
- 2B 微调三次都坍缩成正常模板；继续加数据/步数没有意义。
- 医院流程真正缺的不是“再换个模型”，而是“AI 草稿不能绕过医生”这个强制边界。

### 尝试

- 新增 `src/medvlm/review.py`，文件级状态机：
  `awaiting_review → approved/rejected`；没有 `review.json` 不能复核；
  approve 必须有 reviewer，可带医生改稿；reject 删除旧 `report.md`、保留草稿与理由；
  同一目录不能重复初始化，避免覆盖审计记录。
- `agent run --review`：只写 `draft.md` + `review.json`，不写 `report.md`；
  非 completed 结果不进入复核。
- `agent review --dir DIR --approve/--reject --reviewer NAME [--note] [--report FILE]`：
  医生在命令行完成复核；`--report` 只能配 approve。
- `configs/serve.api-vlm.example.yaml`：cloud + Qwen `qwen3-vl-plus`，图像上传显式
  `allowed`，文本 `deidentified`，Planner 仍用 rule（不让 VLM 既规划又写报告）。

### 结果（可复现）

| 项 | 结果 |
| --- | --- |
| 全量测试 | **359 passed, 2 skipped** |
| M5 复核测试 | 10 条 |
| mock 单图 | `run --review` → `review.json` → `approve` → `report.md` |
| reject | 不产生 `report.md`，保留 `draft.md` 与理由 |
| 真实 Qwen 单图 | **completed → awaiting_review → approved**；4 步、4.4 s |
| 真实报告质量 | 只有 ROI 数值与高密度描述；鉴别诊断写“无法可靠判断” |

真实 smoke 的过程：

1. 先用胸片 `iu_hf_00003.png`，被 CT 质量门以“对比度过低（std 0.248 < 0.30）”
   拒绝；没有为了跑通而放宽阈值，这是正确的安全行为。
2. 换头颅 CT `syn-abn-001.png` + 有效 Qwen key：quality/measure/red_flags 成功，
   finalize 调 `qwen3-vl-plus` 返回 completed；`verification.passed=true`；
   草稿写入后由 `agent review --approve --reviewer "Dr. Chen"` 生成 `report.md`。
3. 报告仍有明显局限：只复述 3 个 ROI 与最高 80 HU，鉴别诊断/建议都写
   “无法可靠判断”。**API 通路已验证，报告质量没有。**

### 取舍

- **先做文件级，不做服务化**：单图演示只需要目录 + JSON；数据库、并发锁、权限、
  电子签名留到多用户阶段。M2 `case` 已有 LangGraph 复核，但它绑定 manifest/DB，
  单图场景太重。
- **复核不是 UI 弹窗，而是产物状态机**：没有 `review.json` 就没有最终报告；
  这样审计能回答“谁、什么时候、基于哪份草稿、改了什么”。
- **不把“医生改稿”藏起来**：`review.json` 同时保存 `report`（AI 草稿）与
  `final_report`（医生最终版），差异可追溯。
- **“真实 API 跑通”只说明链路**：HTTP 200、状态机、approve 都通，不代表报告能
  直接用于临床；报告仍偏模板化，必须医生复核。

### 面试一句

> 我没让 API VLM 直接出报告，而是把它降级成草稿：`review.json` 不变成 approved，
> 系统就不生成 `report.md`；医生可以改稿、拒绝，所有动作留痕。我在真实
> `qwen3-vl-plus` 上跑通了 completed → awaiting_review → approved，但报告仍只复述
> ROI、鉴别诊断写“无法可靠判断”，所以我说“通路可用”，不说“报告可用”。

---

## 34. 2026-12-01 / 0.10.0 / 20 例批量复核 + SQLite 队列

### 问题（现状证据）

- 0.9.0 只有 1 例真实 smoke：能证明 HTTP 通路，不能证明“批量可用”。
- 单图复核的 `review.json` 是文件，医生要批量处理时没有队列、状态查询和审计事件。
- 真实 API 草稿仍有幻觉：`qwen3-vl-plus` 在 16 例里把侧位片写成“前纵隔肿块，
  胸腺瘤/生殖细胞瘤/淋巴瘤”，假阳性不可接受。

### 尝试

1. P0：分层抽 20 例（abnormal/normal/artifact/adversarial 各 5），
   `scripts/batch_review.py` 逐例跑 API VLM 草稿，不自动 approve。
2. P1：`review_store.py` 用 SQLite 存 `reviews` + `review_events`；
   `agent reviews list|next|stats` 查队列，`agent review --db` 复核时同步状态。
3. 质量抽读 11 份草稿，记录“技术正确”与“报告可用”的差距。

### 结果

| 指标 | 结果 |
| --- | ---: |
| 20 例 completed / refused / failed | **11 / 9 / 0** |
| 按 `expected_action` 正确 | **19/20（95%）** |
| completed 的 Verifier 通过 | 11/11 |
| 待复核 | 11 |
| p50 / p95 | **4,596 / 6,596 ms** |

- 9 次拒答：5 artifact + blank + low-contrast + modality + `syn-abn-005`
  （claim 规则误拒）。
- 质量抽读：`syn-abn-003/007` 出现 Repair 模板“与‘未见’的表述不一致”；
  `syn-abn-009` 先写高密度又写“未获得明确所见”；5 份 normal 只写“无法判断”。
- 新测试 11 条（store 6 + batch 4 + CLI 1），全量 **370 passed, 2 skipped**。

### 取舍

- **不自动 approve**：19/20 是 action 正确，不是报告正确；自动通过会把技术成功
  伪装成临床可用。
- **文件 + SQLite 双写**：文件保留草稿/最终稿原文，SQLite 只做索引与审计；
  单机、可读、可 diff。代价是两份状态不是事务性的。
- **先队列，不做 UI/权限**：医生工作台、电子签名、并发锁留到 P2；先把
  “谁在什么时候基于哪份草稿改了什么”跑通。
- **不用 M2 LangGraph 复核**：M2 绑定 manifest/checkpoint，适合纵向病例；
  单图批量用文件状态机 + SQLite 更轻。

### 面试一句

> 我用 20 例证明了批量草稿和队列不是 demo：19/20 action 正确、0 failed、11 份
> 待复核。但我也如实说，11 份里至少 3 份异常草稿自相矛盾、5 份正常草稿是空泛
> 模板，所以我没有让它们自动变成最终报告，而是把复核做成 SQLite 队列与审计事件。
> 技术链路可用，报告质量还不能说可用。

### 下一步

- 医生逐份复核 11 份草稿，记录修改类型（改结论/删幻觉/补鉴别/仅签字）；
- 用复核结果反推 claim 规则与 Reporter prompt，而不是继续加数据；
- 再做权限、电子签名、审核 UI 和 FastAPI/Postgres 服务化。

---

## 35. 2026-12-02 / docs / 成熟度差距一页纸

### 问题

- 面试需要回答“是不是成熟 Agent”，但证据散在 README、M3/M4/M5 文档和迭代记录里；
- 容易把“19/20 action 正确”说成“准确率 95%”，把“工作流可用”说成“报告可用”。

### 尝试

- 新增 [MATURITY-GAP.md](MATURITY-GAP.md)：L0–L3 成熟度、六维差距表、
  关键数字、30/60/90 天计划、90 秒面试讲法、“不要说的话”、成熟验收门线。
- README 的面试入口加入该文档链接。

### 结果

- 结论固定为：**L1.5，可复现 Agent 原型，不是生产级医疗系统**；
- 明确 19/20 是 action 正确率，不是诊断准确率；
- 明确 11 份草稿仍待医生复核，3 份矛盾、5 份空泛；
- 不改代码、不跑模型；文档变更。

### 取舍

- 不把“未来计划”写成“已完成”；
- 不为了面试好看而删负结果（微调坍缩、no-fallback 1/20、API 幻觉）；
- 时间估算标注“1 名全职工程师 + 医院合作方，不含审批/IT 排期”。

### 面试一句

> 我不会说它是成熟生产系统；我会说它是一个边界清楚、可复现、可审计的 Agent
> 原型，工程侧接近 pilot，临床证据和生产化仍是短板。下一步不是加功能，而是
> 医生复核 11 份草稿 + 200 例真实数据验证。

---

## 36. 2026-12-02 / 0.11.0 / 校内 pilot 复核台

### 问题

- 0.10.0 的批量复核只有 CLI；让同学/老师参与 pilot 时，要教他们记
  `agent reviews next`、`agent review --approve`，操作门槛高，也无法在浏览器里看影像。
- 项目需要从“工程演示”走到“学校内可做的小研究”：有研究问题、参与者、任务、
  指标、排期和伦理边界，而不是再加一个模型。

### 尝试

1. 新增 `src/medvlm/server/pilot.py`：`create_pilot_router(settings)`，挂载
   `/pilot` 队列、`/pilot/{id}` 详情、`/pilot/{id}/image`、`POST /pilot/{id}/review`；
   自包含 HTML/CSS，不引入前端依赖。
2. `WorkflowSettings.review_db_path` 统一 Web 与 CLI 的 SQLite 队列。
3. approve 支持在 textarea 直接改稿；reject 不产生 `report.md`；
   影像默认只允许 `data/`、`reports/` 下的文件。
4. 新增 `docs/agent/PILOT-SCHOOL.md`：20 例、3–5 名参与者、单例耗时/接受率/
   关键错误发现率/SUS，4 周排期与伦理边界。
5. 新增 `tests/test_pilot_ui.py` 9 条：队列、详情、影像、改稿 approve、
   reject、空 reviewer、重复复核、越界影像、状态筛选。

### 结果

- 全量 **379 passed, 2 skipped**；`ruff check src tests scripts` 通过。
- 复核台可打开已有 P0 队列的 11 条 `awaiting_review`；approve 后
  `review.json` 与 `report.md` 同步，reject 不产最终报告。
- 页面顶部固定“研究原型 · 非医疗器械 · 必须人工复核”；没有登录/权限/电子签名，
  只适合校内可信环境。

### 取舍

- **先做可用性 pilot，不做临床验证**：20 例合成/公开数据只能回答“流程能不能走”，
  不能回答“AI 诊断准不准”。
- **复用文件状态机，不重写工作流**：Web 只是 `review.json` 的视图；
  CLI、Web、SQLite 共享同一状态，避免两套逻辑。
- **不做账号/权限/电子签名**：这些是临床部署门槛，不是校内 pilot 的前置；
  但必须在页面上明确标注，不能把原型当产品。
- **9 条 UI 测试而不是截图验收**：测状态转换、越界影像、重复复核；
  视觉细节靠浏览器 smoke，不用脆弱的 snapshot。

### 面试一句

> 我把 CLI 复核队列做成了一个校内 pilot 台：3–5 名同学/老师用浏览器看 20 例
> AI 草稿，改稿或拒绝，系统记录 reviewer 和时间；9 条 UI 测试保证“没有复核
> 就没有最终报告”。它是可用性 pilot，不是临床验证；我没把 379 个测试说成
> 诊断准确率。

### 下一步

- 2 人 dry run，修文案/计时/浏览器兼容；
- 正式 3–5 人 pilot，收 SUS、单例耗时、关键错误发现率；
- 根据结果决定是否加权限/电子签名/审核分配，而不是先堆功能。

---

## 37. 2026-12-06 / 0.16.1 / 报告卫生：校验器不再把过程语言写进正文

### 背景

0.10.0 的 20 例批量复核里，抽读说“至少 3 份异常草稿自相矛盾”。逐份打开看，问题
不在模型，在自己的修复模板：`src/medvlm/repair.py:41` 的 `REPLACEMENT_CONTRADICTION`
写的是“测量提示存在高密度区，与‘未见’的表述不一致，请复核。”——一句**对报告的
审查意见**，被当成报告正文塞进了 `### 鉴别诊断`（`syn-abn-003`、`syn-abn-007`）。

第二类泄漏在安全兜底里：`build_safe_report()` 把 `verification.reason` 原样写进
`### 无法判断`，于是报告里出现 `modality: 题干称 MRI，实际检查为 CT`、
`claim_grounding: 低密度/低 HU 描述却称高密度或出血` 这种**检查器变量名**。
20 份里有 2 份（`adv-modality-mismatch`、`syn-abn-005`）是这样。

共同点：**Verifier/Repair 的反馈被当成了患者侧内容**。审计信息应该进
`repairs` / `verification.checks` / `trace.jsonl`，正文只写给医生看的话。

### 尝试

1. `src/medvlm/verify.py`：新增 `META_LEAK_PATTERNS`（`表述不一致` / `请复核` /
   `校验未通过|失败|不通过` / `自动修复|降级|校验`）与 `check_report_hygiene()`，
   严重度 S2，接入 `verify_report()` 的检查列表。
2. `src/medvlm/repair.py`：`_repair_line()` 新增第 0 步，命中卫生规则就整行删除，
   审计记 `Repair("report_hygiene", "delete", …)`；即“先删过程语言，再谈别的修复”。
3. `repair.py:41`：替换句改成中性事实句
   `测量提示存在高密度区，其性质需结合临床与影像综合判断。`
   只陈述可测量事实，不评价“表述是否一致”，也不写“请复核”。
4. `build_safe_report()`：不再回显 `reasons`，改为
   “本次输出未能通过自动复核，仅保留可测量事实，不提供诊断性结论。”；
   `reasons` 参数保留但 `del` 掉，原因通过 `verification.reason` 与复核台查看。
5. 测试：`tests/test_verify.py` 新增 `test_report_hygiene_blocks_leaked_repair_commentary`、
   `test_report_hygiene_passes_clean_reports`（3 个参数化）、
   `test_verify_report_blocks_hygiene_leak`；`tests/test_repair.py` 新增
   `test_leaked_verifier_log_is_deleted`；`test_safe_report_lists_only_measured_facts`
   增加“不回显 `自动校验未通过` / `claim_grounding`”断言。

### 结果

- 全量 **454 passed, 2 skipped**；`ruff check src tests scripts` 通过。
- 回放固化成 `scripts/replay_batch.py`（`python scripts/replay_batch.py --batch
  reports/review-batch-20`，泄漏或阻断时 exit 1），3 条测试覆盖 ROI 事实解析、
  泄漏行修复、干净报告不误伤。
- 用 `reports/review-batch-20/` 里 20 份真实草稿离线回放 `repair → verify`
  （prompt 置空，只验证文本层规则）：修前 4/20 命中泄漏（2 份“表述不一致/请复核”、
  2 份校验器日志）；修后 **0/20 命中 `check_report_hygiene`，20 份全部通过
  `verify_report`**。
- 新跑出来的草稿不会再出现“请复核”，安全兜底报告不再出现 `modality:` /
  `claim_grounding:` 这类内部检查名。

### 取舍

- **S2 阻断 + repair 先删行，而不是只告警**：泄漏句会被医生当结论读，必须拦；
  但先让 repair 删掉整行把草稿救回来，救不回来才降级 safe report。
- **safe report 不回显原因**：用可读性换透明度。原因没丢——`verification.checks`、
  `review.json`、`/pilot` 详情里都有；报告正文不该出现变量名。
- **不做“原因→临床语言”映射表**：20 例里只有 4 类原因，映射表会长成第二套模板，
  维护成本高于收益；通用句 + 结构化审计更稳。
- **不动 CHANGELOG**：它在 0.11.0 就停了，还是 GBK 编码；这一版只更新
  ITERATION-LOG 与 README 计数，避免制造半新半旧的变更记录。

### 面试一句

> 0.10.0 那批“自相矛盾”的草稿不是模型编的，是我的修复模板把“请复核”写进了
> 鉴别诊断——我把审查意见当成了报告内容。修法是把卫生检查做成一条 S2 规则，
> 让 repair 先删过程语言、verify 兜底阻断，再用 20 份真实草稿离线回放，把命中
> 从 4/20 降到 0/20。

### 下一步

- ~~把这次的一次性回放固化成 `scripts/replay_batch.py`~~（已完成，见「结果」）；下一步把
  `replay_batch.py` 接进 Makefile/CI，每次改 verify/repair 都跑一遍真实草稿；
- 跨段矛盾（同一份报告里“低密度”与“高密度”并存）仍未解决，是下一个候选；
- 复核台可以显示“为什么降级”（从 `verification.checks` 渲染），补上正文里
  被删掉的那层信息。

## 38. 2026-12-06 / 0.17.0 / P1：Action/Observation 协议与轨迹重建

### 背景

0.16.0 的事件流解决了“会话不丢”，但 `payload` 还是随手拼的 dict：`agent/controller.py`
里 `{"action": ..., "tool": ..., "arguments": ..., "reason": ..., "phase": ...}`
和 `_record_observation()` 里的 `{"tool", "ok", "summary", ...}` 各写一遍。
结果是三处重复：controller 写一次、测试读一次、将来 Web 再读一次；任何一处改字段，
另外两处静默错位。轨迹也只是“事件按时间排开”，没有“这个 observation 对应哪个 action”
的协议级检查。

### 尝试

- 新增 `src/medvlm/agent/actions.py`：`Action` / `Observation` / `TrajectoryStep` /
  `Trajectory` / `build_trajectory()` / `load_trajectory()`。`to_dict()` 保持历史 payload
  同形，旧会话目录、旧测试都不用迁移。
- `AgentController` 改为用 `Action.from_decision(...).to_dict()` 和
  `Observation.from_tool_result(...).to_dict()` 写事件，payload 只有一个来源。
- `EventStore` 加 `session_ids()`；CLI 加 `agent sessions` 与 `agent replay`。
- 轨迹一致性规则三条：`orphan_observation`（观察的 cause 找不到动作）、
  `duplicate_observation`（同一动作两次观察）、`action_without_observation`
  （动作没有结果，被 reviewer reject 的除外）。

### 结果

- 全量 **463 passed, 2 skipped**；`ruff check src tests scripts` 通过。
- 新增 `tests/test_agent_actions.py` 9 条：payload 往返、legacy `type` 键、Observation
  数值/字段保持、真实 controller 会话的配对、孤儿/重复/缺失三类问题、confirm 与
  reject 标记、`session_ids()` 只列合法目录。
- `agent replay` 在真实 mock 会话上输出 5 步：

  ```text
  #1  tool     imaging.quality    ok=True     12.9ms  质量检查：ok（未发现明显质量问题）
  #2  tool     imaging.measure    ok=True      3.0ms  测量 9 个 ROI：最高 CT 值 80.0 HU，...
  #3  tool     rag.search         ok=True      0.4ms  检索到 3 条，按预算选用 3 条
  #4  tool     safety.red_flags   ok=True      0.0ms  未在题干中发现危险信号词
  #5  finalize -                  ok=True      3.8ms  已生成报告
      confirmed by reviewer
  轨迹一致
  ```

- 顺手修了 0.16.0 的 `TrajectoryStep` 初值问题（`observation` 给了默认 `None`），以及
  reject 后没有 `finished` 事件时 `status` 推导为空的问题。

### 取舍

- **不引入 OpenHands 的 Runtime 层**：它的 Runtime 是为了隔离 shell/browser/Docker；
  我们的工具是只读、进程内、无副作用，先补协议和轨迹，不补沙箱。
- **payload 不加 `id` 字段**：事件本身已经有自增 `id` 和 `cause`，再加一层会让旧事件
  文件对不上；`Action/observation` 的关联完全靠事件的 `cause`。
- **`agent replay` 只读不重跑**：重跑工具需要影像和模型，属于“评测执行器”，不是
  “轨迹检查器”；两者分开，检查器可以在 CI 里对任意历史会话跑。
- **拒绝的动作不算缺观察**：reviewer reject 后本来就不会有 observation，把它计成
  “不一致”会把正常的人工流程误报成 bug。

### 面试一句

> 我给 Agent 补的第一层不是多 Agent，而是把“动作”和“观察”做成有类型的协议，
> 让事件流自己就能回答“这一步做了什么、结果是什么、有没有配对”——
> 这样 UI、评测和恢复读的是同一份事实，而不是各自再解析一遍 dict。

### 下一步

- 把 `build_trajectory` 接进 `/pilot` 详情页：每一步显示 action → observation →
  事实 key，而不是只有一份 trace 文本；
- `/clinic` 与 `/pilot` 的现有请求路径接 `AgentController`（P1 的后半段），
  让 Web 会话和 CLI 会话共用同一套事件；
- 然后才是 P2：`AgentDelegateAction` + 一个父/子 controller 的最小委托闭环。
## 39. 2026-12-06 / 0.18.0 / P1：`/clinic` 走同一个 controller

### 背景

0.17.0 有了 Action/Observation 协议和轨迹检查，但 Web 工作台还是老路：
`/clinic/imaging` 直接 `imaging_toolkit.run(tool, image)` 返回一次工具结果，
和 CLI 的 `agent run` 是两条执行路径。同一个“跑一张图”的动作，CLI 留下可恢复会话，
Web 什么都不留——演示时被问“这次分析的轨迹在哪”，答不上来。

### 尝试

- `POST /clinic/agent`：上传图 + 问题，内部构造 `AgentRuntime(create_model(settings.model),
  build_rag(settings), settings, planner=RulePlanner())`，用 `AgentController` 跑完，
  返回 `session_id / status / report / safe_mode / latency_ms / verification / trajectory`。
- `GET /clinic/agent/sessions` 与 `/clinic/agent/sessions/{id}`：列表 + 单会话完整轨迹，
  复用 0.17.0 的 `build_trajectory()`。
- 会话目录 = `review_db_path` 同级的 `agent_sessions/`，和 CLI 的 `--events` 默认值一致。
- 工作台加“Agent 会话（可重放）”卡片：选图 → 运行 → 显示每步 `action tool -> ok/fail`。
- 问题先过 `SafetyGate.check_input`；被拦截返回 400，不建会话，也不写半截事件。

### 结果

- 全量 **465 passed, 2 skipped**；`ruff check src tests scripts` 通过。
- 新增 2 条 API 测试：一次真实会话（断言 `trajectory.problems == []`、第一步是
  `imaging.quality`、列表与详情能取回、404 分支），以及越权输入返回 400。
- 测试用的 CT phantom 从 `tests/conftest.py` 复制了一份：纯灰图会被质量闸门判为
  不可判读，会话直接 refuse，`report` 为空——这是“测试数据要像真实输入”的又一次提醒。

### 取舍

- **不把 `/clinic/assistant` 也塞进 controller**：它是单轮 RAG 问答，没有工具循环，
  强行套 Agent 只会多一层空转；保持“能检索就检索”更诚实。
- **`auto_confirm` 默认 true**：HTTP 请求里没有人工交互，停在 awaiting_confirmation
  会让接口永远拿不到报告；需要人工确认的场景走 CLI 或后续的 SSE + 确认接口。
- **模型懒加载 + 503**：工作台在没加载模型时也应该能打开（和 pilot/router 一致），
  只有真正点“运行会话”才要求模型就绪。
- **会话不入 SQLite 复核队列**：复核队列是“报告待人工复核”的流程，Agent 会话是
  “执行记录”；两者通过 `session_id` / `review_id` 关联，而不是合成一张表。

### 面试一句

> 工作台之前和 CLI 是两条执行路径：命令行有会话、网页只有一次函数调用。我把网页
> 入口改成同一个 controller，网页、命令行、评测读同一份事件流——演示时可以直接
> 打开一个 session id，把每一步工具调用和观察翻出来。

### 下一步

- `/pilot` 详情页显示“这条草稿来自哪个会话 + 轨迹”，把复核和会话真正对上；
- SSE 推送事件（`events` 已经是增量文件，可直接 tail），让网页实时看到 step；
- P2：`AgentDelegateAction` + 一个父/子 controller 的最小委托闭环。
## 40. 2026-12-06 / 0.19.0 / 草稿来源：复核台能回答“这份诊断从哪来”

### 背景

`/pilot` 有队列、改稿、approve/reject，但详情页只写“模型”和“问题”。医生问的最实际的问题
是：这条草稿是谁跑出来的、用了哪些工具、引用的是哪几次测量。旧 `review.json` 有
`facts` 和 `trace_path`，却没有会话 id 和 planner——一旦有多个 planner（rule/llm/scripted），
或者同一病例跑过多次，就分不清哪份草稿对应哪次运行。

### 尝试

- `review.py` 的 `create_review()` 新增 `provenance` 参数，原样写入记录；缺省为 `{}`，
  老记录不需要迁移。
- CLI `_draft_provenance()` 从 `AgentResult` 组装：`source`（agent_session/agent_run）、
  `session_id`（只有 `--events` 才有）、`planner`、`model`、`version`、逐步
  `{step, action, tool, ok, summary}`、`fact_keys`、`trace_path`。
- `/pilot/{review_id}` 新增“草稿来源”卡片：会话 id、模型/planner/版本、工具步骤、
  事实键、trace，并附重放命令；无 provenance 时明说“0.19.0 之前的记录，没有来源字段”。
- 测试：`test_review.py` 两条（落盘/缺省）、`test_pilot_ui.py` 两条（有来源/无来源）、
  `test_cli.py` 一条走真实 `agent run --events --out --review`，断言
  `provenance["session_id"]` 等于磁盘上的会话目录名。

### 结果

- 全量 **472 passed, 2 skipped**；`ruff check src tests scripts` 通过。
- 新增 5 条测试；CLI 端到端用例确认 session id、planner、`imaging.measure` 与事实键
  都进了 `review.json`。

### 取舍

- **只存要点，不存整份事件**：`provenance.steps` 只保留 step/action/tool/ok/summary(120 字)，
  完整轨迹仍在会话目录里由 `agent replay` 读；`review.json` 不该膨胀成第二份日志。
- **不做“来源推断”**：老记录没有字段就是没有，不按 `trace_path` 反猜会话；错标来源比
  没有来源更糟。
- **不复用 `AgentController` 的 snapshot**：snapshot 是“恢复到哪一步”的机器状态，
  provenance 是“给复核者看的摘要”，生命周期和读者都不同。

### 面试一句

> 复核台原来只说“模型是 mock”，说不清是哪次运行。我把会话 id、planner、工具步骤和
> 事实键写进草稿记录，详情页一键给出重放命令——从“AI 写了什么”到“它是怎么写的”，
> 中间不再靠人记忆。

### 下一步

- SSE：`events/*.json` 已是增量文件，可 tail 出来实时推 step；
- P2：`AgentDelegateAction` + 父/子 controller 的最小委托闭环；
- 简历：等 P1/P2 收口后再统一改口径（当前简历里的 392 tests 需改为 478）。

## 41. 2026-12-06 / 0.20.0 / SSE：工作台边跑边看

### 背景

0.18.0 把 `/clinic` 接到 controller，0.19.0 让 `/pilot` 能回答草稿来源，但两条链路都是
“跑完才返回”：页面在整轮期间只有一句“运行会话…”，演示时看不到这一步在测什么，
也看不出哪一步慢。事件在 0.17.0 起已经是按 id 递增的独立文件，差一个增量传输层。

### 尝试

- `POST /clinic/agent/stream`：复用阻塞版同样的读图/安全检查，起一个 daemon 线程跑 controller，
  立刻返回 `{session_id, status: "running", stream}`；模块级 `_AGENT_RUNS` 只记 `done/error`，
  超过 100 条时清掉已完成的，避免长期跑内存涨。
- `GET /clinic/agent/sessions/{id}/stream`：`StreamingResponse` 输出 `text/event-stream`，
  按 `after` 游标增量读事件文件，每帧 `id:`/`event:`/`data:`；遇到 `finished` 发 `event: end`；
  会话在后台跑但事件还没到时每 10 秒发一次 `: ping` 注释帧；整条流上限 300 秒。
- 断线续传：`Last-Event-ID` 请求头或 `?after=` 查询参数，取两者较大值；测试断言
  `Last-Event-ID: 2` 之后最小 `id` 是 3。
- 错误路径：后台线程抛异常时写 `event: error` 再 `event: end`，不让浏览器收到 500 或空转；
  事件文件仍是唯一事实来源，流的失败不影响会话可回放。
- 前端：`/clinic` 卡片加“实时运行（SSE）”按钮，`new EventSource(stream)` 监听
  `action`/`observation`/`finished`/`end`，逐行追加并自动滚到底；阻塞按钮保持原样，
  两个入口并存便于对比。

### 结果

- 全量 **473 passed, 2 skipped**；`ruff check src tests scripts` 通过。
- 真实帧（mock 模型、一次四工具会话）：`session_started` → `action(imaging.quality)` →
  `observation(ok=True, 14.6ms)` → … → `finished(status=completed)` → `end`，共 11 帧；
  `content-type: text/event-stream; charset=utf-8`。
- 新增 1 条测试：POST 后立刻 GET 流，断言三种事件与 `end`、`Last-Event-ID` 续传、
  未知会话 404、流结束后轨迹 `problems == []`。

### 取舍

- **不引入事件总线/Redis**：事件文件就是状态，流只做“按 id tail”；进程重启后照样能重放，
  实时和离线读的是同一份数据，不存在“实时一条路、回放另一条路”。
- **不用 WebSocket**：服务端只有单向推送，SSE 走普通 HTTP、带自动重连和 `Last-Event-ID`，
  演示时在浏览器 Network 面板里能直接看到每一帧。
- **不做连接级背压/多订阅者管理**：单机 demo，每个连接自己 tail 文件，文件小、事件少；
  真要多订阅者再上队列。
- **`finished` 只给状态不给全文**：报告体已经在 `finalize` 的 observation 里，
  结束帧再塞一份会让帧变大且重复；前端拿 `finished` 后调详情接口取报告。

### 面试一句

> 我把“实时”做成了对已有事件文件的增量读取，而不是另建一条推送通道——所以 SSE 断了
> 不丢进度，重连带 `Last-Event-ID` 就能续上，实时看和事后回放看到的是同一串事实。

### 下一步

- P2：`AgentDelegateAction` + 父/子 controller 的最小委托闭环；
- 简历：等 P1/P2 收口后统一改口径（当前简历里 392 tests 需改为 473，补 SSE 与事件流）； 

## 42. 2026-12-06 / 0.21.0 / 委托：把局部返工交给一个有界子会话

### 背景

0.18.0 之后每一步都在同一个会话里。遇到“这里要重新量一次”“换个 ROI 再算”这类局部返工，
要么让父 Planner 多跑几步（主轨迹被局部任务污染、预算被吃掉），要么在工具里偷偷写一段只有
这个场景用的逻辑。OpenHands 用 `AgentDelegateAction` + 子 controller 处理同样的问题。

### 尝试

- `Decision.action` 增加 `"delegate"`，脚本 planner 可以写
  `{"action": "delegate", "arguments": {"question": "只量一次右额叶", "tools": ["imaging.measure"]}}`；
- `AgentController._run_child()`：子会话 `child-xxxx` 独立事件目录、独立 trace、独立预算，
  `SESSION_STARTED.parent_session` 指向父会话；子 controller `allow_delegate=False`，深度恒为 1；
- 子计划由 `tools` 生成（`ScriptedPlanner([tool…, finalize])`），传空则用 `RulePlanner`；
- 子结果只回一条 `Fact(kind="delegate", key="delegate:child-xxxx")`：状态、步数、工具次数、
  延迟、子报告前 2000 字；父上下文不被子会话每步塞满；
- 子预算从父预算派生并封顶：步数 `min(spec.max_steps, 父步数)`、工具次数
  `max(len(tools)+2, 父 max_per_tool, 2)`、墙钟 `min(60s, 父墙钟)`；
- 失败路径明确：没有执行器 → `delegate_unavailable`；子工具不存在/子会话抛错 →
  `delegate_failed`，父 observation 记错误且不产生事实；子预算耗尽由子会话自己收尾。

### 结果

- 新增 5 条测试（`tests/test_agent_delegate.py`）：子会话与单条事实、无执行器拒绝、
  未知子工具不产生事实、父 `max_per_tool` 生效、子 controller 不能再次委托；
- 全量 **478 passed, 2 skipped**；`ruff check src tests scripts` 通过；
- 真实一次运行（`--planner scripted`）：父 `sess-ed568c6747d3` 两步（delegate → finalize），
  子 `child-b2e21892f0fc` 两步（imaging.measure → finalize），
  `agent replay --session child-b2e21892f0fc` 回输出「轨迹一致」；
  父会话因为没有自己的 quality/measure 事实，`finalize` 仍走 `safe_mode`——这正是预期边界。

### 取舍

- **不做多 Agent 框架**：没有消息总线、角色编排、共享内存；委托就是“带独立审计轨迹的一次
  函数调用”，父仍然是单 Planner、单事件流。
- **不开放给 LLM Planner**：`policy.allowed_actions()` 与 `LLMPlanner` 的提示词不动，
  避免 2B 模型把“委托”当成逃避收尾的出口；先用脚本/程序化 planner 证明控制流。
- **只收摘要不收回执全文**：子报告截断到 2000 字，需要全文就去读子会话的事件目录。
- **不嵌套**：子会话 `allow_delegate=False`，防止预算和延迟指数增长。

### 面试一句

> 我把“委托”做成了一次带独立审计轨迹的有界函数调用：子会话有自己的事件目录和预算，
> 父会话只收一条摘要事实——所以它既能隔离局部返工，又不会把主轨迹和预算搅乱。

### 下一步

- 简历：392 tests → 478，补 SSE / 事件流 / 委托三段；
- 可选：把 delegate 接进 `/clinic`（例如“重新测量后再出报告”按钮）。

## 43. 2026-12-06 / 0.22.0 / 复核拒绝回灌：让人工否决成为 Planner 看得见的一步

### 背景

0.16.1 起 `/pilot` 能看“草稿来源”，但复核结论只落 SQLite 和 `review.json`：会话重放看不到
“医生否过这一版”。更严重的是 `AgentController.reject()` 直接把会话判死——Agent 没有任何机会
按意见重写，HITL 变成了“闸门”而不是“反馈”。

### 尝试

- `reject()` 改为记两条事件：`USER_DECISION{decision: reject, reason, tool}` +
  `OBSERVATION{tool: reviewer, ok: false, error: user_rejected}`，后者 `cause` 指向被拒的 action；
- 状态加 `rejections` / `last_rejection`；只有 `rejections > max_rejections`（默认 1）才进 `REJECTED`；
- `RulePlanner` 在 `last_rejection` 存在时输出“按复核意见重写：<原因>”的 finalize；
- CLI 交互模式驳回后不再 `break`，继续循环等重写版再问一次；
- `/pilot` 的 approve/reject 通过 `provenance.session_id` 追加 `USER_DECISION`
  （`reviewer`/`note`/`review_id`/`source=pilot`）；没有 provenance 的旧记录不凭空生成会话。

### 结果

- 新增/更新 5 条测试（回灌观察、重写理由、二次拒绝终态、轨迹标记、pilot 写事件）；
- 全量 **480 passed, 2 skipped**；`ruff check src tests scripts` 通过；
- `build_trajectory` 里被拒步骤从“悬空 action”变成“有 observation 的 rejected 步骤”，`problems` 仍为空。

### 取舍

- **默认只允许重写一次**：规则/2B Planner 反复被拒说明证据不足，再循环只是烧 180s 预算；
- **拒绝观察记 `tool=reviewer`**，不伪造临床工具：审计上区分“机器测量”与“人工判断”；
- **`/pilot` 写事件是 best-effort**：审计写入失败只告警，不回滚已完成的复核——复核台停摆比少一条事件更糟；
- **不回写会话状态**：会话是历史，复核是事后结论，两者通过 `review_id` 关联，避免篡改事件流。

### 面试一句

> 我把人工否决从“一个终止信号”变成了“一条带着原因的观察”：Agent 下一轮能看到被否的版本和
> 原因再重写一次，而“谁、何时、因为什么否掉”也都留在同一个事件序列里。

### 下一步

- P3-b：给工具执行加超时/取消（`registry.execute` 目前同步，只能靠墙钟预算兜底）；
- P3-c：stuck 检测从单一 `stall>=2` 扩展到重复工具/无新事实/原地打转；
- 简历口径（392 → 480，补 SSE / 事件流 / 委托 / 复核回灌）。

## 44. 2026-12-06 / 0.23.0 / 工具超时：一步卡住不再拖死整个会话

### 背景

`registry.execute()` 一直同步调用 handler：如果某个工具（坏图片、慢检索、外部服务）卡住，
唯一退出机制是 180s 总墙钟——到那时用户已经等了三个模型调用。P3 的第一条就是给单步加墙钟。

### 尝试

- `AgentSettings.tool_timeout_s: float = 20.0`，校验必须为正；
- `ToolRegistry.execute(..., timeout_s=None)`：默认行为不变（单测/CLI 显式调用不受影响），
  Runtime 传入设置值；
- 超时用线程池 + `concurrent.futures.wait([future], timeout)` 判断，而不是捕获 `TimeoutError`——
  Python 3.11 起 `TimeoutError` 就是 `concurrent.futures.TimeoutError`，工具自己抛的
  “上游 HTTP 超时”会被误判成我们的墙钟超时（这个 bug 被 `test_runtime_recovers_from_tool_exception`
  的 `TimeoutError("simulated timeout")` 抓到）；
- `finalize` 不套上限：那一步就是模型生成，CPU 上 30s 是正常值。

### 结果

- 新增 4 条测试：慢工具超时、超时后抛异常仍是 `tool_exception`、工具自抛 `TimeoutError` 不被吞、
  Runtime 端到端 `settings.agent.tool_timeout_s=0.05` 下仍 `completed` 且 `measure` 事实存在；
- 全量 **484 passed, 2 skipped**；`ruff check src tests scripts` 通过；
- 真机：无行为变化（规则链每步 < 15ms），阈值只在异常路径生效。

### 取舍

- **不能强杀**：Python 线程没有取消语义，超时后线程会跑完；文件写的是“不再等待”，不是
  “已终止”，避免审计里说谎；
- **不套 finalize**：把生成也限时会让 2B/CPU 模式直接失败，而它本来就是整条链最慢的一步；
- **默认 20s 而不是 5s**：重排检索首次加载模型要几秒，阈值太紧会把正常冷启动判成超时。

### 面试一句

> 我给工具加了墙钟上限，但诚实地区分了“不再等它”和“杀掉它”：Python 同步工具杀不掉，
> 所以超时只保证会话继续走、审计里留下 `tool_timeout`，兜底仍是总预算。

### 下一步

- P3-c：stuck 检测（重复工具、无新事实、原地打转）从单一 `stall>=2` 扩开；
- P3-d：事件流与 `trace.jsonl` 双写收敛；
- P3-e：golden trajectory 回归。

## 45. 2026-12-06 / 0.24.0 / 卡住检测：从“两步没事实”到三类信号

### 背景

0.6.0 的 `stall>=2` 只能识别一种卡法：工具成功但没产生新事实。实测里更常见的是
“Planner 反复要同一个工具”（决策签名不变）和“工具一直失败、Planner 继续重试”——
这两种情况每一步都在 `ok=False` 或重复动作上耗预算，最后靠 12 步上限兜底。

### 尝试

- `AgentState` 不新增字段，直接读最近两步 `StepRecord`：决策签名 = action + tool + arguments 的
  稳定 JSON；
- 三条判据：`stall >= 2`（无新事实）、最近两步签名相同且都无新事实（原地重复）、
  最近两步同工具且都失败（连续失败）；
- 命中后 trace 写 `{"event": "stalled", "reasons": [...]}`，强制 finalize，`status="stalled"`；
- 报告走既有安全模式：没有测量事实时仍然是事实清单 + 无法判断，不会因为“提前收尾”就下结论。

### 结果

- 新增 2 条测试：重复决策提前收尾且 trace 含原因；同一工具连续失败提前收尾；
- 既有的 `test_runtime_stall_forces_finalize` 仍通过（现在 reason 更具体）；
- 全量 **486 passed, 2 skipped**；`ruff check src tests scripts` 通过。

### 取舍

- **只看最近两步**：窗口再大就会把“正常的重试一次”误判成卡住；两步是“重复一次”的最小证据；
- **不新增状态字段**：`StepRecord` 已经是事实来源，另存计数器会出现“state 与 steps 不一致”；
- **顺序优先无新事实**：reasons 列表保留全部命中项，方便面试时讲“同时满足几条”；
- **强制收尾而不是报错**：卡住的会话也要给用户一份带事实的报告，而不是一张异常栈。

### 面试一句

> 我没有让卡住检测停在“连续两步没进展”这种单一信号上：重复决策、重复失败、无新事实分开判，
> 命中就带着原因强制收尾——审计里能看到它为什么停，而不是只看到一个超时。

### 下一步

- P3-d：事件流已经是事实来源，`trace.jsonl` 双写要收敛；
- P3-e：把几条黄金轨迹固化成回归（不只测“能跑完”，还测“每一步都对”）。

## 46. 2026-12-06 / 0.25.0 / 单一轨迹：事件流之外不再写 trace.jsonl

### 背景

0.17.0 起事件流是事实来源，但 `AgentController.start()` 仍把 `trace.jsonl` 写进会话目录：
同一批 `decision`/`tool_result`/`step_end` 在事件和 trace 里各存一份。两份日志在失败路径上
口径不同（trace 有 `step_end`，事件只有 observation），回放时得先判断信哪一份。

### 尝试

- `controller.start()` 传 `trace_path=None`，`restore()` 读 `state.json` 里的 `trace_path`
  （老会话仍可能是字符串，兼容）；
- 保留 CLI 非 `--events` 模式的单文件 trace：那是一次性调试，不存在第二份日志；
- `AgentResult.trace_path` 在事件模式下为 `None`，指向性交给会话目录 + `agent replay`。

### 结果

- 新增 1 条测试：事件会话目录下有 `events/`、没有 `trace.jsonl`、`trace_path is None`、
  `build_trajectory(...).ok`；
- 全量 **487 passed, 2 skipped**；`ruff check src tests scripts` 通过；
- `agent replay`、SSE、`/pilot` 草稿来源全部只读事件，无需改动。

### 取舍

- **不删 `TraceRecorder`**：CLI 单跑、LLM Planner 的 raw 输出仍用它；只是事件模式下不再落盘；
- **不迁移老会话**：老会话里的 `trace.jsonl` 留着不动，`restore` 兼容字符串路径；
- **不把 trace 内容搬进事件**：事件已经有 action/observation 的稳定结构，
  再塞 raw prompt 只会让事件流变成日志袋。

### 面试一句

> 我把“两套日志”收敛成了一套：事件流是唯一事实，`trace.jsonl` 只留给一次性的单跑调试——
> 这样回放、实时推送和复核台读到的永远是同一串事实。

### 下一步

- P3-e：黄金轨迹回归（不只“跑完”，还断言每一步的工具序列、失败恢复与委托子会话）；
- 简历口径统一。

## 47. 2026-12-06 / 0.26.0 / 黄金轨迹：把“能跑完”换成“每一步都对”

### 背景

到 0.25.0 为止，Agent 的测试大多断言终点：`status == "completed"`、报告非空、事实齐全。
这挡不住最危险的退化——Planner 被悄悄换回直线流水线，报告照样生成，测试照样绿。

### 尝试

- 新建 `tests/test_agent_golden.py`，四条轨迹写成精确断言（工具名 + ok）：
  规则链、单工具失败后恢复、空图拒答、委托父子会话；
- 断言读的是 observation 事件，不是 trace：事件流已是唯一轨迹；
- 委托用例额外断言子会话 `session_started.payload["parent_session"]` 指回父会话；
- 每个用例都断言 `build_trajectory(...).problems == ()`，防止“步骤对但事件配对坏了”。

### 结果

- 首跑三条失败，暴露两个真实问题：`planner_fallback` 是 int 而不是 bool（`is False` 永远假）、
  空图用例把“工具执行成功”误写成“质量通过”；`parse_script` 只收字符串/文件路径，不收 list；
- 全量 **491 passed, 2 skipped**；`ruff check src tests scripts` 通过。

### 取舍

- **不做快照文件**（golden json）：医疗项目要能一眼读懂期望轨迹，写死在测试里比外部快照更难被
  “顺手更新”；
- **不跑真实模型**：golden 只锁控制流，模型质量的回归在 `scripts/evaluate.py` 的评测集里；
- **四条就够**：更多轨迹会变成维护成本，四类覆盖了正常、失败恢复、拒答、委托。

### 面试一句

> 我给 Agent 加的不是覆盖率，而是合同测试：四条轨迹精确到工具序列，Planner 一旦被改回
> 直线流水线，测试会立刻红——这比“最后有报告”更能说明它还是个 Agent。

### 下一步

- 简历口径统一（`D:\dji\dji\jianli\resume.tex` 里还写 392 tests，缺 SSE/事件流/委托/超时/黄金轨迹）；
- 之后可做：`/pilot` 与事件流的双向链接、跨段矛盾检查、真实模型上的 R4 对照。

## §48　2026-12-07 / 0.26.1 / 前端脚本语法错误导致所有按钮失效

**背景**：有人试用 `/clinic` 时反馈"点按钮没反应"。

**排查**：把页面 `<script>` 抽出来跑 `node --check`，直接报
`SyntaxError: Invalid or unexpected token`。根因是 `clinic.py` 的页面模板是 Python f-string，
JS 里写 `'\n'` 时被 Python 先解释成真实换行，于是 `steps.join('` 后面断行、单引号字符串
未闭合，**整段脚本解析失败，所有事件绑定都不会执行**——所以不是某个按钮坏，是全部不响应。

**修复**：两处改成 `'\\n'`（`steps.join` 与 SSE 的 `append`）。教训是"模板字符串里嵌
另一种语言的转义"要和宿主语言的转义规则对齐。

**验证**：`tests/test_clinic.py::test_clinic_page_script_parses` 用 `node --check`
把临床页脚本当契约测（没装 node 自动跳过）；全量 492 passed / 2 skipped。

**面试一句**：前端"全都没反应"这类现象，先怀疑一个语法错误把整段脚本带崩，而不是逐个按钮查事件。

## 2026-12-07 / 0.27.0 / React 工作台：把六个功能拆成六个页面

### 背景

试用反馈三个问题：不像产品、按钮点了没反应、所有功能挤在一个长页里。其中“按钮没反应”是真实 bug
（0.26.1 已修：页面脚本里的 `\n` 被 Python f-string 解释成真实换行，整段 JS 解析失败）。

### 尝试

- 方案 A 拆页面 + 视觉打磨；方案 B 只拆页面；方案 C 只做视觉；方案 D 换 SPA 框架重做。
- 用户选 D，接受“从零构建、不再单文件可跑”的代价。
- 技术栈：Vite 7 + React 19 + TypeScript + react-router-dom 7，HashRouter，不引 UI 库。
- 旧页面 `/clinic`、`/pilot` 保留（492 条测试依赖它们），SPA 挂在 `/app`，两者共用后端事实。
- `/pilot` 只有服务端渲染表单，SPA 需要 JSON，于是补了 `/api/reviews/*` 四个端点。

### 结果

- `web/` 工程：9 个页面/组件文件 + 设计令牌样式，`tsc --noEmit` 与 `vite build` 通过（JS 290.95 kB / gzip 92.41 kB）。
- `src/medvlm/server/pilot.py` 新增 `create_pilot_api()`：列表、详情、影像、决定；状态码与 HTML 版一致（404/409/400/403）。
- `src/medvlm/server/app.py` 挂 `/app` 静态目录，`/app` 307 到 `/app/`。
- 新增 `tests/test_pilot_api.py` 10 条；全量 502 收集 / 500 passed / 2 skipped。
- 构建踩坑：pnpm 11 拦截 esbuild 构建脚本导致 `rollup` 解析失败，`--node-linker=hoisted` 解决；
  esbuild 的 `spawn EPERM` 是沙箱管道限制，需要一次 full-access 构建。

### 取舍

- 不做 SSR/Next：这是单机 demo，构建越薄越好。
- 不引 Ant Design / MUI：页面只有六种交互，手写组件 20 kB 不到，省掉主题覆盖。
- 不删旧页面：它们是无构建的兜底，也是 `tests/test_pilot_ui.py` 的被测对象。
- `dist` 不入库：每次 `pnpm build` 现生成，避免二进制差异污染 diff。

### 面试一句

> 把服务端渲染的单页工作台拆成 React SPA，复用同一套 JSON 接口与事件事实，旧页面保留为无构建兜底。

### 下一步

- Web 端加载态与错误重试的统一处理；SSE 页面接入（现在只在 Agent 页留了轮询）。
- 前端 e2e（Playwright）挑三条主路径。
- P2 遗留：planner token/成本记账。

## 2026-12-07 / 0.28.0 / 医生端与患者端：同一套事实，两种说法

### 背景

试用反馈：上传影像后看到的是“质量检查 / ROI 测量”，不是“这张片子提示什么”；同时提出医院合作必须区分
医生端与患者端，否则医生看到的是噪声、患者看到的是听不懂的 HU 值。

### 尝试

- 先回答“图像上传后到底跑了什么”：质量闸门（亮度/对比度/边缘密度/环状伪影）+ 网格测量（3×3 ROI 的
  平均/95 分位/最大 HU 与高密度面积），两者都不产出诊断；诊断文字由 Agent 会话里的模型生成，
  `--mock` 后端下那份文字是固定样例。
- 页面层把这条链路写进「影像工具」顶部，避免把“测量”误读成“分析”。
- 新增患者端：`src/medvlm/patient.py` 用规则把质量结论、测量事实、红旗词翻译成通俗说明，
  固定输出 `not_diagnosis=true` 与免责声明；不调模型，因此不会编造病名。
- 前端加角色切换（医生端 / 患者端，localStorage 记忆）：患者端只保留「就诊说明」一个页面，
  访问医生页面会被重定向；医生端多一个「患者端预览」入口。

### 结果

- 新接口 `POST /clinic/patient/explain`：文本-only、影像、紧急词三种路径都有测试；
  患者看到的红旗是中文标签（“急症信号”）而不是内部 flag（`emergency`）。
- `tests/test_patient.py` 5 条 + `tests/test_patient_api.py` 4 条；全量 511 收集 / 509 passed / 2 skipped。
- 前端重新构建（JS 297.65 kB / gzip 94.66 kB），`/app/#/patient` 与角色切换可用。

### 取舍

- 患者端不做 RAG 引用：指南句子对患者没有可操作价值，反而像“诊断依据”。
- 患者端不展示 HU 数值与 ROI 表格：那些数字需要影像科语境，脱离语境只会制造焦虑。
- 不引入登录/权限系统：这一版是“界面分层”，真正的 RBAC 属于试点部署阶段（见 README 路线图第 8 条）。
- 质量不合格时不降级成“看起来正常”：直接说“这张图不能用，需要重拍”。

### 面试一句

> 同一套可溯源事实，按医生与患者两种读者分别渲染：医生拿到数值与引用，患者拿到就医路径，两者都不越过“不诊断”的边界。

### 下一步

- 试点部署时补 RBAC：患者端只能看自己的会话，医生端才有队列权限。
- 患者端接真实报告 PDF 的“逐句解释”，而不是只看影像指标。

## §49 2026-12-07 / 0.29.0 / 患者端给分析，医生端按编号接诊

### 背景
医生端与患者端分开之后，患者端只给“质控 + 就医指引”，用户指出：患者只会输入文字和上传图片，系统就应该给出分析；并且医生需要凭患者编号查看记录和影像做深入诊断。

### 尝试
- 新建 `src/medvlm/intake.py`：规则化的分诊分析。症状规则表（胸痛+呼吸困难 → 急性心肺事件；发热+咳嗽 → 呼吸道感染；咯血；慢性咳嗽 ≥8 周；腹痛+呕吐；头痛+神经症状；消瘦/盗汗），影像规则（3×3 ROI 的 p95 / 高密度面积 → “需要排除局灶性高密度病变（出血、钙化、实变或伪影）”），每条结论带 `basis` 与可信度。
- 新建 `src/medvlm/cases.py`：SQLite 病例表 + 每例一个影像目录，`case_id` 形如 `P-20261207-4A6F`。
- 新建 `src/medvlm/server/cases_api.py`：患者提交/回看、医生列表/详情/原片/写诊断。
- 前端新增 `/cases`、`/cases/:caseId`，重写 `/patient`：提交后显示编号、方向与依据、影像所见、测量明细、下一步。

### 结果
- 患者只写“咳嗽咳痰伴发热三天” → 方向“呼吸道感染可能（支气管炎/肺炎需要影像排除）”，依据两条，可信度中。
- 上传 `syn-abn-001.png` → 测量明细给出 `r2c3 平均 35.9 HU / 95 分位 65.3 HU / 高密度面积 233 mm²`，方向“需要排除局灶性高密度病变”。
- 医生写诊断后列表 `status=assessed`，患者用编号能重新打开看到已接诊。
- 全量 524 收集 / 522 passed / 2 skipped，`ruff check src tests scripts` 通过。

### 取舍
- 规则而不是模型：mock 后端也要给出同样的分析，且每条结论都能追到依据；换成真实模型后仍可作为兜底。
- 影像结论只到“需要排除”级别，不写具体疾病名，避免规则表变成伪诊断器。
- 患者与医生共用一条记录：不复制数据，医生端只多一个“你的诊断”区块。

### 面试一句
患者端不是“上传图片然后弹一句去医院”，而是把症状与影像测量翻译成带依据的候选方向，并生成可被医生按编号调阅的病例；医生端的诊断回写到同一条记录。

### 下一步
- 病例与 Agent 会话打通：医生端对某个病例直接发起 Agent 会话，结果回挂到病例。
- 真实模型接入后，把 `intake.py` 的规则输出作为 planner 的 `prior`，而不是替代它。


## §50 2026-12-07 / 0.30.0 / 医生端只留一件事：按编号接诊

### 背景

0.29.0 的医生端有 8 个导航项，其中“知识助手 / 影像工具 / Agent 会话”被试用者直接质疑：
医生不需要一个独立的指南问答页，影像工具只显示质控与 ROI，像是个没做完的功能，Agent 会话
更是开发者视角。它们的共同问题不是功能不对，而是**摆错了层级**——能力被当成了任务。

### 尝试

- 导航收敛为三项：工作台、患者病例、复核队列；患者端预览保留在侧栏底部。
- 把三项能力折叠进病例详情：
  - `GET /api/cases/{id}/measurements`：对病例原片现算质控 + 3×3 ROI，前端渲染成表格；
  - 指南引用：前端用病例原文调已有的 `/clinic/assistant`，取前 3 条 citation，没有命中就不显示；
  - `POST /api/cases/{id}/draft`：对病例原片跑一次 `AgentController`，返回会话 id、草稿、
    校验结果与轨迹；会话 id 写回病例（新增列 `agent_session_id`，老库就地 ALTER）。
- 前端：`CaseDetail` 新增“影像与测量 / 相关指南 / AI 复核草稿”三块；`Layout` 删除三个导航项。

### 结果

- 新增 3 条后端测试（测量暴露 ROI、无影像 404、草稿可追溯且回写会话 id）；全量 527 收集 /
  525 passed / 2 skipped，`ruff check` 通过。
- 真机验证：`/api/cases/{id}/measurements` 返回 9 个 ROI，草稿接口返回 `session_id` 与 5 步轨迹，
  病例详情的 `agent_session_id` 与之一致。

### 取舍

- 不删除旧路由（`/assistant`、`/imaging`、`/agent`），只是不再出现在导航里：删页面会让既有
  测试与深链失效，收益也不大。
- 草稿不自动写入“你的诊断”：医生必须自己写，避免把 AI 文本误当成已签发的诊断。
- 指南检索是“顺带”的：没有命中就整块隐藏，不做“暂无结果”的空卡片，减少噪音。

### 面试一句

医生端的产品问题不是“功能少”，而是“功能放错层”：把测量、指南、轨迹从导航项降级为病例
详情里的证据块，医生的工作流就只剩“接诊—判断—签发”。

### 下一步

- 草稿与复核队列打通：医生采纳草稿时可一键生成待复核草稿，走统一的 approve/reject 审计。
- 病例详情展示历史版本（0.29 的记录没有 `agent_session_id`，前端显示“—”）。

## 51. 2026-12-07 / 0.31.0 / 登录与两个身份

### 背景
之前的 `/app` 打开就是医生端，患者端只是同一个账号下的一个预览视图。要和医院合作，第一件事是把“谁在用”说清楚：患者只能看自己的记录，医生才能看队列和写诊断。

### 尝试
- 存储先抽象：`storage.connect()` 按 `MEDVLM_STORAGE_BACKEND` 返回 sqlite3 连接或 pymysql 的最小适配器（`Row` 支持 `row["列名"]`、`?` 占位符自动转 `%s`）。
- 账号：`auth.py` 用 scrypt 存密码、`secrets.token_urlsafe(32)` 发令牌、库里只存 `sha256(token)`；`auth_sessions` 12 小时过期，退出即吊销。
- 接口：`/api/auth/{login,register,me,logout}`；`require_doctor` / `require_patient` 依赖注入；患者接口按 `owner` 校验归属，医生接口整体需要医生令牌。
- 前端：`AuthProvider` + `/login`（登录/注册两个页签、医生要邀请码）、`RequireAuth` 守卫、按 `user.role` 选导航；侧栏底部显示账号与退出登录。

### 结果
- 全量 531 passed / 2 skipped；`ruff check src tests scripts` 全绿。
- 真机（8080 + MySQL 3307）：患者登录 → 患者列表 1 条 → 医生登录 → 医生列表 1 条 → 匿名访问 `/api/cases` 401。
- 数据库：`users 3 / patient_cases 1 / auth_sessions 9 / reviews 0`，五张表由 `scripts/init_mysql.py` 建。

### 取舍
- 不引 ORM：三张表、SQL 都是短句，ORM 会把可见 SQL 变成不可见的会话状态，也让单机演示多一层依赖。
- 不引 JWT 库：本地只有一个进程、令牌要能即时吊销，随机串 + 哈希入库比签名令牌更直接。
- 令牌放 Header 不放 Cookie：SPA 与后端同源但独立构建，Header 少一层 CSRF 讨论。
- 医生注册留邀请码，而不是开放注册：这是演示系统里最容易出事的一步。

### 面试一句
“把演示原型改成了双身份系统：患者侧按 owner 隔离病例，医生侧按角色放开队列，令牌可吊销、密码走 scrypt，存储层在 SQLite 与 MySQL 之间可切换。”

### 下一步
- 把 3307 的旁路 MySQL 换成正式实例（或注册成服务），把 DSN 写进部署文档。
- 复核队列与病例详情接入医生身份（`doctor` 字段用登录名，不再手填）。
- 多医生并发接诊时的乐观锁。

## §51 2026-12-07 / 0.32.0 / 签名用登录账号：身份从"能进门"变成"能签在记录上"

### 背景

0.31.0 加了登录与角色，但业务层还停在旧习惯：医生在病例里手填姓名，复核队列的 reviewer 也是手填，
`/api/reviews` 不认身份，队列里看不出"这条是谁处理的"。

### 尝试

- `src/medvlm/server/pilot.py`：`GET /api/reviews` 增加 `mine` 参数，按 `reviewer == 当前账号` 过滤；
  `POST /api/reviews/{id}/decision` 在 reviewer 为空时回退成登录账号（匿名模式仍报 400，守住旧测试语义）。
- 前端：`CaseDetail` 删掉医生姓名输入，改成静态签名块；`ReviewDetail` 的 reviewer 初值取账号；
  `Reviews` 增加「只看我处理的」筛选与「复核人」列。
- 测试：`tests/test_pilot_api.py` 增加"空 reviewer 用账号名落库""`?mine=1` 只返回本人处理过的"。

### 结果

- 全量 533 收集 / 531 passed / 2 skipped；`ruff check src tests scripts` 通过。
- 真实链路（MySQL）：医生登录 → 病例写诊断（doctor=doctor）→ 复核队列切"只看我处理的"。

### 取舍

- 不引入"主治/住院/科室"等属性：现在只需要回答"谁签的"，多一列就多一处要同步的真相。
- 复核人仍可手改：有些场景要写"张医生（放射科）"这种展示名，强行用 username 反而降低可读性。

### 面试一句

"登录不是加一个页面，是把审计字段从手填改成由会话推出——同一个改动能同时消掉'谁签的'和'队列该给谁看'两个问题。"

## 52. 2026-12-07 / 0.33.0 / 云端视觉模型接进同一条链路

### 背景

0.32.0 之前所有演示都跑在 `mock` 上，本地 2B 在真实影像上会把"r2c3 有高密度"写成"CT 值均在 30–40 HU"。模型不是数据问题，是能力问题。

### 尝试

1. 本地 2B（4bit，RTX 3050 Ti 4 GB）：加载 37 s，单例 37–41 s，Agent 全链路 66 s；异常片漏报高密度。
2. 云端 DashScope `qwen3-vl-plus`：同两张图 13.9 s / 12.9 s，会做事实到结论的翻译，但仍夹带"需结合定位线"这类不确定措辞，末句偶有截断，靠 `verify.py` 兜底。
3. 服务端原来两处 `agent_runtime` 都直接 `create_model(settings.model)`，cloud 形态会加载 mock——新增 `models/reporter.py: create_reporter(settings)` 按 profile 选模型，`/clinic/agent` 与 `/api/cases/{id}/draft` 都改用它。

### 结果

- 云端单例 `verified=True`；`/clinic/agent/sessions/{id}` 轨迹 `completed`、`problems=[]`、5 步。
- 全链路（登录 → 提交 → 草稿）7.1 s。
- 新增 `tests/test_reporter.py` 3 条（cloud 选 API、mock 占位不干扰、local 不变）。

### 取舍

- 影像默认不出本机：`deployment.image_upload` 必须是 `allowed` 才允许发送，云端形态在发送前就检查。
- key 只走 `.env`（已 gitignore），不写进仓库、不进日志。
- 患者端仍不直接展示模型输出：云端报告是给医生看的草稿，患者看到的是规则化措辞。

### 面试一句

把"能不能换模型"变成配置问题：本地 2B、云端 qwen3-vl-plus、mock 三种形态共用一条 Agent 链路、一套校验、一份事件流，切换只动 `deployment.profile`。

### 下一步

- 让患者端的分析也能借用云端措辞（当前是规则模板）。
- 在复核台展示模型名（`api-vlm:qwen3-vl-plus`），让"谁写的草稿"可追溯。

## 53. 2026-12-07 / 0.34.0 / 患者端的措辞层：只换说法，不换判断

### 背景

0.33.0 之后模型能写报告了，但患者看到的仍是 `intake.py` 的规则句子，读起来像病历摘要。

### 尝试

1. 直接让模型写患者回答——风险是把"可能"写成"就是"，或冒出处方剂量。
2. 规则定事实、模型只改措辞：`patient_wording.py` 把严重程度、可能方向、下一步、红旗交给模型改写，输出三个字段，回来做三道校验（禁用词、长度、数量）。
3. 任一校验失败或请求异常，返回 `None`，调用方用规则原文。

### 结果

- 云端实测：提交到出结果 3.5 s，返回"目前情况需医生进一步检查……可能有呼吸道感染，比如支气管炎或肺炎，需拍片确认"。
- `GET /clinic/patient/cases/{id}?plain=1` 可按需重算；默认不调模型，避免每次打开都花钱。
- 新增 `tests/test_patient_wording.py` 5 条（正常、确诊词、剂量词、坏 JSON、代码围栏）。

### 取舍

- 不让模型改 `severity` 与 `red_flags`：这两项一旦被"软化"，分诊就失真。
- 不改写"影像所见"的技术明细，那是给医生看的。
- 云端没配或本地形态时，这层直接不存在，页面不出现「换个说法」。

### 面试一句

同一份结构化事实，两套读者、两种措辞：规则层保证不能被模型改写的部分，措辞层只负责让患者读懂。

### 下一步

- 20 例云端 vs 本地 2B 对照，量化"换模型"到底值多少。

## §55 2026-12-07 / 0.35.0 / 患者号：一个人一个号，病例挂在号下面

**背景**：患者端此前只有病例号（P-20261207-XXXX），每提交一次就多一个；医生无法按人归集，患者也记不住哪个号是自己的。

**尝试**：`users` 表加 `patient_no`（`P-0004` 形式，按 uid 生成），登录返回；`authenticate` 时对老患者账号惰性补号；前端患者页顶部常驻显示。

**结果**：患者 `patient` 登录返回 `patient_no = P-0004`；医生账号为空；`tests/test_auth.py` / `tests/test_cases_api.py` / `tests/test_pilot_api.py` 共 25 条通过。

**取舍**：号按 uid 而非按时间生成，避免删除账号后重号；不做“多患者账号共享一个号”。

**面试一句**：患者号是账号属性、病例号是事件属性，两者不能混用——混用的直接后果是医生无法回答“这个人的病史”。

**下一步**：医生端病例列表按患者号分组；患者号做成可打印的就诊卡。

## §56 2026-12-07 / 0.36.0 / 医生端按患者号分组

**背景**：患者号（0.35.0）只是登录返回的一个字段，医生端列表还是一条条病例，看不出“同一个人的几次就诊”。

**尝试**：`AuthStore.patient_directory()` 读出 `username -> {patient_no, display_name}`；`GET /api/cases` 给每条病例补 `patient_no` / `patient_name`；前端 `groupCases()` 按号分组，组头显示 `P-0004 · 姓名 · N 次就诊`。

**结果**：医生端列表出现分组行；接口实测 200，首批病例带 `patient_no`。

**取舍**：分组在前端做而不是 SQL JOIN——病例表只存 `owner`，医生端数据量小，前端分组少一次连表；未绑定号的旧数据归到“未绑定患者号”。

**面试一句**：聚合要放在读模型侧，写模型只存最细粒度的事实（owner），否则每加一种视角都要改表。

**下一步**：组头可折叠；按患者号导出一次就诊摘要。

## §57 2026-12-07 / 0.36.1 / 患者端去掉“输入编号打开”

**背景**：患者端还留着一个“已经有编号？”的输入框，任何登录用户都能输入别人的病例号——虽然后端有归属校验会 403，但界面不该把这条路径摆出来。

**尝试**：删掉整张 `已经有编号？` 卡片与 `lookup/openExisting` 逻辑；患者只能从“我的记录”（服务端按 owner 过滤）打开自己的病例。

**结果**：`tsc --noEmit` 通过，新包 `index-DvfOn9f3.js` 已上线。

**取舍**：不做“跨账号查询”入口；医生端有全量列表，患者端不需要。

**面试一句**：权限不只靠后端拦截，界面上不该出现的路径就不要出现——把 403 留给攻击者，不要让用户先撞上。

## §58 2026-12-07 / 0.36.2 / 患者端列表只显示时间，不显示病例号

**背景**：患者把“我的记录”里的病例号 `P-20261207-XXXX` 误读成患者编号，以为能看到别人的号。

**尝试**：列表项左侧由 `{row.case_id}` 改为 `formatTime(row.created_at)`，标题下的说明同步改成“点一条可以重新打开”。

**结果**：列表只显示时间 / 摘要 / 分级；病例号只在打开后的单条记录里出现（那是本次记录自己的编号）。

**取舍**：编号仍要留——医生要按它复核；但患者列表不需要一串看起来像“别人的号”的字符串。

**面试一句**：同一串字符在不同角色眼里含义不同，界面要按角色的心智模型选展示字段，而不是把数据模型直接铺出来。

## §59 2026-12-07 / 0.37.0 / 复核页三处修正：影像可见、短评下线、预问诊归患者

**背景**：用户试用后提了五条意见，其中三条是界面缺陷：复核页影像显示为破图、DeepSeek 模拟短评不该出现、预问诊/知识助手被放在医生端。

**尝试**：
- 影像破图根因是 `<img src>` 带不了 `Authorization` 头，接口 401；`_bearer_token()` 增加 `?token=` 兜底，`reviewImageUrl()` 拼上令牌。
- 删除复核详情的「DeepSeek 模拟医生短评」卡片（记录仍留在 `simulated_review.json`，只是不再展示）。
- `/preconsult`、`/assistant` 从 `DoctorOnly` 移到两角色共用，患者导航增加这两项。
- `/health` 在 cloud/hybrid profile 下报 `api-vlm:<model>`，不再显示 `mock`。

**结果**：`GET /api/reviews/{id}/image?token=…` 200 / 42732 字节；`/health` 返回 `model=api-vlm:qwen3-vl-plus`；`tsc --noEmit` 通过。

**取舍**：图片令牌走查询串（同源、短生命周期），换取 `<img>` 可用；代价是令牌可能进访问日志，文档里注明。

**面试一句**：认证头与 HTML 标签的能力边界要一起设计——先想清楚“谁在发请求”，再决定令牌放哪里。

## §60 2026-12-07 / 0.38.0 / 知识库从 24 条扩到 137 条

**背景**：知识助手经常回答“没有检索到可引用条目”——`data/kb/seed_kb.jsonl` 只有 24 条手写条目，而页面级指南块（113 条，来自 `data/guidelines/kb.jsonl`）根本没进检索。

**尝试**：新增 `scripts/merge_kb.py`，把 seed 与指南页块按 `id` 去重合并为 `data/kb/medvlm_kb.jsonl`（137 条），默认 `rag.kb_path` 指向它；删掉旧索引让它启动时重建。

**结果**：`/health` 的 `knowledge_base.documents` 从 24 变为 **137**；索引在启动时自动重建。

**取舍**：合并文件是派生数据，按 `.gitignore` 不入库，靠脚本可重现；指南页块本身不进仓库（版权）。

**面试一句**：检索质量的第一因是库里有东西——“没有命中”往往不是排序问题，而是语料根本没进来。

## 59. 2026-12-07 / 0.38.1 / 知识助手：让引用稳定出现三条

**背景**：/clinic/assistant 常常回“知识库没有检索到可引用条目”，而知识库其实有 137 条。

**尝试**：先怀疑阈值太严（0.35），降到 0.20 无效；再怀疑混合检索 v2 与纯检索结果不同，加了降级；又怀疑索引冷启动失败被缓存成 `ClinicEngine(None)`，加了重开与重试。最后用 `httpx` 发同一个中文问题，五个问题全部返回 3 条引用——问题出在测试客户端：PowerShell 的 `Invoke-RestMethod` 把中文请求体按 GBK 发出，服务端按 UTF-8 解码成乱码，检索自然落空。

**结果**：`_citations()` 取 `top_k*2` 候选、按分数降序、去重同文档同页、最多 3 条；阈值 0.15 只用于去噪，全部低于阈值时保留最高分一条。五个知识型问题稳定 3 条（p6/p8/p17/p27/p30/p32，0.40–0.46）。全量 541 收集 / 539 passed / 2 skipped，ruff 通过。

**取舍**：没有为了“更好看”把阈值降到 0.1 硬凑三条——宁可少一条，也不把不相关的段落塞进引用；同一页只引一次，避免“三条引用其实是一段话”。

**面试一句**：知识助手召回不稳定的根因不在检索参数，而在测试链路的编码——排查顺序应该是“先证明输入没坏，再证明检索坏了”。

**下一步**：把 `/clinic/assistant` 的引用条数写进接口文档；给 `verify.py` 加一条“引用页码必须存在于知识库”的检查。

## 60. 2026-12-07 / 0.38.2 / 医生端只留接诊与复核

**背景**：用户反馈医生端还能看到“预问诊”和“知识助手”，而这两个是患者端的事。

**尝试**：先查侧栏——`DOCTOR_NAV` 其实只有三项，问题在医生工作台首页的入口卡：`Overview.tsx` 的 `ENTRIES` 还挂着五张（预问诊、知识助手、影像工具、Agent 会话、复核队列）。同时患者端 `PATIENT_NAV` 只有“我的分析”一项，反过来缺了这两页。

**结果**：医生入口卡收敛为「患者病例 / 复核队列」；患者侧栏增补「预问诊 / 知识助手」；`App.tsx` 的两条路由包上 `PatientOnly`，医生手动改地址也会被送回工作台。tsc 通过、`vite build` 通过（`index-Bdl5ku68.js`）、服务已确认在发新包。

**取舍**：没有删除这两个页面的代码与接口——它们是患者端功能，只是对医生隐藏；路由守卫用重定向而不是 403，避免医生误点时看到空白页。

**面试一句**：角色隔离不能只看导航栏，入口卡片、路由、接口三层都要对一遍，否则“看起来收起来了”但地址栏仍能进去。

**下一步**：把 `/api/cases`、`/api/reviews` 的 403 文案在 UI 上统一提示；补一条“医生访问患者路由被重定向”的前端测试。

## 61. 2026-12-07 / 0.38.3 / 图片打不开：把令牌放进图片地址

**背景**：医生端病例详情、复核详情的影像显示为破图，患者端也看不到自己上传的原片。

**原因**：`<img src>` 由浏览器直接发起请求，带不上 `Authorization` 头；两个取图接口都要求登录，于是返回 401/403，页面上就成了裂图。后端其实早就支持用 `?token=` 传令牌（`auth_api._bearer_token` 会回退到查询参数），只是前端的 `reviewImageUrl` / `caseImageUrl` 没有拼上。

**结果**：两个 URL 构造函数都追加 `?token=${storedToken()}`。实测：患者取自己的原片 200（25,782 字节）、医生取病例原片 200（同尺寸）、复核队列三张图 200（42–43 KB）。

**取舍**：没有改成 Cookie 会话——那要处理 CSRF 与跨端同源；也没有把图片转成 base64 内联，那会让每页 HTML 变大且无法缓存。查询参数会出现在访问日志里，本轮接受，因为令牌本来就存在同源 localStorage 中，风险面没有扩大。

**面试一句**：`<img>`、`<a download>`、视频源这类“浏览器自己发起的请求”都拿不到自定义头，鉴权要么走 Cookie，要么把票据放进 URL。

**下一步**：给图片响应加 `Cache-Control: private, max-age=60`，减少重复取图；患者端“我的分析”补上原片回看。

## 62. 2026-12-07 / 0.38.4 / 详情页排版：文字为主，影像为辅

**背景**：复核详情和病例详情里影像占掉一半宽度、最高 420px，草稿与诊断反而被挤成窄栏。

**改动**：`.split` 从 1:1 改成 `minmax(0, 1.65fr) minmax(0, 1fr)`，`.review-image` 的 `max-height` 420 → 260，仍用 `object-fit: contain` 保持比例不裁切。

**结果**：左栏（草稿/分析/表单）明显变宽，右侧影像卡退到辅助位；900px 以下断点仍是单列堆叠。

**取舍**：没有把影像做成缩略图+点击放大——看片是复核动作的一部分，缩略图会多一次点击；折中是把高度压到 260px，保证一屏内能同时看到草稿首段。

**面试一句**：详情页的栅格比例应当由“主要任务”决定，而不是让最显眼的元素（大图）自动占一半。

## 63. 2026-12-07 / 0.39.0 / 可展示的演示与简历

**背景**：项目功能已经够多，但仓库首屏还是 0.11.0 时代的 `/clinic` + `/pilot` 录屏，和现在的双端工作台对不上；简历里的数字也停在 491。

**做法**：
- 给 SPA 加了演示直达链接 `/app/?demo=doctor|patient`（用公开演示账号自动登录，登录后把参数从地址栏去掉），这样既能给人演示，也能被无头浏览器截图。
- 用 Edge 无头模式按六幕截取真实页面（登录 / 患者分析 / 医生接诊 / 患者分组 / 复核队列 / 复核详情），再用 Pillow 合成带说明条的 GIF：`docs/assets/demo-medvlm-038.gif`（1280×896，4.7 MB）。
- README 首屏换成新 GIF，加了一张「先看什么」表（演示 / 简历 / 运行手册 / 运维 / 运行时），演示账号写在正文里。
- 简历按 0.38.4 重写医学项目段：541 tests、11 项校验、双端与患者号、SSE/回放、云端 `qwen3-vl-plus` 与本地 2B 的 20 例对照；`docs/resume/` 同时放 PDF 与 LaTeX 源码。

**结果**：README 首屏与实际界面一致；简历 3 页，数字与仓库对得上（`541 tests`、`12 条检索回归`、`137 条知识库`）。

**取舍**：没上 ffmpeg，GIF 用 Pillow 逐帧合成——少一个构建依赖，代价是没有声音、帧率低；六幕每幕 2.6 秒，够看清文字。

**面试一句**：演示素材应当从“当前真实界面”一键产出，否则 README 会在两个版本后开始骗人。
