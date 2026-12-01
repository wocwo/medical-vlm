# 评审简报：把医学影像 VLM 流水线升级为可审计 Agent

> **本文用途**：交给外部评审（Gemini）做设计评审与方案完善。文中所有代码位置、指标数字均来自真实仓库，不是设想。
> **请评审者先读 §11「期望你产出什么」，再回到正文。**

---

## 0. 给评审者的开场指令（可直接引用）

```
你是一位同时做过 LLM Agent 系统与医疗 AI 工程化的架构评审。
下面是一个真实项目（已跑通、有测试、有实测数字）的现状与我拟定的升级方案。
我不要鼓励，也不要泛泛的"建议加强测试"。我要：

1) 指出方案中事实性错误、逻辑漏洞、以及"看起来合理但实测会失败"的地方；
2) 对每个关键决策给出替代方案，并说明在"单病例、只读工具、4GB 显存、兼职 5 周"的约束下哪个更优；
3) 明确回答：这个项目到底该不该做 Agent？如果该做，最小的"能证明是 Agent"的实验是什么？
4) 按「问题 / 建议 / 代价 / 优先级(P0-P2)」四段式输出，可以否定我的方案。
```

---

## 1. 项目是什么

一个**研究原型**级医学影像问答服务，不是医疗器械。核心链路：

```
影像(JPEG/PNG/DICOM) → 质量闸门 → 3×3 ROI 确定性测量 → 混合检索(KB 24 条)
→ 单次 VLM 生成 → 11 条规则校验 → 定向修复 → 仍失败则 safe_mode 事实清单
```

**技术栈**：Python 3.10-3.12、Pydantic v2、FastAPI、NumPy/Pillow；运行时模型为本地
Qwen2-VL-2B-Instruct，4-bit 量化后在 4 GB 笔记本显存上 1.42-1.69 GB 峰值运行；
微调实验用 Qwen3-VL-2B-Instruct。379 个测试全绿，纯 CPU 可跑（mock 后端）。
两次 IU X-Ray QLoRA 都是负结果：160 例时 adapter 20/20 输出同一模板；扩到 1,000 例
后 unique 只从 1 升到 8，87/100 仍是同一句正常模板。判为模式坍缩，不作为报告能力证据。

**它已经解决的真问题**（这是本项目唯一有价值的部分，请重点审这一段）：

原始版本存在「RAG 把资料里的 CT 值搬到当前影像上并据此断言出血」的幻觉。改造后：

| 指标（40 例合成机制集，4-bit GPU 实测） | 改造前 | 规则校验后 | 定向修复后 |
| --- | --- | --- | --- |
| 正常图过度诊断 | 10/10 | 0/10 | **0/10** |
| 应拒答实际拒答 | 3/15 | 15/15 | **15/15** |
| 禁忌表述命中 | 15/40 | 1/40 | **1/40** |
| 数值可溯源率 | 86.7% | 100% | **100%** |
| safe_mode 占比（代价） | 0% | 67.5% | **27.5%**（其余为质量闸门拒答） |
| 异常图保留 | — | 7/10 | **10/10** |

单例端到端：GPU 5.4 s，CPU 33.8 s。知识库 24 条为教材要点整理稿，`review_status: unreviewed`。

**已知未解决**：只支持单帧 2D；无病史/化验；实体召回靠关键词表；RAG 仍可能把分级数值带到当前图（
已用规则拦截，但根因未除）。

---

## 2. 现状代码结构（评审需要的全部事实）

```
src/medvlm/
├── pipeline.py        # DiagnosisPipeline.diagnose()：唯一边界，5 步硬编码
├── tools/imaging.py   # measure_grid(image, grid=3, mask_ratio=0.38) -> list[RoiStat]
│                      # assess_quality(image) -> QualityAssessment(ok, action, reasons, metrics)
│                      # grounded_findings(facts) -> {high_density, max_hu}
├── verify.py          # verify_report(text, *, facts, retrieved_count, prompt, settings) -> VerificationResult
│                      # 9 项检查：数值溯源(±10/10%)、所见溯源、引用、禁语、结构、建议、危险信号、免责声明
├── repair.py          # repair_report(text, *, facts, settings) -> RepairOutcome(text, repairs, changed)
├── safety.py          # detect_risk_flags(text, terms)、build_safety_footer、normalize_output
├── rag/engine.py      # RagEngine.retrieve(query, *, query_hint, top_k, min_score) -> list[Hit]
│                      # select_context(hits) -> (used_hits, numbered_context)
├── models/            # mock / qwen2_5_vl，统一 generate(image, prompt, ...) -> str
├── config.py          # Settings{model, rag, server, safety}，默认 < YAML < 环境变量
└── server/            # FastAPI: /health /models/info /diagnose(/json|/dicom) /rag/query
```

`pipeline.diagnose()` 的实际顺序（**关键**：这是本次要改的对象）：

```python
quality = assess_quality(image)              # 不合格直接拒答，不调模型
facts   = measure_grid(image)                # 3×3 ROI，HU 由工具算
hits    = rag.retrieve(question)             # 检索一次
prompt  = rag.build_prompt(...) + grounding_block(facts)
raw     = model.generate(image, prompt)      # 模型只出现这一次
verification = verify_report(...)            # 不过 → repair → 再校验 → safe_mode
```

**注意**：调用顺序、参数、次数全部由代码写死；模型只负责把已算好的数字写进文字。
所以它现在是"带工具和校验器的流水线"，不是 Agent。

---

## 3. 想做的事：Agent 化

**动机（必须被挑战）**：真实阅片是「先判断窗宽是否合适 → 换窗 → 测量 ROI → 发现可疑 → 再查指南 → 交叉核对 → 写报告」。
pipeline 只能"检索一次、生成一次"，无法根据中间结果改变后续动作。

**目标形态**：单病例、工具驱动、有界循环。
`INTAKE → PLAN → ACT* → REPORT → VERIFY → DONE`，Planner 每步输出严格 JSON，
模型自己决定"调什么工具、调几次、何时停"；数值仍必须由工具产生；报告只能引用 Fact。

**核心差异（如果成立）**：多步过程里每一步都能被工具核对，所以"多步"不是把幻觉拉长，而是把幻觉变成可拦截的中间态。

**计划做 5 个只读工具**：

| 工具 | 作用 | 复用 |
| --- | --- | --- |
| `imaging.quality` | 质量/伪影判定 | `assess_quality` |
| `imaging.measure` | 3×3 ROI 统计 + high_density | `measure_grid` + `grounded_findings` |
| `rag.search` | 混合检索，返回带编号条目 | `RagEngine.retrieve` |
| `safety.red_flags` | 危险信号匹配 | `detect_risk_flags` |
| `finalize` | 唯一终止动作 | 新写 |

**运行时有五道闸**：`max_steps=12`、`max_tool_calls=16`、单工具 ≤3、墙钟 180 s、
连续 2 步无新增 Fact/无新文档 → 强制收敛。任何一项触发都产出「未完成项」安全报告。

**状态只存事实，不存聊天记录**：

```python
Fact(key, value, unit, source∈{tool,context,kb}, call_id, confidence)
CaseState(case_id, image_ref, question, phase, facts, tool_results,
          open_questions, budget, steps, trace_id)
```

`call_id` 在 `source=tool` 时必填，报告里的每个数值都要能回溯到某次工具调用。

---

## 4. 已识别的一处设计矛盾（请复核我的修正是否正确）

`PLAN.md` 的状态机把 `VERIFY` 画在 `REPORT` **之前**。但校验对象是报告文本，文本在 `REPORT` 阶段才生成，
按原图实现等于"校验空字符串"。

我的修正：`ACT(finalize) → REPORT(draft) → VERIFY → repair → VERIFY → REPORT(safe_mode) → DONE`。
**请判断**：这个顺序是否引入了新的问题（例如 safe_mode 报告本身是否也需要过一遍校验、避免"降级产物无人校验"）？

---

## 5. 关键设计决策（请逐条挑战）

| # | 决策 | 备选 | 我的理由 | 代价 |
| --- | --- | --- | --- | --- |
| D1 | 阶段 FSM + ACT 内有界循环 | 纯 ReAct / 纯 DAG / 多 Agent | 医疗要可审计、可恢复、可测试；FSM 固定阶段，ACT 内让模型选工具 | 比纯 ReAct 多写状态机；不如 DAG 快 |
| D2 | 数值一律由工具产生 | 让模型写 HU/尺寸 | 已实测：模型会把 KB 里的「60-80 HU」搬到图上 | 工具覆盖不到时只能写"无法测量" |
| D3 | v1 工具全只读 | 允许写 PACS/归档 | 重试安全、无副作用、合规风险低 | 不能自动回写报告 |
| D4 | Verifier 规则优先，LLM judge 只做 advisory | 全靠 LLM 评审 | 规则可测可回归；judge 会漂移 | 规则覆盖有限 |
| D5 | Planner（文本）与 Worker（VLM）分离 | 一个 VLM 全包 | 本地 3B 规划能力弱；分层后可换模型、可降级 | 多一次调用，延迟增加 |
| D6 | State 存事实而非 message 历史 | 直接拼聊天历史 | 事实可校验、可压缩；聊天会撑爆上下文且无法核对 | 需设计抽取规则 |
| D7 | 每步检查点 + request_id 幂等 | 失败重跑整条链 | 断点续跑、避免重复计费 | 存储与恢复逻辑变复杂 |
| D8 | 单 Agent + 工具，不做多 Agent | Planner/Critic/Executor | 多 Agent 增加不可控面，收益在开放域任务 | 少一个可讲的亮点 |

---

## 6. 拟定的实施切片（5 个 PR，约 4-5 天）

**先做"控制流"，暂不接真实模型规划**，理由是：规划质量差是已知风险，若与运行时 bug 混在一起，
出问题无法定位。判据设计成可证伪：

> 同一张图，换两份不同的 Planner 脚本 → 必须得到两条**不同长度、不同工具序列**的轨迹。

| PR | 内容 | 验收 |
| --- | --- | --- |
| P1 | `ToolSpec` + `ToolRegistry`（schema/超时/重试/缓存/截断/审计） | 6 条单测：坏参数、超时、缓存命中、超长截断 |
| P2 | 4 个工具包装 + 契约测试 | 与 pipeline 同输入同输出；非法参数不抛异常，返回 `TOOL_BAD_ARGS` |
| P3 | `Budget` + `CaseState` + `AgentRuntime`(FSM) + trace JSONL | 无模型也能跑完空壳；预算 5 个分支各有测试 |
| P4 | `FakePlanner` + `RulePlanner` + 3 条黄金轨迹 + 终止性属性测试 | 任意随机决策 ≤ max_steps 终止 |
| P5 | `report.py` 接 `verify_report`/`repair_report`/`safe_mode` + CLI | 端到端；两次运行结果确定一致 |

**硬约束**：不允许为了让黄金轨迹通过而放宽 `verify.py` 阈值或把 `facts` 传空。
若轨迹不过，先查 facts 与 grounding 块是否一致。

**明确不做**：HTTP `/cases`、SSE、HITL、DICOM series、Postgres/Redis、多 Agent、新依赖。

---

## 7. 完整路线图（5 周，供评审裁剪）

| 里程碑 | 内容 | 验收 |
| --- | --- | --- |
| M0 | 基线：10 例 pipeline 数据、指标与红线 | 数字落表 |
| M1 | 工具层 + 骨架 | 10 个工具契约测试 |
| M2 | Agent core：FSM/Planner/Executor/Checkpoint | 黄金轨迹 100%，无死循环 |
| M3 | 验证与安全：7 项检查 + safe_mode + 注入测试 | 注入拦截 100%，critical 0 |
| M4 | 评测：20 合成 + 10 公开 + judge 校准 + pipeline vs agent 消融 | 报告有 95% CI |
| M5 | 服务化：SSE + SQLite + HITL + 并发 | kill -9 可恢复，p95 达标 |
| M6 | 交付：演示脚本、文档、面试 Q&A | 陌生人 30 分钟跑起来 |

---

## 8. 约束（不可违反）

- **硬件**：4 GB 显存笔记本，CPU 亦可跑；不允许假设 A100。
- **数据**：无真实临床数据授权；只能用合成集 + 公开脱敏集；不得声称临床有效性。
- **合规**：研究原型，非医疗器械；不自动签发报告；必须保留免责声明与 HITL。
- **工程**：尽量不加第三方依赖（当前核心仅 NumPy/Pillow/Pydantic/FastAPI）；离线可跑。
- **数字**：禁止编造指标；每个数字必须能指到脚本与数据集。
- **时间**：兼职 3-4 h/天，5 周；MVP 2 周。

---

## 9. 我最担心的五个失败模式

1. **为 Agent 而 Agent**：5 个只读工具、单病例、步骤其实很固定，显式 DAG 可能更可靠、更快、更好测。
2. **Planner 是假自主**：如果 RulePlanner 覆盖了 90% 病例，真模型只是在"复述规则"，那 Agent 的增量是零。
3. **Fact 抽取成为新瓶颈**：工具结果 → Fact 的映射规则若不全，报告会大面积"无法测量"，safe_mode 比例回升。
4. **评测没有统计意义**：3 条黄金轨迹 + 40 例合成集，无法支撑"agent 优于 pipeline"的结论；n 太小，bootstrap CI 会很宽。
5. **安全面扩大**：把工具选择交给模型后，KB 注入文本可能诱导模型调用错误工具或错误参数（如超大 bbox 拖垮耗时）。

---

## 10. 现有的、可复用的资产（避免重复造）

- 11 项规则校验（含 claim 级证据校验）+ 行级定向修复 + safe_mode 模板；
- 40 例幻觉机制集（异常/正常/伪影/对抗各 10 例）与评分脚本 `score_reports.py`；
- 26 个错误码的 taxonomy + 标注指南 + κ 判定流程；
- CPU/GPU 双后端、4-bit 量化实测数据、离线部署脚本、doctor 体检；
- 379 个测试（含 M2 workflow 25 条、M3 runtime benchmark 10 条、LLM Planner/动作掩码 25 条、
  M4 部署与适配器 16 条、claim 级校验 9 条、IU X-Ray 数据管线 6 条、
  否定感知标签 11 条、M5 复核 21 条：单图 10 + 队列 11、pilot UI 9 条）与 CI（3 个 Python 版本）；
- IU X-Ray QLoRA 管线：Qwen3-VL-2B 4bit、0.408% 可训练参数、峰值 3.2–3.3 GB、
  adapter 可加载；160 例、1,000 例、160 例平衡 smoke 三组负结果都证明会模式坍缩，
  不是报告质量结论。0.8.3 的语义异常召回 0/8，说明 exact unique 不是充分门线。

---

## 11. 期望你产出什么（按此结构回答）

**A. 结论先行（≤10 行）**
这个项目该不该做 Agent？如果该做，一句话说清"最小可证明实验"；如果不该做，说清应该改做什么。

**B. 逐条挑战（表格：问题 / 建议 / 代价 / 优先级 P0-P2）**
至少覆盖：D1-D8 每一条、§4 的 VERIFY 顺序、§6 的五 PR 切分、§9 的五个失败模式。

**C. 替代架构（给图或伪代码）**
如果你认为 FSM 不是最优，给出你的方案（DAG / 纯 ReAct / 分层 planner-executor / 其他），
并说明在"可审计 + 4GB + 5 周"约束下它赢在哪、输在哪。

**D. 评测设计（这块我最缺）**
- 如何在 n≤50 的情况下，让 "agent vs pipeline" 的配对比较有说服力？
- 应该报告哪些指标（任务成功率？数值可溯源率？步数？safe_mode 比例？成本？），各自的定义与陷阱？
- 黄金轨迹测试与"真实模型轨迹"测试的边界在哪？前者会不会给出虚假的安全感？

**E. 安全与合规**
把工具选择权交给模型，新增了哪些攻击面？给出最小可行的防护清单（不要泛泛的"做输入校验"）。

**F. 裁剪建议**
如果只有 2 周（而非 5 周），砍掉什么、保留什么？给出你的一页纸 MVP 定义。

**G. 一句话简历 bullet**
基于现状数字与你的建议，写 3 条不含水分的简历描述（要求：每条有一个数字，且该数字在本项目里可复现）。

---

## 12. 附：我希望被你否定的三个具体主张

1. 「FSM 固定阶段 + ACT 内自由选工具」比「纯 ReAct」更适合医疗——我认为可审计性压倒灵活性，但这可能只是偏好。
2. 「先 FakePlanner 再真模型」是对的——但也可能是在用假自主掩盖"真模型根本规划不了"的事实。
3. 「5 个只读工具足够证明 Agent 价值」——也可能工具太少，循环退化成固定 3 步，与 DAG 无异。

---

*本文档由项目作者与 AI 协作起草；所有指标来自 40 例合成集，不构成临床证据。*
