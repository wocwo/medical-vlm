# 简历项目内容：医学影像 Agent 复核工作流

> 用途：直接复制到简历/作品集/面试自我介绍。  
> 口径：所有数字来自仓库当前版本（0.11.0，379 passed / 2 skipped）。  
> 底线：**不写“诊断准确率”**；19/20 是“按预期动作处置正确率”，不是医学准确率。

## 1. 简历项目栏（中文主版，推荐）

**医学影像 Agent 复核工作流** ｜ 个人项目 ｜ Python / FastAPI / LangGraph / Qwen-VL

- 从 0 到 1 构建医学影像 Agent：把写死的“质量门 → ROI 测量 → RAG → 危险信号 → 报告”改成有界工具循环，带步数/工具/超时预算与 JSONL trace；379 个自动化测试、2 skipped。
- 设计 claim 级证据校验与 Repair/safe_mode：拦截“低密度数值却写高密度/出血”、ROI 数值错配、引用不存在 ROI；40 例配对评测中 Agent 异常保留 13/14，pipeline 10/14（p=0.25，样本不足，不宣称显著）。
- 实现 API VLM 草稿 → 人工复核状态机（awaiting_review / approved / rejected）与 SQLite 队列；20 例批量复核 19/20 按预期动作处置、0 failed、11 条待复核；真实 Qwen3-VL 单例 4 步 4.4 s。
- 搭建 `/pilot` 校内复核台（FastAPI + SQLite）：队列、影像、草稿、改稿、approve/reject、reviewer/时间审计与越界影像校验；9 条 UI 测试，完成浏览器 smoke。
- 用评测驱动选型：2B LLM Planner 直接决策率 46.1% → 64.0%（动作掩码），关闭规则回退后仅 1/20 完成，据此保留 RulePlanner 默认，避免把“规则兜底”误报成模型能力。

## 2. 30 秒短版（简历项目名下方一行）

> 独立开发医学影像 Agent 复核工作流：有界工具循环 + claim 级证据校验 + 医生复核状态机 + FastAPI 复核台；379 tests；20 例批量 19/20 按预期动作处置、0 failed；真实 Qwen3-VL 单例 4.4 s。

## 3. 英文版（投外企/英文简历）

**Medical Imaging Agent Review Workflow** — Personal Project

- Built an end-to-end medical imaging agent that replaces a hard-coded pipeline with a bounded tool loop (quality gate → ROI measurement → RAG → red flags → report), including step/tool/time budgets and JSONL tracing; 379 automated tests.
- Added claim-level evidence verification and repair/safe-mode fallbacks to block low-density-as-hemorrhage claims, ROI value mismatches, and nonexistent ROI references; on a 40-case paired evaluation, the agent preserved abnormal findings in 13/14 vs. 10/14 for the pipeline (p=0.25; underpowered, not claimed as significant).
- Implemented an API-VLM draft → human review state machine (awaiting_review / approved / rejected) with a SQLite queue; 19/20 cases handled with the expected action, 0 failed, 11 awaiting review; a real Qwen3-VL single case completed 4 steps in 4.4 s.
- Built a FastAPI `/pilot` review desk with image preview, draft editing, approve/reject, reviewer/timestamp audit, and path allow-listing; 9 UI tests plus a browser smoke test.
- Used evaluation to drive design: 2B LLM planner direct-decision rate improved from 46.1% to 64.0% with action masking, but only 1/20 completed with fallback disabled; kept RulePlanner as default instead of overstating model capability.

## 4. 按岗位微调

### 算法 / Agent 岗（突出决策与评测）

- 有界 Agent 运行时：Planner → 单工具执行 → Fact 回灌 → 再决策；连续无新事实强制收尾，预算耗尽降级。
- 双 Planner：RulePlanner 保底，LLMPlanner 严格 JSON + 工具白名单 + 参数校验 + 动作掩码 + 一次重试 + 回退。
- 评测：R0 pipeline / R1 Rule / R2 Scripted / R3 LLM 同数据同模型；Wilson CI、配对 McNemar；负结果也写进报告。
- 微调：Qwen3-VL-2B 4bit QLoRA（PEFT/bitsandbytes），200 步后识别出“87/100 同一模板”的模式坍缩，建立多样性/异常召回门线。

### 后端 / 平台岗（突出服务与状态）

- FastAPI + SQLite：复核队列、审计事件、文件状态机；`review.json` 是唯一事实源，DB 只做索引。
- 状态机：`awaiting_review → approved/rejected`，重复复核/空 reviewer/空报告/越界影像全部拒绝。
- 可测试性：依赖注入、临时目录、`TestClient`；379 tests，CI 覆盖 3 个 Python 版本。
- 可观测性：request_id、JSONL trace、p50/p95、失败降级。

### 医疗 AI / 产品岗（突出边界）

- 明确“AI 只出草稿、医生签字才出报告”；没有复核就不产生 `report.md`。
- 不把 19/20 说成诊断准确率；pilot 只测可用性/复核行为，不测临床效果。
- 识别公开数据限制：HEADLINE 关闭、CQ500/RSNA 只有标签、CheXpert 协议禁止 derivative；不硬凑“医学能力”。

## 5. 技能关键词

`Python` `FastAPI` `SQLite` `LangGraph` `Pydantic` `pytest` `Ruff` `GitHub Actions`
`Qwen2-VL` `Qwen3-VL` `Transformers` `PEFT` `QLoRA` `bitsandbytes` `4-bit quantization`
`RAG` `FAISS` `OpenAI-compatible API` `Agent workflow` `human-in-the-loop` `evaluation`

## 6. 数字口径（面试必须说清）

| 可以写 | 不要写成 |
| --- | --- |
| 20 例批量复核，19/20 按 `expected_action` 正确 | “诊断准确率 95%” |
| 11 条草稿待复核 | “医生已验收/临床可用” |
| 真实 Qwen3-VL 单例 4 步、4.4 s | “API 已大规模验证” |
| 40 例配对，异常保留 13/14 vs 10/14，p=0.25 | “显著优于 baseline” |
| 2B Planner 直接决策率 64.0%，no-fallback 1/20 | “2B 已能自主规划” |
| QLoRA 200 步后 87/100 同一模板 | “微调提升了报告质量” |
| 已完成 pilot 方案与复核台 | “已完成 3–5 人临床 pilot” |

## 7. 面试 STAR（90 秒）

- **S**：原项目是单图 VLM 问答，报告有数值幻觉，出了事无法追责；2B 模型换大模型也受 4 GB 显存限制。
- **T**：把“模型直接出报告”改成“模型出草稿、证据可校验、医生必须复核”的可审计工作流。
- **A**：有界工具循环 + claim 级校验 + 草稿/复核状态机 + SQLite 队列 + `/pilot` 页面；用配对评测和负结果决定默认 RulePlanner。
- **R**：379 tests；20 例 19/20 预期动作正确、0 failed；真实 API 单例跑通；明确“技术链路可用 ≠ 报告可用”。

## 8. 一页项目总结（作品集开头）

> 这是一个“医学影像 Agent + 人工复核”的研究原型。它不追求自动诊断，而是把
> 模型输出降级为草稿：工具事实可追溯、claim 有证据校验、医生不签字就没有最终报告。
> 项目包含有界 Agent 运行时、规则/LLM 双 Planner、claim 级 Verifier、FastAPI 复核台、
> SQLite 队列与 379 个测试；也记录了 2B Planner、QLoRA、API VLM 的三组负结果，
> 用来界定“什么能写、什么不能写”。

## 9. 参考高星简历仓库后的改写版

参考对象：

- [geekcompany/ResumeSample](https://github.com/geekcompany/ResumeSample)：约 2.8 万星的中文程序员简历模板；
- [salomonelli/best-resume-ever](https://github.com/salomonelli/best-resume-ever)：高星简历排版模板；
- [resumejob/awesome-resume](https://github.com/resumejob/awesome-resume)：简历写法/样例索引；
- [youngyangyang04/Markdown-Resume-Template](https://github.com/youngyangyang04/Markdown-Resume-Template)：Markdown 简历模板。

这些仓库共同点不是“技术名词多”，而是：

1. **一页、短句、动词开头**：设计 / 实现 / 定位 / 验证 / 优化，不写“负责/参与/精通”。
2. **项目名 + 角色 + 技术栈占一行**，正文 3–4 条 bullet，不写成段落。
3. **一条 bullet 只讲一个动作**：方法 → 结果 → 数字；技术栈不塞进每条。
4. **数字可核验**：测试数、延迟、样本数、通过率；没有数字的形容词删掉。
5. **不写自我评价**：“学习能力强/抗压”这类内容占空间，面试官不看。
6. **负结果不放进简历主 bullet**，留到面试讲；简历只写“因此保留 RulePlanner 默认”。

按这个标准，把主版压成 4 条：

**医学影像 Agent 复核工作流** ｜ 个人项目 ｜ Python / FastAPI / LangGraph / Qwen-VL

- 设计有界工具循环替代固定流水线（质量门 → ROI 测量 → RAG → 危险信号 → 报告），加入步数/工具/超时预算与 JSONL trace；379 个测试覆盖状态机、预算、CLI 与 API。
- 设计 claim 级证据校验，拦截“低密度数值写成高密度/出血”、ROI 数值错配、引用不存在 ROI；40 例配对评测中异常保留 13/14，pipeline 10/14（p=0.25，样本不足）。
- 实现 API VLM 草稿 → 人工复核状态机与 SQLite 队列；20 例批量 19/20 按预期动作处置、0 failed、11 条待复核；真实 Qwen3-VL 单例 4 步 4.4 s。
- 搭建 FastAPI `/pilot` 复核台（影像、草稿、改稿、approve/reject、reviewer/时间审计）；9 条 UI 测试；用评测确认 2B Planner 直接决策仅 64.0%，保留 RulePlanner 默认。

如果版面只够两行：

> 医学影像 Agent 复核工作流：有界工具循环 + claim 级校验 + 人工复核状态机 + FastAPI 复核台；379 tests，20 例 19/20 按预期动作处置，真实 Qwen3-VL 单例 4.4 s。
>
> 技术栈：Python / FastAPI / SQLite / LangGraph / Qwen2-VL / Qwen3-VL / PEFT / QLoRA / pytest。

### 改写前后的差别

| 改写前 | 改写后 |
| --- | --- |
| 一条 bullet 塞 3 个技术点 + 2 个数字 | 一条只讲一个动作，数字放结尾 |
| “从 0 到 1 构建”开头 | “设计/实现”开头，直接说做了什么 |
| 把“p=0.25、样本不足”写成括号长注 | 保留简短口径，详细解释留面试 |
| 技术栈重复出现在每条 | 技术栈单独一行 |
| 负结果占一条 bullet | 只留“保留 RulePlanner 默认”，负结果留面试 |

> 高星模板主要解决“排版和信息密度”，不证明内容一定适合算法岗；
> 投 Algorithm/Agent 岗时，优先保留“评测、状态机、失败分析”，少写纯前端/页面细节。

