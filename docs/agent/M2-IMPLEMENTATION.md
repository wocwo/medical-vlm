# M2 实现说明：纵向病例长程工作流（v1）

> 版本：0.5.0（2026-11-25）  
> 范围：10 个合成患者 × 2 次检查 = 20 个 case；只做一条纵向切片，不做平台。  
> 任务书：[M2-LONG-HORIZON-PLAN.md](M2-LONG-HORIZON-PLAN.md)  
> 测试：`tests/test_workflow.py`（25 条）

---

## 1. 为什么做 M2

M1 的 Agent 是“单图、秒级、无状态”的有界循环：一次请求内走完
`quality → measure → rag → finalize`，进程退出后什么都不剩。它证明了
“Planner 可以换工具序列”，但没有回答产业系统真正难的四个问题：

1. **durable execution**：进程在第 3 个节点崩了，前面算出的质量/测量结果会不会丢？
2. **HITL（human-in-the-loop）**：报告需要医生审核，医生 2 小时后才回来，进程能退出吗？
3. **控制流**：无既往、既往质量不合格、医生拒绝，是否要写三套 if/else？
4. **跨会话记忆**：下一次分析怎么拿到上一次的病灶大小/HU，而不是让模型编？

M2 v1 用“同一患者的本次 + 既往两次检查”把四个问题同时压进一条真实切片：
状态、暂停/恢复、条件分支、纵向对比都在图里，而不是靠把步数调大。

## 2. 边界（v1 做什么 / 不做什么）

**做**

- 10 个合成患者 × 2 次检查，共 20 个 case；
- 本次 + 既往的 3×3 ROI 网格测量与面积/HU 对比；
- SQLite 病例注册表 + LangGraph checkpoint；
- `case run` 断点恢复、`case batch` 顺序批处理；
- `interrupt` 人工复核，approve/reject 后恢复；
- 每例 `result.json`、`report.md`、`draft.md`、`review.json`、`trace.jsonl`；
- 测试覆盖恢复、幂等、复核、质量不合格与 `comparison.available=false` 分支。

**不做**

- Web UI、多用户、权限/租户；
- Postgres / Redis / Celery / Temporal；
- 并行、分布式 worker、队列；
- 多 Agent 协作；
- 真实 PHI、DICOM series、PACS；
- claim 级 judge、SFT/RL；
- 重写 M1 的工具、Verifier、Repair。

## 3. 结构

```text
src/medvlm/workflow/
  __init__.py      # CaseRunner / CaseState / CaseStatus
  state.py         # CaseStatus / CaseState / initial_state / state_result
  store.py         # manifest、SQLite cases/reviews、幂等查询
  compare.py       # 3×3 ROI 面积/HU 差值、overall 方向
  nodes.py         # load/quality/measure/compare/retrieve/draft/review/finalize
  graph.py         # StateGraph、条件边、checkpointer
  runner.py        # run_case / resume_case / run_batch / review_case / status
  artifacts.py     # 每例产物落盘、force 归档
```

CLI 复用 `src/medvlm/cli.py`，新增 `medvlm case run|batch|review|status`。
配置在 `src/medvlm/config.py::WorkflowSettings`。

### 3.1 状态

`CaseState` 是 LangGraph 的 state（TypedDict 风格），只放可序列化字段：

| 字段 | 含义 |
| --- | --- |
| `case_id` / `patient_id` | 病例/患者标识 |
| `current_image` / `prior_image` | 图片路径（不塞 base64） |
| `question` / `modality` | 本次问题与模态 |
| `current_date` / `prior_date` | 两次检查日期 |
| `current_quality` / `prior_quality` | 质量评估结果 |
| `current_measure` / `prior_measure` | 3×3 ROI 测量 |
| `comparison` | 面积/HU 差值、overall、prompt_lines |
| `rag` | 检索 query/hits/context |
| `report` / `verification` / `safe_mode` | 草稿与 Verifier 结果 |
| `review` | 复核决定（approve/reject + reviewer + note） |
| `status` | `running/awaiting_review/completed/refused/rejected/failed` |
| `attempts` / `error` | 第几次 attempt、失败原因 |

图片只存路径，state 本身可 JSON 序列化；这是 checkpoint 能落 SQLite 的前提。

### 3.2 图

```text
START
  ↓
load_case
  ↓
quality ──(本次质量不合格 → safe report)──────────────┐
  ↓                                                    │
measure                                                │
  ↓                                                    │
compare                                                │
  ↓                                                    │
retrieve                                               │
  ↓                                                    │
draft ──(safe_mode)────────────────────────────────────┤
  ├──(review_required)──→ review ──(reject)──→ END     │
  │                         └──(approve)──→ finalize ←──┘
  └──(no review)──────────────────────────→ finalize
```

- `quality` 只对“本次”不合格直接拒答；既往不合格只记录，不阻塞本次。
- `measure` 只在有可用既往时才测 prior；没有既往时 `comparison.available=false`。
- `compare` 用同 ROI 网格，避免“这次 r2c2、上次 r2c3”的错位对比。
- `draft` 复用 `agent.report.compose_report`，把 `comparison.prompt_lines` 注入提示词，
  然后跑现有 Verifier/Repair；`has_prior=True` 时跳过“缺少既往”检查。
- `review` 只调用 `interrupt(payload)`；恢复后写 `review`，拒绝则 `status=rejected`、
  `report=None`，直接 END，不生成最终报告。
- `finalize` 把 safe 报告标成 `refused`，否则 `completed`。

## 4. 持久化与恢复语义

### 4.1 两张 SQLite 表

- `cases`：病例输入 + 状态 + `result_json` + `error` + `updated_at`；
- `reviews`：每次 approve/reject 的 reviewer/note/时间，保留审计链。

`thread_id = f"{case_id}#{attempts}"`。每个 attempt 独立线程，避免 `--force` 重跑时
LangGraph 把旧 checkpoint 和新输入混在一起。

### 4.2 崩溃恢复

`run_case` 的顺序：

1. 查 `cases`；没有记录 → `mark_attempt` + 新 thread；
2. 有记录且 `running/failed` → `resume_case`（从最后一个 checkpoint 继续）；
3. 有记录且 `completed/refused/rejected` → 返回已有结果（幂等）；
4. `--force` → 旧产物归档到 `history/<timestamp>/`，attempts+1，新 thread。

`resume_case` 只在 `snapshot.next` 包含 `"review"` 时要求 decision；其余节点直接
`graph.invoke(None, config)` 续跑。这一点是实测踩出来的：最初把所有非空 `next`
都当 review，导致 draft 崩溃后的恢复被误判为“等待复核”。

### 4.3 人工复核与 `interrupt`

- `--review`（或配置 `workflow.review_required=true`）时，draft 后进入 review；
- 首次 `invoke` 返回 `{"__interrupt__": [...]}`，`graph.get_state(cfg).next == ("review",)`；
- 进程可以退出；`case review --approve/--reject` 用 `Command(resume=decision)` 恢复；
- LangGraph 会**重新执行 review 节点**，`interrupt()` 返回 resume 值，节点再写 `review`；
- approve → `finalize` → completed；reject → `rejected`，不写 `report.md`。

复核 payload 含 `case_id`、`patient_id`、`report`、`verification_passed`、`comparison`
与 `safe_mode`，足够医生在不看原始 state 的情况下判断；完整草稿在 `draft.md`。

### 4.4 幂等与 `--force`

- 同一 manifest 再跑 `case batch`：终态病例 `skipped`，不重复调用模型；
- `--force` 才新建 attempt；旧 `result.json/report.md/draft.md/review.json` 归档，
  避免“新结果被旧报告覆盖”；
- 首次运行新建 `trace.jsonl`；恢复时以 append 模式续写同一个文件。

## 5. 纵向对比

`compare_measurements(current, prior)` 对同一 ROI：

- 面积差 `>= 20 mm²` 或 HU 差 `>= 5` 才认为有方向，否则 `stable`；
- 单 ROI `direction` 取 `larger/smaller/stable/mixed`；
- overall 由所有 ROI 汇总：全 stable→stable；有增有减→mixed；否则取主导方向；
- `prompt_lines` 只给模型“r2c2 增大”这类方向，**不把 prior 的绝对数值写进提示词**。
  原因是当前 Verifier 的数值校验以“本次 ROI 测量”为上下文，prior 数值会被误判为
  不可溯源；精确差值放在 `result.json`，由前端/医生查看。

## 6. 数据与实测

### 6.1 合成数据

`scripts/generate_longitudinal_cases.py`：

- 10 个患者 × prior/current 两张 256×256 头颅 CT phantom；
- 10 进展、4 好转、4 稳定、2 吸收；
- 固定种子 20251125；
- 输出 `data/eval/longitudinal/manifest.json` + `images/*.png`；
- manifest 含 `truth.prior_radius_px/current_radius_px/expected_direction`，用于核对；
  `expected_direction=resolved` 表示本次面积为 0，v1 的 `compare` 把它归入 `smaller`，
  不单独输出 `resolved`。

### 6.2 mock 批量（本机）

```bash
python -m medvlm case batch --mock \
  --manifest data/eval/longitudinal/manifest.json \
  --db reports/final-m2/cases.sqlite \
  --artifacts-dir reports/final-m2/cases --json
```

| 指标 | 结果 |
| --- | --- |
| 总数 | 20 |
| completed | 20 |
| failed / refused / rejected | 0 / 0 / 0 |
| attempts | 1 |
| 方向 | larger=10, smaller=6（含 2 例 resolved）, stable=4 |
| 与 truth 一致 | 20/20（resolved 按 smaller 分组核对） |
| 每例产物 | result.json + report.md + trace.jsonl |

第二次同 DB 执行：`skipped=20`，其余全 0。

### 6.3 复核

`long-progress-01`：

1. `case run --review` → `awaiting_review`，`draft.md` 存在、无 `report.md`；
2. `case review --approve --reviewer dr-demo` → `completed`；
3. `review.json` 写入 `{"decision":"approve","reviewer":"dr-demo"}`（传 `--note` 时附带 note）；
4. `draft.md` 删除，`report.md` 生成。

拒绝路径：`long-progress-02 --reject` → `rejected`、`report=None`、无 `report.md`，
`review.json` 保留拒绝原因。

### 6.4 崩溃恢复（两次独立进程）

`scripts/demo_workflow_crash.py`（两个独立进程）：

```bash
python scripts/demo_workflow_crash.py --phase crash
python scripts/demo_workflow_crash.py --phase resume
```

- phase=crash：在 `draft` 抛 `RuntimeError("simulated process crash at draft")` → `failed`，
  error 落库；
- phase=resume：新进程、同一 SQLite/checkpoint，`run_case` 不 `--force` → `completed`，
  attempts 仍为 1；
- trace 能看到 `node_start(draft)` 后中断，以及恢复后的 `node_start(draft)`/`resume_end`。

### 6.5 测试

| 范围 | 数量 |
| --- | --- |
| `tests/test_workflow.py` | 25 |
| 全量 | **264 passed, 2 skipped（15.30 s）** |

workflow 专项覆盖：

- store：upsert/get/list、attempts、review 落库、manifest 相对路径、重复/非法 case_id；
- compare：larger/smaller/stable/mixed、阈值边界、无 prior；
- graph/runner：单例、批量跳过、review approve/reject、节点失败恢复、批内 failed 恢复、
  质量拒答、未知病例、force 归档、非法 manifest；
- CLI：run/status/review/batch 与产物落盘。

## 7. 已知限制

1. **顺序执行**：`case batch` 是 for 循环，没有队列/并发；20 例 mock 秒级，真实模型会线性变慢。
2. **SQLite 单写者**：并发 worker 会锁；生产要换 Postgres/任务队列。
3. **`max_attempts` 不是自动熔断**：新建 attempt（首次运行或 `--force`）才增加 attempts；
   达到上限后，failed 病例的普通 `case run` 不再 resume，直接返回 failed。普通 resume
   不增加 attempts，因此不是“连续失败 3 次自动熔断”。v1 故意保留人工判断。
4. **review 只支持 approve/reject**：不支持医生直接编辑报告；拒绝原因只落 `reviews` 表，
   不会自动触发重生成。
5. **复核不重新跑 Verifier**：draft 已经过 Verifier；approve 是“人承担最终责任”，
   不是“再验一遍”。生产应加签名/版本。
6. **纵向对比只到 3×3 网格**：不是病灶分割；小病灶可能跨 ROI 边界，面积是近似值。
7. **真实模型能力**：mock 只验证状态机与产物；4-bit 2B 的鉴别诊断仍弱，真实报告质量
   不能从 mock 结果推断。
8. **无 PHI/PACS/临床验证**：合成数据，不能用于临床。
9. **无认证/授权**：`case review` 的 `reviewer` 只是字符串，不是登录身份。

## 8. 设计取舍

| 决策 | 选择 | 原因 |
| --- | --- | --- |
| 为什么用 LangGraph | M2 用，M1 保留自研 | M1 的预算/工具循环简单，自研更可控；M2 需要 checkpoint/interrupt/条件边，LangGraph 直接提供，且是 JD 信号 |
| 为什么 SQLite | 文件级、零运维 | v1 单机 20 例；checkpoint 与注册表都能落一个文件，便于复现 |
| 为什么按 attempt 开 thread | `case_id#attempt` | `--force` 重跑不能和旧 checkpoint 混 state；终态幂等靠 `cases` 表 |
| 为什么 review 只 interrupt | 不占进程 | 医生几小时后回来，进程不能一直挂着；恢复时重跑 review 节点是 LangGraph 语义 |
| 为什么 prompt 只给方向 | 避免数值误杀 | 当前 Verifier 以本次 ROI 为数值上下文，prior 绝对值会被判不可溯源 |
| 为什么不做并行 | 先证明状态/恢复 | 并行会把 SQLite 锁、trace 交错、attempt 竞态一起引入，超出 v1 |

## 9. 与 M1 的关系

- M1 `agent/` 仍是默认的单图运行时，不依赖 LangGraph；
- M2 `workflow/` 复用 M1 的 `AgentContext`、`compose_report`、Verifier、Repair、
  工具函数，不复制一套报告逻辑；
- 两者共享配置、模型工厂、RAG、trace 格式；
- M2 的 `case` 命令是独立子命令，未安装 `workflow` extra 时只有 M1/其余功能可用。

## 10. 下一步

1. 把 review 扩展成“编辑报告 + 重新 Verifier + 版本号”；
2. `max_attempts` 自动熔断 + 失败原因分类；
3. 批量并发（先 Postgres/队列，再 worker）；
4. 真实 DICOM series / 多期相，替代 3×3 网格；
5. 用真实医生做小样本复核一致性（κ），而不是只看 mock 状态。
