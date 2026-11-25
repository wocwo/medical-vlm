# M2 方案：纵向病例长程工作流

> 状态：v1 已实现（0.5.0，2026-11-25）。实现细节、实测与限制见
> [M2-IMPLEMENTATION.md](M2-IMPLEMENTATION.md)。  
> 目标：把 M1 的“单图、单次、无状态”分析，扩展成“同一患者、两次检查、
> 可恢复、可人工复核”的长程工作流。  
> 原则：只做一条纵向切片，不扩成平台；先证明状态、恢复、复核三个痛点，再谈规模化。

---

## 1. 为什么是纵向病例

产业系统真正难的不是“多几个工具”，而是：

1. **durable execution**：进程在第 3 个节点崩了，前面算出的质量/测量结果会不会丢？
2. **HITL**：报告需要医生审核，医生 2 小时后才回来，进程能退出吗？
3. **控制流**：无既往、既往质量不合格、医生拒绝，是否要写三套 if/else？
4. **跨会话记忆**：下一次分析怎么拿到上一次的病灶大小/HU，而不是让模型编？

“同一患者的本次 + 既往两次检查”同时命中四个问题，而且不是人为把步数调大。
它还补上了阶段 0 的一个真实缺陷：`adv-missing-prior` 能编造“与上次相比增大”，
根因就是系统没有结构化的既往上下文。

## 2. 范围

### 做

- 10 个合成患者 × 每人 2 次检查，共 20 个 case；
- 本次 + 既往的 3×3 ROI 测量与面积/HU 对比；
- SQLite：病例注册表 + LangGraph checkpoint；
- `--resume`：进程中断后从最后一个节点继续；
- `interrupt`：报告进入人工复核，approve/reject 后恢复；
- 批量顺序执行，跳过已完成、停在待复核；
- 每例产物：`result.json` / `report.md` / `draft.md` / `review.json` / `trace.jsonl`；
- 测试覆盖恢复、幂等、复核、无既往、质量不合格。

### 不做（明确非目标）

- 不做 Web UI、多用户、权限系统；
- 不做 Postgres/Redis/Celery/Temporal；
- 不做并行/分布式执行；
- 不做多 Agent 协作；
- 不做真实 PHI、DICOM series、PACS 对接；
- 不做 claim 级 judge、SFT/RL；
- 不重写 M1 的工具、Verifier、Repair；只复用。

## 3. 结构

```text
src/medvlm/workflow/
  __init__.py      # CaseRunner / CaseState / CaseStatus
  state.py         # CaseState / CaseStatus / initial_state / state_result
  store.py         # manifest、SQLite cases/reviews、幂等查询
  compare.py       # 3×3 ROI 面积/HU 差值、overall 方向
  nodes.py         # load/quality/measure/compare/retrieve/draft/review/finalize
  graph.py         # StateGraph、条件边、checkpointer
  runner.py        # run_case / resume_case / run_batch / review_case / status
  artifacts.py     # 每例产物落盘、force 归档
```

CLI：

```bash
medvlm case run    --case-id long-progress-01 [--review]
medvlm case batch  --manifest data/eval/longitudinal/manifest.json [--resume] [--max-cases 20]
medvlm case review --case-id long-progress-01 --approve --reviewer dr-demo
medvlm case status --case-id long-progress-01
```

## 4. 图与状态

```text
START → load_case → quality ──(本次不合格)──────────────→ finalize
                       ↓
                    measure → compare → retrieve → draft
                                                     ├─(safe)──────────→ finalize
                                                     ├─(review)─→ review ├─(approve)→ finalize
                                                     │                   └─(reject)─→ END
                                                     └─(no review)─────→ finalize
```

`CaseState` 只放可序列化字段：输入路径、quality/measure/comparison/rag、
report/verification/safe_mode、review、status、attempts、error。图片不塞 base64，
否则 checkpoint 会膨胀。

关键路由：

- 本次质量不合格 → 生成 safe report，`refused`，不再调用模型；
- 有可用既往 → 测 prior 并 compare；没有 → `comparison.available=false`；
- draft 已 safe → 跳过 review，直接 finalize；
- draft 成功且 `review_required` → review interrupt；
- review 拒绝 → `rejected`、`report=None`、不生成最终报告。

## 5. 持久化与恢复

- `thread_id = f"{case_id}#{attempts}"`，每个 attempt 独立线程；
- `cases` 表存输入 + 状态 + 结果摘要；`reviews` 表存每次复核审计；
- `run_case` 对 `running/failed` 先 `resume_case`，对终态直接返回；
- `--force` 才新建 attempt，旧产物归档到 `history/<timestamp>/`；
- `resume_case` 只有 `snapshot.next` 包含 `"review"` 时才要求 decision；
  其余节点直接 `graph.invoke(None, config)` 续跑。

实测语义：draft 节点抛 `RuntimeError` 后状态为 `failed`，新进程 `case run`
从 checkpoint 恢复为 `completed`，`attempts` 仍为 1。

## 6. 人工复核

- 首次 `invoke` 返回 `{"__interrupt__": [...]}`，`next == ("review",)`；
- 进程可退出；`case review --approve/--reject` 用 `Command(resume=decision)` 恢复；
- LangGraph 会重新执行 review 节点，`interrupt()` 返回 resume 值；
- approve → finalize → completed；reject → rejected，不写 `report.md`；
- 复核 payload 含 `case_id`、`report`、`verification`、`comparison`、`draft_path`。

## 7. 验收标准与结果

| 验收项 | 结果 |
| --- | --- |
| 20 例批量跑通 | 20/20 completed、0 failed、0 refused |
| 方向与 truth 一致 | 20/20（larger=10, smaller=6, stable=4） |
| 重复执行幂等 | `skipped=20` |
| 第 10 例 kill 后 resume | draft 崩溃后恢复 completed，attempts=1 |
| review 暂停后进程退出、approve 恢复 | `long-progress-01` completed |
| reject 终态 | `rejected`、无 report.md |
| 测试 | 264 passed, 2 skipped；workflow 25 条 |

## 8. 风险与后续

- **v1 顺序执行**：没有队列/并发；20 例 mock 秒级，真实模型线性变慢；
- **SQLite 单写者**：并发 worker 会锁；生产换 Postgres/队列；
- **`max_attempts` 只限制 `--force` 新 attempt**：普通 resume 不增加 attempts，不是自动熔断；
- **review 不支持编辑报告**：只 approve/reject；拒绝原因落表但不自动重生成；
- **对比只到 3×3 网格**：不是病灶分割，小病灶可能跨 ROI；
- **真实模型能力有限**：mock 只验证状态机，不能推断真实报告质量；
- **无 PHI/PACS/临床验证**：合成数据，不能用于临床。

后续顺序：review 编辑/重验 → max_attempts 熔断 → 批量并发/队列 → 真实 DICOM
series → 医生小样本复核一致性（κ）。
