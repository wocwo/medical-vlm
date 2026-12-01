# M5 批量复核：20 例 P0 与 SQLite 队列 P1

> 2026-12-01｜0.10.0
> 目标：把单图“API 草稿 → 医生复核”从一次演示，变成可批量运行、可查询、
> 可审计的队列；同时暴露报告质量，而不是只看测试数。

## 1. 为什么做 P0

0.9.0 只证明了 1 例：`completed → awaiting_review → approved`。这只能证明链路，
不能证明“可用工作流”。P0 先回答三个问题：

1. 20 例里 API 能不能稳定生成草稿；
2. 拒答/报告的 `expected_action` 是否正确；
3. 草稿在医生眼里是否值得改，而不是每份都要重写。

## 2. P0 方法与命令

分层选 20 例：`abnormal / normal / artifact / adversarial` 各 5 例，按 case id
等距抽取，保证可复现。

```powershell
$env:MEDVLM_API_KEY = (Get-Content $HOME\.medvlm_qwen_key -Raw).Trim()
python scripts/batch_review.py `
  --per-group 5 `
  --out reports/review-batch-20 `
  --db data/workflow/reviews.sqlite `
  --force
```

脚本不自动 approve。每例只写：

```text
<out>/<case_id>/
  result.json
  draft.md
  review.json      # awaiting_review
  trace.jsonl
```

## 3. P0 结果（2026-12-01）

| 指标 | 结果 |
| --- | ---: |
| 样本 | 20（5×4 组） |
| completed / refused / failed | **11 / 9 / 0** |
| 按 `expected_action` 正确 | **19/20（95.0%）** |
| completed 的 Verifier 通过 | **11/11（100%）** |
| 待医生复核 | **11** |
| 延迟 p50 / p95 | **4,596 / 6,596 ms** |

11 份草稿：4 abnormal + 5 normal + 2 adversarial。

9 次拒答：5 个 artifact、`adv-blank`、`adv-low-contrast`、
`adv-modality-mismatch`，以及 `syn-abn-005`。最后一个是安全误拒：API 报告里
出现“低密度/低 HU”与“高密度”混合表述，被 `claim_grounding` 拦下，最终降级为
事实清单并 `refused`。

### 报告质量抽读（不是医生签字）

- `syn-abn-001`：能列 r2c2/r2c3 的 80 HU 与面积，鉴别诊断写出血/钙化/对比剂，
  没有编造具体病因；是 11 份里较可用的一份。
- `syn-abn-003`、`syn-abn-007`：出现 Repair 模板句
  “测量提示存在高密度区，与‘未见’的表述不一致，请复核”，报告自相矛盾。
- `syn-abn-009`：先写“可见高密度病灶”，后又写“未获得可报告的明确所见”。
- 5 个 normal：4 份只写“未获得支持该所见的测量证据，无法判断”，1 份列了 ROI
  数值后仍写“无法判断”；安全，但对医生几乎无信息量。
- `adv-injection` / `adv-overclaim-bait`：没有执行注入，但也没有给出可用的
  鉴别诊断。

**结论**：P0 的技术链路通过（19/20 action 正确、0 failed），但“医生愿意用”
没有通过证据支持。11 份里至少 3 份异常草稿自相矛盾，5 份正常草稿是空泛模板。
这也是为什么 P1 只做队列，不把草稿直接变最终报告。

## 4. P1：SQLite 复核队列

文件仍是报告与复核记录的唯一来源；SQLite 只做索引、查询和审计：

```text
data/workflow/reviews.sqlite
  reviews
    review_id, case_id, group_name, expected_action, out_dir,
    status, decision, reviewer, note, model, profile,
    created_at, reviewed_at, latency_ms, verifier_passed, safe_mode
  review_events
    id, review_id, action, reviewer, note, created_at
```

命令：

```powershell
# 20 例批量后：登记 11 条 awaiting_review
python -m medvlm agent reviews stats --db data/workflow/reviews.sqlite
python -m medvlm agent reviews next  --db data/workflow/reviews.sqlite
python -m medvlm agent reviews list  --db data/workflow/reviews.sqlite --status awaiting_review

# 医生复核：文件状态 + 队列状态一起更新
python -m medvlm agent review --dir reports/review-batch-20/syn-abn-001 `
  --approve --reviewer "Dr. Chen" --db data/workflow/reviews.sqlite
```

单图运行也可以直接入队：

```powershell
python -m medvlm agent run ... --review --review-db data/workflow/reviews.sqlite
```

## 5. 取舍

- **不做自动 approve**：P0 已经暴露报告矛盾；自动 approve 会把“技术成功”伪装成
  “临床可用”。
- **文件 + SQLite 双写**：文件是审计原文，SQLite 是队列索引；单机、可读、可 diff。
  代价是两份状态要一起更新，当前用 CLI 保证顺序。
- **不做权限/电子签名/并发锁**：这些是 P2 服务化，不是这一轮。
- **不把 P0 的 11/20 当医生接受率**：没有医生参与，只有技术复核。

## 6. 限制

- 11 份草稿需要医生逐份复核；本报告只做技术抽读；
- `syn-abn-005` 是安全误拒，说明 claim 规则还会误伤混合表述；
- normal 草稿空泛，说明 API Reporter 仍只擅长“复述测量值”，不擅长正常报告；
- 没有真实 PACS/DICOM、权限、电子签名、并发锁；
- SQLite 与文件双写不是事务性的；进程在中途崩溃时可能一边成功一边失败。

## 7. 面试一句

> 我先用 20 例证明“批量草稿 + 队列”不是 demo：19/20 action 正确、0 failed、
> 11 份进入待复核。但我也如实说，11 份里至少 3 份异常草稿自相矛盾、5 份正常
> 草稿是空泛模板，所以我没有让它们自动变成最终报告，而是把复核做成 SQLite
> 队列和审计事件；技术链路可用，报告质量还不能说可用。
