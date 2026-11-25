# M1 实现记录：有界工具循环 Agent

- 状态：已完成（M1 简化版，2026-11-25）
- 任务书：[TASK-001-agent-core.md](TASK-001-agent-core.md)
- 上游设计：[PLAN.md](PLAN.md) §3/§5/§6/§8、[ADR-0001](adr/0001-runtime-fsm-over-react.md)

## 1. 一句话结论

把 `pipeline.py` 里写死的“质量检查 → 测量 → 检索 → 生成”顺序，换成了
“**Planner 决策 → Runtime 执行一个工具 → Fact 回灌 → 再决策**”的有界循环：

```text
budget.check()
      │
      ▼
planner.decide(state) ──► refuse  ──► 结束（safe_mode）
      │
      ├──────────────► finalize ──► compose_report → verify → repair → 结束
      │
      ▼
registry.execute(tool, args) ──► ToolResult + Facts ──► state.add_facts()
      │
      └──────────────► 回到 budget.check()（最多 max_steps 次）
```

同一张图、同一个模型，换一个 Planner（或一份脚本）就能得到不同的工具序列。
这是 Agent 与固定 pipeline 的唯一硬区别；模型、工具和 Verifier 都没有换。

## 2. 代码结构

```text
src/medvlm/agent/
├── types.py      # Fact / ToolResult / Decision / StepRecord / AgentResult
├── budget.py     # 步数、工具调用数、单工具次数、墙钟时间四道闸
├── state.py      # AgentContext（只读输入）+ AgentState（可变运行状态）
├── registry.py   # 工具注册、参数校验、异常包装
├── tools.py      # 5 个只读工具
├── planner.py    # Planner 协议 + RulePlanner + ScriptedPlanner
├── report.py     # 把 Facts 拼成提示词，生成后复用 verify/repair
├── runtime.py    # 有界循环、无进展检测、预算耗尽降级
├── trace.py      # JSONL trace，每步即时 flush
└── __init__.py   # 对外导出
```

| 工具 | 作用 | Fact key | 失败/终止语义 |
| --- | --- | --- | --- |
| `imaging.quality` | 空白、噪声、伪影、低对比、环状伪影 | `quality` | 质量不通过时 `terminal=True`，直接拒答 |
| `imaging.measure` | 2/3/4 网格 ROI 的 HU 与高密度面积 | `measure` | 非法 grid 返回 `invalid_arguments` |
| `rag.search` | 混合检索 + 上下文裁剪 | `rag` | 未启用 RAG 返回 `rag_disabled`，不阻断 |
| `safety.red_flags` | 题干中的急症/危险信号 | `red_flags` | 只记录，不阻断 |
| `finalize` | 生成报告并跑 Verifier/Repair | — | 成功即结束循环 |

预算默认值（`AgentSettings`，可被 YAML / `MEDVLM_AGENT_*` 覆盖）：

| 闸门 | 默认 | 超限行为 |
| --- | --- | --- |
| `max_steps` | 12 | 抛 `BudgetExceeded("steps")`，降级出报告 |
| `max_tool_calls` | 16 | 抛 `BudgetExceeded("tool_calls")` |
| `max_per_tool` | 3 | 返回 `per_tool_limit`，计入无进展 |
| `max_wall_time_s` | 180 | 抛 `BudgetExceeded("wall_time")` |

另有“连续 2 步没有新增 Fact”强制收尾，避免 Planner 反复调用同一个工具空转。

## 3. Trace 长什么样

每次运行一个 JSONL 文件，事件依次为
`start → decision → tool_result → step_end → … → finalize → completed → end`。
下面是 `reports/traces/demo.jsonl` 的节选（mock 后端，4 步）：

```json
{"event": "start", "question": "这张头颅 CT 有没有出血征象？", "model": "mock", "planner": "ScriptedPlanner"}
{"event": "decision", "step": 0, "decision": {"action": "tool", "tool": "imaging.quality", "reason": "脚本指定调用"}}
{"event": "tool_result", "step": 0, "tool": "imaging.quality", "ok": true, "summary": "质量检查：ok（未发现明显质量问题）", "latency_ms": 13.2}
{"event": "step_end", "step": 0, "tool": "imaging.quality", "new_facts": ["quality"]}
{"event": "decision", "step": 1, "decision": {"action": "tool", "tool": "imaging.measure"}}
{"event": "tool_result", "step": 1, "summary": "测量 9 个 ROI：最高 CT 值 80.0 HU，是否存在高密度：是", "latency_ms": 2.9}
{"event": "step_end", "step": 1, "tool": "imaging.measure", "new_facts": ["measure"]}
{"event": "decision", "step": 3, "decision": {"action": "finalize", "tool": "finalize"}}
{"event": "completed", "safe_mode": false, "report_chars": 320}
{"event": "end", "status": "completed", "steps": 4, "latency_ms": 23.1}
```

trace 只写决策、工具摘要、耗时和新增 Fact key，不写图像/base64/报告全文；
报告在 `result.json` 的 `report` 字段，避免 trace 文件膨胀。

## 4. 运行方式

### 4.1 无 GPU 的 mock 演示

```bash
python -m medvlm agent run \
  --mock --no-rag \
  --image data/eval/hallucination/images/syn-abn-001.png \
  --prompt "这张头颅 CT 有没有出血征象？" \
  --planner fake \
  --script "imaging.quality,imaging.measure,safety.red_flags,finalize" \
  --out reports/demo --json
```

产物：

```text
reports/demo/
├── result.json   # 状态、报告、facts、steps、verification
├── report.md     # 最终报告
└── trace.jsonl   # 逐步决策与工具结果
```

实测：`status=completed`、4 步、23.1 ms、`safe_mode=false`。

### 4.2 真实 4-bit GPU

```powershell
$env:MEDVLM_CONFIG = "configs\serve.local-gpu.yaml"
python -m medvlm agent run \
  --no-rag \
  --image data\eval\hallucination\images\syn-abn-001.png \
  --prompt "这张头颅 CT 有没有出血征象？" \
  --planner rule \
  --out reports\agent-real
```

实测（Qwen2.5-VL-2B-Instruct，4-bit，RTX 3050 Ti Laptop 4 GB）：
RulePlanner 无 RAG 为 4 步（quality → measure → red_flags → finalize），约 2.3 s；
开 RAG 为 5 步，约 6.4 s。模型只输出短报告，复述工具事实较多；本次实测还出现
“9 个 ROI 没有出血”与“最高 80 HU”矛盾，Verifier 已通过 `check_findings` 拦下并
交给 Repair 改写——这正说明“模型只写、规则负责拦”的分层是必要的，也说明 2B 模型
的报告质量仍是当前上限。

### 4.3 换脚本 = 换轨迹（控制权在 Planner 的证据）

```bash
# 少走一步：跳过 red_flags
python -m medvlm agent run ... --planner fake \
  --script "imaging.quality,imaging.measure,finalize"

# 故意浪费：重复 quality，触发单工具上限/无进展收尾
python -m medvlm agent run ... --planner fake \
  --script "imaging.quality,imaging.quality,imaging.quality,finalize"
```

两条命令的 `trace.jsonl` 中 `decision` 序列不同，但预算与 Verifier 行为一致。

## 5. 测试与验收

```bash
# Agent 专项
python -m pytest tests/test_agent.py -q

# 全量
python -m pytest
```

实测（`D:\Anaconda\python.exe`，Python 3.11，无 GPU）：

| 项 | 结果 |
| --- | --- |
| Agent 专项 | 44 passed |
| 全量 | **234 passed, 7 skipped（约 12 s）** |
| 新增测试 | 44 条（数据契约 4、预算 5、状态 4、注册表 5、工具 8、Planner 9、运行时 9） |

覆盖的关键路径：

- 未知工具、非法参数、工具异常 → `ToolResult(ok=False)`，不拖垮循环；
- 预算四道闸各自抛对应 `code`；
- 连续重复调用 → `stalled`；
- Planner 抛异常 → `failed` + safe_mode；
- **工具异常后恢复**：`flaky → quality → measure → finalize` 仍 `completed`；
- **随机脚本属性测试**：40 组随机序列，全部在 `max_steps` 内终止；
- `agent run --out` 写出 `result.json` / `report.md` / `trace.jsonl`。

## 6. 与任务书的差异（如实记录）

M1 是“先跑通可控单 Agent”的简化版，没有为了对齐文档而写无用抽象：

| 任务书 | M1 实现 | 原因 / 后续 |
| --- | --- | --- |
| `store.py` + `CaseStore.get(ref)` | 直接把 PIL 图像放进 `AgentContext` | 单图 CLI/测试不需要内容寻址；多病例批跑时再加，避免现在多一层无收益间接 |
| 工具超时、缓存、结果截断 | 未实现 | 5 个本地工具均 <15 ms；墙钟预算只能在“步”粒度兜底。生产化需要线程/进程级 timeout |
| `hypothesis` 属性测试 | 固定 40 组随机脚本 + 循环 | 不新增依赖；覆盖“任意序列都终止”的核心断言 |
| 真 LLM Planner | `RulePlanner` / `ScriptedPlanner` / `Fake` | 先证明“控制流可换”，再接 LLM；否则调试时分不清 planner 错还是 prompt 错 |
| `tests/agent/` 目录 | `tests/test_agent.py` | 与现有 tests 平铺风格一致；后续拆分时再迁移 |

## 7. 已知限制

- 报告质量受 2B 模型能力限制（报告上限已从 128 放宽到 256 token）：容易复述工具事实、鉴别诊断偏弱。
- RulePlanner 的顺序仍是人工写的；它证明“可换”，不等于“会自己规划”。
- 语义对抗（侧别、矛盾病史、注入）仍未覆盖，需结构化上下文或 claim 级 judge；
  详见 `docs/eval/phase0-repair.md` 的“已知局限”。
- 只有单图、单轮；没有多图对比、既往影像、写操作型工具。
- trace 含题干文本，演示前应确认不含 PHI；当前只用于合成/脱敏数据。

## 8. 下一步

- TASK-002：接真 LLM Planner，用同一套工具与预算做“规则 vs LLM”的配对评测；
- 给 `imaging.measure` 加 ROI 坐标/侧别，补侧别一致性检查；
- 把 `finalize` 的报告生成改为“先结构化 JSON，再渲染 Markdown”，降低 2B 模型的格式负担。
