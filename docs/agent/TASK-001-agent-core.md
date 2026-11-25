# TASK-001 · 有界工具循环 Agent（M1 + M2 切片）

- 状态：已完成（M1 简化版，2026-11-25；差异见 [M1-IMPLEMENTATION.md](M1-IMPLEMENTATION.md) §6）
- 上游文档：[PLAN.md](PLAN.md) §3/§5/§6/§8、[ADR-0001](adr/0001-runtime-fsm-over-react.md)
- 预估：4-5 个工作日，5 个 PR，新增约 1200 行实现 + 700 行测试
- 前置依赖：无新增第三方依赖（pydantic v2 已在 `pyproject.toml:28`）

---

## 0. 一句话目标

把 `src/medvlm/pipeline.py:132-166` 里**由代码写死的调用顺序**，换成
「Planner 输出结构化决策 → Runtime 执行一个工具 → 结果转成 Fact 回灌 → Planner 再决策」的有界循环；
模型自行决定**调什么、调几次、什么时候停**。既有的 `verify_report` / `repair_report` / `safe_mode`
（`src/medvlm/verify.py`、`src/medvlm/repair.py`）原样复用，不重写。

## 1. 完成定义（DoD）

以下 6 条全部满足才算完成，缺一条都不算：

1. 新增包 `src/medvlm/agent/`，`python -m medvlm agent run ...` 能跑通并输出轨迹 + `result.json`；
2. **控制流可证伪**：同一张图、换两份不同的 Planner 脚本，得到两条**不同长度、不同工具序列**的轨迹
   （证明顺序来自决策，不是代码）；
3. 3 条黄金轨迹全绿：正常完成 / 工具超时后恢复 / 预算耗尽降级；
4. 属性测试覆盖「任意随机决策序列都在 `max_steps` 内终止」，不允许死循环；
5. `VERIFY` 仍能阻断报告并走 `safe_mode`（复用现有规则，不允许为了跑通而放宽检查）；
6. 现有 171 个测试保持全绿；新增测试 ≥ 35 个，`pytest -q` 总时长增加 < 20s（全部离线、无模型）。

## 2. 范围

| 做 | 不做（写明是后续任务，防止范围膨胀） |
| --- | --- |
| 工具契约 + Registry（schema/超时/重试/缓存/审计） | 真实 LLM 规划（TASK-002；本任务只留 `LLMPlanner` 接口与 stub） |
| FSM 运行时 + 预算 + 无进展检测 | HTTP `/cases`、SSE、HITL 审批（M5） |
| CaseState / Fact（最小事实模型） | DICOM series、多帧、PACS 写回 |
| FakePlanner / RulePlanner + 黄金轨迹 | Postgres/Redis、队列、K8s |
| trace JSONL + CLI | 前端 UI、多 Agent 协作 |
| 与 verify/repair/safe_mode 接线 | 新增 embedding/模型依赖 |

**关键判断**：本任务要证明的是「控制流归 Planner」，不是「模型规划得好」。
规划质量是风险登记册第 1 条（本地 2B 规划能力不足），必须在控制流可测之后再单独评，
否则一旦效果差，无法区分是运行时 bug 还是模型能力问题。

## 3. 目录与文件

```
src/medvlm/agent/
├── __init__.py
├── types.py        # ToolSpec / ToolResult / ToolError / Phase / StepDecision / Fact / CaseState
├── store.py        # CaseStore：image_ref -> PIL.Image（进程内 + 内容哈希）
├── registry.py     # ToolRegistry：注册、校验、执行、缓存、超时、审计
├── tools/
│   ├── __init__.py
│   ├── imaging.py  # 包装现有 measure_grid / assess_quality
│   ├── rag.py      # 包装 RagEngine.retrieve
│   └── safety.py   # 包装 detect_risk_flags
├── budget.py       # Budget + 无进展检测
├── state.py        # CaseState 更新、facts_from_result
├── planner.py      # Planner 协议 / FakePlanner / RulePlanner / LLMPlanner(stub)
├── runtime.py      # AgentRuntime（FSM 主循环）
├── report.py       # REPORT 阶段：拼 prompt -> 生成 -> verify -> repair -> safe_mode
├── trace.py        # JSONL 落盘
└── cli.py          # agent run 子命令

tests/agent/
├── unit/           # registry / budget / state / planner / trace
├── contract/       # 5 个工具 × 合法/非法参数
├── trajectory/     # 3 条黄金轨迹 + 无进展 + 非法 JSON
├── property/       # 终止性
└── fixtures/       # happy.json / timeout.json / wasteful.json（Planner 脚本）
```

`src/medvlm/cli.py` 只加一个 `agent` 子命令转发到 `medvlm.agent.cli`，不改现有 8 个子命令。

## 4. 设计

### 4.1 为什么需要 CaseStore

PLAN 用 `study_id` 指向本地存储；当前仓库没有 study 层，工具却必须拿到像素。
最小实现：`CaseStore.put(image) -> image_ref`（`sha256(png_bytes)[:12]`），
`CaseStore.get(ref) -> PIL.Image`，进程内 dict + 可选落盘。
**好处**：工具参数可 JSON 序列化、可进 trace、可缓存；测试里不需要真实文件系统。

### 4.2 ToolSpec 与 Registry

```python
@dataclass(frozen=True)
class ToolSpec:
    name: str                    # "imaging.measure"
    version: str                 # "1.0.0"，进缓存键与 trace
    description: str             # 给 Planner 的一句话
    args_model: type[BaseModel]
    result_model: type[BaseModel]
    timeout_s: float = 10.0
    idempotent: bool = True
    scopes: frozenset[str] = frozenset()   # v1 只有读权限，占位
    cache_ttl_s: int | None = None
    max_result_bytes: int = 16_384
```

```python
class ToolRegistry:
    def register(self, spec: ToolSpec, fn: Callable[..., BaseModel]) -> None
    def names(self) -> list[str]
    def spec(self, name: str) -> ToolSpec          # 不存在 -> KeyError
    def call(self, name: str, args: dict, *,
             ctx: ToolContext | None = None) -> ToolResult
```

`call()` 的固定顺序（每一步都要有单测）：
1. 查 spec → 无则 `TOOL_NOT_FOUND`；
2. `args_model.model_validate(args)` → 失败 `TOOL_BAD_ARGS`，`hint` 带首个错误字段路径；
3. 缓存键 `sha256(name + version + canonical_json(args))` 命中且未过期 → 直接返回 `cache_hit=True`；
4. `ThreadPoolExecutor` + `future.result(timeout)` 执行 → 超时 `TOOL_TIMEOUT`（可重试标记）；
5. 结果 `model_validate` → 失败 `TOOL_INTERNAL`；超 `max_result_bytes` 截断并置 `truncated=True`；
6. 写审计记录（只记 `args_hash`，不记参数原文，避免影像路径/PHI 进日志）；
7. 返回 `ToolResult`，**任何异常都不向上抛**——错误是 Observation，不是崩溃。

`ToolResult` 字段固定为：`ok / call_id / tool / version / data / error / elapsed_ms / cache_hit / truncated`，
序列化形状对齐 PLAN §6.3，便于以后直接对接前端。

### 4.3 v1 工具契约（5 个，全部只读）

| 工具 | 参数（Pydantic） | 返回 data | 复用现有实现 |
| --- | --- | --- | --- |
| `imaging.quality` | `image_ref: str` | `{ok, action, reasons, metrics}` | `assess_quality` (`tools/imaging.py:98`) |
| `imaging.measure` | `image_ref: str, grid=3 (1..5), mask_ratio=0.38 (0.1..0.6)` | `{facts: RoiStat[], grounded: {high_density, max_hu}}` | `measure_grid` + `grounded_findings` (`tools/imaging.py:56,127`) |
| `rag.search` | `query: str (1..200), top_k=3 (1..5)` | `{hits: [{id,title,source,score,excerpt}], count}` | `RagEngine.retrieve` + `select_context` (`rag/engine.py:109,137`) |
| `safety.red_flags` | `text: str` | `{flags: str[], terms: str[]}` | `detect_risk_flags` (`safety.py`) |
| `finalize` | `reason: Literal["evidence_sufficient","budget_exhausted","no_progress","refused"], summary: str\|None` | `{accepted: true}` | 新写，**唯一能结束循环的动作** |

约束：
- `finalize` 不参与预算计数，但连续两次 `finalize` 视为非法（防"卡在结束"）；
- `imaging.measure` 与 `imaging.quality` 的 `cache_ttl_s=None`（同进程内同一 image_ref 天然只算一次），
  `rag.search` 缓存 300s；
- 工具实现**不允许** import `medvlm.pipeline`，避免循环依赖；只允许调 `tools/imaging.py`、`rag/engine.py`、`safety.py`。

### 4.4 状态机（对 PLAN §5.1 的一处修正）

```
INTAKE ──► PLAN ──► ACT ──┬─► PLAN        （工具结果回灌，继续）
   │         │            └─► REPORT      （finalize）
   │         └─► REFUSE                  （in-scope 校验失败）
   ▼
 ESCALATE ◄── REPORT(safe_mode 且 critical) 
   ▲             │
   └─────────────┴─► VERIFY ──► REPORT(safe_mode) ──► DONE
```

**为什么 `VERIFY` 在 `REPORT` 之后**：校验对象是报告文本，文本在 REPORT 阶段才由模型生成。
PLAN.md §5.1 的图把 VERIFY 画在 REPORT 前，会导致"校验空文本"。
本任务按 `REPORT(draft) → VERIFY → repair → VERIFY → REPORT(safe_mode)` 实现，
并在 PR5 同步修正 PLAN.md 的图与 §5.1 文字（一句注释即可，不动其他章节）。

`PhaseResult` 统一形状：`{phase, ok, output, error, next_phase_hint}`，便于单测断言每个阶段的产物。

`INTAKE` 不交给 Planner：图像质量闸门必须在第一次模型调用之前（省时 + 安全），
这是**有意的固定前置**，写进 ADR 的补充说明，面试时作为"哪里不该让模型决定"的例子。

### 4.5 预算与终止

```python
@dataclass
class Budget:
    max_steps: int = 12          # 配置 agent.max_steps
    max_tool_calls: int = 16
    max_per_tool: int = 3
    max_wall_time_s: float = 180.0
    steps: int = 0
    tool_calls: int = 0
    per_tool: dict[str, int] = field(default_factory=dict)
    exhausted: str | None = None   # 触发原因，进报告"未完成项"
```

- 任一项超限 → `Budget.exhausted` 置位，跳过 PLAN，直接 `REPORT(safe_mode=True)`；
- **无进展检测**：连续 2 步既没有新增 Fact key、也没有新的 `rag` 文档 id → 置 `no_progress`，强制 REPORT；
- 相同 `(tool, canonical_args)` 第 3 次 → 拒绝执行，返回 `TOOL_DENIED` 并计入无进展。

### 4.6 Planner 协议

```python
class Action(BaseModel):
    tool: str
    args: dict[str, Any] = {}

class StepDecision(BaseModel):
    reasoning: str = Field(min_length=1, max_length=600)
    action: Action
    expected: str = ""
    confidence: float = Field(0.0, ge=0.0, le=1.0)

class Planner(Protocol):
    def decide(self, state: CaseState) -> StepDecision: ...
```

- 校验：`tool` 必须 ∈ `registry.names()`；`args` 交给该工具的 `args_model` 预校验（不执行）；
- 失败一次 → 记 `invalid_step`，把错误原文与允许的工具清单回给 Planner 重试；
- 连续 2 次失败 → 切 `RulePlanner`（按 `grounded.high_density` 给固定 4 步），再失败 → `REPORT(safe_mode)`；
- `FakePlanner(script=[...])`：按脚本出决策，脚本耗尽 → `finalize(reason="evidence_sufficient")`；
- `LLMPlanner`：本任务只留类与 `NotImplementedError` + 配置项 `agent.planner=llm`，
  接线放 TASK-002（真模型、JSON 修复、成本统计）。

### 4.7 CaseState / Fact（最小事实模型）

```python
class Fact(BaseModel):
    key: str                      # "roi.r2c2.p95_hu" / "kb.brain-ich" / "quality.ok"
    value: Any
    unit: str | None = None
    source: Literal["tool", "context", "kb"]
    call_id: str | None = None    # source=tool 时必填
    confidence: float = 0.0

class CaseState(BaseModel):
    case_id: str
    image_ref: str
    question: str
    phase: Phase
    facts: dict[str, Fact]
    tool_results: dict[str, dict]     # call_id -> data（原始结构化结果，供报告引用）
    open_questions: list[str]
    budget: Budget
    steps: int
    trace_id: str
```

`facts_from_result(result: ToolResult) -> list[Fact]` 是纯函数，按工具名分派：
`imaging.measure` → 每个 ROI 的 `mean_hu/p95_hu/max_hu/high_area_mm2` + `high_density`；
`rag.search` → 每个命中 `kb.<doc_id>`（value=title，confidence=score）；
`imaging.quality` → `quality.ok`；`safety.red_flags` → `red_flag.<term>`。

**报告只能引用 facts 与 tool_results**（PLAN D6）。这条不靠自觉，靠 REPORT 阶段只接收这两样东西来保证。

### 4.8 与既有 verify / repair 的接线（最容易做错的地方）

`report.py` 严格复刻 `pipeline.diagnose()` 的第 3-5 步，但输入来自 CaseState：

```python
prompt = rag.build_prompt(question, used_hits, context) if used_hits else question
if facts: prompt = f"{prompt}\n\n{build_grounding_block(facts)}"
raw = model.generate(image, prompt, ...)
text = normalize_output(raw)
verification = verify_report(text, facts=facts, retrieved_count=len(used_hits),
                             prompt=question, settings=settings)
if not verification.passed and settings.safety.repair_enabled:
    outcome = repair_report(text, facts=facts, settings=settings)
    if outcome.changed:
        candidate = verify_report(outcome.text, ...)
        if candidate.passed: text, verification = outcome.text, candidate
if not verification.passed:
    text = build_safe_report(facts, failed_checks); safe_mode = True
```

**禁止**：为了让黄金轨迹通过而改 `verify.py` 的阈值、跳过 `citation_grounding`、或把 `facts` 传空。
如果轨迹跑不通，先查 `facts` 与 `build_grounding_block` 是否一致——这是本任务最可能出现的一类 bug。

### 4.9 Trace

每步一行 JSONL，写 `runs/<case_id>/trace.jsonl`（加入 `.gitignore`）：

```json
{"trace_id":"tr_9c2","case_id":"case_001","step":2,"phase":"ACT",
 "tool":"imaging.measure","args_hash":"ab12cd","ok":true,"elapsed_ms":12.3,
 "error":null,"facts_added":["roi.r2c2.p95_hu"],"budget":{"steps":2,"tool_calls":1}}
```

禁止写入：图像字节、base64、原始报告全文、患者字段。只写 hash、枚举、数值。
`result.json` 额外含 `report / verification / repairs / safe_mode / steps / tool_calls / trace_path`。

## 5. 实施顺序（5 个 PR，每个都可独立合并）

| PR | 内容 | 验收 | 估时 |
| --- | --- | --- | --- |
| P1 | `types.py` + `store.py` + `registry.py` + `unit/` 测试 | Registry 6 条单测绿；坏参数/超时/缓存/截断各有断言 | 1d |
| P2 | `tools/` 4 个包装（quality/measure/rag/red_flags）+ `contract/` | 每个工具 2 条契约测试（合法 + 非法）；与 `pipeline` 同输入同输出 | 0.5d |
| P3 | `budget.py` + `state.py` + `runtime.py` + `trace.py` + FSM 单测 | 无模型也能跑完「measure→finalize→REPORT」空壳；预算各分支有测试 | 1.5d |
| P4 | `planner.py`（Fake/Rule）+ 3 条黄金轨迹 + 属性测试 | 3 条轨迹全绿；hypothesis 200 例全部 ≤ max_steps 终止 | 1d |
| P5 | `report.py` 接线 + `cli.py` + 文档（README 路线图、PLAN §5.1 修正、本文件状态改「已完成」） | `medvlm agent run` 端到端；`pytest -q` 全绿；两次运行 `result.json` 除 id/时间外一致 | 1d |

顺序不可颠倒：P1/P2 是契约，P3 是骨架，P4 才引入"决策"，P5 才接模型。
先接模型会导致调试时分不清是 planner 错、工具错还是 prompt 错。

## 6. 测试清单（新增 ≥ 35）

**unit（14）**
- registry：未注册工具 / 参数非法 / 结果非法 / 超时 / 缓存命中第二次 / 超长结果截断
- budget：步数超限 / 工具调用超限 / 单工具超限 / 墙钟超限 / 无进展 2 步 / 重复 (tool,args) 第 3 次
- state：measure 产 Fact 数 = ROI×4+1 / rag 产 Fact 带 score / call_id 必填校验
- trace：一行一 JSON、字段齐全、不含 base64

**contract（10）**
- 5 个工具各 2 条：合法参数返回预期字段；非法/缺参数返回 `TOOL_BAD_ARGS` 且不抛异常

**trajectory（6）**
- happy：measure → rag.search → finalize → REPORT 通过校验
- timeout：measure 超时 → Observation 带 `TOOL_TIMEOUT` → planner 改走 rag → 完成
- budget：`max_steps=2` → `REPORT(safe_mode)`，正文含"未完成项"
- invalid-json：连续 2 次非法决策 → RulePlanner 接管 → 完成
- no-progress：重复 measure 3 次 → 拒绝 + 强制 REPORT
- verify-block：构造无依据数值 → 修复失败 → safe_mode，`verification.passed=False`

**property（2）**
- hypothesis：随机合法决策序列（长度 0..30）→ 必在 `max_steps` 内终止且产出 `result.json`
- hypothesis：任意 `args` 随机字典 → `registry.call` 永不抛异常

**integration（3）**
- CLI 端到端（mock 后端，无 GPU）
- 两次运行确定性
- `safe_mode` 时 `repairs` 与 `verification` 字段形状不变（不破坏现有响应契约）

## 7. 验收命令

```bash
python -m pytest tests/agent -q                     # 全绿
python -m pytest -q                                  # 171 + 新增，全绿

python -m medvlm agent run --mock \
  --image data/samples/synthetic_ct.jpg \
  --question "这张头颅 CT 有没有出血征象？" \
  --planner fake --script tests/agent/fixtures/happy.json \
  --out runs/demo

# 控制权在 Planner 的证据：换脚本 -> 换序列
python -m medvlm agent run --mock ... --script tests/agent/fixtures/wasteful.json
```

`result.json` 必须包含：`steps`、`tool_calls`（按工具分组的次数）、`trace_path`、
`verification.checks`、`safe_mode`。两条脚本的 `tool_calls` 序列不同即为通过。

## 8. 风险与取舍

| 风险 | 处理 |
| --- | --- |
| 黄金轨迹迟迟不过，容易去改 verifier 阈值 | 明文禁止（§4.8）；先查 facts 与 grounding 块一致性 |
| FakePlanner 让"Agent"看起来像脚本回放 | DoD 第 2 条用两条不同脚本证伪；真模型规划单列 TASK-002 并单独报"规划失败率" |
| `report.py` 复制 pipeline 逻辑导致两处漂移 | 只允许调用现有函数，不复制；后续 TASK-003 再把 pipeline 改为调用 runtime |
| 工具包装引入 import 环 | 工具只依赖 `tools/imaging.py`、`rag/engine.py`、`safety.py`，禁止 import `pipeline` |
| 时间超支 | P1-P4 不碰模型，全部 CPU 秒级；P5 用 mock 后端，无 GPU 也能验收 |

## 9. 面试口径（完成后应能三句话讲清）

1. 「控制流从代码搬到了 Planner：同一张图换个脚本就是另一条工具序列，这是 Agent 与 pipeline 的唯一硬区别」；
2. 「循环有界：步数/调用数/单工具/墙钟/无进展五道闸，属性测试保证任意决策都终止」；
3. 「数值仍由工具产生，报告只引用 Fact，校验不过就走 safe_mode——自主性加在流程上，没加在事实上」。
