# 可恢复 Agent 会话（0.16.0；0.17.0 加 Action/Observation 协议）

这一层把 M1 的同步 `AgentRuntime.run()` 拆成两件事：

- `AgentRuntime` 只负责“执行一个决策”：Planner 决定下一步，工具返回事实；
- `AgentController` 负责会话生命周期：开始、逐步执行、人工确认、暂停/恢复、结束。

它不是 OpenHands 的移植。OpenHands 用事件流驱动 shell/browser 工具；这里的工具仍是只读的医学影像/检索工具，但动作、观察和状态变化会被写成可重放的事件，而不是只留一份旁路 trace。

## 目录结构

一次会话写入 `EventStore` 根目录下的独立子目录：

```text
data/workflow/agent_sessions/
└── sess-<12 hex>/
    ├── image.png          # 原始输入影像；本地处理，不落第三方
    ├── events/
    │   ├── 1.json         # session_started
    │   ├── 2.json         # action
    │   ├── 3.json         # observation（cause=2）
    │   ├── ...            # state_changed / user_decision / finished
    │   └── N.json
    ├── state.json         # 控制器快照：facts/steps/pending_decision/...
    └── trace.jsonl        # 兼容旧 trace；事件流是主记录
```

每个事件是以下结构：

```json
{
  "id": 3,
  "session_id": "sess-...",
  "type": "observation",
  "source": "runtime",
  "timestamp": "2026-...",
  "cause": 2,
  "payload": {
    "tool": "imaging.measure",
    "ok": true,
    "summary": "...",
    "facts": ["measure"],
    "data_keys": ["rois"]
  }
}
```

`payload` 只放摘要、事实 key 和可审计字段；大图、完整报告在会话目录里，避免事件文件膨胀。患者数据不应提交到公开仓库；`data/workflow/` 在 `.gitignore` 中。

## 生命周期

```text
prepare ──> step ──> ... ──> finalize
              │                  │
              │                  ├─ confirmation_mode: awaiting_confirmation
              │                  │       ├─ confirm() -> finish
              │                  │       └─ reject()  -> rejected
              └─ budget/error ───> error
```

- `ControllerState`：`running` / `awaiting_confirmation` / `paused` / `finished` / `error` / `rejected`。
- `confirmation_mode=True` 时，`finalize` 决策不会直接执行；controller 把它写进 `pending_decision`，等人工确认。
- `EventStore` 用临时文件 + `os.replace` 原子写事件；session id 只允许字母、数字、`_.-`，拒绝路径分隔符。
- `AgentController.restore(runtime, store, session_id)` 从 `state.json` 恢复 facts/steps/待确认决策；输入影像从 `image.png` 恢复。

## Action / Observation 协议

事件里的 `payload` 原本是无类型 dict：UI 和评测想知道"这一步做了什么、结果如何"，
得再读一遍 controller 的逻辑。0.17.0 把这一层收进 `src/medvlm/agent/actions.py`：

```python
from medvlm.agent import Action, Observation, build_trajectory

action = Action.from_payload(event.payload)        # tool / finalize / refuse
step = trajectory.steps[0]
step.action.tool                                    # "imaging.quality"
step.observation.ok, step.observation.latency_ms    # True, 12.9
step.observation.facts                              # ("quality",)
```

- `Action(type, tool, arguments, reason, phase)` 由 `Decision` 转换；`to_dict()` 与历史
  payload 同形，所以旧会话目录、旧测试不用迁移。
- `Observation(cause, tool, ok, summary, error, latency_ms, facts, data_keys)` 由
  `ToolResult` 转换；`cause` 记录"这是对哪个 action 的观察"，和事件里的 `cause` 一致。
- `build_trajectory(events)` 把事件列表还原成逐步的 action/observation 配对，并报告
  一致性问题：`orphan_observation:<id>`（观察找不到动作）、
  `duplicate_observation:<id>`（同一个动作出现两次观察）、
  `action_without_observation:<id>`（动作没有结果，被 reject 的除外）。
- `load_trajectory(store, session_id)` 直接从会话目录读。
- 只读、纯函数：不重新执行工具、不依赖 PIL/模型，测试和 Web 可共用。

```bash
# 列出所有会话（state / status / 步数 / 事件数 / 轨迹是否一致）
python -m medvlm agent sessions --events data/workflow/agent_sessions

# 重建并检查一次会话：逐步打印 action -> observation
python -m medvlm agent replay \
  --session sess-58bb96c3da8f \
  --events data/workflow/agent_sessions
```

`agent replay` 在轨迹不一致时返回 1（`--json` 输出完整结构），可以直接接进 CI。

## Web：`/clinic/agent`

`/clinic` 工作台里的“Agent 会话（可重放）”卡片走同一套 controller 与事件流，
不再有第二条执行路径：

```text
POST /clinic/agent                 # multipart: file, question, planner=rule, auto_confirm=true
  -> {session_id, status, answer, safety, citations, facts, verification,
      contract_version, model, latency_ms, safe_mode, error, trajectory}

GET  /clinic/agent/sessions        # 最近会话列表（state/status/steps/events/ok）
GET  /clinic/agent/sessions/{id}   # 单会话完整轨迹（含 problems）
```

- 会话目录与 CLI 一致：`data/workflow/agent_sessions/sess-*`；
- `auto_confirm=false` 时 `finalize` 前停住，但 HTTP 请求里没有人工交互，所以
  该模式只用于“先跑到待确认再取回”的调试场景；
- 请求体里的问题先过 `SafetyGate.check_input`，拦截时返回 400，不建会话；
- 返回的 `trajectory` 就是 `build_trajectory()` 的结果，前端不需要再解析事件。

## 实时推送：SSE

阻塞版要等整轮跑完才返回；想让页面“边跑边看”，用两个端点：

```text
POST /clinic/agent/stream                        # 同样的 multipart，立刻返回
  -> {session_id, status: "running", stream: "/clinic/agent/sessions/{id}/stream"}

GET  /clinic/agent/sessions/{id}/stream          # text/event-stream
```

事件帧就是事件文件本身，一帧三行：

```text
id: 3
event: observation
data: {"id": 3, "type": "observation", "cause": 2, "payload": {"tool": "imaging.quality", ...}}
```

- 流里发的是**已落盘**的事件：后台线程照常写 `events/{id}.json`，端点只是
  “读到哪推到哪”，所以断线后带 `Last-Event-ID: 3`（或 `?after=3`）能续传；
- 结束帧是 `event: end` / `data: {}`；会话出错时先发 `event: error`，
  再发 `end`，错误不会变成 500；
- 空闲超过 10 秒发一次注释帧 `: ping`，防止代理掐连接；整条流最多挂 300 秒；
- 浏览器侧用 `new EventSource(stream)`，监听 `action`/`observation`/`finished`/`end`
  即可；`/clinic` 卡片的“实时运行（SSE）”按钮就是这么写的。

Python 侧等价于：

```python
import httpx

with httpx.stream("GET", url) as response:
    for line in response.iter_lines():
        if line.startswith("event: "):
            print(line)
```






## 黄金轨迹

`tests/test_agent_golden.py` 是 M1 的合同测试：把四条已知轨迹写成断言，而不是只测“能跑完”。

| 用例 | 期望轨迹 |
| --- | --- |
| 规则链 | `imaging.quality → imaging.measure → safety.red_flags → finalize` |
| 一个工具失败 | `flaky(false) → quality → measure → finalize`，仍 `completed` |
| 空图 | `imaging.quality` 之后直接 `refused`，没有模型调用 |
| 委托 | 父 `delegate → finalize`；子 `measure → finalize`，`parent_session` 指回父会话 |

改断言前先解释“为什么轨迹应该变”——这比覆盖率更能防止 Agent 悄悄退化成直线流水线。

## 单一轨迹

事件会话里**不写** `trace.jsonl`：`sessions/{id}/events/*.json` 是唯一事实来源，`trace.jsonl`
只在 CLI 不带 `--events` 的单跑模式出现。原因很直接——两份日志一旦并行写，就会在
“tool_result 有、observation 没有”这种边界上互相打架，回放时不知道该信哪一份。

`AgentResult.trace_path` 在事件模式下为 `None`；需要指向性信息时用会话目录 + `agent replay`。

## 卡住检测

`AgentState.stall` 只是最粗的一条。`_stuck_reasons()` 在每步结束时看最近两步的
`StepRecord`，命中任一即强制 `finalize`（`status="stalled"`，报告仍走安全模式）：

| 信号 | 判据 | 典型场景 |
| --- | --- | --- |
| 无新事实 | `stall >= 2` | 工具一直返回同一份事实 |
| 原地重复 | 最近两步决策签名相同且都没新事实 | Planner 反复要同一个工具 |
| 连续失败 | 同一工具最近两步都 `ok=false` | 外部服务挂了，Planner 还在重试 |

trace 里写 `{"event": "stalled", "reasons": [...]}`，报告开头仍然是事实清单——被强制收尾不等于
有证据下结论。

## 工具超时

工具在 `ToolRegistry.execute()` 里同步执行，Runtime 传 `timeout_s=settings.agent.tool_timeout_s`
（默认 20s）。到期返回：

```json
{"tool": "imaging.measure", "ok": false, "error": "tool_timeout",
 "summary": "工具 imaging.measure 超时（20.0s），已放弃等待"}
```

实现用线程池 + `concurrent.futures.wait`（不是靠 `TimeoutError` 类型判断——工具自己也可能抛
`TimeoutError`）。**同步工具无法强杀**：超时只是让会话不再等待，后台线程会自己跑完；真正的兜底
仍是 180s 总墙钟。`finalize` 不套这个上限，因为那一步就是模型生成，慢是正常的。

## 复核拒绝的回灌

`AgentController.reject()` 不再把会话直接判死，而是把“人工否决”写成两条事件：

```text
USER_DECISION  {decision: reject, reason, tool}
OBSERVATION    {tool: reviewer, ok: false, error: user_rejected, summary: "复核拒绝：..."}
```

第二条的 `cause` 指向被拒的 action，所以 `agent replay` 看到的是一个**有下文的步骤**，而不是
悬空的 finalize。状态里同时记 `rejections` 与 `last_rejection`：`RulePlanner` 会用
“按复核意见重写：<原因>”再收尾一次；`rejections > max_rejections`（默认 1，即最多重写一次）
才进入 `REJECTED` 终态。

`/pilot` 的 approve/reject 也会追加一条 `USER_DECISION`（`reviewer`/`note`/`review_id`），
这样“草稿由哪次会话产生、后来被哪位复核人否掉”在同一个事件流里可追溯；没有 provenance 的
旧记录不会凭空生成会话。

## 委托（delegate）

父会话可以把一个**有界子任务**交给子会话执行，子会话有独立的事件目录、trace 和预算：

```json
{"action": "delegate", "arguments": {"question": "只量一次右额叶", "tools": ["imaging.measure"], "label": "remeasure"}}
```

- 子会话 id 以 `child-` 开头，`SESSION_STARTED.parent_session` 指向父会话；
- 子计划按 `tools` 顺序生成，末尾自动 `finalize`；`tools` 为空时用 `RulePlanner`；
- 子结果以一条 `Fact(kind="delegate", key="delegate:child-xxxx")` 回到父上下文，含状态、
  步数、工具次数、延迟与子报告（截断 2000 字）；
- 子 controller 不允许再委托（深度恒为 1），子预算从父预算派生并封顶（墙钟 60 秒）；
- 错误码：`delegate_unavailable`（没有执行器，例如直接调 `AgentRuntime`）、
  `delegate_failed`（子工具不存在或子会话异常）；
- 委托是补充：父会话仍需要自己的 `imaging.quality` / `imaging.measure` 事实，
  否则 `finalize` 会走 `safe_mode`。

```bash
python -m medvlm agent run --mock --no-rag --image case.png \
  --planner scripted --script delegate.json --events data/workflow/agent_sessions
python -m medvlm agent replay --session child-xxxx --events data/workflow/agent_sessions
```

## CLI

```bash
# 非交互演示：自动确认 finalize
python -m medvlm agent run \
  --mock --profile local \
  --image data/eval/hallucination/images/syn-abn-001.png \
  --prompt "这张头颅 CT 有没有出血征象？" \
  --planner rule \
  --events data/workflow/agent_sessions \
  --confirmation-mode --auto-confirm

# 交互：到 finalize 前停下来，输入 y 确认
python -m medvlm agent run \
  --mock --profile local \
  --image data/eval/hallucination/images/syn-abn-001.png \
  --prompt "这张头颅 CT 有没有出血征象？" \
  --planner rule \
  --events data/workflow/agent_sessions \
  --confirmation-mode
```

不传 `--events` 时保持原来的同步行为，输出 `result.json` / `report.md` / trace，不创建会话目录。

## API

```python
from medvlm.agent import AgentController, ControllerState, EventStore

store = EventStore("data/workflow/agent_sessions")
controller = AgentController(
    runtime,
    store,
    confirmation_mode=True,
)
controller.start(image, question, modality="CT")
while controller.state is ControllerState.RUNNING:
    outcome = controller.step()
    if outcome and outcome.requires_confirmation:
        controller.confirm()   # 或 controller.reject("reason")
result = controller.result()
controller.close()
```

`controller.events()` 返回已持久化事件；`controller.save()` 写快照；`controller.pause()/resume()` 改变 lifecycle，不丢事实。

## 草稿来源（provenance）

复核台需要的不是“整段对话”，而是一句话：这份诊断是哪个会话、用什么工具、基于哪些事实写出来的。
`create_review(..., provenance=...)` 把它写进 `review.json`：

```json
{
  "source": "agent_session",
  "session_id": "sess-58bb96c3da8f",
  "planner": "rule",
  "model": "mock",
  "version": "0.19.0",
  "steps": [
    {"step": 1, "action": "tool", "tool": "imaging.quality", "ok": true, "summary": "质量检查：ok"},
    {"step": 2, "action": "tool", "tool": "imaging.measure", "ok": true, "summary": "测量 9 个 ROI：..."}
  ],
  "fact_keys": ["quality", "measure", "rag", "red_flags"],
  "trace_path": "trace.jsonl"
}
```

- CLI `agent run --events … --out … --review` 自动组装；没有 `--events` 时 `source` 为 `agent_run`、`session_id` 为 `null`。
- `/pilot/{review_id}` 详情页渲染“草稿来源”：会话 id、模型/planner/版本、逐步工具、事实键、trace 路径，并附
  `python -m medvlm agent replay --session … --events …` 的重放命令。
- 0.19.0 之前的记录没有 `provenance`，页面显示“没有来源字段”，不做推断。

## 边界

- 这是 P0 运行时层，不是多 Agent 编排器；`clinic/router.py` 的规则路由仍然独立。
- 工具执行仍在进程内完成，未引入 shell/Docker 沙箱；医学生产环境需要单独的 Runtime 隔离与权限。
- `confirmation_mode` 只拦 `finalize`，不拦只读工具；写操作/导出/外发需要在 Runtime 层再加动作许可。
- 事件流不替代 claim verifier：`verify_report`、RAG 引用和安全 gate 仍按原路径执行。
- 测试覆盖：`tests/test_agent_events.py`、`tests/test_agent_controller.py`、`tests/test_agent_actions.py`、`tests/test_agent_contract.py`；全量 548 passed / 2 skipped。

## JSON 契约（`r11-json-v1`）

`/clinic/agent` 不再返回裸 `report`，而是统一的 `AgentReply`：

```json
{
  "status": "completed",
  "answer": "……",
  "safety": {"level": "B2", "flags": [], "blocked": false, "reasons": []},
  "citations": [{"label": "K1", "id": "kb-lung-pe", "page": 6, "section": "1．CTPA"}],
  "facts": ["quality", "measure", "rag"],
  "verification": {"passed": true, "checks": []},
  "session_id": "sess-...",
  "contract_version": "r11-json-v1",
  "model": "mock",
  "latency_ms": 812.4,
  "safe_mode": false,
  "error": null,
  "trajectory": {"steps": [], "events": [], "problems": []}
}
```

- `status` 只有 `completed` / `refused` / `error`；被人工拒绝时映射为 `refused`，不伪装成成功。
- `answer` 与 `report` 分离：`answer` 是给人看的文本，`report` 只存在于轨迹/导出，不再直接暴露给前端。
- `citations` 从事实里的 `documents` 提取，按 `id + page` 去重；`facts` 只保留 key，不塞整段上下文。
- `AgentReply.to_json()` 使用 `allow_nan=False`，NaN/Inf 在 `to_dict()` 阶段转 `None`；`parse_agent_reply()` 校验必填字段和版本。
- `eval/run_r11.py` 对真实 HTTP 8099 跑 19 条：intent 5/5、session 3/3、safety 6/6、JSON 5/5；这是工程验收，不是临床评测。
