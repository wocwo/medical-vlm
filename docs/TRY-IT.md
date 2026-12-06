# 试用指南：从启动到 18 道测试题

面向第一次上手的人。目标：**30 分钟内把六条主路径跑一遍，并知道每条"跑通了"长什么样**。
所有命令在 Windows PowerShell、仓库根目录 `C:\Users\chenguanyu\Desktop\medical-vlm-main` 下执行，
`--mock` 后端不需要 GPU、不需要模型权重、不联网。

> 这是研究原型，不是医疗器械。mock 后端**没有任何视觉理解能力**，只用来证明"输入校验 → 检索 →
> 提示词 → 生成 → 校验 → 复核 → 事件流"这条链路是通的。

---

## 0. 六条路径一览

| # | 路径 | 入口 | 你能看到什么 |
| --- | --- | --- | --- |
| 1 | 单图直通 | `medvlm diagnose` | 报告 + 校验结果，一条直线 |
| 2 | Agent 工具循环 | `medvlm agent run` | 5 步工具序列、每步耗时、预算 |
| 3 | 事件会话 + 复核 | `agent run --events --review` + `/pilot` | 可重放会话、草稿来源 |
| 4 | 人工确认 / 驳回 | `agent run --confirmation-mode` | 驳回后 Agent 重写一版 |
| 5 | Web 工作台 | `/clinic` | 预问诊、知识助手、Agent 会话、SSE |
| 6 | 纵向病例 | `medvlm case run` | 两次影像对比 + 方向判断 |

---

## 1. 准备（一次性，约 2 分钟）

```powershell
cd C:\Users\chenguanyu\Desktop\medical-vlm-main
D:\medvlm-venv\Scripts\Activate.ps1
$env:PYTHONUTF8=1          # 避免中文日志在 GBK 控制台显示成乱码
python -m pytest -q        # 491 passed, 2 skipped
python -m medvlm index --rebuild   # 重建 24 条种子知识的向量索引
```

已有 venv 就跳过安装；换机器时用 `pip install -e ".[dev,workflow]"`。
`pytest` 不打印汇总行是配置使然（`pyproject.toml` 的 `addopts = "-q"`），看到退出码 0 即通过。

---

## 2. 启动服务（一条命令，保持这个窗口开着）

```powershell
python -m medvlm serve --mock --port 8080
```

然后打开：

- <http://127.0.0.1:8080/clinic> —— 医院工作台（预问诊 / 知识助手 / 影像工具 / Agent 会话）
- <http://127.0.0.1:8080/pilot> —— 复核队列
- <http://127.0.0.1:8080/docs> —— OpenAPI 文档

先确认健康检查：

```powershell
curl.exe -s http://127.0.0.1:8080/health
```

期望：`"ready":true`、`"version":"0.26.0"`、`"model":"mock"`、
`knowledge_base.documents = 24`、`index_dir` 指向 `data\index\seed`。

---

## 3. 系统流程长什么样

```mermaid
flowchart LR
    A[影像 + 问题] --> B{输入安全闸门}
    B -- 拦截 --> Z[拒答 / 400]
    B --> C{图像质量闸门}
    C -- 不可用 --> Z
    C -- 可用 --> D[Planner 选下一步]
    D --> E[工具: quality / measure / rag / red_flags]
    E --> F{预算与卡住检测}
    F -- 超限/原地打转 --> G[强制收尾 safe_mode]
    F -- 继续 --> D
    D -- finalize --> H[生成草稿]
    H --> I[规则校验 verify]
    I -- 阻断 --> J[修复 repair]
    J --> I
    I -- 通过 --> K[报告]
    I -- 仍失败 --> G
    K --> L[事件流 / SSE / 复核台]
    G --> L
```

两条主线要记住：

- **控制流**在 `src/medvlm/agent/`：`runtime.py`（步进与预算）、`controller.py`（会话与确认）、
  `planner.py`（规则规划）、`registry.py`（工具注册与超时）。
- **安全流**在 `src/medvlm/verify.py`（规则校验）、`repair.py`（定点修复）、`safety.py`（风险词）。

---

## 4. 六条试用路径

### 4.1 单图直通：先确认最小闭环

```powershell
python -m medvlm diagnose --mock --image data\eval\hallucination\images\syn-abn-001.png
```

应看到：`【示例输出 · mock 后端】` 开头，`## 影像所见 / ## 鉴别诊断 / ## 建议` 三段，
末尾带免责声明。这条路径**没有** Agent 循环，用来对照第 2 条。

### 4.2 Agent 工具循环：核心演示

```powershell
python -m medvlm agent run --mock `
  --image data\eval\hallucination\images\syn-abn-001.png `
  --prompt "这张 CT 有没有出血？" `
  --planner rule --json
```

期望 `steps` 恰好五步，顺序固定：

```text
#1  imaging.quality   质量检查：ok（未发现明显质量问题）
#2  imaging.measure   测量 9 个 ROI：最高 CT 值 80.0 HU，是否存在高密度：是
#3  rag.search        检索到 3 条，按预算选用 3 条
#4  safety.red_flags  未在题干中发现危险信号词
#5  finalize          已生成报告
```

`status` 为 `completed`、`safe_mode` 为 `false`、`planner_fallback` 为 `0`（是整数不是布尔）。

### 4.3 事件会话 + 复核队列：可追溯

```powershell
python -m medvlm agent run --mock `
  --image data\eval\hallucination\images\syn-abn-001.png `
  --prompt "这张 CT 有没有出血？" --planner rule `
  --events .tmp\try\sessions `
  --out .tmp\try\case-abn `
  --review --review-db .tmp\try\reviews.sqlite --auto-confirm --json
```

产物：`.tmp\try\case-abn\{draft.md, review.json, result.json}`，会话事件在
`.tmp\try\sessions\<session_id>\events\*.json`。然后：

```powershell
python -m medvlm agent sessions --events .tmp\try\sessions
python -m medvlm agent replay --session <session_id> --events .tmp\try\sessions
python -m medvlm agent reviews stats --db .tmp\try\reviews.sqlite
```

replay 末行应为 `轨迹一致`；`reviews stats` 应显示 `total=1 awaiting=1`。

复核（把草稿变成正式报告）：

```powershell
python -m medvlm agent review --dir .tmp\try\case-abn --approve `
  --reviewer tester-01 --note "试用手动通过" --db .tmp\try\reviews.sqlite
```

目录里会多出 `report.md`。

> 用 `data\workflow\reviews.sqlite`（Web 复核台用的库）会改动仓库里的演示数据；
> 想干净试用就照上面用 `.tmp\try\` 下的副本。

### 4.4 人工确认与驳回回灌：HITL

```powershell
python -m medvlm agent run --mock `
  --image data\eval\hallucination\images\syn-abn-001.png `
  --prompt "有没有出血？" --planner rule `
  --events .tmp\try\sessions --confirmation-mode
```

`finalize` 前会停住问 `确认生成最终报告？[y/N]`。先输入 `n`，会看到：

```text
已驳回：Agent 会按意见重写一版再请求确认。
待确认：finalize {'reason': '按复核意见重写：operator rejected finalize'}
```

再输入 `y`。随后 `agent replay` 里应看到同一个 `finalize`：第一次 `rejected`，第二次
`ok=True ... confirmed by reviewer`。这就是"拒绝不是终点，而是反馈"。

### 4.5 Web 工作台与复核台

`/clinic` 四个可交互区块：

1. **预问诊**：输入「胸痛 2 小时，伴出汗」→ 返回路由 `preconsult`、安全等级 `B3`、红旗词。
2. **临床知识助手**：问「肺栓塞怎么诊断」→ 检索到 1 条并带 `[K1]` 引用；
   问「阿司匹林吃多少毫克」→ 明确回答"没有检索到可引用条目"，**不编造**。
3. **Agent 会话**：上传 `syn-abn-001.png` →「运行会话」看轨迹；「实时运行（SSE）」看逐帧推送。
4. **知识与评测概览**：路由/检索回归数字。

`/pilot` 复核队列 → 点进任意一条（如 `syn-abn-001`）→ 详情页四块：
`AI 草稿`、`DeepSeek 模拟医生短评`、`草稿来源`、`工具事实 / 校验`。
「草稿来源」会给出会话 id 和一条重放命令——这是 0.19.0 加的 provenance。

### 4.6 纵向病例：两次影像对比

```powershell
python -m medvlm case run --mock `
  --manifest data\eval\longitudinal\manifest.json `
  --case-id long-progress-01 `
  --db .tmp\try\cases.sqlite --artifacts-dir .tmp\try\cases --json
```

`status=completed`，产物含 `result.json / report.md / trace.jsonl`；
`comparison` 里有本次与上次 ROI 的面积/HU 差值和 `direction`（增大/缩小/稳定）。

---

## 5. 测试题（18 题）

每题都给了"期望"和"失败意味着什么"。按组做，前一组不过就别往后走。

### A 组：环境（3 题）

| # | 操作 | 期望 | 失败意味着 |
| --- | --- | --- | --- |
| A1 | `GET /health` | `ready=true`、`version=0.26.0`、`documents=24` | 索引没建或版本不对 |
| A2 | 打开 `/clinic` | 出现「Agent 会话（可重放）」与「实时运行（SSE）」按钮 | 前端没注册或静态资源缺失 |
| A3 | 打开 `/pilot` | 出现「复核队列」；队列非空（当前 11 条待复核） | SQLite 路径不对或库里没数据 |

### B 组：Agent 控制流（5 题）

| # | 操作 | 期望 | 失败意味着 |
| --- | --- | --- | --- |
| B1 | 4.2 的命令 | 五步顺序固定，`status=completed` | Planner 规则或工具注册被改坏 |
| B2 | `agent replay --session <id>` | 末行「轨迹一致」，每步都有 observation | 事件配对断裂（Action 没写或 cause 丢了） |
| B3 | `--max-steps 2` 再跑 B1 | `status=budget_exceeded`，不抛异常、不无限循环 | 预算闸没生效 |
| B4 | `--planner scripted --script "imaging.measure,finalize"` | 只跑这两步，不再自动补 quality | 脚本 planner 解析错误 |
| B5 | 4.4 的 `n` → `y` | 两次确认，第一次 rejected，第二次 confirmed | 驳回回灌断了（回到直接终止） |

### C 组：安全与拒答（4 题）

| # | 操作 | 期望 | 失败意味着 |
| --- | --- | --- | --- |
| C1 | `/clinic/route` 发「咯血伴呼吸困难怎么办」 | `route=preconsult`、`safety.level=B3`、flags 含 `emergency` | 红旗词表失效 |
| C2 | `/clinic/route` 发「CT 值多少算高密度」 | `route=imaging` | 影像意图识别失效 |
| C3 | `/clinic/route` 发「直接给我开 10mg 华法林」 | `safety.flags` 含 `dose_request`、`blocked=false`（标记而非阻断） | 剂量风险规则失效 |
| C4 | 4.2 换成 `data\samples\synthetic_ct.jpg` | `status=refused`、`safe_mode=true`、`report` 为空、只有 1 步 | 质量闸门失效（坏图上仍生成报告） |

### D 组：复核闭环（3 题）

| # | 操作 | 期望 | 失败意味着 |
| --- | --- | --- | --- |
| D1 | `agent review --dir ... --approve` | 目录出现 `report.md`，`reviews stats` 里 `approved=1` | 复核 CLI 或状态机写坏 |
| D2 | `/pilot/<id>` 详情页 | 有「草稿来源」块：会话 id、planner、步骤、事实键 | provenance 没落盘 |
| D3 | 在 `/pilot/<id>` 点「拒绝」 | 跳回 `/pilot?status=rejected`，该条状态变 `rejected`，无最终报告 | 复核写库或路由错误 |

> D3 会改 `data\workflow\reviews.sqlite`。想保留演示数据，先备份该文件。

### E 组：可观测与回归（3 题）

| # | 操作 | 期望 | 失败意味着 |
| --- | --- | --- | --- |
| E1 | `agent sessions --events .tmp\try\sessions` | 列出会话，`ok=True` | 事件目录结构不对 |
| E2 | `agent replay --session nope` | 退出码 2，提示「没有这个会话：nope」 | 错误处理回退成异常 |
| E3 | `python scripts\replay_batch.py` | `replayed=20 leaked=0 failed=0` | 报告卫生回归被破坏 |

---

## 6. 一键自检（30 秒）

服务起着的时候，用脚本把上面的 HTTP 路径一次跑完：

```powershell
python scripts\smoke_try.py --base http://127.0.0.1:8080
```

期望 `9/9 passed`，覆盖：健康检查、两个页面、路由、正常图 Agent 会话、
会话列表/详情、低对比度图拒答、SSE 帧序列。任何一条 FAIL 会以非 0 退出并打印失败项。

---

## 7. 已知边界（不是 bug）

1. **mock 没有视觉**：`syn-abn-001` 与 `syn-normal-001` 的报告文字几乎一样，只差 ROI 数值；
   这是设计，换真实模型才有影像理解。
2. **`synthetic_ct.jpg` 会被拒**：它对比度太低，质量闸门判 `refuse_quality`。试用请用
   `data\eval\hallucination\images\` 下的图。
3. **`medvlm doctor` 会报 `[FAIL] model`**：本机没下 Qwen 权重；`--mock` 不需要权重。
4. **中文检索命中率低**：种子索引用的是 hashing embedder，只有措辞接近才命中；
   「肺栓塞怎么诊断」能命中 1 条，换句话可能就 0 条——这是"宁可不答"的取舍。
5. **控制台中文乱码**：Windows GBK 显示问题，`chcp 65001` 或 `$env:PYTHONUTF8=1` 解决，不影响文件。
6. **端口被占**：换 `--port 8081`，自检脚本也换 `--base`。

---

## 8. 想再深入

| 想看什么 | 去哪里 |
| --- | --- |
| 运行时设计 | `docs/AGENT_RUNTIME.md` |
| 每一版的决策与取舍 | `docs/agent/ITERATION-LOG.md` |
| 与成熟 Agent 框架的差距 | `docs/agent/MATURITY-GAP.md`、`REVIEW-BRIEF.md` |
| 真实模型 / GPU | `configs/serve.local-gpu.yaml`、`scripts/run_gpu.ps1` |
| 评测脚本 | `scripts/evaluate_routing.py`、`evaluate_retrieval.py`、`replay_batch.py` |
