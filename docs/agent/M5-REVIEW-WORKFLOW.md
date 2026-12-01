# API VLM 草稿 + 医生复核（M5，0.9.0–0.10.0）

## 1. 为什么做

0.8.x 的微调结论是：2B 端到端报告会坍缩到正常模板；API VLM 能恢复多样性，
但仍有假阳性与幻觉（例如把侧位胸片写成“前纵隔肿块/胸腺瘤”）。因此系统不能
让模型直接出最终报告，只能让它出**草稿**，由医生复核后签字。

这条工作流的目标不是“提高模型分数”，而是把系统变成一个可审计的人机协作流程：

```
Agent / API VLM 生成草稿
        ↓
review.json: awaiting_review
        ↓
医生 approve（可改稿）或 reject
        ↓
report.md（仅 approve） + 审计记录
```

## 2. 产物

`agent run --review --out DIR` 在 `DIR` 下写：

| 文件 | 含义 |
| --- | --- |
| `draft.md` | 模型草稿，未批准前不是最终报告 |
| `review.json` | 状态、模型、profile、prompt、草稿、事实、trace、复核人、意见、时间 |
| `result.json` | AgentResult 的完整审计数据 |
| `trace.jsonl` | 每一步决策/工具/trace |
| `report.md` | **只有 approve 后**才生成；reject 不生成 |

`review.json` 的关键字段：

```json
{
  "status": "awaiting_review",
  "decision": null,
  "image": "...",
  "prompt": "...",
  "model": "api-vlm:qwen3-vl-plus",
  "profile": "cloud",
  "report": "草稿正文",
  "draft_path": "draft.md",
  "final_path": null,
  "reviewer": null,
  "note": "",
  "reviewed_at": null,
  "trace_path": "trace.jsonl"
}
```

## 3. 状态机

| 当前 | 操作 | 结果 | 是否生成 `report.md` |
| --- | --- | --- | --- |
| `awaiting_review` | approve | `approved` | 是 |
| `awaiting_review` | reject | `rejected` | 否 |
| `approved` / `rejected` | 再次 approve/reject | 拒绝 | 否 |

- 同一目录已有 `review.json` 或 `report.md` 时，`agent run --review` 拒绝覆盖；
- `reviewer` 必填，`note` 可选；
- approve 可传 `--report edited.md`，把医生修改稿作为最终报告；
- reject 会删除同目录旧的 `report.md`，保证“拒绝后没有最终报告”。

## 4. 命令

### 4.1 API VLM 草稿

```powershell
$env:MEDVLM_API_KEY = (Get-Content $HOME\.medvlm_qwen_key -Raw).Trim()

python -m medvlm agent run `
  --config configs/serve.api-vlm.example.yaml `
  --image data/eval/hallucination/images/syn-abn-001.png `
  --prompt "请描述这张头颅 CT 的主要所见。" `
  --planner rule `
  --review `
  --out reports/review-demo
```

输出：`draft.md` + `review.json`，不生成 `report.md`。

### 4.2 医生通过

```powershell
python -m medvlm agent review `
  --dir reports/review-demo `
  --approve --reviewer "Dr. Chen" --note "已核对，同意"
```

### 4.3 医生改稿后通过

```powershell
python -m medvlm agent review `
  --dir reports/review-demo `
  --approve --reviewer "Dr. Chen" `
  --report reports/edited.md
```

### 4.4 医生拒绝

```powershell
python -m medvlm agent review `
  --dir reports/review-demo `
  --reject --reviewer "Dr. Chen" --note "结论与图像不符"
```

## 5. 与 M2 `case` 复核的区别

M2 的 `case review` 是 LangGraph 病例状态图里的 `interrupt`，适合批量、纵向、
checkpoint/resume；本模块是单图、文件级、无 LangGraph 依赖的最小工作流，
便于在 4 GB 机器或 API VLM demo 上直接跑。

两者共享同一个原则：**模型只出草稿，最终报告必须有 review 记录**。
未来服务化时应合并到同一个 review 表/审计服务，而不是保留两套状态机。

## 6. 验证

```text
tests/test_review.py                     10 passed
全量 pytest                              359 passed, 2 skipped
ruff check src tests scripts             All checks passed
真实 Qwen API smoke                      completed / approved
```

真实 smoke（`reports/review-real`，已忽略）：

- 图像：`data/eval/hallucination/images/syn-abn-001.png`（头颅 CT 合成图）；
- 模型：`api-vlm:qwen3-vl-plus`，cloud profile；
- 4 步、4.4 s，`status=completed`，`verification.passed=true`；
- 草稿写入 `draft.md` / `review.json`；`agent review --approve --reviewer "Dr. Chen"`
  后生成 `report.md`，`review.json.status=approved`；
- 报告有 ROI 数值与高密度描述，但没有可靠鉴别诊断——API 通路不是报告质量证明。

覆盖：

- 创建草稿、拒绝覆盖已有记录/已有最终报告；
- approve 生成 `report.md`；approve 使用医生改稿；
- reject 不生成最终报告；
- 重复复核报错；reviewer 为空报错；空草稿报错；
- `agent run --review` + `agent review --approve` 的 CLI 集成。

## 7. 真实 API 状态

- 代码路径已支持 `profile: cloud` 的 OpenAI-compatible VLM；
- `configs/serve.api-vlm.example.yaml` 使用 Qwen `qwen3-vl-plus` 端点；
- 已用有效 key 跑通单例：**completed → awaiting_review → approved**；
- key 只放在仓库外 `$HOME\.medvlm_qwen_key`，通过 `MEDVLM_API_KEY` 注入；
  未写入仓库、日志或提交。

## 8. 限制

1. **单机为主**：0.10.0 增加了 SQLite 复核队列，但仍没有并发锁、用户权限、电子签名；
   `reviewer` 只是字符串，不是经过认证的身份。
2. **没有真正的临床审核界面**：医生要改稿得自己保存 `edited.md`。
3. **API VLM 仍有幻觉**：复核是必须的安全边界，不是可选项。
4. **图像上传合规**：`cloud` 会把图像发给 API；只对获授权的数据使用。
5. **没有 PACS/HIS 集成**：`report.md` 只是文件，不会回写医院系统。
6. **没有 claim 级校验**：对 CXR 的“肿块/胸腺瘤”类幻觉，现有 ROI Verifier 管不了。
7. **真实单例报告仍偏模板化**：只复述 ROI 数值，鉴别诊断写“无法可靠判断”；
   这证明“通路可用”，不证明“报告可用”。

## 9. 面试一句话

> 我没有让 VLM 直接出报告，而是把它降级成“草稿生成器”：草稿、事实、trace 和
> 模型信息写入同一条 review 记录，医生 approve 才产生最终 `report.md`，reject
> 则保留拒绝理由且不产出报告。我还在真实 Qwen 上跑通了
> completed → awaiting_review → approved；但报告本身仍只复述 ROI，说明“通路可用”
> 和“报告可用”是两件事。
