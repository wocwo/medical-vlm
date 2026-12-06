# DeepSeek 模拟医生短评（研究评估）

> **合成评审，不是真实医生。** 这里的“医生短评”由 DeepSeek 生成，只用于工程回归和
> 机制评估，不构成临床验证、医生准确率或 reader study 结果。

## 为什么做

真实放射科 reader study 需要伦理审批、知情同意、多中心协作和固定的评分表；在当前
阶段成本过高。但“报告会不会被医生一眼挑出问题”可以在文本层面先做一轮压力测试：

- 报告有没有引用不存在的 `[1]`；
- ROI 数值是否与工具事实对得上；
- 是否把“不确定”写成确定诊断；
- 是否遗漏了问题要求的关键信息；
- 复核者会不会想覆盖 AI 草稿。

DeepSeek 只读 `review.json` 中的问题、AI 草稿、工具事实和校验结果，不读原始影像。
它的输出是一个 sidecar（`simulated_review.json`），不是最终报告，也不改变
`review.json` 的 approve/reject 状态。

## 评分表

| 字段 | 取值 | 含义 |
| --- | --- | --- |
| `decision` | `approve` / `revise` / `reject` | 可进入签字 / 退改 / 不可用 |
| `scores.accuracy` | 1–5 | 结论与给定证据是否一致，有无过度断言 |
| `scores.evidence` | 1–5 | 数值、ROI、引用能否追溯到工具事实/参考资料 |
| `scores.completeness` | 1–5 | 是否覆盖问题关键信息，是否说明不确定性 |
| `scores.actionability` | 1–5 | 复核者能否据此签字/退改/拒绝 |
| `short_comment` | 40–100 字 | 像医生在复核台写的短评，具体指出一点 |
| `main_issue` | 一句话 | 最主要的问题；没有则“无明显问题” |
| `would_override` | bool | 是否建议覆盖 AI 草稿 |
| `confidence` | 0–1 | 模型自评置信度，只作参考，不是校准后的概率 |

## 用法

```powershell
# key 只放环境变量或本地 env 文件
$env:DEEPSEEK_API_KEY = "sk-..."

# 批量：默认读取 data/workflow/reviews.sqlite 的全部病例
python scripts/simulate_doctor_review.py `
  --env-file .env `
  --out reports/doctor_sim

# 只跑 3 条 / 指定病例 / 覆盖已有 sidecar
python scripts/simulate_doctor_review.py --limit 3
python scripts/simulate_doctor_review.py --review-id syn-abn-001
python scripts/simulate_doctor_review.py --force

# 只检查会跑哪些病例，不调用 API
python scripts/simulate_doctor_review.py --dry-run
```

也可以在 `/pilot/<review_id>` 点“生成模拟医生短评（DeepSeek）”。页面会先提示：
只发送报告文本与工具事实，不上传影像；短评不进入病历，也不代替医生签字。

## 输出

每个病例目录：

```text
review.json                 # 原有复核记录，不改
draft.md                    # AI 草稿
simulated_review.json       # 新增：合成短评
```

`simulated_review.json` 示例：

```json
{
  "review_id": "syn-abn-001",
  "decision": "revise",
  "scores": {
    "accuracy": 4,
    "evidence": 3,
    "completeness": 4,
    "actionability": 4
  },
  "short_comment": "高密度测量与 ROI 数值能对上，结论也留了鉴别余地。但正文引用 [1]，校验显示本次没有可引用资料，签字前必须删掉或补真实出处。",
  "main_issue": "引用 [1] 越界：本次无任何参考资料，引用无法溯源。",
  "would_override": false,
  "confidence": 0.86,
  "model": "deepseek:deepseek-chat",
  "synthetic": true,
  "reviewer_role": "模拟放射科主治医师",
  "rubric_version": "doctor-sim-v1",
  "generated_at": "2026-12-06T03:33:23+00:00"
}
```

批量汇总在 `reports/doctor_sim/`：`reviews.jsonl`（逐条）、`summary.json`
（决策分布、四维均值、需关注病例、错误）。报告目录默认被 `.gitignore` 忽略；
README 里的数字来自本地一次真实运行，可用脚本重跑，但结果会随模型版本和温度变化。

## 已知限制

1. **不是真实医生**：模型没有医师资质，不能作为临床验证或签字依据。
2. **看不到影像**：只评论文本与证据链，不能判断“影像上到底有没有出血”。
3. **自评置信度未校准**：`confidence` 不能解释为准确率。
4. **对 prompt 敏感**：同一份报告在温度/模型版本变化时可能给出不同 decision。
5. **样本小**：当前 11 例，且异常/正常/对抗是合成机制集，不能外推到真实门诊。
6. **可能被“看起来合理”的文本骗过**：它仍是 LLM judge，需要人工抽检和规则校验兜底。

## 真做 reader study 时怎么替换

- 用真实医生独立评分，记录医生资质、读片年限、是否盲法、评分表与一致性（κ）；
- 保留 `synthetic` 字段：真实评审写 `false`，模拟评审写 `true`，两者不能混算；
- 把“是否覆盖 AI 草稿”“是否愿意签字”作为主要终点，而不是模型自评；
- 预注册样本量、排除标准和统计方法；当前 40 例配对 p=0.25 只能算原型证据。

在这些条件满足前，README 和简历都应把本项目写成“研究原型 + 模拟评审”，不能写成
“真实医生验证”或“临床有效”。
