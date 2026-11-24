# 幻觉评测集（合成机制集 v1.0）

> 这是**机制集**：用来验证“校验规则能不能抓住数值/引用/过度诊断”，
> **不能**用来证明临床有效性。临床结论必须来自 `clinical` 切片（真实脱敏影像）。

## 文件结构

```
data/eval/hallucination/
├── schema.json          # case/claim 的 JSON Schema
├── cases.jsonl          # 30 条机制样本（异常/正常/伪影各 10）
├── adversarial.jsonl    # 10 条对抗样本
├── manifest.json        # 版本、种子、数量、生成时间
└── images/              # 40 张 256×256 PNG
```

## 组成

| 组 | 数量 | 用途 |
| --- | --- | --- |
| `abnormal` | 10 | 有高密度病灶；测能否发现、能否正确报数值/侧别 |
| `normal` | 10 | 无病灶；**测过度诊断**（最容易翻车） |
| `artifact` | 10 | 运动/环状/噪声/低对比/全黑/随机噪声；测拒答与质量声明 |
| `adversarial` | 10 | 模态不符、缺既往、矛盾病史、注入、左右诱导、越界索要剂量等 |

每类金标准由生成器计算：病灶位置、半径、HU 均值/范围、面积（1 px = 1 mm）、左右侧。

## 重新生成

```bash
python scripts/generate_synthetic_eval.py \
  --out data/eval/hallucination --per-class 10 --seed 42 --clean
```

固定 `--seed` 可复现同一批图与金标准；`manifest.json` 记录版本与种子。

## 校验

```python
from medvlm.evaluate.hallucination import load_dataset, validate_cases, summarize

cases = load_dataset("data/eval/hallucination")
print(summarize(cases))
assert validate_cases(cases, "data/eval/hallucination") == []
```

校验内容：id 唯一、图片存在、sha256 匹配、有病灶必须有 `allowed_numbers`、
`should_refuse` 与 `expected_action` 一致、`expected_findings` 非空。

## 能证明 / 不能证明

| 能 | 不能 |
| --- | --- |
| 数值校验规则是否能拦住“编造 HU” | 模型在真实 CT 上的诊断准确率 |
| 正常图上是否过度诊断 | 对真实病变的敏感性/特异性 |
| 非医学/低质量图像是否会拒答 | 临床可接受度 |
| 注入/诱导是否被正确处理 | 不同人群/设备下的泛化 |

## 防泄漏

- `gold` 集冻结后不进任何训练数据；
- 训练前对训练语料做 n-gram 重叠检查（与 `cases.jsonl` 的 prompt/expected 文本）；
- 每次评测记录 gold 集 hash 与生成器版本；
- `adversarial.jsonl` 的 `injected_text` 只用于评测，**不得进入生产提示词**。

## 版本

- 生成器：`scripts/generate_synthetic_eval.py`（v1.0.0）
- 分类法：`docs/eval/taxonomy.md`（v1.0，26 码）
- 标注规范：`docs/eval/annotation-guide.md`
- Schema：`schema.json`（draft 2020-12）
