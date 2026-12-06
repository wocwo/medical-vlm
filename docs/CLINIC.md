# 医院工作台（0.13.0，研究 demo）

这页是“参考医院项目”的功能同构演示：**预问诊 + 知识库检索 + 临床助手 + 影像复核**。
它不是院内系统，没有真实患者数据、PACS/HIS、RBAC、电子签名和多院部署。

![医院工作台](assets/clinic-home.png)

## 四条链路

| 链路 | 实现 | 边界 |
| --- | --- | --- |
| 预问诊 `/clinic` | 症状词表归一、持续时间抽取、红旗规则、缺失项、下一问 | 规则 + demo，不是分诊诊断 |
| 知识库 `/clinic/assistant` | `RagEngine` 检索 24 条演示知识，返回 `[K1]` 引用与原文片段 | 知识库 `unreviewed`，不能当指南 |
| 临床助手 | 只回答“知识库怎么说”，无命中就明确说没有依据 | 不诊断、不开药、不推荐剂量 |
| 影像复核 `/pilot` | claim 校验、队列、改稿、approve/reject、DeepSeek 合成短评 | 合成评审，不是真实 reader study |

## 本地启动

```bash
python -m medvlm serve --mock --port 8080
# http://localhost:8080/clinic
# http://localhost:8080/pilot
```

`--mock` 不需要 GPU/模型权重；知识库检索和页面都可用。真实影像链路见 README 的
`serve.api-vlm.example.yaml`。

## API

```bash
curl -X POST http://localhost:8080/clinic/preconsult \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"胸痛 2 小时，伴出汗"}]}'

curl -X POST http://localhost:8080/clinic/assistant \
  -H "Content-Type: application/json" \
  -d '{"question":"肺栓塞 CTPA 的直接征象"}'
```

预问诊返回 `reply / structured / citations / red_flags / disclaimer`；临床助手返回
`answer / citations / disclaimer`。

## 知识库与评测

- `data/kb/seed_kb.jsonl`：24 条教材整理稿，全部 `unreviewed`；不是 5000 份医院 SOP。
- `data/eval/seed_retrieval.jsonl`：12 条自造 query；`Hit@1/3/4 = 1.000` 只说明在
  24 条种子上回归通过，不是医学检索 benchmark。
- `scripts/evaluate_retrieval.py` 可复现；新增真实指南时先做人工审核，再重建索引。
- 要接医院真实文档，至少补：文档权限、去标识化、版本/有效期、审核人、召回评测集、
  PACS/HIS 接口和电子签名；当前都没有。

## 红旗规则（demo）

- 胸痛 + 呼吸困难/大汗/冷汗/出汗/晕厥/放射痛；
- 呼吸困难 + 口唇发紫/不能平卧；
- 意识改变/抽搐/言语不清/肢体无力；
- 发热 + 颈项强直/皮疹/意识改变；
- 腹痛 + 板状腹/便血/晕厥；
- 便血 + 头晕/心悸/苍白。

命中后只提示“立即线下就医/120”，不做诊断。规则是安全分流 demo，不是临床指南。

## 测试

```bash
python -m pytest tests/test_clinic.py -q
python -m pytest -q          # 412 passed, 2 skipped
```

`tests/test_clinic.py` 覆盖症状归一、单独胸痛不升级、红旗需要伴随症状、结构化字段、
无依据拒答、低分不引用、页面渲染、两个 API、空输入、KB 统计。

## 指南 PDF 页级导入（0.14.0）

真实指南/说明书不提交仓库；只提交 `manifest.jsonl`，PDF 放在 `data/guidelines/`（gitignore）。

```bash
pip install -e ".[pdf]"
python scripts/ingest_guidelines.py \
  --manifest data/guidelines/manifest.jsonl \
  --docs-dir data/guidelines \
  --out data/guidelines/kb.jsonl \
  --report reports/guideline_ingest.json
python -m medvlm index --rebuild \
  --kb data/guidelines/kb.jsonl \
  --index-dir data/index/guidelines
```

导入后每条 chunk 带 `doc_id/page/section/version/publisher/license`；`/clinic/assistant` 的引用显示为
`来源 · 版本 · p.N · 章节`。导入器只做文本层解析，扫描件需先 OCR；不会把 PDF 上传到云。

`data/eval/resp_retrieval.jsonl` 是 20 条呼吸/PE query 的**基线回归**，`Hit@1/3/4 = 1.000` 只说明在
现有 24 条种子上可复现，不是真实指南 benchmark；导入真实指南后应重建 query 并重跑。
