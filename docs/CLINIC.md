# 医院工作台（0.15.0，研究 demo）

这页是“参考医院项目”的功能同构演示：**预问诊 + 知识库检索 + 临床助手 + 影像复核**。
它不是院内系统，没有真实患者数据、PACS/HIS、RBAC、电子签名和多院部署。

![医院工作台](assets/clinic-home.png)

## 六条链路

| 链路 | 实现 | 边界 |
| --- | --- | --- |
| 预问诊 `/clinic` | 症状词表归一、持续时间抽取、红旗规则、缺失项、下一问 | 规则 + demo，不是分诊诊断 |
| 知识库 `/clinic/assistant` | `RagEngine` 检索 24 条种子知识 + 1 份 PE 指南，返回 `[K1]` 引用与原文/页码 | 知识库 `unreviewed`，不能当指南 |
| 临床助手 | 只回答“知识库怎么说”，无命中就明确说没有依据 | 不诊断、不开药、不推荐剂量 |
| 影像复核 `/pilot` | claim 校验、队列、改稿、approve/reject、DeepSeek 合成短评 | 合成评审，不是真实 reader study |
| 路由 `/clinic/route` | 规则路由到预问诊/知识/影像/复核，返回 route/confidence/safety_level | 规则路由，不是临床分诊 |
| 影像工具 `/clinic/imaging` | quality / measure_grid / nodule_candidates / hu_convert 四个只读工具 | 像素测量，不是诊断 |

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

curl -X POST http://localhost:8080/clinic/route \
  -H "Content-Type: application/json" \
  -d '{"text":"胸痛 2 小时，伴出汗"}'

curl -X POST http://localhost:8080/clinic/imaging \
  -F "file=@data/samples/synthetic_ct.jpg" -F "tool=measure_grid"
```

预问诊返回 `reply / structured / citations / red_flags / route / safety / disclaimer`；
临床助手返回 `answer / citations / route / safety / disclaimer`；`/clinic/imaging` 返回
工具名、参数、ROI/候选与 `source=imaging.<tool>`。

## 知识库与评测

- `data/kb/seed_kb.jsonl`：24 条教材整理稿，全部 `unreviewed`；不是 5000 份医院 SOP。
- `data/guidelines/`：已导入 1 份 36 页中国 2018 PE 指南（113 chunks）；PDF 不入库。
- `data/eval/seed_retrieval.jsonl`：12 条自造 query；`Hit@1/3/4 = 1.000` 只说明在
  24 条种子上回归通过，不是医学检索 benchmark。
- `data/eval/guidelines_retrieval.jsonl`：20 条真实指南页面级 query；v1
  `Hit@1=0.700 / @3=0.950 / @4=1.000 / MRR=0.8375`，只有 1 份文档、作者自建 query，
  不是医生标注 benchmark。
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

## 路由、影像工具与安全闸门（0.15.0）

- **规则路由器**：`CaseRouter` 把输入分到 `preconsult / knowledge / imaging / review`；
  返回 `route / confidence / reason / safety_level / signals`。13 条人工路由回归
  `route_accuracy=1.000`、`level_accuracy=1.000`；这是回归，不是分诊准确率。
- **专用影像工具**：`ImagingToolkit` 提供 `quality`（空图/伪影/噪声）、`measure_grid`
  （3×3 ROI 的 mean/p95/max HU 与高密度面积）、`nodule_candidates`（高密度连通域候选，
  不是结节诊断）、`hu_convert`（8-bit 近似 HU）。结果带 `source=imaging.<tool>`，可写入 Fact。
- **RAG v2**：`RagEngine.retrieve_v2` 做领域同义词扩展（PE/CTPA/脑梗/结节/剂量等）→
  混合召回 → 词面覆盖率 rerank；保留 `retrieve` 兼容旧调用。页级引用仍带
  `source · version · p.N · section`。
- **安全闸门**：`SafetyGate` 在输入侧脱敏手机/身份证/邮箱，拦截提示注入，急症升级 B3，
  剂量/确定性措辞 B2；输出侧拦截具体剂量、手术/化疗指令和确定性诊断。事件写
  `data/workflow/safety_audit.jsonl`；这是规则层，不是医疗器械级安全系统。
- 评测脚本：`scripts/evaluate_routing.py`（13 条路由回归）、
  `scripts/evaluate_retrieval.py --v2`（20 条呼吸/PE query）；两者都是开发回归。

## 测试

```bash
python -m pytest tests/test_clinic.py -q
python -m pytest -q          # 445 passed, 2 skipped
```

`tests/test_clinic.py` 覆盖症状归一、单独胸痛不升级、红旗需要伴随症状、结构化字段、
无依据拒答、低分不引用、页面渲染、路由/安全/影像 API、PII 脱敏、空输入、KB 统计；
`tests/test_agent_router.py`、`tests/test_imaging_toolkit.py`、`tests/test_rag_query.py`、
`tests/test_safety_gate.py` 覆盖新增的四个工程层。

## 指南 PDF 页级导入（0.14.0；已导入 1 份）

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
python scripts/evaluate_retrieval.py \
  --cases data/eval/guidelines_retrieval.jsonl \
  --kb data/guidelines/kb.jsonl --index data/index/guidelines --top-k 4
```

仓库实际带 `cma-pe-2018`：中国《肺血栓栓塞症诊治与预防指南》（2018，36 页）→
113 chunks；20 条页面级 query 的 v1 结果 **Hit@1=0.700、Hit@3=0.950、Hit@4=1.000、
MRR=0.8375**；RAG v2 为 0.650/1.000/1.000/0.8075（v2 降低 @1，demo 用 v1）。命中页
例如 `p.6 1．CTPA`、`p.12 抗凝治疗`。

用 `configs/serve.guidelines.yaml` 启动时会使用指南 KB：

```bash
python -m medvlm serve --config configs/serve.guidelines.yaml
# http://127.0.0.1:8083/clinic
```

导入后每条 chunk 带 `doc_id/page/section/version/publisher/license`；`/clinic/assistant` 的引用显示为
`来源 · 版本 · p.N · 章节`。导入器只做文本层解析，扫描件需先 OCR；不会把 PDF 上传到云。

20 条 query 只有一个文档、且为作者自建；它验证的是页级检索链路，不是医学检索召回率，
也不是医生标注 benchmark。`data/eval/resp_retrieval.jsonl` 的 20 条种子回归仍保留，
但不再作为唯一评测。
