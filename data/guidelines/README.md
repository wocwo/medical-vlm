# 指南 / 说明书 PDF 导入

这个目录只存 **manifest**；PDF 全文通常有版权，默认不提交到仓库。

## 1. 准备 PDF

把有明确授权的指南/说明书 PDF 放在本目录，例如：

```text
data/guidelines/
├── manifest.jsonl
├── who-sepsis-2024.pdf
└── nmpa-xxx-label.pdf
```

扫描版 PDF 没有文本层，需要先做 OCR；本工具不会替你做 OCR。

## 2. manifest.jsonl

每行一份文档，字段：

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `id` | 是 | 稳定短 id，例如 `who-sepsis-2024` |
| `title` | 是 | 文档标题 |
| `file` | 是 | 相对本目录的 PDF 文件名 |
| `publisher` | 否 | 发布机构 |
| `published_at` | 否 | 出版/更新日期 |
| `version` | 否 | 版本号 |
| `url` | 否 | 公开链接（只记录，不下载） |
| `license` | 否 | 授权方式；不确定就留空，不要猜 |
| `review_status` | 否 | `unreviewed`（默认）/ `reviewed` / `deprecated` |
| `language` | 否 | `zh` 或 `en` |
| `tags` | 否 | 字符串数组 |

示例：

```json
{"id":"who-sepsis-2024","title":"Sepsis guidelines","file":"who-sepsis-2024.pdf","publisher":"WHO","published_at":"2024","version":"2024","url":"https://example.org","license":"CC BY-NC-SA 3.0 IGO","review_status":"unreviewed","language":"en","tags":["sepsis"]}
```

## 3. 导入

```bash
python scripts/ingest_guidelines.py \
  --manifest data/guidelines/manifest.jsonl \
  --docs-dir data/guidelines \
  --out data/guidelines/kb.jsonl \
  --report reports/guideline_ingest.json
```

输出 JSONL 每条是 **一页内的一个 chunk**：

- `id`：`guide:<doc_id>:p<page>:c<chunk>`
- `page`：PDF 物理页码（从 1 开始，不是印刷页码）
- `section`：该页最近的中文/数字标题
- `doc_id/title/publisher/version/license/review_status`

页眉页脚与孤立页码会在切块前清掉。

本仓库实际带的一行业务示例是 `cma-pe-2018`（中国 2018 肺血栓栓塞症指南，36 页）。
导入结果为 **113 chunks**；PDF 在 `.gitignore` 中，仓库只保留本 README、manifest 与
`data/eval/guidelines_retrieval.jsonl`。

## 4. 建索引并评测

```bash
python -m medvlm index --rebuild \
  --kb data/guidelines/kb.jsonl \
  --index-dir data/index/guidelines
```

> 具体参数以 `medvlm index --help` 为准；也可以在 `configs/*.yaml` 中设置
> `rag.kb_path` / `rag.index_dir`，或用 `MEDVLM_RAG_KB_PATH` /
> `MEDVLM_RAG_INDEX_DIR` 覆盖。

检索评测至少要有 **20 条 query**，每条标注 `expected_ids`（可以是一页的
chunk id，也可以是 `doc_id`）：

```bash
python scripts/evaluate_retrieval.py \
  --cases data/eval/guidelines_retrieval.jsonl \
  --kb data/guidelines/kb.jsonl \
  --index data/index/guidelines \
  --out reports/retrieval_guidelines.json
```

## 5. 边界

- **版权**：只导入你确认可用的 PDF；公开仓库只提交 manifest、短引用和统计，
  不提交受版权保护的全文。
- **审核**：`unreviewed` 条目不能在 `/clinic` 里被当成临床指南；需要人工审核后
  改为 `reviewed`。
- **页码**：引用里的 `p.N` 是 PDF 物理页；如果期刊/书籍印刷页码不同，需要在
  manifest 或外部映射中另记。
- **评测**：种子 query 的命中率只是回归，不是医学检索 benchmark；真实评测需要
  医生标注的 query-document 对、去重语料和版本管理。当前 20 条 PE query 只有
  1 份文档，v1 页面级 Hit@1/3/4=0.700/0.950/1.000、MRR=0.8375；不能外推为
  医学检索召回率。
- **不能用的情况**：扫描件无文本层、PDF 页码与印刷页码不一致、指南已过期、
  多版本混在一起，以及没有授权来源的全文；这些都应先人工处理，不要让导入器
  猜。
