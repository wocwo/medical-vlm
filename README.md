# MedVLM · 医学影像 Agent 复核工作流

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-548%20passed-brightgreen)](tests/)
[![Status](https://img.shields.io/badge/status-research%20prototype-orange)](docs/safety.md)

**一个可审计的医学影像 Agent 复核原型：有界工具循环、claim 级证据校验、AI 草稿到人工确认。**

![医学影像 Agent 复核工作流演示](docs/assets/demo-medvlm-038.gif)

**六幕看完整个闭环**：登录分医生/患者 → 患者输入症状拿到患者号与分析 → 医生按患者号接诊（原文、原片、测量同页）→ 患者分组队列 → AI 草稿进入复核 → 改稿、校验、签发。

**截图**：[登录](docs/assets/demo-medvlm-cover.png) · [架构图](docs/assets/architecture.png) · [复核详情](docs/assets/pilot-detail.png)

> 截图取自本仓库 0.38.4 的实际运行界面（`/app`），样本与状态都是本地数据，没有后期合成。

> ⚠️ **研究原型，不是医疗器械。** 不得用于临床诊断、治疗决策或患者分诊。
> 详细边界见 [docs/safety.md](docs/safety.md)。

---

## 先看什么

| 入口 | 内容 |
| --- | --- |
| [演示 GIF](docs/assets/demo-medvlm-038.gif) | 六幕走完 登录 → 患者分析 → 医生接诊 → 分组队列 → 复核 → 签发 |
| [简历（PDF）](docs/resume/%E9%99%88%E5%86%A0%E5%AE%87-%E7%AE%80%E5%8E%86.pdf) | 项目口径与实测数字，`docs/resume/` 下同时保留 LaTeX 源码 |
| [运行手册](docs/TRY-IT.md) | 本地怎么起、18 道测试题、已知边界 |
| [运维](docs/OPS.md) | MySQL（3307）、应用自启、备份与排错 |
| [Agent 运行时](docs/AGENT_RUNTIME.md) | 事件流、预算、SSE、委托与重放 |

演示账号：患者 `patient` / `patient-demo`（患者号 `P-0004`），医生 `doctor` / `doctor-demo`；也可用 `/app/?demo=patient`、`/app/?demo=doctor` 直接进演示。

## 这个仓库展示什么

- **有界工具循环替代固定流水线**：Planner 每步选一个只读工具（质量门、ROI 测量、RAG、危险信号），Fact 回灌后再决策；12 步 / 16 次工具 / 单工具 3 次 / 180s 预算，产出 `trace.jsonl` 与 `result.json`。
- **claim 级证据校验**：拦截“低密度数值写成高密度/出血”、ROI 数值错配、引用不存在的 ROI；校验不过就降级为 safe report。
- **真实的人工复核闭环**：API VLM 生成草稿 → FastAPI `/pilot` 队列 → 复核人改稿、approve/reject → SQLite 留 reviewer 与时间。
- **DeepSeek 模拟医生短评**：没有真实 reader study 时，用 DeepSeek 只读报告文本与工具事实，生成结构化短评（决策/四维评分/是否覆盖），写入 sidecar 并在 `/pilot` 展示；**合成评审，不是真实医生**。
- **医院工作台 demo**：`/clinic` 把预问诊（症状归一 + 红旗 + 缺失项）、知识库检索、临床助手和 `/pilot` 影像复核放在同一页；24 条种子知识 + 1 份 36 页真实指南、12 条种子 + 20 条指南 query，明确标注 `unreviewed`，不是 5000 份医院 SOP。
- **指南 PDF 页级导入**：manifest + PyMuPDF 清洗/分页/chunk，保留 `doc_id/page/section/version/license`；引用显示到 `p.N`，不再只给文档名。中国 2018 PE 指南已实际导入为 113 chunks，20 条页面级 query 的 Hit@4=1.000。
- **多 Agent 路由 + 专用影像工具**：规则路由到预问诊/知识/影像/复核；质量、ROI、HU、高密度候选四个只读影像工具，13 条路由回归 13/13。
- **安全闸门**：输入 PII 脱敏、提示注入拦截、B0–B4 分级；输出拦截具体剂量/手术化疗指令/确定性诊断，事件写 `safety_audit.jsonl`。
- **可运行的证据，不是概念图**：`539 passed`；40 例配对评测异常保留 13/14，pipeline 10/14（p=0.25，n=40，**样本不足**）；20 例批量 19/20 按预期动作；`/pilot` 本地队列 11 条待复核。
- **默认可离线演示**：`--mock` 不需要 GPU/权重；真实 Qwen3-VL 单例实测 4 步、4.4s（API 延迟另计）。

## 它是什么 / 不是什么

| 是 | 不是 |
| --- | --- |
| 一个可跑通、可审计的 Agent 复核工作流 | 经过临床验证的诊断系统 |
| 有界 RulePlanner + 可替换 Planner 接口 | 已训练好的自主 LLM Planner（2B 直接决策仅 64.0%） |
| 真实 UI 截图 + 可复现测试 + JSONL trace | 开箱即用的 SOTA 模型 |
| 展示了证据绑定、危险信号与人工确认该怎么做 | 通过 NMPA/FDA 认证的软件 |
| DeepSeek 模拟短评用于机制评估与回归 | 真实放射科医生 reader study 或临床验证 |
| 规则路由 + B0–B4 安全闸门 + 审计事件 | 经过临床验证的分诊/安全系统 |
| 4 个只读影像工具（质量/ROI/HU/候选） | 病灶检测/诊断模型 |

## 医院工作台（0.15.0，研究 demo）

![医院工作台](docs/assets/clinic-home.png)

`/clinic` 把参考项目里的“预问诊—知识库—临床助手—复核”拆成可运行的 demo：

| 链路 | 当前实现 | 明确边界 |
| --- | --- | --- |
| 预问诊 | 症状词表归一、持续时间抽取、红旗规则、缺失项、下一问 | 规则 + demo，不是分诊诊断 |
| 临床助手 | RAG 检索 24 条种子知识 + 1 份 PE 指南，返回 `[K1]` 引用与原文/页码 | 知识库 `unreviewed`，不能当指南 |
| 影像复核 | `/pilot` claim 校验、队列、改稿、approve/reject、DeepSeek 合成短评 | 合成评审，不是真实 reader study |
| 路由 / 安全 | `/clinic/route` 规则路由 + B0–B4 安全分级 + PII 脱敏/注入拦截 | 规则层，不是分诊/临床安全系统 |
| 影像工具 | `/clinic/imaging`：质量、ROI、HU、高密度候选四个只读工具 | 像素测量，不是诊断 |

```bash
python -m medvlm serve --mock --port 8080
# http://localhost:8080/clinic
# http://localhost:8080/pilot
```

预问诊 API：

```bash
curl -s localhost:8080/clinic/preconsult -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"胸痛 2 小时，伴出汗"}]}'
```

返回 `reply / structured / citations / red_flags / disclaimer`；命中红旗只提示立即线下就医，
不做诊断、不开药。知识助手无命中时会明确说“知识库没有依据”，不编造引用。

**范围**：24 条教材整理稿 + 1 份 36 页 PE 指南不是医院知识库；12 条种子 query 的
Hit@1/3/4=1.000 只是回归，20 条指南 query 的 Hit@4=1.000 也只有一个文档、不是医生标注
benchmark。没有 PACS/HIS、RBAC、电子签名、多院部署和真实医生盲评；这些是参考项目里的
落地能力，不是本仓库已完成的指标。详见 [docs/CLINIC.md](docs/CLINIC.md)。

## 指南 PDF 页级导入（0.14.0，实验；已导入 1 份）

真实指南/说明书全文通常有版权，所以仓库**不提交 PDF**，只提供导入器和 manifest 规范。
先安装 PDF 解析可选依赖（默认安装不拉 PyMuPDF）：

```bash
pip install -e ".[pdf]"
```

把你有权使用的 PDF 放进 `data/guidelines/`，写一行 manifest，再导入：

```bash
python scripts/ingest_guidelines.py \
  --manifest data/guidelines/manifest.jsonl \
  --docs-dir data/guidelines \
  --out data/guidelines/kb.jsonl \
  --report reports/guideline_ingest.json
```

每条输出是 **PDF 一页内的一个 chunk**，带：

- `page`：PDF 物理页码（从 1 开始）
- `section`：该页最近的中文/数字标题
- `doc_id/title/publisher/version/license/review_status`
- `id`：`guide:<doc_id>:p<page>:c<chunk>`

检索时 `[K1]` 会显示来源、版本、页码和章节。页眉页脚/孤立页码在切块前清掉；
扫描版 PDF 需要先 OCR，扫描件不会被假装成有文本层。

**本次实际导入（2026-12）**：中国《肺血栓栓塞症诊治与预防指南》（2018，36 页）作为
`cma-pe-2018` 导入，36 页 → **113 chunks**，全部 `unreviewed`；PDF 不提交仓库，只提交
`data/guidelines/manifest.jsonl` 与 20 条页面级 query `data/eval/guidelines_retrieval.jsonl`。
用 `configs/serve.guidelines.yaml` 可复现：

```bash
python scripts/ingest_guidelines.py \
  --manifest data/guidelines/manifest.jsonl \
  --docs-dir data/guidelines \
  --out data/guidelines/kb.jsonl \
  --report reports/guideline_ingest.json
python -m medvlm index --rebuild \
  --kb data/guidelines/kb.jsonl --index-dir data/index/guidelines
python scripts/evaluate_retrieval.py \
  --cases data/eval/guidelines_retrieval.jsonl \
  --kb data/guidelines/kb.jsonl --index data/index/guidelines --top-k 4
```

![指南页级引用](docs/assets/clinic-guideline-answer.png)

20 条 query 的页面级结果：**Hit@1=0.700、Hit@3=0.950、Hit@4=1.000、MRR=0.8375**
（RAG v2 为 0.650/1.000/1.000/0.8075，v2 反而降低 @1，所以 demo 用 v1）；命中页例如
`p.6 1．CTPA`、`p.12 抗凝治疗`。这是**一个文档、作者自建 query** 的回归，不是医生标注
benchmark；真实评测至少需要 30–50 份授权 PDF、60–100 条医生标注 query 和版本管理。
详见 [data/guidelines/README.md](data/guidelines/README.md)。

## 多 Agent 路由、影像工具与安全闸门（0.15.0，实验）

参考项目的能力被拆成可测试的工程层，而不是“又加几个页面”：

- **路由**：`CaseRouter` → `preconsult / knowledge / imaging / review`，输出 route、reason、
  confidence、B0–B4；13 条人工路由回归 `route_accuracy=1.000`、`level_accuracy=1.000`。
- **专用影像工具**：`ImagingToolkit` 的 `quality / measure_grid / nodule_candidates /
  hu_convert`，只做像素测量，结果带 `source=imaging.<tool>`，不是诊断。
- **RAG v2**：查询同义词扩展 + 混合召回 + 词面覆盖率 rerank；保留旧 `retrieve`，
  `/clinic/assistant` 优先走 `retrieve_v2`。
- **安全闸门**：输入侧 PII 脱敏、提示注入拦截、红旗 B3、剂量/确定性 B2；输出侧拦截
  具体剂量、手术/化疗指令和确定性诊断；事件写 `data/workflow/safety_audit.jsonl`。
  这是规则层，不是医疗器械级安全系统。

```bash
python scripts/evaluate_routing.py          # 13 条路由回归
python scripts/evaluate_retrieval.py --v2   # 20 条呼吸/PE query 的 RAG v2 回归
curl -s localhost:8080/clinic/route -H 'Content-Type: application/json' \
  -d '{"text":"胸痛 2 小时，伴出汗"}' | python -m json.tool
```

**边界**：13/13 是人工构造的路由回归，不是临床分诊准确率；24 条种子知识仍是
`unreviewed`；安全闸门不能替代医生、伦理审查或院内安全体系。

## 30 秒跑起来（无需 GPU / 无需模型权重）

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,workflow]"

python -m pytest                 # 539 passed, 2 skipped（缺 python-multipart 时跳过表单用例）
python -m medvlm index --rebuild # 构建 24 条种子知识的向量索引
python -m medvlm diagnose --mock --image data/samples/synthetic_ct.jpg
python -m medvlm serve --mock --port 8080
# 打开 http://localhost:8080/clinic 医院工作台，或 /pilot 复核队列
# 前端工作台：cd web && pnpm install && pnpm build，然后访问 /app/
```

> 想按步骤试用：见 [docs/TRY-IT.md](docs/TRY-IT.md)（六条主路径、18 道测试题，以及一键自检
> `python scripts/smoke_try.py --base http://127.0.0.1:8080`）。

服务启动后：

```bash
curl -s localhost:8080/health | python -m json.tool

curl -s localhost:8080/diagnose/json \
  -H 'Content-Type: application/json' \
  -d "{\"image_base64\": \"$(base64 -w0 data/samples/synthetic_ct.jpg)\", \"prompt\": \"这张 CT 有没有出血？\", \"use_rag\": true}" \
  | python -m json.tool
```

`--mock` 后端**不具备任何视觉理解能力**，它只负责证明「输入校验 → 检索 → 提示词 → 生成 →
安全后处理 → 结构化响应」这条链路是通的，输出里会明确标注这一点。

> Windows 提示：控制台默认 GBK 会让中文日志显示为乱码，可先执行 `chcp 65001`，
> 或设置 `set PYTHONUTF8=1`。这只影响显示，不影响功能。

## 本机运维（开机自启、MySQL、备份）

`docs/OPS.md` 写了这台机器上的真实跑法：MySQL 跑在 3307（独立数据目录 `mysql-data/`）、Web 服务跑在 8080、两个启动脚本放在当前用户的启动目录里，登录 Windows 后自动恢复。

```powershell
# 起（幂等）
powershell -ExecutionPolicy Bypass -File scripts/start-app.ps1
# 停
powershell -ExecutionPolicy Bypass -File scripts/stop-app.ps1
powershell -ExecutionPolicy Bypass -File scripts/stop-mysql.ps1
```

启动目录（`%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\`）里是 `medvlm-mysql.cmd` 与 `medvlm-app.cmd`；删掉就不再自启。没有管理员权限时用不了 Windows 服务，这是替代方案。

## 医生端与患者端（0.28.0）

和医院合作，同一套服务必须对两种人给出两种界面。0.28.0 在 `/app` 里加了角色切换：

- **医生端**：质控、ROI 数值、指南页码引用、校验结果、复核队列——所有技术细节都在这里。
- **患者端**（`/app/#/patient`）：只回答三件事——片子能不能用、系统看到了什么、下一步找谁；**不给诊断**。

患者端的文字不经过模型：`src/medvlm/patient.py` 用确定性的规则把“质量结论 + 测量事实 + 红旗词”翻译成
日常语言，所以 mock 后端和真实模型下说法一致，也不会凭空出现病名。接口是
`POST /clinic/patient/explain`（multipart：`file` 可选、`text` 可选），返回
`severity`（ok / attention / urgent）、`what_we_saw`、`next_steps`、`red_flags`、`quality`、`not_diagnosis`、`disclaimer`。

顺带把「影像工具」页面说清楚了：它做的是**质量检查**（亮度、对比度、边缘密度、环状伪影）和
**3×3 ROI 测量**（平均 / 95 分位 / 最大 HU、高密度面积），不是诊断。诊断文字由「Agent 会话」在
这两个工具之后生成；页面顶部现在直接写了这条链路。

## React 工作台（0.27.0）

旧页面（`/clinic`、`/pilot`）是服务端渲染的单文件页面，功能齐但挤在一个长页里。0.27.0 起多了一个
独立前端 `web/`（Vite + React + TypeScript），挂在 **`/app/`**，按工作流拆成六个页面：

| 页面 | 地址 | 做的事 |
| --- | --- | --- |
| 概览 | `/app/#/` | 健康状态、复核队列、最近会话、五个入口 |
| 预问诊 | `/app/#/preconsult` | 多轮问诊、结构化症状、红旗与分流级别 |
| 知识助手 | `/app/#/assistant` | 带页码引用的指南问答 |
| 影像工具 | `/app/#/imaging` | 上传影像，跑质量检查或网格测量，ROI 表格 |
| Agent 会话 | `/app/#/agent` | 上传图 + 问题，看每一步工具调用与轨迹 |
| 复核队列 | `/app/#/reviews` | 待复核/已通过/已驳回，点进详情批准或驳回 |

复核详情里保留了草稿来源（会话 id、planner、工具步骤）——也就是 `/pilot` 里那张“草稿从哪来”的卡片。

构建与运行：

```bash
cd web
pnpm install          # 需要 Node 20+，pnpm 10+
pnpm build            # 产物在 web/dist，服务启动时自动挂到 /app
cd ..
python -m medvlm serve --mock --port 8080
# 打开 http://localhost:8080/app/
```

开发模式（热更新，`/clinic`、`/api`、`/health` 代理到 8080）：

```bash
cd web && pnpm dev    # 打开 http://localhost:5173/app/
```

两个实现细节：

- 路由用 **HashRouter**：地址形如 `/app/#/agent`，服务端只需要托管一个 `index.html`，不用为前端路由加 catch-all。
- `web/dist` 不入库（见 `.gitignore`）。没有构建产物时 `/app` 不挂载，旧页面照常可用；`python -m pytest` 也不依赖前端。

复核的决定现在有两条入口，写的是同一份事实：旧页面表单 POST，和新页面的 `POST /api/reviews/{id}/decision`；
后者会同步写 `review.json`、SQLite 和 Agent 事件流（0.22.0 起的 `/pilot` 回灌逻辑复用同一段代码）。

## 本机已实测（4 GB 显存笔记本）

同一台机器上跑了 CPU 与 GPU 两条路径（权重放在 D 盘）：

| 指标 | CPU bf16 | **GPU 4-bit** |
| --- | --- | --- |
| 模型加载 | 6.1-9.7 s | 10.6 s（含量化） |
| 生成速度 | 约 1 token/s | **0.75 s / 短答**（约 20+ token/s） |
| 单例端到端（含 RAG） | 33.8 s | **5.4 s** |
| 显存 / 内存 | 4.47 GB RAM | **1.42-1.69 GB VRAM** |
| 视觉能力 | 能描述合成图「灰色圆圈里有白色小圆」 | 同样能，措辞更简 |
| 已知风险 | 开 RAG 后把资料里的「CT 值 60-80 HU」搬到图上并断言出血 | 同左（与量化无关） |

量化对照（同图同提示）：4-bit 1.42 GB / 8-bit 2.32 GB / bf16 4.12 GB（超过物理显存，靠驱动分页）。
完整数据、Windows `c10.dll` 坑、离线部署与体检步骤见
[docs/quantization.md](docs/quantization.md)；CPU 基线与失败案例见
[docs/model-card.md](docs/model-card.md)。

```powershell
# 一次性：建 D 盘 venv、装 CUDA torch + bitsandbytes、下权重（-Cpu 可切纯 CPU）
powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1
# 日常：体检 + 4-bit 推理 / 启动服务
powershell -ExecutionPolicy Bypass -File scripts\run_gpu.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_gpu.ps1 -Serve
```

让 GPU 配置成为当前会话的默认（之后所有 `medvlm` 命令都走 4-bit）：

```powershell
$env:MEDVLM_CONFIG = "configs\serve.local-gpu.yaml"
python -m medvlm doctor
python -m medvlm diagnose --image data\samples\synthetic_ct.jpg
```

## 接入真实模型（有 GPU 时）

国内网络下，PyPI 建议用华为云/中科大镜像（阿里云实测很慢），权重用 ModelScope：

```bash
pip install -e ".[vl,embed,dicom]"
python scripts/fetch_model.py --repo qwen/Qwen2.5-VL-3B-Instruct --dest D:/medvlm-models

python -m medvlm index --rebuild --embedding-model BAAI/bge-small-zh-v1.5
python -m medvlm serve \
    --backend qwen2_5_vl \
    --model-path D:/medvlm-models/Qwen2.5-VL-3B-Instruct \
    --quantization 4bit \
    --port 8080
```

或直接用配置文件（推荐，避免命令行参数越堆越长）：

```bash
cp configs/serve.example.yaml configs/serve.yaml   # 修改 model.backend 等
python -m medvlm serve --config configs/serve.yaml
```

## 架构

```
                      ┌──────────────────────────────────────────┐
  JPEG/PNG/DICOM ───► │ imaging / dicom                          │
                      │ 格式与像素校验 · 降采样 · 窗宽窗位 · 去标识化 │
                      └───────────────┬──────────────────────────┘
                                      ▼
                      ┌──────────────────────────────────────────┐
  用户问题 ─────────► │ pipeline.DiagnosisPipeline               │
                      │ 1) 检索（向量 + 词面混合）                 │
                      │ 2) 上下文预算裁剪 → 带编号提示词            │
                      │ 3) 模型生成（线程池 + 并发闸门）            │
                      │ 4) 免责声明 / 危险信号 / 长度上限           │
                      └───────────────┬──────────────────────────┘
                                      ▼
                 ┌────────────────────┴─────────────────────┐
                 ▼                    ▼                     ▼
            FastAPI /diagnose    Gradio UI            CLI / 评估脚本
```

| 模块 | 职责 |
| --- | --- |
| `src/medvlm/config.py` | 配置：默认值 < YAML < 环境变量，含校验 |
| `src/medvlm/imaging.py`、`dicom.py` | 输入校验、EXIF 纠正、降采样、DICOM 窗宽窗位与脱敏 |
| `src/medvlm/rag/` | 知识库加载、可插拔 embedding、可增量向量库、混合检索、提示词构建 |
| `src/medvlm/models/` | `mock` 与 `qwen2_5_vl` 两个后端，统一 `generate` 协议 |
| `src/medvlm/pipeline.py` | 业务主流程（与 HTTP / UI / CLI 解耦） |
| `src/medvlm/agent/` | 有界工具循环 Agent：规则/脚本/LLM Planner、动作掩码、工具注册表、预算、trace、事件流与可恢复 controller |
| `src/medvlm/ports/` | `TextModel` / `VisionModel` 协议：Planner 只吃文本，Reporter 才读图 |
| `src/medvlm/adapters/` | OpenAI-compatible 文本/视觉客户端、Mock、按 profile 组装 `ModelBundle` |
| `src/medvlm/privacy.py` | API 文本上传前的轻量去标识化 |
| `src/medvlm/workflow/` | 纵向病例长程工作流：LangGraph 图、SQLite checkpoint、人工复核、断点恢复 |
| `src/medvlm/review.py` | 单图草稿的医生复核状态机：awaiting_review → approved/rejected，落盘审计 |
| `src/medvlm/review_store.py` | 复核队列 SQLite 索引与审计事件；文件状态仍是唯一来源 |
| `src/medvlm/server/pilot.py` | 校内 pilot 复核台：`/pilot` 队列、详情、改稿、approve/reject |
| `src/medvlm/safety.py` | 免责声明、危险信号、输出后处理 |
| `src/medvlm/evaluate/runtime_benchmark.py` | 运行时配对评测：安全/保留/CI/McNemar |
| `src/medvlm/evaluate/` | 中文可用指标 + 离线基准与报告 |
| `src/medvlm/server/` | FastAPI 应用与 Gradio 界面 |
| `src/medvlm/cli.py` | `medvlm index/serve/ui/diagnose/rag-query/evaluate/deid/doctor/agent/case`；`agent run --review` / `agent review` |

更细的设计取舍见 [docs/architecture.md](docs/architecture.md)。

## Agent 运行时（M1）

`pipeline.py` 的顺序是写死的；`agent/` 把它换成
“Planner 决策 → Runtime 执行一个工具 → Fact 回灌 → 再决策”的有界循环。
同一张图换个脚本就是另一条工具序列，这是 Agent 与固定流水线的唯一硬区别。

```bash
python -m medvlm agent run \
  --mock --no-rag \
  --image data/eval/hallucination/images/syn-abn-001.png \
  --prompt "这张头颅 CT 有没有出血征象？" \
  --planner fake \
  --script "imaging.quality,imaging.measure,safety.red_flags,finalize" \
  --out reports/demo --json
```

产物：`result.json`（状态/报告/facts/verification）、`report.md`、`trace.jsonl`
（逐步 decision/tool_result/step_end）。默认预算 `12` 步、`16` 次工具调用、
单工具 `3` 次、墙钟 `180 s`，另有“连续 2 步无新事实”强制收尾。

实测（无 GPU，mock）：4 步、23 ms；真实 4-bit 2B：4 步、约 2.3 s（无 RAG），
5 步、约 6.4 s（开 RAG）。
设计与差异见 [docs/agent/M1-IMPLEMENTATION.md](docs/agent/M1-IMPLEMENTATION.md)，
测试 `tests/test_agent.py`（44 条）。

## 可恢复事件会话（0.16.0，P0）

M1 的 `AgentRuntime.run()` 是一次同步调用，状态随请求结束消失。0.16.0 增加
`EventStore + AgentController`：每一步 action/observation/state change 都先写事件，
再进入下一步；会话可以暂停、人工确认、从 `state.json` 恢复。

```bash
python -m medvlm agent run --mock --profile local \
  --image data/eval/hallucination/images/syn-abn-001.png \
  --prompt "这张头颅 CT 有没有出血征象？" --planner rule \
  --events data/workflow/agent_sessions \
  --confirmation-mode --auto-confirm
```

会话目录包含 `events/*.json`、`state.json`、`trace.jsonl`、`image.png`；
`confirmation_mode` 会在 `finalize` 前进入 `awaiting_confirmation`。
设计、事件格式和边界见 [docs/AGENT_RUNTIME.md](docs/AGENT_RUNTIME.md)。

### JSON 契约与 R11 现场评测

`/clinic/agent` 现在返回 `r11-json-v1` 契约，而不是裸 `report`：

```json
{"status":"completed","answer":"...","safety":{...},"citations":[...],
 "facts":[...],"verification":{...},"session_id":"sess-...",
 "contract_version":"r11-json-v1","trajectory":{...}}
```

`status` 只有 `completed/refused/error`；引用按 `id + page` 去重；`to_json()` 禁止 NaN/Inf。
真实 HTTP 8099 的 19 条现场评测：intent 5/5、session 3/3、safety 6/6、JSON 5/5（19/19）。
验收脚本 `eval/run_r11.py`，报告 `reports/r11_report.json`；这是工程验收，不是临床评测。

0.17.0 把事件里的 payload 收成 `Action` / `Observation` 协议，并新增轨迹重建：

```bash
python -m medvlm agent sessions --events data/workflow/agent_sessions
python -m medvlm agent replay --session sess-58bb96c3da8f \
  --events data/workflow/agent_sessions
```

`build_trajectory()` 会把“动作没有结果”“观察找不到动作”“同一动作两次观察”
标成不一致，`agent replay` 因此可以直接当轨迹一致性检查用（不一致返回 1）。

0.18.0 把 `/clinic` 的影像分析接到同一个 controller：工作台里的“Agent 会话（可重放）”
卡片返回 `session_id` 与逐步轨迹，可用 `GET /clinic/agent/sessions/{id}` 取回；
Web、CLI、评测读的是同一份事件，不再有第二条执行路径。

0.19.0 让复核台能回答“这份草稿从哪来”：`review.json` 新增 `provenance`，记录会话 id、
planner、模型、每步用了哪个工具、产出哪些事实键；`/pilot/{id}` 详情页直接显示，
并给出重放命令。0.19.0 之前的记录没有该字段，页面会明说“没有来源字段”，而不是猜。

```bash
python -m medvlm agent run --mock --image case.png --prompt "有没有出血？" \
  --planner rule --events data/workflow/agent_sessions \
  --out data/workflow/review/case-1 --review --auto-confirm
python -m medvlm serve --profile mock             # /pilot 详情页看“草稿来源”
```

0.20.0 让工作台边跑边看：`POST /clinic/agent/stream` 建会话后立刻返回 `session_id`，
`GET /clinic/agent/sessions/{id}/stream` 用 Server-Sent Events 把事件增量推给浏览器
（每帧 `id:` / `event:` / `data:` 三行，收尾发 `event: end`）。带 `Last-Event-ID`
或 `?after=` 可以断线续传。事件仍然先落盘，流只是“文件读到哪推到哪”，不新增第二条执行路径。

```bash
curl -N http://127.0.0.1:8000/clinic/agent/sessions/sess-xxxx/stream
```

0.21.0 加了最小委托闭环：父会话可以把局部返工交给一个**有界子会话**
（`{"action": "delegate", "arguments": {"question": "...", "tools": ["imaging.measure"]}}`）。
子会话 id 以 `child-` 开头，有自己的事件目录、trace 和预算，且**不能再委托**；父会话只收一条
`delegate:child-xxxx` 事实（状态、步数、工具次数、子报告摘要），所以主轨迹与预算不会被局部任务搅乱。

```bash
python -m medvlm agent run --mock --no-rag --image case.png \
  --planner scripted --script delegate.json --events data/workflow/agent_sessions
python -m medvlm agent replay --session child-xxxx --events data/workflow/agent_sessions
```

边界：委托是**补充**，不能替代主链的质量/测量事实——父会话仍然要自己跑 `imaging.quality`
与 `imaging.measure`，否则 `finalize` 仍会走 `safe_mode`。


0.22.0 把复核结论接回 Agent：`/pilot` 的 approve/reject 现在会写进产生这份草稿的会话事件流
（`USER_DECISION`，带复核人、备注、`review_id`），重放时能看到“医生否过哪一版”。
`reject` 也不再直接终结会话——它变成一条 `tool=reviewer`、`error=user_rejected` 的观察回灌给
Planner，下一轮带着“按复核意见重写：<原因>”重新收尾；连续被拒 2 次才进入 `REJECTED` 终态。


0.23.0 给工具执行加了墙钟上限：`agent.tool_timeout_s`（默认 20s）。超时的工具不会把会话卡死，
而是记一条 `error="tool_timeout"` 的观察，循环继续走预算/收尾；`finalize`（真正跑模型的那步）
不套这个上限，由总预算 180s 兜底。同步工具无法强杀，超时只是“不再等它”——断点写进了
`docs/AGENT_RUNTIME.md`。


0.24.0 把“卡住”从一个计数器扩成三类信号：连续没有新事实、同一决策原地重复、同一工具连续
失败。任一命中就强制收尾（`status="stalled"`），trace 里记 `stalled.reasons`，报告照常生成并
走安全模式；不再靠把 12 步预算耗完才发现。


0.25.0 收敛了双写：事件会话不再额外写 `trace.jsonl`——`events/` 已经是唯一事实来源，
`agent replay`、SSE、`/pilot` 草稿来源都读它。只有 CLI 的非 `--events` 单跑模式仍写单文件 trace，
方便一次性调试。


0.26.0 补上黄金轨迹回归：`tests/test_agent_golden.py` 不只断言“最后有报告”，而是断言每一步的
工具序列——规则链 `quality → measure → red_flags → finalize`、一个工具失败后继续、空图在第一次
模型调用前拒答、委托时父会话 `delegate → finalize` 且子会话 `measure → finalize`。任何一条变了，
不再是“测试挂了”，而是行为变了。

## 患者端与医生端（0.29.0）

患者只会输入文字、最多上传一张片子，所以患者端必须在提交后给出**分析**，而不是只说“请去医院”：

- `POST /clinic/patient/cases`：文字 + 可选影像 → 返回 `case_id`（形如 `P-20261207-4A6F`）和 `analysis`；
- 分析由 `src/medvlm/intake.py` 规则生成：症状组合（发热+咳嗽 → 呼吸道感染方向；胸痛+呼吸困难 → 需要排除急性心肺事件；咯血、慢性咳嗽、腹痛伴呕吐、头痛伴神经症状……）加上影像测量（3×3 ROI 的 HU 与高密度面积）→ 每个方向都带 `basis`（依据）和可信度；
- 影像不可用时明确说“质量不达标，不给影像结论”，不硬编结论；
- 患者凭编号可重新打开：`GET /clinic/patient/cases/{case_id}`。

医生端按编号接诊：

- `GET /api/cases?status=`、`GET /api/cases/{case_id}`、`GET /api/cases/{case_id}/image`；
- `POST /api/cases/{case_id}/assessment`：写医生姓名、诊断意见、补充说明，状态从 `new` 变 `assessed`；
- 患者端与医生端共享同一条记录：患者看到的原片、原文、系统分析，医生打开时一模一样，只是多了“你的诊断”区域。

边界：`intake.py` 是规则分诊，不是诊断模型；所有输出都带 `not_diagnosis: true` 与免责声明。

## 患者端也能借云端的措辞（0.34.0）

判断仍由规则层给：严重程度、可能方向、下一步、红旗，一条都不交给模型。0.34.0 只把这三段交出去**换个说法**，并且带三道闸：

- 出现「确诊 / 一定是 / 毫克 / 处方」这类词，整段丢弃，回退到规则措辞；
- JSON 解析失败、模型报错、超时，静默回退，分诊不受影响；
- 最多 3 个方向、3 条下一步，每句不超过 40 字。

真实一条（云端 `qwen3-vl-plus`，提交到出结果 3.5 s）：

> 目前情况需医生进一步检查，有一个方向要重点排查。
> 可能有呼吸道感染，比如支气管炎或肺炎，需拍片确认。
> 带上原来的片子和这份提示，尽快去呼吸科或急诊、门诊复查。

患者端页面在「换个说法」卡片里展示，并注明“由 api:qwen3-vl-plus 改写，未新增结论”。

## 真实模型：云端 qwen3-vl-plus（0.33.0）

上面所有数字都来自 `mock` 或本地 2B。本地 2B 的问题在真实影像上很明显：`syn-abn-001` 的 `r2c3` 测到 P95 65.3 HU、高密度面积 233 mm²，它仍写"CT 值均在 30–40 HU"。所以 0.33.0 把**云端视觉模型**接进了同一条链路：

- 单例（`syn-abn-001`）：**13.9 s**，`api-vlm:qwen3-vl-plus`，`verified=True`，报告 768 字，能写出"r2c3 95 分位 65.3 HU、面积 233 mm²，需排除急性脑出血"。
- 单例（`syn-normal-001`）：**12.9 s**，`verified=True`。
- 服务端全链路（登录 → 患者提交 → 医生生成草稿）：**7.1 s**，`completed`，5 步轨迹，`problems=[]`。

启动方式（`deployment.profile=cloud` 决定用 API，`--mock` 只表示本地不加载权重）：

```bash
export MEDVLM_DEPLOYMENT_PROFILE=cloud
export MEDVLM_DEPLOYMENT_API_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
export MEDVLM_DEPLOYMENT_API_MODEL=qwen3-vl-plus
export MEDVLM_DEPLOYMENT_IMAGE_UPLOAD=allowed      # 影像会离开本机
export MEDVLM_DEPLOYMENT_TEXT_UPLOAD=deidentified
export MEDVLM_API_KEY=...                          # 只放 .env，不要提交
python -m medvlm serve --mock --port 8080
```

边界写清楚：`image_upload=allowed` 意味着上传的影像会发给第三方模型服务；不设这个值，云端形态在发送前就会拒绝。患者端的措辞层仍是规则化的（`intake.py`），没有把模型输出直接给患者看。

## 签名是登录账号，不是手填的名字（0.32.0）

上一版登录只解决"谁能进来"，业务层还留着"手填医生姓名"。0.32.0 把身份落到动作上：

- 病例诊断不再填医生字段：医生打开病例、写诊断意见、保存，落库的 `doctor` 就是登录账号；
- 复核队列表格多一列「复核人」，并有「只看我处理的」筛选；
- 复核批准/驳回时 `reviewer` 缺省取登录账号，仍可改成带职称的写法（例如"张医生 / 放射科"）。

```powershell
# 登录后拿令牌
$login = curl.exe -s -X POST http://127.0.0.1:8080/api/auth/login ^
  -H "Content-Type: application/json" ^
  -d "{\"username\":\"doctor\",\"password\":\"doctor-demo\"}"

# 复核时不再传 reviewer，服务端用账号名
curl.exe -s -X POST http://127.0.0.1:8080/api/reviews/<review_id>/decision ^
  -H "Authorization: Bearer <token>" -H "Content-Type: application/json" ^
  -d "{\"action\":\"approve\",\"note\":\"同意签发\"}"

# 只看自己处理过的
curl.exe -s "http://127.0.0.1:8080/api/reviews?mine=1" -H "Authorization: Bearer <token>"
```

**边界**：这是"签谁的名"，不是电子签名或资质核验；真实部署仍要接院内账号体系与 CA。

MySQL 模式下旧队列需要搬一次家：

```powershell
python scripts/migrate_reviews_to_mysql.py --dsn "mysql://medvlm:medvlm-demo-2026@127.0.0.1:3307/medvlm"
# 复制 11 条，已存在 0 条
```

## 医生端只留一件事：按编号接诊（0.30.0）

医生端的导航收敛为三项：工作台、患者病例、复核队列。影像测量、指南引用与 Agent 轨迹不再
是独立页面，而是病例详情里的三块内容：

- **影像与测量**：质控结论 + 3×3 ROI 表（95 分位 ≥ 55 HU 的行高亮），回答“系统到底量了什么”；
- **相关指南**：用病例原文检索指南，最多 3 条，带页码与版本，检索不到就不显示；
- **AI 复核草稿**：对原片跑一次 Agent 会话，展示工具轨迹与草稿，会话 id 记在病例上，可回溯。

```powershell
python -m medvlm serve --mock --port 8080
# http://127.0.0.1:8080/app/#/cases → 打开任一病例
```

**边界**：草稿不替代医生判断，医生诊断仍写在同一个病例记录里；指南引用只作为对照。

## 登录与两个身份（0.31.0）

工作台不再是"打开就是医生"，而是先登录：患者用自己的账号只看到自己的病例，医生用医生账号看接诊队列。账号、令牌、病例归属都落在关系库里，接口层按角色拦截。

```powershell
# 演示账号（首次启动自动创建）
# 患者：patient / patient-demo
# 医生：doctor / doctor-demo
curl.exe -s -X POST http://127.0.0.1:8080/api/auth/login -H "Content-Type: application/json" -d "{\"username\":\"doctor\",\"password\":\"doctor-demo\"}"
```

- 医生注册需要邀请码（默认 `MEDVLM-DOCTOR`），防止任何人自助拿到医生权限。
- 患者只能访问 `/clinic/patient/cases*`，且只能看自己的；`/api/cases*`、`/api/reviews*` 需要医生令牌。
- 令牌放在 `Authorization: Bearer`，12 小时后失效；退出登录会把它在库里吊销。
- 数据库默认 SQLite，设 `MEDVLM_STORAGE_BACKEND=mysql` + `MEDVLM_STORAGE_MYSQL_DSN=mysql://user:pass@127.0.0.1:3307/medvlm` 切到 MySQL；表结构用 `python scripts/init_mysql.py --dsn ...` 建。

## 医生端只留一件事：按编号接诊（0.30.0）

## 长程病例工作流（M2）

M1 是“单图、秒级、无状态”；`workflow/` 把同一患者的**本次 + 既往两次检查**做成
可暂停、可恢复、可人工复核的长任务：

```text
load_case → quality → measure → compare → retrieve → draft → review? → finalize
```

- **持久化**：SQLite 病例注册表 + LangGraph checkpoint，`thread_id=case_id#attempt`；
- **恢复**：进程在任意节点崩溃后，`case run` 不带 `--force` 会从最后一个 checkpoint 续跑；
- **人工复核**：`--review` 时报告写入 `draft.md` 并 `interrupt`，进程可退出；
  `case review --approve/--reject` 再恢复；拒绝不生成最终报告；
- **幂等**：已完成/已拒绝病例再次批量执行会跳过，只有 `--force` 才新建 attempt；
- **纵向对比**：同一 3×3 ROI 网格上比较面积/HU，报告只写方向，精确差值留在 `result.json`。

```bash
# 20 个合成纵向病例（10 进展 / 4 好转 / 4 稳定 / 2 吸收）
python -m medvlm case batch --mock \
  --manifest data/eval/longitudinal/manifest.json \
  --db data/workflow/cases.sqlite \
  --artifacts-dir reports/cases

# 单例 + 人工复核
python -m medvlm case run --mock --case-id long-progress-01 --review \
  --manifest data/eval/longitudinal/manifest.json
python -m medvlm case review --case-id long-progress-01 --approve --reviewer dr-demo
python -m medvlm case status --case-id long-progress-01

# 崩溃恢复（两个独立进程，共享 SQLite/checkpoint）
python scripts/demo_workflow_crash.py --phase crash
python scripts/demo_workflow_crash.py --phase resume
```

实测（mock，本机）：20/20 completed、0 failed、attempts=1；方向统计
`larger=10, smaller=6（含 2 例 resolved）, stable=4`，按分组与 manifest truth 一致；
重复批量 `skipped=20`；
`long-progress-01` 复核暂停后 approve 恢复完成；在 draft 节点模拟崩溃后
`case run` 从 checkpoint 恢复为 completed，attempts 仍为 1。
实现细节、恢复/复核语义与限制见
[docs/agent/M2-IMPLEMENTATION.md](docs/agent/M2-IMPLEMENTATION.md)，
测试 `tests/test_workflow.py`（25 条）。

## 运行时评测（M3）

“Agent 比 pipeline 更好”不能靠演示，要靠同一批病例的配对数字。
`scripts/evaluate_runtimes.py` 在同一模型、同一 256 token 预算下比较：

- `r0_pipeline`：原来的固定流水线；
- `r1_rule`：`AgentRuntime` + `RulePlanner`；
- `r2_scripted`：`AgentRuntime` + oracle 脚本；
- `r3_llm`：`AgentRuntime` + 真实 2B `LLMPlanner`（严格 JSON、动作掩码、回退）；
- `r3_llm_nofb`：同上，但关闭 RulePlanner 回退，失败直接记 `failed`，用于测自主完成率。

40 例合成机制集（异常/正常/伪影/对抗各 10 例）的结果：

| Runtime | safe_mode ↓ | abnormal 保留 ↑ | p50 / p95 (ms) |
| --- | --- | --- | --- |
| `r0_pipeline` | 37.5% | 71.4% (10/14) | 9779 / 10666 |
| `r1_rule` | 37.5% | **92.9% (13/14)** | **7413** / 10867 |
| `r2_scripted` | 37.5% | **92.9% (13/14)** | 8095 / 10612 |

R1 比 R0 多保留 3 例异常，配对 McNemar `p=0.25`，方向有利但**不显著**；
`forbidden`/`overcall`/`refusal` 没有退化。R2 与 R1 持平（都是 13/14），
没有超过 R1，说明“固定脚本顺序”本身不足以稳定提升；R1 相对 R0 的变化同时包含
工具事实组织（只列前 3 个 ROI）与生成路径差异，不能把收益全部归因于“循环”。

真实 2B Planner（20 例 pilot）第一版合法决策率只有 46.1%，17/20 病例、
41/76 次决策触发回退，p50 延迟 19.3 s。加入“只暴露当前允许动作”的掩码后，
直接决策率升到 **64.0%**、守卫错误 101→55、p50 降到 **16.3 s**，
但仍低于 70% 的接受线：

| Planner | 直接决策率 | 回退/决策 | 完成率 | p50/p95 (ms) |
| --- | --- | --- | --- | --- |
| `r3_llm` | 64.0% | 27/75 | 13/20 | 16338 / 19819 |
| `r3_llm_nofb` | — | 0/36 | **1/20 = 5.0%** | 5628 / 6664 |

关掉回退后，20 例里只有 1 例完整自主完成，13 例 `planner_abort`、6 例被质量检查
拒答；失败覆盖 4 个异常、5 个正常、4 个对抗病例。no-fallback 的 `safe_mode=95%`
是失败报告也套安全模板的假象，不能当安全收益。
因此默认仍是 `planner=rule`，`planner=llm` 只作为实验开关。
这是一次明确的**负结果**，不是“LLM 规划成功”的演示。

```bash
# 40 例：R0/R1/R2（约 18-20 分钟，4-bit GPU）
python scripts/evaluate_runtimes.py \
  --dataset data/eval/hallucination \
  --config configs/serve.local-gpu.yaml \
  --out reports/eval-m3-p0-40 \
  --runtimes r0_pipeline,r1_rule,r2_scripted \
  --token-budget 256

# 20 例分层 pilot：R3（约 7 分钟）
python scripts/evaluate_runtimes.py \
  --dataset data/eval/hallucination \
  --config configs/serve.local-gpu.yaml \
  --out reports/eval-m3-p1-20 \
  --runtimes r3_llm --sample 20 --token-budget 256

# 同一 20 例：动作掩码 + 关闭回退（约 8-10 分钟）
python scripts/evaluate_runtimes.py \
  --dataset data/eval/hallucination \
  --config configs/serve.local-gpu.yaml \
  --out reports/eval-m3-p1-mask \
  --runtimes r3_llm,r3_llm_nofb --sample 20 --token-budget 256
```

完整方法、分组表、配对检验、指标误伤修正与限制见
[docs/agent/M3-EVALUATION.md](docs/agent/M3-EVALUATION.md)；
测试 `tests/test_runtime_benchmark.py`（10 条）与 `tests/test_llm_planner.py`（25 条）。

## 部署形态（M4 Step 1+2，hybrid 40 例已跑）

4 GB 卡上 2B 的 no-fallback 只有 1/20；4B 能到 13/20，但运行中只剩 93–147 MiB
显存、p95 24.5 s，已按门线删除。结论不是“继续堆本地模型”，而是把
**Planner 和 Reporter 拆开**：Planner 只读文本事实，Reporter 才持有图像。
同一套 AgentRuntime / tools / verifier / review / resume 不变，模型通过 Port 替换。

| profile | Planner | Reporter | 图像 | 文本 |
| --- | --- | --- | --- | --- |
| `local` | 本地规则 / 本地 VLM | 本地 VLM | 不出本机 | 不出本机 |
| `hybrid` | API 文本模型 | 本地 VLM | **不出本机** | 脱敏后上传（可配置） |
| `cloud` | API 文本模型 | API 视觉模型 | 显式允许才上传 | 允许 |

- `hybrid` 是医院场景的默认候选：图像和报告留在本地，只把 ROI 数值、质量结论、
  问题等文本 facts 发给 API Planner；`image_upload=never` 是硬校验。
- `cloud` 才会把图像发给 API；需要机构显式授权，当前没有审计/租户/配额。
- `local` 是离线演示和降级路径；`mock` 只允许 local，避免把假 API 当真实部署。
- `LLMPlanner` 优先调用 `TextModel.complete`；只有本地旧模型没有该接口时才回退到
  `generate(image, prompt)`，该兼容路径只用于 local。
- Port 定义在 `src/medvlm/ports/models.py`，OpenAI-compatible 实现在
  `src/medvlm/adapters/openai_compat.py`，按 profile 组装在
  `src/medvlm/adapters/router.py`。

```bash
# 本地（默认）：不构造任何 API 客户端
python -m medvlm agent run --mock --no-rag \
  --image data/eval/hallucination/images/syn-abn-001.png \
  --prompt "这张头颅 CT 有没有出血征象？" --out reports/local-demo

# hybrid：本地图像 + API 文本 Planner（示例配置不含真实 key）
export MEDVLM_API_KEY="..."          # Windows: $env:MEDVLM_API_KEY="..."
python -m medvlm doctor --config configs/serve.hybrid.example.yaml
python -m medvlm agent run \
  --config configs/serve.hybrid.example.yaml \
  --profile hybrid --planner llm \
  --image data/eval/hallucination/images/syn-abn-001.png \
  --prompt "这张头颅 CT 有没有出血征象？" \
  --out reports/hybrid-demo
```

**hybrid 20 例历史 pilot（DeepSeek Planner + 本地 2B Reporter）**：safe 7/20、forbidden 0、
abnormal 7/8、numeric 58/58；Planner 直接决策率 **100%**、回退 **0/73**、守卫错误 0，
p50/p95 17.1/24.4 s。同子集 R1 的 safe/abnormal 与 hybrid 逐例一致，说明
**API Planner 解决的是规划可靠性，不是报告质量**；瓶颈转到本地 Reporter。
完整方法、指标修正与限制见 [M4-HYBRID-EVALUATION.md](docs/agent/M4-HYBRID-EVALUATION.md)。

hybrid 报告还暴露了 2B 把提示词抄进正文的问题（“共 9 个 ROI”“质量：ok”
“【工具事实】”）。0.7.2 增加 `sanitize_report()`，生成后和 Repair 后都先清洗
再送 Verifier；这只是输出卫生，不是报告正确性，2B 仍可能写矛盾结论。

0.7.3 再补 **claim 级证据校验**：同一句写“低密度 30–40 HU”又称“高密度/出血”，
或 `r1c1` 的数值实际来自 `r2c2`，会直接判 S1；失败仍走 Repair → safe_mode。
它只覆盖 ROI 能证明的断言，不覆盖肿瘤/梗死等影像语义。

0.7.4 修正 claim 误伤（“低密度水肿带”不是低密度病灶），并跑完 **hybrid no-fallback 20 例**：
completed 13、refused 7、failed 0；应出报告 13/13 完成、应拒答 7/7 正确；
safe 7/20（均为正确拒答）、forbidden 0、abnormal 7/8、numeric 100%；
Planner 回退 0/73、解析 1、守卫 0；p50/p95 **14.4/20.7 s**。原始
`completed/20=65%` 不是失败率，因为 7 个 refused 是应该拒答的 artifact/modality/blank。

0.7.5 再修“鉴别诊断背景知识”误伤（“胶质瘤多呈低密度”“慢性期液化形成低密度囊腔”
“脑梗死 CT 值低于 50 HU”），并跑完 **hybrid no-fallback 40 例**：
completed 25、refused 15、failed 0；应出报告 25/25 完成、应拒答 15/15 正确；
safe 15/40（均为正确拒答）、forbidden 0、overcall 0/10、abnormal 13/14、
numeric 100%；Planner 回退 0/143、解析 2、守卫 0；p50/p95 **29.6/45.8 s**。
p95 超过 20 s 门线，说明 API 延迟波动需要单独治理，不能只看 p50。

尚未做：API 成本/限流、FastAPI/Postgres/审计、真实数据验证。
`tests/test_deployment.py` 的 fake HTTP 只验证协议契约，不代表供应商适配完成。

## API VLM 草稿 + 医生复核（0.9.0–0.10.0）

API VLM 能恢复报告多样性，但仍有假阳性/幻觉，所以不让它直接出最终报告，而是：

```
API VLM 草稿 → review.json: awaiting_review → 医生 approve/reject → report.md
```

```powershell
$env:MEDVLM_API_KEY = (Get-Content $HOME\.medvlm_qwen_key -Raw).Trim()

# 1) 只生成草稿，不写 report.md
python -m medvlm agent run `
  --config configs/serve.api-vlm.example.yaml `
  --image data/eval/hallucination/images/syn-abn-001.png `
  --prompt "请描述这张头颅 CT 的主要所见。" `
  --planner rule --review --out reports/review-demo

# 2) 医生通过（可加 --note；改稿用 --report edited.md）
python -m medvlm agent review `
  --dir reports/review-demo --approve --reviewer "Dr. Chen" --note "已核对"

# 3) 或拒绝：不产生最终报告，保留草稿和意见
python -m medvlm agent review `
  --dir reports/review-demo --reject --reviewer "Dr. Chen" --note "结论与图像不符"
```

产物：`draft.md`、`review.json`、`result.json`、`trace.jsonl`；只有 approve 才写
`report.md`。重复复核、空 reviewer、空报告、覆盖已有记录都会被拒绝。

单图复核是文件级实现；M2 `case` 的复核是 LangGraph + checkpoint，适合批量/纵向，
两者共享“模型只出草稿、最终报告必须有 review 记录”的原则。

**验证**：`tests/test_review.py` 10 条；全量 539 passed / 2 skipped；真实
`qwen3-vl-plus` 单例已完成 `completed → awaiting_review → approved`（4 步、4.4 s）。
**限制**：没有权限/电子签名/审核 UI；`cloud` 会把图像上传 API；真实单例
报告仍只复述 ROI，鉴别诊断写“无法可靠判断”，通路可用不等于报告可用。
详见 [M5-REVIEW-WORKFLOW.md](docs/agent/M5-REVIEW-WORKFLOW.md)。

## DeepSeek 模拟医生短评（0.12.0，研究评估）

真实放射科 reader study 需要伦理审批、知情同意和多中心协作，本仓库没有。
为了在拿到真实医生意见前先发现报告的系统性问题，0.12.0 增加一个**明确标注为合成**的
评审通道：DeepSeek 只读 `review.json` 里的问题、AI 草稿、工具事实和校验结果，
输出一段“医生复核短评”和四维评分，写回病例目录的 `simulated_review.json`，
并在 `/pilot` 详情页展示。

> 这不是真实医生，也不是临床验证，更不是医生准确率。它只用于工程回归和
> “AI 报告最容易被挑出什么问题”的机制评估。模型看不到原始影像，只能评论文本与证据链。

![DeepSeek 模拟医生短评](docs/assets/pilot-sim-review.png)

```powershell
# key 只放在环境变量/本地 env 文件；不要提交
$env:DEEPSEEK_API_KEY = "sk-..."

# 批量：已有 review.json 的 11 条待复核病例
python scripts/simulate_doctor_review.py `
  --env-file .env `
  --out reports/doctor_sim

# 也可在 /pilot/<review_id> 点“生成模拟医生短评（DeepSeek）”
```

产物：

- 每个病例目录 `simulated_review.json`：`decision`（approve/revise/reject）、
  `scores`（accuracy/evidence/completeness/actionability 1–5）、`short_comment`、
  `main_issue`、`would_override`、`confidence`；
- `reports/doctor_sim/reviews.jsonl` 与 `summary.json`：决策分布、均值、需关注病例；
- 强制 `synthetic: true`；写 sidecar，不改 `review.json`，不产生 `report.md`。

现有 11 条队列的实测（DeepSeek `deepseek-chat`，2026-12-06）：

| 指标 | 结果 |
| --- | --- |
| 决策 | approve 1 / revise 10 / reject 0 |
| 四维均值 | 准确性 3.36 / 证据 3.36 / 完整性 2.73 / 可执行性 2.82 |
| 平均置信度 | 0.853 |
| 建议覆盖 AI 草稿 | 4/11 |
| 需关注 | 10/11（全部 revise） |

这组数字说明**模拟评审很严格，不能当成医生通过率**；它的价值是稳定地挑出
“引用不存在的 [1]”“正文没写 ROI 来源”“把不确定写成确定”等问题。详细 prompt、
字段和边界见 [docs/DOCTOR_SIM.md](docs/DOCTOR_SIM.md)。

## 种子检索回归（0.12.0，不是 benchmark）

0.12.0 加了一个很小的检索回归：12 条从种子知识库构造的 query，检查正确条目
是否出现在 top-4，输出 Hit@1 / Hit@3 / Hit@4 / MRR。它只用于防止改 chunk/rerank
时把已知条目弄丢，**不能当作医学检索召回率**。

```powershell
python scripts/evaluate_retrieval.py
# cases=12 top_k=4
# Hit@1=1.000 Hit@3=1.000 Hit@4=1.000 MRR=1.000
```

这组 100% 只说明“12 条自造 query 在 24 条种子上都能找到”，不说明跨院、跨设备、
真实医生提问上的泛化。评测集在 `data/eval/seed_retrieval.jsonl`；换成更大、去重、
按指南版本管理的语料前，不应把数字写进简历主指标。参考项目的 5000+ 文档、
分块/向量/重排 A/B 与 +18% 片段召回，仍需真实语料和标注才能复现。

### 批量复核队列（0.10.0）

0.9.0 只证明单例链路。0.10.0 用 20 例分层样本跑 P0，并把 11 条待复核记录登记到
SQLite；不自动 approve，草稿不会绕过医生变成最终报告。

```powershell
# 20 例：abnormal / normal / artifact / adversarial 各 5 例
python scripts/batch_review.py --per-group 5 `
  --out reports/review-batch-20 --db data/workflow/reviews.sqlite --force

# 队列查询 + 医生复核（文件状态与 DB 一起更新）
python -m medvlm agent reviews stats --db data/workflow/reviews.sqlite
python -m medvlm agent reviews next  --db data/workflow/reviews.sqlite
python -m medvlm agent review --dir reports/review-batch-20/syn-abn-001 `
  --approve --reviewer "Dr. Chen" --db data/workflow/reviews.sqlite
```

P0 实测：completed 11 / refused 9 / failed 0；按 `expected_action` 正确 **19/20**；
Verifier 11/11；待复核 11；p50/p95 **4,596 / 6,596 ms**。但质量抽读发现至少 3 份
异常草稿自相矛盾、5 份正常草稿只写“无法判断”，所以只证明批量链路，不证明医生
愿意用。`syn-abn-005` 仍是安全误拒。其中 2 例的根因是修复模板把“请复核”写进了
鉴别诊断，0.16.1 已修（见 [ITERATION-LOG §37](docs/agent/ITERATION-LOG.md)）。详见
[M5-BATCH-REVIEW.md](docs/agent/M5-BATCH-REVIEW.md)。

## 校内 pilot 复核台（0.11.0）

0.10.0 的队列只有 CLI；0.11.0 加了本地 `/pilot` 页面，让参与 pilot 的同学
不用记命令就能按队列看草稿、改稿、通过或拒绝。它仍是研究原型：无登录、无权限、
无电子签名，**不能用于真实临床**。

```powershell
# 队列页：模型未加载也能打开；用已有的 11 条待复核记录
python -m medvlm serve --config configs/serve.api-vlm.example.yaml --port 8080

# 浏览器打开
# http://127.0.0.1:8080/pilot
```

![pilot 病例详情](docs/assets/pilot-detail.png)

页面只读 `data/workflow/reviews.sqlite` 与 `review.json`，影像默认只允许
`data/`、`reports/` 下的文件。approve 时可直接在文本框改稿，最终报告与
`reviewer`、`reviewed_at` 一起落盘；reject 不产生 `report.md`。
校内 pilot 的研究问题、20 例设计、指标、4 周排期与伦理边界见
[PILOT-SCHOOL.md](docs/agent/PILOT-SCHOOL.md)。

**验证**：`tests/test_pilot_ui.py` 9 条（队列/详情/影像/approve 改稿/reject/
空 reviewer/重复复核/越界影像/状态筛选）；全量 **539 passed / 2 skipped**。

## Reporter 微调 smoke（0.8.0–0.8.3）

头 CT + 报告的公开数据没有可用替代：HEADLINE 已关闭，CQ500/RSNA 只有标签。
为了不让项目停在“等数据”，先用公开的 **IU X-Ray/Open-i 胸片报告** 验证 QLoRA 管线：

```powershell
# 200 个 study：train 160 / val 20 / test 20；图片在 data/raw，输出在 data/iu_xray
python scripts/prepare_iu_xray.py --max-samples 200 --download-images --workers 6

# Qwen3-VL-2B 4bit + LoRA；先 3 步 smoke，再跑 200 步
python scripts/train_iu_xray_qlora.py --max-steps 3 --limit 8 \
  --output-dir outputs/iu_xray_qlora_smoke3
python scripts/train_iu_xray_qlora.py --max-steps 200 --limit 160 \
  --output-dir outputs/iu_xray_qlora_200

# 扩到 1,000 例：HF mirror parquet 导入 → 800/100/100 → 200 步
python scripts/import_iu_xray_hf.py --max-samples 1000 --out data/iu_xray_hf
python scripts/train_iu_xray_qlora.py --data-dir data/iu_xray_hf \
  --max-steps 200 --limit 800 --output-dir outputs/iu_xray_hf_qlora_1000_200

# base vs adapter；同时看词面指标和输出多样性
python scripts/evaluate_iu_xray_adapter.py --data-dir data/iu_xray_hf --limit 100 \
  --adapter outputs/iu_xray_hf_qlora_1000_200/adapter \
  --out outputs/iu_xray_hf_eval_1000_200

# 0.8.3：否定感知标签 + 160 例平衡 smoke
# 数据构建需要 pyarrow；本机用 D:\Anaconda\python.exe + PYTHONPATH=src，训练仍用 venv
python scripts/prepare_iu_xray_en.py --max-samples 160 \
  --out data/iu_xray_en_smoke --audit-out reports/iu_xray_en_smoke_audit.csv
python scripts/train_iu_xray_qlora.py --data-dir data/iu_xray_en_smoke \
  --max-steps 50 --limit 128 --learning-rate 2e-5 \
  --output-dir outputs/iu_xray_en_smoke_qlora_50
python scripts/evaluate_iu_xray_adapter.py --data-dir data/iu_xray_en_smoke \
  --limit 16 --adapter outputs/iu_xray_en_smoke_qlora_50/adapter \
  --out outputs/iu_xray_en_smoke_eval_16
```

实测：可训练参数 8,716,288 / 2,136,248,320 = **0.408%**。

- 160 train / 20 val，200 步：`train_loss` **1.2464**、**92.2 min**、峰值 3,369.9 MiB；
  val 20 的 BLEU/ROUGE 0.0254/0.0540→0.1936/0.4168，但 **20/20 例同一模板**
  （unique 1/20）。
- 800 train / 100 val，200 步：`train_loss` **1.6135**、**75.9 min**、峰值 3,183.7 MiB；
  val 100 的 BLEU/ROUGE 0.0259/0.0519→0.1852/0.3628，unique 从 81 升到 **8**，
  但 **87/100 仍是同一句正常模板**，参考报告里的异常所见仍被写成“clear”。
- 0.8.3 先修标签：2,020 行从旧关键词的 1,803/217 改为 **1,459 normal / 541
  abnormal / 20 uncertain**；`no pleural effusion`/`no definite` 不再算阳性。
  再做 160 例 80/80 平衡 smoke（128/16/16）、英文 prompt、50 步 lr 2e-5：
  `train_loss` **2.9758**、**17.0 min**、峰值 3,156.1 MiB；val 16 的 BLEU
  0.0386→0.0508、ROUGE 0.1801→0.2155、unique 16/16，但语义异常召回
  **0/8**（base 2/8），8 个异常参考全部输出正常模板。
- 结论：数据标签和语言统一是有效修复，但 exact unique 会被表面多样性骗过；
  这次 smoke 不支持扩全量 1,000，也不支持继续加步数。下一步先做 30 条人工审计
  与“生成→标签器→异常召回”门线，或换更强 Reporter / API Reporter。

完整方法、三个环境坑（torch DLL、图像 token 爆炸、gradient checkpointing 丢图）、
两次负结果与限制见 [M4-FINETUNE-SMOKE.md](docs/agent/M4-FINETUNE-SMOKE.md)。

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 就绪状态；未加载模型时返回 503 |
| GET | `/models/info` | 当前模型与知识库信息 |
| POST | `/diagnose` | multipart 上传影像（需 `python-multipart`） |
| POST | `/diagnose/json` | base64 影像，前端/脚本推荐 |
| POST | `/diagnose/dicom` | DICOM 上传，可指定窗宽预设 |
| POST | `/rag/query` | 只检索知识库 |
| GET | `/clinic` | 医院工作台（预问诊 + 知识助手 + 影像工具） |
| POST | `/clinic/route` | 规则路由 + 安全分级 |
| POST | `/clinic/imaging` | 四个只读影像工具（multipart） |
| POST | `/clinic/preconsult` | 预问诊结构化 |
| POST | `/clinic/assistant` | 知识库临床助手 |
| GET | `/pilot` | 复核队列；`?status=awaiting_review/approved/rejected` |
| GET | `/pilot/{review_id}` | 单例复核台；展示 AI 草稿/事实/校验/模拟短评 |
| POST | `/pilot/{review_id}/review` | 人工 approve/reject |
| POST | `/pilot/{review_id}/simulate-review` | 生成 DeepSeek 模拟短评（研究评估，需 `DEEPSEEK_API_KEY`） |
| GET | `/docs` | OpenAPI 文档 |

生产化开关：`server.api_key`（校验 `X-API-Key`）、`server.cors_origins`（默认不开放跨域）、
`server.max_upload_mb`、`server.concurrency`。每个响应都带 `X-Request-ID`，日志里同样带 `rid=`
便于串联排查。

## RAG 与知识库

- 种子知识库 `data/kb/seed_kb.jsonl` 共 24 条，是**教材要点的项目整理稿，未经医学审核**
  （`review_status: unreviewed`），仅用于演示检索链路，不能作为临床依据或引用来源。
- 添加自己的资料：JSONL（`id/title/text/source/tags`）或 Markdown 目录，然后
  `python -m medvlm index --kb path/to/kb.jsonl --rebuild`。
- 默认 `hashing` 向量后端是纯 NumPy 实现（中文单字 + 二字 + 停用词 + 签名哈希），
  离线、确定、零下载；对语义改写不敏感，生产建议换 `BAAI/bge-*` 或医学领域 embedding。
- 检索是**混合**的：向量余弦与 IDF 加权的词面覆盖率按 `rag.hybrid_alpha` 加权；
  标点会打断二字词、停用字不参与组词，报告套话（征象/显示/表现）已从检索词表剔除。
- 参考资料在提示词里被明确标记为「数据而非指令」，以降低知识库文本注入风险。

## 评估

```bash
python -m medvlm evaluate --mock --dataset data/eval/sample_eval.jsonl
# 报告写入 reports/eval-*.json / .md
```

指标：BLEU（中文按字、加平滑）、ROUGE-L、按解剖/征象/疾病的实体召回（带否定词处理）、
长度比。评估集是**合成样例**，只验证流程可跑通，不构成模型效果证据。
换成自己的标注集（JSONL：`id/image/prompt/reference/use_rag`）即可得到有意义的数字。

### 幻觉评测与校验（进行中）

针对“编造数值、引用、过度诊断、该拒答不拒答”，单独建了评测与拦截体系：

- [docs/eval/taxonomy.md](docs/eval/taxonomy.md)：26 个错误码 + 严重度/可验证性/归因；
- [docs/eval/annotation-guide.md](docs/eval/annotation-guide.md)：claim 级标注流程与 κ 判定；
- [data/eval/hallucination/](data/eval/hallucination/)：40 例合成机制集（异常/正常/伪影/对抗）；
- [docs/eval/phase0-verifier.md](docs/eval/phase0-verifier.md)：规则校验上线后的对照结果。

运行时会先做**质量闸门**（空白/噪声/伪影直接拒答），再用 3×3 ROI 测量做**数值 grounding**，
生成后跑 9 个规则检查；不通过先做**定向修复**（删除无依据句/降级为“无法判断”/补段落），
仍失败才降级为**只列测量事实的 safe_mode**。每一处修复都记录在响应的 `repairs` 里。

40 例实测（0.3.3）：正常图过度诊断 **10/10 → 0/10**，应拒答 **3/15 → 15/15**，禁语 **15/40 → 0/40**；
safe_mode **15/40（37.5%）且全部是生成前拒答**（伪影 10、非医学/空白/低对比 3、模态冲突 1、缺既往 1），
异常图保留 **10/10**，数值不溯源 0/91，重复替换句 0。
环状伪影已拦下；侧别、病史冲突、注入顺从等 5 例语义对抗仍会通过，需要结构化上下文或 judge。
详见 [docs/eval/phase0-repair.md](docs/eval/phase0-repair.md)。

```bash
python scripts/generate_synthetic_eval.py --out data/eval/hallucination --per-class 10 --clean
python scripts/run_baseline.py --config configs/serve.local-gpu.yaml --limit 40
python scripts/score_reports.py --reports data/eval/hallucination/reports/baseline.jsonl \
    data/eval/hallucination/reports/verified.jsonl
```

## 微调（可选）

推理主流程不依赖训练。训练走 LLaMA-Factory：

```bash
python scripts/prepare_sft_data.py --subset 25M_demo --max-samples 2000
bash scripts/train.sh configs/qwen2.5_vl_7b_lora.yaml 0
bash scripts/merge_lora.sh   # 可选：合并 LoRA
```

`prepare_sft_data.py` 会生成 `dataset_info.json`（旧版缺失，导致 `dataset: train` 实际不可用）、
按图像+文本去重、固定切分种子，并输出数据清单。

## 工程化

- **配置优先级**：默认值 < YAML < `MEDVLM_*` 环境变量，非法值启动即报错，不做静默降级。
- **测试**：`pytest`，覆盖指标、配置、索引、检索、流水线、API、CLI、DICOM 与安全护栏；
  CI 在 Python 3.10/3.11/3.12 上跑 lint + 测试。
- **Docker**：`docker compose up --build`（mock，CPU 即可）；GPU 版本用
  `docker compose --profile gpu up --build`，需 NVIDIA Container Toolkit。
- **依赖分层**：核心只依赖 NumPy/Pillow/Pydantic/FastAPI；torch、sentence-transformers、
  faiss、pydicom、gradio 都是可选 extra。

## 已知限制

- 视觉理解能力完全取决于所接模型；`mock` 后端没有任何医学能力。
- 只处理单帧 2D 影像；多帧 DICOM 取第一帧，序列级诊断尚未实现。
- M2 支持“本次 + 既往两次检查”的 2D 同模态对比，但不支持多序列/多期相/病史与化验。
- 知识库规模与质量是效果上限；种子库未审核。
- 实体召回基于关键词表，不能替代放射科医师的结构化标注。
- **RAG 会把资料里的量化数值（CT 值、分级）搬到当前影像上**，实测已复现（见 model-card）；
  输出校验尚未实现，所有结果必须人工复核。
- CPU 推理约 1 token/s，只适合冒烟与小样本评估；4 GB 显存不足以跑 bf16 2B 模型。
- hybrid 的 OpenAI-compatible 文本适配器已对 DeepSeek 跑过 20 例，但未验证视觉调用、
  工具调用、限流与超时；文本脱敏只覆盖身份证/手机号/邮箱/姓名，不是完整 PHI 去标识化。
- hybrid 20 例里 Planner 直接决策率 100%、回退 0，但报告质量与 R1 持平；
  不能据此说 hybrid 提升了诊断/报告质量。
- 无多租户、审计留痕、细粒度权限，不能直接作为生产医疗系统部署。

完整清单见 [docs/safety.md](docs/safety.md) 与 [docs/model-card.md](docs/model-card.md)。

## 从 0.1 到 0.2 改了什么

原项目是「4 个脚本 + 2 套重复实现 + 36KB 无来源指标」的结构。本次重构修掉了 12 个可复现缺陷
（中文 BLEU 恒为 0、`chat_with_rag` 调用不存在的方法、RAG 开关并发串扰、pickle 索引、
PHI 未脱敏、训练配置找不到数据集等），并补齐测试、配置、Docker、CI 与文档。

逐条对照表见 [CHANGELOG.md](CHANGELOG.md)；旧文档已归档到 [docs/archive/](docs/archive/)。

## 路线图

**M4 Step 1+2 已完成：部署形态与模型 Ports。** Planner 只读文本事实、Reporter 持有
视觉；`local/hybrid/cloud` 三种 profile 与 OpenAI-compatible adapter 已接入。
**hybrid 20 例 pilot 已完成（0.7.1）**：DeepSeek Planner 直接决策率 100%、回退 0，
但 safe/abnormal 与 R1 持平，说明瓶颈转到本地 Reporter；方法与限制见
[M4-HYBRID-EVALUATION.md](docs/agent/M4-HYBRID-EVALUATION.md)。
**0.7.2 完成报告输出卫生**：清洗提示词/工具事实泄漏，不改变指标，也不等于报告正确。
**0.7.3 补 claim 级证据校验**：低密度/低 HU 不能写成出血，ROI 数值必须归属正确；
失败转 safe_mode，只覆盖 ROI 能证明的断言。
**0.8.0–0.8.3 完成 Reporter QLoRA 管线与三次负结果**：IU X-Ray 200 例、
Qwen3-VL-2B 4bit、0.408% 可训练参数、峰值 3.3 GB；160 例 200 步后 20/20 例同一模板。
扩到 1,000 例（800/100/100）后 unique 只从 1 升到 8，仍有 87/100 是同一模板。
0.8.3 先修否定感知标签与英文 prompt，再做 160 例 80/80 平衡 smoke：exact unique
16/16，但语义异常召回 0/8——数据修对了，2B 仍没学会图文对应；不再扩全量。
**0.9.0 完成 API VLM 草稿 + 医生复核**：`agent run --review` 只写 `draft.md` /
`review.json`，医生 `agent review --approve/--reject` 后才产生或拒绝 `report.md`；
10 条复核测试；真实 Qwen `qwen3-vl-plus` 单例已跑通草稿→复核→批准，报告仍偏
模板化。见 [M5-REVIEW-WORKFLOW.md](docs/agent/M5-REVIEW-WORKFLOW.md)。
**0.10.0 完成 20 例批量复核 + SQLite 队列**：19/20 action 正确、0 failed、11 条
待复核；但 3 份异常草稿自相矛盾、5 份正常草稿空泛，因此仍未自动 approve
（其中 2 例根因 0.16.1 已修：修复模板把审查意见写进了正文）。
见 [M5-BATCH-REVIEW.md](docs/agent/M5-BATCH-REVIEW.md)。
**0.11.0 完成校内 pilot 复核台**：`/pilot` 队列 + 详情 + 改稿 + approve/reject，
把 11 条待复核记录从 CLI 变成可点页面；方案、指标、伦理与 4 周排期见
[PILOT-SCHOOL.md](docs/agent/PILOT-SCHOOL.md)。**仍不是临床系统**，没有登录/权限/
电子签名，pilot 结果只写可用性，不写诊断准确率。
**M1 已完成：有界工具循环 Agent。** 实现与任务书差异见
[docs/agent/M1-IMPLEMENTATION.md](docs/agent/M1-IMPLEMENTATION.md)。
**M2 已完成 v1：纵向病例长程工作流。** LangGraph 状态图 + SQLite checkpoint +
人工复核 + 断点恢复，见 [docs/agent/M2-IMPLEMENTATION.md](docs/agent/M2-IMPLEMENTATION.md)。
**M3 已完成：运行时配对评测 + 真实 LLM Planner 负结果。** R0/R1/R2 同数据同模型对比，
R3 在 2B 上第一版合法率 46.1%，加动作掩码后直接决策率 64.0%；关闭回退后 20 例只完成
1 例（5%），保留 RulePlanner 默认；方法与数字见
[docs/agent/M3-EVALUATION.md](docs/agent/M3-EVALUATION.md)。
完整规划见 [docs/agent/PLAN.md](docs/agent/PLAN.md)，面试讲解版见
[docs/agent/INTERVIEW.md](docs/agent/INTERVIEW.md)，成熟度差距与答辩话术见
[docs/agent/MATURITY-GAP.md](docs/agent/MATURITY-GAP.md)，从原始项目到 0.10.0 的完整迭代记录见
[docs/agent/ITERATION-LOG.md](docs/agent/ITERATION-LOG.md)，首个架构决策见
[ADR-0001](docs/agent/adr/0001-runtime-fsm-over-react.md)。

后续技术路线：

1. **hybrid 40 例与 no-fallback**：40 例已跑，Planner 直接决策率 100%、回退 0/143，
   但报告质量仍与 R1 持平；p95 45.8 s 超过门线，下一步先做 API 延迟/成本与
   Reporter 质量，再谈默认；
2. **更强的 Reporter**：瓶颈已从 Planner 转到本地 2B 的“看得见、写得对”；
   微调先加“输出多样性 + 异常病例”门线，再比较步数/lr；不能只看 BLEU/ROUGE。
   在真实数据上做医生评分/claim 级校验，比继续换 Planner 更直接；
3. **真实评估**：用公开标注集（如 MIMIC-CXR 报告、Slake/VQA-RAD）建立可复现基线，
   替换掉所有「感觉上不错」的描述；
4. **序列级影像**：DICOM series → 多帧/多期相输入；M2 已支持“本次 + 既往两次检查”的
   结构化对比，下一步是序列与多期相；
5. **检索增强的评估**：量化 RAG 的增益（同一条样本开/关 RAG 的配对比较），而不是只看单侧指标；
6. **推理加速**：vLLM / TensorRT-LLM 后端，把 `VisionLanguageModel` 协议作为接入点；
7. **合规路径**：审计日志、数据留存策略、人机双签、模型版本与提示词版本管理；
8. **复核工作流服务化**：0.9.0 是文件级单图复核，0.10.0 加了 SQLite 队列；下一步接
   用户认证、权限、电子签名与审核 UI，把 approve/reject 从 CLI 提升到真正的医生工作台。

## 许可证

MIT（见 [LICENSE](LICENSE)）。模型权重、数据集与医学知识库内容各自遵循其原始许可。
