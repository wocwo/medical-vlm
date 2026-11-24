# 模型卡（本机实测，2026-11-24）

> 这不是模型训练方发布的模型卡，而是**本项目在特定机器上的实测记录**。
> 目的：把「能不能跑、跑多快、错在哪」写成可复核的数字，而不是形容词。

## 1. 环境

| 项目 | 值 |
| --- | --- |
| CPU / 内存 | 15.6 GB RAM（可用约 5.2 GB 时完成加载） |
| GPU | NVIDIA RTX 3050 Ti Laptop，4 GB 显存（**本次未使用**） |
| 系统 | Windows，Python 3.11.3（独立 venv 在 D 盘） |
| torch | 2.15.0+cpu（CPU wheel） |
| transformers | 4.57.6 |
| 模型 | `Qwen2-VL-2B-Instruct`，bf16 权重约 4.43 GB |
| 权重位置 | `D:\medvlm-models\Qwen2-VL-2B-Instruct` |
| 推理配置 | `device_map=cpu`、`dtype=bfloat16`、`max_image_pixels=65536`（256²）、`max_new_tokens≤64`、`do_sample=False` |

## 2. 实测数字

| 指标 | 数值 | 测量方式 |
| --- | --- | --- |
| 模型加载 | 6.1 s / 9.7 s（两次） | `QwenVLModel(...)` 构造耗时 |
| 生成 8 token | 14.1 s（0.57 tok/s） | 首次含 warmup |
| 生成 16 token | 15.0 s（1.07 tok/s） | 同一进程第二次调用 |
| 生成 64 token（含 RAG 提示词） | 33.8 s | `pipeline.diagnose()` 端到端 |
| HTTP `/diagnose/json` | 38.3 s / 53.7 s | 含请求解析、检索、生成、后处理 |
| 进程常驻内存 | 4.47 GB | `psutil` RSS |

结论：**2B 模型在纯 CPU 上可以完成单例冒烟与小样本评估，但不适合交互式使用**；
按 1 tok/s 估算，100 条样本 × 64 token 约需 2-3 小时（不含加载）。

## 3. 定性结果与失败案例

输入是仓库自带的合成示意图（512×512，灰色圆 + 白色小圆），不是真实患者影像。

**无 RAG 时（描述任务）：**

> 图像中有一个灰色的圆圈，里面有一个白色的圆。

描述准确，说明视觉通路是通的。

**开启 RAG 后（「这张头颅 CT 上有没有出血征象？」）：**

> 图像中可见一个圆形的高密度影……高密度影的 CT 值约为 60-80 HU，符合出血的典型表现。

这是**一次典型的检索增强副作用**：知识库里的「60-80 HU」被模型搬进了本不存在的测量，
并把合成图形断言为「符合出血」。检索结果本身是对的（`kb-brain-ich` 排第一），
但模型没有区分「参考资料里的数值」与「本图可测得的数值」。

**因此本项目不建议在开启 RAG 时直接展示模型结论**，需要：
* 强制人工复核（当前仅在文本末尾追加提示，属于最低限度）；
* 对「CT 值 / 大小 / 分级」这类可量化断言做输出校验（尚未实现，列入路线图）。

## 4. GPU 量化（补充实测）

后续在同一台机器上补做了 CUDA 版 torch + bnb 量化实验，结论：

| 模式 | 显存 | 生成（第 2 次） |
| --- | --- | --- |
| 4-bit | 1.42 GB | 0.75 s |
| 8-bit | 2.32 GB | 2.56 s |
| bf16 | 4.12 GB（**超过物理 4 GB**，靠驱动分页） | 2.36 s |

**4-bit 是这张卡上唯一低风险的选择**；完整数据、踩坑与真机部署步骤见
[docs/quantization.md](quantization.md)。

## 5. 明确未验证的部分

* **更大模型**：Qwen2.5-VL-3B/7B 未在此机器运行。
* **真实医学影像**：只用合成图验证了链路与视觉通路，没有任何临床数据。
* **语义 embedding**：`sentence-transformers` 后端未安装，检索全部使用 hashing 后端。
* **DICOM 链路**：`pydicom` 未安装，DICOM 接口只做了代码级测试与 501 分支。
* **量化质量**：4/8-bit 在长报告、复杂测量上的数值稳定性未做系统评估。

## 6. 复现命令

```powershell
# 一次性环境（详见 scripts/setup_local.ps1）
python scripts\fetch_model.py --repo qwen/Qwen2-VL-2B-Instruct --dest D:\medvlm-models

# 单例推理
D:\medvlm-venv\Scripts\python.exe -m medvlm diagnose `
  --backend qwen2_5_vl `
  --model-path D:\medvlm-models\Qwen2-VL-2B-Instruct `
  --device-map cpu --dtype bfloat16 `
  --max-image-pixels 65536 --max-new-tokens 64 `
  --image data/samples/synthetic_ct.jpg `
  --no-rag

# 带配置启动服务
D:\medvlm-venv\Scripts\python.exe -m medvlm serve --config configs/serve.local-cpu.yaml
```

> 提醒：以上数字是「工程可行性」证据，不是「医学有效性」证据。
