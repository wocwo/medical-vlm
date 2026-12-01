# IU X-Ray 单卡 QLoRA smoke（0.8.0–0.8.2）

> 目的：证明“公开胸片 + 报告 → Qwen3-VL-2B 4bit QLoRA → 可加载 adapter”的
> 数据与训练管线能跑通。**不是**医学质量实验，不能拿 3 步或 200 步 loss 说模型学会了写报告。

## 1. 为什么是 IU X-Ray

头 CT + 自由文本报告的公开数据只有 HEADLINE 规模最大，但挑战赛已结束，官方明确
不再接受新的访问申请。为了不再空等数据，先选一个**公开可下、图像+报告成对**的
数据集验证微调管线：

| 项 | IU X-Ray / Open-i |
| --- | --- |
| 模态 | 2D 胸片（ frontal / lateral） |
| 规模 | 7,470 张图、3,851 份报告 |
| 报告字段 | `findings` / `impression` |
| 许可 | Kaggle 镜像 CC BY-NC-ND 4.0，仅非商业研究 |
| 用途 | 验证 QLoRA 数据格式、显存、adapter 保存/加载 |

这不是头 CT 数据；任何“头 CT 报告能力”结论都不能从这份实验得出。

## 2. 数据管线

代码：`src/medvlm/training/iu_xray.py`，命令：`scripts/prepare_iu_xray.py`。

```powershell
python scripts/prepare_iu_xray.py --max-samples 200 --out data/iu_xray
python scripts/prepare_iu_xray.py --max-samples 200 --download-images --workers 6
```

- 只取 **frontal** 投影；没有投影、没有报告、报告为空的 study 跳过。
- `XXXX` 脱敏占位替换为 `[REDACTED]`，避免模型学习复制占位符。
- 报告统一为：

  ```text
  影像所见：
  ...

  印象：
  ...
  ```

- 200 个 study 的切分：**train 160 / val 20 / test 20**，按 `uid` 做 study-level
  split。公开元数据没有 patient id，因此不能声称 patient-level split；该限制写入
  `manifest.json`。
- 每个样本的 `messages` 是 `<image>` + 中文 prompt + 英文报告；JSONL 同时写
  `image/images/prompt/answer`，便于后续换 processor。
- 下载：Kaggle 全量 13.2 GB 太慢（150–400 KB/s），改为单文件端点；该端点返回的
  是**单文件 ZIP**，不是裸 PNG，代码里先解 ZIP 再校验 PNG 头。
- 实测：200/200 张图片下载完成，`data/iu_xray/manifest.json` 的
  `missing_images=0`；数据目录已在 `.gitignore`，不提交图片。

### 2.1 1,000 例：Kaggle 429 后的 HF mirror fallback

单文件端点在小批量可用，但连续请求约 600 次后开始返回 `HTTP 429`；24 并发只完成
209 张、380 张失败。为了不在下载上继续耗时间，改用 HuggingFace 镜像
`Shrey-1329/cxiu_hf_dataset` 的 parquet（2,020 行，约 370 MB）：

- 图片是 512×624 PNG，报告是 `text` 字段的英文 findings；**没有 impression**；
- 2,020 行中异常 1,803、正常 217；按 1,000 例抽 **783 异常 + 217 正常**，
  避免正常模板占多数；
- 切分 **800 train / 100 val / 100 test**，按 study 级随机种子 42；
- 导入脚本：`scripts/import_iu_xray_hf.py`；输出 `data/iu_xray_hf`；
- 这不是 Kaggle 全量镜像：没有 `uid`、没有 impression、文本被小写化，不能把它
  和原始 IU X-Ray 的 3,851 份报告混为一谈；实验结论只针对这份 1,000 例子集。

## 3. 训练配置

代码：`src/medvlm/training/qlora.py`，命令：`scripts/train_iu_xray_qlora.py`。

| 项 | 值 |
| --- | --- |
| 基座 | `Qwen3-VL-2B-Instruct`（4bit NF4，double quant） |
| 显存 | RTX 3050 Ti Laptop 4 GB |
| LoRA | r=8，alpha=16，dropout=0.05，7 个投影层 |
| 可训练参数 | 8,716,288 / 2,136,248,320 = **0.408%** |
| batch | 1，梯度累积 4 |
| lr | 1e-4，cosine |
| 图像 | `longest_edge=shortest_edge=65,536`，约 256×256，避免 3k×2k 图变成 5k token |
| 标签 | 只对 assistant 报告计算 loss；prompt/image token 全部 `-100` |
| 步数 | 3 步 smoke |

### 3.1 三个必须先修的坑

1. **torch 导入失败**：`OSError: [WinError 1114] ... c10.dll`。根因是 venv 基于
   Anaconda，`D:\Anaconda\msvcp140.dll` 比 System32 旧，Windows DLL 搜索先命中旧
   运行时。`src/medvlm/training/runtime.py::preload_vc_runtime()` 在 import torch
   之前显式加载 System32 的 `msvcp140/vcruntime140/vcruntime140_1`，问题消失。
2. **图片 token 爆炸**：默认 `longest_edge=16,777,216`，一张 3k×2k 胸片产生
   5,079 token，超过 `max_length=1024`。改成 65,536 像素后单样本约 67 token。
3. **梯度 checkpoint 丢图**：`None of the inputs have requires_grad=True`，反传报
   `element 0 of tensors does not require grad`。在 `get_peft_model` 后调用
   `model.enable_input_require_grads()` 修复。

## 4. 实测结果

3 步 smoke（8 个训练样本，梯度累积 4）：

| step | loss | grad_norm |
| --- | ---: | ---: |
| 1 | 2.4279 | 3.44 |
| 2 | 2.5139 | 2.71 |
| 3 | 2.2921 | 1.96 |

- mean train loss：**2.4113**
- 训练耗时：**93.17 s**，约 31 s/optimizer step（含 4 次前向/反传）
- CUDA 峰值：**3,294 MiB**
- adapter：`outputs/iu_xray_qlora_smoke3/adapter`，`adapter_model.safetensors`
  34,922,600 bytes（约 33.3 MiB）
- 加载 adapter 后单例生成（32 token，截断）：

  ```text
  影像所见：
  双肺纹理清晰，肺野清晰，肺纹理分布均匀，肺野无明显积液征象，肺纹理无明显增
  ```

这只是“能加载、能生成”，不是“报告正确”。3 步训练不可能改变医学能力。

### 4.1 200 步：loss 降了，但输出坍缩

命令：

```powershell
python scripts/train_iu_xray_qlora.py --max-steps 200 --limit 160 \
  --output-dir outputs/iu_xray_qlora_200
python scripts/evaluate_iu_xray_adapter.py \
  --adapter outputs/iu_xray_qlora_200/adapter \
  --out outputs/iu_xray_eval_200
```

| 项 | 结果 |
| --- | ---: |
| steps | 200 |
| train_loss | **1.2464** |
| 耗时 | **5,531.4 s（92.2 min）** |
| CUDA 峰值 | **3,369.9 MiB** |
| adapter | 34,922,600 bytes（约 33.3 MiB） |
| val 20 unique outputs | base 18 / adapter **1** |
| dominant output share | base 0.15 / adapter **1.00** |

val 20 例词面指标：

| 指标 | base | adapter |
| --- | ---: | ---: |
| BLEU | 0.0254 | 0.1936 |
| ROUGE-L | 0.0540 | 0.4168 |
| anatomy recall | 0.1000 | 0.9083 |
| entity recall macro | 0.3833 | 0.6528 |
| length ratio | 3.2915 | 0.6249 |

但 adapter 在 **20/20** 例输出完全相同：

```text
影像所见：
The heart is normal in size. The mediastinum is unremarkable. The lungs are clear.

印象：
No acute disease.
```

其中 `iu_3846` 的参考报告写“Recurrent moderate sized left pleural effusion”，
`iu_677` 写“acute pneumonia with right-sided pleural effusion”，adapter 仍输出
“正常”。这说明它学的是训练集多数类模板，不是图文对应。

**所以 BLEU/ROUGE 上升不能解释为“微调成功”。** 这次实验的有效结论是：
200 步足以让 2B 在 160 个小样本上坍缩到多数类；必须把“输出多样性 + 异常病例”
作为微调门线，词面指标只能辅助。

### 4.2 1,000 例、200 步：多样性从 1 升到 8，但仍坍缩

命令：

```powershell
python scripts/train_iu_xray_qlora.py --data-dir data/iu_xray_hf \
  --max-steps 200 --limit 800 \
  --output-dir outputs/iu_xray_hf_qlora_1000_200
python scripts/evaluate_iu_xray_adapter.py --data-dir data/iu_xray_hf \
  --limit 100 --adapter outputs/iu_xray_hf_qlora_1000_200/adapter \
  --out outputs/iu_xray_hf_eval_1000_200
```

| 项 | 结果 |
| --- | ---: |
| 数据 | 1,000 例（800 train / 100 val / 100 test） |
| steps / epoch | 200 / 1.0 |
| train_loss | **1.6135** |
| 耗时 | **4,552.9 s（75.9 min）**，约 22.8 s/step |
| CUDA 峰值 | **3,183.7 MiB** |
| val 100 unique | base 81 / adapter **8** |
| dominant output share | base 0.13 / adapter **0.87** |

val 100 词面指标：

| 指标 | base | adapter |
| --- | ---: | ---: |
| BLEU | 0.0259 | 0.1852 |
| ROUGE-L | 0.0519 | 0.3628 |
| anatomy recall | 0.0600 | 0.8917 |
| findings recall | 0.2800 | 0.3350 |
| disease recall | 0.9400 | 0.9400 |
| entity recall macro | 0.4267 | 0.7222 |
| length ratio | 4.1654 | 0.7575 |

但 adapter 仍有 **87/100** 例输出同一条：

```text
影像所见：
the heart and lungs have   in the interval both lungs are clear and expanded heart and mediastinum normal
```

剩下 13 例也只有 7 种变体，全部是“正常/无积液/肺清晰”模板。抽查 35 例参考报告
含阳性词（opacity、effusion、nodule 等）的病例，adapter 仍全部输出正常模板。
数据扩 5 倍只把 unique 从 1 提到 8，没有恢复图文对应。

此外，本次 1,000 例的“异常/正常”筛选是**关键词初筛**，没有排除
“no pleural effusion”这类否定句，所以实际多数仍是正常报告；这会让模型更容易
学到正常模板。下一轮必须先做否定感知的标签，再比较数据量/步数，否则仍是不公平实验。

## 5. 结论与边界

**已经证明：**

- IU X-Ray 元数据 → frontal 过滤 → 200 例 study-level 切分 → JSONL/manifest；
- Qwen3-VL-2B 4bit 在 4 GB 卡上能完成前向、反传、LoRA 更新；
- LoRA adapter 能保存、重新加载并生成中文报告；
- 峰值 3,294 MiB，仍有余量，但 4 GB 卡不适合更长输出/更大图。

**没有证明：**

- 报告质量提升：160 例时 20/20 同一模板；1,000 例时 87/100 同一模板、只有 8 种；
- 头 CT 能力（数据是胸片）；
- 临床可用性（无医生盲评、无外部测试）；
- “数据扩到 1,000 就能解决坍缩”（本次证明不能）；
- 1,000 例的异常/正常标签质量（关键词初筛未排除否定句）。

## 6. 下一步

1. **不要再单纯加步数**：160 例和 1,000 例都坍缩；先修“否定感知的异常标签 +
   输出多样性门线”，再比较 50/100/200 步与更低 lr（2e-5）。
2. 重新抽样：排除 “no pleural effusion / no opacity” 这类否定句后再分层；当前
   1,000 例多数仍是正常报告，模型有充分理由学正常模板。
3. 统一报告语言：中文 prompt + 英文报告会让模型混写；要么全英文，要么翻译对照。
4. 加 `--resume`/seed/早停；4 GB 卡先固定 `max_length=1024`、图像 65k 像素。
5. 如果修完仍坍缩，不要再加步数；优先换更强 Reporter 或 API Reporter。
6. 真实头 CT 报告仍只能走医院数据；IU X-Ray 只作为管线与失败模式证据。

## 7. 面试一句话

> 我没有停在“找数据”，而是先用公开的 IU X-Ray 把 QLoRA 管线跑通：4 GB 卡、
> Qwen3-VL-2B 4bit、0.408% 可训练参数、峰值 3.2–3.3 GB、adapter 可加载。
> 160 例 200 步后 20/20 例输出同一份正常模板；扩到 1,000 例后 unique 只从
> 1 升到 8，仍有 87/100 是同一模板。这是两次模式坍缩负结果，也让我把
> “输出多样性 + 否定感知的异常标签”放进了微调门线。
