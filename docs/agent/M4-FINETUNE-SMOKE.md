# IU X-Ray 单卡 QLoRA smoke（0.8.0–0.8.3）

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

### 4.3 160 例平衡 smoke：标签修好了，但模型仍然全正常

先修数据，再跑小实验，避免继续在“783 个假阳性”上做不公平比较。

**标签器**（`src/medvlm/training/labels.py`）把句子分为：

- 阳性：`small left pleural effusion is present`；
- 否定：`no pleural effusion`、`no definite effusion`；
- 不确定：`cannot exclude pneumonia`、`could be secondary to a small effusion`；
- 非当前：`history of pneumonia`。

在 HF 的 2,020 行上，新标签器得到 **normal 1,459 / abnormal 541 / uncertain 20**；
旧关键词口径是 **1,803 阳性 / 217 正常**。两者差距就是 `no pleural effusion`
这类否定句造成的假阳性，也是上一轮 1,000 例训练集实际偏正常的原因。

**smoke 数据**：

- 160 例：80 abnormal + 80 normal；模板上限 8/类；
- train 128 / val 16 / test 16，每 split 各 50%；
- 英文 prompt：`Generate a radiology report for this chest radiograph. Use two sections: Findings and Impression.`；
- 报告输出 `Findings:` / `Impression:`；不再中文 prompt + 英文正文混写。

**50 步训练**（`outputs/iu_xray_en_smoke_qlora_50`）：

| 项 | 结果 |
| --- | ---: |
| steps / epoch | 50 / 1.56 |
| examples | 128 |
| lr | 2e-5 |
| train_loss | **2.9758** |
| 耗时 | **1,017.4 s（17.0 min）**，约 20.3 s/step |
| CUDA 峰值 | **3,156.1 MiB** |
| adapter | 34,922,600 bytes（33.3 MiB） |

**val 16 词面指标**：

| 指标 | base | adapter |
| --- | ---: | ---: |
| BLEU | 0.0386 | 0.0508 |
| ROUGE-L | 0.1801 | 0.2155 |
| anatomy recall | 0.7188 | 0.6146 |
| findings recall | 0.8229 | 0.8750 |
| disease recall | 1.0000 | 1.0000 |
| entity recall macro | 0.8472 | 0.8298 |
| length ratio | 2.7641 | 2.7032 |
| unique | 16/16 | 16/16 |
| dominant share | 0.0625 | 0.0625 |

词面和 exact-string 多样性都“没崩”，但把生成结果再送进同一个标签器后：

| 语义门线 | base | adapter |
| --- | ---: | ---: |
| abnormal TP / FP / FN / TN | 2 / 2 / 6 / 6 | **0 / 0 / 8 / 8** |
| abnormal recall | 0.25 | **0.00** |
| normal specificity | 0.75 | **1.00** |

adapter 对 8 个异常参考病例全部输出“正常”模板，只是每次句式略有不同，
所以 exact unique 仍是 16/16。**这说明只看 `unique` 会被表面多样性骗过，
必须加“生成报告 → 标签器 → 异常召回”的语义门线。**

结论：数据标签和语言统一是有效修复，但 50 步 2B adapter 仍没有学会图文对应；
这次 smoke 不支持扩到全量 1,000，也不支持继续加步数。

## 5. 结论与边界

**已经证明：**

- IU X-Ray 元数据 → frontal 过滤 → JSONL/manifest 的管线可复现；
- 否定感知标签器能把 2,020 行分成 1,459 normal / 541 abnormal / 20 uncertain，
  不再把 `no pleural effusion` 当阳性；
- Qwen3-VL-2B 4bit 在 4 GB 卡上能完成前向、反传、LoRA 更新；
- 英文 prompt + `Findings/Impression` 输出已统一，adapter 可保存/重载；
- 160 例平衡 smoke 的 exact-string 多样性没有崩（16/16），但语义异常召回仍是 0。

**没有证明：**

- 报告质量提升：160 例 200 步 20/20 同一模板；1,000 例 87/100 同一模板、只有 8 种；
- 50 步平衡 smoke 的异常识别：8 个异常参考全部输出正常，异常召回 **0/8**；
- 头 CT 能力（数据是胸片）；
- 临床可用性（无医生盲评、无外部测试）；
- 2B + QLoRA 能解决“看图写报告”的图文对应问题。

## 6. 下一步

1. **不要扩到全量 1,000，也不要单纯加步数**：三次实验都指向“模型学正常模板”。
2. 先审计这 160 例：逐条看图像与报告是否配对，抽 30 条异常做人工核对；标签器
   只是初筛，不是临床真值。
3. 把“生成报告 → 标签器 → 异常召回 / 正常特异度”做成固定门线；exact unique
   只能当辅助，不能单独作为成功标准。
4. 如果还要继续微调，优先换更强 Reporter（3B/7B 或 API Reporter），而不是在
   4 GB 卡上继续调 2B；同时保留 IU X-Ray 作为管线与失败模式证据。
5. 真实头 CT 报告仍只能走医院数据；IU X-Ray 不能冒充头 CT 能力。

## 7. 面试一句话

> 我没有停在“找数据”，而是先用公开 IU X-Ray 把 QLoRA 管线跑通：4 GB 卡、
> Qwen3-VL-2B 4bit、0.408% 可训练参数、adapter 可加载。第一次 160 例 200 步
> 20/20 同一模板；第二次 1,000 例 87/100 同一模板；第三次我先修否定感知标签、
> 英文 prompt 和 80/80 平衡采样，50 步后 exact unique 16/16，但语义异常召回
> 仍是 0/8。所以我停在全量之前，把“语义异常召回”而不是 BLEU 当成了门线。
