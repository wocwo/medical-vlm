# IU X-Ray 单卡 QLoRA smoke（0.8.0）

> 目的：证明“公开胸片 + 报告 → Qwen3-VL-2B 4bit QLoRA → 可加载 adapter”的
> 数据与训练管线能跑通。**不是**医学质量实验，不能拿 3 步 loss 说模型学会了写报告。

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

## 5. 结论与边界

**已经证明：**

- IU X-Ray 元数据 → frontal 过滤 → 200 例 study-level 切分 → JSONL/manifest；
- Qwen3-VL-2B 4bit 在 4 GB 卡上能完成前向、反传、LoRA 更新；
- LoRA adapter 能保存、重新加载并生成中文报告；
- 峰值 3,294 MiB，仍有余量，但 4 GB 卡不适合更长输出/更大图。

**没有证明：**

- 报告质量提升（3 步、8 个样本）；
- 头 CT 能力（数据是胸片）；
- 临床可用性（无医生盲评、无外部测试）；
- 200 例全量训练效果（本次只做了 smoke）。

## 6. 下一步

1. 用 160 个训练样本跑 200–500 step，固定 val 20 例，比较 base vs adapter 的
   BERTScore / RadFact / 人工抽样。
2. 统一报告语言：当前 prompt 是中文、报告是英文，模型会混写；要么全英文，要么
   先翻译报告并保留原报告做对照。
3. 加 `--resume`/seed/早停；4 GB 卡先固定 `max_length=1024`、图像 65k 像素。
4. 如果 adapter 仍不提升，不要再加步数；优先换更强 Reporter 或 API Reporter。
5. 真实头 CT 报告仍只能走医院数据；IU X-Ray 只作为管线证明。

## 7. 面试一句话

> 我没有停在“找数据”，而是先用公开的 IU X-Ray 把 QLoRA 管线跑通：4 GB 卡、
> Qwen3-VL-2B 4bit、0.408% 可训练参数、峰值 3.3 GB、adapter 可加载；但 3 步
> smoke 只能证明管线，不能证明医学能力。
