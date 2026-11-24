# 量化策略与真机部署实测

> 目的：用同一张图、同一提示、同一生成参数，比较 bf16 / 8-bit / 4-bit 在 **4 GB 显存笔记本**上的
> 显存、速度和输出差异，并给出可执行的真机部署步骤。
> 结论先行：**这张卡上 4-bit 是唯一“低风险 + 够快”的选择**；bf16 能跑但已超出物理显存。

## 1. 环境

| 项 | 值 |
| --- | --- |
| GPU | NVIDIA RTX 3050 Ti Laptop，4 GB（测试时系统占用约 0.8 GB，空闲 3.21 GB） |
| 驱动 / CUDA | 566.07 / torch 自带 cu126 |
| torch | 2.14.1+cu126（Windows wheel） |
| transformers | 4.57.6 |
| bitsandbytes | 0.50.2（win_amd64） |
| 模型 | Qwen2-VL-2B-Instruct（bf16 权重 4.14 GB） |
| 输入 | 512×512 合成图，缩放到 256×256；`max_new_tokens=32`，贪心解码 |

## 2. 结果

| 模式 | 加载 | 权重显存 | 峰值显存 | 第 1 次生成 | 第 2 次生成 | 输出（同一提示） |
| --- | --- | --- | --- | --- | --- | --- |
| **4-bit (NF4)** | 10.6 s | 1.42 GB | 1.46 GB | 1.35 s | **0.75 s** | 一个灰色的圆形物体，中间有一个白色的圆形物体。 |
| 8-bit | 7.9 s | 2.32 GB | 2.39 GB | 3.23 s | 2.56 s | 图像显示了一个灰色的圆形物体，中心有一个白色的圆圈。 |
| bf16 | 7.1 s | 4.12 GB | 4.16 GB | 3.29 s | 2.36 s | 图像显示了一个圆形的CT扫描，中心有一个白色的区域。 |
| CPU bf16（对照） | 6.1 s | — | — | 15.0 s / 16 token | ~1 tok/s | 图像中有一个灰色的圆圈，里面有一个白色的圆。 |

**解读**

1. **4-bit 显存只有 bf16 的 1/3，速度反而最快**（0.75 s vs 2.36 s）。原因是 4-bit 权重更小，
   解码阶段是显存带宽瓶颈；NF4 的反量化开销小于省下的带宽。
2. **bf16 的 4.12 GB > 物理 4.00 GB**：Windows 驱动把超出部分分页到系统内存（oversubscription），
   所以“能跑”，但已经不是纯显存推理，负载一高就会抖动甚至 OOM。**不推荐在 4 GB 卡上用 bf16。**
3. **8-bit 是最不划算的一档**：显存接近 bf16 的 60%，速度却和 bf16 差不多。
4. 输出质量在这张合成图上差异不大，但都出现了“把图形当病灶”的过度解读——这是模型能力问题，
   与量化无关，必须靠工具化测量 + Verifier 约束。

## 3. 踩过的坑（可直接复用）

### 3.1 Windows：`WinError 1114` 加载 c10.dll 失败

现象：装好 CUDA 版 torch 后，`import torch` 报

```
OSError: [WinError 1114] 动态链接库(DLL)初始化例程失败。
Error loading "...\torch\lib\c10.dll" or one of its dependencies.
```

定位：
- 直接 `ctypes.WinDLL(c10.dll, winmode=0)` 失败，`winmode=8`（`LOAD_WITH_ALTERED_SEARCH_PATH`）成功
  → 是 **DLL 搜索顺序**问题：PATH 里的 Anaconda / CUDA 12.1 目录提供了不兼容的同名 DLL；
- 失败后在同一进程重试无效（Windows 会缓存“初始化失败”状态），必须**在首次 import 前**预加载。

修复：`medvlm._bootstrap.import_torch()` 在 Windows 上先 `os.add_dll_directory(torch/lib)` +
`ctypes.WinDLL(c10.dll, winmode=8)`，再导入 torch。`models/qwen.py` 已改为先调用它。

### 3.2 2.6 GB wheel 下载：镜像、断点与校验

- `download.pytorch.org` / R2 对本机限速约 0.1-0.46 MB/s（2.6 GB 要 1.5-7 小时）；
- **SJTU 镜像 `mirror.sjtu.edu.cn/pytorch-wheels/` 实测 8.1 MB/s**，5 分钟下完；
- 多线程分片下载出现过一次坏块（解压报 `invalid distance code`），最终用**单连接 + 官方 SHA256 校验**成功；
- 教训：大 wheel 一定要校验 `sha256`（`pip install` 解压时才报错，浪费排查时间）。

### 3.3 bitsandbytes

`bitsandbytes 0.50.2` 提供 `win_amd64` 轮子，直接 `pip install` 即可；4/8-bit 都能正常加载。

## 4. 选型建议

| 硬件 | 推荐 | 理由 |
| --- | --- | --- |
| 4 GB 显存（本机） | **4-bit + 256~384px + 并发 1** | 1.4-1.7 GB，留出余量给图像/上下文 |
| 6-8 GB 显存 | 4-bit 2B/3B，或 8-bit 2B | 可上 384-512px、更长输出 |
| ≥16 GB 显存 | bf16 3B/7B，vLLM/TGI | 吞吐优先，量化只用于省显存 |
| 纯 CPU | **不建议 bf16**（~1 tok/s）；优先 GGUF Q4 + llama.cpp 或远程 API | CPU 上 bf16 交互不可用 |

## 5. 真机部署步骤（Windows 单机）

> 目标：一台没装过 Python 环境的机器，30 分钟内跑起来，且可回滚。

### 5.1 准备离线包（有网机器上做）

```powershell
# 1) 依赖 wheel（与目标机 Python 版本一致）
pip download -d D:\medvlm-deploy\wheels `
  torch==2.14.1+cu126 torchvision==0.29.2 bitsandbytes==0.50.2 `
  transformers==4.57.6 accelerate pillow numpy fastapi "uvicorn[standard]" `
  python-multipart pyyaml "pydantic>=2.6" httpx `
  --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu126 `
  --extra-index-url https://repo.huaweicloud.com/repository/pypi/simple

# 2) 模型权重（ModelScope，实测 10+ MB/s）
python scripts\fetch_model.py --repo qwen/Qwen2-VL-2B-Instruct --dest D:\medvlm-deploy\models

# 3) 记录校验和
Get-FileHash D:\medvlm-deploy\models\Qwen2-VL-2B-Instruct\*.safetensors -Algorithm SHA256 |
  Export-Csv D:\medvlm-deploy\sha256.csv -NoTypeInformation
```

### 5.2 目标机安装

```powershell
# 1) 建 venv（放 D 盘，避免 C 盘空间与 Anaconda 冲突）
python -m venv D:\medvlm-venv
D:\medvlm-venv\Scripts\python.exe -m pip install --no-index --find-links D:\medvlm-deploy\wheels -e .
# 若无源码，可先 pip install medvlm（或拷贝整个仓库后 pip install .）

# 2) 校验权重
#   （对每个分片比对 sha256.csv，不一致就重下）

# 3) 体检
D:\medvlm-venv\Scripts\python.exe -m medvlm doctor --config configs\serve.local-gpu.yaml
```

`doctor` 会逐项检查 Python / torch / CUDA / 显存预算 / 模型文件 / 索引 / 磁盘，未通过时退出码 2。

### 5.3 启动与自愈

```powershell
# 前台验证
D:\medvlm-venv\Scripts\python.exe -m medvlm serve --config configs\serve.local-gpu.yaml

# 健康检查
Invoke-WebRequest http://127.0.0.1:8080/health

# 注册为 Windows 服务（需 NSSM 或任务计划程序）
#   程序: D:\medvlm-venv\Scripts\python.exe
#   参数: -m medvlm serve --config D:\medvlm\configs\serve.local-gpu.yaml
#   失败重启: 1 分钟内 3 次，之后 5 分钟一次
```

### 5.4 回滚

- 模型与配置全部用版本目录（`models/Qwen2-VL-2B-Instruct@v1`），启动参数指向版本；
- 出问题改回上一个配置并重启即可，`doctor` 保证新配置在启动前就被拦住；
- 保留 `reports/` 与 trace，便于复现。

## 6. 部署形态对比

| 形态 | 适用 | 显存/内存 | 吞吐 | 备注 |
| --- | --- | --- | --- | --- |
| 单进程 4-bit（本服务） | 科室演示、单机预筛 | 1.5-2 GB | 低 | 最简单，已验证 |
| 单进程 bf16/4-bit + 多 worker | 小流量 API | 每 worker 独立显存 | 中 | GPU 上 worker 数 = 显存 / 单实例 |
| vLLM / TGI | 服务器多并发 | 按模型 | 高 | 需要 CUDA 版 torch + Linux 更稳 |
| GGUF + llama.cpp | 无 GPU 边缘机 | 1-2 GB 内存 | 中 | 未在本项目实现，列为下一步 |

## 7. 尚未验证 / 边界

- 只在合成图上测过，**没有真实临床数据**，不能据此判断医学效果；
- 4-bit 的数值稳定性（尤其长报告、复杂测量）未做系统评估；
- 8-bit/bf16 的 oversubscription 在长时间负载下的稳定性未测；
- 多并发、批处理、流式输出未压测；
- GGUF / vLLM 路线只有方案，没有实测。

## 8. 复现命令

```powershell
# 4-bit
D:\medvlm-venv\Scripts\python.exe -m medvlm diagnose `
  --backend qwen2_5_vl --model-path D:\medvlm-models\Qwen2-VL-2B-Instruct `
  --device-map cuda --quantization 4bit `
  --max-image-pixels 65536 --max-new-tokens 128 `
  --image data\samples\synthetic_ct.jpg
```
