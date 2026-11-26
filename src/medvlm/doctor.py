"""部署前体检：torch / GPU / 显存 / 模型文件 / 索引 / 磁盘。

``medvlm doctor`` 的目标是让「真机部署」有一份可执行的检查清单：
不是看日志猜，而是逐项给出 ok/fail 与修复建议，并以退出码表达结果。
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from medvlm.config import Settings, resolve_path

# 量化后权重占 bf16 的比例（粗估）
WEIGHT_SCALE = {
    "none": 1.0,  # bf16
    "8bit": 0.5,
    "4bit": 0.3,
}
VRAM_OVERHEAD_GB = 0.5
GB = 1024**3


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    hint: str = ""

    def render(self) -> str:
        mark = "OK  " if self.ok else "FAIL"
        line = f"[{mark}] {self.name:12s} {self.detail}"
        if not self.ok and self.hint:
            line += f"\n              -> {self.hint}"
        return line


def collect(settings: Settings) -> list[Check]:
    return [
        check_python(),
        check_deployment(settings),
        check_torch(settings),
        check_model_files(settings),
        check_index(settings),
        check_disk(settings),
    ]


def check_python() -> Check:
    version = sys.version.split()[0]
    ok = sys.version_info >= (3, 10)
    return Check("python", ok, version, "需要 Python >= 3.10")


def check_deployment(settings: Settings) -> Check:
    deployment = settings.deployment
    labels = {
        "local": "全部本地，不上传图像或文本",
        "hybrid": "本地影像 Reporter + API 文本 Planner",
        "cloud": "API Planner + API Vision Reporter",
    }
    label = labels.get(deployment.profile, deployment.profile)
    api_key = os.environ.get(deployment.api_key_env, "").strip()
    if deployment.profile != "local" and not api_key:
        return Check(
            "deployment",
            False,
            f"{deployment.profile}：{label}；未设置 {deployment.api_key_env}",
            f"设置环境变量 {deployment.api_key_env}，或改用 local profile",
        )
    detail = f"{deployment.profile}：{label}"
    if deployment.profile != "local":
        detail += f"；{deployment.api_base_url} / {deployment.api_model}"
    return Check("deployment", True, detail)


def check_torch(settings: Settings) -> Check:
    if settings.deployment.profile == "cloud":
        return Check("cuda", True, "cloud profile 使用 API Reporter，不需要本地 GPU")

    try:
        from medvlm._bootstrap import import_torch

        torch = import_torch()
    except Exception as exc:  # torch 缺失或 DLL 加载失败
        return Check(
            "torch", False, f"{type(exc).__name__}: {str(exc)[:80]}", "pip install 'medvlm[vl]'"
        )

    if not torch.cuda.is_available():
        if settings.model.quantization != "none" or settings.model.device_map != "cpu":
            return Check(
                "cuda",
                False,
                f"torch {torch.__version__} 无可用 CUDA",
                "安装 CUDA 版 torch，或改用 --quantization none --device-map cpu",
            )
        return Check("cuda", True, "不可用（CPU 模式，符合配置）")

    free, total = torch.cuda.mem_get_info()
    needed = estimate_vram_gb(settings)
    ok = free / GB >= needed
    detail = (
        f"{torch.cuda.get_device_name(0)} free={free / GB:.2f}GB "
        f"total={total / GB:.2f}GB need~{needed:.1f}GB"
    )
    hint = "关闭占用显存的程序，或改用 4bit / 更小模型"
    return Check("cuda", ok, detail, hint)


def check_model_files(settings: Settings) -> Check:
    if settings.deployment.profile == "cloud":
        return Check("model", True, "cloud profile 使用 API Reporter，不检查本地权重")
    path = Path(settings.model.name_or_path)
    if not path.exists():
        return Check(
            "model",
            False,
            f"找不到 {path}",
            "用 scripts/fetch_model.py 下载权重，或修正 model.name_or_path",
        )
    missing = [name for name in ("config.json",) if not (path / name).exists()]
    shards = sorted(path.glob("*.safetensors"))
    if missing or not shards:
        return Check("model", False, "权重目录不完整（缺 config.json 或 safetensors）", "重新下载权重")
    size_gb = sum(shard.stat().st_size for shard in shards) / GB
    return Check("model", True, f"{len(shards)} 个分片，{size_gb:.2f}GB，{path}")


def check_index(settings: Settings) -> Check:
    if not settings.rag.enabled:
        return Check("rag", True, "已禁用")
    index_dir = resolve_path(settings.rag.index_dir)
    kb_path = resolve_path(settings.rag.kb_path)
    if (index_dir / "manifest.json").exists():
        return Check("rag", True, f"索引就绪：{index_dir}")
    if settings.rag.auto_build_index and kb_path.exists():
        return Check("rag", True, f"索引缺失，启动时会自动构建（KB {kb_path.name}）")
    return Check(
        "rag", False, f"索引缺失：{index_dir}", "运行 python -m medvlm index --rebuild"
    )


def check_disk(settings: Settings) -> Check:
    target = Path(settings.model.name_or_path)
    anchor = target if target.exists() else Path.cwd()
    try:
        usage = shutil.disk_usage(anchor)
    except OSError as exc:
        return Check("disk", False, f"无法读取磁盘信息: {exc}")
    free_gb = usage.free / GB
    return Check("disk", free_gb >= 1.0, f"{anchor.drive or anchor} 可用 {free_gb:.1f}GB", "清理磁盘")


def estimate_vram_gb(settings: Settings) -> float:
    """按 bf16 权重体积 × 量化比例 + 固定开销，估算显存需求。"""

    path = Path(settings.model.name_or_path)
    size_gb = 0.0
    if path.exists():
        size_gb = sum(shard.stat().st_size for shard in path.glob("*.safetensors")) / GB
    if size_gb <= 0:
        return 3.0  # 未知时给一个保守值
    scale = WEIGHT_SCALE.get(settings.model.quantization, 1.0)
    return round(size_gb * scale + VRAM_OVERHEAD_GB, 2)
