"""Windows 上 torch 的 DLL 加载兼容层。

背景：部分机器（同时装有 Anaconda / CUDA Toolkit）在导入 CUDA 版 torch 时会报

    OSError: [WinError 1114] 动态链接库(DLL)初始化例程失败。
    Error loading "...\\torch\\lib\\c10.dll" or one of its dependencies.

原因是 Windows 按 PATH 解析 c10.dll 的依赖，可能命中 Anaconda/CUDA Toolkit 里的旧 DLL。
用 ``ctypes.WinDLL(c10.dll, winmode=8)``（LOAD_WITH_ALTERED_SEARCH_PATH）先加载一次，
让依赖从 torch/lib 解析，再导入 torch 即可正常使用 CUDA。

注意：必须在**第一次** ``import torch`` 之前预加载。Windows 会缓存“初始化失败”的 DLL，
失败后再补救无效（同一进程内重试仍报 1114）。
"""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import os
import sys
from types import ModuleType

logger = logging.getLogger(__name__)


def import_torch() -> ModuleType:
    """导入 torch；Windows 上先预加载 c10.dll，避免 PATH 中的 DLL 抢占依赖。"""

    if sys.platform == "win32":
        _preload_c10_quietly()

    import torch  # noqa: PLC0415 - 必须在预加载之后

    return torch


def _preload_c10_quietly() -> None:
    try:
        _preload_c10()
    except Exception as exc:  # 预加载失败不阻塞正常导入（CPU 版 torch 通常不需要）
        logger.debug("c10.dll 预加载跳过: %s", exc)


def _preload_c10() -> None:
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.origin:
        return
    lib_dir = os.path.join(os.path.dirname(spec.origin), "lib")
    c10 = os.path.join(lib_dir, "c10.dll")
    if not os.path.exists(c10):
        return
    os.add_dll_directory(lib_dir)
    ctypes.WinDLL(c10, winmode=8)  # LOAD_WITH_ALTERED_SEARCH_PATH = 0x8
