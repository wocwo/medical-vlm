"""Windows runtime workarounds for the training environment.

The project venv is based on an Anaconda installation whose directory is still
on ``sys.path``.  That directory contains an older ``msvcp140.dll``; when torch
loads ``c10.dll`` the Windows loader can pick the old runtime and fail with
``WinError 1114``.  Loading the System32 VC runtime *before* torch fixes the
search order without changing the interpreter.

Call :func:`preload_vc_runtime` at the top of any script that imports torch.
It is a no-op on non-Windows platforms.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

_RUNTIME_DLLS = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")


def preload_vc_runtime() -> list[str]:
    """Preload the System32 Visual C++ runtime and return loaded names."""

    if sys.platform != "win32":
        return []
    system_root = Path(os.environ.get("SYSTEMROOT", r"C:\Windows"))
    loaded: list[str] = []
    for name in _RUNTIME_DLLS:
        path = system_root / "System32" / name
        if not path.exists():
            continue
        try:
            ctypes.WinDLL(str(path))
        except OSError:
            # A missing/old runtime is diagnosed later by torch; do not mask
            # the original import error here.
            continue
        loaded.append(name)
    return loaded
