"""Adapters：把 Ports 接到具体实现（本地模型 / HTTP API / mock）。"""

from medvlm.adapters.router import ModelBundle, resolve_models

__all__ = ["ModelBundle", "resolve_models"]
