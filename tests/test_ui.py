from __future__ import annotations

import importlib.util

import pytest

from medvlm.server.ui import build_ui


def test_ui_reports_missing_gradio(settings, monkeypatch):
    if importlib.util.find_spec("gradio") is not None:
        pytest.skip("环境已安装 gradio，跳过缺依赖提示测试")
    with pytest.raises(RuntimeError, match="gradio"):
        build_ui(settings)
