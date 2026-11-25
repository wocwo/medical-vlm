from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from fetch_model import build_file_url, model_dir_name, plan_ranges  # noqa: E402


def test_plan_ranges_covers_whole_file():
    ranges = plan_ranges(100, 4)
    assert ranges[0][0] == 0
    assert ranges[-1][1] == 100
    assert sum(end - start for start, end in ranges) == 100
    for (_, end), (next_start, _) in zip(ranges, ranges[1:], strict=False):
        assert end == next_start


def test_plan_ranges_handles_small_and_zero():
    assert plan_ranges(0, 4) == []
    assert plan_ranges(3, 8) == [(0, 1), (1, 2), (2, 3)]


def test_build_file_url_quotes_paths():
    url = build_file_url("modelscope", "qwen/Qwen2-VL-2B-Instruct", "sub dir/config.json")
    assert url.startswith("https://www.modelscope.cn/models/qwen/Qwen2-VL-2B-Instruct/resolve/master/")
    assert "sub%20dir" in url


def test_build_file_url_hf_mirror():
    url = build_file_url("hf-mirror", "Qwen/Qwen2-VL-2B-Instruct", "config.json")
    assert url == "https://hf-mirror.com/Qwen/Qwen2-VL-2B-Instruct/resolve/main/config.json"


def test_model_dir_name():
    assert model_dir_name("qwen/Qwen2-VL-2B-Instruct") == "Qwen2-VL-2B-Instruct"
    assert model_dir_name("Qwen/Qwen2-VL-2B-Instruct/") == "Qwen2-VL-2B-Instruct"
