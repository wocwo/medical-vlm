#!/usr/bin/env python3
"""把模型权重下载到指定目录（支持 ModelScope / hf-mirror、多线程分片、断点续传）。

为什么不用 ``huggingface-cli download``：

* 国内网络下 hf-mirror 常见 0.3-0.8 MB/s，而 ModelScope 同一模型可达 10 MB/s；
* 4 GB 级文件断线重下代价太高，这里按 4 个分片各自续传；
* 下载完做文件大小校验，失败可重复执行（幂等）。

用法::

    python scripts/fetch_model.py --repo qwen/Qwen2-VL-2B-Instruct --dest D:/medvlm-models
    python scripts/fetch_model.py --repo Qwen/Qwen2-VL-2B-Instruct --source hf-mirror --dest /data/models

下载完成后把 ``--dest/<模型名>`` 传给 ``medvlm serve --model-path`` 即可。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

USER_AGENT = "medvlm-fetch/0.2"
CHUNK_THRESHOLD = 32 * 1024 * 1024  # 超过 32MB 的文件才分片
RETRIES = 5

SOURCES = {
    "modelscope": {
        "files_api": "https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Root=",
        "file_url": "https://www.modelscope.cn/models/{repo}/resolve/master/{path}",
    },
    "hf-mirror": {
        "files_api": "https://hf-mirror.com/api/models/{repo}",
        "file_url": "https://hf-mirror.com/{repo}/resolve/main/{path}",
    },
}


def list_files(source: str, repo: str, timeout: float = 30.0) -> list[tuple[str, int]]:
    """返回 [(相对路径, 字节数)]。"""

    config = SOURCES[source]
    url = config["files_api"].format(repo=repo)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read())

    if source == "modelscope":
        entries = payload.get("Data", {}).get("Files", [])
        files = [
            (str(item["Path"]), int(item.get("Size", 0)))
            for item in entries
            if int(item.get("Size", 0)) > 0 and str(item.get("Path", "")) != ".gitattributes"
        ]
    else:
        files = [
            (str(item["rfilename"]), -1)
            for item in payload.get("siblings", [])
            if not str(item["rfilename"]).endswith(".gitattributes")
        ]
    if not files:
        raise RuntimeError(f"{source} 未返回文件列表：{repo}")
    return files


def plan_ranges(size: int, threads: int) -> list[tuple[int, int]]:
    """把 [0, size) 切成 threads 段，返回 [(start, end_exclusive)]。"""

    if size <= 0:
        return []
    threads = max(1, min(threads, size))
    chunk = math.ceil(size / threads)
    return [(start, min(size, start + chunk)) for start in range(0, size, chunk)]


def download_file(
    url: str,
    target: Path,
    *,
    threads: int = 4,
    size_hint: int = -1,
    log=print,
) -> Path:
    """下载单个文件到 target，支持分片续传与大小校验。"""

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    total = size_hint if size_hint > 0 else _remote_size(url)
    if total < 0:
        raise RuntimeError(f"无法获知文件大小: {url}")

    if target.exists() and target.stat().st_size == total:
        log(f"  跳过（已完整）: {target.name}")
        return target

    if total < CHUNK_THRESHOLD or threads <= 1:
        _download_range(url, 0, total, target, log=log, label=target.name)
    else:
        parts = [
            (start, end, target.with_name(f"{target.name}.part{index}"))
            for index, (start, end) in enumerate(plan_ranges(total, threads))
        ]

        def worker(job: tuple[int, int, Path]) -> None:
            start, end, part = job
            _download_range(url, start, end, part, log=log, label=part.name)

        with ThreadPoolExecutor(max_workers=len(parts)) as pool:
            list(pool.map(worker, parts))

        for part in parts:
            if not part[2].exists() or part[2].stat().st_size != part[1] - part[0]:
                raise RuntimeError(f"分片不完整: {part[2]}")
        _merge_parts(target, [item[2] for item in parts])

    actual = target.stat().st_size
    if actual != total:
        raise RuntimeError(f"大小校验失败: {target.name} 期望 {total} 实际 {actual}")
    return target


def _download_range(
    url: str,
    start: int,
    end: int,
    path: Path,
    *,
    log=print,
    label: str = "",
) -> None:
    """下载 [start, end) 到 path，若 path 已存在则从已有长度续传。"""

    expected = end - start
    for attempt in range(1, RETRIES + 1):
        existing = path.stat().st_size if path.exists() else 0
        if existing == expected:
            return
        if existing > expected:
            path.unlink()
            existing = 0
        headers = {"User-Agent": USER_AGENT, "Range": f"bytes={start + existing}-{end - 1}"}
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status == 200 and existing > 0:
                    # 服务端忽略了 Range，只能从头下载
                    existing = 0
                    path.unlink(missing_ok=True)
                with path.open("ab") as handle:
                    while True:
                        block = response.read(1024 * 256)
                        if not block:
                            break
                        handle.write(block)
                        existing += len(block)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            log(f"  重试 {attempt}/{RETRIES} {label}: {type(exc).__name__}")
            time.sleep(min(2 * attempt, 10))
            continue
        if path.stat().st_size == expected:
            return
    raise RuntimeError(f"下载失败（已重试 {RETRIES} 次）: {label}")


def _remote_size(url: str) -> int:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        length = response.headers.get("Content-Length")
    return int(length) if length else -1


def _merge_parts(target: Path, parts: Iterable[Path]) -> None:
    target.unlink(missing_ok=True)
    with target.open("wb") as output:
        for part in parts:
            with part.open("rb") as handle:
                while True:
                    block = handle.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
            part.unlink()


def build_file_url(source: str, repo: str, path: str) -> str:
    return SOURCES[source]["file_url"].format(repo=repo, path=urllib.parse.quote(path))


def model_dir_name(repo: str) -> str:
    return repo.rstrip("/").split("/")[-1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="下载模型权重（ModelScope / hf-mirror）")
    parser.add_argument("--repo", required=True, help="仓库名，例如 qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--dest", default="D:/medvlm-models", help="权重根目录")
    parser.add_argument("--source", choices=sorted(SOURCES), default="modelscope")
    parser.add_argument("--threads", type=int, default=4, help="单个文件的分片数")
    parser.add_argument("--only", nargs="*", help="只下载指定文件（相对路径）")
    args = parser.parse_args(argv)

    root = Path(args.dest)
    target_dir = root / model_dir_name(args.repo)
    files = list_files(args.source, args.repo)
    if args.only:
        wanted = set(args.only)
        files = [item for item in files if item[0] in wanted]
    total = sum(size for _, size in files if size > 0)
    print(f"来源 {args.source} · {len(files)} 个文件 · 约 {total / 1e9:.2f} GB")
    print(f"目标 {target_dir}")

    started = time.time()
    for path, size in files:
        url = build_file_url(args.source, args.repo, path)
        target = target_dir / path
        try:
            download_file(url, target, threads=args.threads, size_hint=size, log=print)
        except Exception as exc:
            print(f"失败: {path}: {exc}")
            return 1
    elapsed = time.time() - started
    print(f"完成: {target_dir}（{elapsed / 60:.1f} 分钟）")
    print(f'下一步: python -m medvlm diagnose --backend qwen2_5_vl --model-path "{target_dir}" --image data/samples/synthetic_ct.jpg')
    return 0


if __name__ == "__main__":
    sys.exit(main())
