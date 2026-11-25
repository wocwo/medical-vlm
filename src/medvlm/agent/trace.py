"""Trace：把每一步决策、工具结果、预算事件写成 JSONL。

为什么不用普通日志：
* JSONL 结构化，能直接喂给评测/回放脚本；
* 每次请求一个文件，面试演示时可以直接打开给面试官看“第 3 步检索到了什么”；
* 失败路径（未知工具、预算耗尽、无进展）也必须留痕，否则无法解释为什么降级。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TraceRecorder:
    def __init__(
        self, path: str | Path | None, request_id: str, *, append: bool = False
    ) -> None:
        self.path = Path(path) if path else None
        self.request_id = request_id
        self._handle: Any = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a" if append else "w", encoding="utf-8")

    def event(self, kind: str, **payload: Any) -> None:
        if self._handle is None:
            return
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "request_id": self.request_id,
            "event": kind,
            **payload,
        }
        self._handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._handle.flush()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> TraceRecorder:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
