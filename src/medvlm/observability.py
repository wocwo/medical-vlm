"""日志与请求上下文。

保持零依赖：只用标准库 logging + contextvars。
每条日志自动带上 request_id，便于在多并发请求里定位问题。
"""

from __future__ import annotations

import contextvars
import logging
import sys
import uuid

_request_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("medvlm_request_id", default=None)

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003 - stdlib signature
        request_id = _request_id.get()
        record.request_id = request_id or "-"
        return True


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def set_request_id(request_id: str | None) -> contextvars.Token:
    return _request_id.set(request_id)


def reset_request_id(token: contextvars.Token) -> None:
    _request_id.reset(token)


def current_request_id() -> str | None:
    return _request_id.get()


def configure_logging(level: str = "INFO") -> None:
    """幂等地配置根 logger。"""

    root = logging.getLogger()
    if getattr(root, "_medvlm_configured", False):
        root.setLevel(level.upper())
        return

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(f"{_FORMAT} | rid=%(request_id)s"))
    handler.addFilter(_RequestIdFilter())

    root.handlers = [handler]
    root.setLevel(level.upper())
    root._medvlm_configured = True  # type: ignore[attr-defined]

    # 降低第三方库噪音
    for noisy in ("httpx", "urllib3", "multipart"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
