"""文本侧的最小脱敏。

只处理“明显可以直接定位个人”的字段：身份证、手机号、邮箱、姓名标签。
临床描述、CT 值、ROI 面积必须保留，否则会把医学事实洗掉。
"""

from __future__ import annotations

import re

_ID_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_NAME_RE = re.compile(r"(姓名|患者姓名)\s*[:：]\s*[^\s，,；;]+")


def deidentify_text(text: str) -> str:
    """替换明显 PHI；保留数值和临床描述。"""

    if not text:
        return text
    redacted = _ID_RE.sub("[ID]", text)
    redacted = _PHONE_RE.sub("[PHONE]", redacted)
    redacted = _EMAIL_RE.sub("[EMAIL]", redacted)
    return _NAME_RE.sub(r"\1：[NAME]", redacted)


__all__ = ["deidentify_text"]
