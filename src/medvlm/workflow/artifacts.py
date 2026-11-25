"""每例产物：result.json + report/draft + trace.jsonl。

目录约定 ``<artifacts_dir>/<case_id>/``。强制重跑时先把旧产物移到
``history/<timestamp>/``，避免覆盖后无法解释“上次为什么通过”。
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ARTIFACT_FILES = ("result.json", "report.md", "draft.md", "review.json", "trace.jsonl")


def case_dir(root: str | Path, case_id: str) -> Path:
    return Path(root) / case_id


def archive_existing(out_dir: str | Path) -> Path | None:
    directory = Path(out_dir)
    if not directory.is_dir():
        return None
    existing = [directory / name for name in ARTIFACT_FILES if (directory / name).exists()]
    if not existing:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    history = directory / "history" / stamp
    history.mkdir(parents=True, exist_ok=True)
    for path in existing:
        shutil.move(str(path), str(history / path.name))
    return history


def write_artifacts(
    out_dir: str | Path, payload: dict[str, Any], *, trace_path: str | Path | None
) -> dict[str, str]:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = payload.get("report") or ""
    status = str(payload.get("status") or "")
    report_path = directory / "report.md"
    draft_path = directory / "draft.md"
    if report and status in {"completed", "refused"}:
        report_path.write_text(str(report), encoding="utf-8")
        draft_path.unlink(missing_ok=True)
    elif report and status == "awaiting_review":
        draft_path.write_text(str(report), encoding="utf-8")
        report_path.unlink(missing_ok=True)
    else:
        report_path.unlink(missing_ok=True)
        draft_path.unlink(missing_ok=True)

    review = payload.get("review")
    if review:
        (directory / "review.json").write_text(
            json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    written = {
        "result": str(directory / "result.json"),
        "trace": str(trace_path) if trace_path else "",
    }
    if report_path.exists():
        written["report"] = str(report_path)
    if draft_path.exists():
        written["draft"] = str(draft_path)
    return written
