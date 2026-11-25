"""病例注册表：SQLite 只存“输入 + 状态 + 结果”，大对象（图片/报告）在磁盘。"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL,
    current_image TEXT NOT NULL,
    prior_image TEXT,
    question TEXT NOT NULL,
    modality TEXT NOT NULL DEFAULT 'CT',
    current_date TEXT NOT NULL DEFAULT '',
    prior_date TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    result_json TEXT,
    error TEXT,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    reviewer TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reviews_case ON reviews(case_id, id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    patient_id: str
    current_image: str
    prior_image: str | None
    question: str
    modality: str
    current_date: str
    prior_date: str
    status: str
    attempts: int
    result: dict[str, Any] | None
    error: str | None
    updated_at: str

    def spec(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "patient_id": self.patient_id,
            "current_image": self.current_image,
            "prior_image": self.prior_image,
            "question": self.question,
            "modality": self.modality,
            "current_date": self.current_date,
            "prior_date": self.prior_date,
        }


class CaseStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> CaseStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def upsert(self, spec: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT INTO cases (
                case_id, patient_id, current_image, prior_image, question,
                modality, current_date, prior_date, status, attempts, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?)
            ON CONFLICT(case_id) DO UPDATE SET
                patient_id=excluded.patient_id,
                current_image=excluded.current_image,
                prior_image=excluded.prior_image,
                question=excluded.question,
                modality=excluded.modality,
                current_date=excluded.current_date,
                prior_date=excluded.prior_date,
                updated_at=excluded.updated_at
            """,
            (
                str(spec["case_id"]),
                str(spec["patient_id"]),
                str(spec["current_image"]),
                str(spec["prior_image"]) if spec.get("prior_image") else None,
                str(spec.get("question") or ""),
                str(spec.get("modality") or "CT"),
                str(spec.get("current_date") or ""),
                str(spec.get("prior_date") or ""),
                _now(),
            ),
        )
        self.conn.commit()

    def mark_attempt(self, case_id: str) -> int:
        # 新 attempt 一开始就进入 running 并清空旧结果：
        # 如果进程在 save_result 之前崩溃，注册表不会误以为上一轮已经完成。
        self.conn.execute(
            """
            UPDATE cases
            SET attempts=attempts+1, status='running', result_json=NULL,
                error=NULL, updated_at=?
            WHERE case_id=?
            """,
            (_now(), case_id),
        )
        self.conn.commit()
        row = self.conn.execute(
            "SELECT attempts FROM cases WHERE case_id=?", (case_id,)
        ).fetchone()
        return int(row["attempts"]) if row else 0

    def set_status(self, case_id: str, status: str, *, error: str | None = None) -> None:
        self.conn.execute(
            "UPDATE cases SET status=?, error=?, updated_at=? WHERE case_id=?",
            (status, error, _now(), case_id),
        )
        self.conn.commit()

    def save_result(self, case_id: str, result: dict[str, Any]) -> None:
        status = str(result.get("status") or "failed")
        error = result.get("error")
        self.conn.execute(
            """
            UPDATE cases
            SET status=?, result_json=?, error=?, updated_at=?
            WHERE case_id=?
            """,
            (status, json.dumps(result, ensure_ascii=False), error, _now(), case_id),
        )
        self.conn.commit()

    def get(self, case_id: str) -> CaseRecord | None:
        row = self.conn.execute(
            "SELECT * FROM cases WHERE case_id=?", (case_id,)
        ).fetchone()
        return self._row(row) if row else None

    def list(self) -> list[CaseRecord]:
        rows = self.conn.execute(
            "SELECT * FROM cases ORDER BY patient_id, case_id"
        ).fetchall()
        return [self._row(row) for row in rows]

    def add_review(
        self, case_id: str, decision: str, *, reviewer: str = "", note: str = ""
    ) -> None:
        self.conn.execute(
            "INSERT INTO reviews (case_id, decision, reviewer, note, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (case_id, decision, reviewer, note, _now()),
        )
        self.conn.commit()

    def reviews(self, case_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT decision, reviewer, note, created_at FROM reviews "
            "WHERE case_id=? ORDER BY id",
            (case_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def _row(self, row: sqlite3.Row) -> CaseRecord:
        result = json.loads(row["result_json"]) if row["result_json"] else None
        return CaseRecord(
            case_id=row["case_id"],
            patient_id=row["patient_id"],
            current_image=row["current_image"],
            prior_image=row["prior_image"],
            question=row["question"],
            modality=row["modality"],
            current_date=row["current_date"],
            prior_date=row["prior_date"],
            status=row["status"],
            attempts=int(row["attempts"]),
            result=result,
            error=row["error"],
            updated_at=row["updated_at"],
        )


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    """读取 manifest；图片相对路径按 manifest 所在目录解析。"""

    manifest_path = Path(path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases: Iterable[dict[str, Any]]
    if isinstance(raw, dict):
        cases = raw.get("cases", [])
    elif isinstance(raw, list):
        cases = raw
    else:
        raise ValueError("manifest 必须是 JSON 对象或数组")

    base = manifest_path.parent
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in cases:
        if not isinstance(item, dict):
            raise ValueError("manifest.cases 的每一项必须是对象")
        for key in ("case_id", "patient_id", "current_image"):
            if not item.get(key):
                raise ValueError(f"manifest 缺字段: {key}")
        case_id = str(item["case_id"])
        if not CASE_ID_RE.fullmatch(case_id):
            raise ValueError(f"manifest 的 case_id 非法（只允许字母/数字/._-）: {case_id!r}")
        if case_id in seen:
            raise ValueError(f"manifest 中 case_id 重复: {case_id}")
        seen.add(case_id)
        current = Path(str(item["current_image"]))
        prior = item.get("prior_image")
        spec = {
            "case_id": case_id,
            "patient_id": str(item["patient_id"]),
            "current_image": str(current if current.is_absolute() else base / current),
            "prior_image": (
                str(Path(str(prior)) if Path(str(prior)).is_absolute() else base / Path(str(prior)))
                if prior
                else None
            ),
            "question": str(item.get("question") or "请分析这两次影像的变化。"),
            "modality": str(item.get("modality") or "CT"),
            "current_date": str(item.get("current_date") or ""),
            "prior_date": str(item.get("prior_date") or ""),
        }
        out.append(spec)
    return out


def find_case(specs: Iterable[dict[str, Any]], case_id: str) -> dict[str, Any]:
    for spec in specs:
        if spec["case_id"] == case_id:
            return spec
    raise KeyError(f"manifest 中找不到 case_id={case_id}")
