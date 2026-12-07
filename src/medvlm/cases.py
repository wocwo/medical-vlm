"""Patient case records: the hand-off between the patient page and the doctor page.

A patient submits symptoms and an optional image; the server stores a *case*
with a short, human-readable id (for example ``P-20261207-4A6F``). The doctor
opens that id, sees the same image and the patient's own words, and records a
deeper assessment.

The store is a single SQLite file plus one image per case, mirroring the review
store's layout so a pilot deployment only has to back up one directory.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CASE_STATUSES = ("new", "assessed", "closed")
IMAGE_NAME = "image.png"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_case_id(now: datetime | None = None) -> str:
    moment = now or datetime.now(timezone.utc)
    return f"P-{moment.strftime('%Y%m%d')}-{uuid.uuid4().hex[:4].upper()}"


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    created_at: str
    text: str
    severity: str
    summary: str
    impressions: list[dict[str, Any]] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)
    technical: list[str] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
    red_flags: list[str] = field(default_factory=list)
    quality: dict[str, Any] = field(default_factory=dict)
    image_path: str = ""
    status: str = "new"
    doctor: str = ""
    doctor_note: str = ""
    doctor_impression: str = ""
    assessed_at: str = ""
    agent_session_id: str = ""
    owner: str = ""

    @property
    def has_image(self) -> bool:
        return bool(self.image_path)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "created_at": self.created_at,
            "text": self.text,
            "severity": self.severity,
            "summary": self.summary,
            "impressions": list(self.impressions),
            "findings": list(self.findings),
            "technical": list(self.technical),
            "next_steps": list(self.next_steps),
            "red_flags": list(self.red_flags),
            "quality": dict(self.quality),
            "has_image": self.has_image,
            "status": self.status,
            "doctor": self.doctor,
            "doctor_note": self.doctor_note,
            "doctor_impression": self.doctor_impression,
            "assessed_at": self.assessed_at,
            "agent_session_id": self.agent_session_id,
            "owner": self.owner,
        }


class CaseStore:
    """SQLite-backed patient cases with one image directory per case."""

    def __init__(self, db_path: Path | str | None = None, *, conn: Any | None = None) -> None:
        if db_path is None and conn is None:
            raise ValueError("CaseStore 需要 db_path 或 conn")
        base = Path(db_path) if db_path is not None else Path("data/workflow/reviews.sqlite")
        self.db_path = base
        self.root = base.parent / "patient_cases"
        self.root.mkdir(parents=True, exist_ok=True)
        if conn is not None:
            self._connection = conn
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(str(self.db_path), timeout=10.0)
            self._connection.row_factory = sqlite3.Row
        self._dialect = getattr(self._connection, "dialect", "sqlite")
        if self._dialect != "mysql":
            # MySQL 的表由 scripts/init_mysql.py 建：TEXT 列不能带 DEFAULT，
            # 直接跑这份 SQLite DDL 会被 MySQL 拒绝（错误 1101）。
            self._connection.execute(
                """
            CREATE TABLE IF NOT EXISTS patient_cases (
                case_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                text TEXT NOT NULL,
                severity TEXT NOT NULL,
                summary TEXT NOT NULL,
                impressions TEXT NOT NULL,
                findings TEXT NOT NULL,
                technical TEXT NOT NULL,
                next_steps TEXT NOT NULL,
                red_flags TEXT NOT NULL,
                quality TEXT NOT NULL,
                image_path TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'new',
                doctor TEXT NOT NULL DEFAULT '',
                doctor_note TEXT NOT NULL DEFAULT '',
                doctor_impression TEXT NOT NULL DEFAULT '',
                assessed_at TEXT NOT NULL DEFAULT '',
                agent_session_id TEXT NOT NULL DEFAULT '',
                owner VARCHAR(64) NOT NULL DEFAULT ''
            )
            """
            )
        if self._dialect == "mysql":
            columns = {
                str(row["Field"])
                for row in self._connection.execute("SHOW COLUMNS FROM patient_cases")
            }
        else:
            columns = {
                str(row["name"])
                for row in self._connection.execute("PRAGMA table_info(patient_cases)")
            }
        if "agent_session_id" not in columns:
            # 0.29 之前的病例没有这一列，就地补上，不重建表。
            self._connection.execute(
                "ALTER TABLE patient_cases ADD COLUMN agent_session_id TEXT NOT NULL DEFAULT ''"
            )
        if "owner" not in columns:
            # 0.31 之前的病例没有归属人；补 '__legacy__' 让它们只对医生可见。
            self._connection.execute(
                "ALTER TABLE patient_cases ADD COLUMN owner VARCHAR(64) NOT NULL DEFAULT '__legacy__'"
            )
        self._connection.commit()

    def __enter__(self) -> CaseStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._connection.close()

    def case_dir(self, case_id: str) -> Path:
        return self.root / case_id

    def image_file(self, case_id: str) -> Path:
        return self.case_dir(case_id) / IMAGE_NAME

    def create(
        self,
        *,
        text: str,
        severity: str,
        summary: str,
        impressions: Iterable[dict[str, Any]],
        findings: Iterable[str],
        technical: Iterable[str],
        next_steps: Iterable[str],
        red_flags: Iterable[str],
        quality: dict[str, Any],
        image_bytes: bytes | None = None,
        owner: str = "",
    ) -> CaseRecord:
        case_id = new_case_id()
        created_at = utc_now()
        image_path = ""
        if image_bytes:
            directory = self.case_dir(case_id)
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / IMAGE_NAME
            target.write_bytes(image_bytes)
            image_path = str(target)
        self._connection.execute(
            """
            INSERT INTO patient_cases (
                case_id, created_at, text, severity, summary, impressions, findings,
                technical, next_steps, red_flags, quality, image_path, status, owner,
                doctor, doctor_note, doctor_impression, assessed_at, agent_session_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                case_id,
                created_at,
                text,
                severity,
                summary,
                json.dumps(list(impressions), ensure_ascii=False),
                json.dumps(list(findings), ensure_ascii=False),
                json.dumps(list(technical), ensure_ascii=False),
                json.dumps(list(next_steps), ensure_ascii=False),
                json.dumps(list(red_flags), ensure_ascii=False),
                json.dumps(dict(quality), ensure_ascii=False),
                image_path,
                "new",
                owner,
                "",
                "",
                "",
                "",
                "",
            ),
        )
        self._connection.commit()
        record = self.get(case_id)
        assert record is not None
        return record

    def get(self, case_id: str) -> CaseRecord | None:
        row = self._connection.execute(
            "SELECT * FROM patient_cases WHERE case_id = ?", (case_id,)
        ).fetchone()
        return self._row(row) if row else None

    def list(
        self, *, status: str | None = None, owner: str | None = None, limit: int = 50
    ) -> list[CaseRecord]:
        query = "SELECT * FROM patient_cases"
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if owner:
            clauses.append("owner = ?")
            params.append(owner)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(int(limit), 200)))
        rows = self._connection.execute(query, params).fetchall()
        return [self._row(row) for row in rows]

    def stats(self) -> dict[str, int]:
        rows = self._connection.execute(
            "SELECT status, COUNT(*) AS n FROM patient_cases GROUP BY status"
        ).fetchall()
        counts = {status: 0 for status in CASE_STATUSES}
        for row in rows:
            counts[str(row["status"])] = int(row["n"])
        counts["total"] = sum(counts[status] for status in CASE_STATUSES)
        return counts

    def assess(
        self,
        case_id: str,
        *,
        doctor: str,
        note: str,
        impression: str,
        status: str = "assessed",
    ) -> CaseRecord | None:
        if status not in CASE_STATUSES:
            raise ValueError(f"未知状态: {status}")
        cursor = self._connection.execute(
            """
            UPDATE patient_cases
            SET doctor = ?, doctor_note = ?, doctor_impression = ?, assessed_at = ?, status = ?
            WHERE case_id = ?
            """,
            (doctor.strip(), note.strip(), impression.strip(), utc_now(), status, case_id),
        )
        self._connection.commit()
        if cursor.rowcount == 0:
            return None
        return self.get(case_id)

    def attach_session(self, case_id: str, session_id: str) -> CaseRecord | None:
        """记下“这条病例的 AI 草稿出自哪个 Agent 会话”，供医生追溯。"""
        cursor = self._connection.execute(
            "UPDATE patient_cases SET agent_session_id = ? WHERE case_id = ?",
            (session_id.strip(), case_id),
        )
        self._connection.commit()
        if cursor.rowcount == 0:
            return None
        return self.get(case_id)

    def _row(self, row: sqlite3.Row) -> CaseRecord:
        return CaseRecord(
            case_id=str(row["case_id"]),
            created_at=str(row["created_at"]),
            text=str(row["text"]),
            severity=str(row["severity"]),
            summary=str(row["summary"]),
            impressions=list(json.loads(row["impressions"] or "[]")),
            findings=list(json.loads(row["findings"] or "[]")),
            technical=list(json.loads(row["technical"] or "[]")),
            next_steps=list(json.loads(row["next_steps"] or "[]")),
            red_flags=list(json.loads(row["red_flags"] or "[]")),
            quality=dict(json.loads(row["quality"] or "{}")),
            image_path=str(row["image_path"] or ""),
            status=str(row["status"]),
            owner=str(row["owner"] or ""),
            doctor=str(row["doctor"] or ""),
            doctor_note=str(row["doctor_note"] or ""),
            doctor_impression=str(row["doctor_impression"] or ""),
            assessed_at=str(row["assessed_at"] or ""),
            agent_session_id=str(row["agent_session_id"] or ""),
        )


__all__ = ["CASE_STATUSES", "CaseRecord", "CaseStore", "new_case_id", "utc_now"]
