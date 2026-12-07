"""SQLite 复核队列：文件级 ``review.json`` 的索引与审计。

文件仍是报告与复核记录的唯一来源；SQLite 只负责：

* 按状态列出待复核/已复核病例；
* 记录每次 approve/reject 的动作与时间；
* 给批量脚本汇总吞吐、延迟和通过率。

这样单机演示不需要数据库也能跑，多病例时又能查询队列，不会把
``review.json`` 变成唯一入口。
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STATUSES = ("awaiting_review", "approved", "rejected")


class ReviewStoreError(ValueError):
    """复核队列表不存在、重复注册或状态非法。"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ReviewStore:
    """很小的 SQLite 队列；一个进程内一个连接。"""

    def __init__(self, path: str | Path | None = None, *, conn: Any | None = None) -> None:
        self.path = Path(path) if path is not None else None
        if conn is not None:
            self._conn = conn
        elif self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.path))
            self._conn.row_factory = sqlite3.Row
        else:
            raise ValueError("ReviewStore 需要 path 或 conn")
        self._init_schema()

    def _init_schema(self) -> None:
        if getattr(self._conn, "dialect", "sqlite") == "mysql":
            # MySQL 的表由 scripts/init_mysql.py 建（TEXT 列不能带 DEFAULT）。
            return
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS reviews (
                review_id TEXT PRIMARY KEY,
                case_id TEXT NOT NULL,
                group_name TEXT,
                expected_action TEXT,
                out_dir TEXT NOT NULL,
                status TEXT NOT NULL,
                decision TEXT,
                reviewer TEXT,
                note TEXT NOT NULL DEFAULT '',
                model TEXT,
                profile TEXT,
                created_at TEXT NOT NULL,
                reviewed_at TEXT,
                latency_ms REAL,
                verifier_passed INTEGER,
                safe_mode INTEGER,
                result_path TEXT,
                trace_path TEXT
            );
            CREATE TABLE IF NOT EXISTS review_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                review_id TEXT NOT NULL,
                action TEXT NOT NULL,
                reviewer TEXT,
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ReviewStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def register(
        self,
        record: dict[str, Any],
        *,
        out_dir: str | Path,
        case_id: str | None = None,
        group: str | None = None,
        expected_action: str | None = None,
        latency_ms: float | None = None,
        result_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """登记一份 ``review.json``；同一 review_id 不允许重复。"""

        review_id = str(record.get("review_id") or record.get("request_id") or "")
        if not review_id:
            raise ReviewStoreError("review 记录缺少 review_id/request_id")
        status = record.get("status")
        if status not in STATUSES:
            raise ReviewStoreError(f"未知复核状态：{status!r}")
        verification = record.get("verification") or {}
        verifier_passed = verification.get("passed") if isinstance(verification, dict) else None
        try:
            self._conn.execute(
                """
                INSERT INTO reviews (
                    review_id, case_id, group_name, expected_action, out_dir,
                    status, decision, reviewer, note, model, profile,
                    created_at, reviewed_at, latency_ms, verifier_passed,
                    safe_mode, result_path, trace_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    review_id,
                    case_id or review_id,
                    group,
                    expected_action,
                    str(out_dir),
                    status,
                    record.get("decision"),
                    record.get("reviewer"),
                    record.get("note") or "",
                    record.get("model"),
                    record.get("profile"),
                    record.get("created_at") or _now(),
                    record.get("reviewed_at"),
                    latency_ms,
                    None if verifier_passed is None else int(bool(verifier_passed)),
                    int(bool(record.get("safe_mode"))),
                    str(result_path) if result_path else None,
                    record.get("trace_path"),
                ),
            )
            self._event(review_id, "created", None, "")
            self._conn.commit()
        except sqlite3.IntegrityError as exc:
            raise ReviewStoreError(f"复核记录已存在：{review_id}") from exc
        return self.get(review_id)

    def _event(self, review_id: str, action: str, reviewer: str | None, note: str) -> None:
        self._conn.execute(
            "INSERT INTO review_events (review_id, action, reviewer, note, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (review_id, action, reviewer, note, _now()),
        )

    def get(self, review_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT * FROM reviews WHERE review_id = ?", (review_id,)
        ).fetchone()
        if row is None:
            raise ReviewStoreError(f"找不到复核记录：{review_id}")
        return dict(row)

    def list(self, *, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if status is not None and status not in STATUSES:
            raise ReviewStoreError(f"未知复核状态：{status!r}")
        sql = "SELECT * FROM reviews"
        params: list[Any] = []
        if status:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY created_at DESC, review_id DESC LIMIT ?"
        params.append(max(1, limit))
        return [dict(row) for row in self._conn.execute(sql, params).fetchall()]

    def next_pending(self) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM reviews WHERE status = 'awaiting_review' "
            "ORDER BY created_at ASC, review_id ASC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None

    def decide(
        self,
        review_id: str,
        *,
        status: str,
        reviewer: str,
        note: str = "",
    ) -> dict[str, Any]:
        """更新状态并写一条审计事件；不替代文件级 approve/reject。"""

        if status not in {"approved", "rejected"}:
            raise ReviewStoreError(f"decision 状态必须是 approved/rejected：{status!r}")
        current = self.get(review_id)
        if current["status"] != "awaiting_review":
            raise ReviewStoreError(
                f"当前状态为 {current['status']!r}，只有 awaiting_review 可以复核"
            )
        if not reviewer.strip():
            raise ReviewStoreError("reviewer 不能为空")
        now = _now()
        self._conn.execute(
            "UPDATE reviews SET status=?, decision=?, reviewer=?, note=?, reviewed_at=? "
            "WHERE review_id=?",
            (
                status,
                "approve" if status == "approved" else "reject",
                reviewer.strip(),
                note.strip(),
                now,
                review_id,
            ),
        )
        self._event(
            review_id,
            "approved" if status == "approved" else "rejected",
            reviewer.strip(),
            note.strip(),
        )
        self._conn.commit()
        return self.get(review_id)

    def events(self, review_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM review_events WHERE review_id = ? ORDER BY id ASC", (review_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def stats(self) -> dict[str, Any]:
        rows = self._conn.execute(
            "SELECT status, COUNT(*) AS n FROM reviews GROUP BY status"
        ).fetchall()
        counts = {str(row["status"]): int(row["n"]) for row in rows}
        total = sum(counts.values())
        latencies = [
            float(row["latency_ms"])
            for row in self._conn.execute(
                "SELECT latency_ms FROM reviews WHERE latency_ms IS NOT NULL"
            ).fetchall()
        ]
        approved = counts.get("approved", 0)
        decided = approved + counts.get("rejected", 0)
        return {
            "total": total,
            "awaiting_review": counts.get("awaiting_review", 0),
            "approved": approved,
            "rejected": counts.get("rejected", 0),
            "approval_rate": (approved / decided) if decided else 0.0,
            "mean_latency_ms": (sum(latencies) / len(latencies)) if latencies else 0.0,
        }

    def drop(self) -> None:
        """测试/演示清理用；生产不要调用。"""

        self._conn.execute("DROP TABLE IF EXISTS review_events")
        self._conn.execute("DROP TABLE IF EXISTS reviews")
        self._conn.commit()


__all__ = ["ReviewStore", "ReviewStoreError", "STATUSES"]
