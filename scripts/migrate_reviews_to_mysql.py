"""Copy the review queue from SQLite into MySQL.

The workbench wrote reviews into `data/workflow/reviews.sqlite` before 0.31.0.
After switching the storage backend to MySQL the table is empty, so copy the
existing rows over once. Missing rows only: running it twice is harmless.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from medvlm.storage import connect_mysql  # noqa: E402

COLUMNS = (
    "review_id",
    "case_id",
    "group_name",
    "expected_action",
    "out_dir",
    "status",
    "decision",
    "reviewer",
    "note",
    "model",
    "profile",
    "created_at",
    "reviewed_at",
    "latency_ms",
    "verifier_passed",
    "safe_mode",
    "result_path",
    "trace_path",
)


def migrate(sqlite_path: Path, dsn: str) -> tuple[int, int]:
    source = sqlite3.connect(sqlite_path)
    source.row_factory = sqlite3.Row
    rows = source.execute(
        f"SELECT {', '.join(COLUMNS)} FROM reviews ORDER BY created_at"
    ).fetchall()
    source.close()

    conn = connect_mysql(dsn)
    copied = 0
    skipped = 0
    placeholders = ", ".join(["?"] * len(COLUMNS))
    for row in rows:
        exists = conn.execute(
            "SELECT 1 FROM reviews WHERE review_id = ?", (row["review_id"],)
        ).fetchone()
        if exists:
            skipped += 1
            continue
        conn.execute(
            f"INSERT INTO reviews ({', '.join(COLUMNS)}) VALUES ({placeholders})",
            tuple(row[column] for column in COLUMNS),
        )
        copied += 1
    conn.commit()
    conn.close()
    return copied, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把 SQLite 里的复核队列复制到 MySQL")
    parser.add_argument(
        "--sqlite",
        default=str(ROOT / "data" / "workflow" / "reviews.sqlite"),
        help="SQLite 复核库路径",
    )
    parser.add_argument("--dsn", required=True, help="mysql://user:pass@host:port/db")
    args = parser.parse_args(argv)

    copied, skipped = migrate(Path(args.sqlite), args.dsn)
    print(f"复制 {copied} 条，已存在 {skipped} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
