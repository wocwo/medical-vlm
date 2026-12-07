"""Create the MySQL schema MedVLM needs.

Usage::

    python scripts/init_mysql.py --dsn mysql://medvlm:pass@127.0.0.1:3307/medvlm
    python scripts/init_mysql.py --print-sql          # 只打印 DDL

The tables mirror the SQLite schemas in ``auth.py`` / ``cases.py`` /
``review_store.py``; MySQL does not accept ``TEXT`` primary keys or
``AUTOINCREMENT``, so keys are ``VARCHAR`` and integer ids are
``AUTO_INCREMENT``.
"""

from __future__ import annotations

import argparse
import sys

TABLES = [
    """
    CREATE TABLE IF NOT EXISTS users (
        uid INT AUTO_INCREMENT PRIMARY KEY,
        username VARCHAR(64) NOT NULL UNIQUE,
        password_hash VARCHAR(255) NOT NULL,
        role VARCHAR(16) NOT NULL,
        display_name VARCHAR(128) NOT NULL DEFAULT '',
        created_at VARCHAR(32) NOT NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS auth_sessions (
        token_hash VARCHAR(64) PRIMARY KEY,
        uid INT NOT NULL,
        created_at VARCHAR(32) NOT NULL,
        expires_at VARCHAR(32) NOT NULL,
        KEY idx_auth_sessions_uid (uid)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS patient_cases (
        case_id VARCHAR(64) PRIMARY KEY,
        created_at VARCHAR(32) NOT NULL,
        text TEXT NOT NULL,
        severity VARCHAR(16) NOT NULL,
        summary TEXT NOT NULL,
        impressions TEXT NOT NULL,
        findings TEXT NOT NULL,
        technical TEXT NOT NULL,
        next_steps TEXT NOT NULL,
        red_flags TEXT NOT NULL,
        quality TEXT NOT NULL,
        image_path VARCHAR(512) NOT NULL DEFAULT '',
        status VARCHAR(16) NOT NULL DEFAULT 'new',
        doctor VARCHAR(64) NOT NULL DEFAULT '',
        doctor_note TEXT NOT NULL,
        doctor_impression TEXT NOT NULL,
        assessed_at VARCHAR(32) NOT NULL DEFAULT '',
        agent_session_id VARCHAR(64) NOT NULL DEFAULT '',
        owner VARCHAR(64) NOT NULL DEFAULT '',
        KEY idx_cases_owner (owner),
        KEY idx_cases_status (status)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS reviews (
        review_id VARCHAR(64) PRIMARY KEY,
        case_id VARCHAR(64) NOT NULL,
        group_name VARCHAR(64) NULL,
        expected_action VARCHAR(32) NULL,
        out_dir VARCHAR(512) NOT NULL,
        status VARCHAR(32) NOT NULL,
        decision VARCHAR(32) NULL,
        reviewer VARCHAR(64) NULL,
        note TEXT NULL,
        model VARCHAR(128) NULL,
        profile VARCHAR(64) NULL,
        created_at VARCHAR(32) NOT NULL,
        reviewed_at VARCHAR(32) NULL,
        latency_ms DOUBLE NULL,
        verifier_passed INT NULL,
        safe_mode INT NULL,
        result_path VARCHAR(512) NULL,
        trace_path VARCHAR(512) NULL,
        KEY idx_reviews_status (status)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS review_events (
        id INT AUTO_INCREMENT PRIMARY KEY,
        review_id VARCHAR(64) NOT NULL,
        action VARCHAR(32) NOT NULL,
        reviewer VARCHAR(64) NULL,
        note TEXT NULL,
        created_at VARCHAR(32) NOT NULL,
        KEY idx_review_events_review (review_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="创建 MedVLM 的 MySQL 表")
    parser.add_argument("--dsn", default="", help="mysql://user:pass@host:port/db")
    parser.add_argument("--print-sql", action="store_true", help="只打印 DDL")
    args = parser.parse_args(argv)

    if args.print_sql:
        for statement in TABLES:
            print(statement.strip() + ";\n")
        return 0

    dsn = args.dsn or "mysql://medvlm:medvlm-demo-2026@127.0.0.1:3307/medvlm"
    try:
        import pymysql
    except ImportError:
        print("缺少 pymysql：pip install pymysql", file=sys.stderr)
        return 2

    from medvlm.storage import _parse_mysql_dsn  # 与运行期共用同一套解析

    params = _parse_mysql_dsn(dsn)
    database = params.pop("database")
    try:
        conn = pymysql.connect(database=database, autocommit=True, **params)
    except Exception as exc:  # noqa: BLE001 - 直接把原因打给用户
        print(f"连接失败：{exc}", file=sys.stderr)
        return 1

    try:
        with conn.cursor() as cursor:
            for statement in TABLES:
                cursor.execute(statement)
            cursor.execute("SHOW TABLES")
            tables = [row[0] for row in cursor.fetchall()]
        print(f"数据库 {database} 就绪，表：{', '.join(tables)}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
