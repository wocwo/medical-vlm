"""账号、密码与会话令牌。

三条约束
--------
1. 不引第三方密码库：``hashlib.scrypt`` 是标准库，参数写在哈希串里，将来调参不影响旧用户。
2. 令牌只存哈希：数据库里看到令牌也登不进去，泄漏面更小。
3. 角色只有两种：``doctor`` 与 ``patient``。医生要把关复核，患者只能看自己的记录。
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from medvlm.storage import connect

ROLES = ("doctor", "patient")
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SALT_BYTES = 16
_KEY_BYTES = 32

USER_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    uid INTEGER PRIMARY KEY AUTOINCREMENT,
    username VARCHAR(64) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    role VARCHAR(16) NOT NULL,
    display_name VARCHAR(128) NOT NULL DEFAULT '',
    created_at VARCHAR(32) NOT NULL,
    patient_no VARCHAR(24) NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS auth_sessions (
    token_hash VARCHAR(64) PRIMARY KEY,
    uid INTEGER NOT NULL,
    created_at VARCHAR(32) NOT NULL,
    expires_at VARCHAR(32) NOT NULL
);
"""


class AuthError(ValueError):
    """用户名重复、密码错误、角色非法或令牌失效。"""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


def hash_password(password: str) -> str:
    if len(password) < 6:
        raise AuthError("密码至少 6 位")
    salt = secrets.token_bytes(_SALT_BYTES)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_KEY_BYTES
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_hex, digest_hex = stored.split("$")
    except ValueError:
        return False
    if scheme != "scrypt":
        return False
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=bytes.fromhex(salt_hex),
        n=int(n),
        r=int(r),
        p=int(p),
        dklen=len(bytes.fromhex(digest_hex)),
    )
    return hmac.compare_digest(digest.hex(), digest_hex)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class User:
    uid: int
    username: str
    role: str
    display_name: str = ""
    patient_no: str = ""

    @property
    def is_doctor(self) -> bool:
        return self.role == "doctor"

    def to_dict(self) -> dict[str, Any]:
        return {
            "uid": self.uid,
            "username": self.username,
            "role": self.role,
            "patient_no": self.patient_no,
            "display_name": self.display_name or self.username,
        }


class AuthStore:
    """两张表：``users`` 与 ``auth_sessions``。"""

    def __init__(self, path: str | None = None, *, conn: Any | None = None) -> None:
        self._connection = conn if conn is not None else connect_sqlite(path)
        self._init_schema()

    @classmethod
    def from_settings(cls, settings: Any) -> AuthStore:
        connection = connect(settings, sqlite_path=settings.workflow.review_db_path)
        return cls(conn=connection)

    @property
    def dialect(self) -> str:
        return getattr(self._connection, "dialect", "sqlite")

    def _init_schema(self) -> None:
        if self.dialect == "mysql":
            # MySQL 的表结构由 scripts/init_mysql.py 统一创建（TEXT 默认值等方言差异太多）。
            self._ensure_patient_no()
            return
        self._connection.executescript(USER_SCHEMA)
        self._ensure_patient_no()
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> AuthStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- 用户 -------------------------------------------------------------
    def _ensure_patient_no(self) -> None:
        """Add the patient number column to databases created before 0.35."""

        try:
            if self.dialect == "mysql":
                self._connection.execute(
                    "ALTER TABLE users ADD COLUMN patient_no VARCHAR(24) NOT NULL DEFAULT ''"
                )
            else:
                self._connection.execute(
                    "ALTER TABLE users ADD COLUMN patient_no VARCHAR(24) NOT NULL DEFAULT ''"
                )
        except Exception:  # noqa: BLE001 - column already there
            return
        self._connection.commit()

    def create_user(
        self, username: str, password: str, *, role: str = "patient", display_name: str = ""
    ) -> User:
        username = username.strip()
        if not username:
            raise AuthError("用户名不能为空")
        if role not in ROLES:
            raise AuthError(f"未知角色：{role!r}")
        created_at = _iso(utc_now())
        try:
            self._connection.execute(
                "INSERT INTO users (username, password_hash, role, display_name, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (username, hash_password(password), role, display_name, created_at),
            )
            self._connection.commit()
        except Exception as exc:  # noqa: BLE001 - 唯一键冲突统一翻译
            if "unique" in str(exc).lower() or "duplicate" in str(exc).lower():
                raise AuthError(f"用户名已存在：{username}") from exc
            raise
        user = self.get_user(username)
        assert user is not None
        return user

    def get_user(self, username: str) -> User | None:
        row = self._connection.execute(
            "SELECT uid, username, role, display_name, patient_no FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
        return _user(row) if row else None

    def _assign_patient_no(self, user: User) -> None:
        """Give every patient account a stable number; cases hang under it."""

        number = user.patient_no or f"P-{user.uid:04d}"
        self._connection.execute(
            "UPDATE users SET patient_no = ? WHERE uid = ?", (number, user.uid)
        )
        self._connection.commit()

    def patient_directory(self) -> dict[str, dict[str, str]]:
        """username -> patient number and display name, for grouping."""

        rows = self._connection.execute(
            "SELECT username, display_name, patient_no FROM users WHERE role = 'patient'"
        ).fetchall()
        return {
            str(row["username"]): {
                "patient_no": str(row["patient_no"] or ""),
                "display_name": str(row["display_name"] or ""),
            }
            for row in rows
        }

    def authenticate(self, username: str, password: str) -> User | None:
        row = self._connection.execute(
            "SELECT uid, username, role, display_name, patient_no, password_hash FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
        if row is None:
            return None
        if not verify_password(password, str(row["password_hash"])):
            return None
        user = _user(row)
        if user.role == "patient" and not user.patient_no:
            self._assign_patient_no(user)
            user = self.get_user(user.username) or user
        return user

    def count(self) -> int:
        row = self._connection.execute("SELECT COUNT(*) AS n FROM users").fetchone()
        return int(row["n"]) if row else 0

    # -- 令牌 -------------------------------------------------------------
    def issue_token(self, user: User, *, ttl_hours: float = 12.0) -> str:
        token = secrets.token_urlsafe(32)
        now = utc_now()
        self._connection.execute(
            "INSERT INTO auth_sessions (token_hash, uid, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (_token_hash(token), user.uid, _iso(now), _iso(now + timedelta(hours=ttl_hours))),
        )
        self._connection.commit()
        return token

    def user_for_token(self, token: str) -> User | None:
        if not token:
            return None
        row = self._connection.execute(
            """
            SELECT u.uid, u.username, u.role, u.display_name, u.patient_no, s.expires_at
            FROM auth_sessions s JOIN users u ON u.uid = s.uid
            WHERE s.token_hash = ?
            """,
            (_token_hash(token),),
        ).fetchone()
        if row is None:
            return None
        if str(row["expires_at"]) < _iso(utc_now()):
            self.revoke(token)
            return None
        return _user(row)

    def revoke(self, token: str) -> None:
        self._connection.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (_token_hash(token),))
        self._connection.commit()

    # -- 演示账号 ---------------------------------------------------------
    def ensure_demo_users(self, settings: Any) -> list[User]:
        created: list[User] = []
        for username, password, role in (
            (settings.auth.demo_doctor, settings.auth.demo_doctor_password, "doctor"),
            (settings.auth.demo_patient, settings.auth.demo_patient_password, "patient"),
        ):
            if self.get_user(username) is None:
                created.append(self.create_user(username, password, role=role))
        return created

    def usernames(self) -> Iterable[str]:
        rows = self._connection.execute("SELECT username FROM users ORDER BY uid").fetchall()
        return [str(row["username"]) for row in rows]


def _user(row: Any) -> User:
    return User(
        uid=int(row["uid"]),
        username=str(row["username"]),
        role=str(row["role"]),
        display_name=str(row["display_name"] or ""),
        patient_no=str((row["patient_no"] if "patient_no" in row.keys() else "") or ""),  # noqa: SIM118 - sqlite3.Row 的 in 是比值不是比键
    )


def connect_sqlite(path: str | None) -> Any:
    """给 ``AuthStore(path=...)`` 用的便捷连接（测试与脚本）。"""

    import sqlite3
    from pathlib import Path

    target = Path(path or "data/workflow/reviews.sqlite")
    target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(target), check_same_thread=False)
    connection.row_factory = sqlite3.Row
    return connection


__all__ = [
    "AuthError",
    "AuthStore",
    "ROLES",
    "User",
    "connect_sqlite",
    "hash_password",
    "verify_password",
]
