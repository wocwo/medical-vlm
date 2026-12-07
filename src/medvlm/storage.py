"""数据库连接层：默认 SQLite，可选 MySQL。

为什么不是 ORM
--------------
这个项目的数据访问只有三张表（复核队列、患者病例、账号令牌），SQL 都是手写的短语句。
引 SQLAlchemy 会把"看得见的 SQL"变成"看不见的会话状态"，也会让单机演示多一个依赖。

所以这里只做一件事：把 sqlite3 的连接接口原样搬到 MySQL 上——

* 语句里继续写 ``?`` 占位符，MySQL 适配器在发送前换成 ``%s``；
* ``INTEGER PRIMARY KEY AUTOINCREMENT`` 在 MySQL 下换成 ``AUTO_INCREMENT``；
* 行对象同时支持 ``row["列名"]``、``row[0]`` 与 ``dict(row)``，和 ``sqlite3.Row`` 一致。

上层（``ReviewStore`` / ``CaseStore`` / ``AuthStore``）因此不需要关心后端类型，
只需要在构造时传入 ``connect(settings)`` 的结果。
"""

from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from medvlm.config import Settings

#: DSN 支持的两种写法：``mysql://user:pass@host:3306/medvlm`` 或
#: ``user:pass@host:3306/medvlm``（不写 scheme 时按 mysql 处理）。
_MYSQL_SCHEMES = {"mysql", "mysql+pymysql"}


class StorageError(RuntimeError):
    """数据库不可用、DSN 非法或缺少驱动。"""


class Row(Mapping[str, Any]):
    """同时支持列名与下标访问的行，语义对齐 ``sqlite3.Row``。"""

    __slots__ = ("_values", "_names")

    def __init__(self, names: Iterable[str], values: Iterable[Any]) -> None:
        self._names = tuple(names)
        self._values = tuple(values)

    def keys(self) -> list[str]:  # type: ignore[override]
        return list(self._names)

    def __getitem__(self, key: str | int) -> Any:
        if isinstance(key, int):
            return self._values[key]
        return self._values[self._names.index(key)]

    def __iter__(self) -> Iterator[str]:  # type: ignore[override]
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        pairs = ", ".join(
            f"{name}={value!r}" for name, value in zip(self._names, self._values, strict=False)
        )
        return f"Row({pairs})"


class _MysqlCursor:
    """把 pymysql 的 DictCursor 包成 sqlite3.Cursor 的样子。"""

    def __init__(
        self,
        cursor: Any,
        columns: list[str],
        rows: list[tuple[Any, ...]],
        lastrowid: int,
        rowcount: int = -1,
    ) -> None:
        self._cursor = cursor
        self._columns = columns
        self._rows = rows
        self.lastrowid = lastrowid
        self.rowcount = rowcount

    def fetchone(self) -> Row | None:
        return Row(self._columns, self._rows[0]) if self._rows else None

    def fetchall(self) -> list[Row]:
        return [Row(self._columns, values) for values in self._rows]

    def __iter__(self) -> Iterator[Row]:
        return iter(self.fetchall())


class MysqlConnection:
    """sqlite3.Connection 的最小替身：execute / executescript / commit / close。"""

    dialect = "mysql"

    def __init__(self, connection: Any, options: dict[str, Any] | None = None) -> None:
        self._conn = connection
        self._options = dict(options or {})
        self._lock = threading.RLock()

    def _ensure_alive(self) -> None:
        """数据库重启后，长连接会失效；执行前 ping 一次并重连。"""

        try:
            self._conn.ping(reconnect=True)
            return
        except Exception:  # noqa: BLE001 - 旧连接已不可用，直接重建
            pass
        if not self._options:
            return
        import pymysql

        self._conn = pymysql.connect(
            **self._options,
            cursorclass=pymysql.cursors.DictCursor,
            autocommit=True,
            connect_timeout=5,
        )

    # -- sqlite3 兼容接口 -------------------------------------------------
    def execute(self, sql: str, params: Iterable[Any] = ()) -> _MysqlCursor:
        adapted = _to_mysql_sql(sql)
        with self._lock:
            self._ensure_alive()
            cursor = self._conn.cursor()
            try:
                cursor.execute(adapted, tuple(params))
            except Exception as exc:  # noqa: BLE001 - 唯一键冲突要翻译成 sqlite 的异常
                cursor.close()
                if exc.__class__.__name__ == "IntegrityError":
                    raise sqlite3.IntegrityError(str(exc)) from exc
                raise
            if cursor.description:
                columns = [item[0] for item in cursor.description]
                # DictCursor 返回 dict，转成按列顺序的 tuple，和 sqlite3 的行一致
                rows = [tuple(row[column] for column in columns) for row in cursor.fetchall()]
            else:
                columns = []
                rows = []
            lastrowid = int(cursor.lastrowid or 0)
            rowcount = int(cursor.rowcount if cursor.rowcount is not None else -1)
            cursor.close()
        return _MysqlCursor(cursor, columns, list(rows), lastrowid, rowcount)

    def executescript(self, script: str) -> None:
        for statement in _split_statements(script):
            self.execute(statement)

    def commit(self) -> None:
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> MysqlConnection:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


_AUTOINCREMENT = re.compile(r"INTEGER\s+PRIMARY\s+KEY\s+AUTOINCREMENT", re.IGNORECASE)


def _to_mysql_sql(sql: str) -> str:
    """把 SQLite 方言改写成 MySQL 方言（只处理本项目用到的三种差异）。"""

    adapted = _AUTOINCREMENT.sub("INTEGER PRIMARY KEY AUTO_INCREMENT", sql)
    # 语句里没有百分号字面量，直接替换占位符即可；``%`` 需要转义成 ``%%``。
    return adapted.replace("%", "%%").replace("?", "%s")


def _split_statements(script: str) -> list[str]:
    return [line.strip() for line in script.split(";") if line.strip()]


def _parse_mysql_dsn(dsn: str) -> dict[str, Any]:
    raw = dsn.strip()
    if not raw:
        raise StorageError("storage.mysql_dsn 为空：需要形如 mysql://user:pass@host:3306/medvlm")
    if "://" not in raw:
        raw = "mysql://" + raw
    parsed = urlparse(raw)
    if parsed.scheme not in _MYSQL_SCHEMES:
        raise StorageError(f"不支持的 DSN scheme：{parsed.scheme!r}")
    if not parsed.hostname:
        raise StorageError("DSN 缺少主机名")
    database = parsed.path.lstrip("/")
    if not database:
        raise StorageError("DSN 缺少数据库名")
    return {
        "host": parsed.hostname,
        "port": parsed.port or 3306,
        "user": unquote(parsed.username or ""),
        "password": unquote(parsed.password or ""),
        "database": database,
        "charset": "utf8mb4",
    }


def connect_mysql(dsn: str) -> MysqlConnection:
    """建立一条 MySQL 连接；缺驱动时给出可执行的修复提示。"""

    try:
        import pymysql
    except ImportError as exc:  # pragma: no cover - 只在缺依赖时触发
        raise StorageError("缺少 pymysql：pip install pymysql") from exc

    options = _parse_mysql_dsn(dsn)
    try:
        connection = pymysql.connect(
            **options,
            cursorclass=pymysql.cursors.DictCursor,
            autocommit=True,
            connect_timeout=5,
        )
    except Exception as exc:  # noqa: BLE001 - 连接失败原因要原样透出
        raise StorageError(f"连接 MySQL 失败：{exc}") from exc
    return MysqlConnection(connection, options)


def connect(settings: Settings, *, sqlite_path: str | Path) -> Any:
    """按配置返回连接：SQLite 返回原生 ``sqlite3.Connection``，MySQL 返回适配器。

    ``sqlite_path`` 是 SQLite 模式下要打开的文件；MySQL 模式忽略它，所有表都建在
    DSN 指定的库里（表名带前缀区分用途，见各 Store 的 CREATE TABLE）。
    """

    backend = (settings.storage.backend or "sqlite").lower()
    if backend == "mysql":
        return connect_mysql(settings.storage.mysql_dsn)
    if backend != "sqlite":
        raise StorageError(f"未知存储后端：{backend!r}（可选 sqlite / mysql）")

    path = Path(sqlite_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), check_same_thread=False)
    connection.row_factory = sqlite3.Row
    return connection
