"""Persistent action/observation event stream.

OpenHands treats the event stream as the source of truth: every action and
observation is written before the next step, so a session can be replayed,
inspected, or resumed.  This module is the small medical-domain equivalent.

It intentionally stores *summaries* rather than raw images or full prompts.
Large payloads belong in the session directory next to the event log, not in
every event record.
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class EventSource(str):
    """String constants keep the JSON self-describing and easy to filter."""

    USER = "user"
    AGENT = "agent"
    RUNTIME = "runtime"
    SYSTEM = "system"
    REVIEWER = "reviewer"


class EventType(str):
    SESSION_STARTED = "session_started"
    ACTION = "action"
    OBSERVATION = "observation"
    STATE_CHANGED = "state_changed"
    USER_DECISION = "user_decision"
    ERROR = "error"
    FINISHED = "finished"


@dataclass(frozen=True)
class Event:
    """One immutable entry in a session's event stream."""

    id: int
    session_id: str
    type: str
    source: str
    timestamp: str
    cause: int | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "type": self.type,
            "source": self.source,
            "timestamp": self.timestamp,
            "cause": self.cause,
            "payload": dict(self.payload),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Event:
        return cls(
            id=int(data["id"]),
            session_id=str(data["session_id"]),
            type=str(data["type"]),
            source=str(data["source"]),
            timestamp=str(data["timestamp"]),
            cause=int(data["cause"]) if data.get("cause") is not None else None,
            payload=dict(data.get("payload") or {}),
        )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_session_id(session_id: str) -> str:
    if not _SESSION_ID_RE.match(session_id or ""):
        raise ValueError(
            "session_id must be 1-128 chars of letters, digits, dot, dash or underscore"
        )
    return session_id


def new_session_id(prefix: str = "sess") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


class EventStore:
    """File-backed append-only event log.

    Layout::

        <root>/<session_id>/events/<id>.json
        <root>/<session_id>/agents_state.json   (written by AgentController)
        <root>/<session_id>/image.png           (written by AgentController)

    One file per event makes replay and partial inspection possible without
    loading the whole session.  Writes use a temp file + ``os.replace`` so a
    crash cannot leave a half-written JSON document.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def session_dir(self, session_id: str) -> Path:
        return self.root / validate_session_id(session_id)

    def events_dir(self, session_id: str) -> Path:
        return self.session_dir(session_id) / "events"

    def ensure_session(self, session_id: str) -> Path:
        path = self.events_dir(session_id)
        path.mkdir(parents=True, exist_ok=True)
        return self.session_dir(session_id)

    def append(
        self,
        session_id: str,
        event_type: str,
        source: str,
        payload: Mapping[str, Any] | None = None,
        *,
        cause: int | None = None,
    ) -> Event:
        sid = validate_session_id(session_id)
        with self._lock:
            events_dir = self.events_dir(sid)
            events_dir.mkdir(parents=True, exist_ok=True)
            event_id = self._next_id(events_dir)
            event = Event(
                id=event_id,
                session_id=sid,
                type=str(event_type),
                source=str(source),
                timestamp=utc_now(),
                cause=cause,
                payload=dict(payload or {}),
            )
            self._write_event(events_dir / f"{event_id}.json", event.to_dict())
            return event

    def list(self, session_id: str, *, after: int = 0) -> list[Event]:
        sid = validate_session_id(session_id)
        events_dir = self.events_dir(sid)
        if not events_dir.exists():
            return []
        events: list[Event] = []
        for path in sorted(events_dir.glob("*.json"), key=self._path_id):
            event_id = self._path_id(path)
            if event_id <= after:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                events.append(Event.from_dict(data))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"corrupt event file: {path}") from exc
        return events

    def latest(self, session_id: str) -> Event | None:
        events = self.list(session_id)
        return events[-1] if events else None

    def count(self, session_id: str) -> int:
        return len(self.list(session_id))

    def session_ids(self) -> list[str]:
        """列出本事件目录下的会话 ID（只返回名字合法的目录）。"""
        if not self.root.exists():
            return []
        return sorted(
            path.name
            for path in self.root.iterdir()
            if path.is_dir() and _SESSION_ID_RE.match(path.name)
        )

    def clear(self, session_id: str) -> None:
        sid = validate_session_id(session_id)
        with self._lock:
            session_dir = self.session_dir(sid)
            if not session_dir.exists():
                return
            for path in sorted(session_dir.rglob("*"), reverse=True):
                if path.is_file():
                    path.unlink()
                elif path.is_dir():
                    path.rmdir()

    # ------------------------------------------------------------------ helpers
    def _next_id(self, events_dir: Path) -> int:
        ids = [self._path_id(path) for path in events_dir.glob("*.json")]
        return max(ids, default=0) + 1

    @staticmethod
    def _path_id(path: Path) -> int:
        try:
            return int(path.stem)
        except ValueError:
            return 0

    @staticmethod
    def _write_event(path: Path, data: Mapping[str, Any]) -> None:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)


__all__ = [
    "Event",
    "EventSource",
    "EventStore",
    "EventType",
    "new_session_id",
    "utc_now",
    "validate_session_id",
]
