"""EventStore contract tests: persistence, ordering, replay, safety."""

from __future__ import annotations

from pathlib import Path

import pytest

from medvlm.agent.events import EventSource, EventStore, EventType


def test_event_store_appends_and_replays(tmp_path: Path):
    store = EventStore(tmp_path / "events")
    first = store.append(
        "sess-a",
        EventType.SESSION_STARTED,
        EventSource.SYSTEM,
        {"question": "CT 有没有出血？"},
    )
    second = store.append(
        "sess-a",
        EventType.ACTION,
        EventSource.AGENT,
        {"tool": "imaging.quality"},
        cause=first.id,
    )

    assert first.id == 1
    assert second.id == 2
    assert second.cause == first.id

    reloaded = EventStore(tmp_path / "events")
    events = reloaded.list("sess-a")
    assert [event.id for event in events] == [1, 2]
    assert events[0].payload["question"] == "CT 有没有出血？"
    assert events[1].payload["tool"] == "imaging.quality"
    assert events[1].cause == 1
    assert reloaded.latest("sess-a").id == 2
    assert reloaded.count("sess-a") == 2


def test_event_store_filter_after_id(tmp_path: Path):
    store = EventStore(tmp_path / "events")
    for i in range(4):
        store.append("sess-b", EventType.OBSERVATION, EventSource.RUNTIME, {"i": i})
    assert [event.id for event in store.list("sess-b", after=2)] == [3, 4]


def test_event_store_clear_removes_session(tmp_path: Path):
    store = EventStore(tmp_path / "events")
    store.append("sess-c", EventType.SESSION_STARTED, EventSource.USER)
    assert store.count("sess-c") == 1
    store.clear("sess-c")
    assert store.count("sess-c") == 0


@pytest.mark.parametrize("session_id", ["../escape", "a/b", "", "x" * 129])
def test_event_store_rejects_unsafe_session_id(tmp_path: Path, session_id: str):
    store = EventStore(tmp_path / "events")
    with pytest.raises(ValueError):
        store.append(session_id, EventType.ACTION, EventSource.AGENT)
