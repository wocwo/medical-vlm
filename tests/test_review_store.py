from __future__ import annotations

from pathlib import Path

import pytest

from medvlm.review_store import ReviewStore, ReviewStoreError


def _record(review_id: str = "case-1", status: str = "awaiting_review") -> dict:
    return {
        "review_id": review_id,
        "request_id": f"req-{review_id}",
        "status": status,
        "created_at": "2026-01-01T00:00:00+00:00",
        "reviewed_at": None,
        "reviewer": None,
        "note": "",
        "model": "api-vlm:test",
        "profile": "cloud",
        "safe_mode": False,
        "trace_path": None,
        "verification": {"passed": True},
    }


def test_register_list_next_and_stats(tmp_path: Path) -> None:
    with ReviewStore(tmp_path / "reviews.sqlite") as store:
        store.register(_record("a"), out_dir=tmp_path / "a", group="abnormal")
        store.register(_record("b"), out_dir=tmp_path / "b", group="normal")
        assert [row["review_id"] for row in store.list()] == ["b", "a"]
        assert store.next_pending()["review_id"] == "a"
        stats = store.stats()
        assert stats["total"] == 2
        assert stats["awaiting_review"] == 2
        assert stats["approved"] == 0


def test_duplicate_registration_is_rejected(tmp_path: Path) -> None:
    with ReviewStore(tmp_path / "reviews.sqlite") as store:
        store.register(_record(), out_dir=tmp_path / "a")
        with pytest.raises(ReviewStoreError, match="已存在"):
            store.register(_record(), out_dir=tmp_path / "b")


def test_decide_writes_audit_event_and_is_idempotent(tmp_path: Path) -> None:
    with ReviewStore(tmp_path / "reviews.sqlite") as store:
        store.register(_record(), out_dir=tmp_path / "a")
        row = store.decide("case-1", status="approved", reviewer="Dr. A", note="ok")
        assert row["status"] == "approved"
        assert row["decision"] == "approve"
        assert row["reviewed_at"]
        assert [event["action"] for event in store.events("case-1")] == [
            "created",
            "approved",
        ]
        with pytest.raises(ReviewStoreError, match="只有 awaiting_review"):
            store.decide("case-1", status="rejected", reviewer="Dr. B")


def test_reject_updates_stats(tmp_path: Path) -> None:
    with ReviewStore(tmp_path / "reviews.sqlite") as store:
        store.register(_record(), out_dir=tmp_path / "a")
        store.decide("case-1", status="rejected", reviewer="Dr. A", note="bad")
        stats = store.stats()
        assert stats["rejected"] == 1
        assert stats["approval_rate"] == 0.0
        assert store.next_pending() is None


def test_invalid_status_is_rejected(tmp_path: Path) -> None:
    with ReviewStore(tmp_path / "reviews.sqlite") as store:
        with pytest.raises(ReviewStoreError, match="未知复核状态"):
            store.register(_record(status="done"), out_dir=tmp_path / "a")
        with pytest.raises(ReviewStoreError, match="未知复核状态"):
            store.list(status="done")


def test_empty_reviewer_is_rejected(tmp_path: Path) -> None:
    with ReviewStore(tmp_path / "reviews.sqlite") as store:
        store.register(_record(), out_dir=tmp_path / "a")
        with pytest.raises(ReviewStoreError, match="reviewer"):
            store.decide("case-1", status="approved", reviewer=" ")
