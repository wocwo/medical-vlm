from __future__ import annotations

from pathlib import Path

from medvlm.cli import main
from medvlm.review import create_review
from medvlm.review_store import ReviewStore


def test_review_cli_updates_queue(tmp_path: Path) -> None:
    out_dir = tmp_path / "case"
    record = create_review(
        out_dir,
        report="影像所见：测试。",
        image="x.png",
        prompt="p",
        model="api-vlm:test",
        profile="cloud",
        request_id="req-1",
        review_id="case-1",
    )
    db = tmp_path / "reviews.sqlite"
    with ReviewStore(db) as store:
        store.register(record, out_dir=out_dir, group="abnormal")

    assert main(["agent", "review", "--dir", str(out_dir), "--approve", "--reviewer", "Dr. A", "--db", str(db)]) == 0
    with ReviewStore(db) as store:
        assert store.get("case-1")["status"] == "approved"
        assert store.stats()["approved"] == 1
