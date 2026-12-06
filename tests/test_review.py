from __future__ import annotations

import json
from pathlib import Path

import pytest

from medvlm.cli import main
from medvlm.config import PROJECT_ROOT
from medvlm.review import (
    ReviewError,
    approve_review,
    create_review,
    load_review,
    reject_review,
)

SAMPLE_IMAGE = PROJECT_ROOT / "data" / "eval" / "hallucination" / "images" / "syn-abn-001.png"


def _draft(tmp_path: Path, *, report: str = "Findings: clear lungs.\nImpression: no acute disease."):
    return create_review(
        tmp_path,
        report=report,
        image="demo.png",
        prompt="Report this chest radiograph.",
        model="api-vlm:test",
        profile="cloud",
        request_id="req-1",
        trace_path="trace.jsonl",
        facts=[{"key": "measure", "kind": "measurement"}],
    )


def test_create_review_writes_draft_and_record(tmp_path: Path):
    record = _draft(tmp_path)
    assert record["status"] == "awaiting_review"
    assert record["reviewer"] is None
    assert (tmp_path / "draft.md").read_text(encoding="utf-8").startswith("Findings:")
    assert not (tmp_path / "report.md").exists()
    loaded = load_review(tmp_path)
    assert loaded["request_id"] == "req-1"
    assert loaded["facts"][0]["key"] == "measure"


def test_create_review_records_draft_provenance(tmp_path: Path):
    record = create_review(
        tmp_path,
        report="Findings: clear.",
        image="demo.png",
        prompt="Report this.",
        model="mock",
        profile="local",
        provenance={
            "source": "agent_session",
            "session_id": "sess-abc",
            "planner": "rule",
            "steps": [{"step": 1, "action": "tool", "tool": "imaging.quality", "ok": True}],
        },
    )
    assert record["provenance"]["session_id"] == "sess-abc"
    assert load_review(tmp_path)["provenance"]["planner"] == "rule"


def test_create_review_defaults_provenance_to_empty(tmp_path: Path):
    record = _draft(tmp_path)
    assert record["provenance"] == {}


def test_create_review_refuses_existing_record(tmp_path: Path):
    _draft(tmp_path)
    with pytest.raises(ReviewError, match="已存在"):
        _draft(tmp_path)


def test_create_review_refuses_existing_final_report(tmp_path: Path):
    (tmp_path / "report.md").write_text("old", encoding="utf-8")
    with pytest.raises(ReviewError, match="最终报告"):
        _draft(tmp_path)


def test_approve_writes_final_report(tmp_path: Path):
    _draft(tmp_path)
    record = approve_review(tmp_path, reviewer="Dr. Chen", note="ok")
    assert record["status"] == "approved"
    assert record["reviewer"] == "Dr. Chen"
    assert record["final_path"] == "report.md"
    assert (tmp_path / "report.md").read_text(encoding="utf-8").startswith("Findings:")


def test_approve_uses_edited_report(tmp_path: Path):
    _draft(tmp_path)
    approve_review(
        tmp_path,
        reviewer="Dr. Chen",
        report="Findings: revised.\nImpression: approved.",
    )
    assert "revised" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_reject_does_not_write_final_report(tmp_path: Path):
    _draft(tmp_path)
    record = reject_review(tmp_path, reviewer="Dr. Chen", note="not acceptable")
    assert record["status"] == "rejected"
    assert record["final_path"] is None
    assert not (tmp_path / "report.md").exists()
    assert (tmp_path / "draft.md").exists()


def test_cannot_review_twice(tmp_path: Path):
    _draft(tmp_path)
    approve_review(tmp_path, reviewer="Dr. Chen")
    with pytest.raises(ReviewError, match="只有"):
        approve_review(tmp_path, reviewer="Dr. Chen")


def test_reviewer_is_required(tmp_path: Path):
    _draft(tmp_path)
    with pytest.raises(ReviewError, match="reviewer"):
        approve_review(tmp_path, reviewer="  ")


def test_empty_report_is_rejected(tmp_path: Path):
    with pytest.raises(ReviewError, match="为空"):
        _draft(tmp_path, report="   ")


def test_agent_run_review_then_approve(tmp_path: Path, capsys):
    out_dir = tmp_path / "run"
    code = main(
        [
            "agent",
            "run",
            "--mock",
            "--no-rag",
            "--image",
            str(SAMPLE_IMAGE),
            "--prompt",
            "这张 CT 有没有出血？",
            "--planner",
            "fake",
            "--script",
            "imaging.quality,imaging.measure,finalize",
            "--out",
            str(out_dir),
            "--review",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["review"]["status"] == "awaiting_review"
    assert (out_dir / "draft.md").exists()
    assert not (out_dir / "report.md").exists()

    code = main(
        [
            "agent",
            "review",
            "--dir",
            str(out_dir),
            "--approve",
            "--reviewer",
            "Dr. Test",
            "--note",
            "ok",
            "--json",
        ]
    )
    assert code == 0
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "approved"
    assert (out_dir / "report.md").exists()
