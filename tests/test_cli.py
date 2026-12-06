from __future__ import annotations

import json
from pathlib import Path

import pytest

from medvlm.cli import main
from medvlm.config import PROJECT_ROOT

SEED_KB = PROJECT_ROOT / "data" / "kb" / "seed_kb.jsonl"
SAMPLE_IMAGE = PROJECT_ROOT / "data" / "eval" / "hallucination" / "images" / "syn-abn-001.png"
EVAL_SET = PROJECT_ROOT / "data" / "eval" / "sample_eval.jsonl"


def test_version_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert "medvlm" in capsys.readouterr().out


def test_build_index_command(tmp_path: Path, capsys):
    index_dir = tmp_path / "idx"
    code = main(["index", "--kb", str(SEED_KB), "--index-dir", str(index_dir), "--rebuild"])
    assert code == 0
    assert (index_dir / "manifest.json").exists()
    stats = json.loads(capsys.readouterr().out)
    assert stats["documents"] >= 20


def test_rag_query_command(tmp_path: Path, capsys):
    index_dir = tmp_path / "idx"
    assert main(["index", "--kb", str(SEED_KB), "--index-dir", str(index_dir)]) == 0
    capsys.readouterr()
    assert main(["rag-query", "--query", "脑出血 CT", "--index-dir", str(index_dir)]) == 0
    assert "脑出血" in capsys.readouterr().out


def test_diagnose_command_json(tmp_path: Path, capsys):
    index_dir = tmp_path / "idx"
    assert (
        main(
            [
                "diagnose",
                "--mock",
                "--image",
                str(SAMPLE_IMAGE),
                "--prompt",
                "这张 CT 有出血吗",
                "--index-dir",
                str(index_dir),
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["success"] is True
    assert "mock" in payload["model"]
    assert payload["references"]


def test_diagnose_command_without_rag(tmp_path: Path, capsys):
    code = main(
        [
            "diagnose",
            "--mock",
            "--no-rag",
            "--image",
            str(SAMPLE_IMAGE),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rag_enabled"] is False


def test_evaluate_command(tmp_path: Path, capsys):
    index_dir = tmp_path / "idx"
    out_dir = tmp_path / "reports"
    code = main(
        [
            "evaluate",
            "--mock",
            "--dataset",
            str(EVAL_SET),
            "--index-dir",
            str(index_dir),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert code == 0
    reports = list(out_dir.glob("eval-*.json"))
    assert reports
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["count"] == 3
    assert report["failed"] == 0
    assert "bleu" in report["metrics"]


def test_rag_query_rejects_disabled_rag(capsys):
    code = main(["rag-query", "--query", "脑出血", "--no-rag"])
    assert code == 2


def test_agent_run_writes_outputs(tmp_path: Path, capsys):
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
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "completed"
    assert payload["steps"]
    assert (out_dir / "result.json").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "trace.jsonl").exists()
    events = [
        json.loads(line)["event"]
        for line in (out_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert events[0] == "start"
    assert events[-1] == "end"
    start = json.loads((out_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert start["profile"] == "local"


def test_agent_event_session_writes_replayable_events(tmp_path: Path, capsys):
    sessions = tmp_path / "sessions"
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
            "rule",
            "--events",
            str(sessions),
            "--confirmation-mode",
            "--auto-confirm",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "completed"
    session_dirs = [path for path in sessions.iterdir() if path.is_dir()]
    assert len(session_dirs) == 1
    event_files = sorted((session_dirs[0] / "events").glob("*.json"))
    assert event_files
    event_types = [
        json.loads(path.read_text(encoding="utf-8"))["type"] for path in event_files
    ]
    assert "session_started" in event_types
    assert "action" in event_types
    assert "observation" in event_types
    assert "user_decision" in event_types
    assert "finished" in event_types
    assert (session_dirs[0] / "state.json").exists()


def test_agent_review_records_session_and_tools(tmp_path: Path, capsys):
    out_dir = tmp_path / "case"
    sessions = tmp_path / "sessions"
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
            "rule",
            "--events",
            str(sessions),
            "--auto-confirm",
            "--out",
            str(out_dir),
            "--review",
            "--json",
        ]
    )
    assert code == 0
    capsys.readouterr()
    review = json.loads((out_dir / "review.json").read_text(encoding="utf-8"))
    provenance = review["provenance"]
    session_id = next(path.name for path in sessions.iterdir() if path.is_dir())
    assert provenance["session_id"] == session_id
    assert provenance["planner"] == "rule"
    assert provenance["source"] == "agent_session"
    assert provenance["model"]
    tools = [step["tool"] for step in provenance["steps"] if step.get("tool")]
    assert "imaging.measure" in tools
    assert provenance["fact_keys"]


def test_agent_hybrid_profile_requires_api_config(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "agent",
                "run",
                "--mock",
                "--no-rag",
                "--image",
                str(SAMPLE_IMAGE),
                "--prompt",
                "这张 CT 有没有出血？",
                "--profile",
                "hybrid",
            ]
        )
    assert excinfo.value.code == 2
    assert "api_model" in capsys.readouterr().err


def test_no_fallback_requires_llm_planner():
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
            "--no-fallback",
        ]
    )
    assert code == 2


def test_unknown_command_exits():
    with pytest.raises(SystemExit):
        main(["nope"])
