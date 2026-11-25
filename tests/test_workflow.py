"""M2 工作流的单元测试：注册表、对比、图、复核、恢复、CLI。

全部使用 MockVLM 与仓库内合成图，不依赖 GPU / 权重 / 网络。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

from medvlm.config import PROJECT_ROOT, Settings
from medvlm.models.mock import MockVLM
from medvlm.workflow import CaseRunner
from medvlm.workflow.compare import compare_measurements
from medvlm.workflow.store import CaseStore, find_case, load_manifest

SAMPLE_IMAGE = PROJECT_ROOT / "data" / "eval" / "hallucination" / "images" / "syn-abn-001.png"


def make_settings(tmp_path: Path) -> Settings:
    settings = Settings()
    settings.workflow.db_path = tmp_path / "cases.sqlite"
    settings.workflow.checkpoint_path = tmp_path / "checkpoints.sqlite"
    settings.workflow.artifacts_dir = tmp_path / "artifacts"
    settings.workflow.review_required = False
    settings.rag.enabled = False
    return settings


def make_runner(tmp_path: Path) -> CaseRunner:
    settings = make_settings(tmp_path)
    return CaseRunner(settings, model=MockVLM(), rag=None)


def make_spec(case_id: str = "case-1") -> dict:
    return {
        "case_id": case_id,
        "patient_id": "patient-1",
        "current_image": str(SAMPLE_IMAGE),
        "prior_image": str(SAMPLE_IMAGE),
        "question": "和上次相比，病灶有没有增大？",
        "modality": "CT",
        "current_date": "2025-11-01",
        "prior_date": "2025-06-01",
    }


# --------------------------------------------------------------------- store
def test_store_round_trip_and_reviews(tmp_path: Path):
    store = CaseStore(tmp_path / "cases.sqlite")
    try:
        spec = make_spec()
        store.upsert(spec)
        record = store.get("case-1")
        assert record is not None
        assert record.patient_id == "patient-1"
        assert record.status == "pending"

        assert store.mark_attempt("case-1") == 1
        assert store.mark_attempt("case-1") == 2
        store.set_status("case-1", "failed", error="boom")
        assert store.get("case-1").error == "boom"

        store.save_result("case-1", {"case_id": "case-1", "status": "completed"})
        assert store.get("case-1").status == "completed"
        assert store.get("case-1").result["status"] == "completed"

        store.add_review("case-1", "approve", reviewer="dr", note="ok")
        reviews = store.reviews("case-1")
        assert reviews[0]["decision"] == "approve"
        assert reviews[0]["reviewer"] == "dr"
    finally:
        store.close()


def test_mark_attempt_clears_previous_result(tmp_path: Path):
    store = CaseStore(tmp_path / "cases.sqlite")
    try:
        store.upsert(make_spec())
        store.mark_attempt("case-1")
        store.save_result(
            "case-1",
            {"case_id": "case-1", "status": "completed", "report": "old"},
        )
        assert store.mark_attempt("case-1") == 2
        record = store.get("case-1")
    finally:
        store.close()
    assert record is not None
    assert record.status == "running"
    assert record.result is None
    assert record.attempts == 2


def test_load_manifest_resolves_relative_paths(tmp_path: Path):
    image = tmp_path / "images" / "a.png"
    image.parent.mkdir()
    image.write_bytes(b"not-a-real-png")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "case_id": "c1",
                        "patient_id": "p1",
                        "current_image": "images/a.png",
                        "question": "q",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    specs = load_manifest(manifest)
    assert Path(specs[0]["current_image"]) == image
    assert find_case(specs, "c1")["case_id"] == "c1"
    with pytest.raises(KeyError):
        find_case(specs, "nope")


def test_load_manifest_rejects_path_like_case_id(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"cases": [{**make_spec(), "case_id": "../../escape"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="case_id"):
        load_manifest(manifest)


def test_load_manifest_rejects_duplicate_case_id(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "cases": [
                    {"case_id": "c1", "patient_id": "p1", "current_image": "a.png"},
                    {"case_id": "c1", "patient_id": "p2", "current_image": "b.png"},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="重复"):
        load_manifest(manifest)


# --------------------------------------------------------------------- compare
def _measure(area: float, hu: float, roi: str = "r2c2") -> dict:
    return {"rois": [{"roi": roi, "high_area_mm2": area, "max_hu": hu}]}


def test_compare_detects_growth_and_stability():
    result = compare_measurements(_measure(200, 70), _measure(100, 45))
    assert result["available"] is True
    assert result["overall"] == "larger"
    assert result["items"][0]["area_delta_mm2"] == 100.0
    assert result["items"][0]["direction"] == "larger"
    assert "增大" in result["summary"]

    stable = compare_measurements(_measure(100, 45), _measure(100, 45))
    assert stable["overall"] == "stable"
    assert stable["prompt_lines"] == ["与上次相比：各 ROI 基本稳定。"]


def test_compare_mixed_and_unavailable():
    mixed = compare_measurements(_measure(200, 30), _measure(100, 80))
    assert mixed["overall"] == "mixed"
    assert mixed["items"][0]["direction"] == "mixed"

    missing = compare_measurements(_measure(200, 70), None)
    assert missing["available"] is False
    assert missing["overall"] == "unavailable"


def test_compare_ignores_rois_missing_on_one_side():
    current = {"rois": [{"roi": "r1c1", "high_area_mm2": 10, "max_hu": 40}]}
    prior = {"rois": [{"roi": "r2c2", "high_area_mm2": 10, "max_hu": 40}]}
    result = compare_measurements(current, prior)
    assert result["available"] is True
    assert result["items"] == []
    assert result["overall"] == "stable"


# --------------------------------------------------------------------- runner
def test_single_case_completes_and_is_idempotent(tmp_path: Path):
    runner = make_runner(tmp_path)
    try:
        spec = make_spec()
        payload = runner.run_case(spec)
        assert payload["status"] == "completed"
        assert payload["attempts"] == 1
        assert payload["report"]
        assert payload["comparison"]["overall"] == "stable"
        artifacts = tmp_path / "artifacts" / "case-1"
        assert (artifacts / "result.json").exists()
        assert (artifacts / "report.md").exists()
        trace_events = [
            json.loads(line)
            for line in (artifacts / "trace.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert trace_events[-1]["event"] == "case_end"
        assert trace_events[-1]["status"] == "completed"

        again = runner.run_case(spec)
        assert again["attempts"] == 1
        assert again["report"] == payload["report"]
    finally:
        runner.close()


def test_red_flags_are_recorded_in_state(tmp_path: Path):
    settings = make_settings(tmp_path)
    term = settings.safety.red_flag_terms[0]
    spec = make_spec()
    spec["question"] = f"患者{term}，请分析这次影像。"
    runner = CaseRunner(settings, model=MockVLM(), rag=None)
    try:
        payload = runner.run_case(spec)
    finally:
        runner.close()
    assert payload["red_flags"]["flags"] == [term]


def test_batch_skips_terminal_cases(tmp_path: Path):
    runner = make_runner(tmp_path)
    try:
        spec = make_spec()
        runner.run_case(spec)
        summary = runner.run_batch([spec])
        assert summary["total"] == 1
        assert summary["skipped"] == 1
        assert summary["completed"] == 0
    finally:
        runner.close()


def test_review_approve_resumes_and_persists(tmp_path: Path):
    runner = make_runner(tmp_path)
    try:
        spec = make_spec()
        payload = runner.run_case(spec, review=True)
        assert payload["status"] == "awaiting_review"
        assert payload["review_required"] is True
        artifacts = tmp_path / "artifacts" / "case-1"
        assert (artifacts / "draft.md").exists()
        assert not (artifacts / "report.md").exists()

        approved = runner.review_case(
            "case-1", "approve", reviewer="dr-test", note="looks ok"
        )
        assert approved["status"] == "completed"
        assert approved["review"]["decision"] == "approve"
        assert (artifacts / "report.md").exists()
        assert not (artifacts / "draft.md").exists()
        reviews = runner.store.reviews("case-1")
        assert reviews[-1]["reviewer"] == "dr-test"
    finally:
        runner.close()


def test_review_requires_awaiting_status(tmp_path: Path):
    runner = make_runner(tmp_path)
    try:
        runner.run_case(make_spec())
        with pytest.raises(ValueError, match="不在待复核状态"):
            runner.review_case("case-1", "approve")
    finally:
        runner.close()


def test_review_reject_is_terminal_and_clears_report(tmp_path: Path):
    runner = make_runner(tmp_path)
    try:
        runner.run_case(make_spec(), review=True)
        rejected = runner.review_case("case-1", "reject", reviewer="dr", note="bad")
        assert rejected["status"] == "rejected"
        assert rejected["report"] is None
        artifacts = tmp_path / "artifacts" / "case-1"
        assert not (artifacts / "report.md").exists()
        assert not (artifacts / "draft.md").exists()
        assert runner.store.get("case-1").status == "rejected"
    finally:
        runner.close()


def test_batch_resume_retries_failed_case(tmp_path: Path, monkeypatch):
    import medvlm.workflow.nodes as nodes

    runner = make_runner(tmp_path)
    original = nodes.draft

    def boom(state, deps):
        raise RuntimeError("simulated crash")

    try:
        monkeypatch.setattr(nodes, "draft", boom)
        assert runner.run_case(make_spec())["status"] == "failed"
        monkeypatch.setattr(nodes, "draft", original)
        summary = runner.run_batch([make_spec()], resume=True)
        assert summary["completed"] == 1
        assert summary["failed"] == 0
    finally:
        runner.close()


def test_resume_after_node_failure(tmp_path: Path, monkeypatch):
    import medvlm.workflow.nodes as nodes

    runner = make_runner(tmp_path)
    original = nodes.draft

    def boom(state, deps):
        raise RuntimeError("simulated crash")

    try:
        monkeypatch.setattr(nodes, "draft", boom)
        failed = runner.run_case(make_spec())
        assert failed["status"] == "failed"
        assert "simulated crash" in failed["error"]

        monkeypatch.setattr(nodes, "draft", original)
        resumed = runner.resume_case("case-1")
        assert resumed["status"] == "completed"
        assert resumed["attempts"] == 1
    finally:
        runner.close()


# --------------------------------------------------------------------- CLI
def _write_manifest(tmp_path: Path) -> Path:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"cases": [make_spec()]}, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def test_cli_run_and_status(tmp_path: Path, capsys):
    from medvlm.cli import main

    manifest = _write_manifest(tmp_path)
    code = main(
        [
            "case",
            "run",
            "--mock",
            "--no-rag",
            "--manifest",
            str(manifest),
            "--case-id",
            "case-1",
            "--db",
            str(tmp_path / "cli.sqlite"),
            "--artifacts-dir",
            str(tmp_path / "cli-artifacts"),
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "completed"
    assert (tmp_path / "cli-artifacts" / "case-1" / "result.json").exists()

    code = main(
        [
            "case",
            "status",
            "--case-id",
            "case-1",
            "--db",
            str(tmp_path / "cli.sqlite"),
            "--json",
        ]
    )
    assert code == 0
    status = json.loads(capsys.readouterr().out)
    assert status["case_id"] == "case-1"
    assert status["status"] == "completed"


def test_cli_review_flow(tmp_path: Path, capsys):
    from medvlm.cli import main

    manifest = _write_manifest(tmp_path)
    common = [
        "--mock",
        "--no-rag",
        "--manifest",
        str(manifest),
        "--db",
        str(tmp_path / "cli.sqlite"),
        "--artifacts-dir",
        str(tmp_path / "cli-artifacts"),
    ]
    assert main(["case", "run", *common, "--case-id", "case-1", "--review", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "awaiting_review"

    assert (
        main(
            [
                "case",
                "review",
                "--db",
                str(tmp_path / "cli.sqlite"),
                "--artifacts-dir",
                str(tmp_path / "cli-artifacts"),
                "--case-id",
                "case-1",
                "--approve",
                "--reviewer",
                "dr",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "completed"


def test_cli_batch_and_reject(tmp_path: Path, capsys):
    from medvlm.cli import main

    manifest = _write_manifest(tmp_path)
    base = [
        "--mock",
        "--no-rag",
        "--manifest",
        str(manifest),
        "--db",
        str(tmp_path / "batch.sqlite"),
        "--artifacts-dir",
        str(tmp_path / "batch-artifacts"),
    ]
    assert main(["case", "batch", *base, "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["total"] == 1
    assert summary["completed"] == 1

    assert main(["case", "batch", *base, "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["skipped"] == 1

    other = [
        "--mock",
        "--no-rag",
        "--manifest",
        str(manifest),
        "--db",
        str(tmp_path / "reject.sqlite"),
        "--artifacts-dir",
        str(tmp_path / "reject-artifacts"),
    ]
    assert main(["case", "run", *other, "--case-id", "case-1", "--review", "--json"]) == 0
    capsys.readouterr()
    assert (
        main(
            [
                "case",
                "review",
                "--db",
                str(tmp_path / "reject.sqlite"),
                "--artifacts-dir",
                str(tmp_path / "reject-artifacts"),
                "--case-id",
                "case-1",
                "--reject",
                "--note",
                "需要重新拍片",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "rejected"
    assert payload["report"] is None


# --------------------------------------------------------------------- 更多边界
def test_quality_failure_refuses_without_model(tmp_path: Path):
    from PIL import Image

    blank = tmp_path / "blank.png"
    Image.new("RGB", (64, 64), (0, 0, 0)).save(blank)
    runner = make_runner(tmp_path)
    try:
        spec = make_spec()
        spec["current_image"] = str(blank)
        spec["prior_image"] = None
        payload = runner.run_case(spec)
        assert payload["status"] == "refused"
        assert payload["safe_mode"] is True
        assert payload["report"]
        assert (tmp_path / "artifacts" / "case-1" / "report.md").exists()
    finally:
        runner.close()


def test_resume_review_without_decision_returns_awaiting(tmp_path: Path):
    runner = make_runner(tmp_path)
    try:
        runner.run_case(make_spec(), review=True)
        again = runner.resume_case("case-1")
        assert again["status"] == "awaiting_review"
        assert again["review_required"] is True
    finally:
        runner.close()


def test_unknown_case_raises(tmp_path: Path):
    runner = make_runner(tmp_path)
    try:
        with pytest.raises(KeyError):
            runner.resume_case("missing")
        with pytest.raises(KeyError):
            runner.status("missing")
    finally:
        runner.close()


def test_status_lists_and_returns_single(tmp_path: Path):
    runner = make_runner(tmp_path)
    try:
        runner.run_case(make_spec("case-a"))
        runner.run_case(make_spec("case-b"))
        listing = runner.status()
        assert isinstance(listing, list)
        assert {item["case_id"] for item in listing} == {"case-a", "case-b"}
        single = runner.status("case-a")
        assert isinstance(single, dict)
        assert single["case_id"] == "case-a"
    finally:
        runner.close()


def test_force_run_archives_previous_artifacts(tmp_path: Path):
    runner = make_runner(tmp_path)
    try:
        runner.run_case(make_spec())
        history = tmp_path / "artifacts" / "case-1" / "history"
        assert not history.exists()
        runner.run_case(make_spec(), force=True)
        assert history.exists()
        assert any(history.iterdir())
    finally:
        runner.close()


def test_load_manifest_rejects_invalid_shape(tmp_path: Path):
    manifest = tmp_path / "bad.json"
    manifest.write_text(json.dumps({"cases": ["not-an-object"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="必须是对象"):
        load_manifest(manifest)
