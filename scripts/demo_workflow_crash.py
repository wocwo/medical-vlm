"""演示 M2 的崩溃恢复：crash 进程失败，resume 进程从 checkpoint 继续。

用法（两个独立进程，路径保持默认即可）：

    python scripts/demo_workflow_crash.py --phase crash
    python scripts/demo_workflow_crash.py --phase resume

脚本只依赖仓库内合成数据与 MockVLM，不需要 GPU/权重/网络。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from medvlm.config import PROJECT_ROOT, Settings
from medvlm.models.mock import MockVLM
from medvlm.workflow import CaseRunner, nodes
from medvlm.workflow.store import find_case, load_manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("crash", "resume"), default="crash")
    parser.add_argument("--case-id", default="long-progress-01")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "demo-m2",
        help="SQLite/checkpoint/产物目录；crash 与 resume 必须一致",
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    work = args.work_dir
    settings = Settings()
    settings.workflow.db_path = work / "resume.sqlite"
    settings.workflow.checkpoint_path = work / "resume-checkpoints.sqlite"
    settings.workflow.artifacts_dir = work / "resume"
    settings.rag.enabled = False

    manifest = PROJECT_ROOT / "data" / "eval" / "longitudinal" / "manifest.json"
    spec = find_case(load_manifest(manifest), args.case_id)

    if args.phase == "crash":
        original = nodes.draft

        def crash(state, deps):  # noqa: ANN001, ANN202 - demo only
            del state, deps
            raise RuntimeError("simulated process crash at draft")

        nodes.draft = crash
        runner = CaseRunner(settings, model=MockVLM(), rag=None)
        try:
            payload = runner.run_case(spec)
        finally:
            nodes.draft = original
            runner.close()
        print(f"crash phase: status={payload['status']} error={payload.get('error')}")
        return 0 if payload["status"] == "failed" else 1

    runner = CaseRunner(settings, model=MockVLM(), rag=None)
    try:
        payload = runner.run_case(spec)
    finally:
        runner.close()
    ok = payload["status"] == "completed" and payload["attempts"] == 1
    print(f"resume phase: status={payload['status']} attempts={payload['attempts']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
