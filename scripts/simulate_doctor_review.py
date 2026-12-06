"""用 DeepSeek 批量生成“模拟医生短评”。

用法（在项目根目录）：

    python scripts/simulate_doctor_review.py --env-file ../dji/.env.agent

输出：

* 每个病例目录 ``out_dir/simulated_review.json``（sidecar，不改 review.json）；
* ``reports/doctor_sim/reviews.jsonl``；
* ``reports/doctor_sim/summary.json``。

这是研究评估，不是真实医生 reader study，也不构成临床验证。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from medvlm.doctor_sim import (
    DoctorSimError,
    build_client,
    generate_review,
    load_simulated_review,
    summarize_reviews,
    write_simulated_review,
)
from medvlm.review import ReviewError, load_review
from medvlm.review_store import ReviewStore


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_env_file(path: Path) -> None:
    """读取 KEY=VALUE；不覆盖已有环境变量，兼容被 # 注释的行。"""

    if not path.is_file():
        raise SystemExit(f"env 文件不存在：{path}")
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue
        if key in os.environ:
            continue
        os.environ[key] = value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _rows(
    store: ReviewStore,
    *,
    status: str,
    limit: int,
    review_ids: list[str],
) -> list[dict[str, Any]]:
    if review_ids:
        return [store.get(review_id) for review_id in review_ids]
    return store.list(
        status=None if status == "all" else status,
        limit=limit if limit > 0 else 10000,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="data/workflow/reviews.sqlite")
    parser.add_argument("--out", default="reports/doctor_sim")
    parser.add_argument(
        "--status",
        default="all",
        choices=("all", "awaiting_review", "approved", "rejected"),
    )
    parser.add_argument("--limit", type=int, default=0, help="0 表示不限制")
    parser.add_argument("--review-id", action="append", default=[])
    parser.add_argument("--env-file", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--force", action="store_true", help="覆盖已有 simulated_review.json")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args(argv)

    if args.env_file:
        _load_env_file(Path(args.env_file))
    if args.model:
        os.environ["MEDVLM_DOCTOR_MODEL"] = args.model
    if args.base_url:
        os.environ["MEDVLM_DOCTOR_BASE_URL"] = args.base_url

    db_path = Path(args.db)
    if not db_path.is_file():
        raise SystemExit(f"复核数据库不存在：{db_path}")
    out_dir = Path(args.out)
    client = None
    if not args.dry_run:
        try:
            client = build_client(api_key_env=args.key_env)
        except DoctorSimError as exc:
            raise SystemExit(str(exc)) from exc

    with ReviewStore(db_path) as store:
        try:
            rows = _rows(
                store,
                status=args.status,
                limit=args.limit,
                review_ids=args.review_id,
            )
        except Exception as exc:  # ReviewStoreError / missing review id
            raise SystemExit(f"读取复核队列失败：{exc}") from exc

    if not rows:
        raise SystemExit("没有符合条件的复核病例")

    selected: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    for index, row in enumerate(rows, 1):
        review_id = str(row["review_id"])
        case_dir = Path(str(row["out_dir"]))
        try:
            record = load_review(case_dir)
        except (ReviewError, FileNotFoundError) as exc:
            errors.append({"review_id": review_id, "error": f"读取 review.json 失败：{exc}"})
            if args.fail_fast:
                break
            continue

        existing = load_simulated_review(case_dir)
        if existing and not args.force:
            results.append(existing)
            print(f"[{index}/{len(rows)}] {review_id}: 已有模拟评审，跳过", file=sys.stderr)
            continue

        if args.dry_run:
            print(
                f"[{index}/{len(rows)}] {review_id}: 将生成 "
                f"(报告 {len(str(record.get('report') or ''))} 字)",
                file=sys.stderr,
            )
            continue

        assert client is not None
        try:
            simulated = generate_review(
                record,
                client=client,
                review_id=review_id,
                case_meta={
                    "case_id": row.get("case_id"),
                    "group": row.get("group_name"),
                    "expected_action": row.get("expected_action"),
                },
            )
            path = write_simulated_review(case_dir, simulated)
            results.append(simulated.as_dict())
            selected.append({"review_id": review_id, "path": str(path)})
            print(
                f"[{index}/{len(rows)}] {review_id}: {simulated.decision} "
                f"conf={simulated.confidence:.2f}",
                file=sys.stderr,
            )
        except Exception as exc:  # network / parse / write
            errors.append({"review_id": review_id, "error": str(exc)})
            print(f"[{index}/{len(rows)}] {review_id}: 失败 {exc}", file=sys.stderr)
            if args.fail_fast:
                break

    if args.dry_run:
        return 0 if not errors else 1

    _write_jsonl(out_dir / "reviews.jsonl", results)
    _write_json(
        out_dir / "summary.json",
        {
            "generated_at": _now(),
            "model": getattr(client, "name", "deepseek:deepseek-chat"),
            "review_count": len(results),
            "generated": len(selected),
            "skipped_existing": len(results) - len(selected),
            "error_count": len(errors),
            "summary": summarize_reviews(results),
            "errors": errors,
            "synthetic": True,
            "note": "DeepSeek 模拟评审；不是真实医生 reader study，不构成临床验证。",
        },
    )
    _write_jsonl(out_dir / "errors.jsonl", errors)
    print(
        f"完成：{len(results)} 条模拟评审，{len(errors)} 条失败；"
        f"输出 {out_dir}",
        file=sys.stderr,
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
