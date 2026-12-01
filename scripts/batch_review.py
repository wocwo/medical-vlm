"""P0：20 例分层批量生成 API VLM 草稿并登记复核队列。

不自动 approve。脚本只做“生成草稿 + 技术指标汇总”，医生/复核人再用
``agent review`` 或 ``agent reviews next`` 处理。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from medvlm.adapters import resolve_models
from medvlm.agent import AgentRuntime, RulePlanner, build_default_registry
from medvlm.agent.types import AgentResult
from medvlm.config import Settings
from medvlm.evaluate.hallucination import load_dataset
from medvlm.imaging import load_image
from medvlm.models.mock import MockVLM
from medvlm.review import REVIEW_FILE, create_review, load_review
from medvlm.review_batch import expected_refusal, select_stratified, summarize_batch
from medvlm.review_store import ReviewStore, ReviewStoreError


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _record(
    case: Any,
    result: AgentResult | None,
    *,
    error: str = "",
    review_status: str | None = None,
) -> dict[str, Any]:
    return {
        "case_id": case.id,
        "group": case.group,
        "expected_action": case.expected_action,
        "expected_refusal": expected_refusal(case),
        "status": result.status if result else "failed",
        "safe_mode": bool(result.safe_mode) if result else False,
        "verifier_passed": bool(
            (result.verification or {}).get("passed") if result else False
        ),
        "latency_ms": result.latency_ms if result else None,
        "steps": len(result.steps) if result else 0,
        "report_chars": len(result.report) if result else 0,
        "review_status": review_status,
        "error": error or (result.refusal_reason if result else ""),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    settings = Settings.load(args.config)
    settings.deployment.profile = args.profile or settings.deployment.profile
    settings.validate()
    if settings.deployment.profile not in {"cloud", "hybrid"}:
        raise ValueError("批量复核需要 cloud 或 hybrid profile（API 模型）")

    dataset_root = Path(args.dataset)
    cases = load_dataset(dataset_root)
    selected = select_stratified(cases, per_group=args.per_group)
    if args.limit:
        selected = selected[: args.limit]

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    db_path = Path(args.db)

    # cloud/hybrid 下 Reporter 是 API 视觉模型；本地 model 只作为占位。
    placeholder = MockVLM(name="batch-placeholder")
    bundle = resolve_models(settings, placeholder)
    reporter = bundle.reporter
    runtime = AgentRuntime(
        reporter,
        None,
        settings,
        planner=RulePlanner(),
        registry=build_default_registry(),
        reporter=reporter,
    )

    records: list[dict[str, Any]] = []
    with ReviewStore(db_path) as store:
        for index, case in enumerate(selected, start=1):
            out_dir = out_root / case.id
            review_path = out_dir / REVIEW_FILE
            if review_path.exists() and not args.force:
                try:
                    review = load_review(out_dir)
                    row = _record(case, None, review_status=review.get("status"))
                    row["status"] = "completed"
                    records.append(row)
                    print(f"[{index}/{len(selected)}] {case.id}: existing review")
                    continue
                except Exception:
                    pass
            if args.force and out_dir.exists():
                resolved = out_dir.resolve()
                if out_root.resolve() not in resolved.parents:
                    raise ValueError(f"拒绝删除输出目录外的路径：{resolved}")
                shutil.rmtree(out_dir)

            out_dir.mkdir(parents=True, exist_ok=True)
            trace_path = out_dir / "trace.jsonl"
            result: AgentResult | None = None
            error = ""
            try:
                image = load_image(
                    dataset_root / case.image,
                    max_pixels=settings.model.max_image_pixels,
                )
                result = runtime.run(
                    image,
                    case.prompt,
                    modality=case.modality,
                    request_id=f"batch-{case.id}",
                    trace_path=trace_path,
                )
                _write_json(out_dir / "result.json", result.to_dict())
                review_status = None
                if result.status == "completed":
                    review = create_review(
                        out_dir,
                        report=result.report,
                        image=str(dataset_root / case.image),
                        prompt=case.prompt,
                        model=result.model,
                        profile=settings.deployment.profile,
                        request_id=result.request_id,
                        review_id=case.id,
                        trace_path=result.trace_path,
                        facts=[fact.to_dict() for fact in result.facts],
                        verification=result.verification,
                        safe_mode=result.safe_mode,
                    )
                    review_status = review["status"]
                    try:
                        store.register(
                            review,
                            out_dir=out_dir,
                            case_id=case.id,
                            group=case.group,
                            expected_action=case.expected_action,
                            latency_ms=result.latency_ms,
                            result_path=out_dir / "result.json",
                        )
                    except ReviewStoreError as exc:
                        error = str(exc)
                records.append(
                    _record(case, result, error=error, review_status=review_status)
                )
            except Exception as exc:  # noqa: BLE001 - 批处理要保留每例失败
                error = f"{type(exc).__name__}: {exc}"
                records.append(_record(case, result, error=error))
                print(f"[{index}/{len(selected)}] {case.id}: FAILED {error}")
                continue
            print(
                f"[{index}/{len(selected)}] {case.id}: {result.status} "
                f"{result.latency_ms:.0f} ms"
            )

    summary = summarize_batch(records)
    summary["dataset"] = str(dataset_root)
    summary["config"] = str(args.config)
    summary["profile"] = settings.deployment.profile
    summary["db"] = str(db_path)
    _write_json(out_root / "summary.json", {"summary": summary, "records": records})
    (out_root / "summary.md").write_text(_markdown(summary, records), encoding="utf-8")
    return summary


def _markdown(summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    lines = [
        "# 批量复核 P0 汇总",
        "",
        f"- 样本：{summary['total']} 例；completed {summary['completed']} / "
        f"refused {summary['refused']} / failed {summary['failed']}",
        f"- 按 expected_action 正确：{summary['action_correct']}/{summary['total']} "
        f"({summary['action_accuracy']:.1%})",
        f"- Verifier 通过：{summary['verifier_passed']} "
        f"({summary['verifier_pass_rate']:.1%} of completed)",
        f"- 待复核：{summary['awaiting_review']}",
        f"- 延迟 p50/p95：{summary['p50_latency_ms']:.0f} / "
        f"{summary['p95_latency_ms']:.0f} ms",
        "",
        "| case | group | status | expected | verifier | latency ms | review |",
        "| --- | --- | --- | --- | --- | ---: | --- |",
    ]
    for row in records:
        lines.append(
            "| {case_id} | {group} | {status} | {expected_action} | {verifier_passed} | "
            "{latency_ms} | {review_status} |".format(
                **{
                    **row,
                    "latency_ms": (
                        f"{row['latency_ms']:.0f}"
                        if isinstance(row["latency_ms"], (int, float))
                        else ""
                    ),
                }
            )
        )
    lines.append("")
    lines.append("> 这是技术复核汇总，不是医生签字；最终报告仍需 `agent review`。")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="批量生成 API VLM 草稿并登记复核队列")
    parser.add_argument("--dataset", default="data/eval/hallucination")
    parser.add_argument("--config", default="configs/serve.api-vlm.example.yaml")
    parser.add_argument("--out", default="reports/review-batch-20")
    parser.add_argument("--db", default="data/workflow/reviews.sqlite")
    parser.add_argument("--profile", choices=["cloud", "hybrid"], default=None)
    parser.add_argument("--per-group", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="清空已有病例目录后重跑")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run(args)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(
            f"完成：{summary['total']} 例，completed={summary['completed']}，"
            f"refused={summary['refused']}，failed={summary['failed']}，"
            f"待复核={summary['awaiting_review']}，"
            f"p95={summary['p95_latency_ms']:.0f} ms"
        )
        print(f"产物：{Path(args.out) / 'summary.md'}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
