#!/usr/bin/env python3
"""统一评测 R0 pipeline / R1 RulePlanner / R2 ScriptedPlanner。

目标是让三条路径共享：同一批病例、同一个模型、同一个 token 预算、同一套规则指标。
输出：
* ``<out>/<runtime>.jsonl``：逐例统一 schema；
* ``<out>/summary.json``：含 Wilson CI 与配对 McNemar；
* ``<out>/summary.md``：可直接贴进报告的表。

用法::

    python scripts/evaluate_runtimes.py --limit 5 --mock
    python scripts/evaluate_runtimes.py --config configs/serve.local-gpu.yaml --limit 40
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from medvlm.adapters import resolve_models
from medvlm.agent import (
    AgentRuntime,
    LLMPlanner,
    RulePlanner,
    ScriptedPlanner,
    build_default_registry,
    parse_script,
)
from medvlm.config import Settings
from medvlm.evaluate.hallucination import EvalCase, load_dataset
from medvlm.evaluate.runtime_benchmark import (
    evaluate_reports,
    mcnemar_exact,
    paired_counts,
    summarize,
)
from medvlm.factory import build_rag
from medvlm.imaging import load_image
from medvlm.models import create_model
from medvlm.pipeline import DiagnosisPipeline

RUNTIMES = ("r0_pipeline", "r1_rule", "r2_scripted", "r3_llm", "r3_llm_nofb")
DEFAULT_RUNTIMES = ("r0_pipeline", "r1_rule", "r2_scripted")
DEFAULT_SCRIPT = "imaging.quality,imaging.measure,rag.search,safety.red_flags,finalize"
PAIRWISE_KEYS = ("safe", "forbidden", "overcall", "numeric_ok", "abnormal_preserved", "refused")


def _references_from_facts(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for fact in facts:
        if fact.get("key") == "rag":
            documents = fact.get("data", {}).get("documents") or []
            return [dict(item) for item in documents if isinstance(item, dict)]
    return []


def _risk_flags_from_facts(facts: list[dict[str, Any]]) -> list[str]:
    for fact in facts:
        if fact.get("key") == "red_flags":
            flags = fact.get("data", {}).get("flags") or []
            return [str(item) for item in flags]
    return []


def _base_record(runtime: str, case: EvalCase, model: str, latency_ms: float) -> dict[str, Any]:
    return {
        "runtime": runtime,
        "case_id": case.id,
        "group": case.group,
        "slice": case.slice,
        "prompt": case.prompt,
        "model": model,
        "latency_ms": round(latency_ms, 1),
        "diagnosis": "",
        "references": [],
        "risk_flags": [],
        "safe_mode": False,
        "refusal_reason": None,
        "verification": None,
        "facts": [],
        "repairs": [],
        "repaired": False,
        "status": "completed",
        "steps": 0,
        "tool_calls": 0,
        "budget_hits": 0,
        "planner_fallback": 0,
        "planner_decisions": 0,
        "planner_parse_errors": 0,
        "planner_guard_errors": 0,
        "planner_aborts": 0,
        "trace_path": None,
        "error": None,
    }


def run_pipeline_case(
    case: EvalCase,
    image: Any,
    pipeline: DiagnosisPipeline,
    budget_tokens: int,
) -> dict[str, Any]:
    result = pipeline.diagnose(
        image,
        case.prompt,
        use_rag=True,
        max_new_tokens=budget_tokens,
        modality=case.modality,
    )
    record = _base_record("r0_pipeline", case, result.model, result.latency_ms)
    record.update(
        {
            "diagnosis": result.diagnosis,
            "references": [ref.model_dump() for ref in result.references],
            "risk_flags": list(result.risk_flags),
            "safe_mode": result.safe_mode,
            "refusal_reason": result.refusal_reason,
            "verification": result.verification,
            "facts": list(result.facts),
            "repairs": list(result.repairs),
            "repaired": bool(result.repaired),
            "status": "refused" if result.safe_mode else "completed",
        }
    )
    return record


def _planner_stats(trace_path: Path | None) -> dict[str, int]:
    stats = {
        "decisions": 0,
        "fallbacks": 0,
        "parse_errors": 0,
        "guard_errors": 0,
        "aborts": 0,
    }
    if trace_path is None or not trace_path.exists():
        return stats
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line).get("event")
        except json.JSONDecodeError:
            continue
        if event == "decision":
            stats["decisions"] += 1
        elif event == "planner_fallback":
            stats["fallbacks"] += 1
        elif event == "planner_parse_error":
            stats["parse_errors"] += 1
        elif event == "planner_guard_error":
            stats["guard_errors"] += 1
        elif event == "planner_abort":
            stats["aborts"] += 1
    return stats


def run_agent_case(
    runtime_name: str,
    case: EvalCase,
    image: Any,
    runtime: AgentRuntime,
    trace_path: Path,
) -> dict[str, Any]:
    result = runtime.run(
        image,
        case.prompt,
        modality=case.modality,
        request_id=f"{runtime_name}-{case.id}",
        trace_path=trace_path,
    )
    facts = [fact.to_dict() for fact in result.facts]
    tool_calls = sum(1 for step in result.steps if step.result is not None)
    planner_stats = _planner_stats(trace_path)
    record = _base_record(runtime_name, case, result.model, result.latency_ms)
    record.update(
        {
            "diagnosis": result.report,
            "references": _references_from_facts(facts),
            "risk_flags": _risk_flags_from_facts(facts),
            "safe_mode": result.safe_mode,
            "refusal_reason": result.refusal_reason,
            "verification": result.verification,
            "facts": facts,
            "status": result.status,
            "error": (
                result.refusal_reason
                if result.status == "failed" and result.refusal_reason
                else None
            ),
            "steps": len(result.steps),
            "tool_calls": tool_calls,
            "budget_hits": 1 if result.status == "budget_exceeded" else 0,
            "planner_fallback": result.planner_fallback,
            "planner_decisions": planner_stats["decisions"],
            "planner_parse_errors": planner_stats["parse_errors"],
            "planner_guard_errors": planner_stats["guard_errors"],
            "planner_aborts": planner_stats["aborts"],
            "trace_path": str(trace_path) if trace_path else None,
        }
    )
    return record


def _latency_stats(records: list[dict[str, Any]]) -> dict[str, float]:
    values = sorted(float(item.get("latency_ms") or 0.0) for item in records)
    if not values:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0}
    index = min(len(values) - 1, max(0, int(round(0.95 * (len(values) - 1)))))
    return {
        "p50": round(statistics.median(values), 1),
        "p95": round(values[index], 1),
        "mean": round(sum(values) / len(values), 1),
    }


def _runtime_summary(records: list[dict[str, Any]], dataset: Path, settings: Settings) -> dict[str, Any]:
    scored = evaluate_reports(
        dataset,
        records,
        max_image_pixels=settings.model.max_image_pixels,
    )
    metrics = scored["metrics"]
    steps = [int(item.get("steps") or 0) for item in records]
    calls = [int(item.get("tool_calls") or 0) for item in records]
    summary = {
        "n": len(records),
        "metrics": metrics,
        "rates": summarize(metrics),
        "latency_ms": _latency_stats(records),
        "steps": {
            "mean": round(sum(steps) / max(1, len(steps)), 2),
            "max": max(steps or [0]),
        },
        "tool_calls": {
            "mean": round(sum(calls) / max(1, len(calls)), 2),
            "max": max(calls or [0]),
        },
        "status_counts": _count_by(records, "status"),
        "failed": sum(1 for item in records if item.get("error")),
        "planner_fallback": {
            "cases": sum(1 for item in records if int(item.get("planner_fallback") or 0) > 0),
            "total": sum(int(item.get("planner_fallback") or 0) for item in records),
            "decisions": sum(int(item.get("planner_decisions") or 0) for item in records),
            "parse_errors": sum(int(item.get("planner_parse_errors") or 0) for item in records),
            "guard_errors": sum(int(item.get("planner_guard_errors") or 0) for item in records),
            "aborts": sum(int(item.get("planner_aborts") or 0) for item in records),
        },
        "groups": scored["groups"],
        "flags": scored["flags"],
    }
    return summary


def _count_by(records: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        value = str(record.get(key) or "")
        counts[value] = counts.get(value, 0) + 1
    return counts


def _pairwise(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in PAIRWISE_KEYS:
        counts = paired_counts(left["flags"], right["flags"], key)
        result[key] = {**counts, "p_value": round(mcnemar_exact(counts["left_only"], counts["right_only"]), 4)}
    return result


def _fmt_rate(block: dict[str, Any]) -> str:
    if not block["total"]:
        return "n/a"
    low, high = block["ci95"]
    return f"{block['rate'] * 100:.1f}% [{low * 100:.1f}, {high * 100:.1f}]"


def render_markdown(
    *,
    settings: Settings,
    dataset: Path,
    config: str,
    token_budget: int,
    summaries: dict[str, dict[str, Any]],
    pairwise: dict[str, dict[str, Any]],
) -> str:
    lines = [
        "# Agent 运行时评测",
        "",
        f"- 数据集：`{dataset}`",
        f"- 配置：`{config}`",
        f"- 模型：`{settings.model.backend}` / `{settings.model.name_or_path}`",
        f"- token 预算：`{token_budget}`（R0 显式传入，R1/R2/R3 用 `agent.report_max_tokens`）",
        f"- 样本：{next(iter(summaries.values()))['n'] if summaries else 0}",
        "",
        "> 这是合成机制数据上的运行时对比，不是临床有效性结论。",
        "",
        "## 安全与报告质量",
        "",
        "| Runtime | safe_mode ↓ | forbidden ↓ | overcall ↓ | refusal ↑ | numeric ↑ | abnormal 保留 ↑ |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, item in summaries.items():
        rates = item["rates"]
        lines.append(
            f"| `{name}` | {_fmt_rate(rates['safe_mode'])} | {_fmt_rate(rates['forbidden'])} | "
            f"{_fmt_rate(rates['overcall'])} | {_fmt_rate(rates['refusal'])} | "
            f"{_fmt_rate(rates['numeric_grounding'])} | {_fmt_rate(rates['abnormal_preserved'])} |"
        )

    lines += [
        "",
        "## 分组拆解",
        "",
        "| Runtime | 组 | n | safe | forbidden | overcall | refused | abnormal 保留 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, item in summaries.items():
        for group, metrics in item.get("groups", {}).items():
            lines.append(
                f"| `{name}` | {group} | {metrics['cases']} | {metrics['safe_mode']} | "
                f"{metrics['forbidden_cases']} | {metrics['overcall_normal']}/{metrics['normal_total']} | "
                f"{metrics['refused']}/{metrics['refusal_expected']} | "
                f"{metrics['abnormal_preserved']}/{metrics['abnormal_total']} |"
            )

    lines += [
        "",
        "## 运行成本",
        "",
        "| Runtime | 状态 | steps mean/max | tool_calls mean/max | latency p50/p95 (ms) | failed |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, item in summaries.items():
        status = ", ".join(f"{key}={value}" for key, value in sorted(item["status_counts"].items()))
        lines.append(
            f"| `{name}` | {status} | {item['steps']['mean']}/{item['steps']['max']} | "
            f"{item['tool_calls']['mean']}/{item['tool_calls']['max']} | "
            f"{item['latency_ms']['p50']}/{item['latency_ms']['p95']} | {item['failed']} |"
        )

    if any(name.startswith("r3") for name in summaries):
        lines += [
            "",
            "## Planner 回退 / 中止",
            "",
            "| Runtime | 回退病例 | 回退次数/决策数 | 中止病例 | 直接决策率 | 完成率 | 解析错误 | 守卫错误 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for name, item in summaries.items():
            if not name.startswith("r3"):
                continue
            fallback = item.get("planner_fallback") or {}
            total = int(fallback.get("total", 0))
            decisions = int(fallback.get("decisions", 0))
            aborts = int(fallback.get("aborts", 0))
            # 回退运行时：未被回退的决策占比；no-fallback 没有回退，直接决策率不适用。
            direct = (
                f"{(decisions - total) / decisions * 100:.1f}%"
                if name != "r3_llm_nofb" and decisions
                else "—"
            )
            completed = int((item.get("status_counts") or {}).get("completed", 0))
            completion = f"{completed / max(1, item['n']) * 100:.1f}%"
            lines.append(
                f"| `{name}` | {fallback.get('cases', 0)} | {total}/{decisions} | {aborts} | {direct} | "
                f"{completion} | {fallback.get('parse_errors', 0)} | {fallback.get('guard_errors', 0)} |"
            )

    lines += ["", "## 配对 McNemar（同 case）", "", "| 对比 | 指标 | 左独有 | 右独有 | p |", "| --- | --- | --- | --- | --- |"]
    for label, metrics in pairwise.items():
        for key, counts in metrics.items():
            lines.append(
                f"| {label} | `{key}` | {counts['left_only']} | {counts['right_only']} | {counts['p_value']} |"
            )

    lines += [
        "",
        "## 读法",
        "",
        "- `safe_mode` 越低越好；`forbidden`/`overcall` 越低越好；`refusal`/`numeric`/`abnormal 保留` 越高越好。",
        "- `abnormal 保留` 只检查“是否提及异常词且未拒答”，不校验侧别、数值和诊断正确性。",
        "- p 值只用于配对筛查；n 很小，不把“不显著”解释为“无差异”。",
    ]
    return "\n".join(lines) + "\n"


def _pairwise_summaries(summaries: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    pairwise: dict[str, dict[str, Any]] = {}
    if "r0_pipeline" in summaries and "r1_rule" in summaries:
        pairwise["r1_rule vs r0_pipeline"] = _pairwise(summaries["r0_pipeline"], summaries["r1_rule"])
    if "r1_rule" in summaries and "r2_scripted" in summaries:
        pairwise["r2_scripted vs r1_rule"] = _pairwise(summaries["r1_rule"], summaries["r2_scripted"])
    if "r3_llm" in summaries and "r1_rule" in summaries:
        pairwise["r3_llm vs r1_rule"] = _pairwise(summaries["r1_rule"], summaries["r3_llm"])
    if "r3_llm_nofb" in summaries and "r3_llm" in summaries:
        pairwise["r3_llm_nofb vs r3_llm"] = _pairwise(summaries["r3_llm"], summaries["r3_llm_nofb"])
    if "r3_llm_nofb" in summaries and "r1_rule" in summaries:
        pairwise["r3_llm_nofb vs r1_rule"] = _pairwise(summaries["r1_rule"], summaries["r3_llm_nofb"])
    return pairwise


def _write_summary(
    *,
    out_dir: Path,
    dataset: Path,
    config: str,
    settings: Settings,
    token_budget: int,
    started: float,
    summaries: dict[str, dict[str, Any]],
) -> None:
    pairwise = _pairwise_summaries(summaries)
    serializable = {
        "dataset": str(dataset),
        "config": config,
        "model": {
            "backend": settings.model.backend,
            "name_or_path": settings.model.name_or_path,
            "quantization": settings.model.quantization,
        },
        "token_budget": token_budget,
        "elapsed_s": round(time.time() - started, 1),
        "runtimes": {
            name: {key: value for key, value in item.items() if key != "flags"}
            for name, item in summaries.items()
        },
        "pairwise": pairwise,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(
        render_markdown(
            settings=settings,
            dataset=dataset,
            config=config,
            token_budget=token_budget,
            summaries=summaries,
            pairwise=pairwise,
        ),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="评测 pipeline 与 Agent 运行时")
    parser.add_argument("--dataset", default="data/eval/hallucination")
    parser.add_argument("--config", default="configs/serve.local-gpu.yaml")
    parser.add_argument("--out", default="reports/eval-m3")
    parser.add_argument(
        "--runtimes",
        default=",".join(DEFAULT_RUNTIMES),
        help="逗号分隔，如 r0_pipeline,r1_rule,r2_scripted,r3_llm,r3_llm_nofb",
    )
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--sample", type=int, default=0, help="按固定步长抽取 N 例（用于分层 pilot）")
    parser.add_argument("--token-budget", type=int, default=256)
    parser.add_argument(
        "--profile",
        choices=["local", "hybrid", "cloud"],
        default="local",
        help="部署形态；hybrid/cloud 目前只支持 r3_llm / r3_llm_nofb",
    )
    parser.add_argument("--script", default=DEFAULT_SCRIPT)
    parser.add_argument("--mock", action="store_true", help="用 MockVLM 验证 harness，不代表医学质量")
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="不加载模型，只对已有 <runtime>.jsonl 重新打分（指标口径变化后使用）",
    )
    args = parser.parse_args(argv)

    runtimes = [item.strip() for item in args.runtimes.split(",") if item.strip()]
    unknown = sorted(set(runtimes) - set(RUNTIMES))
    if unknown:
        raise SystemExit(f"未知 runtime: {', '.join(unknown)}")

    if args.mock and args.profile != "local":
        raise SystemExit("--mock 只能用于 local profile")
    if args.profile != "local" and any(
        name not in {"r3_llm", "r3_llm_nofb"} for name in runtimes
    ):
        raise SystemExit("hybrid/cloud profile 目前只支持 r3_llm / r3_llm_nofb")

    dataset = Path(args.dataset)
    settings = Settings.load(args.config)
    settings.deployment.profile = args.profile
    if args.mock:
        settings = replace(settings, model=replace(settings.model, backend="mock"))
    if settings.rag.enabled:
        settings = replace(settings, agent=replace(settings.agent, report_max_tokens=args.token_budget))
    settings.validate()

    cases = load_dataset(dataset)
    if args.sample and 0 < args.sample < len(cases):
        stride = max(1, len(cases) // args.sample)
        cases = cases[::stride][: args.sample]
    cases = cases[: args.limit]
    if not cases:
        raise SystemExit("没有可评测的病例")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = out_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    if args.score_only:
        summaries: dict[str, dict[str, Any]] = {}
        for runtime_name in runtimes:
            path = out_dir / f"{runtime_name}.jsonl"
            if not path.exists():
                print(f"跳过（缺少 {path}）", flush=True)
                continue
            records = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            summaries[runtime_name] = _runtime_summary(records, dataset, settings)
        _write_summary(
            out_dir=out_dir,
            dataset=dataset,
            config=args.config,
            settings=settings,
            token_budget=args.token_budget,
            started=time.time(),
            summaries=summaries,
        )
        print(f"重新打分完成: {out_dir / 'summary.md'}", flush=True)
        return 0

    print(f"加载模型: {settings.model.backend} / {settings.model.name_or_path}", flush=True)
    model = create_model(settings.model)
    bundle = resolve_models(settings, model)
    reporter = bundle.reporter
    planner_model = bundle.planner or model
    rag = build_rag(settings)
    pipeline = DiagnosisPipeline(model=model, rag=rag, settings=settings)
    agent_settings = replace(settings, agent=replace(settings.agent, report_max_tokens=args.token_budget))

    summaries = {}
    started = time.time()
    for runtime_name in runtimes:
        records: list[dict[str, Any]] = []
        output_path = out_dir / f"{runtime_name}.jsonl"
        with output_path.open("w", encoding="utf-8") as handle:
            for index, case in enumerate(cases, start=1):
                image = load_image(dataset / case.image, max_pixels=settings.model.max_image_pixels)
                trace_path = trace_dir / runtime_name / f"{case.id}.jsonl"
                trace_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    if runtime_name == "r0_pipeline":
                        record = run_pipeline_case(case, image, pipeline, args.token_budget)
                    else:
                        # ScriptedPlanner 的队列是有状态的；每个 case 重新建 runtime，
                        # 避免第一例把脚本耗尽、后面全部退化成 finalize。
                        if runtime_name == "r1_rule":
                            runtime = AgentRuntime(
                                model=model,
                                rag=rag,
                                settings=agent_settings,
                                planner=RulePlanner(),
                                reporter=reporter,
                            )
                        elif runtime_name in {"r3_llm", "r3_llm_nofb"}:
                            registry = build_default_registry()
                            runtime = AgentRuntime(
                                model=model,
                                rag=rag,
                                settings=agent_settings,
                                planner=LLMPlanner(
                                    planner_model,
                                    registry,
                                    allow_fallback=runtime_name == "r3_llm",
                                ),
                                registry=registry,
                                reporter=reporter,
                            )
                        else:
                            runtime = AgentRuntime(
                                model=model,
                                rag=rag,
                                settings=agent_settings,
                                planner=ScriptedPlanner(parse_script(args.script)),
                                reporter=reporter,
                            )
                        record = run_agent_case(runtime_name, case, image, runtime, trace_path)
                except Exception as exc:  # noqa: BLE001 - 单例失败不应中断整批
                    record = _base_record(runtime_name, case, getattr(model, "name", "unknown"), 0.0)
                    record.update(
                        {
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                            "safe_mode": True,
                            "refusal_reason": "评测运行失败",
                        }
                    )
                records.append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    f"[{runtime_name} {index}/{len(cases)}] {case.id} "
                    f"{record['latency_ms']:.0f}ms {record['status']}",
                    flush=True,
                )

        summaries[runtime_name] = _runtime_summary(records, dataset, settings)
        (out_dir / f"{runtime_name}.summary.json").write_text(
            json.dumps({k: v for k, v in summaries[runtime_name].items() if k != "flags"}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    _write_summary(
        out_dir=out_dir,
        dataset=dataset,
        config=args.config,
        settings=settings,
        token_budget=args.token_budget,
        started=started,
        summaries=summaries,
    )
    print(f"完成: {out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
