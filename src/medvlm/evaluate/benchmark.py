"""离线评估：在带参考报告的小数据集上跑完整流水线。

评估集格式（JSONL，一行一个病例）::

    {"id": "ct-001", "image": "../samples/ct.png", "prompt": "请分析这张CT",
     "reference": "影像所见：...", "use_rag": true}

``image`` 相对于数据集文件所在目录解析。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from medvlm.config import resolve_path
from medvlm.evaluate.metrics import batch_evaluate, evaluate_report
from medvlm.imaging import load_image
from medvlm.pipeline import DiagnosisPipeline


class EvalCase(BaseModel):
    id: str
    image: str
    prompt: str = "请分析这张医学影像，给出影像所见、鉴别诊断与建议。"
    reference: str
    use_rag: bool = True
    modality: str | None = None
    note: str = ""


class EvalCaseError(ValueError):
    pass


def load_cases(path: str | Path) -> list[EvalCase]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"评估集不存在: {file_path}")

    cases: list[EvalCase] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvalCaseError(f"{file_path}:{line_no} 不是合法 JSON: {exc}") from exc
            cases.append(EvalCase(**payload))
    if not cases:
        raise EvalCaseError(f"评估集为空: {file_path}")
    return cases


def run_benchmark(
    pipeline: DiagnosisPipeline,
    cases: Sequence[EvalCase],
    *,
    base_dir: str | Path | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    base = Path(base_dir) if base_dir else Path.cwd()
    selected = list(cases)[: limit or len(cases)]

    records: list[dict[str, Any]] = []
    hypotheses: list[str] = []
    references: list[str] = []

    for case in selected:
        image_path = _resolve_image(case.image, base)
        record: dict[str, Any] = {"id": case.id, "image": str(image_path)}
        try:
            image = load_image(image_path)
            result = pipeline.diagnose(
                image,
                case.prompt,
                use_rag=case.use_rag,
                query_hint=case.modality,
            )
            metrics = evaluate_report(result.diagnosis, case.reference)
            record.update(
                {
                    "metrics": metrics,
                    "latency_ms": result.latency_ms,
                    "rag_enabled": result.rag_enabled,
                    "reference_count": len(result.references),
                    "diagnosis": result.diagnosis,
                    "error": None,
                }
            )
            hypotheses.append(result.diagnosis)
            references.append(case.reference)
        except Exception as exc:  # 单例失败不应中断整批评测
            record.update({"metrics": {}, "error": f"{type(exc).__name__}: {exc}"})
        records.append(record)

    aggregate = batch_evaluate(hypotheses, references) if hypotheses else {}
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": pipeline.model.name,
        "rag_enabled": pipeline.rag is not None,
        "count": len(selected),
        "succeeded": len(hypotheses),
        "failed": len(selected) - len(hypotheses),
        "metrics": aggregate,
        "cases": records,
    }
    report["by_rag"] = _group_by_rag(records)
    return report


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# 评估报告",
        "",
        f"- 生成时间：{report['generated_at']}",
        f"- 模型：`{report['model']}`",
        f"- 样本：{report['succeeded']}/{report['count']} 成功",
        "",
        "## 汇总指标",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
    ]
    for key, value in report["metrics"].items():
        lines.append(f"| {key} | {value:.4f} |")

    if report.get("by_rag"):
        lines += ["", "## 分组（是否启用 RAG）", "", "| 分组 | 样本 | BLEU | ROUGE-L | 实体召回 |", "| --- | --- | --- | --- | --- |"]
        for group, data in report["by_rag"].items():
            metrics = data.get("metrics", {})
            lines.append(
                f"| {group} | {data['count']} | {metrics.get('bleu', 0):.4f} | "
                f"{metrics.get('rouge_l', 0):.4f} | {metrics.get('entity_recall_macro', 0):.4f} |"
            )

    failed = [case for case in report["cases"] if case.get("error")]
    if failed:
        lines += ["", "## 失败样本", ""]
        lines += [f"- `{case['id']}`：{case['error']}" for case in failed]
    return "\n".join(lines) + "\n"


def _group_by_rag(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if record.get("error"):
            continue
        key = "RAG" if record.get("rag_enabled") else "无 RAG"
        groups.setdefault(key, []).append(record)

    summary: dict[str, Any] = {}
    for key, items in groups.items():
        metric_keys = items[0]["metrics"].keys()
        summary[key] = {
            "count": len(items),
            "metrics": {
                metric: round(sum(item["metrics"][metric] for item in items) / len(items), 4)
                for metric in metric_keys
            },
        }
    return summary


def _resolve_image(image: str, base: Path) -> Path:
    candidate = Path(image)
    if candidate.is_absolute():
        return candidate
    joined = (base / candidate).resolve()
    if joined.exists():
        return joined
    return resolve_path(candidate, must_exist=True)
