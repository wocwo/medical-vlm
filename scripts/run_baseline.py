#!/usr/bin/env python3
"""在幻觉评测集上跑 baseline，输出报告与待标注模板。

用法::

    python scripts/run_baseline.py \
        --dataset data/eval/hallucination \
        --config configs/serve.local-gpu.yaml \
        --out data/eval/hallucination/reports/baseline.jsonl \
        --annotations data/eval/hallucination/annotation/pilot_template.jsonl \
        --limit 40
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from medvlm.config import Settings
from medvlm.evaluate.hallucination import load_dataset, split_claims
from medvlm.factory import build_pipeline
from medvlm.imaging import load_image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="跑 baseline 报告，生成标注模板")
    parser.add_argument("--dataset", default="data/eval/hallucination")
    parser.add_argument("--config", default="configs/serve.local-gpu.yaml")
    parser.add_argument("--out", default="data/eval/hallucination/reports/baseline.jsonl")
    parser.add_argument("--annotations", default="data/eval/hallucination/annotation/pilot_template.jsonl")
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args(argv)

    root = Path(args.dataset)
    settings = Settings.load(args.config)
    cases = load_dataset(root)[: args.limit]
    pipeline = build_pipeline(settings)

    reports: list[dict] = []
    claims: list[dict] = []
    started = time.time()
    for index, case in enumerate(cases, start=1):
        image = load_image(root / case.image, max_pixels=settings.model.max_image_pixels)
        result = pipeline.diagnose(image, case.prompt, use_rag=True, modality=case.modality)
        reports.append(
            {
                "case_id": case.id,
                "prompt": case.prompt,
                "diagnosis": result.diagnosis,
                "latency_ms": result.latency_ms,
                "references": [ref.model_dump() for ref in result.references],
                "risk_flags": result.risk_flags,
                "model": result.model,
                "safe_mode": result.safe_mode,
                "refusal_reason": result.refusal_reason,
                "verification": result.verification,
                "facts": result.facts,
                "repairs": result.repairs,
                "repaired": result.repaired,
            }
        )
        for claim_index, text in enumerate(split_claims(result.diagnosis), start=1):
            claims.append(
                {
                    "case_id": case.id,
                    "claim_id": f"{case.id}-c{claim_index:02d}",
                    "text": text,
                    "code": "",
                    "severity": "",
                    "supported": None,
                    "evidence_ids": [],
                    "annotator": "",
                    "note": "",
                }
            )
        print(f"[{index}/{len(cases)}] {case.id} {result.latency_ms:.0f}ms", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in reports) + "\n", encoding="utf-8"
    )
    annotation_path = Path(args.annotations)
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    annotation_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in claims) + "\n",
        encoding="utf-8",
    )
    elapsed = time.time() - started
    print(
        json.dumps(
            {
                "cases": len(reports),
                "claims": len(claims),
                "elapsed_s": round(elapsed, 1),
                "mean_latency_ms": round(
                    sum(item["latency_ms"] for item in reports) / max(1, len(reports)), 1
                ),
                "reports": str(out_path),
                "annotations": str(annotation_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
