"""回放已生成的批量复核结果：``repair → verify``，只看文本层规则。

批量结果（``reports/review-batch-20/*/result.json``）是一次性的：改了 verifier 或
repair 之后，需要知道“历史草稿放到今天的规则下会怎样”。这个脚本不加载模型、
不访问网络，输入是磁盘上的 ``result.json``，输出是每例的卫生检查与阻断项。

用法::

    python scripts/replay_batch.py --batch reports/review-batch-20
    python scripts/replay_batch.py --batch reports/review-batch-20 --json

退出码：0 = 没有泄漏也没有阻断；1 = 至少一例命中；2 = 没找到 ``result.json``。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from medvlm.config import Settings
from medvlm.repair import repair_report
from medvlm.tools.imaging import RoiStat
from medvlm.verify import check_report_hygiene, verify_report


def load_facts(payload: dict[str, Any]) -> list[RoiStat]:
    """从 ``facts`` 里取 ``imaging.measure`` 的 ROI 列表。"""

    measure = next(
        (fact for fact in payload.get("facts", []) if fact.get("key") == "measure"),
        None,
    )
    rois = ((measure or {}).get("data") or {}).get("rois", [])
    return [
        RoiStat(
            roi_id=str(roi["roi"]),
            mean_hu=float(roi["mean_hu"]),
            p95_hu=float(roi["p95_hu"]),
            max_hu=float(roi["max_hu"]),
            high_area_mm2=float(roi["high_area_mm2"]),
        )
        for roi in rois
    ]


def replay_case(result_path: Path, settings: Settings) -> dict[str, Any]:
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    facts = load_facts(payload)
    outcome = repair_report(payload.get("report", ""), facts=facts, settings=settings)
    hygiene = check_report_hygiene(outcome.text)
    # prompt 置空：历史结果没有存原始题干，这里只验证不依赖题干的文本规则。
    verification = verify_report(
        outcome.text,
        facts=facts,
        retrieved_count=0,
        prompt="",
        settings=settings,
    )
    return {
        "case_id": payload.get("request_id") or result_path.parent.name,
        "changed": outcome.changed,
        "hygiene": hygiene.status,
        "blocking": [check.name for check in verification.blocking],
        "passed": verification.passed,
    }


def replay_batch(batch_dir: Path, settings: Settings) -> list[dict[str, Any]]:
    return [
        replay_case(path, settings) for path in sorted(batch_dir.glob("*/result.json"))
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="回放批量复核结果：repair → verify（不加载模型）"
    )
    parser.add_argument(
        "--batch",
        default="reports/review-batch-20",
        help="包含 */result.json 的目录",
    )
    parser.add_argument("--json", action="store_true", help="输出 JSON 而不是表格")
    args = parser.parse_args(argv)

    settings = Settings()
    # repair / verify 不碰模型；这里只是给 Settings 一个合法后端，避免误加载权重。
    settings.model.backend = "mock"
    rows = replay_batch(Path(args.batch), settings)
    if not rows:
        print(f"没有找到 result.json：{args.batch}", file=sys.stderr)
        return 2

    leaked = [row for row in rows if row["hygiene"] == "fail"]
    failed = [row for row in rows if not row["passed"]]

    if args.json:
        print(
            json.dumps(
                {"cases": rows, "leaked": len(leaked), "failed": len(failed)},
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        for row in rows:
            flags = ",".join(row["blocking"]) or "-"
            print(
                f"{row['case_id']:<24} hygiene={row['hygiene']:<4} "
                f"changed={str(row['changed']):<5} blocking={flags}"
            )
        print(f"\nreplayed={len(rows)} leaked={len(leaked)} failed={len(failed)}")

    return 1 if leaked or failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
