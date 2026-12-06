"""13 条人工路由样例的回归；不是临床分诊准确率。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from medvlm.agent.router import CaseRouter  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="data/eval/clinic_routing.jsonl")
    parser.add_argument("--out", default="reports/routing_seed.json")
    args = parser.parse_args(argv)

    rows = [
        json.loads(line)
        for line in Path(args.cases).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    router = CaseRouter()
    results = []
    for row in rows:
        decision = router.route(row["text"])
        route_ok = decision.route.value == row["expected_route"]
        level_ok = decision.safety_level.value == row["expected_level"]
        results.append(
            {
                "id": row["id"],
                "text": row["text"],
                "expected_route": row["expected_route"],
                "got_route": decision.route.value,
                "expected_level": row["expected_level"],
                "got_level": decision.safety_level.value,
                "route_ok": route_ok,
                "level_ok": level_ok,
            }
        )
    total = len(results)
    summary = {
        "count": total,
        "route_accuracy": round(sum(r["route_ok"] for r in results) / total, 4),
        "level_accuracy": round(sum(r["level_ok"] for r in results) / total, 4),
        "note": "13 条人工构造的路由回归，不是临床分诊准确率。",
    }
    report = {"summary": summary, "cases": results}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"cases={total} route={summary['route_accuracy']:.3f} level={summary['level_accuracy']:.3f}")
    for row in results:
        if not (row["route_ok"] and row["level_ok"]):
            print(
                f"MISS {row['id']}: expected={row['expected_route']}/{row['expected_level']} "
                f"got={row['got_route']}/{row['got_level']}"
            )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
