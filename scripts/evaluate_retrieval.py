"""在种子知识库上跑一个小型检索回归，不调用 LLM。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from medvlm.config import RAGSettings  # noqa: E402
from medvlm.evaluation import evaluate_retrieval, load_retrieval_cases  # noqa: E402
from medvlm.rag.engine import RagEngine  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="data/eval/seed_retrieval.jsonl")
    parser.add_argument("--kb", default="data/kb/seed_kb.jsonl")
    parser.add_argument("--index", default="data/index/seed")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--out", default="reports/retrieval_seed.json")
    parser.add_argument(
        "--v2",
        action="store_true",
        help="query expansion + lexical rerank (RagEngine.retrieve_v2)",
    )
    args = parser.parse_args(argv)

    cases = load_retrieval_cases(args.cases)
    engine = RagEngine.open(
        RAGSettings(kb_path=Path(args.kb), index_dir=Path(args.index), top_k=args.top_k),
        auto_build=True,
    )

    class V2Retriever:
        def retrieve(self, query: str, *, top_k: int = 4):
            return engine.retrieve_v2(query, top_k=top_k)

    report = evaluate_retrieval(cases, V2Retriever() if args.v2 else engine, top_k=args.top_k)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"cases={report['summary']['count']} top_k={args.top_k}")
    print(
        "Hit@1={hit_at_1:.3f} Hit@3={hit_at_3:.3f} "
        "Hit@{k}={hit:.3f} MRR={mrr:.3f}".format(
            hit_at_1=report["summary"]["hit_at_1"],
            hit_at_3=report["summary"]["hit_at_3"],
            k=args.top_k,
            hit=report["summary"][f"hit_at_{args.top_k}"],
            mrr=report["summary"]["mrr"],
        )
    )
    for row in report["cases"]:
        if not row[f"hit_at_{args.top_k}"]:
            print(f"MISS {row['id']}: expected={row['expected_ids']} got={row['retrieved_ids']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
