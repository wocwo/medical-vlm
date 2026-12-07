"""Merge the hand-written seed KB with page-level guideline chunks.

    python scripts/merge_kb.py
    python scripts/merge_kb.py --seed data/kb/seed_kb.jsonl         --guides data/guidelines/kb.jsonl --out data/kb/medvlm_kb.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def merge(seed: list[dict], guides: list[dict]) -> list[dict]:
    merged, seen = [], set()
    for entry in seed + guides:
        if entry["id"] in seen:
            continue
        seen.add(entry["id"])
        entry.setdefault("language", "zh")
        entry.setdefault("review_status", "unreviewed")
        entry.setdefault("tags", [])
        merged.append(entry)
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default="data/kb/seed_kb.jsonl")
    parser.add_argument("--guides", default="data/guidelines/kb.jsonl")
    parser.add_argument("--out", default="data/kb/medvlm_kb.jsonl")
    args = parser.parse_args(argv)
    merged = merge(load(Path(args.seed)), load(Path(args.guides)))
    Path(args.out).write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in merged) + "\n", encoding="utf-8")
    print(f"{len(merged)} 条 -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
