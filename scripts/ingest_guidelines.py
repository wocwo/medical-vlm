"""把指南/说明书 PDF 导入成页级知识库 JSONL。

示例：
    python scripts/ingest_guidelines.py \
      --manifest data/guidelines/manifest.jsonl \
      --docs-dir data/guidelines \
      --out data/guidelines/kb.jsonl \
      --report reports/guideline_ingest.json

manifest 每行：
    {"id":"who-sepsis-2024","title":"Sepsis guidelines","file":"who-sepsis-2024.pdf",
     "publisher":"WHO","published_at":"2024","version":"2024","url":"https://...",
     "license":"CC BY-NC-SA 3.0 IGO","review_status":"unreviewed","language":"en"}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from medvlm.guidelines import (  # noqa: E402
    DEFAULT_CHUNK_CHARS,
    GuidelineError,
    ingest_manifest,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/guidelines/manifest.jsonl")
    parser.add_argument("--docs-dir", default="data/guidelines")
    parser.add_argument("--out", default="data/guidelines/kb.jsonl")
    parser.add_argument("--report", default="reports/guideline_ingest.json")
    parser.add_argument("--chunk-chars", type=int, default=DEFAULT_CHUNK_CHARS)
    parser.add_argument("--allow-empty", action="store_true")
    args = parser.parse_args(argv)

    try:
        report = ingest_manifest(
            args.manifest,
            args.docs_dir,
            args.out,
            chunk_chars=args.chunk_chars,
            allow_empty=args.allow_empty,
        )
    except (GuidelineError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        "documents={documents} pages={pages} chunks={chunks} unreviewed={unreviewed}".format(
            documents=len(report["entries"]),
            pages=report["pages"],
            chunks=report["documents"],
            unreviewed=report["unreviewed_chunks"],
        )
    )
    for entry in report["entries"]:
        print(
            f"{entry['status']:8s} {entry['id']} pages={entry['pages']} chunks={entry['chunks']}"
        )
    if report["missing"]:
        print(f"missing: {', '.join(report['missing'])}")
    print(f"wrote {args.out}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
