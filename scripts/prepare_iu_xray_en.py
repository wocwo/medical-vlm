#!/usr/bin/env python3
"""Build a small, English-only IU X-Ray smoke set with honest labels.

The HF mirror only has free-text findings.  A keyword split calls
``no pleural effusion`` abnormal, so the old 783/217 sample was mostly normal
reports.  This script:

* labels each report with ``classify_report`` (negation / uncertain aware);
* drops duplicate images;
* caps repeated report templates;
* samples abnormal and normal balances;
* writes English ``Findings:`` reports and an audit CSV.

It is intentionally a smoke-set builder, not the final training pipeline.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from medvlm.training.iu_xray import PROMPT, IuXraySample, clean_text, format_report
from medvlm.training.labels import ReportLabels, classify_report, template_hash


@dataclass
class Candidate:
    index: int
    text: str
    image_bytes: bytes
    labels: ReportLabels
    template: str


def _select(
    candidates: list[Candidate],
    target: int,
    max_per_template: int,
    rng: random.Random,
) -> list[Candidate]:
    pool = list(candidates)
    rng.shuffle(pool)
    counts: Counter[str] = Counter()
    chosen: list[Candidate] = []
    for item in pool:
        if counts[item.template] >= max_per_template:
            continue
        chosen.append(item)
        counts[item.template] += 1
        if len(chosen) == target:
            break
    return chosen


def _split(items: list[Candidate], val_ratio: float, test_ratio: float, rng: random.Random) -> dict[str, list[Candidate]]:
    pool = list(items)
    rng.shuffle(pool)
    n = len(pool)
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
    n_test = max(1, int(round(n * test_ratio))) if n >= 3 else 0
    if n_val + n_test >= n:
        n_val = max(1, n // 5)
        n_test = max(1, n // 5)
    return {
        "train": pool[: n - n_val - n_test],
        "val": pool[n - n_val - n_test : n - n_test],
        "test": pool[n - n_test :],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parquet", default="data/raw/iu_xray_hf/train-00000.parquet")
    parser.add_argument("--out", default="data/iu_xray_en_smoke")
    parser.add_argument("--max-samples", type=int, default=160, help="total; half abnormal, half normal")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--max-template-share", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-out", default="reports/iu_xray_en_smoke_audit.csv")
    args = parser.parse_args()

    if args.max_samples < 20 or args.max_samples % 2:
        raise ValueError("--max-samples must be even and >= 20")
    target_per_class = args.max_samples // 2
    max_per_template = max(1, int(target_per_class * args.max_template_share))

    import pyarrow.parquet as pq
    from PIL import Image

    rows = pq.ParquetFile(args.parquet).read(columns=["image", "text"]).to_pylist()
    buckets: dict[str, list[Candidate]] = defaultdict(list)
    seen_images: set[str] = set()
    seen_reports: set[str] = set()
    skipped = Counter()

    for index, row in enumerate(rows):
        text = clean_text(row.get("text"))
        raw = (row.get("image") or {}).get("bytes")
        if not text or not raw:
            skipped["empty"] += 1
            continue
        image_hash = hashlib.sha1(raw).hexdigest()
        if image_hash in seen_images:
            skipped["duplicate_image"] += 1
            continue
        seen_images.add(image_hash)
        report_key = template_hash(text)
        if report_key in seen_reports:
            skipped["duplicate_report"] += 1
            continue
        seen_reports.add(report_key)
        labels = classify_report(text)
        buckets[labels.label].append(Candidate(index, text, raw, labels, report_key))

    rng = random.Random(args.seed)
    abnormal = _select(buckets["abnormal"], target_per_class, max_per_template, rng)
    normal = _select(buckets["normal"], target_per_class, max_per_template, rng)
    if len(abnormal) < target_per_class or len(normal) < target_per_class:
        raise RuntimeError(
            f"not enough candidates: abnormal={len(abnormal)}/{target_per_class}, "
            f"normal={len(normal)}/{target_per_class}"
        )

    # Stratify each class independently so val/test keep both labels.
    parts: dict[str, list[Candidate]] = defaultdict(list)
    for _name, items in (("abnormal", abnormal), ("normal", normal)):
        split = _split(items, args.val_ratio, args.test_ratio, rng)
        for part, part_items in split.items():
            parts[part].extend(part_items)

    out_dir = Path(args.out)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    audit_rows: list[dict[str, str]] = []
    counts: dict[str, dict[str, int]] = {}
    for part in ("train", "val", "test"):
        records = []
        label_counts = Counter()
        for item in sorted(parts[part], key=lambda x: x.index):
            path = image_dir / f"iu_hf_{item.index:05d}.png"
            if not path.exists():
                Image.open(io.BytesIO(item.image_bytes)).convert("RGB").save(path, format="PNG")
            sample = IuXraySample(
                uid=f"hf{part}{item.index:05d}",
                image=path,
                findings=item.text,
                impression="",
                report=format_report(item.text, ""),
                projection="Frontal",
            )
            record = sample.as_record()
            record["label"] = item.labels.label
            record["categories"] = list(item.labels.categories)
            record["template_hash"] = item.template
            records.append(record)
            label_counts[item.labels.label] += 1
            audit_rows.append(
                {
                    "split": part,
                    "uid": sample.uid,
                    "label": item.labels.label,
                    "categories": "|".join(item.labels.categories),
                    "negated": "|".join(item.labels.negated),
                    "uncertain": "|".join(item.labels.uncertain),
                    "text": item.text,
                }
            )
        (out_dir / f"{part}.jsonl").write_text(
            "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
            encoding="utf-8",
        )
        counts[part] = dict(label_counts)

    manifest = {
        "source": str(args.parquet),
        "prompt": PROMPT,
        "counts": counts,
        "max_samples": args.max_samples,
        "max_per_template": max_per_template,
        "skipped": dict(skipped),
        "split": "image-level, not patient-level (HF mirror has no patient id)",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    audit_path = Path(args.audit_out)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit_rows[0]))
        writer.writeheader()
        writer.writerows(audit_rows)

    print(json.dumps({"counts": counts, "skipped": dict(skipped), "audit": str(audit_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
