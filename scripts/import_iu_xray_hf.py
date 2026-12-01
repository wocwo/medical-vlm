#!/usr/bin/env python3
"""Import the HF mirror of IU X-Ray (image + findings) into our JSONL layout.

The Kaggle per-file endpoint is heavily rate-limited, so this importer is a
fallback for the public HuggingFace mirror.  It keeps the same study-level
split and report format as ``prepare_iu_xray.py`` so the training/eval scripts
do not need a second code path.

    python scripts/import_iu_xray_hf.py \
        --parquet data/raw/iu_xray_hf/train-00000.parquet \
        --max-samples 1000 --out data/iu_xray_hf
"""

from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path

from medvlm.training.iu_xray import IuXraySample, format_report, write_dataset

ABNORMAL_TERMS = (
    "opacity",
    "effusion",
    "consolidation",
    "nodule",
    "mass",
    "pneumonia",
    "edema",
    "atelectasis",
    "fracture",
    "cardiomegaly",
    "lesion",
    "infiltrate",
    "density",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parquet", default="data/raw/iu_xray_hf/train-00000.parquet")
    parser.add_argument("--out", default="data/iu_xray_hf")
    parser.add_argument("--image-dir", default=None)
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import pyarrow.parquet as pq
    from PIL import Image

    out_dir = Path(args.out)
    image_dir = Path(args.image_dir) if args.image_dir else out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    table = pq.ParquetFile(args.parquet).read(columns=["image", "text"])
    rows = table.to_pylist()
    abnormal, normal = [], []
    for index, row in enumerate(rows):
        text = (row.get("text") or "").strip()
        if not text:
            continue
        record = (index, text, row["image"]["bytes"])
        if any(term in text.lower() for term in ABNORMAL_TERMS):
            abnormal.append(record)
        else:
            normal.append(record)

    rng = random.Random(args.seed)
    rng.shuffle(abnormal)
    rng.shuffle(normal)
    # The mirror is abnormal-heavy (1803 vs 217), so do not force a 50/50 split
    # that would silently cap the dataset at 717.  Keep all available normal
    # cases and fill the rest with abnormal ones.
    n_normal = min(len(normal), args.max_samples // 2)
    n_abnormal = min(len(abnormal), args.max_samples - n_normal)
    chosen = abnormal[:n_abnormal] + normal[:n_normal]
    print(f"parquet rows={len(rows)} abnormal={len(abnormal)} normal={len(normal)} chosen={len(chosen)}")

    samples: list[IuXraySample] = []
    for index, text, raw in chosen:
        path = image_dir / f"iu_hf_{index:05d}.png"
        if not path.exists():
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            image.save(path, format="PNG")
        samples.append(
            IuXraySample(
                uid=f"hf{index:05d}",
                image=path,
                findings=text,
                impression="",
                report=format_report(text, ""),
                projection="Frontal",
            )
        )

    manifest = write_dataset(
        samples,
        out_dir,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        meta_dir=Path(args.parquet).parent,
    )
    print(json.dumps({"counts": manifest["counts"], "missing": len(manifest["missing_images"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
