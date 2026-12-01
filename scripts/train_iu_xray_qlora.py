#!/usr/bin/env python3
"""One-GPU QLoRA smoke on IU X-Ray.

    # Data only (no torch/model)
    python scripts/train_iu_xray_qlora.py --dry-run

    # One optimiser step on one example
    python scripts/train_iu_xray_qlora.py --max-steps 1 --limit 1 \
        --output-dir outputs/iu_xray_qlora_smoke

This is a smoke, not a clinical model.  See docs/agent/M4-FINETUNE-SMOKE.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="D:/medvlm-models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--data-dir", default="data/iu_xray")
    parser.add_argument("--output-dir", default="outputs/iu_xray_qlora")
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--image-max-pixels", type=int, default=65536)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="只检查 JSONL/图片，不加载模型")
    args = parser.parse_args()

    if args.dry_run:
        from medvlm.training.iu_xray import build_samples  # noqa: F401

        data_dir = Path(args.data_dir)
        for split in ("train", "val", "test"):
            path = data_dir / f"{split}.jsonl"
            if not path.exists():
                print(f"缺少 {path}", file=sys.stderr)
                return 2
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            missing = [row["image"] for row in rows if not Path(row["image"]).exists()]
            print(f"{split}: {len(rows)} 条，缺图 {len(missing)}")
            if missing:
                print(f"  例如: {missing[0]}", file=sys.stderr)
        return 0

    # Importing qlora preloads the VC runtime before torch; keep this inside
    # main so --dry-run does not need torch.
    from medvlm.training.qlora import QloraConfig, train

    config = QloraConfig(
        model_path=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_length=args.max_length,
        image_max_pixels=args.image_max_pixels,
        lora_r=args.lora_r,
    )
    result = train(config, limit=args.limit)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
