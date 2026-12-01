#!/usr/bin/env python3
"""Prepare the IU X-Ray chest radiograph + report dataset.

Examples::

    # Metadata only (fast; writes JSONL splits)
    python scripts/prepare_iu_xray.py --meta-dir data/raw/iu_xray

    # Metadata + 200 images for a QLoRA smoke
    python scripts/prepare_iu_xray.py --max-samples 200 --download-images

The default output is ``data/iu_xray``.  Images are kept in
``data/raw/iu_xray/images/images_normalized`` so a full Kaggle download can be
dropped in later without rewriting the JSONL files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from medvlm.training.iu_xray import (
    IMAGE_SUBDIR,
    build_samples,
    download_images,
    write_dataset,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta-dir", default="data/raw/iu_xray", help="含两个 CSV 的目录")
    parser.add_argument("--image-root", default=None, help="图片目录；默认 <meta-dir>/images/images_normalized")
    parser.add_argument("--out", default="data/iu_xray", help="输出 JSONL 的目录")
    parser.add_argument("--max-samples", type=int, default=None, help="只取 N 个 study（smoke 用）")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download-images", action="store_true", help="只下载缺失的 PNG")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    meta_dir = Path(args.meta_dir)
    image_root = Path(args.image_root) if args.image_root else meta_dir / IMAGE_SUBDIR
    samples = build_samples(
        meta_dir,
        image_root=image_root,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    print(f"选中 {len(samples)} 个 study；图片目录 {image_root}")

    if args.download_images:
        print(f"下载缺失图片（workers={args.workers}）…")
        ok, failed = download_images(samples, workers=args.workers)
        print(f"下载完成：成功 {ok}，失败 {failed}")
        if failed:
            return 2

    manifest = write_dataset(
        samples,
        args.out,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        meta_dir=meta_dir,
    )
    missing = len(manifest["missing_images"])
    print(json.dumps({"counts": manifest["counts"], "missing_images": missing}, ensure_ascii=False, indent=2))
    if missing:
        print(
            f"警告：仍有 {missing} 张图片缺失；训练前执行 --download-images 或放置完整图片目录。",
            file=sys.stderr,
        )
    print(f"输出目录: {Path(args.out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
