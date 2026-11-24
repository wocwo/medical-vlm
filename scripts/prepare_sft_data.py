#!/usr/bin/env python3
"""把 MedTrinity-25M（或兼容格式）转换成 LLaMA-Factory 可用的 SFT 数据。

相对旧版 ``download_data.py`` 的改动：

* 会生成 ``dataset_info.json``——**没有它 LLaMA-Factory 找不到数据集**，
  旧配置里的 ``dataset: train`` 实际上跑不起来；
* 按「图像内容 + 文本」去重，避免同一病例重复进入训练集；
* 切分前固定随机种子，保证可复现；
* 保存数据集清单（样本数、去重数、prompt 模板），方便写进实验记录；
* 图像统一转 RGB 存 JPEG，避免 RGBA/16bit PNG 在训练时炸掉。

用法::

    python scripts/prepare_sft_data.py --subset 25M_demo --max-samples 2000 --out data/processed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

PROMPT_TEMPLATES = [
    "请详细描述这张医学影像，并给出影像所见、鉴别诊断与建议。",
    "作为影像科医生，请分析这张检查图像并给出结构化报告。",
    "请观察这张医学影像，描述异常征象并说明依据。",
    "这张影像显示了哪些阳性与阴性所见？",
]


@dataclass
class Stats:
    total: int = 0
    kept: int = 0
    duplicates: int = 0
    empty_caption: int = 0
    splits: dict[str, int] = field(default_factory=dict)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="UCSC-VLAA/MedTrinity-25M")
    parser.add_argument("--subset", default="25M_demo", choices=["25M_demo", "25M_full"])
    parser.add_argument("--out", default="data/processed", help="输出目录")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_dataset

    print(f"加载数据集 {args.dataset} [{args.subset}] …")
    dataset = load_dataset(
        args.dataset,
        args.subset,
        cache_dir=args.cache_dir,
        trust_remote_code=True,
    )
    split_name = "train" if "train" in dataset else list(dataset.keys())[0]
    rows = dataset[split_name]
    if args.max_samples:
        rows = rows.select(range(min(args.max_samples, len(rows))))

    stats = Stats(total=len(rows))
    output_dir = Path(args.out)
    image_root = output_dir / "images"
    image_root.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    records: list[dict] = []
    rng = random.Random(args.seed)

    for index, item in enumerate(rows, start=1):
        caption = _caption_of(item)
        if not caption:
            stats.empty_caption += 1
            continue

        image = item.get("image")
        if image is None:
            continue
        image = _to_rgb(image)
        digest = hashlib.sha1(caption.encode("utf-8") + image.tobytes()).hexdigest()
        if digest in seen:
            stats.duplicates += 1
            continue
        seen.add(digest)

        relative = f"images/{digest[:16]}.jpg"
        image.save(output_dir / relative, format="JPEG", quality=95)
        records.append(
            {
                "id": f"sft_{len(records):06d}",
                "images": [relative],
                "messages": [
                    {"role": "user", "content": f"<image>{rng.choice(PROMPT_TEMPLATES)}"},
                    {"role": "assistant", "content": caption},
                ],
            }
        )
        stats.kept += 1
        if index % 200 == 0:
            print(f"  已处理 {index}/{len(rows)}，保留 {stats.kept} 条")

    if not records:
        raise SystemExit("没有可用样本：请检查 caption/image 字段是否正确")

    rng.shuffle(records)
    train, val, test = _split(records, args.val_ratio, args.test_ratio)
    for name, part in (("train", train), ("val", val), ("test", test)):
        if not part:
            continue
        path = output_dir / f"{name}.json"
        path.write_text(json.dumps(part, ensure_ascii=False, indent=2), encoding="utf-8")
        stats.splits[name] = len(part)
        print(f"{name}: {len(part)} 条 -> {path}")

    _write_dataset_info(output_dir, stats, args)
    print(json.dumps(stats.__dict__, ensure_ascii=False, indent=2))
    return 0


def _caption_of(item: dict) -> str:
    caption = item.get("caption") or item.get("conversations") or ""
    if isinstance(caption, list):
        for entry in caption:
            if isinstance(entry, dict) and entry.get("from") in {"gpt", "assistant"}:
                return str(entry.get("value", "")).strip()
            if isinstance(entry, str) and entry.strip():
                return entry.strip()
        return ""
    return str(caption).strip()


def _to_rgb(image) -> "object":
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(image).convert("RGB")


def _split(records: list[dict], val_ratio: float, test_ratio: float) -> tuple[list, list, list]:
    total = len(records)
    val_size = int(total * val_ratio)
    test_size = int(total * test_ratio)
    train = records[: total - val_size - test_size]
    val = records[total - val_size - test_size : total - test_size]
    test = records[total - test_size :]
    return train, val, test


def _write_dataset_info(output_dir: Path, stats: Stats, args: argparse.Namespace) -> None:
    sharegpt_columns = {
        "messages": "messages",
        "images": "images",
    }
    tags = {
        "role_tag": "role",
        "content_tag": "content",
        "user_tag": "user",
        "assistant_tag": "assistant",
    }
    info: dict[str, object] = {}
    for name in ("train", "val"):
        if stats.splits.get(name):
            info[f"medvlm_{name}"] = {
                "file_name": f"{name}.json",
                "formatting": "sharegpt",
                "columns": sharegpt_columns,
                "tags": tags,
            }
    manifest = {
        "dataset": args.dataset,
        "subset": args.subset,
        "stats": stats.__dict__,
        "prompt_templates": PROMPT_TEMPLATES,
    }
    (output_dir / "dataset_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"dataset_info.json 已生成（LLaMA-Factory 数据集名: {', '.join(info) or '无'}）")


if __name__ == "__main__":
    raise SystemExit(main())
