"""Evaluate base vs LoRA adapter on the IU X-Ray validation split.

This is deliberately small: greedy decoding and lexical metrics
(BLEU / ROUGE-L / entity recall).  Use ``--limit`` to choose 20 for a smoke or
100 for the 1,000-example run.  It is a pipeline check, not a clinical
evaluation.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from medvlm.evaluate.metrics import batch_evaluate
from medvlm.training.qlora import QloraConfig, build_model


def _load_records(data_dir: Path, limit: int) -> list[dict[str, Any]]:
    import json as _json

    path = data_dir / "val.jsonl"
    records = [
        _json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit > 0:
        records = records[:limit]
    return records


def _generate(model: Any, processor: Any, record: dict[str, Any], max_new_tokens: int) -> str:
    import torch
    from PIL import Image

    image = Image.open(str(record["image"])).convert("RGB")
    prompt = str(
        record.get("prompt")
        or "Generate a radiology report for this chest radiograph. "
        "Use two sections: Findings and Impression."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    inputs = {key: value.to("cuda") for key, value in inputs.items()}
    input_len = int(inputs["input_ids"].shape[1])
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    return processor.tokenizer.decode(output[0][input_len:], skip_special_tokens=True).strip()


def _diversity(texts: list[str]) -> dict[str, float]:
    counts = Counter(texts)
    dominant = counts.most_common(1)[0][1] if counts else 0
    return {
        "unique": len(counts),
        "dominant_share": round(dominant / max(1, len(texts)), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="D:/medvlm-models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--adapter", default="outputs/iu_xray_qlora_200/adapter")
    parser.add_argument("--data-dir", default="data/iu_xray")
    parser.add_argument("--out", default="outputs/iu_xray_eval_200")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    import torch

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records = _load_records(Path(args.data_dir), args.limit)
    if not records:
        raise SystemExit("validation split is empty")

    config = QloraConfig(
        model_path=args.model,
        data_dir=args.data_dir,
        output_dir=str(out / "unused"),
    )
    model, processor, _ = build_model(config)
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    from peft import PeftModel

    if not isinstance(model, PeftModel):
        model = PeftModel.from_pretrained(model, args.adapter)
    else:
        model.load_adapter(args.adapter, adapter_name="default", is_trainable=False)
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()

    predictions: list[dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats()

    for index, record in enumerate(records, start=1):
        reference = str(record["answer"])
        with model.disable_adapter():
            base = _generate(model, processor, record, args.max_new_tokens)
        adapter = _generate(model, processor, record, args.max_new_tokens)
        predictions.append(
            {
                "id": record.get("id", str(index)),
                "image": record["image"],
                "reference": reference,
                "base": base,
                "adapter": adapter,
            }
        )
        print(f"[{index}/{len(records)}] {record.get('id', index)}", flush=True)

    base_metrics = batch_evaluate(
        [item["base"] for item in predictions],
        [item["reference"] for item in predictions],
    )
    adapter_metrics = batch_evaluate(
        [item["adapter"] for item in predictions],
        [item["reference"] for item in predictions],
    )

    summary = {
        "model": args.model,
        "adapter_path": args.adapter,
        "data_dir": args.data_dir,
        "limit": len(predictions),
        "max_new_tokens": args.max_new_tokens,
        "base": base_metrics,
        "adapter": adapter_metrics,
        "diversity": {
            "base": _diversity([item["base"] for item in predictions]),
            "adapter": _diversity([item["adapter"] for item in predictions]),
        },
        "delta": {
            key: round(adapter_metrics.get(key, 0.0) - base_metrics.get(key, 0.0), 4)
            for key in sorted(set(base_metrics) | set(adapter_metrics))
        },
        "cuda_peak_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
    }
    (out / "predictions.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in predictions) + "\n",
        encoding="utf-8",
    )
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
