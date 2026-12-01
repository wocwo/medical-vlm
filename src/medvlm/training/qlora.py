"""Minimal QLoRA smoke trainer for IU X-Ray reports.

This is deliberately small: one image per step, a single GPU, no distributed
launch.  It is enough to prove that the data format, image processor, 4-bit
quantisation, LoRA injection and label masking work on a 4 GB laptop GPU.

The target is a *smoke*, not a clinically useful model.  A real run needs many
more steps, a held-out evaluation and clinician review.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from .runtime import preload_vc_runtime

# Must happen before importing torch/transformers on this Windows host.
preload_vc_runtime()

import torch  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402
from transformers import (  # noqa: E402
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

from .iu_xray import PROMPT  # noqa: E402


@dataclass(frozen=True)
class QloraConfig:
    model_path: str = "D:/medvlm-models/Qwen3-VL-2B-Instruct"
    data_dir: str = "data/iu_xray"
    output_dir: str = "outputs/iu_xray_qlora"
    max_steps: int = 1
    learning_rate: float = 1e-4
    gradient_accumulation_steps: int = 4
    max_length: int = 1024
    image_max_pixels: int = 65536
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    seed: int = 42


class ReportDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path,
        *,
        split: str = "train",
        limit: int | None = None,
        only_existing: bool = True,
    ) -> None:
        import json

        path = Path(data_dir) / f"{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"找不到 {path}；先运行 scripts/prepare_iu_xray.py")
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if only_existing:
            records = [record for record in records if Path(str(record["image"])).is_file()]
        if limit is not None and limit > 0:
            records = records[:limit]
        if not records:
            raise ValueError(f"{path} 为空")
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        image_path = Path(str(record["image"]))
        if not image_path.exists():
            raise FileNotFoundError(f"图片不存在: {image_path}")
        return {
            "image": Image.open(image_path).convert("RGB"),
            "prompt": str(record.get("prompt") or PROMPT),
            "answer": str(record["answer"]),
            "id": str(record.get("id", index)),
        }


class ReportCollator:
    """Build prompt-masked labels for one image/report pair.

    Qwen3's chat template does not expose ``{% generation %}``, so we encode the
    user turn and the full conversation separately and mask the prefix.  This
    avoids training the model to reproduce the prompt or the image tokens.
    """

    def __init__(self, processor: Any, *, max_length: int = 1024) -> None:
        self.processor = processor
        self.max_length = max_length

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if len(features) != 1:
            raise ValueError("smoke collator 只支持 batch_size=1")
        item = features[0]
        image = item["image"]
        user_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": item["prompt"]},
                ],
            }
        ]
        full_messages = user_messages + [
            {"role": "assistant", "content": [{"type": "text", "text": item["answer"]}]}
        ]
        prompt_text = self.processor.apply_chat_template(
            user_messages, tokenize=False, add_generation_prompt=True
        )
        full_text = self.processor.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )
        prompt = self.processor(text=[prompt_text], images=[image], return_tensors="pt")
        full = self.processor(text=[full_text], images=[image], return_tensors="pt")
        prompt_len = int(prompt["input_ids"].shape[1])
        full_len = int(full["input_ids"].shape[1])
        if full_len > self.max_length:
            raise ValueError(
                f"样本 {item.get('id')} 长度 {full_len} 超过 max_length={self.max_length}；"
                "调大 --max-length 或缩小图片。"
            )
        labels = full["input_ids"].clone()
        labels[:, :prompt_len] = -100
        return {
            "input_ids": full["input_ids"],
            "attention_mask": full["attention_mask"],
            "labels": labels,
            "pixel_values": full["pixel_values"],
            "image_grid_thw": full["image_grid_thw"],
        }


def build_model(config: QloraConfig) -> tuple[Any, Any, Any]:
    """Load the 4-bit model, attach LoRA, and return (model, processor, peft_model)."""

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    processor = AutoProcessor.from_pretrained(config.model_path)
    # The shipped config allows 16M pixels, which turns one 3k x 2k PNG into
    # ~5k tokens.  Cap the long/short edge for a 4 GB smoke.
    processor.image_processor.size = {
        "longest_edge": config.image_max_pixels,
        "shortest_edge": config.image_max_pixels,
    }
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        config.model_path,
        quantization_config=quantization,
        device_map={"": 0},
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    # With gradient checkpointing, at least one input must require grad or the
    # checkpointed graph is discarded and backward sees no grad_fn.
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model, processor, model


def train(config: QloraConfig, *, limit: int | None = None) -> dict[str, Any]:
    model, processor, peft_model = build_model(config)
    peft_model.print_trainable_parameters()
    dataset = ReportDataset(config.data_dir, limit=limit)
    collator = ReportCollator(processor, max_length=config.max_length)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=1,
        max_steps=config.max_steps,
        logging_steps=1,
        save_steps=max(10, config.max_steps),
        save_total_limit=2,
        remove_unused_columns=False,
        report_to=[],
        fp16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        dataloader_pin_memory=False,
        seed=config.seed,
        logging_dir=str(output_dir / "logs"),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=collator,
    )
    result = trainer.train()
    adapter_dir = output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    return {
        "steps": int(result.global_step),
        "train_loss": float(result.training_loss),
        "adapter_dir": str(adapter_dir),
        "examples": len(dataset),
        "max_steps": config.max_steps,
        "cuda_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }
