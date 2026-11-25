"""Qwen2.5-VL 推理后端。

重依赖全部延迟到 ``__init__`` 里导入，保证：
* ``import medvlm`` 不需要 torch；
* 没有 GPU 的机器上也能跑 mock 后端与全部单元测试。

相比原实现，这里修掉了几个真实问题：
* 不再用 ``importlib`` 动态拼模型类，改用 ``AutoModelForImageTextToText``；
* ``temperature=None`` 只在不采样时出现，避免 transformers 参数校验报错；
* 生成过程加线程锁：多线程进入 HF ``generate`` 会争抢 KV cache / CUDA graph；
* adapter 在 4/8bit 下不强行 merge（量化权重无法安全合并）。
"""

from __future__ import annotations

import logging
import re
import threading

from PIL import Image

from medvlm.config import ModelSettings

logger = logging.getLogger(__name__)

_DTYPES = {
    "bfloat16": "bfloat16",
    "float16": "float16",
    "float32": "float32",
    "auto": "auto",
}


class QwenVLModel:
    """Qwen2.5-VL / Qwen2-VL 的本地推理封装。"""

    def __init__(self, settings: ModelSettings) -> None:
        self.settings = settings
        self.name = settings.name_or_path
        self._lock = threading.Lock()

        try:
            from medvlm._bootstrap import import_torch

            # 必须先导入 torch：transformers 内部也会 import torch，
            # 顺序反了会绕过 Windows DLL 预加载逻辑。
            torch = import_torch()
            from transformers import AutoProcessor
        except ImportError as exc:  # pragma: no cover - 取决于环境
            raise ImportError(
                "真实模型推理需要 torch/transformers：pip install 'medvlm[vl]'"
            ) from exc
        except OSError as exc:  # pragma: no cover - Windows DLL 问题
            raise RuntimeError(f"torch 加载失败: {exc}") from exc

        self._torch = torch
        if settings.quantization != "none" and not torch.cuda.is_available():
            raise RuntimeError(
                f"设置了 quantization={settings.quantization}，但当前环境没有可用 CUDA；"
                "请改用 --quantization none 或换 GPU 机器"
            )

        logger.info(
            "加载模型 %s（dtype=%s, quantization=%s, device_map=%s）",
            settings.name_or_path,
            settings.dtype,
            settings.quantization,
            settings.device_map,
        )

        quant_config = self._build_quant_config(settings, torch)
        model_kwargs: dict = {
            "trust_remote_code": True,
            "device_map": settings.device_map,
            "quantization_config": quant_config,
        }
        if settings.dtype != "auto":
            dtype_value = getattr(torch, _DTYPES[settings.dtype])
            # transformers>=4.56 用 dtype=，旧版本用 torch_dtype=
            if _supports_dtype_kwarg():
                model_kwargs["dtype"] = dtype_value
            else:
                model_kwargs["torch_dtype"] = dtype_value

        self.processor = AutoProcessor.from_pretrained(
            settings.name_or_path, trust_remote_code=True
        )
        self.model = _load_model_class().from_pretrained(settings.name_or_path, **model_kwargs)

        if settings.adapter_path:
            self._apply_adapter(settings)

        self.model.eval()
        logger.info("模型加载完成")

    def _build_quant_config(self, settings: ModelSettings, torch) -> object | None:
        if settings.quantization == "none":
            return None
        from transformers import BitsAndBytesConfig

        if settings.quantization == "4bit":
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        return BitsAndBytesConfig(load_in_8bit=True)

    def _apply_adapter(self, settings: ModelSettings) -> None:
        from peft import PeftModel

        logger.info("加载 LoRA adapter: %s", settings.adapter_path)
        self.model = PeftModel.from_pretrained(self.model, settings.adapter_path)
        if settings.quantization == "none":
            # 只有全精度权重才能安全合并；量化模型保留 adapter 即可
            self.model = self.model.merge_and_unload()

    def generate(
        self,
        image: Image.Image,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.3,
        top_p: float = 0.9,
        do_sample: bool = False,
    ) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images, videos = _process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=images,
            videos=videos,
            padding=True,
            return_tensors="pt",
        )
        inputs = _move_to_device(inputs, self.model.device)

        generate_kwargs: dict = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            generate_kwargs.update(temperature=temperature, top_p=top_p)

        with self._lock, self._torch.inference_mode():
            generated = self.model.generate(**inputs, **generate_kwargs)

        trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated, strict=False)
        ]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]


def _load_model_class():
    import transformers

    for attr in ("AutoModelForImageTextToText", "Qwen2_5_VLForConditionalGeneration"):
        candidate = getattr(transformers, attr, None)
        if candidate is not None:
            return candidate
    return transformers.AutoModel  # 兜底：老版本 transformers


def _supports_dtype_kwarg() -> bool:
    """transformers>=4.56 把 ``torch_dtype`` 改名为 ``dtype``。"""

    try:
        import transformers
    except ImportError:  # pragma: no cover
        return False
    match = re.match(r"(\d+)\.(\d+)", getattr(transformers, "__version__", ""))
    if not match:
        return False
    return (int(match.group(1)), int(match.group(2))) >= (4, 56)


def _process_vision_info(messages: list[dict]):
    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:  # pragma: no cover - 取决于环境
        images = [
            item["image"]
            for message in messages
            for item in message.get("content", [])
            if isinstance(item, dict) and item.get("type") == "image"
        ]
        return images, None
    return process_vision_info(messages)


def _move_to_device(inputs, device):
    try:
        return inputs.to(device)
    except (AttributeError, TypeError, RuntimeError):  # pragma: no cover - 分片模型
        return inputs
