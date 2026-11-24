"""
VLM模型加载器
支持LoRA模型、合并模型、量化模型
"""
import torch
from pathlib import Path
from typing import Optional, Union, List
from PIL import Image
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MedicalVLM:
    """医疗VLM推理类"""
    
    def __init__(
        self,
        model_path: str,
        adapter_path: Optional[str] = None,
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        device: str = "auto",
    ):
        """
        初始化医疗VLM模型
        
        Args:
            model_path: 模型路径 (基础模型或合并后的模型)
            adapter_path: LoRA适配器路径 (如果使用LoRA)
            load_in_4bit: 是否使用4bit量化
            load_in_8bit: 是否使用8bit量化
            device: 设备 (auto/cpu/cuda)
        """
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.device = device
        
        logger.info(f"Loading model: {model_path}")
        
        # 导入transformers相关库
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
        )
        
        # 尝试导入Qwen2.5-VL模型类
        try:
            from transformers.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
            ModelClass = Qwen2_5_VLForConditionalGeneration
            logger.info("Using Qwen2_5_VLForConditionalGeneration")
        except ImportError:
            from transformers import AutoModel
            ModelClass = AutoModel
            logger.info("Using AutoModel")
        
        # 量化配置
        quantization_config = None
        if load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            logger.info("Using 4-bit quantization")
        elif load_in_8bit:
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)
            logger.info("Using 8-bit quantization")
        
        # 加载处理器
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=True
        )
        
        # 加载模型
        self.model = ModelClass.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            quantization_config=quantization_config,
            device_map=device,
            trust_remote_code=True,
        )
        
        # 加载LoRA适配器
        if adapter_path and Path(adapter_path).exists():
            logger.info(f"Loading LoRA adapter: {adapter_path}")
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            self.model = self.model.merge_and_unload()
        
        self.model.eval()
        logger.info("Model loaded successfully!")
        
        # 设置vision_info处理器
        self._setup_vision_processor()
    
    def _setup_vision_processor(self):
        """设置vision info处理器"""
        try:
            from qwen_vl_utils import process_vision_info
            self.process_vision_info = process_vision_info
        except ImportError:
            logger.warning("qwen_vl_utils not available, using fallback method")
            self.process_vision_info = self._fallback_process_vision_info
    
    def _fallback_process_vision_info(self, messages):
        """替代方法处理vision info"""
        images = []
        videos = []
        for msg in messages:
            content = msg.get("content", [])
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        if item.get("type") == "image":
                            img = item.get("image")
                            if img is not None:
                                images.append(img)
                        elif item.get("type") == "video":
                            vid = item.get("video")
                            if vid is not None:
                                videos.append(vid)
        return images, videos
    
    def generate(
        self,
        image: Union[Image.Image, str, Path],
        prompt: str = "Please describe this medical image in detail and provide diagnostic analysis.",
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        do_sample: bool = True,
    ) -> str:
        """Generate medical image diagnosis report"""
        # Load image
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        
        # Build conversation
        messages = [
            {
                "role": "system",
                "content": "You are a professional medical imaging expert. Please provide detailed description and professional diagnostic analysis based on the medical image. Note: Your diagnosis is for reference only, please consult a professional doctor for final diagnosis."
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        
        # Process input
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = self.process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)
        
        # Generate
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if do_sample else None,
                top_p=top_p if do_sample else None,
                top_k=top_k if do_sample else None,
                do_sample=do_sample,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )
        
        # Decode output
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        
        return output_text


def load_model(
    model_path: str,
    adapter_path: Optional[str] = None,
    **kwargs
) -> MedicalVLM:
    """Convenience function to load medical VLM model"""
    return MedicalVLM(model_path, adapter_path, **kwargs)
