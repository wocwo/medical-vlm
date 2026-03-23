"""
快速测试脚本 - 测试模型推理
"""
import os
import sys
import argparse
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from inference.model_loader import load_model
from PIL import Image
import requests
from io import BytesIO


def download_test_image():
    """下载测试用的医学图像"""
    # 使用一个公开的医学图像示例
    urls = [
        "https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation",
    ]
    print("请提供本地医学图像路径进行测试")
    return None


def main():
    parser = argparse.ArgumentParser(description="Quick test for Medical VLM")
    parser.add_argument("--model_path", type=str, required=True, help="Model path")
    parser.add_argument("--adapter_path", type=str, default=None, help="LoRA adapter path")
    parser.add_argument("--image", type=str, help="Image path")
    parser.add_argument("--prompt", type=str, default="Please describe this medical image.")
    parser.add_argument("--load_in_4bit", action="store_true", help="Use 4-bit quantization")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Medical VLM Quick Test")
    print("=" * 60)
    
    # 加载模型
    print(f"\nLoading model: {args.model_path}")
    if args.adapter_path:
        print(f"Using adapter: {args.adapter_path}")
    
    model = load_model(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        load_in_4bit=args.load_in_4bit,
    )
    print("Model loaded successfully!")
    
    # 如果没有提供图像，创建空白测试图像
    if args.image and Path(args.image).exists():
        image = Image.open(args.image).convert("RGB")
        print(f"\nLoaded image: {args.image}")
    else:
        print("\nNo image provided, creating test image...")
        image = Image.new('RGB', (512, 512), color='gray')
        # 添加一些图案模拟医学图像
        from PIL import ImageDraw
        draw = ImageDraw.Draw(image)
        draw.ellipse([150, 150, 350, 350], fill='darkgray', outline='black', width=2)
        draw.rectangle([200, 200, 300, 300], fill='gray')
    
    # 生成诊断
    print(f"\nPrompt: {args.prompt}")
    print("\nGenerating diagnosis...")
    print("-" * 60)
    
    result = model.generate(
        image=image,
        prompt=args.prompt,
        max_new_tokens=512,
        temperature=0.7,
    )
    
    print("\nDiagnosis Result:")
    print(result)
    print("-" * 60)
    
    print("\nTest completed successfully!")


if __name__ == "__main__":
    main()
