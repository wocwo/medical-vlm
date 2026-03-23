#!/usr/bin/env python3
"""
下载MedTrinity-25M数据集并转换为LLaMA Factory格式
"""
import os
import json
import argparse
from pathlib import Path
from tqdm import tqdm

try:
    from datasets import load_dataset
    from PIL import Image
except ImportError as e:
    print(f"请先安装依赖: pip install datasets pillow")
    raise e


def save_images_and_json(ds_split, output_dir: str, split_name: str = "train"):
    """
    将数据集转换为LLaMA Factory支持的多模态格式
    
    Args:
        ds_split: 数据集split (如 ds['train'])
        output_dir: 输出目录
        split_name: 数据集名称 (train/val/test)
    """
    output_path = Path(output_dir)
    image_dir = output_path / "images" / split_name
    image_dir.mkdir(parents=True, exist_ok=True)
    
    all_data = []
    
    print(f"处理 {split_name} 数据集...")
    for idx, item in enumerate(tqdm(ds_split)):
        # 生成唯一ID
        image_id = item.get('id', f"{split_name}_{idx:08d}")
        img_filename = f"{image_id}.jpg"
        img_path = image_dir / img_filename
        
        # 保存图像
        image = item["image"]
        if hasattr(image, 'save'):
            image.save(img_path)
        else:
            # 处理numpy数组格式
            import numpy as np
            from PIL import Image
            if isinstance(image, np.ndarray):
                Image.fromarray(image).save(img_path)
        
        # 构建对话格式 (LLaMA Factory格式)
        caption = item.get("caption", "")
        if isinstance(caption, list):
            caption = caption[0] if caption else ""
        
        # 多轮对话格式，增加更多样化的指令
        templates = [
            "<image>请详细描述这张医学图像，并给出诊断分析。",
            "<image>作为医生，请分析这张影像检查结果。",
            "<image>请观察这张医学图像，描述所见并提供诊断意见。",
            "<image>这张影像显示了什么？请给出专业诊断。",
        ]
        
        import random
        query = random.choice(templates)
        
        conversation = {
            "id": f"{split_name}_{idx}",
            "images": [str(img_path.relative_to(output_path))],
            "messages": [
                {
                    "role": "user",
                    "content": query
                },
                {
                    "role": "assistant",
                    "content": caption
                }
            ]
        }
        all_data.append(conversation)
    
    # 保存JSON
    json_path = output_path / f"{split_name}.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)
    
    print(f"{split_name} 数据集已保存: {len(all_data)} 条样本")
    print(f"JSON文件: {json_path}")
    print(f"图像目录: {image_dir}")
    
    return len(all_data)


def main():
    parser = argparse.ArgumentParser(description="下载并处理MedTrinity-25M数据集")
    parser.add_argument("--dataset", type=str, default="UCSC-VLAA/MedTrinity-25M",
                        help="数据集名称")
    parser.add_argument("--subset", type=str, default="25M_demo",
                        choices=["25M_demo", "25M_full"],
                        help="数据集子集 (demo约16万条, full约2500万条)")
    parser.add_argument("--output_dir", type=str, default="data/processed",
                        help="输出目录")
    parser.add_argument("--cache_dir", type=str, default="data/cache",
                        help="缓存目录")
    parser.add_argument("--val_ratio", type=float, default=0.05,
                        help="验证集比例")
    parser.add_argument("--test_ratio", type=float, default=0.05,
                        help="测试集比例")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="最大样本数 (用于测试)")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("下载MedTrinity-25M数据集")
    print("=" * 60)
    print(f"数据集: {args.dataset}/{args.subset}")
    print(f"输出目录: {args.output_dir}")
    
    # 加载数据集
    print("\n正在下载/加载数据集...")
    try:
        ds = load_dataset(
            args.dataset,
            args.subset,
            cache_dir=args.cache_dir,
            trust_remote_code=True
        )
    except Exception as e:
        print(f"加载数据集失败: {e}")
        print("\n尝试方法:")
        print("1. 确保可以访问 https://huggingface.co")
        print("2. 登录HuggingFace: huggingface-cli login")
        print("3. 申请数据集访问权限: https://huggingface.co/datasets/UCSC-VLAA/MedTrinity-25M")
        raise
    
    print(f"数据集加载完成!")
    print(f"可用splits: {list(ds.keys())}")
    
    # 获取训练集
    if 'train' in ds:
        train_data = ds['train']
    else:
        train_data = ds[list(ds.keys())[0]]
    
    total_samples = len(train_data)
    print(f"总样本数: {total_samples}")
    
    # 限制样本数 (用于测试)
    if args.max_samples and args.max_samples < total_samples:
        print(f"限制样本数为: {args.max_samples}")
        train_data = train_data.select(range(args.max_samples))
        total_samples = args.max_samples
    
    # 划分训练/验证/测试集
    val_size = int(total_samples * args.val_ratio)
    test_size = int(total_samples * args.test_ratio)
    train_size = total_samples - val_size - test_size
    
    print(f"\n数据集划分:")
    print(f"  训练集: {train_size}")
    print(f"  验证集: {val_size}")
    print(f"  测试集: {test_size}")
    
    # 随机打乱并划分
    train_data = train_data.shuffle(seed=42)
    
    train_split = train_data.select(range(train_size))
    val_split = train_data.select(range(train_size, train_size + val_size))
    test_split = train_data.select(range(train_size + val_size, total_samples))
    
    # 处理并保存
    save_images_and_json(train_split, args.output_dir, "train")
    if val_size > 0:
        save_images_and_json(val_split, args.output_dir, "val")
    if test_size > 0:
        save_images_and_json(test_split, args.output_dir, "test")
    
    # 保存数据集信息
    info = {
        "dataset": args.dataset,
        "subset": args.subset,
        "total_samples": total_samples,
        "splits": {
            "train": train_size,
            "val": val_size,
            "test": test_size
        }
    }
    
    info_path = Path(args.output_dir) / "dataset_info.json"
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2)
    
    print("\n" + "=" * 60)
    print("数据预处理完成!")
    print("=" * 60)
    print(f"数据信息已保存: {info_path}")


if __name__ == "__main__":
    main()
