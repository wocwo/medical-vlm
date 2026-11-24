#!/usr/bin/env python3
"""
下载VLM基础模型
支持: Qwen2.5-VL, Qwen2-VL, InternVL2 等系列
"""
import os
import argparse
from pathlib import Path
import subprocess


MODEL_OPTIONS = {
    # Qwen2.5-VL 系列 (推荐 - 最新最强)
    "qwen2.5-vl-3b": {
        "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "source": "huggingface",
        "description": "Qwen2.5-VL 3B - 小而强，适合快速实验",
        "min_gpu_memory": "8GB",
    },
    "qwen2.5-vl-7b": {
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "source": "huggingface",
        "description": "Qwen2.5-VL 7B - 推荐，性能与效率平衡",
        "min_gpu_memory": "16GB (LoRA) / 24GB (全量)",
    },
    "qwen2.5-vl-72b": {
        "model_id": "Qwen/Qwen2.5-VL-72B-Instruct",
        "source": "huggingface",
        "description": "Qwen2.5-VL 72B - 顶级性能，需要大显存或多卡",
        "min_gpu_memory": "80GB+",
    },
    # Qwen2-VL 系列 (原项目使用的系列)
    "qwen2-vl-2b": {
        "model_id": "Qwen/Qwen2-VL-2B-Instruct",
        "source": "modelscope",
        "description": "Qwen2-VL 2B - 原项目使用的模型",
        "min_gpu_memory": "6GB",
    },
    "qwen2-vl-7b": {
        "model_id": "Qwen/Qwen2-VL-7B-Instruct",
        "source": "modelscope",
        "description": "Qwen2-VL 7B - 原项目的升级版",
        "min_gpu_memory": "16GB (LoRA) / 24GB (全量)",
    },
    # InternVL2 系列
    "internvl2-4b": {
        "model_id": "OpenGVLab/InternVL2-4B",
        "source": "huggingface",
        "description": "InternVL2 4B - 优秀的中文多模态模型",
        "min_gpu_memory": "10GB",
    },
    "internvl2-8b": {
        "model_id": "OpenGVLab/InternVL2-8B",
        "source": "huggingface",
        "description": "InternVL2 8B - 推荐，多模态能力强",
        "min_gpu_memory": "16GB (LoRA) / 24GB (全量)",
    },
    "internvl2-26b": {
        "model_id": "OpenGVLab/InternVL2-26B",
        "source": "huggingface",
        "description": "InternVL2 26B - 更强性能",
        "min_gpu_memory": "48GB+",
    },
}


def download_from_hf(model_id: str, output_dir: str, use_git: bool = False):
    """从HuggingFace下载模型"""
    print(f"从HuggingFace下载: {model_id}")
    
    if use_git:
        # 使用git-lfs下载
        subprocess.run(["git", "lfs", "install"], check=True)
        repo_name = model_id.split("/")[-1]
        target_dir = Path(output_dir) / repo_name
        
        if target_dir.exists():
            print(f"模型目录已存在: {target_dir}")
            return str(target_dir)
        
        cmd = [
            "git", "clone",
            f"https://huggingface.co/{model_id}",
            str(target_dir)
        ]
        subprocess.run(cmd, check=True)
        return str(target_dir)
    else:
        # 使用huggingface-cli
        from huggingface_hub import snapshot_download
        
        target_dir = Path(output_dir) / model_id.replace("/", "--")
        target_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"下载到: {target_dir}")
        local_path = snapshot_download(
            repo_id=model_id,
            local_dir=str(target_dir),
            local_dir_use_symlinks=False,
            resume_download=True,
        )
        return local_path


def download_from_ms(model_id: str, output_dir: str):
    """从ModelScope下载模型 (国内镜像)"""
    print(f"从ModelScope下载: {model_id}")
    
    try:
        from modelscope import snapshot_download
    except ImportError:
        print("请先安装ModelScope: pip install modelscope")
        raise
    
    repo_name = model_id.replace("/", "_")
    target_dir = Path(output_dir) / repo_name
    
    print(f"下载到: {target_dir}")
    local_path = snapshot_download(
        model_id,
        cache_dir=str(target_dir),
    )
    return local_path


def main():
    parser = argparse.ArgumentParser(description="下载VLM基础模型")
    parser.add_argument("--model", type=str, default="qwen2.5-vl-7b",
                        choices=list(MODEL_OPTIONS.keys()),
                        help="模型名称")
    parser.add_argument("--output_dir", type=str, default="models/pretrained",
                        help="模型保存目录")
    parser.add_argument("--source", type=str, default="auto",
                        choices=["auto", "huggingface", "modelscope"],
                        help="下载源")
    parser.add_argument("--use_git", action="store_true",
                        help="使用git-lfs下载而不是huggingface-cli")
    parser.add_argument("--list", action="store_true",
                        help="列出所有可用模型")
    
    args = parser.parse_args()
    
    # 列出可用模型
    if args.list:
        print("\n可用模型列表:")
        print("=" * 80)
        for key, info in MODEL_OPTIONS.items():
            print(f"\n  {key}")
            print(f"    描述: {info['description']}")
            print(f"    ID: {info['model_id']}")
            print(f"    最小显存: {info['min_gpu_memory']}")
        print("\n" + "=" * 80)
        print("\n推荐选择:")
        print("  - 快速实验: qwen2.5-vl-3b")
        print("  - 平衡选择: qwen2.5-vl-7b (推荐)")
        print("  - 最强性能: qwen2.5-vl-72b (需大显存)")
        return
    
    # 获取模型信息
    model_info = MODEL_OPTIONS[args.model]
    print("=" * 60)
    print("下载VLM基础模型")
    print("=" * 60)
    print(f"模型: {args.model}")
    print(f"描述: {model_info['description']}")
    print(f"模型ID: {model_info['model_id']}")
    print(f"建议显存: {model_info['min_gpu_memory']}")
    
    # 确定下载源
    source = args.source
    if source == "auto":
        source = model_info['source']
    
    print(f"\n开始下载...")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    try:
        if source == "huggingface":
            local_path = download_from_hf(
                model_info['model_id'],
                args.output_dir,
                args.use_git
            )
        else:
            local_path = download_from_ms(
                model_info['model_id'],
                args.output_dir
            )
        
        print("\n" + "=" * 60)
        print("模型下载完成!")
        print("=" * 60)
        print(f"本地路径: {local_path}")
        print(f"\n训练时请使用此路径作为 model_name_or_path")
        
    except Exception as e:
        print(f"\n下载失败: {e}")
        print("\n尝试解决方案:")
        print("1. 检查网络连接")
        print("2. 如使用HuggingFace，确保可以访问 huggingface.co")
        print("3. 如使用ModelScope，运行: pip install modelscope")
        print("4. 使用--source切换下载源")
        raise


if __name__ == "__main__":
    main()
