"""
DICOM医学图像处理工具
支持DICOM文件的读取、预处理和转换
"""
import numpy as np
from pathlib import Path
from typing import Union, Tuple, Optional
from PIL import Image
import logging

logger = logging.getLogger(__name__)

# 尝试导入pydicom
try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False
    logger.warning("pydicom not installed. DICOM support disabled.")


def read_dicom(
    dicom_path: Union[str, Path],
    apply_window: bool = True,
    voi_lut: bool = True,
) -> Tuple[np.ndarray, dict]:
    """
    读取DICOM文件
    
    Args:
        dicom_path: DICOM文件路径
        apply_window: 是否应用窗宽窗位
        voi_lut: 是否应用VOI LUT
        
    Returns:
        (pixel_array, metadata)
    """
    if not PYDICOM_AVAILABLE:
        raise ImportError("pydicom is required for DICOM support. Install with: pip install pydicom")
    
    dicom_path = Path(dicom_path)
    if not dicom_path.exists():
        raise FileNotFoundError(f"DICOM file not found: {dicom_path}")
    
    # 读取DICOM文件
    ds = pydicom.dcmread(dicom_path)
    
    # 提取元数据
    metadata = {
        "patient_name": str(ds.get("PatientName", "Unknown")),
        "patient_id": str(ds.get("PatientID", "Unknown")),
        "study_date": str(ds.get("StudyDate", "Unknown")),
        "modality": str(ds.get("Modality", "Unknown")),
        "body_part": str(ds.get("BodyPartExamined", "Unknown")),
        "institution": str(ds.get("InstitutionName", "Unknown")),
        "manufacturer": str(ds.get("Manufacturer", "Unknown")),
    }
    
    # 获取像素数据
    pixel_array = ds.pixel_array
    
    # 应用VOI LUT
    if voi_lut and "WindowCenter" in ds and "WindowWidth" in ds:
        pixel_array = apply_voi_lut(pixel_array, ds)
    
    # 应用窗宽窗位
    if apply_window and "WindowCenter" in ds and "WindowWidth" in ds:
        window_center = ds.WindowCenter
        window_width = ds.WindowWidth
        
        # 处理多值情况
        if isinstance(window_center, pydicom.multival.MultiValue):
            window_center = window_center[0]
        if isinstance(window_width, pydicom.multival.MultiValue):
            window_width = window_width[0]
        
        pixel_array = apply_windowing(pixel_array, window_center, window_width)
    
    return pixel_array, metadata


def apply_windowing(
    pixel_array: np.ndarray,
    window_center: float,
    window_width: float,
) -> np.ndarray:
    """
    应用DICOM窗宽窗位
    
    Args:
        pixel_array: 原始像素数组
        window_center: 窗位
        window_width: 窗宽
        
    Returns:
        调整后的像素数组 (0-255)
    """
    min_val = window_center - window_width / 2
    max_val = window_center + window_width / 2
    
    # 裁剪并归一化
    pixel_array = np.clip(pixel_array, min_val, max_val)
    pixel_array = (pixel_array - min_val) / (max_val - min_val) * 255.0
    
    return pixel_array.astype(np.uint8)


def dicom_to_pil(
    dicom_path: Union[str, Path],
    target_size: Optional[Tuple[int, int]] = None,
    **kwargs
) -> Image.Image:
    """
    将DICOM转换为PIL Image
    
    Args:
        dicom_path: DICOM文件路径
        target_size: 目标尺寸 (width, height)
        **kwargs: 传递给read_dicom的参数
        
    Returns:
        PIL Image对象
    """
    pixel_array, metadata = read_dicom(dicom_path, **kwargs)
    
    # 处理不同维度
    if pixel_array.ndim == 2:
        # 单帧灰度图
        image = Image.fromarray(pixel_array, mode='L')
    elif pixel_array.ndim == 3:
        if pixel_array.shape[2] == 3:
            # RGB图像
            image = Image.fromarray(pixel_array, mode='RGB')
        else:
            # 多帧图像，取第一帧
            image = Image.fromarray(pixel_array[0], mode='L')
    else:
        raise ValueError(f"Unsupported pixel array shape: {pixel_array.shape}")
    
    # 转换为RGB
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # 调整尺寸
    if target_size:
        image = image.resize(target_size, Image.Resampling.LANCZOS)
    
    return image


def normalize_dicom(
    pixel_array: np.ndarray,
    method: str = "minmax"
) -> np.ndarray:
    """
    归一化DICOM像素值
    
    Args:
        pixel_array: 原始像素数组
        method: 归一化方法 (minmax, zscore, percentile)
        
    Returns:
        归一化后的数组 (0-1)
    """
    if method == "minmax":
        min_val = pixel_array.min()
        max_val = pixel_array.max()
        if max_val > min_val:
            return (pixel_array - min_val) / (max_val - min_val)
        return pixel_array.astype(np.float32)
    
    elif method == "zscore":
        mean = pixel_array.mean()
        std = pixel_array.std()
        if std > 0:
            normalized = (pixel_array - mean) / std
            # 缩放到0-1范围
            return (normalized - normalized.min()) / (normalized.max() - normalized.min())
        return pixel_array.astype(np.float32)
    
    elif method == "percentile":
        p2 = np.percentile(pixel_array, 2)
        p98 = np.percentile(pixel_array, 98)
        pixel_array = np.clip(pixel_array, p2, p98)
        return (pixel_array - p2) / (p98 - p2)
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def batch_convert_dicom(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    format: str = "png",
    **kwargs
):
    """
    批量转换DICOM文件为普通图像格式
    
    Args:
        input_dir: 输入DICOM目录
        output_dir: 输出目录
        format: 输出格式 (png, jpg)
        **kwargs: 传递给dicom_to_pil的参数
    """
    if not PYDICOM_AVAILABLE:
        raise ImportError("pydicom is required")
    
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    dicom_files = list(input_dir.glob("**/*.dcm"))
    if not dicom_files:
        # 尝试无扩展名文件
        dicom_files = [f for f in input_dir.glob("**/*") if f.is_file()]
    
    print(f"Found {len(dicom_files)} DICOM files")
    
    for dicom_path in dicom_files:
        try:
            image = dicom_to_pil(dicom_path, **kwargs)
            output_path = output_dir / f"{dicom_path.stem}.{format}"
            image.save(output_path)
            print(f"Converted: {dicom_path.name} -> {output_path.name}")
        except Exception as e:
            print(f"Failed to convert {dicom_path}: {e}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="DICOM utilities")
    parser.add_argument("command", choices=["convert", "info"], help="Command to run")
    parser.add_argument("--input", "-i", required=True, help="Input DICOM file or directory")
    parser.add_argument("--output", "-o", help="Output directory (for convert)")
    parser.add_argument("--format", default="png", choices=["png", "jpg"])
    
    args = parser.parse_args()
    
    if args.command == "convert":
        if not args.output:
            parser.error("--output is required for convert command")
        batch_convert_dicom(args.input, args.output, args.format)
    
    elif args.command == "info":
        pixel_array, metadata = read_dicom(args.input)
        print("DICOM Metadata:")
        for key, value in metadata.items():
            print(f"  {key}: {value}")
        print(f"Pixel array shape: {pixel_array.shape}")
        print(f"Pixel value range: [{pixel_array.min()}, {pixel_array.max()}]")
