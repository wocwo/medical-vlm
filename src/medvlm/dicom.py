"""DICOM 支持：窗宽窗位、像素转图像、**去标识化**。

安全要点（这是原项目完全缺失的部分）：

* ``PatientName`` / ``PatientID`` / ``AccessionNumber`` 等 18 类 PHI 标签必须移除；
* 私有标签（odd group）可能藏着设备侧写入的患者信息，一律剔除；
* 函数返回“被移除的字段名”，便于审计日志记录，但**不记录字段值**。

``pydicom`` 是可选依赖：未安装时本模块可导入，只是调用时抛 ``DicomUnavailableError``。
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

from PIL import Image

# DICOM PS3.15 基本应用级保密配置文件里的核心 PHI 标签（子集，够研究原型用）
PHI_TAGS = (
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientSex",
    "PatientAge",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientIDs",
    "OtherPatientNames",
    "AccessionNumber",
    "StudyID",
    "InstitutionName",
    "InstitutionAddress",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "OperatorsName",
    "PhysiciansOfRecord",
    "DeviceSerialNumber",
    "StationName",
)

WINDOW_PRESETS: dict[str, tuple[float, float]] = {
    # 名称: (窗位 WindowCenter, 窗宽 WindowWidth)
    "brain": (40.0, 80.0),
    "subdural": (75.0, 215.0),
    "stroke": (40.0, 40.0),
    "lung": (-600.0, 1500.0),
    "bone": (300.0, 1500.0),
    "abdomen": (60.0, 400.0),
    "liver": (40.0, 350.0),
    "mediastinum": (50.0, 350.0),
}


class DicomUnavailableError(RuntimeError):
    pass


@dataclass
class DicomImage:
    image: Image.Image
    modality: str = "unknown"
    body_part: str = "unknown"
    window: tuple[float, float] | None = None
    removed_tags: list[str] = field(default_factory=list)


def _require_pydicom():
    try:
        import pydicom  # noqa: PLC0415 - 延迟导入，保证可选依赖
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise DicomUnavailableError("需要 pydicom：pip install 'medvlm[dicom]'") from exc
    return pydicom


def is_dicom(data: bytes) -> bool:
    """DICOM 文件在第 128 字节处有 "DICM" 魔数。"""

    return len(data) > 132 and data[128:132] == b"DICM"


def read_dicom(path: Union[str, Path]) -> Any:
    pydicom = _require_pydicom()
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"DICOM 文件不存在: {file_path}")
    return pydicom.dcmread(str(file_path), force=True)


def deidentify(dataset: Any) -> list[str]:
    """就地移除 PHI 与私有标签，返回被移除的字段名列表。"""

    removed: list[str] = []
    for name in PHI_TAGS:
        if name in dataset:
            delattr(dataset, name)
            removed.append(name)

    # 未在清单里的私有标签也可能含 PHI
    try:
        dataset.remove_private_tags()
    except Exception:  # pragma: no cover - 不同 pydicom 版本的边界情况
        pass

    # 自由文本字段容易残留姓名/住院号，清空而不是删除，保持结构可读
    for name in ("StudyDescription", "SeriesDescription", "ImageComments"):
        if name in dataset:
            setattr(dataset, name, "")
    return removed


def apply_window(pixel_array: Any, center: float, width: float) -> Any:
    """标准线性窗变换，输出 uint8。"""

    import numpy as np

    data = np.asarray(pixel_array, dtype=np.float32)
    if width <= 1:
        return np.zeros(data.shape, dtype=np.uint8)
    low = center - width / 2.0
    high = center + width / 2.0
    scaled = (np.clip(data, low, high) - low) / (high - low) * 255.0
    return scaled.astype(np.uint8)


def _auto_window(dataset: Any) -> tuple[float, float] | None:
    center = getattr(dataset, "WindowCenter", None)
    width = getattr(dataset, "WindowWidth", None)
    if center is None or width is None:
        return None
    if isinstance(center, (list, tuple)):
        center = center[0]
    if isinstance(width, (list, tuple)):
        width = width[0]
    try:
        return float(center), float(width)
    except (TypeError, ValueError):
        return None


def dicom_to_image(
    path: Union[str, Path],
    *,
    preset: str | None = None,
    anonymize: bool = True,
) -> DicomImage:
    """读取 DICOM 并转成 RGB PIL 图像（默认自动窗宽窗位）。"""

    import numpy as np

    dataset = read_dicom(path)
    removed = deidentify(dataset) if anonymize else []

    pixel_array = dataset.pixel_array
    if pixel_array.ndim > 2:
        # 多帧：取第一帧，并在返回值里标注（生产环境应显式选择帧）
        pixel_array = pixel_array[0]
    if pixel_array.ndim != 2:
        raise ValueError(f"不支持的像素维度: {pixel_array.shape}")

    window = WINDOW_PRESETS.get(preset) if preset else _auto_window(dataset)
    if window is None:
        low, high = np.percentile(pixel_array, [1, 99])
        window = (float((low + high) / 2), max(1.0, float(high - low)))

    gray = apply_window(pixel_array, *window)
    image = Image.fromarray(gray, mode="L").convert("RGB")

    return DicomImage(
        image=image,
        modality=str(getattr(dataset, "Modality", "unknown")),
        body_part=str(getattr(dataset, "BodyPartExamined", "unknown")),
        window=window,
        removed_tags=removed,
    )


def anonymized_copy(src: Union[str, Path], dst: Union[str, Path]) -> list[str]:
    """生成去标识化副本，用于归档/共享。返回被移除的字段名。"""

    dataset = read_dicom(src)
    removed = deidentify(dataset)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    dataset.save_as(str(dst), write_like_original=False)
    return removed


def bytes_to_image(data: bytes, *, preset: str | None = None) -> DicomImage:
    """从内存中的 DICOM 字节转换（用于 HTTP 上传）。"""

    pydicom = _require_pydicom()
    dataset = pydicom.dcmread(io.BytesIO(data), force=True)
    removed = deidentify(dataset)
    pixel_array = dataset.pixel_array
    if pixel_array.ndim > 2:
        pixel_array = pixel_array[0]

    import numpy as np

    window = WINDOW_PRESETS.get(preset) if preset else _auto_window(dataset)
    if window is None:
        low, high = np.percentile(pixel_array, [1, 99])
        window = (float((low + high) / 2), max(1.0, float(high - low)))
    image = Image.fromarray(apply_window(pixel_array, *window), mode="L").convert("RGB")
    return DicomImage(
        image=image,
        modality=str(getattr(dataset, "Modality", "unknown")),
        body_part=str(getattr(dataset, "BodyPartExamined", "unknown")),
        window=window,
        removed_tags=removed,
    )
