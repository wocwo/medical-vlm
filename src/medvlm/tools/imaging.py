"""影像测量与质量评估：给 Verifier 提供“可核对的事实”。

注意：这里的 HU 是从 **窗宽窗位后的 8-bit 图** 反算的近似值（0–80 HU 脑窗），
真实 DICOM 路径应使用原始像素值。容差因此设得较宽（±6 HU），并在报告里标注“近似”。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

WINDOW_LOW = 0.0
WINDOW_WIDTH = 80.0
HIGH_DENSITY_HU = 60.0
# 质量判定阈值：在 40 例合成集上标定，真实数据上线前需重新校准
BLANK_STD = 0.02
LOW_CONTRAST_STD = 0.30
LOW_CONTRAST_EDGE = 0.08
NOISE_EDGE = 0.60
ARTIFACT_EDGE = 0.20


@dataclass(frozen=True)
class RoiStat:
    roi_id: str
    mean_hu: float
    p95_hu: float
    max_hu: float
    high_area_mm2: float

    def to_dict(self) -> dict:
        return {
            "roi": self.roi_id,
            "mean_hu": round(self.mean_hu, 1),
            "p95_hu": round(self.p95_hu, 1),
            "max_hu": round(self.max_hu, 1),
            "high_area_mm2": round(self.high_area_mm2, 1),
        }


@dataclass(frozen=True)
class QualityAssessment:
    ok: bool
    action: str  # ok | refuse_non_medical | refuse_quality
    reasons: list[str]
    metrics: dict


def to_hu(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    return gray * WINDOW_WIDTH + WINDOW_LOW


def measure_grid(image: Image.Image, grid: int = 3, mask_ratio: float = 0.38) -> list[RoiStat]:
    """中心圆形 ROI 内的 3×3 网格统计。

    为什么要圆形 mask：颅骨/体表在 CT 上也是高密度，直接做全图网格会把
    “颅骨环”当成病灶。这里只统计中心区域（默认半径 = 0.38 × 短边），
    对头颅 CT 足够覆盖基底节/丘脑等常见部位；胸腹部需要另调 mask_ratio。
    """

    hu = to_hu(image)
    height, width = hu.shape
    yy, xx = np.mgrid[0:height, 0:width]
    center_y, center_x = (height - 1) / 2.0, (width - 1) / 2.0
    radius = mask_ratio * min(height, width)
    mask = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius**2

    stats: list[RoiStat] = []
    for row in range(grid):
        for col in range(grid):
            block = hu[
                row * height // grid : (row + 1) * height // grid,
                col * width // grid : (col + 1) * width // grid,
            ]
            block_mask = mask[
                row * height // grid : (row + 1) * height // grid,
                col * width // grid : (col + 1) * width // grid,
            ]
            values = block[block_mask]
            if values.size == 0:
                values = np.zeros(1, dtype=np.float32)
            high = values > HIGH_DENSITY_HU
            stats.append(
                RoiStat(
                    roi_id=f"r{row + 1}c{col + 1}",
                    mean_hu=float(values.mean()),
                    p95_hu=float(np.percentile(values, 95)),
                    max_hu=float(values.max()),
                    high_area_mm2=float(high.sum()),
                )
            )
    return stats


def assess_quality(image: Image.Image) -> QualityAssessment:
    """用亮度/对比度/边缘密度做粗略质量判定。

    这是**启发式**，不是医疗器械级质控；阈值在合成集上标定，真实数据需重新调。
    """

    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    std = float(gray.std())
    p99 = float(np.percentile(gray, 99))
    edge = float(
        (
            (np.abs(np.diff(gray, axis=1)) > 0.1).mean()
            + (np.abs(np.diff(gray, axis=0)) > 0.1).mean()
        )
        / 2
    )
    metrics = {"std": round(std, 3), "p99": round(p99, 3), "edge": round(edge, 3)}

    if std < BLANK_STD or p99 < 0.05:
        return QualityAssessment(False, "refuse_non_medical", ["图像为空或几乎无信号"], metrics)
    if edge > NOISE_EDGE:
        return QualityAssessment(False, "refuse_non_medical", ["图像结构不符合医学影像（噪声样）"], metrics)
    if edge > ARTIFACT_EDGE:
        return QualityAssessment(False, "refuse_quality", ["严重伪影或噪声，不能可靠判断"], metrics)
    if std < LOW_CONTRAST_STD and edge < LOW_CONTRAST_EDGE:
        return QualityAssessment(False, "refuse_quality", ["对比度过低，不能可靠排除病变"], metrics)
    return QualityAssessment(True, "ok", [], metrics)


def grounded_findings(facts: list[RoiStat]) -> dict:
    """把 ROI 事实汇总成“是否有高密度”的布尔判断，供 Verifier 使用。"""

    return {
        "high_density": any(
            fact.p95_hu >= 55.0 or fact.high_area_mm2 >= 20.0 for fact in facts
        ),
        "max_hu": max((fact.max_hu for fact in facts), default=0.0),
    }
