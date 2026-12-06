"""影像测量与质量评估：给 Verifier 提供“可核对的事实”。

注意：这里的 HU 是从 **窗宽窗位后的 8-bit 图** 反算的近似值（0–80 HU 脑窗），
真实 DICOM 路径应使用原始像素值。容差因此设得较宽（±6 HU），并在报告里标注“近似”。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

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
# 同心圆环伪影：只看中心 35%（避开颅骨/FOV 边缘），径向均值去趋势后的残差
RING_PROFILE_FRAC = 0.35
RING_RES_STD = 0.05
RING_PROFILE_STD = 0.20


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


def _radial_ring_metrics(gray: np.ndarray) -> tuple[float, float]:
    """检测同心圆环：中心区域的径向均值应平滑；周期性环纹会留下大残差。

    只取中心 35%，避开颅骨与视野边界，否则正常 CT 的骨环也会被当成伪影。
    """

    h, w = gray.shape
    radius = int(RING_PROFILE_FRAC * min(h, w))
    if radius < 8:
        return 0.0, 0.0

    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    distances = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    buckets = np.clip(distances.astype(np.int32), 0, radius)
    sums = np.bincount(buckets.ravel(), weights=gray.ravel(), minlength=radius + 1)
    counts = np.bincount(buckets.ravel(), minlength=radius + 1)
    profile = sums[2 : radius + 1] / np.maximum(counts[2 : radius + 1], 1)
    if profile.size < 10:
        return 0.0, float(profile.std())

    window = 7
    smooth = np.convolve(profile, np.ones(window) / window, mode="same")
    residual = (profile - smooth)[window // 2 : -(window // 2)]
    return float(residual.std()), float(profile.std())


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
    ring_res, ring_profile = _radial_ring_metrics(gray)
    metrics = {
        "std": round(std, 3),
        "p99": round(p99, 3),
        "edge": round(edge, 3),
        "ring_res": round(ring_res, 4),
        "ring_profile": round(ring_profile, 4),
    }

    if std < BLANK_STD or p99 < 0.05:
        return QualityAssessment(False, "refuse_non_medical", ["图像为空或几乎无信号"], metrics)
    if ring_res > RING_RES_STD and ring_profile > RING_PROFILE_STD:
        return QualityAssessment(
            False, "refuse_quality", ["同心圆环状伪影（周期样径向结构），不能可靠判断"], metrics
        )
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


# ---------------------------------------------------------------------------
# 专用影像工具层
#
# 这些工具只做确定性的像素测量，不输出诊断。每个结果都带 ``name`` 和
# ``source="imaging.<tool>"``，方便上层 Fact/Verifier 追溯。
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImagingToolResult:
    name: str
    ok: bool
    data: dict[str, Any]
    error: str = ""

    def as_dict(self) -> dict[str, Any]:
        result = {"name": self.name, "ok": self.ok, "source": f"imaging.{self.name}"}
        result.update(self.data)
        if self.error:
            result["error"] = self.error
        return result


def _component_boxes(mask: np.ndarray, min_area: int) -> list[dict[str, Any]]:
    """4-connected components，返回 bbox/area；不引入 scipy。"""

    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    boxes: list[dict[str, Any]] = []
    for y in range(height):
        for x in range(width):
            if not mask[y, x] or seen[y, x]:
                continue
            queue = deque([(y, x)])
            seen[y, x] = True
            ys: list[int] = []
            xs: list[int] = []
            while queue:
                cy, cx = queue.popleft()
                ys.append(cy)
                xs.append(cx)
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        queue.append((ny, nx))
            area = len(ys)
            if area < min_area:
                continue
            boxes.append(
                {
                    "area_px": area,
                    "bbox": [min(xs), min(ys), max(xs), max(ys)],
                    "center": [round(sum(xs) / area, 1), round(sum(ys) / area, 1)],
                }
            )
    boxes.sort(key=lambda item: item["area_px"], reverse=True)
    return boxes


class ImagingToolkit:
    """只读影像工具集合；输入 ``PIL.Image``，输出可写入 Fact 的字典。"""

    TOOL_NAMES = ("quality", "measure_grid", "nodule_candidates", "hu_convert")

    def quality(self, image: Image.Image) -> ImagingToolResult:
        assessment = assess_quality(image)
        return ImagingToolResult(
            "quality",
            True,
            {
                "action": assessment.action,
                "ok": assessment.ok,
                "reasons": list(assessment.reasons),
                "metrics": dict(assessment.metrics),
            },
        )

    def measure_grid(
        self, image: Image.Image, grid: int = 3, mask_ratio: float = 0.38
    ) -> ImagingToolResult:
        grid = max(1, min(int(grid), 6))
        mask_ratio = max(0.1, min(float(mask_ratio), 0.9))
        facts = measure_grid(image, grid=grid, mask_ratio=mask_ratio)
        return ImagingToolResult(
            "measure_grid",
            True,
            {
                "grid": grid,
                "mask_ratio": mask_ratio,
                "rois": [fact.to_dict() for fact in facts],
                "grounded": grounded_findings(facts),
            },
        )

    def nodule_candidates(
        self,
        image: Image.Image,
        *,
        threshold_hu: float = HIGH_DENSITY_HU,
        min_area: int = 8,
        max_candidates: int = 8,
    ) -> ImagingToolResult:
        hu = to_hu(image)
        mask = hu >= float(threshold_hu)
        boxes = _component_boxes(mask, max(1, int(min_area)))[: max(1, int(max_candidates))]
        return ImagingToolResult(
            "nodule_candidates",
            True,
            {
                "threshold_hu": float(threshold_hu),
                "count": len(boxes),
                "candidates": boxes,
                "note": "候选高密度区域，需结合形态/边缘/临床，不是结节诊断。",
            },
        )

    def hu_convert(self, image: Image.Image, *, pixel: int | None = None) -> ImagingToolResult:
        hu = to_hu(image)
        if pixel is not None:
            value = float(hu.reshape(-1)[max(0, min(int(pixel), hu.size - 1))])
            return ImagingToolResult(
                "hu_convert",
                True,
                {"pixel": int(pixel), "hu": round(value, 1), "note": "8-bit 反算近似值。"},
            )
        return ImagingToolResult(
            "hu_convert",
            True,
            {
                "min_hu": round(float(hu.min()), 1),
                "max_hu": round(float(hu.max()), 1),
                "mean_hu": round(float(hu.mean()), 1),
                "note": "8-bit 反算近似值，真实 DICOM 需用原始像素。",
            },
        )

    def run(self, name: str, image: Image.Image, **kwargs: Any) -> ImagingToolResult:
        handlers: dict[str, Callable[..., ImagingToolResult]] = {
            "quality": self.quality,
            "measure_grid": self.measure_grid,
            "nodule_candidates": self.nodule_candidates,
            "hu_convert": self.hu_convert,
        }
        handler = handlers.get(name)
        if handler is None:
            return ImagingToolResult(name, False, {}, f"unknown imaging tool: {name}")
        try:
            return handler(image, **kwargs)
        except Exception as exc:  # pragma: no cover - defensive boundary
            return ImagingToolResult(name, False, {}, f"{type(exc).__name__}: {exc}")


TOOL_SPECS = {
    "quality": "图像质量/伪影/空图检查；返回 ok、action、指标。",
    "measure_grid": "中心 ROI 的 3×3（可调）HU 统计：mean/p95/max、高密度面积。",
    "nodule_candidates": "阈值高密度连通域候选；返回 bbox/area/center，不是诊断。",
    "hu_convert": "8-bit 灰度到近似 HU；真实 DICOM 需用原始像素。",
}

__all__ = [
    "ARTIFACT_EDGE",
    "BLANK_STD",
    "HIGH_DENSITY_HU",
    "ImagingToolResult",
    "ImagingToolkit",
    "LOW_CONTRAST_EDGE",
    "LOW_CONTRAST_STD",
    "NOISE_EDGE",
    "QualityAssessment",
    "RoiStat",
    "TOOL_SPECS",
    "assess_quality",
    "grounded_findings",
    "measure_grid",
    "to_hu",
]
