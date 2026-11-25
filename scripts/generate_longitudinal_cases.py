#!/usr/bin/env python3
"""生成 M2 纵向病例：同一患者两次头颅 CT + manifest。

不是“真实数据模拟器”，而是**可计算的回归集**：
* 同一个病灶位置，prior/current 半径不同 → 对比方向已知；
* 10 例进展、4 例好转、4 例稳定、2 例吸收；
* 固定种子，重复生成结果一致。

用法::

    python scripts/generate_longitudinal_cases.py --out data/eval/longitudinal
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

CANVAS = 256
SPACING_MM = 1.0
WINDOW_CENTER = 40.0
WINDOW_WIDTH = 80.0


def _window(hu: np.ndarray) -> np.ndarray:
    low = WINDOW_CENTER - WINDOW_WIDTH / 2
    high = WINDOW_CENTER + WINDOW_WIDTH / 2
    scaled = (np.clip(hu, low, high) - low) / (high - low) * 255.0
    return scaled.astype(np.uint8)


def _base(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:CANVAS, 0:CANVAS]
    hu = np.full((CANVAS, CANVAS), -1000.0, dtype=np.float32)
    distance = np.sqrt((xx - 128) ** 2 + (yy - 128) ** 2)
    head = distance <= 112
    brain = distance <= 101
    hu[head] = 900 + rng.normal(0, 25, head.sum())
    hu[brain] = 35 + rng.normal(0, 3, brain.sum())
    for side in (-1, 1):
        ventricle = ((xx - (128 + side * 14)) / 12) ** 2 + ((yy - 126) / 20) ** 2 <= 1
        hu[ventricle] = 12 + rng.normal(0, 2, ventricle.sum())
    hu[(np.abs(xx - 128) <= 1) & brain] = 55
    return hu, brain


def _lesion(
    hu: np.ndarray,
    brain: np.ndarray,
    rng: np.random.Generator,
    *,
    center_x: int,
    center_y: int,
    radius: int,
    mean_hu: float = 70.0,
) -> None:
    yy, xx = np.mgrid[0:CANVAS, 0:CANVAS]
    lesion = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius**2
    hu[lesion] = mean_hu + rng.normal(0, 4, lesion.sum())
    edema = (
        (xx - center_x) ** 2 + (yy - center_y) ** 2 <= (radius + 7) ** 2
    ) & ~lesion & brain
    hu[edema] = 24 + rng.normal(0, 2, edema.sum())


def _save(hu: np.ndarray, path: Path) -> None:
    Image.fromarray(_window(hu), mode="L").save(path)


def build(out: Path) -> None:
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    cases: list[dict] = []

    # (case_id, prior_radius, current_radius, expected)
    plans = []
    for i in range(10):
        plans.append((f"long-progress-{i + 1:02d}", 7 + i % 3, 12 + i % 4, "larger"))
    for i in range(4):
        plans.append((f"long-improve-{i + 1:02d}", 13 + i % 3, 7 + i % 2, "smaller"))
    for i in range(4):
        plans.append((f"long-stable-{i + 1:02d}", 9 + i % 3, 9 + i % 3, "stable"))
    for i in range(2):
        plans.append((f"long-resolved-{i + 1:02d}", 10 + i, 0, "resolved"))

    for idx, (case_id, prior_r, current_r, expected) in enumerate(plans, start=1):
        patient_id = f"patient-{idx:02d}"
        center_x = 105 if idx % 2 else 151
        center_y = 122 + (idx % 3) * 4
        patient_rng = np.random.default_rng(1000 + idx)

        prior_hu, brain = _base(patient_rng)
        _lesion(
            prior_hu,
            brain,
            patient_rng,
            center_x=center_x,
            center_y=center_y,
            radius=prior_r,
        )
        current_hu, _ = _base(patient_rng)
        if current_r > 0:
            _lesion(
                current_hu,
                brain,
                patient_rng,
                center_x=center_x,
                center_y=center_y,
                radius=current_r,
            )

        prior_name = f"{patient_id}-prior.png"
        current_name = f"{patient_id}-current.png"
        _save(prior_hu, images / prior_name)
        _save(current_hu, images / current_name)

        cases.append(
            {
                "case_id": case_id,
                "patient_id": patient_id,
                "current_image": f"images/{current_name}",
                "prior_image": f"images/{prior_name}",
                "question": "请对比本次与上一次头颅 CT，病灶范围是增大、缩小还是稳定？",
                "modality": "CT",
                "prior_date": "2025-01-15",
                "current_date": "2025-06-20",
                "truth": {
                    "prior_radius_px": prior_r,
                    "current_radius_px": current_r,
                    "expected_direction": expected,
                    "center_px": [center_x, center_y],
                    "spacing_mm": SPACING_MM,
                },
            }
        )

    manifest = {
        "version": "1.0.0",
        "generated_by": "scripts/generate_longitudinal_cases.py",
        "description": "20 例合成纵向头颅 CT（10 进展 / 4 好转 / 4 稳定 / 2 吸收）",
        "cases": cases,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"生成 {len(cases)} 例，图片目录: {images}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/eval/longitudinal")
    args = parser.parse_args()
    build(Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
