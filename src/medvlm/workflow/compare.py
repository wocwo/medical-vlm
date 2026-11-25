"""这次 vs 上次：只比较同一 ROI 的面积与最高 HU。"""

from __future__ import annotations

from typing import Any

# 面积变化超过 20 mm² 或最高 HU 变化超过 5 才算“有方向”。
AREA_DELTA_THRESHOLD = 20.0
HU_DELTA_THRESHOLD = 5.0


def _direction(area_delta: float, hu_delta: float) -> str:
    up = area_delta >= AREA_DELTA_THRESHOLD or hu_delta >= HU_DELTA_THRESHOLD
    down = area_delta <= -AREA_DELTA_THRESHOLD or hu_delta <= -HU_DELTA_THRESHOLD
    if up and down:
        return "mixed"
    if up:
        return "larger"
    if down:
        return "smaller"
    return "stable"


def _cn(value: str) -> str:
    return {
        "larger": "增大",
        "smaller": "缩小",
        "stable": "稳定",
        "mixed": "混合变化",
    }.get(value, value)


def _index(measure: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not measure or not measure.get("rois"):
        return {}
    return {str(roi["roi"]): roi for roi in measure["rois"]}


def compare_measurements(
    current: dict[str, Any] | None, prior: dict[str, Any] | None
) -> dict[str, Any]:
    if not prior:
        return {
            "available": False,
            "reason": "没有可用的既往影像",
            "overall": "unavailable",
            "items": [],
            "summary": "未提供可比较的既往影像。",
            "prompt_lines": [],
        }

    current_index = _index(current)
    prior_index = _index(prior)
    items: list[dict[str, Any]] = []
    for roi_id in sorted(set(current_index) & set(prior_index)):
        cur = current_index[roi_id]
        old = prior_index[roi_id]
        area_delta = float(cur.get("high_area_mm2", 0.0)) - float(
            old.get("high_area_mm2", 0.0)
        )
        hu_delta = float(cur.get("max_hu", 0.0)) - float(old.get("max_hu", 0.0))
        direction = _direction(area_delta, hu_delta)
        items.append(
            {
                "roi": roi_id,
                "current_area_mm2": round(float(cur.get("high_area_mm2", 0.0)), 2),
                "prior_area_mm2": round(float(old.get("high_area_mm2", 0.0)), 2),
                "area_delta_mm2": round(area_delta, 2),
                "current_max_hu": round(float(cur.get("max_hu", 0.0)), 2),
                "prior_max_hu": round(float(old.get("max_hu", 0.0)), 2),
                "hu_delta": round(hu_delta, 2),
                "direction": direction,
            }
        )

    directions = {item["direction"] for item in items}
    if "mixed" in directions or (
        "larger" in directions and "smaller" in directions
    ):
        overall = "mixed"
    elif "larger" in directions:
        overall = "larger"
    elif "smaller" in directions:
        overall = "smaller"
    else:
        overall = "stable"

    changed = [item for item in items if item["direction"] != "stable"]
    if not changed:
        summary = "与上次相比，各 ROI 测量值基本稳定。"
        prompt_lines = ["与上次相比：各 ROI 基本稳定。"]
    else:
        parts = [f"{item['roi']} {_cn(item['direction'])}" for item in changed[:4]]
        summary = "与上次相比：" + "；".join(parts) + "。"
        prompt_lines = [f"{item['roi']}：{_cn(item['direction'])}" for item in changed[:4]]
        if len(changed) > 4:
            summary = summary[:-1] + f" 等 {len(changed)} 个 ROI。"

    return {
        "available": True,
        "reason": "",
        "overall": overall,
        "items": items,
        "summary": summary,
        "prompt_lines": prompt_lines,
    }
