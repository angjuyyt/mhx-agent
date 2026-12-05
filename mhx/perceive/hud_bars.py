"""纯像素毫秒级 HUD 血/蓝条提取器（基于 UiProfile 锚点框，零硬编码坐标）。"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np

from mhx.profile.loader import UiProfile


def _bar_fill_ratio(bgr: np.ndarray, box: Tuple[int, int, int, int], color: str) -> Tuple[float, bool]:
    """按 HSV 饱和色掩码横向投影计算血/蓝条填充比例（0.0~1.0）与可见性。"""
    h, w = bgr.shape[:2]
    x1 = max(0, min(w, int(box[0])))
    y1 = max(0, min(h, int(box[1])))
    x2 = max(x1, min(w, int(box[2])))
    y2 = max(y1, min(h, int(box[3])))
    if x2 - x1 < 6 or y2 - y1 < 3:
        return 0.0, False

    crop = bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    if color == "red":
        mask = ((hue <= 14) | (hue >= 165)) & (sat >= 75) & (val >= 55)
    elif color == "blue":
        mask = (hue >= 88) & (hue <= 135) & (sat >= 70) & (val >= 55)
    else:
        raise ValueError(f"不支持的血蓝条颜色: {color}")

    col_hits = np.mean(mask, axis=0) >= 0.35
    filled_cols = int(np.sum(col_hits))
    total_cols = int(col_hits.shape[0])
    if filled_cols < 2 or total_cols <= 0:
        return 0.0, False
    # 取最右侧连续或命中列作为当前填充长度（抗少量数字反光遮挡）
    hit_indices = np.where(col_hits)[0]
    rightmost = int(hit_indices[-1]) + 1
    ratio = max(0.0, min(1.0, rightmost / float(total_cols)))
    return round(ratio, 3), True


def extract_hud_bars(bgr: np.ndarray, profile: UiProfile) -> Dict[str, Any]:
    """Extract normalized horizontal status bar fill ratios from UiProfile ROIs (<2ms)."""
    h, w = bgr.shape[:2]
    frame_size = (w, h)
    main_spec = profile.screens.get("main_ui")
    if main_spec is None:
        return {"hud_bars_visible": False}

    out: Dict[str, Any] = {}
    hero_hp_vis = False
    hero_mp_vis = False

    if "hero_hp" in main_spec.rois:
        r, vis = _bar_fill_ratio(bgr, profile.roi("main_ui.hero_hp", frame_size), "red")
        out["hero_hp_ratio"] = r
        hero_hp_vis = vis
    if "hero_mp" in main_spec.rois:
        r, vis = _bar_fill_ratio(bgr, profile.roi("main_ui.hero_mp", frame_size), "blue")
        out["hero_mp_ratio"] = r
        hero_mp_vis = vis
    if "pet_hp" in main_spec.rois:
        r, vis = _bar_fill_ratio(bgr, profile.roi("main_ui.pet_hp", frame_size), "red")
        out["pet_hp_ratio"] = r
        out["pet_hp_visible"] = vis

    out["hud_bars_visible"] = bool(hero_hp_vis and hero_mp_vis)
    out["critical_hp"] = bool(hero_hp_vis and out.get("hero_hp_ratio", 1.0) < 0.2)
    return out
