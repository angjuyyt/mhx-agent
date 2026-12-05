"""纯 OpenCV 毫秒级未知弹窗右上角关闭「×」视觉检测器（Profile ROI 驱动，零硬编码坐标）。"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


BBox = Tuple[int, int, int, int]


def _make_x_template(size: int) -> np.ndarray:
    """构造亮色「×」+ 暗底圆框的标准匹配模板（float32 0~255）。"""
    img = np.full((size, size), 35, dtype=np.uint8)
    pad = max(4, size // 5)
    thick = max(2, size // 9)
    cv2.line(img, (pad, pad), (size - 1 - pad, size - 1 - pad), 235, thick, lineType=cv2.LINE_AA)
    cv2.line(img, (size - 1 - pad, pad), (pad, size - 1 - pad), 235, thick, lineType=cv2.LINE_AA)
    return img


_TEMPLATES: Tuple[Tuple[int, np.ndarray], ...] = (
    (25, _make_x_template(25)),
    (33, _make_x_template(33)),
)


def _passes_x_symmetry(patch: np.ndarray) -> bool:
    """校验候选块确实具备双向斜线高对比度（排除十字、竖边或纯文本误检）。"""
    h, w = patch.shape[:2]
    if h < 12 or w < 12:
        return False
    n = min(h, w)
    resized = cv2.resize(patch, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    idx = np.arange(n)
    margin = max(2, n // 6)
    inner = idx[margin : n - margin]
    if len(inner) < 4:
        return False

    diag1 = float(np.mean(resized[inner, inner]))
    diag2 = float(np.mean(resized[inner, (n - 1) - inner]))
    mid = n // 2
    # 四侧边缘中点（X 字形上下左右外侧应明显比斜线暗）
    sides = float(
        np.mean(
            [
                resized[margin // 2, mid],
                resized[n - 1 - margin // 2, mid],
                resized[mid, margin // 2],
                resized[mid, n - 1 - margin // 2],
            ]
        )
    )
    return (min(diag1, diag2) - sides) >= 35.0 and abs(diag1 - diag2) <= 45.0


def detect_close_x(
    bgr: np.ndarray,
    roi: Optional[Sequence[int]] = None,
    *,
    min_score: float = 0.58,
) -> Optional[BBox]:
    """在指定 ROI 内检测亮色「×」关闭按钮，命中返回整帧坐标 bbox，否则返回 None。"""
    if bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    ox, oy = 0, 0
    crop = bgr
    if roi is not None:
        x1 = max(0, min(w, int(roi[0])))
        y1 = max(0, min(h, int(roi[1])))
        x2 = max(x1, min(w, int(roi[2])))
        y2 = max(y1, min(h, int(roi[3])))
        if x2 - x1 < 40 or y2 - y1 < 40:
            return None
        ox, oy = x1, y1
        crop = bgr[y1:y2, x1:x2]

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    # 双极性匹配：同时支持「暗底亮 ×（广告弹窗）」与「浅米底暗/红 ×（标准游戏面板，固化 L-067）」
    candidates = (gray, (255 - gray).astype(np.uint8))
    best_score = float(min_score)
    best_box: Optional[BBox] = None

    for img_view in candidates:
        for size, tmpl in _TEMPLATES:
            if img_view.shape[0] < size + 2 or img_view.shape[1] < size + 2:
                continue
            res = cv2.matchTemplate(img_view, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val < best_score:
                continue
            lx, ly = int(max_loc[0]), int(max_loc[1])
            patch = img_view[ly : ly + size, lx : lx + size]
            if not _passes_x_symmetry(patch):
                continue
            best_score = float(max_val)
            best_box = (ox + lx, oy + ly, ox + lx + size, oy + ly + size)

    return best_box
