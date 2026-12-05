"""拟人化触摸与节拍生成器（截断高斯落点、对数正态按压时长、微移轨迹）。"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple


BBox = Tuple[int, int, int, int]


@dataclass(frozen=True)
class TouchPoint:
    """触摸轨迹上的单个事件点。"""

    action: str  # "down" | "move" | "up"
    x: int
    y: int
    delay_ms: float


class Humanizer:
    """生成非机械化触摸轨迹与动作间隔，支持注入固定种子便于单测复现。"""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def _truncated_gauss(self, low: float, high: float, sigma: float) -> float:
        if high <= low:
            return low
        mid = 0.5 * (low + high)
        if sigma <= 0:
            return mid
        for _ in range(16):
            val = self._rng.gauss(mid, sigma)
            if low <= val <= high:
                return val
        return max(low, min(high, mid))

    def sample_point(self, bbox: Sequence[int | float], margin_ratio: float = 0.15) -> Tuple[int, int]:
        """在控件 bbox 安全内框内按截断高斯（σ ≈ span/6）采样点击落点。"""
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        mx = w * max(0.0, min(0.35, margin_ratio))
        my = h * max(0.0, min(0.35, margin_ratio))
        ix1, ix2 = x1 + mx, x2 - mx
        iy1, iy2 = y1 + my, y2 - my
        px = self._truncated_gauss(ix1, ix2, max(1.0, (ix2 - ix1) / 6.0))
        py = self._truncated_gauss(iy1, iy2, max(1.0, (iy2 - iy1) / 6.0))
        return int(round(px)), int(round(py))

    def press_duration_ms(self, min_ms: float = 50.0, max_ms: float = 140.0) -> float:
        """按对数正态分布生成单次按压时长（默认 50~140ms）。"""
        raw = self._rng.lognormvariate(math.log(82.0), 0.22)
        return max(min_ms, min(max_ms, raw))

    def tap_trajectory(
        self,
        bbox: Sequence[int | float],
        *,
        move_steps: int | None = None,
    ) -> List[TouchPoint]:
        """生成 down → 1~3 个微移 move → up 的完整触摸事件序列。"""
        x0, y0 = self.sample_point(bbox)
        total_ms = self.press_duration_ms()
        steps = self._rng.randint(1, 3) if move_steps is None else max(0, int(move_steps))

        pts: List[TouchPoint] = [TouchPoint("down", x0, y0, 0.0)]
        cur_x, cur_y = x0, y0
        if steps > 0:
            step_ms = total_ms / (steps + 1)
            for _ in range(steps):
                dx = self._rng.randint(-2, 2)
                dy = self._rng.randint(-2, 2)
                cur_x = max(int(bbox[0]), min(int(bbox[2]), cur_x + dx))
                cur_y = max(int(bbox[1]), min(int(bbox[3]), cur_y + dy))
                pts.append(TouchPoint("move", cur_x, cur_y, step_ms))
            pts.append(TouchPoint("up", cur_x, cur_y, step_ms))
        else:
            pts.append(TouchPoint("up", cur_x, cur_y, total_ms))
        return pts

    def stagger_ms(self, min_ms: float = 80.0, max_ms: float = 400.0) -> float:
        """多实例同类动作错峰抖动时长。"""
        return self._rng.uniform(min_ms, max_ms)
