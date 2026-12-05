"""帧指纹差分与每设备 ring=3 帧总线（单进程内存共享）。"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np


SIG_SIZE = (160, 90)


def compute_frame_sig(bgr: np.ndarray) -> np.ndarray:
    """计算 160×90 灰度缩略图指纹（<1ms），用于静止帧缓存与变化检测。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return cv2.resize(gray, SIG_SIZE, interpolation=cv2.INTER_AREA)


def frame_sig_diff(sig_a: Optional[np.ndarray], sig_b: Optional[np.ndarray]) -> float:
    """返回两帧指纹的平均像素绝对差（0.0~255.0）。"""
    if sig_a is None or sig_b is None or sig_a.shape != sig_b.shape:
        return 255.0
    return float(np.mean(np.abs(sig_a.astype(np.int16) - sig_b.astype(np.int16))))


def frame_sig_large_change_ratio(
    sig_a: Optional[np.ndarray],
    sig_b: Optional[np.ndarray],
    *,
    pixel_delta: int = 24,
) -> float:
    """返回指纹中大幅变化像素（|a-b| > pixel_delta）占比（0.0~1.0），用于区分 3D 场景微抖动与局部弹窗弹出。"""
    if sig_a is None or sig_b is None or sig_a.shape != sig_b.shape:
        return 1.0
    diff = np.abs(sig_a.astype(np.int16) - sig_b.astype(np.int16))
    return float(np.mean(diff > int(pixel_delta)))


@dataclass(frozen=True)
class FrameRecord:
    device_index: int
    bgr: np.ndarray
    sig: np.ndarray
    ts: float

    @property
    def size(self) -> Tuple[int, int]:
        h, w = self.bgr.shape[:2]
        return w, h


class FrameBus:
    """线程安全的每设备最新帧缓存（ring=3）。"""

    def __init__(self, maxlen: int = 3) -> None:
        self._maxlen = max(1, int(maxlen))
        self._lock = threading.Lock()
        self._rings: Dict[int, Deque[FrameRecord]] = {}

    def push(self, device_index: int, bgr: np.ndarray, ts: Optional[float] = None) -> FrameRecord:
        rec = FrameRecord(
            device_index=int(device_index),
            bgr=bgr,
            sig=compute_frame_sig(bgr),
            ts=time.monotonic() if ts is None else float(ts),
        )
        with self._lock:
            ring = self._rings.get(rec.device_index)
            if ring is None:
                ring = deque(maxlen=self._maxlen)
                self._rings[rec.device_index] = ring
            ring.append(rec)
        return rec

    def latest(self, device_index: int) -> Optional[FrameRecord]:
        with self._lock:
            ring = self._rings.get(int(device_index))
            return ring[-1] if ring else None
