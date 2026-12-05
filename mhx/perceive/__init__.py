"""Perception layer: frame signatures, CPU-guarded RapidOCR pool, and declarative UI classification."""

from mhx.perceive.classify import Observation, classify_screen, locate_control
from mhx.perceive.frame import (
    FrameBus,
    FrameRecord,
    compute_frame_sig,
    frame_sig_diff,
    frame_sig_large_change_ratio,
)
from mhx.perceive.ocr import OcrWord, RapidOcrPool

__all__ = [
    "FrameBus",
    "FrameRecord",
    "Observation",
    "OcrWord",
    "RapidOcrPool",
    "classify_screen",
    "compute_frame_sig",
    "frame_sig_diff",
    "frame_sig_large_change_ratio",
    "locate_control",
]
