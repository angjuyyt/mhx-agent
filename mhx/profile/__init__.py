"""声明式 UI Profile 加载与 SSOT 坐标锚点解析。"""

from __future__ import annotations

from mhx.profile.loader import (
    ControlSpec,
    DetectClause,
    NavEdge,
    RoiSpec,
    ScreenSpec,
    UiProfile,
    lint_profile,
    load_profile,
    resolve_box,
)

__all__ = [
    "ControlSpec",
    "DetectClause",
    "NavEdge",
    "RoiSpec",
    "ScreenSpec",
    "UiProfile",
    "lint_profile",
    "load_profile",
    "resolve_box",
]
