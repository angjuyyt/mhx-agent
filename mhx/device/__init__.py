"""Android 设备通道抽象：RAW 截屏、scrcpy 纯控制、uiautomator 与拟人化触摸。"""

from __future__ import annotations

from mhx.device.adb import (
    AndroidDevice,
    CrashHunterState,
    decode_raw_screencap,
    parse_crashhunter_json,
    read_instance_crashhunter,
)
from mhx.device.humanize import Humanizer, TouchPoint
from mhx.device.scrcpy import (
    ScrcpyControlChannel,
    encode_keycode_event,
    encode_set_clipboard,
    encode_touch_event,
)
from mhx.device.uia import UiaNode, find_nodes, parse_uia_xml

__all__ = [
    "AndroidDevice",
    "CrashHunterState",
    "Humanizer",
    "ScrcpyControlChannel",
    "TouchPoint",
    "UiaNode",
    "decode_raw_screencap",
    "encode_keycode_event",
    "encode_set_clipboard",
    "encode_touch_event",
    "find_nodes",
    "parse_crashhunter_json",
    "parse_uia_xml",
    "read_instance_crashhunter",
]
