"""Android uiautomator XML 控件树解析（供原生 MPAY 登录/隐私协议弹窗零 OCR 定位）。"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


_BOUNDS_RE = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")


@dataclass(frozen=True)
class UiaNode:
    text: str
    resource_id: str
    class_name: str
    content_desc: str
    package: str
    clickable: bool
    checked: bool
    enabled: bool
    bounds: Tuple[int, int, int, int]

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bounds
        return (x1 + x2) // 2, (y1 + y2) // 2

    @property
    def width(self) -> int:
        return max(0, self.bounds[2] - self.bounds[0])

    @property
    def height(self) -> int:
        return max(0, self.bounds[3] - self.bounds[1])


def _parse_bounds(raw: str) -> Optional[Tuple[int, int, int, int]]:
    m = _BOUNDS_RE.fullmatch((raw or "").strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))


def parse_uia_xml(xml_text: str) -> List[UiaNode]:
    """解析 uiautomator dump 输出的 XML 文本为扁平节点列表。"""
    if not xml_text:
        return []
    start = xml_text.find("<?xml")
    if start < 0:
        start = xml_text.find("<hierarchy")
    if start < 0:
        return []
    cleaned = xml_text[start:].strip()
    try:
        root = ET.fromstring(cleaned)
    except ET.ParseError:
        return []

    nodes: List[UiaNode] = []
    for elem in root.iter("node"):
        bounds = _parse_bounds(elem.attrib.get("bounds", ""))
        if bounds is None:
            continue
        nodes.append(
            UiaNode(
                text=elem.attrib.get("text", ""),
                resource_id=elem.attrib.get("resource-id", ""),
                class_name=elem.attrib.get("class", ""),
                content_desc=elem.attrib.get("content-desc", ""),
                package=elem.attrib.get("package", ""),
                clickable=elem.attrib.get("clickable", "").lower() == "true",
                checked=elem.attrib.get("checked", "").lower() == "true",
                enabled=elem.attrib.get("enabled", "true").lower() == "true",
                bounds=bounds,
            )
        )
    return nodes


def find_nodes(
    nodes: Sequence[UiaNode],
    *,
    text: Optional[str] = None,
    text_contains: Optional[str] = None,
    resource_id_suffix: Optional[str] = None,
    clickable_only: bool = False,
) -> List[UiaNode]:
    """按文字/resource-id 过滤原生 UI 节点。"""
    matched: List[UiaNode] = []
    for n in nodes:
        if clickable_only and not n.clickable:
            continue
        if text is not None and n.text.strip() != text:
            continue
        if text_contains is not None and text_contains not in n.text and text_contains not in n.content_desc:
            continue
        if resource_id_suffix is not None and not n.resource_id.endswith(resource_id_suffix):
            continue
        matched.append(n)
    return matched
