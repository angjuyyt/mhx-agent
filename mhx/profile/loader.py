"""UI Profile（参考分辨率像素 + 边角锚点 SSOT）加载器、导航图 BFS 与校验器。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml


VALID_ANCHORS = frozenset({"tl", "tr", "bl", "br", "center"})
BBox = Tuple[int, int, int, int]


def resolve_box(
    box: Sequence[int | float],
    anchor: str,
    *,
    ref_size: Tuple[int, int],
    frame_size: Tuple[int, int],
) -> BBox:
    """把参考分辨率像素框按边角锚点换算到实际画面尺寸（同尺寸下恒等变换，跨宽高比防漂移）。"""
    if anchor not in VALID_ANCHORS:
        raise ValueError(f"不支持的 anchor: {anchor!r}")
    ref_w, ref_h = int(ref_size[0]), int(ref_size[1])
    cur_w, cur_h = int(frame_size[0]), int(frame_size[1])
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])

    if cur_w == ref_w and cur_h == ref_h:
        return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))

    scale = min(cur_w / ref_w, cur_h / ref_h)
    bw = (x2 - x1) * scale
    bh = (y2 - y1) * scale

    if anchor in ("tl", "bl"):
        rx1 = x1 * scale
    elif anchor in ("tr", "br"):
        rx1 = cur_w - (ref_w - x2) * scale - bw
    else:  # center
        cx = cur_w * 0.5 + ((x1 + x2) * 0.5 - ref_w * 0.5) * scale
        rx1 = cx - bw * 0.5

    if anchor in ("tl", "tr"):
        ry1 = y1 * scale
    elif anchor in ("bl", "br"):
        ry1 = cur_h - (ref_h - y2) * scale - bh
    else:  # center
        cy = cur_h * 0.5 + ((y1 + y2) * 0.5 - ref_h * 0.5) * scale
        ry1 = cy - bh * 0.5

    ix1 = max(0, min(cur_w, int(round(rx1))))
    iy1 = max(0, min(cur_h, int(round(ry1))))
    ix2 = max(ix1, min(cur_w, int(round(rx1 + bw))))
    iy2 = max(iy1, min(cur_h, int(round(ry1 + bh))))
    return ix1, iy1, ix2, iy2


@dataclass(frozen=True)
class RoiSpec:
    box: BBox
    anchor: str = "tl"


@dataclass(frozen=True)
class ControlSpec:
    name: str
    box: Optional[BBox] = None
    roi: Optional[BBox] = None
    anchor: str = "center"
    text: Tuple[str, ...] = ()
    exclude: Tuple[str, ...] = ()
    max_len: Optional[int] = None
    tpl: Optional[str] = None
    uia_text: Optional[str] = None
    uia_id_suffix: Optional[str] = None


@dataclass(frozen=True)
class DetectClause:
    text: Tuple[str, ...] = ()
    roi: Optional[BBox] = None
    anchor: str = "center"
    max_len: Optional[int] = None
    min_score: float = 0.5
    activity_contains: Optional[str] = None
    tpl: Optional[str] = None


@dataclass(frozen=True)
class ScreenSpec:
    name: str
    title: str = ""
    priority: int = 50
    all_of: Tuple[DetectClause, ...] = ()
    any_of: Tuple[DetectClause, ...] = ()
    controls: Dict[str, ControlSpec] = field(default_factory=dict)
    rois: Dict[str, RoiSpec] = field(default_factory=dict)
    close_control: Optional[str] = None
    dismiss_control: Optional[str] = None
    allow_back: bool = True
    is_blocker: bool = False


@dataclass(frozen=True)
class NavEdge:
    src: str
    dst: str
    control: str
    timeout_s: float = 4.0


class UiProfile:
    """单分辨率/端形态的声明式 UI Profile（SSOT 唯一访问入口）。"""

    def __init__(
        self,
        *,
        name: str,
        ref_size: Tuple[int, int],
        screens: Dict[str, ScreenSpec],
        nav_edges: Sequence[NavEdge],
        root_dir: Path,
    ) -> None:
        self.name = name
        self.ref_size = ref_size
        self.screens = dict(screens)
        self.nav_edges = list(nav_edges)
        self.root_dir = root_dir

    def roi(self, key: str, frame_size: Optional[Tuple[int, int]] = None) -> BBox:
        """按 `<screen>.<roi_name>` 返回换算后的像素框。"""
        screen_name, roi_name = key.split(".", 1)
        spec = self.screens[screen_name].rois[roi_name]
        return resolve_box(
            spec.box,
            spec.anchor,
            ref_size=self.ref_size,
            frame_size=frame_size or self.ref_size,
        )

    def control(self, key: str) -> ControlSpec:
        """按 `<screen>.<control_name>` 返回控件定义。"""
        screen_name, ctrl_name = key.split(".", 1)
        return self.screens[screen_name].controls[ctrl_name]

    def control_box(self, key: str, frame_size: Optional[Tuple[int, int]] = None) -> Optional[BBox]:
        ctrl = self.control(key)
        raw = ctrl.box or ctrl.roi
        if raw is None:
            return None
        return resolve_box(
            raw,
            ctrl.anchor,
            ref_size=self.ref_size,
            frame_size=frame_size or self.ref_size,
        )

    def find_nav_path(self, src: str, dst: str) -> List[NavEdge]:
        """在导航图上用 BFS 查找从 src 到 dst 的最短跳转路径。"""
        if src == dst:
            return []
        adj: Dict[str, List[NavEdge]] = {}
        for edge in self.nav_edges:
            adj.setdefault(edge.src, []).append(edge)
        q: deque[Tuple[str, List[NavEdge]]] = deque([(src, [])])
        visited = {src}
        while q:
            cur, path = q.popleft()
            for edge in adj.get(cur, ()):
                if edge.dst == dst:
                    return [*path, edge]
                if edge.dst not in visited:
                    visited.add(edge.dst)
                    q.append((edge.dst, [*path, edge]))
        return []


def _parse_box(raw: Any) -> Optional[BBox]:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"box/roi 必须是 4 元组: {raw!r}")
    return int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3])


def _parse_clause(raw: Dict[str, Any]) -> DetectClause:
    text = raw.get("text") or ()
    if isinstance(text, str):
        text = (text,)
    return DetectClause(
        text=tuple(str(t) for t in text),
        roi=_parse_box(raw.get("roi")),
        anchor=str(raw.get("anchor", "center")),
        max_len=int(raw["max_len"]) if raw.get("max_len") is not None else None,
        min_score=float(raw.get("min_score", 0.5)),
        activity_contains=str(raw["activity_contains"]) if raw.get("activity_contains") else None,
        tpl=str(raw["tpl"]) if raw.get("tpl") else None,
    )


def _parse_screen(path: Path) -> ScreenSpec:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    name = str(data["screen"])
    detect = data.get("detect") or {}
    all_of = tuple(_parse_clause(c) for c in (detect.get("all_of") or ()))
    any_of = tuple(_parse_clause(c) for c in (detect.get("any_of") or ()))

    controls: Dict[str, ControlSpec] = {}
    for cname, cdata in (data.get("controls") or {}).items():
        txt = cdata.get("text") or ()
        if isinstance(txt, str):
            txt = (txt,)
        exc = cdata.get("exclude") or ()
        if isinstance(exc, str):
            exc = (exc,)
        controls[str(cname)] = ControlSpec(
            name=str(cname),
            box=_parse_box(cdata.get("box")),
            roi=_parse_box(cdata.get("roi")),
            anchor=str(cdata.get("anchor", "center")),
            text=tuple(str(t) for t in txt),
            exclude=tuple(str(e) for e in exc),
            max_len=int(cdata["max_len"]) if cdata.get("max_len") is not None else None,
            tpl=str(cdata["tpl"]) if cdata.get("tpl") else None,
            uia_text=str(cdata["uia_text"]) if cdata.get("uia_text") else None,
            uia_id_suffix=str(cdata["uia_id_suffix"]) if cdata.get("uia_id_suffix") else None,
        )

    rois: Dict[str, RoiSpec] = {}
    for rname, rdata in (data.get("rois") or {}).items():
        box = _parse_box(rdata.get("box") if isinstance(rdata, dict) else rdata)
        assert box is not None
        anchor = str(rdata.get("anchor", "tl")) if isinstance(rdata, dict) else "tl"
        rois[str(rname)] = RoiSpec(box=box, anchor=anchor)

    return ScreenSpec(
        name=name,
        title=str(data.get("title", name)),
        priority=int(data.get("priority", 50)),
        all_of=all_of,
        any_of=any_of,
        controls=controls,
        rois=rois,
        close_control=str(data["close"]) if data.get("close") else None,
        dismiss_control=str(data["dismiss"]) if data.get("dismiss") else None,
        allow_back=bool(data.get("allow_back", True)),
        is_blocker=bool(data.get("is_blocker", False)),
    )


def load_profile(profile_dir: Path | str) -> UiProfile:
    """加载 `kb/profiles/<name>/` 下的完整 UI Profile。"""
    root = Path(profile_dir)
    meta = yaml.safe_load((root / "profile.yaml").read_text(encoding="utf-8")) or {}
    ref_w = int(meta["reference_width"])
    ref_h = int(meta["reference_height"])

    screens: Dict[str, ScreenSpec] = {}
    screens_dir = root / "screens"
    if screens_dir.is_dir():
        for sp in sorted(screens_dir.glob("*.yaml")):
            spec = _parse_screen(sp)
            screens[spec.name] = spec

    nav_edges: List[NavEdge] = []
    nav_file = root / "nav.yaml"
    if nav_file.exists():
        nav_data = yaml.safe_load(nav_file.read_text(encoding="utf-8")) or {}
        for edge in nav_data.get("edges") or ():
            nav_edges.append(
                NavEdge(
                    src=str(edge["from"]),
                    dst=str(edge["to"]),
                    control=str(edge["via"]),
                    timeout_s=float(edge.get("timeout_s", 4.0)),
                )
            )

    return UiProfile(
        name=str(meta.get("name", root.name)),
        ref_size=(ref_w, ref_h),
        screens=screens,
        nav_edges=nav_edges,
        root_dir=root,
    )


_FORBIDDEN_CONTROL_KEYWORDS = (
    "Purchase",
    "Pay Now",
    "Delete Account",
    "Factory Reset",
    "充值",
    "立即支付",
    "注销账号",
)
_NO_BACK_REQUIRED_SCREENS = frozenset({"main_ui", "home_screen", "exit_confirm", "modal_unknown"})


def lint_profile(profile: UiProfile) -> List[str]:
    """静态校验 Profile 合法性（越界框、非法 anchor、悬空引用、红线 allow_back 与高危控件词拦截）。"""
    errors: List[str] = []
    rw, rh = profile.ref_size

    def _check_box(label: str, box: Optional[BBox], anchor: str) -> None:
        if anchor not in VALID_ANCHORS:
            errors.append(f"{label}: 非法 anchor={anchor}")
        if box is None:
            return
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= rw and 0 <= y1 < y2 <= rh):
            errors.append(f"{label}: 坐标越界或无效 {box} (ref={rw}x{rh})")

    for sname, spec in profile.screens.items():
        if sname in _NO_BACK_REQUIRED_SCREENS and spec.allow_back:
            errors.append(f"{sname}: 安全红线要求 allow_back 必须为 false")
        if sname != "modal_unknown" and not (spec.all_of or spec.any_of):
            errors.append(f"{sname}: 缺少 detect 规则 (all_of/any_of 均为空)")
        for idx, cl in enumerate(spec.all_of + spec.any_of):
            _check_box(f"{sname}.detect[{idx}]", cl.roi, cl.anchor)
            if cl.text and cl.roi is None:
                errors.append(f"{sname}.detect[{idx}]: 含文本匹配规则必须显式限定 roi，禁止全屏无界扫描防聊天区误劫持")
        for cname, ctrl in spec.controls.items():
            _check_box(f"{sname}.controls.{cname}.box", ctrl.box, ctrl.anchor)
            _check_box(f"{sname}.controls.{cname}.roi", ctrl.roi, ctrl.anchor)
            for kw in ctrl.text:
                if any(bad in kw for bad in _FORBIDDEN_CONTROL_KEYWORDS):
                    errors.append(f"{sname}.controls.{cname}: 控件文本命中红线禁用词 {kw!r}")
        for rname, rspec in spec.rois.items():
            _check_box(f"{sname}.rois.{rname}", rspec.box, rspec.anchor)
        if spec.close_control and spec.close_control not in spec.controls:
            errors.append(f"{sname}: close={spec.close_control} 未在 controls 中定义")
        if spec.dismiss_control and spec.dismiss_control not in spec.controls:
            errors.append(f"{sname}: dismiss={spec.dismiss_control} 未在 controls 中定义")

    for edge in profile.nav_edges:
        if edge.src not in profile.screens:
            errors.append(f"nav: 未知源界面 {edge.src}")
            continue
        if edge.dst not in profile.screens:
            errors.append(f"nav: 未知目标界面 {edge.dst}")
        ctrl_key = edge.control
        if "." in ctrl_key:
            cs, cn = ctrl_key.split(".", 1)
            if cs not in profile.screens or cn not in profile.screens[cs].controls:
                errors.append(f"nav: 未知控件 {ctrl_key}")
        elif ctrl_key not in profile.screens[edge.src].controls:
            errors.append(f"nav: 界面 {edge.src} 缺少控件 {ctrl_key}")

    return errors
