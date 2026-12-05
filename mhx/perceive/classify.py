"""Profile 驱动的零硬编码屏幕分类器、控件定位器与 Perceiver 编排器。"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mhx.device.adb import AndroidDevice, CrashHunterState
from mhx.device.uia import UiaNode, find_nodes
from mhx.perceive.close_x import detect_close_x
from mhx.perceive.extract import fuzzy_match_keyword, normalize_ocr_text
from mhx.perceive.frame import FrameBus, frame_sig_diff, frame_sig_large_change_ratio
from mhx.perceive.hud_bars import extract_hud_bars
from mhx.perceive.ocr import OcrWord, RapidOcrPool
from mhx.profile.loader import BBox, ControlSpec, DetectClause, ScreenSpec, UiProfile, resolve_box


SILENT_DISCONNECT_SCREENS = frozenset(
    {
        "disconnect_dialog",
        "top_reconnect_failed_banner",
        "reconnect_failed_banner",
    }
)
_TOP_RECONNECT_FAIL_CUES: Tuple[str, ...] = (
    "重连失败",
    "重新连接失败",
    "断线重连失败",
    "连接已断开",
    "网络连接已断开",
    "网络已断开",
    "与服务器断开",
)
_TOP_RECONNECT_RELOGIN_CUES: Tuple[str, ...] = (
    "重登",
    "重新登录",
)
_TOP_RECONNECT_PAIR_CUES: Tuple[str, ...] = (
    "重连",
    "断线",
    "网络异常",
    "连接异常",
)


def detect_silent_disconnect_reason(obs: Optional["Observation"]) -> Optional[str]:
    """检测静默断线/顶栏「重连失败 + 重登」横幅（兼容未来 Profile 建模与战中/主城 OCR 兜底，零硬编码坐标）。"""
    if obs is None:
        return None
    if obs.screen in SILENT_DISCONNECT_SCREENS:
        return obs.screen
    fw, fh = obs.frame_size
    if fw <= 0 or fh <= 0 or not obs.ocr_words:
        return None
    min_x = int(fw * 0.22)
    max_x = int(fw * 0.88)
    max_y = int(fh * 0.16)
    has_relogin = False
    has_pair_cue = False
    for w in obs.ocr_words:
        cx, cy = w.center
        if not (min_x <= cx <= max_x and cy <= max_y):
            continue
        norm = normalize_ocr_text(w.text)
        if not norm:
            continue
        if any(cue in norm for cue in _TOP_RECONNECT_FAIL_CUES):
            return "top_reconnect_failed_banner"
        if len(norm) <= 6 and any(cue in norm for cue in _TOP_RECONNECT_RELOGIN_CUES):
            has_relogin = True
        if any(cue in norm for cue in _TOP_RECONNECT_PAIR_CUES):
            has_pair_cue = True
    if has_relogin and has_pair_cue:
        return "top_reconnect_failed_banner"
    return None


def locate_top_bar_relogin_btn(
    obs: Optional["Observation"],
    profile: Optional[UiProfile] = None,
) -> Optional[BBox]:
    """定位顶栏「重登/合重登」按钮（优先走 Profile 建模控件，回退顶栏 OCR 词框，零硬编码坐标）。"""
    if obs is None:
        return None
    if profile is not None:
        for scr_name, ctrl_names in (
            ("disconnect_dialog", ("top_relogin_btn",)),
            ("top_reconnect_failed_banner", ("relogin_btn", "top_relogin_btn", "confirm_btn")),
            ("reconnect_failed_banner", ("relogin_btn", "top_relogin_btn", "confirm_btn")),
        ):
            spec = profile.screens.get(scr_name)
            if spec is None:
                continue
            for ctrl_name in ctrl_names:
                if ctrl_name in spec.controls:
                    box = locate_control(
                        profile,
                        f"{scr_name}.{ctrl_name}",
                        ocr_words=obs.ocr_words,
                        frame_size=obs.frame_size,
                    )
                    if box is not None:
                        return box
    fw, fh = obs.frame_size
    if fw <= 0 or fh <= 0 or not obs.ocr_words:
        return None
    min_x = int(fw * 0.25)
    max_x = int(fw * 0.88)
    max_y = int(fh * 0.16)
    for w in obs.ocr_words:
        cx, cy = w.center
        if not (min_x <= cx <= max_x and cy <= max_y):
            continue
        norm = normalize_ocr_text(w.text)
        if norm and len(norm) <= 6 and any(cue in norm for cue in _TOP_RECONNECT_RELOGIN_CUES):
            return w.bbox
    return None


@dataclass
class Observation:
    device_index: int
    screen: str
    title: str
    is_blocker: bool
    frame_size: Tuple[int, int]
    ocr_words: List[OcrWord] = field(default_factory=list)
    activity: str = ""
    crashhunter: Optional[CrashHunterState] = None
    hud_bars: Dict[str, Any] = field(default_factory=dict)
    detected_close_x: Optional[BBox] = None
    frame_sig: Optional[np.ndarray] = None
    cached: bool = False
    elapsed_ms: float = 0.0
    ts: float = 0.0

    def to_compact_dict(self, include_words: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "win": self.device_index,
            "screen": self.screen,
            "title": self.title,
            "is_blocker": self.is_blocker,
            "frame_size": list(self.frame_size),
            "activity": self.activity,
            "hud_bars": self.hud_bars,
            "cached": self.cached,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "ocr_count": len(self.ocr_words),
        }
        if self.crashhunter is not None and self.crashhunter.logged_in:
            out["role"] = {
                "id": self.crashhunter.role_id,
                "name": self.crashhunter.role_name,
                "server": self.crashhunter.server_name,
            }
        if include_words:
            out["ocr_words"] = [w.to_dict() for w in self.ocr_words[:40]]
        disc_reason = detect_silent_disconnect_reason(self)
        if disc_reason is not None:
            out["silent_disconnect"] = True
            out["disconnect_reason"] = disc_reason
        return out


def _point_in_box(cx: int, cy: int, box: BBox) -> bool:
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def _match_clause(
    clause: DetectClause,
    ocr_words: Sequence[OcrWord],
    *,
    profile: UiProfile,
    frame_size: Tuple[int, int],
    activity: str,
) -> bool:
    if clause.activity_contains:
        if clause.activity_contains not in (activity or ""):
            return False
        if not clause.text:
            return True

    if not clause.text:
        return False

    roi_box = (
        resolve_box(clause.roi, clause.anchor, ref_size=profile.ref_size, frame_size=frame_size)
        if clause.roi is not None
        else None
    )
    for word in ocr_words:
        if word.score < clause.min_score:
            continue
        if clause.max_len is not None and len(word.text) > clause.max_len:
            continue
        if roi_box is not None and not _point_in_box(*word.center, roi_box):
            continue
        if any(kw in word.text for kw in clause.text):
            return True
        norm = normalize_ocr_text(word.text)
        if norm != word.text and any(kw in norm for kw in clause.text):
            return True
    return False


def classify_screen(
    profile: UiProfile,
    ocr_words: Sequence[OcrWord],
    *,
    frame_size: Tuple[int, int],
    activity: str = "",
) -> Optional[ScreenSpec]:
    """按 Profile 优先级纯声明式识别当前屏幕，完全不含硬编码坐标。"""
    ordered = sorted(profile.screens.values(), key=lambda s: (-s.priority, s.name))
    for spec in ordered:
        if not spec.all_of and not spec.any_of:
            continue
        if spec.all_of and not all(
            _match_clause(cl, ocr_words, profile=profile, frame_size=frame_size, activity=activity)
            for cl in spec.all_of
        ):
            continue
        if spec.any_of and not any(
            _match_clause(cl, ocr_words, profile=profile, frame_size=frame_size, activity=activity)
            for cl in spec.any_of
        ):
            continue
        return spec
    return None


def locate_control(
    profile: UiProfile,
    control_key: str,
    *,
    ocr_words: Sequence[OcrWord],
    frame_size: Tuple[int, int],
    uia_nodes: Optional[Sequence[UiaNode]] = None,
) -> Optional[BBox]:
    """按优先级定位 Profile 中声明的控件：uiautomator 原生节点 → OCR+ROI → 静态 box。"""
    ctrl: ControlSpec = profile.control(control_key)

    if uia_nodes and (ctrl.uia_text or ctrl.uia_id_suffix):
        hits = find_nodes(
            uia_nodes,
            text=ctrl.uia_text,
            resource_id_suffix=ctrl.uia_id_suffix,
        )
        if hits:
            return hits[0].bounds

    if ctrl.text:
        roi_box = (
            resolve_box(ctrl.roi, ctrl.anchor, ref_size=profile.ref_size, frame_size=frame_size)
            if ctrl.roi is not None
            else None
        )
        # 三级定位：精确匹配 → 包含匹配 → L-006 形近字容错匹配（均严守 exclude 拦截）
        for mode in ("exact", "contains", "fuzzy"):
            for word in ocr_words:
                if ctrl.max_len is not None and len(word.text) > ctrl.max_len:
                    continue
                if ctrl.exclude:
                    norm_w = normalize_ocr_text(word.text)
                    if any(bad in word.text or bad in norm_w for bad in ctrl.exclude):
                        continue
                if roi_box is not None and not _point_in_box(*word.center, roi_box):
                    continue
                if mode == "exact":
                    matched = any(word.text == kw for kw in ctrl.text)
                elif mode == "contains":
                    matched = any(kw in word.text for kw in ctrl.text)
                else:
                    matched = fuzzy_match_keyword(word.text, ctrl.text, exclude=ctrl.exclude)
                if matched:
                    return word.bbox

    if ctrl.box is not None:
        return resolve_box(ctrl.box, ctrl.anchor, ref_size=profile.ref_size, frame_size=frame_size)
    return None


class Perceiver:
    """结合 FrameBus、帧指纹差分缓存、RapidOcrPool 与 UiProfile 的统一感知器。"""

    def __init__(
        self,
        profile: UiProfile,
        ocr_pool: RapidOcrPool,
        frame_bus: Optional[FrameBus] = None,
        *,
        static_diff_threshold: float = 6.5,
        large_change_threshold: float = 0.09,
        cache_ttl_s: float = 2.5,
    ) -> None:
        self.profile = profile
        self.ocr_pool = ocr_pool
        self.frame_bus = frame_bus or FrameBus()
        self.static_diff_threshold = float(static_diff_threshold)
        self.large_change_threshold = float(large_change_threshold)
        self.cache_ttl_s = float(cache_ttl_s)
        self._cache_lock = threading.Lock()
        self._last_obs: Dict[int, Observation] = {}
        self._invalidated_at: Dict[int, float] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._cache_invalidations = 0
        self._cold_ms_sum = 0.0
        self._cached_ms_sum = 0.0

    def invalidate(self, device_index: Optional[int] = None) -> None:
        """任意输入操作（点击/滑动/按键/输入/重拉）后立即失效指定窗口或全局帧缓存，绝不读脏帧。"""
        now_ts = time.monotonic()
        with self._cache_lock:
            if device_index is None:
                for k in list(self._last_obs.keys()):
                    self._invalidated_at[k] = now_ts
                self._last_obs.clear()
                self._cache_invalidations += 1
            else:
                idx = int(device_index)
                self._last_obs.pop(idx, None)
                self._invalidated_at[idx] = now_ts
                self._cache_invalidations += 1

    def stats(self) -> Dict[str, Any]:
        with self._cache_lock:
            hits = self._cache_hits
            misses = self._cache_misses
            total = hits + misses
            return {
                "cache_hits": hits,
                "cache_misses": misses,
                "cache_invalidations": self._cache_invalidations,
                "hit_rate": round(hits / total, 4) if total else 0.0,
                "avg_cold_ms": round(self._cold_ms_sum / misses, 1) if misses else 0.0,
                "avg_cached_ms": round(self._cached_ms_sum / hits, 1) if hits else 0.0,
            }

    def observe_roi(
        self,
        dev: AndroidDevice,
        roi_key: str,
        *,
        min_score: float = 0.45,
    ) -> List[OcrWord]:
        """按 Profile 声明的 ROI 裁剪快速局部 OCR（约 15~50ms，远快于整帧 240ms），返回整帧坐标词条。"""
        bgr = dev.capture_bgr()
        rec = self.frame_bus.push(dev.index, bgr)
        roi_box = self.profile.roi(roi_key, rec.size)
        return self.ocr_pool.recognize(bgr, roi=roi_box, min_score=min_score)

    def observe(
        self,
        dev: AndroidDevice,
        *,
        use_cache: bool = True,
        roi: Optional[Sequence[int]] = None,
        with_activity: bool = False,
    ) -> Observation:
        t0 = time.perf_counter()
        bgr = dev.capture_bgr()
        rec = self.frame_bus.push(dev.index, bgr)

        if use_cache and roi is None:
            dev_action_ts = float(getattr(dev, "last_action_ts", 0.0) or 0.0)
            with self._cache_lock:
                prev = self._last_obs.get(dev.index)
                inv_ts = self._invalidated_at.get(dev.index, 0.0)
            stale_by_action = prev is not None and prev.ts <= max(dev_action_ts, inv_ts)
            if (
                prev is not None
                and not stale_by_action
                and (rec.ts - prev.ts) <= self.cache_ttl_s
                and frame_sig_diff(prev.frame_sig, rec.sig) <= self.static_diff_threshold
                and frame_sig_large_change_ratio(prev.frame_sig, rec.sig) <= self.large_change_threshold
            ):
                # 缓存命中时仍以 <1ms 纯像素刷新血/蓝条，保证战斗与续航状态实时准确
                hud_bars = extract_hud_bars(bgr, self.profile)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                with self._cache_lock:
                    self._cache_hits += 1
                    self._cached_ms_sum += elapsed_ms
                return Observation(
                    device_index=dev.index,
                    screen=prev.screen,
                    title=prev.title,
                    is_blocker=prev.is_blocker,
                    frame_size=rec.size,
                    ocr_words=prev.ocr_words,
                    activity=prev.activity,
                    crashhunter=prev.crashhunter,
                    hud_bars=hud_bars,
                    detected_close_x=prev.detected_close_x,
                    frame_sig=rec.sig,
                    cached=True,
                    elapsed_ms=elapsed_ms,
                    ts=rec.ts,
                )

        activity = dev.foreground_activity() if with_activity else ""
        words = self.ocr_pool.recognize(bgr, roi=roi)
        spec = classify_screen(self.profile, words, frame_size=rec.size, activity=activity)
        ch = dev.read_crashhunter()
        hud_bars = extract_hud_bars(bgr, self.profile)
        screen_name = spec.name if spec else "unknown"
        close_x_box: Optional[BBox] = None
        if screen_name == "unknown":
            mu_spec = self.profile.screens.get("modal_unknown")
            if mu_spec is not None and "close_x_search_area" in mu_spec.rois:
                search_roi = self.profile.roi("modal_unknown.close_x_search_area", rec.size)
                close_x_box = detect_close_x(bgr, roi=search_roi)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        obs = Observation(
            device_index=dev.index,
            screen=screen_name,
            title=spec.title if spec else "未知界面",
            is_blocker=spec.is_blocker if spec else False,
            frame_size=rec.size,
            ocr_words=words,
            activity=activity,
            crashhunter=ch,
            hud_bars=hud_bars,
            detected_close_x=close_x_box,
            frame_sig=rec.sig,
            cached=False,
            elapsed_ms=elapsed_ms,
            ts=rec.ts,
        )
        with self._cache_lock:
            self._cache_misses += 1
            self._cold_ms_sum += elapsed_ms
            if roi is None:
                self._last_obs[dev.index] = obs
        return obs
