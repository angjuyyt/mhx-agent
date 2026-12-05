"""Android 设备统一驱动（RAW 42ms 截屏 + scrcpy 纯控制 + cmd input 兜底 + 旁路只读日志）。"""

from __future__ import annotations

import json
import logging
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from mhx.device.humanize import Humanizer
from mhx.device.scrcpy import ScrcpyControlChannel
from mhx.device.uia import UiaNode, parse_uia_xml

logger = logging.getLogger("mhx.device.adb")

KEYCODE_BACK = 4
KEYCODE_ENTER = 66
KEYCODE_DEL = 67
KEYCODE_PASTE = 279
DEFAULT_PACKAGE = "com.example.app"
REMOTE_UIA_PATH = "/data/local/tmp/uidump.xml"
DEFAULT_UIA_RETRY_BACKOFF_S = 0.3


@dataclass
class CrashHunterState:
    """宿主机只读 crashhunter.param 解析结果（严禁读内存或加密 db）。"""

    role_id: str = ""
    role_name: str = ""
    server_name: str = ""
    res_version: str = ""
    engine_version: str = ""
    conn_states: List[str] = field(default_factory=list)
    real_map_ids: List[int] = field(default_factory=list)
    mtime: float = 0.0

    @property
    def logged_in(self) -> bool:
        return bool(self.role_id and self.role_id.lower() != "unknown")


def parse_crashhunter_json(raw: str, *, mtime: float = 0.0) -> CrashHunterState:
    """解析 Android 版 crashhunter.param 标准 JSON。"""
    if not raw or not raw.strip():
        return CrashHunterState(mtime=mtime)
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return CrashHunterState(mtime=mtime)
    if not isinstance(obj, dict):
        return CrashHunterState(mtime=mtime)

    cond: Dict[str, Any] = {}
    raw_cond = obj.get("conditions")
    if isinstance(raw_cond, str) and raw_cond.strip():
        try:
            parsed = json.loads(raw_cond)
            if isinstance(parsed, dict):
                cond = parsed
        except json.JSONDecodeError:
            cond = {}
    elif isinstance(raw_cond, dict):
        cond = raw_cond

    raw_states = cond.get("state")
    conn_states = [str(s) for s in raw_states] if isinstance(raw_states, list) else []
    raw_maps = cond.get("real_mapid")
    map_ids: List[int] = []
    if isinstance(raw_maps, list):
        for item in raw_maps:
            s = str(item).strip()
            if s.isdigit():
                map_ids.append(int(s))

    def _clean(val: Any) -> str:
        s = str(val or "").strip()
        return "" if s.lower() in {"unknown", "unknown-unknown"} else s

    return CrashHunterState(
        role_id=_clean(obj.get("uid")),
        role_name=_clean(obj.get("username")),
        server_name=_clean(obj.get("server_name")),
        res_version=str(obj.get("res_version") or "").strip(),
        engine_version=str(obj.get("engine_version") or "").strip(),
        conn_states=conn_states,
        real_map_ids=map_ids,
        mtime=mtime,
    )


def read_instance_crashhunter(
    data_root: Path | str,
    instance_name: str,
    *,
    package: str = DEFAULT_PACKAGE,
) -> CrashHunterState:
    """从宿主机只读路径读取实例的 crashhunter.param（权限不足或不存在时安全返回空状态）。"""
    path = Path(data_root) / instance_name / "data" / package / "files" / "uniTrace" / "crashhunter" / "crashhunter.param"
    try:
        st = path.stat()
        raw = path.read_text(encoding="utf-8", errors="ignore")
        return parse_crashhunter_json(raw, mtime=st.st_mtime)
    except OSError:
        return CrashHunterState()


def decode_raw_screencap(raw: bytes) -> np.ndarray:
    """解码 `adb exec-out screencap` 无压缩 RGBA 帧为 BGR ndarray（Phase 0 实测 p50=42.5ms）。"""
    if len(raw) < 16:
        raise ValueError(f"raw screencap 字节长度不足: {len(raw)}")
    w, h, _fmt = struct.unpack_from("<III", raw, 0)
    if w <= 0 or h <= 0 or w > 4096 or h > 4096:
        raise ValueError(f"非法 screencap 尺寸: {w}x{h}")
    expected_pixels = w * h * 4
    hdr_len = len(raw) - expected_pixels
    if hdr_len not in (12, 16):
        raise ValueError(f"screencap 长度不匹配: total={len(raw)}, expected_pixels={expected_pixels}, hdr={hdr_len}")
    rgba = np.frombuffer(raw, dtype=np.uint8, offset=hdr_len).reshape((h, w, 4))
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


class AndroidDevice:
    """单个 redroid 实例的统一设备接口（无任何全局锁，多实例天然并行）。"""

    def __init__(
        self,
        index: int,
        *,
        host: str = "127.0.0.1",
        base_port: int = 5556,
        scrcpy_base_port: int = 27280,
        data_root: Path | str = "/var/lib/redroid",
        adb_bin: str = "adb",
        use_scrcpy: bool = True,
        humanizer: Optional[Humanizer] = None,
        run_fn: Optional[Callable[..., subprocess.CompletedProcess[bytes]]] = None,
    ) -> None:
        self.index = int(index)
        self.name = f"android-rd{self.index}"
        self.port = int(base_port) + self.index
        self.serial = f"{host}:{self.port}"
        self.data_root = Path(data_root)
        self.adb_bin = adb_bin
        self.humanizer = humanizer or Humanizer()
        self._run = run_fn or subprocess.run
        self._screen_size: Tuple[int, int] = (1280, 720)
        self._capture_lock = threading.Lock()
        self._uia_lock = threading.Lock()
        self._last_bgr: Optional[Tuple[float, np.ndarray]] = None
        self.last_action_ts: float = 0.0
        self._action_listeners: List[Callable[[int], None]] = []
        self._scrcpy: Optional[ScrcpyControlChannel] = (
            ScrcpyControlChannel(self.serial, scrcpy_base_port + self.index, adb_bin=adb_bin)
            if use_scrcpy
            else None
        )

    def add_action_listener(self, cb: Callable[[int], None]) -> None:
        """注册输入动作回调（供 Perceiver 在任意点击/滑动/按键/重启后立即失效该窗帧缓存）。"""
        if cb not in self._action_listeners:
            self._action_listeners.append(cb)

    def _mark_action(self) -> None:
        self.last_action_ts = time.monotonic()
        for cb in tuple(self._action_listeners):
            try:
                cb(self.index)
            except Exception:
                pass

    def _adb(self, *args: str, timeout: float = 10.0) -> bytes:
        proc = self._run(
            [self.adb_bin, "-s", self.serial, *args],
            capture_output=True,
            timeout=timeout,
            check=True,
        )
        return proc.stdout

    def recent_bgr(self, max_age_s: float = 0.5) -> Optional[np.ndarray]:
        """返回最近一次刚抓过的 BGR 帧（供 /ui 看板复用，避免与后台任务并发争抢 SurfaceFlinger）。"""
        snap = self._last_bgr
        if snap is not None and (time.monotonic() - snap[0]) <= max_age_s:
            return snap[1]
        return None

    def capture_bgr(self, timeout: float = 8.0, *, retries: int = 2) -> np.ndarray:
        """抓取当前帧（单实例独立锁防并发 screencap 争抢 SurfaceFlinger，RAW RGBA→BGR 零 PNG 开销）。"""
        with self._capture_lock:
            last_exc: Optional[Exception] = None
            for attempt in range(max(1, int(retries) + 1)):
                try:
                    raw = self._adb("exec-out", "screencap", timeout=timeout)
                    img = decode_raw_screencap(raw)
                    h, w = img.shape[:2]
                    self._screen_size = (w, h)
                    self._last_bgr = (time.monotonic(), img)
                    return img
                except (ValueError, subprocess.SubprocessError) as exc:
                    last_exc = exc
                    if attempt < retries:
                        time.sleep(0.08)
            assert last_exc is not None
            raise last_exc

    def ensure_control(self) -> bool:
        if self._scrcpy is None:
            return False
        if self._scrcpy.connected:
            return True
        return self._scrcpy.connect()

    def tap_bbox(self, bbox: Sequence[int | float]) -> Tuple[int, int]:
        """在目标 bbox 内执行拟人化点击；优先 scrcpy 纯控制，失败自动回退 cmd input。"""
        traj = self.humanizer.tap_trajectory(bbox)
        target_xy = (traj[0].x, traj[0].y)
        try:
            if self.ensure_control():
                try:
                    assert self._scrcpy is not None
                    self._scrcpy.inject_trajectory(traj, self._screen_size)
                    return target_xy
                except Exception as exc:
                    logger.warning("scrcpy 触摸失败，降级 adb input (%s): %r", self.serial, exc)
                    if self._scrcpy is not None:
                        self._scrcpy.close()
            dur_ms = int(round(sum(pt.delay_ms for pt in traj)))
            end_pt = traj[-1]
            if dur_ms >= 35:
                self._adb("shell", "input", "swipe", str(target_xy[0]), str(target_xy[1]), str(end_pt.x), str(end_pt.y), str(dur_ms))
            else:
                self._adb("shell", "input", "tap", str(target_xy[0]), str(target_xy[1]))
            return target_xy
        finally:
            self._mark_action()

    def tap_point(self, x: int, y: int, radius: int = 6) -> Tuple[int, int]:
        return self.tap_bbox((x - radius, y - radius, x + radius, y + radius))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 240) -> None:
        try:
            self._adb("shell", "input", "swipe", str(int(x1)), str(int(y1)), str(int(x2)), str(int(y2)), str(max(50, int(duration_ms))))
        finally:
            self._mark_action()

    def press_key(self, keycode: int) -> None:
        try:
            if self.ensure_control():
                try:
                    assert self._scrcpy is not None
                    self._scrcpy.inject_key(int(keycode))
                    return
                except Exception as exc:
                    logger.warning("scrcpy 按键失败，降级 adb input (%s): %r", self.serial, exc)
                    if self._scrcpy is not None:
                        self._scrcpy.close()
            self._adb("shell", "input", "keyevent", str(int(keycode)))
        finally:
            self._mark_action()

    def press_back(self) -> None:
        self.press_key(KEYCODE_BACK)

    def input_text(self, text: str, *, clear_chars: int = 0, press_enter: bool = False) -> None:
        """输入任意 UTF-8 文本（优先 scrcpy 剪贴板粘贴以支持中文与特殊字符；断链自动重连一次）。"""
        try:
            for _ in range(max(0, int(clear_chars))):
                self.press_key(KEYCODE_DEL)
            for attempt in range(2):
                if not self.ensure_control():
                    break
                try:
                    assert self._scrcpy is not None
                    # 固化 L-049：Android 13 横屏 IME 下 paste=True 会触发双倍粘贴，改用 set_clipboard(paste=False) + 单次 KEYCODE_PASTE
                    if self._scrcpy.set_clipboard(text, paste=False, wait_ack=True):
                        time.sleep(0.08)
                        self.press_key(KEYCODE_PASTE)
                        if press_enter:
                            time.sleep(0.05)
                            self.press_key(KEYCODE_ENTER)
                        return
                    # ACK 超时/断链：关闭旧通道并尝试重连一次
                    self._scrcpy.close()
                except Exception as exc:
                    logger.warning("scrcpy 粘贴失败(第 %d 次)，重置通道 (%s): %r", attempt + 1, self.serial, exc)
                    if self._scrcpy is not None:
                        self._scrcpy.close()
            if not text.isascii():
                raise RuntimeError("非 ASCII 文本输入依赖 scrcpy 控制通道，当前通道不可用")
            escaped = text.replace(" ", "%s")
            self._adb("shell", "input", "text", escaped)
            if press_enter:
                self.press_key(KEYCODE_ENTER)
        finally:
            self._mark_action()

    def dump_uia(
        self,
        timeout: float = 8.0,
        *,
        retries: int = 1,
        retry_backoff_s: float = DEFAULT_UIA_RETRY_BACKOFF_S,
    ) -> List[UiaNode]:
        """抓取原生 View 树（固化 L-048：写入 /data/local/tmp/uidump.xml 而非 /dev/tty；按设备串行锁 + 瞬态 137/超时重试 1 次）。"""
        cmd = f"uiautomator dump {REMOTE_UIA_PATH} >/dev/null && cat {REMOTE_UIA_PATH}"
        max_attempts = max(1, int(retries) + 1)
        with self._uia_lock:
            last_exc: Optional[Exception] = None
            for attempt in range(max_attempts):
                try:
                    out = self._adb("shell", cmd, timeout=timeout).decode("utf-8", "ignore")
                    return parse_uia_xml(out)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                    last_exc = exc
                    if attempt + 1 < max_attempts:
                        rc = getattr(exc, "returncode", None)
                        logger.warning(
                            "dump_uia 瞬态失败 (%s, attempt=%d/%d, exc=%s, rc=%s)，%.2fs 后重试",
                            self.serial,
                            attempt + 1,
                            max_attempts,
                            type(exc).__name__,
                            rc,
                            float(retry_backoff_s),
                        )
                        if retry_backoff_s > 0:
                            time.sleep(float(retry_backoff_s))
            assert last_exc is not None
            raise last_exc

    def pidof(self, package: str = DEFAULT_PACKAGE) -> int:
        try:
            out = self._adb("shell", "pidof", package, timeout=4.0).decode("utf-8", "ignore").strip()
            first = out.split()[0] if out else ""
            return int(first) if first.isdigit() else 0
        except Exception:
            return 0

    def launch_app(
        self,
        package: str = DEFAULT_PACKAGE,
        activity: str = f"{DEFAULT_PACKAGE}/.ic_launcher",
        *,
        timeout: float = 8.0,
    ) -> bool:
        """若游戏未运行则拉起主入口 Activity，失败回退 monkey LAUNCHER 启动。"""
        try:
            try:
                out = self._adb("shell", "am", "start", "-n", activity, timeout=timeout).decode("utf-8", "ignore")
                if "Error" not in out:
                    return True
            except Exception:
                pass
            try:
                self._adb(
                    "shell",
                    "monkey",
                    "-p",
                    package,
                    "-c",
                    "android.intent.category.LAUNCHER",
                    "1",
                    timeout=timeout,
                )
                return True
            except Exception as exc:
                logger.warning("拉起游戏失败 (%s): %r", self.serial, exc)
                return False
        finally:
            self._mark_action()

    def force_stop_app(self, package: str = DEFAULT_PACKAGE, *, timeout: float = 6.0) -> bool:
        """强制结束卡死/假死的游戏进程供自愈重拉（L-091）。"""
        try:
            try:
                self._adb("shell", "am", "force-stop", package, timeout=timeout)
                return True
            except Exception as exc:
                logger.warning("force-stop 游戏失败 (%s): %r", self.serial, exc)
                return False
        finally:
            self._mark_action()

    def foreground_activity(self) -> str:
        try:
            out = self._adb("shell", "dumpsys window | grep -E 'mCurrentFocus|mFocusedApp'", timeout=4.0).decode("utf-8", "ignore")
            for line in out.splitlines():
                line = line.strip()
                if line:
                    return line
        except Exception:
            pass
        return ""

    def read_crashhunter(self, package: str = DEFAULT_PACKAGE) -> CrashHunterState:
        return read_instance_crashhunter(self.data_root, self.name, package=package)

    def close(self) -> None:
        if self._scrcpy is not None:
            self._scrcpy.close(permanent=True)
