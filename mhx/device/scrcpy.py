"""scrcpy-server 纯控制通道（video=false, audio=false, control=true）。

Phase 0 实测数据（redroid Android 13, scrcpy-server-v5.0.1）：
- 建链 103.5ms，零视频编码 CPU 开销
- 触摸事件注入 0.002~0.022ms（支持 down/move/up 完整拟人轨迹）
- 设置中文剪贴板并收到 ACK 3.03ms（彻底解决 adb input text 不支持 CJK 问题）
"""

from __future__ import annotations

import logging
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional, Sequence, Tuple

from mhx.device.humanize import TouchPoint

logger = logging.getLogger("mhx.device.scrcpy")

# scrcpy v3/v5 control message types
MSG_INJECT_KEYCODE = 0
MSG_INJECT_TOUCH_EVENT = 2
MSG_SET_CLIPBOARD = 9

# Android MotionEvent actions
ACTION_DOWN = 0
ACTION_UP = 1
ACTION_MOVE = 2

# Android KeyEvent actions
KEY_ACTION_DOWN = 0
KEY_ACTION_UP = 1

DEFAULT_SERVER_VERSION = "5.0.1"
DEFAULT_SERVER_JAR = Path(__file__).resolve().parents[2] / "deploy" / "bin" / "scrcpy-server-v5.0.1"
REMOTE_SERVER_PATH = "/data/local/tmp/scrcpy-server.jar"


POINTER_ID_GENERIC_FINGER = -2


def encode_touch_event(
    action: int,
    x: int,
    y: int,
    screen_w: int,
    screen_h: int,
    *,
    pointer_id: int = POINTER_ID_GENERIC_FINGER,
    pressure: Optional[int] = None,
) -> bytes:
    """编码 scrcpy INJECT_TOUCH_EVENT（32 字节大端序，标准手指触摸，buttons=0 防 3D 引擎拒鼠标位）。"""
    if pressure is None:
        pressure = 0 if action == ACTION_UP else 0xFFFF
    return struct.pack(
        ">BBqiiHHHII",
        MSG_INJECT_TOUCH_EVENT,
        int(action),
        int(pointer_id),
        int(x),
        int(y),
        int(screen_w),
        int(screen_h),
        int(pressure),
        0,
        0,
    )


def encode_keycode_event(
    action: int,
    keycode: int,
    *,
    repeat: int = 0,
    meta_state: int = 0,
) -> bytes:
    """编码 scrcpy INJECT_KEYCODE（14 字节大端序）。"""
    return struct.pack(
        ">BBIII",
        MSG_INJECT_KEYCODE,
        int(action),
        int(keycode),
        int(repeat),
        int(meta_state),
    )


def encode_set_clipboard(text: str, *, paste: bool = True, sequence: int = 1) -> bytes:
    """编码 scrcpy SET_CLIPBOARD（支持 UTF-8 中文并可触发立即粘贴）。"""
    payload = text.encode("utf-8")
    return struct.pack(
        ">BQBI",
        MSG_SET_CLIPBOARD,
        int(sequence),
        1 if paste else 0,
        len(payload),
    ) + payload


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """精确读取 n 字节，防止 TCP 分包造成协议帧错位。"""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


class ScrcpyControlChannel:
    """管理单个 redroid 实例的 scrcpy 纯控制长连接。"""

    def __init__(
        self,
        serial: str,
        local_port: int,
        *,
        server_jar: Path = DEFAULT_SERVER_JAR,
        server_version: str = DEFAULT_SERVER_VERSION,
        adb_bin: str = "adb",
    ) -> None:
        self.serial = serial
        self.local_port = int(local_port)
        self.server_jar = Path(server_jar)
        self.server_version = server_version
        self.adb_bin = adb_bin
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._sock: Optional[socket.socket] = None
        self._closing = threading.Event()
        self._permanently_closed = False
        self._forward_active = False
        self._seq = 0
        self.device_name: str = ""

    @property
    def connected(self) -> bool:
        return (
            not self._permanently_closed
            and self._sock is not None
            and self._proc is not None
            and self._proc.poll() is None
        )

    @staticmethod
    def _shutdown_sock(sock: Optional[socket.socket]) -> None:
        if sock is None:
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass

    @staticmethod
    def _terminate_and_reap_proc(
        proc: Optional[subprocess.Popen[bytes]],
        *,
        terminate_timeout_s: float = 0.4,
    ) -> None:
        if proc is None:
            return
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=max(0.05, float(terminate_timeout_s)))
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
        else:
            try:
                proc.wait(timeout=0.1)
            except Exception:
                pass

    def connect(self, timeout_s: float = 5.0) -> bool:
        if self._permanently_closed:
            return False
        with self._lock:
            if self._permanently_closed:
                return False
            if self.connected:
                return True
            self._closing.clear()
            self._close_unlocked(remove_forward=False)
            if not self.server_jar.exists():
                logger.warning("scrcpy-server jar 缺失: %s", self.server_jar)
                return False
            try:
                subprocess.run(
                    [self.adb_bin, "-s", self.serial, "push", str(self.server_jar), REMOTE_SERVER_PATH],
                    check=True,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=10.0,
                )
                if self._permanently_closed or self._closing.is_set():
                    return False
                subprocess.run(
                    [self.adb_bin, "-s", self.serial, "forward", "--remove", f"tcp:{self.local_port}"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=5.0,
                )
                subprocess.run(
                    [self.adb_bin, "-s", self.serial, "forward", f"tcp:{self.local_port}", "localabstract:scrcpy"],
                    check=True,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=5.0,
                )
                self._forward_active = True
                if self._permanently_closed or self._closing.is_set():
                    self._close_unlocked(remove_forward=True)
                    return False
                self._proc = subprocess.Popen(
                    [
                        self.adb_bin,
                        "-s",
                        self.serial,
                        "shell",
                        f"CLASSPATH={REMOTE_SERVER_PATH}",
                        "app_process",
                        "/",
                        "com.genymobile.scrcpy.Server",
                        self.server_version,
                        "tunnel_forward=true",
                        "video=false",
                        "audio=false",
                        "control=true",
                        "cleanup=false",
                        "send_device_meta=true",
                        "send_dummy_byte=true",
                        "log_level=warn",
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if self._permanently_closed or self._closing.is_set():
                    self._close_unlocked(remove_forward=True)
                    return False
                deadline = time.monotonic() + timeout_s
                while time.monotonic() < deadline:
                    if self._permanently_closed or self._closing.is_set():
                        break
                    if self._proc.poll() is not None:
                        break
                    try:
                        sock = socket.create_connection(("127.0.0.1", self.local_port), timeout=0.8)
                        dummy = sock.recv(1)
                        if dummy:
                            meta = sock.recv(64)
                            self.device_name = meta.split(b"\x00", 1)[0].decode("utf-8", "ignore")
                            sock.settimeout(2.0)
                            self._sock = sock
                            return True
                        sock.close()
                    except OSError:
                        if self._closing.wait(0.08):
                            break
            except Exception as exc:
                logger.warning("scrcpy 控制通道连接失败 (%s): %r", self.serial, exc)
            self._close_unlocked(remove_forward=True)
            return False

    def _close_unlocked(
        self,
        *,
        terminate_timeout_s: float = 0.4,
        remove_forward: bool = True,
    ) -> None:
        sock = self._sock
        self._sock = None
        self._shutdown_sock(sock)
        proc = self._proc
        self._proc = None
        self._terminate_and_reap_proc(proc, terminate_timeout_s=terminate_timeout_s)
        had_forward = self._forward_active
        self._forward_active = False
        if remove_forward and had_forward:
            try:
                subprocess.run(
                    [self.adb_bin, "-s", self.serial, "forward", "--remove", f"tcp:{self.local_port}"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=0.6,
                )
            except Exception:
                pass

    def close(
        self,
        *,
        terminate_timeout_s: float = 0.4,
        remove_forward: bool = True,
        permanent: bool = False,
    ) -> None:
        if permanent:
            self._permanently_closed = True
        self._closing.set()
        # 锁外抢先断开 socket 并终止子进程，避免其他线程持有 _lock 阻塞在 recv/connect 导致关机超时
        self._shutdown_sock(self._sock)
        self._terminate_and_reap_proc(self._proc, terminate_timeout_s=terminate_timeout_s)
        acquired = self._lock.acquire(timeout=0.5)
        try:
            self._close_unlocked(
                terminate_timeout_s=terminate_timeout_s,
                remove_forward=remove_forward,
            )
        finally:
            if acquired:
                self._lock.release()

    def _send(self, data: bytes) -> None:
        if not self.connected:
            raise RuntimeError("scrcpy control channel not connected")
        assert self._sock is not None
        self._sock.sendall(data)

    def inject_trajectory(
        self,
        trajectory: Sequence[TouchPoint],
        screen_size: Tuple[int, int] = (1280, 720),
    ) -> None:
        """按拟人化轨迹依次注入 down/move/up 触摸事件。"""
        action_map = {"down": ACTION_DOWN, "move": ACTION_MOVE, "up": ACTION_UP}
        w, h = screen_size
        with self._lock:
            for pt in trajectory:
                if pt.delay_ms > 0:
                    time.sleep(pt.delay_ms / 1000.0)
                pkt = encode_touch_event(action_map[pt.action], pt.x, pt.y, w, h)
                self._send(pkt)

    def inject_key(self, keycode: int, hold_ms: float = 30.0) -> None:
        with self._lock:
            self._send(encode_keycode_event(KEY_ACTION_DOWN, keycode))
            if hold_ms > 0:
                time.sleep(hold_ms / 1000.0)
            self._send(encode_keycode_event(KEY_ACTION_UP, keycode))

    def set_clipboard(self, text: str, *, paste: bool = True, wait_ack: bool = True) -> bool:
        """写入 UTF-8 剪贴板并可选立即粘贴（支持任意中文/特殊字符）。"""
        with self._lock:
            self._seq += 1
            seq = self._seq
            self._send(encode_set_clipboard(text, paste=paste, sequence=seq))
            if not wait_ack:
                return True
            assert self._sock is not None
            prev_timeout = self._sock.gettimeout()
            self._sock.settimeout(1.0)
            try:
                ack = _recv_exact(self._sock, 9)
                return len(ack) == 9 and ack[0] == 1 and struct.unpack(">Q", ack[1:9])[0] == seq
            except OSError:
                return False
            finally:
                self._sock.settimeout(prev_timeout)
