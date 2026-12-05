"""Phase 1 mhx.device 设备层单测（RAW 截屏、scrcpy 协议、UIA XML、拟人化、crashhunter）。"""

from __future__ import annotations

import struct
import subprocess
from typing import Any, List

import numpy as np
import pytest

from mhx.device import (
    AndroidDevice,
    Humanizer,
    decode_raw_screencap,
    encode_keycode_event,
    encode_set_clipboard,
    encode_touch_event,
    find_nodes,
    parse_crashhunter_json,
    parse_uia_xml,
)


def _make_raw_frame(w: int, h: int, hdr_len: int = 16) -> bytes:
    hdr = struct.pack("<III", w, h, 1) + (b"\x00" * (hdr_len - 12))
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 0] = 200  # R
    rgba[:, :, 1] = 100  # G
    rgba[:, :, 2] = 50   # B
    rgba[:, :, 3] = 255
    return hdr + rgba.tobytes()


def test_decode_raw_screencap_supports_16b_and_12b_headers() -> None:
    for hdr_len in (16, 12):
        bgr = decode_raw_screencap(_make_raw_frame(64, 32, hdr_len=hdr_len))
        assert bgr.shape == (32, 64, 3)
        # RGBA(200,100,50) -> BGR(50,100,200)
        assert tuple(int(v) for v in bgr[0, 0]) == (50, 100, 200)

    with pytest.raises(ValueError):
        decode_raw_screencap(b"short")
    with pytest.raises(ValueError):
        decode_raw_screencap(struct.pack("<III", 1280, 720, 1) + b"\x00" * 100)


def test_scrcpy_protocol_packet_encoding() -> None:
    down = encode_touch_event(0, 640, 360, 1280, 720)
    up = encode_touch_event(1, 640, 360, 1280, 720)
    assert len(down) == 32 and down[0] == 2 and down[1] == 0
    assert len(up) == 32 and up[0] == 2 and up[1] == 1
    # Use POINTER_ID_GENERIC_FINGER (-2) and buttons=0 for broad OpenGL/3D engine compatibility
    _t, _a, ptr_id, _x, _y, _w, _h, _p, act_btn, btns = struct.unpack(">BBqiiHHHII", down)
    assert ptr_id == -2 and act_btn == 0 and btns == 0

    key = encode_keycode_event(0, 4)
    assert len(key) == 14 and key[0] == 0

    clip = encode_set_clipboard("HelloCJK测试", paste=False, sequence=7)
    assert clip[0] == 9
    seq, paste, length = struct.unpack_from(">QBI", clip, 1)
    assert seq == 7 and paste == 0
    assert clip[14:].decode("utf-8") == "HelloCJK测试"
    assert length == len("HelloCJK测试".encode("utf-8"))


def test_input_text_uses_paste_false_plus_keycode_paste_l049() -> None:
    events: List[Any] = []

    class _FakeScrcpy:
        connected = True

        def connect(self) -> bool:
            return True

        def set_clipboard(self, text: str, *, paste: bool = True, wait_ack: bool = True) -> bool:
            events.append(("clip", text, paste))
            return True

        def inject_key(self, keycode: int) -> None:
            events.append(("key", keycode))

        def close(self) -> None:
            return None

    dev = AndroidDevice(0, use_scrcpy=False)
    dev._scrcpy = _FakeScrcpy()  # type: ignore[assignment]
    dev.input_text("Hello世界")
    assert events == [("clip", "Hello世界", False), ("key", 279)]


def test_humanizer_keeps_points_inside_bbox_and_duration_bounded() -> None:
    h = Humanizer(seed=42)
    bbox = (724, 606, 804, 650)
    for _ in range(50):
        traj = h.tap_trajectory(bbox)
        assert traj[0].action == "down"
        assert traj[-1].action == "up"
        assert 2 <= len(traj) <= 5
        total_ms = sum(p.delay_ms for p in traj)
        assert 49.0 <= total_ms <= 141.0
        for pt in traj:
            assert bbox[0] <= pt.x <= bbox[2]
            assert bbox[1] <= pt.y <= bbox[3]


def test_parse_uia_xml_and_find_nodes() -> None:
    xml = (
        "UI dumped<?xml version='1.0' encoding='UTF-8'?>"
        "<hierarchy rotation='0'>"
        "<node text='Accept' resource-id='com.example.app:id/btn_accept' class='android.widget.Button' "
        "content-desc='' package='com.example.app' clickable='true' checked='false' enabled='true' "
        "bounds='[724,606][804,650]'/>"
        "<node text='Decline' resource-id='com.example.app:id/btn_reject' class='android.widget.Button' "
        "content-desc='' package='com.example.app' clickable='true' checked='false' enabled='true' "
        "bounds='[480,606][556,650]'/>"
        "</hierarchy>"
    )
    nodes = parse_uia_xml(xml)
    assert len(nodes) == 2
    hits = find_nodes(nodes, text="Accept", clickable_only=True)
    assert len(hits) == 1
    assert hits[0].bounds == (724, 606, 804, 650)
    assert hits[0].center == (764, 628)


def test_parse_crashhunter_json_handles_logged_out_and_in_game() -> None:
    logged_out = parse_crashhunter_json(
        '{"os_type":"Android","res_version":"1.590.0","uid":"unknown","username":"unknown","server_name":"unknown-unknown"}'
    )
    assert not logged_out.logged_in
    assert logged_out.role_id == ""
    assert logged_out.res_version == "1.590.0"

    in_game = parse_crashhunter_json(
        '{"uid":"123456","username":"角色A","server_name":"测试区","conditions":"{\\"state\\":[\\"game\\"],\\"real_mapid\\":[\\"101\\",\\"102\\"]}"}'
    )
    assert in_game.logged_in
    assert in_game.role_id == "123456"
    assert in_game.role_name == "角色A"
    assert in_game.real_map_ids == [101, 102]


def test_android_device_dump_uia_uses_tmp_file_not_dev_tty_and_rejects_cjk_without_scrcpy() -> None:
    calls: List[List[str]] = []

    def fake_run(cmd: List[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=b"<hierarchy></hierarchy>", stderr=b"")

    dev = AndroidDevice(0, use_scrcpy=False, run_fn=fake_run)
    dev.dump_uia()
    assert calls, "应调用 adb shell"
    shell_cmd = " ".join(calls[0])
    assert "/data/local/tmp/uidump.xml" in shell_cmd
    assert "/dev/tty" not in shell_cmd

    with pytest.raises(RuntimeError, match="scrcpy"):
        dev.input_text("中文输入测试")


def test_capture_bgr_retries_transient_truncated_frame_and_input_text_reconnects_scrcpy_l070() -> None:
    w, h = 8, 4
    good_raw = struct.pack("<III", w, h, 1) + (b"\x10\x20\x30\xff" * (w * h))
    attempts = 0

    def flaky_run(cmd, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"\x00\x01\x02", stderr=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=good_raw, stderr=b"")

    dev = AndroidDevice(0, use_scrcpy=False, run_fn=flaky_run)
    img = dev.capture_bgr(retries=2)
    assert img.shape == (h, w, 3)
    assert attempts == 2

    # Test scrcpy reconnect-once on stale socket during CJK input_text
    class _FlakyScrcpy:
        def __init__(self) -> None:
            self.connected = True
            self.closes = 0
            self.connects = 0
            self.keys: list[int] = []
            self.clip_calls = 0

        def connect(self) -> bool:
            self.connects += 1
            self.connected = True
            return True

        def close(self) -> None:
            self.closes += 1
            self.connected = False

        def set_clipboard(self, text: str, *, paste: bool = False, wait_ack: bool = True) -> bool:
            self.clip_calls += 1
            if self.clip_calls == 1:
                raise BrokenPipeError("stale socket")
            return True

        def inject_key(self, kc: int) -> None:
            self.keys.append(kc)

    dev2 = AndroidDevice(0, use_scrcpy=False, run_fn=flaky_run)
    sc = _FlakyScrcpy()
    dev2._scrcpy = sc  # type: ignore[assignment]
    dev2.input_text("HelloAgent")
    assert sc.closes == 1 and sc.connects == 1 and sc.clip_calls == 2
    assert sc.keys == [279]  # KEYCODE_PASTE
