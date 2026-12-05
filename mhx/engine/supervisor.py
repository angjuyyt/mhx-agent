"""五开容器健康巡检与三级自愈阶梯（Supervisor）。

自愈阶梯：
1. 游戏进程死 / 画面冻结超阈值 -> `am force-stop` + 重新拉起游戏 Activity
2. 连续重启 App 仍异常 / OOM / ADB 不可达 -> 重启 redroid 容器（调用外部可注入 restart_container_fn）
3. 重启容器后仍超限 -> 标记为 dead，供 MissionRunner 降级为 4 开继续并上报 needs_attention
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import random
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

from mhx.device.adb import DEFAULT_PACKAGE

MANUAL_AUTH_KEYWORDS = (
    "captcha",
    "recaptcha",
    "slider",
    "verify",
    "two-factor",
    "2fa",
    "验证码",
    "滑块",
    "实名认证",
    "安全验证",
)

_REDROID_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "redroid_instances.sh"
_CST_TZ = timezone(timedelta(hours=8))

logger = logging.getLogger("mhx.engine.supervisor")

LAUNCHER_ACTIVITY = f"{DEFAULT_PACKAGE}/.ic_launcher"

# GAME-RULES.md §10 防假死错峰重登策略常量（90~150 分钟独立周期，各窗至少错开 8 分钟）
PREVENTIVE_RELOGIN_MIN_INTERVAL_S = 90.0 * 60.0
PREVENTIVE_RELOGIN_MAX_INTERVAL_S = 150.0 * 60.0
PREVENTIVE_RELOGIN_MIN_STAGGER_S = 8.0 * 60.0
PREVENTIVE_RELOGIN_DEFER_S = 3.0 * 60.0
_RISK_GATE_TOKENS = ("risk_stop", "manual_auth", "captcha", "verify", *MANUAL_AUTH_KEYWORDS)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _format_cst_ts(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(float(ts), tz=_CST_TZ).strftime("%Y-%m-%d %H:%M:%S+08:00")


def evaluate_preventive_relogin_gate(
    *,
    screen: str = "",
    risk_stop: bool = False,
    has_active_mission: bool = False,
    blocker: str = "",
) -> Tuple[bool, str]:
    """GAME-RULES §10 错峰重登安全门控：严禁在战斗、排队、风控/人工认证或活跃任务执行期间触发重登。"""
    scr = str(screen or "").strip().lower()
    blk = str(blocker or "").strip()
    if scr == "battle":
        return False, "in_battle"
    if scr == "login_queue":
        return False, "in_login_queue"
    if risk_stop:
        return False, "risk_or_manual_auth_active"
    combined_lower = f"{scr} {blk.lower()}"
    for tok in _RISK_GATE_TOKENS:
        if tok.lower() in combined_lower or tok in blk or tok in str(screen or ""):
            return False, f"risk_or_manual_auth_active:{tok}"
    if has_active_mission:
        return False, "active_mission_running"
    return True, "safe"


@dataclass
class WindowReloginPlan:
    win: int
    interval_s: float
    next_relogin_at: float
    last_relogin_at: Optional[float] = None
    relogin_count: int = 0
    deferred_count: int = 0
    last_defer_reason: str = ""
    last_status: str = "scheduled"

    def to_dict(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        cur = time.time() if now is None else float(now)
        return {
            "win": int(self.win),
            "interval_s": round(float(self.interval_s), 1),
            "interval_min": round(float(self.interval_s) / 60.0, 1),
            "next_relogin_at": round(float(self.next_relogin_at), 3),
            "next_relogin_cst": _format_cst_ts(self.next_relogin_at),
            "seconds_until_due": round(float(self.next_relogin_at) - cur, 1),
            "last_relogin_at": round(float(self.last_relogin_at), 3) if self.last_relogin_at is not None else None,
            "last_relogin_cst": _format_cst_ts(self.last_relogin_at),
            "relogin_count": int(self.relogin_count),
            "deferred_count": int(self.deferred_count),
            "last_defer_reason": self.last_defer_reason,
            "last_status": self.last_status,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "WindowReloginPlan":
        return cls(
            win=int(raw["win"]),
            interval_s=float(raw.get("interval_s", PREVENTIVE_RELOGIN_MIN_INTERVAL_S)),
            next_relogin_at=float(raw["next_relogin_at"]),
            last_relogin_at=float(raw["last_relogin_at"]) if raw.get("last_relogin_at") is not None else None,
            relogin_count=int(raw.get("relogin_count", 0)),
            deferred_count=int(raw.get("deferred_count", 0)),
            last_defer_reason=str(raw.get("last_defer_reason") or ""),
            last_status=str(raw.get("last_status") or "scheduled"),
        )


class StaggeredReloginScheduler:
    """防静默假死错峰预防性重登调度器（90~150 分钟独立周期 + >=8 分钟严格错峰 + 安全门控 + 原子持久化）。"""

    def __init__(
        self,
        win_ids: Sequence[int],
        *,
        min_interval_s: float = PREVENTIVE_RELOGIN_MIN_INTERVAL_S,
        max_interval_s: float = PREVENTIVE_RELOGIN_MAX_INTERVAL_S,
        min_stagger_s: float = PREVENTIVE_RELOGIN_MIN_STAGGER_S,
        defer_s: float = PREVENTIVE_RELOGIN_DEFER_S,
        state_path: Optional[Path] = None,
        seed: Optional[int] = None,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        if float(min_interval_s) <= 0 or float(max_interval_s) < float(min_interval_s):
            raise ValueError("错峰重登间隔上下界非法")
        self.min_interval_s = float(min_interval_s)
        self.max_interval_s = float(max_interval_s)
        self.min_stagger_s = max(1.0, float(min_stagger_s))
        self.defer_s = max(1.0, float(defer_s))
        self.state_path = Path(state_path) if state_path is not None else None
        self._rng = random.Random(seed)
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._plans: Dict[int, WindowReloginPlan] = {}

        loaded = self._load_persisted()
        now = float(self._clock())
        for w in sorted({int(x) for x in win_ids}):
            if w in loaded:
                self._plans[w] = loaded[w]
            else:
                self._plans[w] = self._build_initial_plan_locked(w, now)
        self._enforce_all_staggers_locked()
        self._persist_locked()

    def _load_persisted(self) -> Dict[int, WindowReloginPlan]:
        if self.state_path is None or not self.state_path.exists():
            return {}
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            out: Dict[int, WindowReloginPlan] = {}
            for item in raw.get("windows") or ():
                plan = WindowReloginPlan.from_dict(item)
                out[plan.win] = plan
            return out
        except Exception as exc:
            logger.warning("读取错峰重登持久化状态失败，将重建计划: %r", exc)
            return {}

    def _persist_locked(self) -> None:
        if self.state_path is None:
            return
        try:
            payload = self._snapshot_unlocked(float(self._clock()))
            _atomic_write_json(self.state_path, payload)
        except Exception as exc:
            logger.warning("持久化错峰重登计划失败: %r", exc)

    def _other_timestamps_locked(self, exclude_win: int) -> List[float]:
        return sorted(p.next_relogin_at for w, p in self._plans.items() if w != exclude_win)

    def _pick_non_colliding_time_locked(
        self,
        win: int,
        base_ts: float,
        preferred_ts: float,
        *,
        within_interval: bool = True,
    ) -> float:
        others = self._other_timestamps_locked(win)
        min_gap = self.min_stagger_s

        def _is_clear(ts: float) -> bool:
            return all(abs(ts - o) >= min_gap for o in others)

        if _is_clear(preferred_ts):
            return preferred_ts

        if within_interval:
            lo = base_ts + self.min_interval_s
            hi = base_ts + self.max_interval_s
            candidates: List[float] = [lo]
            for o in others:
                if lo <= (o - min_gap) <= hi:
                    candidates.append(o - min_gap)
                if lo <= (o + min_gap) <= hi:
                    candidates.append(o + min_gap)
            valid = [c for c in candidates if lo <= c <= hi and _is_clear(c)]
            if valid:
                valid.sort(key=lambda c: (abs(c - preferred_ts), c))
                return valid[0]

        ts = preferred_ts
        for o in others:
            if abs(ts - o) < min_gap:
                ts = max(ts, o + min_gap)
        return ts

    def _build_initial_plan_locked(self, win: int, now: float) -> WindowReloginPlan:
        raw_interval = self._rng.uniform(self.min_interval_s, self.max_interval_s)
        target_ts = self._pick_non_colliding_time_locked(
            win,
            now,
            now + raw_interval,
            within_interval=True,
        )
        return WindowReloginPlan(
            win=int(win),
            interval_s=max(self.min_interval_s, target_ts - now),
            next_relogin_at=target_ts,
        )

    def _enforce_all_staggers_locked(self) -> None:
        ordered = sorted(self._plans.values(), key=lambda p: (p.next_relogin_at, p.win))
        prev_ts: Optional[float] = None
        for p in ordered:
            if prev_ts is not None and (p.next_relogin_at - prev_ts) < self.min_stagger_s:
                p.next_relogin_at = prev_ts + self.min_stagger_s
            prev_ts = p.next_relogin_at

    def ensure_window(self, win: int) -> WindowReloginPlan:
        idx = int(win)
        with self._lock:
            if idx not in self._plans:
                self._plans[idx] = self._build_initial_plan_locked(idx, float(self._clock()))
                self._persist_locked()
            return self._plans[idx]

    def evaluate_window(
        self,
        win: int,
        *,
        now: Optional[float] = None,
        screen: str = "",
        risk_stop: bool = False,
        has_active_mission: bool = False,
        blocker: str = "",
        execute_fn: Optional[Callable[[int], bool]] = None,
    ) -> Dict[str, Any]:
        """评估单窗是否到达错峰重登窗口并过安全门控；未过门控自动顺延，绝不打断战斗/排队/风控/活跃任务。"""
        idx = int(win)
        cur = float(self._clock()) if now is None else float(now)
        with self._lock:
            plan = self._plans.get(idx)
            if plan is None:
                plan = self._build_initial_plan_locked(idx, cur)
                self._plans[idx] = plan
            if cur < plan.next_relogin_at:
                return {
                    "win": idx,
                    "due": False,
                    "executed": False,
                    "deferred": False,
                    "reason": "not_due",
                    "next_relogin_at": round(plan.next_relogin_at, 3),
                }

            allowed, gate_reason = evaluate_preventive_relogin_gate(
                screen=screen,
                risk_stop=risk_stop,
                has_active_mission=has_active_mission,
                blocker=blocker,
            )
            if not allowed:
                new_ts = self._pick_non_colliding_time_locked(
                    idx,
                    cur,
                    cur + self.defer_s,
                    within_interval=False,
                )
                plan.next_relogin_at = new_ts
                plan.deferred_count += 1
                plan.last_defer_reason = gate_reason
                plan.last_status = f"deferred:{gate_reason}"
                self._persist_locked()
                return {
                    "win": idx,
                    "due": True,
                    "executed": False,
                    "deferred": True,
                    "reason": gate_reason,
                    "next_relogin_at": round(plan.next_relogin_at, 3),
                }

        # 安全门控放行：在锁外执行外部重登动作，避免阻塞其他窗口查询
        ok = True if execute_fn is None else bool(execute_fn(idx))
        with self._lock:
            plan = self._plans[idx]
            raw_interval = self._rng.uniform(self.min_interval_s, self.max_interval_s)
            next_ts = self._pick_non_colliding_time_locked(
                idx,
                cur,
                cur + raw_interval,
                within_interval=True,
            )
            plan.interval_s = max(self.min_interval_s, next_ts - cur)
            plan.next_relogin_at = next_ts
            plan.last_relogin_at = cur
            plan.last_defer_reason = ""
            if ok:
                plan.relogin_count += 1
                plan.last_status = "relogged"
            else:
                plan.last_status = "relog_failed"
            self._persist_locked()
            return {
                "win": idx,
                "due": True,
                "executed": True,
                "ok": ok,
                "deferred": False,
                "reason": "relogged" if ok else "relog_failed",
                "next_relogin_at": round(plan.next_relogin_at, 3),
            }

    def _snapshot_unlocked(self, now: float) -> Dict[str, Any]:
        entries = [self._plans[w].to_dict(now=now) for w in sorted(self._plans)]
        ordered_ts = sorted(p.next_relogin_at for p in self._plans.values())
        min_gap_s: Optional[float] = None
        if len(ordered_ts) >= 2:
            min_gap_s = min(ordered_ts[i + 1] - ordered_ts[i] for i in range(len(ordered_ts) - 1))
        next_due = min(self._plans.values(), key=lambda p: (p.next_relogin_at, p.win)) if self._plans else None
        due_wins = sorted(w for w, p in self._plans.items() if now >= p.next_relogin_at)
        return {
            "enabled": True,
            "min_interval_min": round(self.min_interval_s / 60.0, 1),
            "max_interval_min": round(self.max_interval_s / 60.0, 1),
            "min_stagger_min": round(self.min_stagger_s / 60.0, 1),
            "min_gap_minutes": round(min_gap_s / 60.0, 2) if min_gap_s is not None else None,
            "due_count": len(due_wins),
            "due_wins": due_wins,
            "next_due_win": next_due.win if next_due is not None else None,
            "next_due_at": round(next_due.next_relogin_at, 3) if next_due is not None else None,
            "next_due_cst": _format_cst_ts(next_due.next_relogin_at) if next_due is not None else None,
            "windows": entries,
        }

    def snapshot(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        cur = float(self._clock()) if now is None else float(now)
        with self._lock:
            return self._snapshot_unlocked(cur)


@dataclass
class InstanceHealth:
    win: int
    serial: str
    state: str = "healthy"  # healthy | degraded | dead
    game_pid: int = 0
    consecutive_failures: int = 0
    app_restarts: int = 0
    container_restarts: int = 0
    last_action: str = "none"
    last_error: str = ""
    checked_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "win": self.win,
            "serial": self.serial,
            "state": self.state,
            "game_pid": self.game_pid,
            "consecutive_failures": self.consecutive_failures,
            "app_restarts": self.app_restarts,
            "container_restarts": self.container_restarts,
            "last_action": self.last_action,
            "last_error": self.last_error,
            "checked_at": round(self.checked_at, 3),
        }


def _default_restart_app(dev: Any) -> bool:
    try:
        dev._adb("shell", "am", "force-stop", DEFAULT_PACKAGE, timeout=6.0)
        dev._adb("shell", "am", "start", "-n", LAUNCHER_ACTIVITY, timeout=8.0)
        return True
    except Exception as exc:
        logger.warning("重启游戏 App 失败 (win=%s): %r", dev.index, exc)
        return False


def _default_restart_container(win: int) -> bool:
    """L-044/L-092: 严禁裸调 podman restart（不清空 props 目录会令 redroid init 触发 SIGSEGV 139），必须走 restart-one 清 props 并重连 ADB。"""
    try:
        if _REDROID_SCRIPT.exists():
            subprocess.run(
                ["bash", str(_REDROID_SCRIPT), "restart-one", str(int(win))],
                check=True,
                capture_output=True,
                timeout=90.0,
            )
            return True
        name = f"android-rd{int(win)}"
        props = f"/var/lib/redroid/props-{name}"
        port = 5556 + int(win)
        subprocess.run(["sudo", "-n", "podman", "stop", "-t", "5", name], check=False, capture_output=True, timeout=15.0)
        subprocess.run(["sudo", "-n", "rm", "-rf", props], check=True, capture_output=True, timeout=10.0)
        subprocess.run(["sudo", "-n", "mkdir", "-p", props], check=True, capture_output=True, timeout=10.0)
        subprocess.run(["sudo", "-n", "podman", "start", name], check=True, capture_output=True, timeout=30.0)
        subprocess.run(["adb", "connect", f"127.0.0.1:{port}"], check=False, capture_output=True, timeout=10.0)
        return True
    except Exception as exc:
        logger.warning("Failed to safely restart container android-rd%s: %r", win, exc)
        return False


class DeviceSupervisor:
    """无侵入健康巡检与自愈管理器（按实例独立跟踪状态）。"""

    def __init__(
        self,
        devices: Dict[int, Any],
        *,
        max_app_restarts: int = 2,
        max_container_restarts: int = 1,
        history_maxlen: int = 60,
        restart_app_fn: Optional[Callable[[Any], bool]] = None,
        restart_container_fn: Optional[Callable[[int], bool]] = None,
        relogin_state_path: Optional[Path] = None,
        relogin_seed: Optional[int] = None,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.devices = devices
        self.max_app_restarts = max(1, int(max_app_restarts))
        self.max_container_restarts = max(1, int(max_container_restarts))
        self._restart_app = restart_app_fn or _default_restart_app
        self._restart_container = restart_container_fn or _default_restart_container
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._health: Dict[int, InstanceHealth] = {
            idx: InstanceHealth(win=idx, serial=dev.serial) for idx, dev in devices.items()
        }
        self._history: Deque[Dict[str, Any]] = deque(maxlen=max(1, int(history_maxlen)))
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None
        self._watchdog_ticks = 0
        self.relogin_scheduler = StaggeredReloginScheduler(
            sorted(devices.keys()),
            state_path=relogin_state_path,
            seed=relogin_seed,
            clock_fn=clock_fn,
        )

    def check_one(self, win: int, *, heal: bool = True) -> InstanceHealth:
        dev = self.devices[win]
        try:
            pid = int(dev.pidof())
            probe_err = ""
        except Exception as exc:
            pid = 0
            probe_err = str(exc)

        action_to_run = ""
        with self._lock:
            h = self._health.setdefault(win, InstanceHealth(win=win, serial=dev.serial))
            h.checked_at = time.time()
            h.game_pid = pid
            if pid > 0:
                h.state = "healthy"
                h.consecutive_failures = 0
                h.app_restarts = 0
                h.container_restarts = 0
                h.last_error = ""
                h.last_action = "ok"
                return h

            if probe_err:
                h.last_error = probe_err
            h.consecutive_failures += 1
            if not heal:
                h.state = "degraded"
                h.last_action = "probe_only"
                return h

            if h.app_restarts < self.max_app_restarts:
                h.app_restarts += 1
                h.state = "degraded"
                action_to_run = "restart_app"
            elif h.container_restarts < self.max_container_restarts:
                h.container_restarts += 1
                h.state = "degraded"
                action_to_run = "restart_container"
            else:
                h.state = "dead"
                h.last_action = "marked_dead_for_degrade"
                return h

        if action_to_run == "restart_app":
            ok = self._restart_app(dev)
            with self._lock:
                h.last_action = "restart_app" if ok else "restart_app_failed"
                return h

        ok = self._restart_container(win)
        with self._lock:
            h.last_action = "restart_container" if ok else "restart_container_failed"
            return h

    def check_all(self, *, heal: bool = False) -> Dict[str, Any]:
        keys = sorted(self.devices.keys())
        if len(keys) <= 1:
            entries = [self.check_one(idx, heal=heal).to_dict() for idx in keys]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(keys)) as pool:
                futs = [pool.submit(self.check_one, idx, heal=heal) for idx in keys]
                entries = [f.result().to_dict() for f in futs]
        dead_wins = [e["win"] for e in entries if e["state"] == "dead"]
        degraded_wins = [e["win"] for e in entries if e["state"] == "degraded"]
        healthy_count = sum(1 for e in entries if e["state"] == "healthy")
        summary = {
            "ts": round(time.time(), 3),
            "healthy_count": healthy_count,
            "degraded_wins": degraded_wins,
            "dead_wins": dead_wins,
        }
        with self._lock:
            self._history.append(summary)
        return {
            "ok": len(dead_wins) == 0,
            "healthy_count": healthy_count,
            "degraded_wins": degraded_wins,
            "dead_wins": dead_wins,
            "instances": entries,
            "preventive_relogin": self.relogin_schedule_snapshot(),
        }

    def relogin_schedule_snapshot(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        """暴露防静默假死错峰预防性重登调度表供 /v1/health、/v1/world 与 patrol_check.py 巡检。"""
        return self.relogin_scheduler.snapshot(now=now)

    def check_preventive_relogin(
        self,
        *,
        window_states: Optional[Mapping[int, Mapping[str, Any]]] = None,
        active_mission_wins: Optional[Sequence[int]] = None,
        execute: bool = False,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """按 GAME-RULES §10 安全门控巡检各窗预防性重登；非战斗/非排队/无风控/无活跃任务才允许执行，否则顺延。"""
        cur = float(self._clock()) if now is None else float(now)
        busy = {int(w) for w in (active_mission_wins or ())}
        results: List[Dict[str, Any]] = []
        exec_fn: Optional[Callable[[int], bool]] = None
        if execute:
            def _do_relog(w_idx: int) -> bool:
                dev = self.devices[w_idx]
                ok = bool(self._restart_app(dev))
                with self._lock:
                    h = self._health.setdefault(w_idx, InstanceHealth(win=w_idx, serial=dev.serial))
                    h.checked_at = cur
                    h.last_action = "preventive_relogin_restart_app" if ok else "preventive_relogin_failed"
                    self._history.append(
                        {
                            "ts": round(cur, 3),
                            "win": w_idx,
                            "action": h.last_action,
                            "ok": ok,
                        }
                    )
                return ok
            exec_fn = _do_relog

        for w in sorted(self.devices.keys()):
            st = (window_states or {}).get(w) or (window_states or {}).get(str(w)) or {}  # type: ignore[call-overload]
            if not execute:
                # 仅评估门控与是否到期，不触发实际重启
                plan = self.relogin_scheduler.ensure_window(w)
                due = cur >= plan.next_relogin_at
                allowed, gate_reason = evaluate_preventive_relogin_gate(
                    screen=str(st.get("screen") or ""),
                    risk_stop=bool(st.get("risk_stop", False)),
                    has_active_mission=(w in busy or bool(st.get("has_active_mission", False))),
                    blocker=str(st.get("blocker") or ""),
                )
                results.append(
                    {
                        "win": w,
                        "due": due,
                        "executed": False,
                        "allowed": allowed,
                        "reason": gate_reason if due else "not_due",
                        "next_relogin_at": round(plan.next_relogin_at, 3),
                    }
                )
            else:
                res = self.relogin_scheduler.evaluate_window(
                    w,
                    now=cur,
                    screen=str(st.get("screen") or ""),
                    risk_stop=bool(st.get("risk_stop", False)),
                    has_active_mission=(w in busy or bool(st.get("has_active_mission", False))),
                    blocker=str(st.get("blocker") or ""),
                    execute_fn=exec_fn,
                )
                results.append(res)

        return {
            "ok": True,
            "execute": bool(execute),
            "results": results,
            "schedule": self.relogin_schedule_snapshot(now=cur),
        }

    def run_due_preventive_relogins(
        self,
        *,
        window_states: Optional[Mapping[int, Mapping[str, Any]]] = None,
        active_mission_wins: Optional[Sequence[int]] = None,
        dry_run: bool = False,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """预防性错峰重登执行闭环：按单窗串行安全触发已到期且通过四重门控的窗口，复用 recover_silent_disconnect 安全链路。"""
        cur = float(self._clock()) if now is None else float(now)
        busy = {int(w) for w in (active_mission_wins or ())}
        snap_before = self.relogin_schedule_snapshot(now=cur)
        # 按计划到期时间串行排序处理，严禁多窗并发重登
        ordered_wins = [
            int(item["win"])
            for item in sorted(
                snap_before["windows"],
                key=lambda x: (float(x["next_relogin_at"]), int(x["win"])),
            )
            if int(item["win"]) in self.devices
        ]

        results: List[Dict[str, Any]] = []
        due_wins: List[int] = []
        eligible_wins: List[int] = []
        executed_wins: List[int] = []
        deferred_wins: List[int] = []

        def _serial_recover(w_idx: int) -> bool:
            rec_res = self.recover_silent_disconnect(w_idx)
            ok = bool(rec_res.get("ok"))
            with self._lock:
                h = self._health.get(w_idx)
                if h is not None:
                    h.checked_at = cur
                    h.last_action = "preventive_relogin_ok" if ok else "preventive_relogin_failed"
                self._history.append(
                    {
                        "ts": round(cur, 3),
                        "win": w_idx,
                        "action": "preventive_relogin_ok" if ok else "preventive_relogin_failed",
                        "ok": ok,
                    }
                )
            return ok

        for w in ordered_wins:
            st = (window_states or {}).get(w) or (window_states or {}).get(str(w)) or {}  # type: ignore[call-overload]
            screen = str(st.get("screen") or "")
            risk_stop = bool(st.get("risk_stop", False))
            has_active = (w in busy) or bool(st.get("has_active_mission", False))
            blocker = str(st.get("blocker") or "")

            plan = self.relogin_scheduler.ensure_window(w)
            is_due = cur >= plan.next_relogin_at
            if not is_due:
                results.append(
                    {
                        "win": w,
                        "due": False,
                        "allowed": True,
                        "executed": False,
                        "deferred": False,
                        "deferred_reason": "",
                        "reason": "not_due",
                        "next_relogin_at": round(plan.next_relogin_at, 3),
                    }
                )
                continue

            due_wins.append(w)
            if dry_run:
                allowed, gate_reason = evaluate_preventive_relogin_gate(
                    screen=screen,
                    risk_stop=risk_stop,
                    has_active_mission=has_active,
                    blocker=blocker,
                )
                if allowed:
                    eligible_wins.append(w)
                else:
                    deferred_wins.append(w)
                results.append(
                    {
                        "win": w,
                        "due": True,
                        "allowed": allowed,
                        "would_execute": allowed,
                        "executed": False,
                        "deferred": not allowed,
                        "deferred_reason": "" if allowed else gate_reason,
                        "reason": "dry_run_eligible" if allowed else gate_reason,
                        "next_relogin_at": round(plan.next_relogin_at, 3),
                    }
                )
                continue

            ev = self.relogin_scheduler.evaluate_window(
                w,
                now=cur,
                screen=screen,
                risk_stop=risk_stop,
                has_active_mission=has_active,
                blocker=blocker,
                execute_fn=_serial_recover,
            )
            ev["deferred_reason"] = str(ev.get("reason") or "") if ev.get("deferred") else ""
            if ev.get("executed"):
                eligible_wins.append(w)
                if ev.get("ok"):
                    executed_wins.append(w)
            elif ev.get("deferred"):
                deferred_wins.append(w)
            results.append(ev)

        return {
            "ok": True,
            "dry_run": bool(dry_run),
            "due_wins": due_wins,
            "eligible_wins": eligible_wins,
            "executed_wins": executed_wins,
            "deferred_wins": deferred_wins,
            "results": results,
            "schedule": self.relogin_schedule_snapshot(now=cur),
        }

    def history_snapshot(self, limit: int = 20) -> Dict[str, Any]:
        with self._lock:
            items = list(self._history)[-max(1, int(limit)) :]
            ticks = self._watchdog_ticks
            running = bool(self._watchdog_thread and self._watchdog_thread.is_alive())
        return {
            "watchdog_running": running,
            "watchdog_ticks": ticks,
            "history": items,
        }

    def recover_silent_disconnect(self, win: int) -> Dict[str, Any]:
        """L-175: 针对进程存活但业务断线的静默掉线（空背包/空活动卡），执行 force-stop + 重启 App 并记录自愈轨迹。"""
        idx = int(win)
        if idx not in self.devices:
            raise KeyError(f"未知设备索引: {idx}")
        dev = self.devices[idx]
        ok = bool(self._restart_app(dev))
        with self._lock:
            h = self._health.setdefault(idx, InstanceHealth(win=idx, serial=dev.serial))
            h.checked_at = time.time()
            h.last_action = "silent_disconnect_restart_app" if ok else "silent_disconnect_restart_failed"
            self._history.append(
                {
                    "ts": round(time.time(), 3),
                    "win": idx,
                    "action": h.last_action,
                    "ok": ok,
                }
            )
        return {"ok": ok, "win": idx, "action": "silent_disconnect_restart_app"}

    def start_watchdog(self, *, interval_s: float = 30.0, heal: bool = False) -> None:
        """启动轻量后台健康巡检线程（默认只探测不主动重启未启用容器）。"""
        step_s = max(0.05, float(interval_s))
        with self._lock:
            if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
                return
            self._watchdog_stop.clear()

            def _loop() -> None:
                while not self._watchdog_stop.is_set():
                    try:
                        self.check_all(heal=heal)
                        with self._lock:
                            self._watchdog_ticks += 1
                    except Exception as exc:
                        logger.warning("Supervisor 看门狗巡检异常: %r", exc)
                    if self._watchdog_stop.wait(step_s):
                        break

            t = threading.Thread(target=_loop, name="mhx-supervisor-watchdog", daemon=True)
            self._watchdog_thread = t
            t.start()

    def stop_watchdog(self, timeout_s: float = 1.0) -> None:
        self._watchdog_stop.set()
        t = self._watchdog_thread
        if t is not None and t.is_alive():
            t.join(timeout=max(0.05, float(timeout_s)))
        self._watchdog_thread = None
