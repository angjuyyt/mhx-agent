"""L1 操作级状态-动作有向图（Operation-Level State-Action DAG）。

职责：
1. 从 Profile 目录加载声明式 `op_graph.yaml`（零硬编码坐标，所有控件引用均受静态 lint 校验）。
2. 提供确定性响应式匹配 `match_reactive_edge(obs, profile)`：例如检测到 `cutscene + 手动/自动` 时
   必然命中 `cutscene_arrow_skip`（点右上角 `>>` 箭头跳过），弹出确认框则必命中 `cutscene_confirm_skip`。
3. 提供目标驱动的 L1 操作子图动态规划 `plan_op_dag(goal_op, current_screen, profile, obs)`：
   自动根据当前界面前置清理/跳过边 + BFS 面板导航边 + 目标操作子图，输出严格的 `executed / planned` 结构。
4. 维护线程安全的每窗 L1 操作轨迹环缓冲 `OpTraceStore`，供 `/v1/op_graph` 与 `/ui` 实时展示。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import yaml

from mhx.perceive.classify import Observation, locate_control
from mhx.profile.loader import UiProfile

DEFAULT_OP_GRAPH_PATH = (
    Path(__file__).resolve().parents[2] / "kb" / "profiles" / "android_1280x720" / "op_graph.yaml"
)

VALID_OP_ACTIONS = frozenset({"tap", "close_top", "open_panel"})


@dataclass(frozen=True)
class ReactiveEdge:
    id: str
    title: str
    from_screen: str
    action: str  # tap | close_top
    control: Optional[str] = None
    guard_control: Optional[str] = None
    expected_next: Tuple[str, ...] = ()
    priority: int = 50
    sleep_s: float = 0.4
    tag: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "from_screen": self.from_screen,
            "action": self.action,
            "control": self.control,
            "guard_control": self.guard_control,
            "expected_next": list(self.expected_next),
            "priority": self.priority,
            "sleep_s": self.sleep_s,
            "tag": self.tag,
        }


@dataclass(frozen=True)
class OpStep:
    id: str
    title: str
    screen: str
    action: str  # tap | open_panel | close_top
    control: Optional[str] = None
    guard_control: Optional[str] = None
    target_screen: Optional[str] = None
    deps: Tuple[str, ...] = ()
    optional: bool = False
    expected_next: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "screen": self.screen,
            "action": self.action,
            "control": self.control,
            "guard_control": self.guard_control,
            "target_screen": self.target_screen,
            "deps": list(self.deps),
            "optional": self.optional,
            "expected_next": list(self.expected_next),
        }


@dataclass(frozen=True)
class OpSubgraph:
    id: str
    title: str
    steps: Tuple[OpStep, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass
class OpTraceRecord:
    ts: float
    win: int
    edge_id: str
    title: str
    from_screen: str
    action: str
    control: Optional[str] = None
    to_screen: Optional[str] = None
    ok: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ts": round(self.ts, 3),
            "win": self.win,
            "edge_id": self.edge_id,
            "title": self.title,
            "from_screen": self.from_screen,
            "action": self.action,
            "control": self.control,
            "to_screen": self.to_screen,
            "ok": self.ok,
        }


@dataclass
class OpGraph:
    version: int
    reactive_edges: Tuple[ReactiveEdge, ...]
    subgraphs: Dict[str, OpSubgraph]
    source_path: Optional[Path] = None
    _by_screen: Dict[str, Tuple[ReactiveEdge, ...]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        grouped: Dict[str, List[ReactiveEdge]] = {}
        for edge in self.reactive_edges:
            grouped.setdefault(edge.from_screen, []).append(edge)
        self._by_screen = {
            scr: tuple(sorted(edges, key=lambda e: (-e.priority, e.id)))
            for scr, edges in grouped.items()
        }

    def edges_for_screen(self, screen: str) -> Tuple[ReactiveEdge, ...]:
        return self._by_screen.get(screen, ())

    def match_reactive_edge(
        self,
        obs: Observation,
        profile: UiProfile,
    ) -> Optional[Tuple[ReactiveEdge, Optional[Tuple[int, int, int, int]]]]:
        """根据当前观测画面，按优先级确定性匹配第一条命中的 L1 响应式操作边。"""
        candidates = self.edges_for_screen(obs.screen)
        for edge in candidates:
            if edge.guard_control:
                guard_box = locate_control(
                    profile,
                    edge.guard_control,
                    ocr_words=obs.ocr_words,
                    frame_size=obs.frame_size,
                )
                if guard_box is None:
                    continue
            if edge.action == "tap":
                if not edge.control:
                    continue
                target_box = locate_control(
                    profile,
                    edge.control,
                    ocr_words=obs.ocr_words,
                    frame_size=obs.frame_size,
                )
                if target_box is None:
                    continue
                return edge, target_box
            return edge, None
        return None

    def plan_op_dag(
        self,
        goal_op: str,
        current_screen: str,
        profile: UiProfile,
        *,
        obs: Optional[Observation] = None,
    ) -> Dict[str, Any]:
        """按目标操作与当前界面动态编译一条 L1 操作级 DAG（自动前置清理/跳过边）。"""
        if goal_op not in self.subgraphs:
            raise KeyError(f"未知 L1 操作子图: {goal_op}，可选: {sorted(self.subgraphs)}")
        sg = self.subgraphs[goal_op]
        planned: List[Dict[str, Any]] = []
        prefix_id: Optional[str] = None

        # 若当前画面存在确定性响应式边且并非目标子图起点界面（且尚未在首步 open_panel 目标面板内），自动前置清理/跳过边
        first_screen = sg.steps[0].screen if sg.steps else "main_ui"
        already_in_target_panel = bool(
            sg.steps and sg.steps[0].action == "open_panel" and sg.steps[0].target_screen == current_screen
        )
        if current_screen and current_screen != first_screen and not already_in_target_panel:
            matched_edge: Optional[ReactiveEdge] = None
            if obs is not None and obs.screen == current_screen:
                m = self.match_reactive_edge(obs, profile)
                if m is not None:
                    matched_edge = m[0]
            elif self.edges_for_screen(current_screen):
                matched_edge = self.edges_for_screen(current_screen)[0]

            if matched_edge is not None:
                prefix_id = f"pre_{matched_edge.id}"
                planned.append(
                    {
                        "id": prefix_id,
                        "title": f"[前置] {matched_edge.title}",
                        "screen": matched_edge.from_screen,
                        "action": matched_edge.action,
                        "control": matched_edge.control,
                        "deps": [],
                        "origin": "reactive_prefix",
                        "expected_next": list(matched_edge.expected_next),
                    }
                )
            elif first_screen == "main_ui" and current_screen in profile.screens:
                prefix_id = f"pre_close_{current_screen}"
                planned.append(
                    {
                        "id": prefix_id,
                        "title": f"[前置] 关闭 {current_screen} 返回主界面",
                        "screen": current_screen,
                        "action": "close_top",
                        "control": None,
                        "deps": [],
                        "origin": "nav_prefix",
                        "expected_next": ["main_ui"],
                    }
                )

        # 拼接目标子图步骤（若已在目标面板内，跳过冗余的 open_panel 步）
        skipped_ids: set[str] = set()
        for step in sg.steps:
            if step.action == "open_panel" and step.target_screen == current_screen:
                skipped_ids.add(step.id)
                continue
            deps = [d for d in step.deps if d not in skipped_ids]
            if not deps and prefix_id is not None:
                deps = [prefix_id]
            planned.append(
                {
                    **step.to_dict(),
                    "deps": deps,
                    "origin": "subgraph",
                }
            )

        return {
            "goal_op": goal_op,
            "title": sg.title,
            "current_screen": current_screen,
            "executed": [],
            "planned": planned,
            "total_steps": len(planned),
        }

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "reactive_edges_count": len(self.reactive_edges),
            "subgraphs_count": len(self.subgraphs),
            "reactive_edges": [e.to_dict() for e in self.reactive_edges],
            "subgraphs": {k: v.to_dict() for k, v in self.subgraphs.items()},
        }


class OpTraceStore:
    """每窗 L1 操作级执行轨迹环缓冲（线程安全，供 /v1/op_graph 与 /ui 展示已执行操作边）。"""

    def __init__(self, maxlen_per_win: int = 30) -> None:
        self._lock = threading.Lock()
        self._maxlen = max(5, int(maxlen_per_win))
        self._by_win: Dict[int, Deque[OpTraceRecord]] = {}

    def record(self, rec: OpTraceRecord) -> None:
        with self._lock:
            buf = self._by_win.setdefault(int(rec.win), deque(maxlen=self._maxlen))
            buf.append(rec)

    def recent(self, win: Optional[int] = None, limit: int = 15) -> List[Dict[str, Any]]:
        with self._lock:
            if win is not None:
                buf = self._by_win.get(int(win))
                if not buf:
                    return []
                return [r.to_dict() for r in list(buf)[-limit:]]
            merged: List[OpTraceRecord] = []
            for buf in self._by_win.values():
                merged.extend(buf)
            merged.sort(key=lambda r: r.ts)
            return [r.to_dict() for r in merged[-limit:]]


_DEFAULT_GRAPH_LOCK = threading.Lock()
_DEFAULT_GRAPH_CACHE: Optional[Tuple[float, OpGraph]] = None


def load_op_graph(path: Path | str = DEFAULT_OP_GRAPH_PATH) -> OpGraph:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    version = int(raw.get("version", 1))
    edges: List[ReactiveEdge] = []
    for item in raw.get("reactive_edges", []) or []:
        edges.append(
            ReactiveEdge(
                id=str(item["id"]),
                title=str(item.get("title", item["id"])),
                from_screen=str(item["from_screen"]),
                action=str(item["action"]),
                control=str(item["control"]) if item.get("control") else None,
                guard_control=str(item["guard_control"]) if item.get("guard_control") else None,
                expected_next=tuple(str(x) for x in (item.get("expected_next") or ())),
                priority=int(item.get("priority", 50)),
                sleep_s=float(item.get("sleep_s", 0.4)),
                tag=str(item["tag"]) if item.get("tag") else None,
            )
        )

    subgraphs: Dict[str, OpSubgraph] = {}
    for sg_id, sg_raw in (raw.get("subgraphs", {}) or {}).items():
        steps: List[OpStep] = []
        for st in sg_raw.get("steps", []) or []:
            steps.append(
                OpStep(
                    id=str(st["id"]),
                    title=str(st.get("title", st["id"])),
                    screen=str(st["screen"]),
                    action=str(st["action"]),
                    control=str(st["control"]) if st.get("control") else None,
                    guard_control=str(st["guard_control"]) if st.get("guard_control") else None,
                    target_screen=str(st["target_screen"]) if st.get("target_screen") else None,
                    deps=tuple(str(d) for d in (st.get("deps") or ())),
                    optional=bool(st.get("optional", False)),
                    expected_next=tuple(str(x) for x in (st.get("expected_next") or ())),
                )
            )
        subgraphs[str(sg_id)] = OpSubgraph(
            id=str(sg_id),
            title=str(sg_raw.get("title", sg_id)),
            steps=tuple(steps),
        )

    return OpGraph(
        version=version,
        reactive_edges=tuple(edges),
        subgraphs=subgraphs,
        source_path=p,
    )


def get_default_op_graph(profile_dir: Optional[Path] = None) -> OpGraph:
    """按文件 mtime 缓存加载默认 L1 操作图，Profile 热重载或 YAML 更新后自动生效。"""
    global _DEFAULT_GRAPH_CACHE
    path = (Path(profile_dir) / "op_graph.yaml") if profile_dir is not None else DEFAULT_OP_GRAPH_PATH
    mtime = path.stat().st_mtime if path.exists() else 0.0
    with _DEFAULT_GRAPH_LOCK:
        if (
            _DEFAULT_GRAPH_CACHE is not None
            and _DEFAULT_GRAPH_CACHE[1].source_path == path
            and _DEFAULT_GRAPH_CACHE[0] == mtime
        ):
            return _DEFAULT_GRAPH_CACHE[1]
        graph = load_op_graph(path)
        _DEFAULT_GRAPH_CACHE = (mtime, graph)
        return graph


def _check_control_ref(profile: UiProfile, ref: str, ctx: str, errors: List[str]) -> None:
    if "." not in ref:
        errors.append(f"{ctx}: 控件引用 '{ref}' 必须使用 screen.control 全限定名")
        return
    scr, cname = ref.split(".", 1)
    if scr not in profile.screens:
        errors.append(f"{ctx}: 控件引用 '{ref}' 指向未知界面 '{scr}'")
        return
    if cname not in profile.screens[scr].controls:
        errors.append(f"{ctx}: 控件引用 '{ref}' 在界面 '{scr}' 中不存在")


def _kahn_check_steps(sg_id: str, steps: Sequence[OpStep], errors: List[str]) -> None:
    by_id: Dict[str, OpStep] = {}
    for st in steps:
        if st.id in by_id:
            errors.append(f"subgraph[{sg_id}]: 重复步骤 id '{st.id}'")
        by_id[st.id] = st
    indeg: Dict[str, int] = {sid: 0 for sid in by_id}
    adj: Dict[str, List[str]] = {sid: [] for sid in by_id}
    for st in steps:
        for dep in st.deps:
            if dep not in by_id:
                errors.append(f"subgraph[{sg_id}].{st.id}: 依赖未知步骤 '{dep}'")
            else:
                adj[dep].append(st.id)
                indeg[st.id] += 1
    q = deque([sid for sid, d in indeg.items() if d == 0])
    visited = 0
    while q:
        cur = q.popleft()
        visited += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    if visited != len(by_id):
        errors.append(f"subgraph[{sg_id}]: 检测到环依赖，不是合法 DAG")


def lint_op_graph(graph: OpGraph, profile: UiProfile) -> List[str]:
    """静态校验 L1 操作级 DAG：所有界面/控件引用真实存在，子图严格无环。"""
    errors: List[str] = []
    seen_edge_ids: set[str] = set()
    for edge in graph.reactive_edges:
        ctx = f"reactive_edge[{edge.id}]"
        if edge.id in seen_edge_ids:
            errors.append(f"{ctx}: 重复的 edge id")
        seen_edge_ids.add(edge.id)
        if edge.from_screen not in profile.screens:
            errors.append(f"{ctx}: 未知源界面 '{edge.from_screen}'")
        if edge.action not in ("tap", "close_top"):
            errors.append(f"{ctx}: 不支持的响应式动作 '{edge.action}'")
        if edge.action == "tap":
            if not edge.control:
                errors.append(f"{ctx}: tap 动作缺少 control")
            else:
                _check_control_ref(profile, edge.control, ctx, errors)
        if edge.guard_control:
            _check_control_ref(profile, edge.guard_control, ctx, errors)
        for nxt in edge.expected_next:
            if nxt not in profile.screens:
                errors.append(f"{ctx}: expected_next 含未知界面 '{nxt}'")

    for sg_id, sg in graph.subgraphs.items():
        if not sg.steps:
            errors.append(f"subgraph[{sg_id}]: 步骤列表不能为空")
        _kahn_check_steps(sg_id, sg.steps, errors)
        for st in sg.steps:
            ctx = f"subgraph[{sg_id}].{st.id}"
            if st.screen not in profile.screens:
                errors.append(f"{ctx}: 未知界面 '{st.screen}'")
            if st.action not in VALID_OP_ACTIONS:
                errors.append(f"{ctx}: 不支持的动作 '{st.action}'")
            if st.action == "tap":
                if not st.control:
                    errors.append(f"{ctx}: tap 动作缺少 control")
                else:
                    _check_control_ref(profile, st.control, ctx, errors)
            if st.action == "open_panel":
                if not st.target_screen or st.target_screen not in profile.screens:
                    errors.append(f"{ctx}: open_panel 目标界面 '{st.target_screen}' 无效")
            if st.guard_control:
                _check_control_ref(profile, st.guard_control, ctx, errors)
            for nxt in st.expected_next:
                if nxt not in profile.screens:
                    errors.append(f"{ctx}: expected_next 含未知界面 '{nxt}'")
    return errors
