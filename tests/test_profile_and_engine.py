"""Unit tests for declarative UI profiles, anchor math, BFS navigation, OpGraph, and FrameSig."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mhx.engine.op_graph import OpGraph, OpStep, OpSubgraph, lint_op_graph
from mhx.perceive.frame import FrameBus, compute_frame_sig, frame_sig_diff
from mhx.profile.loader import lint_profile, load_profile, resolve_box

EXAMPLE_PROFILE = Path(__file__).resolve().parent.parent / "profiles" / "example_1280x720"


def test_load_and_lint_example_profile() -> None:
    profile = load_profile(EXAMPLE_PROFILE)
    assert profile.name == "example_1280x720"
    assert profile.ref_size == (1280, 720)
    assert set(profile.screens.keys()) == {"home_screen", "settings_panel", "exit_confirm"}
    assert lint_profile(profile) == []


def test_anchor_box_resolution_preserves_aspect_across_resolutions() -> None:
    box = (1200, 16, 1264, 64)
    same = resolve_box(box, "tr", ref_size=(1280, 720), frame_size=(1280, 720))
    assert same == box

    # On a wider 1600x720 viewport, a top-right anchored button stays pinned to the right edge
    wider = resolve_box(box, "tr", ref_size=(1280, 720), frame_size=(1600, 720))
    assert wider[2] == 1600 - (1280 - 1264)
    assert wider[1] == 16


def test_bfs_nav_path() -> None:
    profile = load_profile(EXAMPLE_PROFILE)
    edges = profile.find_nav_path("exit_confirm", "settings_panel")
    assert edges is not None
    assert [(e.src, e.dst, e.control) for e in edges] == [
        ("exit_confirm", "home_screen", "cancel_btn"),
        ("home_screen", "settings_panel", "settings_btn"),
    ]


def test_op_graph_lint_validates_control_references() -> None:
    profile = load_profile(EXAMPLE_PROFILE)
    graph = OpGraph(
        version=1,
        reactive_edges=(),
        subgraphs={
            "open_settings": OpSubgraph(
                id="open_settings",
                title="Navigate from home_screen to settings_panel",
                steps=(
                    OpStep(
                        id="tap_settings",
                        title="Open settings panel",
                        screen="home_screen",
                        action="tap",
                        control="home_screen.settings_btn",
                        expected_next=("settings_panel",),
                    ),
                ),
            )
        },
    )
    assert lint_op_graph(graph, profile) == []


def test_frame_sig_detects_scene_change() -> None:
    black = np.zeros((72, 128, 3), dtype=np.uint8)
    white = np.full((72, 128, 3), 255, dtype=np.uint8)
    sig_a = compute_frame_sig(black)
    sig_b = compute_frame_sig(black.copy())
    sig_c = compute_frame_sig(white)
    assert frame_sig_diff(sig_a, sig_b) == 0.0
    assert frame_sig_diff(sig_a, sig_c) > 200.0

    bus = FrameBus(maxlen=2)
    rec = bus.push(0, black)
    assert bus.latest(0) == rec
