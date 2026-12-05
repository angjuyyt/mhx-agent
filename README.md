# MHX — Multi-Instance Android GUI Agent & Orchestration Runtime

[![CI](https://github.com/angjuyyt/mhx-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/angjuyyt/mhx-agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

**MHX** is a Linux-native, low-latency Android GUI Agent runtime and declarative visual automation framework designed for long-horizon, multi-device mobile workflows (automated QA, parallel app testing, and LLM/VLM-driven UI orchestration).

Built for running **5+ isolated Android 13 containers (`redroid`)** concurrently on a single Linux host with GPU acceleration, MHX decouples high-level LLM reasoning (such as **Grok**) from deterministic, zero-hardcoded-coordinate UI execution.

---

## Architecture

```mermaid
flowchart LR
    LLM["LLM Orchestrator<br/>(Grok CLI / Grok API)"] -->|Task-level CLI Contract| CLI["mhx CLI & Engine"]
    CLI --> OG["Declarative OpGraph<br/>& BFS Navigator"]
    CLI --> SUP["3-Tier Self-Healing<br/>Supervisor"]
    OG --> PROF["Declarative YAML UI Profiles<br/>(Anchor-Based SSOT + Linter)"]
    OG --> PERC["Hybrid Perception<br/>FrameSig + UIA XML + RapidOCR + VLM"]
    PERC --> DEV["Device Control Plane<br/>RAW Screencap (42ms) + scrcpy Socket"]
    SUP --> DEV
    DEV --> RD["Multi-Instance Android 13<br/>(redroid + Host GPU + Loopback ADB)"]
```

## Key Engineering Highlights

- **Low-Latency Perception & Control Plane (`mhx/device/`)**:
  - **RAW ADB `screencap`** decoded directly to NumPy BGR frames (**42.5 ms p50** single-frame, **130.6 ms** 5-way concurrent on Linux + Android 13).
  - **Pure-socket `scrcpy-server` control channel** (`POINTER_ID_GENERIC_FINGER` touch injection + ~3 ms UTF-8/CJK clipboard paste via `KEYCODE_PASTE`), with ADB `cmd input` fallback.
  - **Humanized touch trajectories** (`Humanizer`) bounded strictly inside resolved target bounding boxes.
- **Declarative UI Profile & BFS Navigation Graph (`mhx/profile/`)**:
  - **Zero hardcoded coordinates in code**: all ROIs, controls, and screen transitions live in YAML profiles with corner/center anchors (`tl`, `tr`, `bl`, `br`, `center`) that adapt across aspect ratios.
  - **Static profile linter (`lint_profile`)**: blocks out-of-bounds boxes, invalid anchors, unsafe `allow_back` flags on root/confirmation screens, and high-risk UI keywords (payment/account-deletion rails).
  - **Shortest-path BFS UI planner** (`UiProfile.find_nav_path`).
- **Hybrid Perception with CPU Thread Guard (`mhx/perceive/`)**:
  - Perceptual `FrameSig` change detection & `FrameBus` frame caching to skip redundant OCR/VLM calls on static screens.
  - `RapidOcrPool` with explicit ONNX thread caps to prevent multi-instance CPU thread contention, layered as `uiautomator XML -> RapidOCR -> VLM fallback`.
- **Operation Graph & 3-Tier Self-Healing Supervisor (`mhx/engine/`)**:
  - Declarative `OpGraph` with Kahn topological validation (`lint_op_graph`), reactive popup dismissal edges, and structured execution traces (`OpTraceStore`).
  - `DeviceSupervisor` tracks per-instance health independently (zero global locks) and escalates human-in-the-loop gates (CAPTCHAs, 2FA, identity verification) immediately via `needs_attention`.

---

## Building with Grok / xAI

MHX is designed around a **two-tier agent loop** powered by Grok:

1. **High-Level Task Orchestration**: Grok interacts with MHX through a thin task-level CLI contract rather than raw pixel coordinates, keeping context windows small and action plans auditable.
2. **Multimodal Fallback & Profile Synthesis**: When deterministic UIA/OCR rules encounter an unseen modal or layout shift, Grok's vision + reasoning models act as the fallback verifier and help synthesize new declarative YAML UI profiles.
3. **Agentic Development (`Grok Build`)**: Rapidly expanding regression test suites, refining `OpGraph` subgraphs, and hardening multi-container recovery paths.

---

## Quick Start

```bash
# Install in editable mode with dev dependencies
pip install -e ".[dev]"

# Validate the example declarative UI profile & safety rails
mhx lint-profile

# Compute a shortest-path BFS UI transition plan
mhx nav-plan exit_confirm settings_panel

# Run unit tests
pytest -q
```

## Project Layout

```text
mhx/
├── cli.py                 # Thin CLI entry point (lint-profile, nav-plan)
├── device/
│   ├── adb.py             # Loopback ADB, 42ms RAW screencap, UIA dump
│   ├── scrcpy.py          # Pure control-socket scrcpy protocol & CJK clipboard
│   ├── uia.py             # Android UIAutomator XML parser & node matcher
│   └── humanize.py        # Bounded touch trajectory generator
├── profile/
│   └── loader.py          # Anchor-based YAML UI profile loader, BFS & linter
├── perceive/
│   ├── frame.py           # FrameSig perceptual hash & FrameBus cache
│   ├── ocr.py             # CPU-guarded RapidOCR worker pool
│   ├── classify.py        # Declarative screen classifier & control locator
│   ├── close_x.py         # Generic modal close-button detector
│   └── hud_bars.py        # Normalized horizontal status bar extractor
└── engine/
    ├── op_graph.py        # Declarative OpGraph, Kahn DAG linter & trace store
    └── supervisor.py      # 3-tier per-instance health monitor & self-healer
profiles/
└── example_1280x720/      # Sample declarative YAML profile & nav graph
tests/
├── test_device.py         # Protocol, RAW screencap, UIA & humanizer tests
└── test_profile_and_engine.py
```

## License

MIT — see [LICENSE](LICENSE).
