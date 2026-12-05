"""Thin task-level CLI contract for LLM / Grok agent orchestration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mhx.profile.loader import lint_profile, load_profile

DEFAULT_PROFILE = Path(__file__).resolve().parent.parent / "profiles" / "example_1280x720"


def cmd_lint_profile(profile_dir: Path) -> int:
    profile = load_profile(profile_dir)
    errors = lint_profile(profile)
    payload = {
        "profile": profile.name,
        "ref_size": list(profile.ref_size),
        "screens": sorted(profile.screens.keys()),
        "nav_edges": len(profile.nav_edges),
        "errors": errors,
        "ok": len(errors) == 0,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if not errors else 1


def cmd_nav_plan(profile_dir: Path, src: str, dst: str) -> int:
    profile = load_profile(profile_dir)
    path = profile.find_nav_path(src, dst)
    payload = {
        "src": src,
        "dst": dst,
        "reachable": path is not None,
        "steps": [
            {"from": e.src, "to": e.dst, "via": e.control, "timeout_s": e.timeout_s}
            for e in (path or [])
        ],
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if path is not None else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mhx",
        description="MHX — Multi-Instance Android GUI Agent & Orchestration Runtime CLI",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=DEFAULT_PROFILE,
        help="Path to declarative UI profile directory",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("lint-profile", help="Validate declarative UI profile YAML & safety rails")

    p_nav = sub.add_parser("nav-plan", help="Compute shortest BFS UI navigation path")
    p_nav.add_argument("src", help="Source screen ID")
    p_nav.add_argument("dst", help="Target screen ID")

    args = parser.parse_args(argv)
    if args.command == "lint-profile":
        return cmd_lint_profile(args.profile)
    if args.command == "nav-plan":
        return cmd_nav_plan(args.profile, args.src, args.dst)
    return 1


if __name__ == "__main__":
    sys.exit(main())
