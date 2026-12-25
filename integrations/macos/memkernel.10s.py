#!/usr/bin/env python3
"""SwiftBar / xbar macOS menu bar plugin for MemKernel-Mac.

Zero-wake design: reads ~/.cache/memkernel/daemon_state.json and verifies PID liveness via
os.kill(pid, 0) without touching daemon.sock, so polling every 10s never wakes an idle-unloaded
or launchd-sleeping Metal daemon.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

CACHE_DIR = Path.home() / ".cache" / "memkernel"
STATE_FILE = CACHE_DIR / "daemon_state.json"
READABLE_DIR = CACHE_DIR / "readable"
MK_MEM = shutil.which("mk-mem") or str(Path.home() / ".local" / "bin" / "mk-mem")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main() -> None:
    state = {}
    if STATE_FILE.is_file():
        try:
            state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            state = {}

    pid = int(state.get("pid") or 0)
    alive = _pid_alive(pid)
    model_state = str(state.get("model_state") or "stopped") if alive else "sleeping"
    rss_mb = float(state.get("rss_mb") or 0.0) if alive else 0.0
    scopes = state.get("loaded_scopes") or {}
    recent = state.get("recent_writes") or []

    max_pressure = 0.0
    for info in scopes.values():
        max_pressure = max(max_pressure, float(info.get("pressure") or 0.0))

    if model_state == "hot":
        badge = f"MK {max_pressure * 100:.0f}% | color=#10B981"
    elif model_state == "idle_unloaded":
        badge = "MK Idle | color=#3B82F6"
    else:
        badge = "MK Off | color=#6B7280"

    print(badge)
    print("---")
    print(f"Daemon: {model_state} (PID {pid if alive else '-'}, RSS {rss_mb:.0f} MiB)")
    if state.get("updated_at"):
        print(f"Updated: {state['updated_at']} | size=11")
    print("---")

    if scopes:
        print("Loaded Scopes:")
        for name, info in sorted(scopes.items()):
            pct = float(info.get("pressure") or 0.0) * 100.0
            cnt = int(info.get("active_items") or 0)
            md = info.get("readable") or ""
            if md and Path(md).is_file():
                print(f"-- {name}: {pct:.1f}% ({cnt} active) | bash=/usr/bin/open param1={md} terminal=false")
            else:
                print(f"-- {name}: {pct:.1f}% ({cnt} active)")
    else:
        print("Loaded Scopes: none (loaded on demand)")

    if recent:
        print("---")
        print("Recent Writes:")
        for row in recent[:5]:
            preview = str(row.get("preview") or "").replace("|", "/")[:64]
            print(f"-- [{row.get('ts', '')}] #{row.get('item_id', '')} [{row.get('src', '')}/{row.get('tier', '')}] {preview} | size=11")

    print("---")
    print(f"Unload Metal Weights (Reclaim RAM) | bash={MK_MEM} param1=daemon param2=unload terminal=false refresh=true")
    print(f"Export Readable Markdown | bash={MK_MEM} param1=export terminal=false refresh=true")
    if READABLE_DIR.is_dir():
        print(f"Open Readable Folder | bash=/usr/bin/open param1={READABLE_DIR} terminal=false")
    print(f"Daemon Status (Terminal) | bash={MK_MEM} param1=daemon param2=status terminal=true")


if __name__ == "__main__":
    main()
