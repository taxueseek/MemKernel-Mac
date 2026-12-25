#!/usr/bin/env python3
"""Real Apple Silicon Metal A/B benchmark comparing:
- Legacy architecture: per-agent standalone Python + Metal MCP server (N x ~1.4 GB RSS, unsynchronized .npz writes)
- New architecture   : 1 shared Unix-socket Metal daemon + native 35 KB C11 shim + idle unload + CJK bi-gram BM25
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
NATIVE_SHIM = REPO_ROOT / "build" / "mac" / "memkernel-mcp"
PY_BIN = sys.executable

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import mk_mem_ctl  # noqa: E402


def _rss_mb(pid: int) -> float:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
    return round(int(out) / 1024.0, 2) if out.isdigit() else 0.0


def _rpc(p: subprocess.Popen, req: dict) -> dict | None:
    assert p.stdin and p.stdout
    p.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
    p.stdin.flush()
    return json.loads(p.stdout.readline()) if "id" in req else None


def bench_startup() -> dict:
    # Measure initialize round-trip for Python standalone vs native C11 shim -> warm daemon
    with tempfile.TemporaryDirectory(prefix="mk-", dir="/tmp") as td:
        tdir = Path(td)
        # Legacy Python standalone startup + initialize
        t0 = time.perf_counter()
        p_old = subprocess.Popen(
            [PY_BIN, str(SCRIPTS_DIR / "mcp_server.py"), "--standalone", "--snapshot", str(tdir / "old.npz"), "--backend", "cpu_hash"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        _rpc(p_old, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
        old_init_ms = (time.perf_counter() - t0) * 1000.0
        old_shim_rss = _rss_mb(p_old.pid)
        assert p_old.stdin
        p_old.stdin.close()
        p_old.wait(timeout=5)

        # New shared daemon + native C11 shim startup + initialize
        sock = tdir / "d.sock"
        daemon = subprocess.Popen(
            [
                PY_BIN, str(SCRIPTS_DIR / "mcp_daemon.py"),
                "--socket", str(sock), "--lock", str(tdir / "d.lock"),
                "--state-file", str(tdir / "state.json"),
                "--stores-dir", str(tdir / "stores"), "--readable-dir", str(tdir / "readable"),
                "--backend", "cpu_hash", "--idle-unload", "0",
            ],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        while not sock.exists():
            time.sleep(0.02)
        try:
            t1 = time.perf_counter()
            p_new = subprocess.Popen(
                [str(NATIVE_SHIM), "--socket", str(sock)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
            _rpc(p_new, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
            new_init_ms = (time.perf_counter() - t1) * 1000.0
            new_shim_rss = _rss_mb(p_new.pid)
            assert p_new.stdin
            p_new.stdin.close()
            p_new.wait(timeout=5)
        finally:
            try:
                mk_mem_ctl._daemon_rpc("memkernel/shutdown", sock_path=sock)
            except Exception:
                daemon.terminate()
            daemon.wait(timeout=5)

    return {
        "legacy_py_init_ms": round(old_init_ms, 2),
        "native_c11_init_ms": round(new_init_ms, 2),
        "init_speedup_x": round(old_init_ms / max(0.01, new_init_ms), 1),
        "legacy_py_shim_rss_mb": old_shim_rss,
        "native_c11_shim_rss_mb": new_shim_rss,
    }


def bench_real_metal_multi_agent_and_idle_unload(n_clients: int = 3) -> dict:
    """Measure real Qwen3-0.6B Metal memory footprint across N concurrent agents + idle unload + Chinese recall."""
    with tempfile.TemporaryDirectory(prefix="mk-", dir="/tmp") as td:
        tdir = Path(td)

        # --- Legacy: N independent standalone Metal processes open simultaneously on one snapshot ---
        old_snap = tdir / "legacy_shared.npz"
        old_procs: list[subprocess.Popen] = []
        try:
            # All N agents start concurrently (as in real multi-window usage) and load their own in-memory store
            for i in range(n_clients):
                p = subprocess.Popen(
                    [PY_BIN, str(SCRIPTS_DIR / "mcp_server.py"), "--standalone", "--snapshot", str(old_snap)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                )
                _rpc(p, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
                _rpc(p, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "mem_status", "arguments": {}}})
                old_procs.append(p)
            for i, p in enumerate(old_procs):
                _rpc(p, {
                    "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {"name": "mem_write", "arguments": {"fact": f"遗留进程{i}写入端口{7000 + i}用于灰度发布。", "entities": [f"遗留进程{i}", "灰度发布"]}},
                })
            old_total_rss = round(sum(_rss_mb(p.pid) for p in old_procs), 1)
        finally:
            for p in old_procs:
                if p.stdin:
                    p.stdin.close()
                p.wait(timeout=5)
        # Count surviving items in legacy_shared.npz (lost updates!)
        from memkernel import MemKernelStore
        import numpy as np
        meta = json.loads(bytes(np.load(old_snap)["meta_json"]).decode("utf-8"))
        # Read back with lightweight check via standalone status
        p_chk = subprocess.Popen(
            [PY_BIN, str(SCRIPTS_DIR / "mcp_server.py"), "--standalone", "--snapshot", str(old_snap), "--backend", "cpu_hash"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        _rpc(p_chk, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
        old_st = json.loads(_rpc(p_chk, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "mem_status", "arguments": {}}})["result"]["content"][0]["text"])
        assert p_chk.stdin
        p_chk.stdin.close()
        p_chk.wait(timeout=5)
        old_survived = int(old_st["active_items"])

        # --- New: 1 shared Metal daemon + N native C11 shims ---
        sock = tdir / "metal.sock"
        daemon = subprocess.Popen(
            [
                PY_BIN, str(SCRIPTS_DIR / "mcp_daemon.py"),
                "--socket", str(sock), "--lock", str(tdir / "metal.lock"),
                "--state-file", str(tdir / "state.json"),
                "--stores-dir", str(tdir / "stores"), "--readable-dir", str(tdir / "readable"),
                "--idle-unload", "0",
            ],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        while not sock.exists():
            time.sleep(0.02)

        new_procs: list[subprocess.Popen] = []
        try:
            for i in range(n_clients):
                p = subprocess.Popen(
                    [str(NATIVE_SHIM), "--socket", str(sock)],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                    cwd=str(tdir),
                )
                _rpc(p, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
                _rpc(p, {
                    "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "mem_write", "arguments": {"fact": f"共享守护进程客户端{i}将苹果芯片缓存端口设为{8000 + i}。", "entities": ["苹果芯片", f"客户端{i}"]}},
                })
                new_procs.append(p)

            daemon_hot_rss = _rss_mb(daemon.pid)
            shims_rss = round(sum(_rss_mb(p.pid) for p in new_procs), 2)
            new_total_rss = round(daemon_hot_rss + shims_rss, 1)

            # Real Metal Chinese recall
            rec_cold = json.loads(_rpc(new_procs[0], {
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "mem_recall", "arguments": {"query": "客户端2苹果芯片缓存端口是多少"}},
            })["result"]["content"][0]["text"])
            rec_hot = json.loads(_rpc(new_procs[0], {
                "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {"name": "mem_recall", "arguments": {"query": "客户端2苹果芯片缓存端口是多少"}},
            })["result"]["content"][0]["text"])
            new_st = json.loads(_rpc(new_procs[0], {
                "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                "params": {"name": "mem_status", "arguments": {}},
            })["result"]["content"][0]["text"])
            new_survived = int(new_st["active_items"])

            # Idle unload RAM reclamation + warm reload latency
            unload_res = mk_mem_ctl._daemon_rpc("memkernel/unload", sock_path=sock)
            time.sleep(0.1)
            daemon_unloaded_rss = _rss_mb(daemon.pid)

            t_wake = time.perf_counter()
            rec_after_wake = json.loads(_rpc(new_procs[0], {
                "jsonrpc": "2.0", "id": 6, "method": "tools/call",
                "params": {"name": "mem_recall", "arguments": {"query": "客户端1苹果芯片缓存端口是多少"}},
            })["result"]["content"][0]["text"])
            wake_plus_recall_ms = round((time.perf_counter() - t_wake) * 1000.0, 2)
        finally:
            for p in new_procs:
                if p.stdin:
                    p.stdin.close()
                p.wait(timeout=5)
            try:
                mk_mem_ctl._daemon_rpc("memkernel/shutdown", sock_path=sock)
            except Exception:
                daemon.terminate()
            daemon.wait(timeout=5)

    return {
        "n_clients": n_clients,
        "legacy_total_rss_mb": old_total_rss,
        "new_total_rss_mb": new_total_rss,
        "new_daemon_hot_rss_mb": daemon_hot_rss,
        "new_all_shims_rss_mb": shims_rss,
        "rss_reduction_pct": round((1.0 - new_total_rss / max(1.0, old_total_rss)) * 100.0, 1),
        "legacy_writes_survived": f"{old_survived}/{n_clients}",
        "new_writes_survived": f"{new_survived}/{n_clients}",
        "metal_cjk_cold_recall_ms": rec_cold["latency_ms"],
        "metal_cjk_hot_recall_ms": rec_hot["latency_ms"],
        "metal_cjk_top1_correct": "8002" in (rec_cold["hits"][0]["text"] if rec_cold["hits"] else ""),
        "daemon_unloaded_rss_mb": daemon_unloaded_rss,
        "unload_reclaimed_mb": round(daemon_hot_rss - daemon_unloaded_rss, 1),
        "wake_reload_plus_recall_ms": wake_plus_recall_ms,
        "wake_top1_correct": "8001" in (rec_after_wake["hits"][0]["text"] if rec_after_wake["hits"] else ""),
    }


def main() -> int:
    s = bench_startup()
    m = bench_real_metal_multi_agent_and_idle_unload(n_clients=3)
    print(json.dumps({"startup": s, "metal_multi_agent": m}, ensure_ascii=False, indent=2))
    assert m["new_writes_survived"] == "3/3"
    assert m["metal_cjk_top1_correct"] is True
    assert m["wake_top1_correct"] is True
    assert m["new_total_rss_mb"] < m["legacy_total_rss_mb"] * 0.5
    assert m["daemon_unloaded_rss_mb"] < m["new_daemon_hot_rss_mb"] * 0.3
    return 0


if __name__ == "__main__":
    sys.exit(main())
