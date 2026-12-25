#!/usr/bin/env python3
"""Model-agnostic local MCP entrypoint for MemKernel-Mac.

Two modes, sharing one canonical engine (`scripts/mcp_daemon.py`):
- Default (shared daemon mode): thin stdio shim forwarding JSON-RPC to the single-instance
  Unix socket daemon (~/.cache/memkernel/daemon.sock), auto-spawning it on demand and
  replaying cached `initialize` handshakes transparently across daemon restarts.
- Standalone mode (`--standalone` or explicit `--snapshot <path>`): runs `SharedKernelEngine`
  in-process for isolated tests or single-file sessions.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _p in (str(_REPO_ROOT), str(_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mcp_daemon import (  # noqa: E402
    DEFAULT_SOCK_PATH,
    SharedKernelEngine,
    dispatch_rpc,
    read_rpc_message,
    write_rpc_message,
)


def _spawn_daemon(sock_path: Path, extra_args: list[str]) -> None:
    daemon_script = _SCRIPT_DIR / "mcp_daemon.py"
    log_path = sock_path.parent / "daemon.log"
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as log_f:
        subprocess.Popen(
            [sys.executable, str(daemon_script), "--socket", str(sock_path), *extra_args],
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=log_f,
            start_new_session=True,
            close_fds=True,
        )


def _connect_daemon(sock_path: Path, extra_args: list[str], timeout_s: float = 15.0) -> socket.socket:
    spawned = False
    deadline = time.monotonic() + timeout_s
    last_err: Optional[Exception] = None
    while time.monotonic() < deadline:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.connect(str(sock_path))
            return s
        except OSError as exc:
            s.close()
            last_err = exc
            if not spawned:
                _spawn_daemon(sock_path, extra_args)
                spawned = True
            time.sleep(0.05)
    raise RuntimeError(f"failed connecting to memkernel daemon at {sock_path}: {last_err}")


def _attach_and_replay(
    sock: socket.socket,
    cwd: str,
    cached_init: Optional[dict[str, Any]],
) -> tuple[Any, Any]:
    r_f = sock.makefile("rb")
    w_f = sock.makefile("wb")
    write_rpc_message(w_f, {"jsonrpc": "2.0", "method": "memkernel/attach", "params": {"cwd": cwd, "client_pid": os.getpid()}}, False)
    if cached_init is not None:
        write_rpc_message(w_f, cached_init, False)
        _resp, _ = read_rpc_message(r_f)
    return r_f, w_f


def serve_via_daemon(sock_path: Path, extra_args: list[str]) -> int:
    raw_in = sys.stdin.buffer
    raw_out = sys.stdout.buffer
    sys.stdout = sys.stderr

    cwd = os.getcwd()
    cached_init: Optional[dict[str, Any]] = None
    sock: Optional[socket.socket] = None
    r_f = w_f = None

    def _ensure_conn() -> None:
        nonlocal sock, r_f, w_f
        if sock is None:
            sock = _connect_daemon(sock_path, extra_args)
            r_f, w_f = _attach_and_replay(sock, cwd, cached_init)

    def _drop_conn() -> None:
        nonlocal sock, r_f, w_f
        for h in (r_f, w_f, sock):
            if h is not None:
                try:
                    h.close()
                except Exception:
                    pass
        sock = r_f = w_f = None

    try:
        while True:
            try:
                msg, framed = read_rpc_message(raw_in)
            except Exception as exc:
                write_rpc_message(raw_out, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}, False)
                continue
            if msg is None:
                return 0

            method = msg.get("method", "")
            req_id = msg.get("id")
            if method == "initialize":
                cached_init = msg

            for attempt in range(2):
                try:
                    _ensure_conn()
                    assert w_f is not None and r_f is not None
                    write_rpc_message(w_f, msg, False)
                    if req_id is None:
                        break
                    resp, _ = read_rpc_message(r_f)
                    if resp is None:
                        raise ConnectionResetError("daemon closed connection")
                    write_rpc_message(raw_out, resp, framed)
                    break
                except (OSError, ConnectionError, RuntimeError) as exc:
                    _drop_conn()
                    if attempt == 1:
                        if req_id is not None:
                            write_rpc_message(raw_out, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(exc)}}, framed)
                        break
    finally:
        _drop_conn()


def serve_standalone(engine: SharedKernelEngine) -> int:
    raw_in = sys.stdin.buffer
    raw_out = sys.stdout.buffer
    sys.stdout = sys.stderr
    conn_ctx: dict[str, Any] = {"cwd": os.getcwd()}
    try:
        while True:
            try:
                msg, framed = read_rpc_message(raw_in)
            except Exception as exc:
                write_rpc_message(raw_out, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}, False)
                continue
            if msg is None:
                return 0
            resp = dispatch_rpc(engine, msg, conn_ctx)
            if resp is not None:
                write_rpc_message(raw_out, resp, framed)
    finally:
        engine.close()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="MemKernel-Mac local MCP stdio server / daemon shim")
    ap.add_argument("--socket", default=os.environ.get("MEMKERNEL_DAEMON_SOCK", str(DEFAULT_SOCK_PATH)))
    ap.add_argument("--snapshot", default=None, help="Run standalone against one explicit .npz snapshot")
    ap.add_argument("--standalone", action="store_true", help="Force in-process engine without shared daemon")
    ap.add_argument("--capacity-kb", type=int, default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--idle-unload", type=float, default=None)
    ap.add_argument(
        "--keep-warm",
        type=float,
        default=float(os.environ.get("MEMKERNEL_KEEP_WARM_SECONDS", "0") or "0"),
    )
    args = ap.parse_args(argv)

    if args.standalone or args.snapshot is not None:
        snap = Path(args.snapshot) if args.snapshot else (Path.home() / ".cache" / "memkernel" / "mcp_memory.npz")
        engine = SharedKernelEngine(
            single_snapshot=snap,
            capacity_kb=args.capacity_kb,
            backend=args.backend,
            idle_unload_s=0.0 if args.idle_unload is None else args.idle_unload,
            keep_warm_s=args.keep_warm,
        )
        return serve_standalone(engine)

    extra: list[str] = []
    if args.capacity_kb is not None:
        extra += ["--capacity-kb", str(args.capacity_kb)]
    if args.backend:
        extra += ["--backend", args.backend]
    if args.idle_unload is not None:
        extra += ["--idle-unload", str(args.idle_unload)]
    if args.keep_warm > 0.0:
        extra += ["--keep-warm", str(args.keep_warm)]
    return serve_via_daemon(Path(args.socket).expanduser().resolve(), extra)


if __name__ == "__main__":
    sys.exit(main())
