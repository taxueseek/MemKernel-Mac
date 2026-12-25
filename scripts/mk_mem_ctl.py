#!/usr/bin/env python3
"""One-command manager (`mk-mem`) for MemKernel-Mac shared daemon, native C11 MCP shim,
macOS launchd Socket Activation, human-readable Markdown mirrors, and mainstream coding agents
(Antigravity, Claude Code, Codex, Cursor, OpenCode, dim, DeepSeek Harness).
"""
from __future__ import annotations

import argparse
import json
import os
import plistlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = REPO_ROOT / "scripts" / "mcp_server.py"
DAEMON_SCRIPT = REPO_ROOT / "scripts" / "mcp_daemon.py"
NATIVE_SHIM = REPO_ROOT / "build" / "mac" / "memkernel-mcp"
SKILL_SRC = REPO_ROOT / "skills" / "memkernel"
SWIFTBAR_PLUGIN = REPO_ROOT / "integrations" / "macos" / "memkernel.10s.py"
DEFAULT_VENV_PY = REPO_ROOT.parent / ".venv" / "bin" / "python"
PYTHON_BIN = str(DEFAULT_VENV_PY if DEFAULT_VENV_PY.is_file() else Path(sys.executable).resolve())

HOME = Path.home()
CACHE_DIR = HOME / ".cache" / "memkernel"
DAEMON_SOCK = CACHE_DIR / "daemon.sock"
DAEMON_STATE = CACHE_DIR / "daemon_state.json"
DAEMON_LOG = CACHE_DIR / "daemon.log"
READABLE_DIR = CACHE_DIR / "readable"
STORES_DIR = CACHE_DIR / "stores"
LEGACY_SNAPSHOT = CACHE_DIR / "mcp_memory.npz"
LAUNCHD_LABEL = "com.memkernel.daemon"
LAUNCHD_PLIST = HOME / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"

AGY_MCP = HOME / ".gemini" / "config" / "mcp_config.json"
CLAUDE_JSON = HOME / ".claude.json"
CODEX_TOML = HOME / ".codex" / "config.toml"
CURSOR_MCP = HOME / ".cursor" / "mcp.json"
OPENCODE_JSON = HOME / ".config" / "opencode" / "opencode.json"
DSH_PATCH = HOME / ".dsh" / "cordis.patch.yml"
DSH_BEGIN = "# >>> memkernel-mcp >>>"
DSH_END = "# <<< memkernel-mcp <<<"

SKILL_LINKS = (
    HOME / ".agents" / "skills" / "memkernel",
    HOME / ".claude" / "skills" / "memkernel",
    HOME / ".codex" / "skills" / "memkernel",
    HOME / ".cursor" / "skills" / "memkernel",
    HOME / ".config" / "opencode" / "skills" / "memkernel",
    HOME / ".gemini" / "config" / "skills" / "memkernel",
    HOME / ".dsh" / "skills" / "memkernel",
)
ALL_TARGETS = ("agy", "claude", "codex", "cursor", "opencode", "dim", "dsh")


def _backup_once(path: Path) -> None:
    if not path.is_file():
        return
    bak = path.with_name(path.name + ".bak-memkernel")
    if not bak.exists():
        shutil.copy2(path, bak)


def _mcp_cmd_and_args() -> tuple[str, list[str]]:
    """Prefer the compiled arm64 C11 Unix-socket shim (<1.5 MiB RSS, <3 ms start); fall back to Python shim."""
    if NATIVE_SHIM.is_file() and os.access(NATIVE_SHIM, os.X_OK):
        return str(NATIVE_SHIM), []
    return PYTHON_BIN, [str(SERVER_SCRIPT)]


def _set_json_mcp_servers(path: Path, enable: bool, *, require_parent: bool = False) -> str:
    if require_parent and not path.parent.is_dir():
        return f"skipped ({path.parent} not found)"
    path.parent.mkdir(parents=True, exist_ok=True)
    _backup_once(path)
    data = json.loads(path.read_text(encoding="utf-8")) if (path.is_file() and path.stat().st_size > 0) else {}
    servers = data.setdefault("mcpServers", {})
    if enable:
        cmd, args = _mcp_cmd_and_args()
        servers["memkernel"] = {"command": cmd, "args": args}
    else:
        servers.pop("memkernel", None)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return "enabled" if enable else "disabled"


def _status_json_mcp_servers(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        return "memkernel" in (json.loads(path.read_text(encoding="utf-8")).get("mcpServers") or {})
    except Exception:
        return False


def _set_agy(enable: bool) -> str:
    return _set_json_mcp_servers(AGY_MCP, enable)


def _status_agy() -> bool:
    return _status_json_mcp_servers(AGY_MCP)


def _set_cursor(enable: bool) -> str:
    return _set_json_mcp_servers(CURSOR_MCP, enable, require_parent=True)


def _status_cursor() -> bool:
    return _status_json_mcp_servers(CURSOR_MCP)


def _set_claude(enable: bool) -> str:
    if not shutil.which("claude"):
        return "skipped (claude not found)"
    _backup_once(CLAUDE_JSON)
    subprocess.run(["claude", "mcp", "remove", "--scope", "user", "memkernel"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if enable:
        cmd, args = _mcp_cmd_and_args()
        r = subprocess.run(
            ["claude", "mcp", "add", "--scope", "user", "memkernel", "--", cmd, *args],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip() or r.stdout.strip())
    return "enabled" if enable else "disabled"


def _status_claude() -> bool:
    return _status_json_mcp_servers(CLAUDE_JSON)


def _set_codex(enable: bool) -> str:
    if not shutil.which("codex"):
        return "skipped (codex not found)"
    _backup_once(CODEX_TOML)
    subprocess.run(["codex", "mcp", "remove", "memkernel"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if enable:
        cmd, args = _mcp_cmd_and_args()
        r = subprocess.run(
            ["codex", "mcp", "add", "memkernel", "--", cmd, *args],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip() or r.stdout.strip())
    return "enabled" if enable else "disabled"


def _status_codex() -> bool:
    if not shutil.which("codex"):
        return False
    r = subprocess.run(["codex", "mcp", "get", "memkernel"], capture_output=True, text=True)
    return r.returncode == 0


def _set_opencode(enable: bool) -> str:
    if not OPENCODE_JSON.parent.is_dir():
        return "skipped (~/.config/opencode not found)"
    _backup_once(OPENCODE_JSON)
    data = json.loads(OPENCODE_JSON.read_text(encoding="utf-8")) if (OPENCODE_JSON.is_file() and OPENCODE_JSON.stat().st_size > 0) else {}
    mcp = data.setdefault("mcp", {})
    if enable:
        cmd, args = _mcp_cmd_and_args()
        mcp["memkernel"] = {"type": "local", "command": [cmd, *args], "enabled": True}
    else:
        mcp.pop("memkernel", None)
    tmp = OPENCODE_JSON.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OPENCODE_JSON)
    return "enabled" if enable else "disabled"


def _status_opencode() -> bool:
    if not OPENCODE_JSON.is_file() or OPENCODE_JSON.stat().st_size == 0:
        return False
    try:
        entry = (json.loads(OPENCODE_JSON.read_text(encoding="utf-8")).get("mcp") or {}).get("memkernel")
        return isinstance(entry, dict) and entry.get("enabled", True) is not False
    except Exception:
        return False


def _set_dim(enable: bool) -> str:
    if not shutil.which("dim"):
        return "skipped (dim not found)"
    subprocess.run(["dim", "mcp", "remove", "memkernel"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if enable:
        cmd, args = _mcp_cmd_and_args()
        spec = json.dumps({"command": cmd, "args": args}, ensure_ascii=False)
        r = subprocess.run(["dim", "mcp", "add-json", "memkernel", spec], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip() or r.stdout.strip())
    return "enabled" if enable else "disabled"


def _status_dim() -> bool:
    if not shutil.which("dim"):
        return False
    r = subprocess.run(["dim", "mcp", "list"], capture_output=True, text=True)
    return "memkernel" in r.stdout


def _dsh_block() -> str:
    cmd, args = _mcp_cmd_and_args()
    args_yaml = "".join(f'          - "{a}"\n' for a in args) if args else "        args: []\n"
    args_section = f"        args:\n{args_yaml}" if args else args_yaml
    return (
        f"{DSH_BEGIN}\n"
        "- insert:\n"
        "    - id: memkernel-mcp\n"
        '      name: "@deepseek-ai/dsh-mcp-client"\n'
        "      config:\n"
        '        serverName: "memkernel"\n'
        '        transport: "stdio"\n'
        f'        command: "{cmd}"\n'
        f"{args_section}"
        f"{DSH_END}\n"
    )


def _strip_dsh_block(text: str) -> str:
    out: list[str] = []
    skip = False
    for line in text.splitlines(keepends=True):
        if line.strip() == DSH_BEGIN:
            skip = True
            continue
        if skip:
            if line.strip() == DSH_END:
                skip = False
            continue
        out.append(line)
    return "".join(out).rstrip() + ("\n" if out else "")


def _set_dsh(enable: bool) -> str:
    if not DSH_PATCH.parent.is_dir():
        return "skipped (~/.dsh not found)"
    _backup_once(DSH_PATCH)
    base = _strip_dsh_block(DSH_PATCH.read_text(encoding="utf-8")) if DSH_PATCH.is_file() else ""
    new_text = (base + ("\n" if base and not base.endswith("\n\n") else "") + _dsh_block()) if enable else base
    tmp = DSH_PATCH.with_suffix(".tmp.yml")
    tmp.write_text(new_text, encoding="utf-8")
    tmp.replace(DSH_PATCH)
    return "enabled" if enable else "disabled"


def _status_dsh() -> bool:
    return DSH_PATCH.is_file() and (DSH_BEGIN in DSH_PATCH.read_text(encoding="utf-8"))


SETTERS = {
    "agy": _set_agy, "claude": _set_claude, "codex": _set_codex,
    "cursor": _set_cursor, "opencode": _set_opencode, "dim": _set_dim, "dsh": _set_dsh,
}
CHECKERS = {
    "agy": _status_agy, "claude": _status_claude, "codex": _status_codex,
    "cursor": _status_cursor, "opencode": _status_opencode, "dim": _status_dim, "dsh": _status_dsh,
}


def _sync_skills(enable: bool) -> None:
    if not SKILL_SRC.is_dir():
        return
    for dst in SKILL_LINKS:
        if not dst.parent.is_dir():
            continue
        if enable:
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            if not dst.exists():
                dst.symlink_to(SKILL_SRC)
        elif dst.is_symlink() and dst.resolve() == SKILL_SRC.resolve():
            dst.unlink()


# ================================================================ Daemon RPC & launchd
_DARWIN_PROC_LIB = None
if sys.platform == "darwin":
    try:
        import ctypes
        _DARWIN_PROC_LIB = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        _DARWIN_PROC_LIB.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
        _DARWIN_PROC_LIB.proc_pidinfo.restype = ctypes.c_int
    except OSError:
        _DARWIN_PROC_LIB = None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    if _DARWIN_PROC_LIB is not None:
        import ctypes
        buf = (ctypes.c_uint32 * 40)()  # struct proc_bsdinfo (136 B); rc==0 or status==5 (SZOMB) means exited zombie
        rc = _DARWIN_PROC_LIB.proc_pidinfo(pid, 3, 0, ctypes.byref(buf), ctypes.sizeof(buf))
        if rc <= 0 or buf[1] == 5:
            return False
    return True


def _wait_pid_exit(pid: int, timeout_s: float = 5.0) -> bool:
    if pid <= 0:
        return True
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.02)
    return not _pid_alive(pid)


def _read_state_no_wake() -> dict[str, Any]:
    if not DAEMON_STATE.is_file():
        return {}
    try:
        return json.loads(DAEMON_STATE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _daemon_rpc(method: str, params: Optional[dict[str, Any]] = None, *, sock_path: Optional[Path] = None, spawn_if_missing: bool = False) -> dict[str, Any]:
    target_sock = DAEMON_SOCK if sock_path is None else sock_path
    def _try_once() -> dict[str, Any]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(15.0)
            s.connect(str(target_sock))
            req = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
            s.sendall((json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"))
            data = b""
            while not data.endswith(b"\n"):
                chunk = s.recv(65536)
                if not chunk:
                    break
                data += chunk
            if not data:
                raise ConnectionResetError("empty response from daemon")
            msg = json.loads(data.decode("utf-8"))
            if "error" in msg:
                raise RuntimeError(msg["error"].get("message", str(msg["error"])))
            return msg.get("result") or {}

    try:
        return _try_once()
    except OSError:
        if not spawn_if_missing:
            raise
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(DAEMON_LOG, "ab") as lf:
            subprocess.Popen(
                [PYTHON_BIN, str(DAEMON_SCRIPT), "--socket", str(target_sock)],
                stdin=subprocess.DEVNULL, stdout=lf, stderr=lf,
                start_new_session=True, close_fds=True,
            )
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            time.sleep(0.05)
            try:
                return _try_once()
            except OSError:
                continue
        raise RuntimeError(f"memkernel daemon did not start on {target_sock}")


def _launchd_plist_dict(idle_unload_s: int = 600) -> dict[str, Any]:
    return {
        "Label": LAUNCHD_LABEL,
        "ProgramArguments": [
            PYTHON_BIN,
            str(DAEMON_SCRIPT),
            "--socket", str(DAEMON_SOCK),
            "--idle-unload", str(idle_unload_s),
        ],
        "Sockets": {
            "Listeners": {
                "SockPathName": str(DAEMON_SOCK),
                "SockPathMode": 0o600,
            }
        },
        "WorkingDirectory": str(REPO_ROOT),
        "StandardOutPath": str(DAEMON_LOG),
        "StandardErrorPath": str(DAEMON_LOG),
        "ProcessType": "Background",
        "RunAtLoad": False,
    }


def _launchd_installed() -> bool:
    if sys.platform != "darwin" or not LAUNCHD_PLIST.is_file():
        return False
    uid = os.getuid()
    r = subprocess.run(["launchctl", "print", f"gui/{uid}/{LAUNCHD_LABEL}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0


def cmd_daemon(sub: str, idle_unload: int = 600) -> int:
    uid = os.getuid()
    if sub == "install":
        if sys.platform != "darwin":
            raise RuntimeError("launchd socket activation is macOS-only")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        LAUNCHD_PLIST.parent.mkdir(parents=True, exist_ok=True)
        _backup_once(LAUNCHD_PLIST)
        # Gracefully stop any standalone daemon so launchd cleanly owns the socket
        try:
            res = _daemon_rpc("memkernel/shutdown")
            _wait_pid_exit(int(res.get("pid") or 0), timeout_s=5.0)
        except Exception:
            pass
        subprocess.run(["launchctl", "bootout", f"gui/{uid}/{LAUNCHD_LABEL}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # launchctl bootout is asynchronous on macOS; wait until the service is fully unloaded before bootstrap.
        wait_until = time.monotonic() + 5.0
        while time.monotonic() < wait_until:
            chk = subprocess.run(["launchctl", "print", f"gui/{uid}/{LAUNCHD_LABEL}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if chk.returncode != 0:
                break
            time.sleep(0.1)
        DAEMON_SOCK.unlink(missing_ok=True)
        with open(LAUNCHD_PLIST, "wb") as f:
            plistlib.dump(_launchd_plist_dict(idle_unload_s=idle_unload), f)
        r = subprocess.run(["launchctl", "bootstrap", f"gui/{uid}", str(LAUNCHD_PLIST)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip() or r.stdout.strip() or "launchctl bootstrap failed")
        deadline = time.monotonic() + 2.0
        while not DAEMON_SOCK.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        print(f"Installed launchd Socket Activation: {LAUNCHD_PLIST}")
        print(f"Socket: {DAEMON_SOCK} (on-demand launch, idle Metal unload={idle_unload}s)")
        return 0

    if sub == "uninstall":
        if sys.platform == "darwin":
            subprocess.run(["launchctl", "bootout", f"gui/{uid}/{LAUNCHD_LABEL}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if LAUNCHD_PLIST.is_file():
            LAUNCHD_PLIST.unlink()
        print(f"Uninstalled launchd agent: {LAUNCHD_LABEL}")
        return 0

    if sub == "start":
        res = _daemon_rpc("memkernel/daemon_status", spawn_if_missing=True)
        print(f"Daemon running | pid={res.get('pid')} | state={res.get('model_state')} | rss={res.get('rss_mb')} MiB | sock={DAEMON_SOCK}")
        return 0

    if sub == "stop":
        try:
            res = _daemon_rpc("memkernel/shutdown")
            pid = int(res.get("pid") or 0)
            if _wait_pid_exit(pid, timeout_s=5.0):
                print(f"Daemon stopped (pid={pid})")
            else:
                try:
                    os.kill(pid, 15)
                except OSError:
                    pass
                if _wait_pid_exit(pid, timeout_s=2.0):
                    print(f"Daemon stopped via SIGTERM (pid={pid})")
                else:
                    print(f"Daemon did not exit within timeout (pid={pid})", file=sys.stderr)
                    return 1
        except OSError:
            print("Daemon is not running.")
        return 0

    if sub == "unload":
        try:
            res = _daemon_rpc("memkernel/unload")
            print(f"Metal unload: unloaded={res.get('unloaded')} | rss={res.get('rss_mb')} MiB")
        except OSError:
            print("Daemon is not running (0 MiB used).")
        return 0

    if sub == "status":
        st = _read_state_no_wake()
        pid = int(st.get("pid") or 0)
        alive = _pid_alive(pid)
        launchd_on = _launchd_installed()
        print(f"LaunchAgent (launchd): {'INSTALLED (socket-activated)' if launchd_on else 'OFF'}")
        print(f"Daemon socket        : {DAEMON_SOCK} ({'present' if DAEMON_SOCK.exists() else 'not created'})")
        if alive:
            print(f"Daemon process       : RUNNING (pid={pid}, model_state={st.get('model_state')}, rss={st.get('rss_mb')} MiB, idle_unload={st.get('idle_unload_s')}s)")
            scopes = st.get("loaded_scopes") or {}
            if scopes:
                print("Loaded scopes:")
                for name, info in sorted(scopes.items()):
                    print(f"  {name:24s}: pressure={float(info.get('pressure', 0))*100:.1f}% active={info.get('active_items', 0)} readable={info.get('readable')}")
        else:
            print("Daemon process       : SLEEPING / STOPPED (0 MiB RAM)")
        print(f"Readable mirrors     : {READABLE_DIR}")
        return 0

    raise ValueError(f"unknown daemon action: {sub}")


def cmd_inspect(scope: str, include_history: bool) -> int:
    res = _daemon_rpc("memkernel/inspect", {"scope": scope, "cwd": os.getcwd(), "include_history": include_history}, spawn_if_missing=True)
    print(f"Scope    : {res['scope']}")
    print(f"Snapshot : {res['snapshot']} (pressure={res['pressure'] * 100:.2f}%)")
    print(f"Readable : {res['readable']}")
    items = res.get("items") or []
    print(f"Items    : {len(items)}")
    for it in items:
        ents = ", ".join(it.get("entities") or [])
        tag = f"#{it['item_id']} [{it['src']}/{it['tier']}{'/HIST' if it.get('is_history') else ''}]"
        print(f"  {tag:20s} ({ents or '-'}): {it['text']}")
    return 0


def cmd_forget(item_id: int, scope: str) -> int:
    res = _daemon_rpc("memkernel/forget", {"item_id": item_id, "scope": scope, "cwd": os.getcwd()}, spawn_if_missing=True)
    print(f"Forget #{item_id} in scope={res['scope']}: deleted={res['deleted']} | pressure={res['pressure'] * 100:.2f}%")
    return 0


def cmd_export() -> int:
    res = _daemon_rpc("memkernel/export_readable", spawn_if_missing=True)
    exported = res.get("exported") or []
    print(f"Exported {len(exported)} readable Markdown mirror(s):")
    for p in exported:
        print(f"  {p}")
    return 0


def cmd_test() -> int:
    with tempfile.TemporaryDirectory(prefix="mk-", dir="/tmp") as td:
        tdir = Path(td)
        sock = tdir / "smoke.sock"
        lock = tdir / "smoke.lock"
        state = tdir / "state.json"
        stores = tdir / "stores"
        readable = tdir / "readable"

        daemon = subprocess.Popen(
            [
                PYTHON_BIN, str(DAEMON_SCRIPT),
                "--socket", str(sock), "--lock", str(lock), "--state-file", str(state),
                "--stores-dir", str(stores), "--readable-dir", str(readable),
                "--idle-unload", "0",
            ],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            deadline = time.monotonic() + 10.0
            while not sock.exists() and time.monotonic() < deadline:
                time.sleep(0.03)
            assert sock.exists(), "daemon socket failed to bind"

            cmd, base_args = _mcp_cmd_and_args()
            full_cmd = [cmd, *base_args, "--socket", str(sock)]
            p = subprocess.Popen(full_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            assert p.stdin and p.stdout

            def rpc(req: dict) -> dict | None:
                p.stdin.write(json.dumps(req) + "\n")
                p.stdin.flush()
                return json.loads(p.stdout.readline()) if "id" in req else None

            t0 = time.perf_counter()
            rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
            init_ms = (time.perf_counter() - t0) * 1000.0
            rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})
            tools = [t["name"] for t in rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]]
            wres = json.loads(rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": "mem_write", "arguments": {"fact": "MemKernel MCP healthcheck port is 54321.", "entities": ["MemKernel", "healthcheck"], "src": "U", "tier": "core"},
            }})["result"]["content"][0]["text"])
            r1 = json.loads(rpc({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
                "name": "mem_recall", "arguments": {"query": "What is MemKernel MCP healthcheck port?"},
            }})["result"]["content"][0]["text"])
            r2 = json.loads(rpc({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
                "name": "mem_recall", "arguments": {"query": "What is MemKernel MCP healthcheck port?"},
            }})["result"]["content"][0]["text"])
            p.stdin.close()
            p.wait(timeout=5)
            assert "54321" in r1["hits"][0]["text"], r1
            assert Path(wres["readable"]).is_file(), f"missing readable mirror: {wres}"
            shim_kind = "native-C11" if cmd == str(NATIVE_SHIM) else "python-shim"
            print(
                f"OK ({shim_kind}) | init={init_ms:.1f}ms | tools={len(tools)} | "
                f"cold={r1['latency_ms']}ms | hot={r2['latency_ms']}ms | mirror=OK | hit={r1['hits'][0]['text']!r}"
            )
            return 0
        finally:
            try:
                _daemon_rpc("memkernel/shutdown", sock_path=sock)
            except Exception:
                daemon.terminate()
            daemon.wait(timeout=5)


def _sysctl_str(name: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", name], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def cmd_check() -> int:
    """Pre-flight Apple Silicon hardware, Metal working-set, and GGUF memory fit planner."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from memkernel import _native as N

    chip = _sysctl_str("machdep.cpu.brand_string") or "unknown"
    mem_raw = _sysctl_str("hw.memsize")
    ram_gib = (int(mem_raw) / (1024 ** 3)) if mem_raw.isdigit() else 0.0
    p_cores = _sysctl_str("hw.perflevel0.physicalcpu") or "?"
    e_cores = _sysctl_str("hw.perflevel1.physicalcpu") or "?"
    gpu = N.query_gpu_mem_info()

    model_dir = CACHE_DIR / "models"
    pairs = {
        "q8_0": ("qwen3-embedding-0.6b-q8_0.gguf", "qwen3-reranker-0.6b-q8_0.gguf", 320.0),
        "q4_k_m": ("qwen3-embedding-0.6b-q4_k_m.gguf", "qwen3-reranker-0.6b-q4_k_m.gguf", 280.0),
    }

    print(f"Hardware             : {chip} ({p_cores}P + {e_cores}E cores, {ram_gib:.1f} GiB unified RAM)")
    if gpu.available:
        print(f"Metal GPU            : {gpu.device_name} ({gpu.total_mb:.1f} MiB max working set, {gpu.free_mb:.1f} MiB free)")
    else:
        print("Metal GPU            : unavailable (CPU fallback)")
    print(f"Model directory      : {model_dir}")
    print(f"MCP transport        : {'native C11 shim (' + str(NATIVE_SHIM) + ')' if NATIVE_SHIM.is_file() else 'python shim (' + str(SERVER_SCRIPT) + ')'}")

    available_tiers: dict[str, tuple[float, float]] = {}
    for tier, (ef, rf, scratch_mb) in pairs.items():
        ep, rp = model_dir / ef, model_dir / rf
        if ep.is_file() and rp.is_file():
            w_mb = (ep.stat().st_size + rp.stat().st_size) / (1024 ** 2)
            est_mb = w_mb + scratch_mb
            headroom = (gpu.total_mb - est_mb) if gpu.available else (ram_gib * 1024.0 - est_mb)
            status = "FIT" if headroom > 512.0 else "TIGHT"
            available_tiers[tier] = (w_mb, est_mb)
            print(f"  {tier:8s}           : installed ({w_mb:.0f} MiB weights, ~{est_mb:.0f} MiB est RSS -> {status}, {headroom:.0f} MiB headroom)")
        else:
            print(f"  {tier:8s}           : not installed")

    if ram_gib >= 12.0 and "q8_0" in available_tiers:
        rec = "q8_0 (fastest prefill on Apple9/M4 Metal, ~34% faster than q4_k_m at full accuracy)"
    elif "q4_k_m" in available_tiers:
        rec = "q4_k_m (compact footprint for <=8 GiB Macs)"
    else:
        rec = "q8_0 (install qwen3-embedding-0.6b-q8_0.gguf + qwen3-reranker-0.6b-q8_0.gguf)"
    print(f"Recommended preset   : {rec}")
    return 0


def cmd_status() -> int:
    cmd, args = _mcp_cmd_and_args()
    shim_desc = f"{cmd} {' '.join(args)}".strip()
    print(f"MemKernel MCP shim   : {shim_desc}")
    print(f"Shared daemon        : {DAEMON_SCRIPT} (sock={DAEMON_SOCK})")
    print(f"LaunchAgent (launchd): {'INSTALLED' if _launchd_installed() else 'OFF'}")
    print(f"Stores directory     : {STORES_DIR}")
    print(f"Readable mirrors     : {READABLE_DIR}")
    print(f"SwiftBar plugin      : {SWIFTBAR_PLUGIN}")
    st = _read_state_no_wake()
    pid = int(st.get("pid") or 0)
    if _pid_alive(pid):
        print(f"Daemon live state    : {st.get('model_state')} (pid={pid}, rss={st.get('rss_mb')} MiB)")
    else:
        print("Daemon live state    : sleeping/stopped (0 MiB)")
    print("Targets:")
    for t in ALL_TARGETS:
        print(f"  {t:10s}: {'ON' if CHECKERS[t]() else 'OFF'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mk-mem", description="Manage MemKernel-Mac shared daemon, native MCP shim, launchd, and coding agents")
    sub = ap.add_subparsers(dest="action", required=True)

    for act in ("on", "off"):
        p = sub.add_parser(act, help=f"{'Enable' if act == 'on' else 'Disable'} MemKernel MCP across coding agents")
        p.add_argument("targets", nargs="*", help=f"Subset of: {' '.join(ALL_TARGETS)} (default: all)")

    sub.add_parser("status", help="Inspect agent registration, daemon state, and store paths")
    sub.add_parser("check", help="Pre-flight Apple Silicon hardware and Metal memory fit check")
    sub.add_parser("test", help="End-to-end native shim + shared daemon + Metal smoke test")

    pd = sub.add_parser("daemon", help="Manage the shared Unix-socket daemon and macOS launchd Socket Activation")
    pd.add_argument("daemon_action", choices=["install", "uninstall", "start", "stop", "status", "unload"])
    pd.add_argument("--idle-unload", type=int, default=600, help="Idle seconds before unloading Metal weights (for install)")

    pi = sub.add_parser("inspect", help="Inspect active items in global or current project scope")
    pi.add_argument("scope", nargs="?", default="auto", choices=["auto", "project", "global"])
    pi.add_argument("--history", action="store_true", help="Include archived SUPERSEDED items")

    pf = sub.add_parser("forget", help="Delete one memory item by item_id for human audit/correction")
    pf.add_argument("item_id", type=int)
    pf.add_argument("scope", nargs="?", default="auto", choices=["auto", "project", "global"])

    sub.add_parser("export", help="Refresh human-readable Markdown mirrors for all stores")

    args = ap.parse_args(argv)
    if args.action == "status":
        return cmd_status()
    if args.action == "check":
        return cmd_check()
    if args.action == "test":
        return cmd_test()
    if args.action == "daemon":
        return cmd_daemon(args.daemon_action, idle_unload=args.idle_unload)
    if args.action == "inspect":
        return cmd_inspect(args.scope, include_history=args.history)
    if args.action == "forget":
        return cmd_forget(args.item_id, args.scope)
    if args.action == "export":
        return cmd_export()

    targets = tuple(args.targets) if args.targets else ALL_TARGETS
    for t in targets:
        if t not in SETTERS:
            ap.error(f"unknown target {t!r}, choose from {', '.join(ALL_TARGETS)}")
    enable = args.action == "on"
    for t in targets:
        print(f"  {t:10s}: {SETTERS[t](enable)}")
    if set(targets) == set(ALL_TARGETS):
        _sync_skills(enable)
        print(f"  {'skill':10s}: {'linked (/memkernel)' if enable else 'unlinked'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
