#!/usr/bin/env python3
"""One-command manager (`mk-mem`) to enable, disable, inspect, and test MemKernel-Mac MCP
across Antigravity (agy), Claude Code (claude), Codex (codex), Cursor (cursor),
OpenCode (opencode), dim, and DeepSeek Harness (dsh).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = REPO_ROOT / "scripts" / "mcp_server.py"
SKILL_SRC = REPO_ROOT / "skills" / "memkernel"
DEFAULT_VENV_PY = REPO_ROOT.parent / ".venv" / "bin" / "python"
PYTHON_BIN = str(DEFAULT_VENV_PY if DEFAULT_VENV_PY.is_file() else Path(sys.executable).resolve())
DEFAULT_SNAPSHOT = Path.home() / ".cache" / "memkernel" / "mcp_memory.npz"

HOME = Path.home()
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


def _server_args(snapshot: str | None = None) -> list[str]:
    return [str(SERVER_SCRIPT), *(["--snapshot", snapshot] if snapshot else [])]


def _set_json_mcp_servers(path: Path, enable: bool, *, require_parent: bool = False) -> str:
    if require_parent and not path.parent.is_dir():
        return f"skipped ({path.parent} not found)"
    path.parent.mkdir(parents=True, exist_ok=True)
    _backup_once(path)
    data = json.loads(path.read_text(encoding="utf-8")) if (path.is_file() and path.stat().st_size > 0) else {}
    servers = data.setdefault("mcpServers", {})
    if enable:
        servers["memkernel"] = {"command": PYTHON_BIN, "args": _server_args()}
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
        r = subprocess.run(
            ["claude", "mcp", "add", "--scope", "user", "memkernel", "--", PYTHON_BIN, *_server_args()],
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
        r = subprocess.run(
            ["codex", "mcp", "add", "memkernel", "--", PYTHON_BIN, *_server_args()],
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
        mcp["memkernel"] = {"type": "local", "command": [PYTHON_BIN, *_server_args()], "enabled": True}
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
        spec = json.dumps({"command": PYTHON_BIN, "args": _server_args()}, ensure_ascii=False)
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
    return (
        f"{DSH_BEGIN}\n"
        "- insert:\n"
        "    - id: memkernel-mcp\n"
        '      name: "@deepseek-ai/dsh-mcp-client"\n'
        "      config:\n"
        '        serverName: "memkernel"\n'
        '        transport: "stdio"\n'
        f'        command: "{PYTHON_BIN}"\n'
        "        args:\n"
        f'          - "{SERVER_SCRIPT}"\n'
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


def cmd_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        snap = str(Path(td) / "smoke.npz")
        p = subprocess.Popen(
            [PYTHON_BIN, str(SERVER_SCRIPT), "--snapshot", snap],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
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
        rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "mem_write", "arguments": {"fact": "MemKernel MCP healthcheck port is 54321.", "entities": ["MemKernel", "healthcheck"], "src": "U", "tier": "core"},
        }})
        r1 = json.loads(rpc({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "mem_recall", "arguments": {"query": "What is MemKernel MCP healthcheck port?"},
        }})["result"]["content"][0]["text"])
        r2 = json.loads(rpc({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {
            "name": "mem_recall", "arguments": {"query": "What is MemKernel MCP healthcheck port?"},
        }})["result"]["content"][0]["text"])
        p.stdin.close()
        p.wait(timeout=5)
        assert "54321" in r1["hits"][0]["text"], r1
        print(f"OK | init={init_ms:.1f}ms | tools={len(tools)} | cold={r1['latency_ms']}ms | hot={r2['latency_ms']}ms | hit={r1['hits'][0]['text']!r}")
        return 0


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

    model_dir = Path.home() / ".cache" / "memkernel" / "models"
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
    print(f"MemKernel MCP server : {SERVER_SCRIPT}")
    print(f"Python runtime       : {PYTHON_BIN}")
    snap_info = f"{DEFAULT_SNAPSHOT} ({DEFAULT_SNAPSHOT.stat().st_size} B)" if DEFAULT_SNAPSHOT.is_file() else f"{DEFAULT_SNAPSHOT} (not created yet)"
    print(f"Default snapshot     : {snap_info}")
    print("Targets:")
    for t in ALL_TARGETS:
        print(f"  {t:10s}: {'ON' if CHECKERS[t]() else 'OFF'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mk-mem", description="Enable/disable/status/check/test MemKernel-Mac MCP across mainstream coding agents")
    ap.add_argument("action", choices=["on", "off", "status", "check", "test"])
    ap.add_argument("targets", nargs="*", help=f"Subset of: {' '.join(ALL_TARGETS)} (default: all)")
    args = ap.parse_args(argv)
    if args.action == "status":
        return cmd_status()
    if args.action == "check":
        return cmd_check()
    if args.action == "test":
        return cmd_test()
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
