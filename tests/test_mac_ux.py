"""Tests for MemKernel-Mac Plan A + Plan C improvements:
- CJK bi-gram lexical BM25 tokenization (without altering ASCII English behavior)
- Atomic .npz persistence (no temp leftovers, crash-safe replace)
- Shared Unix socket daemon, idle unload, multi-process concurrency, dual-layer project/global
  scoping, readable Markdown mirror, native C11 MCP shim reconnect/replay, launchd plist, and
  zero-wake SwiftBar plugin output.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from memkernel import MemKernelStore, StoreConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
NATIVE_SHIM = REPO_ROOT / "build" / "mac" / "memkernel-mcp"
SWIFTBAR_PLUGIN = REPO_ROOT / "integrations" / "macos" / "memkernel.10s.py"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import mcp_daemon  # noqa: E402
import mk_mem_ctl  # noqa: E402


class _ConstEmbedder:
    """Zero-signal constant embedder so retrieval ranking relies purely on sparse BM25."""

    dim = 128

    def embed_docs(self, texts: list[str], dim: int = 128) -> np.ndarray:
        out = np.zeros((len(texts), dim), dtype=np.float32)
        out[:, 0] = 1.0
        return out

    def embed_query(self, text: str, dim: int = 128) -> np.ndarray:
        v = np.zeros(dim, dtype=np.float32)
        v[0] = 1.0
        return v


class _CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)


def _rpc_send_line(proc: subprocess.Popen, req: dict) -> dict | None:
    assert proc.stdin and proc.stdout
    proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    if "id" not in req:
        return None
    line = proc.stdout.readline()
    assert line, "unexpected EOF from MCP shim"
    return json.loads(line)


def _rpc_send_framed(proc: subprocess.Popen, req: dict) -> dict | None:
    assert proc.stdin and proc.stdout
    raw = json.dumps(req, ensure_ascii=False).encode("utf-8")
    proc.stdin.write(f"Content-Length: {len(raw)}\r\n\r\n")
    proc.stdin.write(raw.decode("utf-8"))
    proc.stdin.flush()
    if "id" not in req:
        return None
    hdr = proc.stdout.readline()
    assert hdr.lower().startswith("content-length:"), f"unexpected header: {hdr!r}"
    clen = int(hdr.split(":", 1)[1].strip())
    while True:
        h = proc.stdout.readline()
        if h in ("\r\n", "\n", ""):
            break
    body = proc.stdout.read(clen)
    return json.loads(body)


def _start_test_daemon(
    tmp_path: Path,
    *,
    idle_unload_s: float = 0.0,
    backend: str = "cpu_hash",
    sock_override: Path | None = None,
) -> tuple[subprocess.Popen, Path, Path, Path]:
    # macOS AF_UNIX sun_path limit is 104 bytes; keep transient test socket under short /tmp dir.
    if sock_override is not None:
        sock_override.parent.mkdir(parents=True, exist_ok=True)
        sock = sock_override
    else:
        sock_dir = Path(tempfile.mkdtemp(prefix="mk-", dir="/tmp"))
        sock = sock_dir / "d.sock"
    lock = tmp_path / "d.lock"
    state = tmp_path / "state.json"
    stores = tmp_path / "stores"
    readable = tmp_path / "readable"
    proc = subprocess.Popen(
        [
            sys.executable, str(SCRIPTS_DIR / "mcp_daemon.py"),
            "--socket", str(sock),
            "--lock", str(lock),
            "--state-file", str(state),
            "--stores-dir", str(stores),
            "--readable-dir", str(readable),
            "--backend", backend,
            "--idle-unload", str(idle_unload_s),
        ],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    deadline = time.monotonic() + 10.0
    while not sock.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert sock.exists(), f"daemon failed to bind {sock}: {proc.stderr.read().decode() if proc.poll() is not None else 'timeout'}"
    return proc, sock, state, readable


def _stop_test_daemon(proc: subprocess.Popen, sock: Path, *, remove_sock_dir: bool = True) -> None:
    try:
        mk_mem_ctl._daemon_rpc("memkernel/shutdown", sock_path=sock)
    except Exception:
        proc.terminate()
    proc.wait(timeout=5)
    if remove_sock_dir:
        shutil.rmtree(sock.parent, ignore_errors=True)


def test_cjk_sparse_bm25_matches_chinese_subphrases():
    """Chinese sentences without spaces must produce non-zero BM25 sparse scores."""
    st = MemKernelStore(_CharTokenizer(), _ConstEmbedder(), reranker=None, config=StoreConfig(capacity_bytes=65536))
    id_target = st.write_item("用户长期偏好在深色终端里使用紧凑中文输出并且禁用表情符号。", src="U", tier="core")
    st.write_item("生产环境主数据库位于北京机房并且每天凌晨自动备份。", src="U", tier="durable")
    st.write_item("团队每周五下午三点召开架构评审会议讨论接口演进。", src="U", tier="durable")

    hits, trace = st.read("终端紧凑中文输出偏好", max_items=3, use_reranker=False, return_trace=True)
    by_id = {c["item_id"]: c for c in trace["candidates"]}
    assert id_target in by_id, f"target item missing from candidates: {trace}"
    assert by_id[id_target]["sparse"] > 0.0, f"expected positive CJK BM25 sparse score, got {by_id[id_target]}"
    assert hits[0].item_id == id_target, f"expected target item ranked #1, got {[(h.item_id, h.text) for h in hits]}"


def test_cjk_mixed_ascii_tokenization():
    """Mixed Chinese + ASCII tokens without spaces (e.g. '端口54321' / '配置Metal缓存') must match."""
    st = MemKernelStore(_CharTokenizer(), _ConstEmbedder(), reranker=None, config=StoreConfig(capacity_bytes=65536))
    id_target = st.write_item("本地服务开启Metal缓存加速并将心跳阈值设为750毫秒。", src="U", tier="durable")
    st.write_item("海外节点默认开启普通日志模式并且关闭调试端口。", src="U", tier="durable")

    hits, trace = st.read("Metal缓存加速", max_items=2, use_reranker=False, return_trace=True)
    by_id = {c["item_id"]: c for c in trace["candidates"]}
    assert by_id[id_target]["sparse"] > 0.0, f"expected positive mixed CJK+ASCII sparse score, got {by_id[id_target]}"
    assert hits[0].item_id == id_target


def test_atomic_npz_save_no_temp_leftovers_and_roundtrip(tmp_path: Path):
    """Store.save() must atomically replace the target .npz and leave zero .tmp files behind."""
    st = MemKernelStore(_CharTokenizer(), _ConstEmbedder(), reranker=None, config=StoreConfig(capacity_bytes=65536))
    snap = tmp_path / "atomic.npz"
    for i in range(5):
        st.write_item(f"Atomic checkpoint fact number {i} on port {5000 + i}.", src="U", tier="durable")
        st.save(snap)
        leftovers = list(tmp_path.glob("*.tmp.*"))
        assert leftovers == [], f"unexpected temp leftovers after atomic save: {leftovers}"

    st2 = MemKernelStore(_CharTokenizer(), _ConstEmbedder(), reranker=None, config=StoreConfig(capacity_bytes=65536))
    st2.load(snap)
    texts = {it["text"] for it in st2.active_items(include_history=False)}
    assert len(texts) == 5
    assert "Atomic checkpoint fact number 4 on port 5004." in texts


@pytest.mark.skipif(not NATIVE_SHIM.is_file(), reason="native C11 memkernel-mcp binary not built")
def test_native_shim_concurrent_writes_zero_lost_updates(tmp_path: Path):
    """Four concurrent native C11 shim clients writing 3 facts each must lose zero updates."""
    daemon, sock, _state, readable = _start_test_daemon(tmp_path, backend="cpu_hash")
    work_dir = tmp_path / "repo_alpha"
    work_dir.mkdir()
    errors: list[Exception] = []

    def worker(wid: int) -> None:
        try:
            p = subprocess.Popen(
                [str(NATIVE_SHIM), "--socket", str(sock)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, cwd=str(work_dir),
            )
            init = _rpc_send_line(p, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
            assert init and init["result"]["serverInfo"]["name"] == "memkernel"
            for j in range(3):
                resp = _rpc_send_line(p, {
                    "jsonrpc": "2.0", "id": 10 + j, "method": "tools/call",
                    "params": {
                        "name": "mem_write",
                        "arguments": {
                            "fact": f"Worker-{wid} persisted service-{wid}-{j} on port {6000 + wid * 10 + j}.",
                            "entities": [f"worker-{wid}", f"service-{wid}-{j}"],
                            "src": "U", "tier": "durable",
                        },
                    },
                })
                assert resp and not resp["result"]["isError"], resp
            assert p.stdin
            p.stdin.close()
            p.wait(timeout=5)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    try:
        assert errors == [], f"concurrent worker errors: {errors}"
        insp = mk_mem_ctl._daemon_rpc("memkernel/inspect", {"scope": "project", "cwd": str(work_dir)}, sock_path=sock)
        texts = {it["text"] for it in insp["items"]}
        assert len(texts) == 12, f"expected all 12 concurrent writes preserved, got {len(texts)}: {texts}"
        md_file = Path(insp["readable"])
        assert md_file.is_file()
        md_text = md_file.read_text(encoding="utf-8")
        assert "Worker-3 persisted service-3-2 on port 6032." in md_text
        assert md_file.parent == readable
    finally:
        _stop_test_daemon(daemon, sock)


@pytest.mark.skipif(not NATIVE_SHIM.is_file(), reason="native C11 memkernel-mcp binary not built")
def test_dual_layer_project_isolation_and_global_core_merge(tmp_path: Path):
    """Project A and B must isolate durable facts while both inheriting global [U] core rules."""
    daemon, sock, _state, _readable = _start_test_daemon(tmp_path, backend="cpu_hash")
    dir_a = tmp_path / "proj_alpha"
    dir_b = tmp_path / "proj_beta"
    dir_a.mkdir()
    dir_b.mkdir()
    try:
        pa = subprocess.Popen([str(NATIVE_SHIM), "--socket", str(sock)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=str(dir_a))
        pb = subprocess.Popen([str(NATIVE_SHIM), "--socket", str(sock)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=str(dir_b))

        # Test Content-Length framing on client A and newline framing on client B
        _rpc_send_framed(pa, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
        _rpc_send_line(pb, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})

        # Write a global core rule from client A (auto routes tier=core -> global)
        w_core = _rpc_send_framed(pa, {
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "mem_write", "arguments": {"fact": "User global rule: always keep commits atomic and concise.", "tier": "core", "src": "U"}},
        })
        w_core_data = json.loads(w_core["result"]["content"][0]["text"])
        assert w_core_data["scope"] == "global"

        # Write project-specific durable facts in A and B
        w_a = json.loads(_rpc_send_framed(pa, {
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "mem_write", "arguments": {"fact": "Alpha gateway runs on port 7101.", "entities": ["Alpha", "gateway"], "tier": "durable"}},
        })["result"]["content"][0]["text"])
        w_b = json.loads(_rpc_send_line(pb, {
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "mem_write", "arguments": {"fact": "Beta worker uses queue redis-beta-99.", "entities": ["Beta", "redis-beta-99"], "tier": "durable"}},
        })["result"]["content"][0]["text"])
        assert w_a["scope"] != w_b["scope"]
        assert w_a["scope"].startswith("proj-alpha-")
        assert w_b["scope"].startswith("proj-beta-")

        # Recall in B must see global core rule in profile AND Beta fact, NOT Alpha's durable fact
        rec_b = json.loads(_rpc_send_line(pb, {
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "mem_recall", "arguments": {"query": "Beta worker queue redis-beta-99", "max_items": 5}},
        })["result"]["content"][0]["text"])
        assert any("always keep commits atomic" in c for c in rec_b["profile"]["user_core"]), rec_b["profile"]
        hit_texts = [h["text"] for h in rec_b["hits"]]
        assert any("redis-beta-99" in t for t in hit_texts), hit_texts
        assert all("7101" not in t for t in hit_texts), hit_texts

        # Test mem_forget deletes item and updates readable mirror
        f_res = json.loads(_rpc_send_line(pb, {
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "mem_forget", "arguments": {"item_id": w_b["item_id"]}},
        })["result"]["content"][0]["text"])
        assert f_res["deleted"] is True
        assert "redis-beta-99" not in Path(f_res["readable"]).read_text(encoding="utf-8")

        assert pa.stdin and pb.stdin
        pa.stdin.close()
        pb.stdin.close()
        pa.wait(timeout=5)
        pb.wait(timeout=5)
    finally:
        _stop_test_daemon(daemon, sock)


@pytest.mark.skipif(not NATIVE_SHIM.is_file(), reason="native C11 memkernel-mcp binary not built")
def test_native_shim_reconnect_and_initialize_replay(tmp_path: Path):
    """When the daemon restarts underneath, the C11 shim must reconnect and replay initialize transparently."""
    d1, sock, _state, _readable = _start_test_daemon(tmp_path, backend="cpu_hash")
    p = subprocess.Popen([str(NATIVE_SHIM), "--socket", str(sock)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=str(tmp_path))
    d2 = None
    try:
        r1 = _rpc_send_line(p, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
        assert r1 and r1["result"]["serverInfo"]["name"] == "memkernel"
        w = _rpc_send_line(p, {
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "mem_write", "arguments": {"fact": "Reconnect sentinel token is RK-9091.", "entities": ["Reconnect", "RK-9091"]}},
        })
        assert w and not w["result"]["isError"]

        # Restart daemon on the same socket while shim stays alive
        _stop_test_daemon(d1, sock, remove_sock_dir=False)
        d2, sock, _state, _readable = _start_test_daemon(tmp_path, backend="cpu_hash", sock_override=sock)

        r2 = _rpc_send_line(p, {
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "mem_recall", "arguments": {"query": "Reconnect sentinel RK-9091"}},
        })
        assert r2 and not r2["result"]["isError"], r2
        data = json.loads(r2["result"]["content"][0]["text"])
        assert any("RK-9091" in h["text"] for h in data["hits"]), data
    finally:
        if p.stdin:
            p.stdin.close()
        p.wait(timeout=5)
        if d2 is not None:
            _stop_test_daemon(d2, sock)
        elif d1.poll() is None:
            _stop_test_daemon(d1, sock)


def test_idle_unload_and_transparent_warm_reload(tmp_path: Path):
    """Daemon must unload models after idle timeout and reload transparently on the next call."""
    daemon, sock, state_file, _readable = _start_test_daemon(tmp_path, idle_unload_s=0.4, backend="cpu_hash")
    try:
        # Trigger load via mem_write
        w = mk_mem_ctl._daemon_rpc(
            "tools/call",
            {"name": "mem_write", "arguments": {"fact": "Idle unload verification port 8899.", "entities": ["Idle", "8899"], "scope": "global"}},
            sock_path=sock,
        )
        assert not w["isError"]
        st_hot = json.loads(state_file.read_text(encoding="utf-8"))
        assert st_hot["model_state"] == "hot"

        # Explicit unload works immediately
        u = mk_mem_ctl._daemon_rpc("memkernel/unload", sock_path=sock)
        assert u["unloaded"] is True
        st_unloaded = json.loads(state_file.read_text(encoding="utf-8"))
        assert st_unloaded["model_state"] == "idle_unloaded"
        assert st_unloaded["unload_count"] >= 1

        # Next recall transparently reloads from disk and returns the fact
        rec = mk_mem_ctl._daemon_rpc(
            "tools/call",
            {"name": "mem_recall", "arguments": {"query": "Idle unload verification port 8899", "scope": "global"}},
            sock_path=sock,
        )
        assert not rec["isError"]
        payload = json.loads(rec["content"][0]["text"])
        assert any("8899" in h["text"] for h in payload["hits"]), payload
        st_reloaded = json.loads(state_file.read_text(encoding="utf-8"))
        assert st_reloaded["model_state"] == "hot"
        assert st_reloaded["reload_count"] >= 2
    finally:
        _stop_test_daemon(daemon, sock)


def test_launchd_plist_structure_and_swiftbar_zero_wake(tmp_path: Path):
    """Verify launchd Socket Activation plist schema and SwiftBar plugin read-only execution."""
    plist = mk_mem_ctl._launchd_plist_dict(idle_unload_s=450)
    assert plist["Label"] == "com.memkernel.daemon"
    assert plist["RunAtLoad"] is False
    assert plist["Sockets"]["Listeners"]["SockPathMode"] == 0o600
    assert "--idle-unload" in plist["ProgramArguments"]
    assert "450" in plist["ProgramArguments"]

    # SwiftBar plugin must render cleanly even when no daemon is running
    env = dict(os.environ)
    env["HOME"] = str(tmp_path)
    out = subprocess.check_output([sys.executable, str(SWIFTBAR_PLUGIN)], text=True, env=env)
    assert "MK Off" in out
    assert "Unload Metal Weights" in out


def test_fast_rss_active_count_and_profile_delta_suppression(tmp_path: Path):
    """Verify O(1) active_count, zero-subprocess Mach RSS, compact schema, and per-connection profile delta."""
    # 1. Native Mach RSS must return positive MiB in sub-millisecond time
    t0 = time.perf_counter()
    rss = mcp_daemon.current_rss_mb()
    rss_ms = (time.perf_counter() - t0) * 1000.0
    assert rss > 5.0 and rss_ms < 5.0, f"unexpected RSS={rss} MiB or slow query={rss_ms:.2f} ms"

    # 2. Store.active_count() matches len(active_items()) for active & history
    st = MemKernelStore(_CharTokenizer(), _ConstEmbedder(), reranker=None, config=StoreConfig(capacity_bytes=65536))
    seq0 = st.mutation_seq
    i1 = st.write_item("Service alpha runs on port 8100.", src="U", tier="core")
    st.write_item("Service beta runs on port 8200.", src="U", tier="durable")
    st.supersede_items([i1], "Service alpha runs on port 8101.", src="U", tier="core")
    assert st.mutation_seq > seq0
    assert st.active_count(include_history=False) == len(st.active_items(include_history=False)) == 2
    assert st.active_count(include_history=True) == len(st.active_items(include_history=True)) == 3

    # 3. MCP schema stays compact (< 3000 chars, down from 4545) while preserving all 7 tools
    tools_json = json.dumps(mcp_daemon.TOOLS, ensure_ascii=False, separators=(",", ":"))
    assert len(mcp_daemon.TOOLS) == 7
    assert len(tools_json) < 3000, f"MCP schema regressed to {len(tools_json)} chars"

    # 4. Per-connection profile delta suppression sends full profile once, omits repeat, refreshes after mutation
    engine = mcp_daemon.SharedKernelEngine(
        stores_dir=tmp_path / "stores",
        readable_dir=tmp_path / "readable",
        state_path=tmp_path / "state.json",
        sock_path=tmp_path / "d.sock",
        backend="cpu_hash",
        idle_unload_s=0.0,
    )
    try:
        ctx: dict[str, object] = {"cwd": str(tmp_path)}
        engine.call_tool("mem_write", {"fact": "Global rule: prefer concise Chinese replies.", "tier": "core"}, cwd=str(tmp_path), conn_ctx=ctx)
        engine.call_tool("mem_write", {"fact": "Project gamma listens on port 9301.", "entities": ["gamma", "9301"], "tier": "durable"}, cwd=str(tmp_path), conn_ctx=ctx)

        r1 = engine.call_tool("mem_recall", {"query": "gamma port 9301"}, cwd=str(tmp_path), conn_ctx=ctx)
        assert "profile" in r1 and any("concise Chinese" in c for c in r1["profile"]["user_core"])
        assert "profile_unchanged" not in r1

        r2 = engine.call_tool("mem_recall", {"query": "gamma port 9301"}, cwd=str(tmp_path), conn_ctx=ctx)
        assert r2.get("profile_unchanged") is True and "profile" not in r2
        assert any("9301" in h["text"] for h in r2["hits"])

        # Updating a core rule invalidates profile_sig -> next recall delivers updated profile
        engine.call_tool("mem_write", {"fact": "Global rule: never use emojis in code comments.", "tier": "core"}, cwd=str(tmp_path), conn_ctx=ctx)
        r3 = engine.call_tool("mem_recall", {"query": "gamma port 9301"}, cwd=str(tmp_path), conn_ctx=ctx)
        assert "profile" in r3 and any("never use emojis" in c for c in r3["profile"]["user_core"])
    finally:
        engine.close()


def test_daemon_stop_waits_for_exit_and_clean_metal_teardown(tmp_path: Path, monkeypatch):
    """mk-mem daemon stop must wait until old PID exits, and shutdown must release Metal cleanly (exit 0, no GGML_ASSERT)."""
    backend = "llama_cpp" if (Path.home() / ".cache" / "memkernel" / "models" / "qwen3-embedding-0.6b-q8_0.gguf").is_file() else "cpu_hash"
    daemon, sock, _state, _readable = _start_test_daemon(tmp_path, backend=backend)
    try:
        # Load models & store so Metal handles are live before shutdown
        w = mk_mem_ctl._daemon_rpc(
            "tools/call",
            {"name": "mem_write", "arguments": {"fact": "Clean teardown check port 9444.", "entities": ["teardown", "9444"], "scope": "global"}},
            sock_path=sock,
        )
        assert not w["isError"]

        old_pid = daemon.pid
        monkeypatch.setattr(mk_mem_ctl, "DAEMON_SOCK", sock)
        rc = mk_mem_ctl.cmd_daemon("stop")
        assert rc == 0
        # By the time cmd_daemon("stop") returns, the daemon process MUST already be gone (no race!)
        assert daemon.poll() is not None, f"cmd_daemon('stop') returned while daemon pid={old_pid} was still alive"
        stderr_txt = daemon.stderr.read().decode("utf-8", errors="replace") if daemon.stderr else ""
        assert daemon.returncode == 0, f"non-zero daemon exit rc={daemon.returncode}: {stderr_txt}"
        assert "GGML_ASSERT" not in stderr_txt, f"Metal assertion during shutdown: {stderr_txt}"
        assert "leaked instance" not in stderr_txt, f"nanobind leak during shutdown: {stderr_txt}"
    finally:
        if daemon.poll() is None:
            daemon.terminate()
            daemon.wait(timeout=5)
        shutil.rmtree(sock.parent, ignore_errors=True)
