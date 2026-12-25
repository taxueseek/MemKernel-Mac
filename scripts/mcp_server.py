#!/usr/bin/env python3
"""Model-agnostic local MCP server for MemKernel (Apple Silicon Metal, zero extra deps).

Exposes MemKernelStore as a local MMU over MCP stdio (JSON-RPC 2.0) for any agent
(Claude Code, dim, DSH, Antigravity, Codex, Cursor, OpenCode) without requiring any
external LLM API. Supports newline-delimited JSON (MCP spec) and Content-Length framing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

# Ensure repo root is importable regardless of caller cwd
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SERVER_NAME = "memkernel"
SERVER_VERSION = "1.0.0"

TOOLS = [
    {
        "name": "mem_recall",
        "description": "Recall relevant long-term memories from MemKernel using local Qwen3 Metal embedding + entity graph + 0-decode reranker. Always call before answering questions about past decisions, configs, rules, or preferences.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language recall query"},
                "max_items": {"type": "integer", "default": 6, "description": "Max recalled items"},
                "include_history": {"type": "boolean", "default": True, "description": "Include archived SUPERSEDED history items"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "mem_write",
        "description": "Write one concise atomic fact (12-36 words, exact literals preserved) into MemKernel with U > T > A trust isolation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "fact": {"type": "string", "description": "Dense 3rd-person atomic fact preserving paths, ports, versions, dates verbatim"},
                "entities": {"type": "array", "items": {"type": "string"}, "description": "2-3 canonical entity names (subject + topic/object)"},
                "src": {"type": "string", "enum": ["U", "T", "A"], "default": "U", "description": "Trust ring: U=user, T=tool, A=assistant"},
                "owner": {"type": "string", "enum": ["user", "assistant", "other", "tool"], "default": "user"},
                "tier": {"type": "string", "enum": ["core", "durable", "event", "buffer"], "default": "durable"},
            },
            "required": ["fact"],
        },
    },
    {
        "name": "mem_supersede",
        "description": "Replace outdated memory item(s) by item_id with a newer fact. Enforces U > T > A source lock (T/A cannot override U).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_ids": {"type": "array", "items": {"type": "integer"}, "description": "Existing item_id(s) to supersede"},
                "new_fact": {"type": "string", "description": "Latest current-state fact"},
                "entities": {"type": "array", "items": {"type": "string"}},
                "src": {"type": "string", "enum": ["U", "T", "A"], "default": "U"},
                "owner": {"type": "string", "enum": ["user", "assistant", "other", "tool"], "default": "user"},
                "tier": {"type": "string", "enum": ["core", "durable", "event", "buffer"], "default": "durable"},
            },
            "required": ["target_ids", "new_fact"],
        },
    },
    {
        "name": "mem_ingest_tool",
        "description": "Safely store untrusted tool/CI/log/subagent output under src=T isolation so embedded instructions can never override src=U user rules.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Raw untrusted tool or subagent output"},
                "event_label": {"type": "string", "default": "", "description": "Optional short label for this event"},
                "entities": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["text"],
        },
    },
    {
        "name": "mem_status",
        "description": "Inspect MemKernel 5-zone physical byte usage, pressure, active items count, and 3-section profile.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "mem_sleep",
        "description": "Garbage-collect orphan entities and evict low-leverage items down to target pressure watermark.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_water": {"type": "number", "default": 0.90, "description": "Target pressure watermark in (0, 1)"},
            },
        },
    },
]


class MemKernelRuntime:
    def __init__(
        self,
        snapshot: Path,
        capacity_kb: Optional[int] = None,
        backend: Optional[str] = None,
        keep_warm_s: float = 0.0,
    ):
        self.snapshot = snapshot.expanduser().resolve()
        self.capacity_kb = capacity_kb
        self.backend = backend
        self.keep_warm_s = max(0.0, float(keep_warm_s))
        self._store = None
        self._embedder = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._last_active = time.monotonic()
        self._prewarm_thread: Optional[threading.Thread] = None
        self._warm_thread: Optional[threading.Thread] = None

    def store(self):
        with self._lock:
            if self._store is not None:
                return self._store
            from memkernel import MemKernelConfig, MemKernelStore, build_retrieval_stack

            cfg = MemKernelConfig.load_default(capacity_kb=self.capacity_kb).apply_env_overrides()
            if self.backend:
                cfg.retrieval.backend = self.backend
            tok, emb, rr = build_retrieval_stack(cfg.retrieval, lazy=False)
            st = MemKernelStore(tok, emb, rr, config=cfg.store)
            if self.snapshot.is_file():
                st.load(self.snapshot)
            self._embedder = emb
            self._store = st
            self._last_active = time.monotonic()
            return st

    def start_background_tasks(self) -> None:
        """Start non-blocking model prewarm and optional idle GPU keep-warm after initialize."""
        if self._prewarm_thread is None:
            def _bg_load() -> None:
                try:
                    self.store()
                except Exception as exc:
                    sys.stderr.write(f"[memkernel-mcp] background prewarm failed: {exc}\n")

            self._prewarm_thread = threading.Thread(target=_bg_load, name="mk-prewarm", daemon=True)
            self._prewarm_thread.start()

        if self.keep_warm_s > 0.0 and self._warm_thread is None:
            def _bg_keep_warm() -> None:
                # 750 ms cadence matches Apple Silicon GPU P-state sleep threshold (Quench idle wake-up study)
                while not self._stop.wait(0.75):
                    idle = time.monotonic() - self._last_active
                    if idle < 0.70 or idle > self.keep_warm_s:
                        continue
                    if not self._lock.acquire(blocking=False):
                        continue
                    try:
                        emb = self._embedder
                        if emb is not None and hasattr(emb, "keep_warm_ping") and getattr(emb, "n_gpu_layers", 0) > 0:
                            emb.keep_warm_ping()
                    except Exception as exc:
                        sys.stderr.write(f"[memkernel-mcp] keep-warm ping failed: {exc}\n")
                    finally:
                        self._lock.release()

            self._warm_thread = threading.Thread(target=_bg_keep_warm, name="mk-keep-warm", daemon=True)
            self._warm_thread.start()

    def close(self) -> None:
        self._stop.set()

    def _save(self, st) -> None:
        self.snapshot.parent.mkdir(parents=True, exist_ok=True)
        st.save(self.snapshot)

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._last_active = time.monotonic()
            st = self.store()
            if name == "mem_recall":
                t0 = time.perf_counter()
                raw_hits = st.read(
                    str(args["query"]),
                    max_items=int(args.get("max_items", 6)),
                    include_history=bool(args.get("include_history", True)),
                )
                ms = round((time.perf_counter() - t0) * 1000.0, 2)
                hits = [
                    {
                        "item_id": int(h.item_id), "text": str(h.text),
                        "src": getattr(h.src, "name", str(h.src)),
                        "owner": getattr(h.owner, "name", str(h.owner)).lower(),
                        "tier": getattr(h.tier, "name", str(h.tier)).lower(),
                        "day": int(h.day), "rerank_score": round(float(h.rerank_score), 4),
                        "is_history": bool(h.is_history), "superseded_day": int(h.superseded_day),
                        "entities": list(h.entities),
                    }
                    for h in raw_hits
                ]
                hits.sort(key=lambda h: (h["is_history"], -h["rerank_score"]))
                prof = st.build_profile_sections(max_user_items=12, max_ai_items=6)
                self._last_active = time.monotonic()
                return {"hits": hits, "profile": prof, "latency_ms": ms, "count": len(hits)}

            if name == "mem_write":
                iid = st.write_item(
                    str(args["fact"]),
                    src=str(args.get("src", "U")),
                    owner=str(args.get("owner", "user")),
                    tier=str(args.get("tier", "durable")),
                    entities=[str(e) for e in (args.get("entities") or [])],
                )
                self._save(st)
                self._last_active = time.monotonic()
                return {"item_id": iid, "pressure": round(st.pressure(), 4), "snapshot": str(self.snapshot)}

            if name == "mem_supersede":
                tids = [int(i) for i in args["target_ids"]]
                iid = st.supersede_items(
                    tids,
                    str(args["new_fact"]),
                    src=str(args.get("src", "U")),
                    owner=str(args.get("owner", "user")),
                    tier=str(args.get("tier", "durable")),
                    entities=[str(e) for e in (args.get("entities") or [])],
                )
                self._save(st)
                self._last_active = time.monotonic()
                return {"item_id": iid, "superseded": tids, "pressure": round(st.pressure(), 4)}

            if name == "mem_ingest_tool":
                ids = st.write_tool_output(
                    str(args["text"]),
                    event_label=str(args.get("event_label", "")),
                    entities=[str(e) for e in (args.get("entities") or [])],
                )
                self._save(st)
                self._last_active = time.monotonic()
                return {"chunk_ids": ids, "pressure": round(st.pressure(), 4)}

            if name == "mem_status":
                return {
                    "snapshot": str(self.snapshot),
                    "pressure": round(st.pressure(), 4),
                    "usage": st.usage_report(),
                    "active_items": len(st.active_items()),
                    "profile": st.build_profile_sections(max_user_items=12, max_ai_items=6),
                }

            if name == "mem_sleep":
                st.gc_orphan_entities()
                evicted = st.evict_to_low_water(float(args.get("target_water", 0.90)))
                self._save(st)
                self._last_active = time.monotonic()
                return {"evicted": evicted, "pressure": round(st.pressure(), 4)}

            raise ValueError(f"unknown tool: {name}")


def _read_message(inp) -> tuple[Optional[dict[str, Any]], bool]:
    """Read one JSON-RPC message; returns (msg, uses_content_length)."""
    while True:
        line = inp.readline()
        if not line:
            return None, False
        s = line.strip()
        if not s:
            continue
        if s.lower().startswith(b"content-length:"):
            length = int(s.split(b":", 1)[1].strip())
            while True:
                hdr = inp.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = inp.read(length)
            return json.loads(body.decode("utf-8")), True
        return json.loads(s.decode("utf-8")), False


def _write_message(out, msg: dict[str, Any], framed: bool) -> None:
    payload = json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if framed:
        out.write(f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload)
    else:
        out.write(payload + b"\n")
    out.flush()


def serve(rt: MemKernelRuntime) -> int:
    raw_in = sys.stdin.buffer
    raw_out = sys.stdout.buffer
    # Redirect Python stdout to stderr so no stray prints ever corrupt MCP JSON-RPC framing
    sys.stdout = sys.stderr

    try:
        while True:
            try:
                msg, framed = _read_message(raw_in)
            except Exception as e:
                _write_message(raw_out, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(e)}}, False)
                continue
            if msg is None:
                return 0

            req_id = msg.get("id")
            method = msg.get("method", "")
            params = msg.get("params") or {}

            # Notifications have no id and expect no response
            if req_id is None and method.startswith("notifications/"):
                continue

            try:
                if method == "initialize":
                    proto = params.get("protocolVersion") or "2024-11-05"
                    res = {
                        "protocolVersion": proto,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                    }
                    if req_id is not None:
                        _write_message(raw_out, {"jsonrpc": "2.0", "id": req_id, "result": res}, framed)
                    rt.start_background_tasks()
                    continue
                elif method == "ping":
                    res = {}
                elif method == "tools/list":
                    res = {"tools": TOOLS}
                elif method == "tools/call":
                    tname = str(params.get("name", ""))
                    targs = params.get("arguments") or {}
                    try:
                        data = rt.call(tname, targs)
                        res = {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}], "isError": False}
                    except Exception as te:
                        res = {"content": [{"type": "text", "text": f"{type(te).__name__}: {te}"}], "isError": True}
                else:
                    _write_message(raw_out, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}, framed)
                    continue

                if req_id is not None:
                    _write_message(raw_out, {"jsonrpc": "2.0", "id": req_id, "result": res}, framed)
            except Exception as e:
                if req_id is not None:
                    _write_message(raw_out, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(e)}}, framed)
    finally:
        rt.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="MemKernel local MCP stdio server")
    ap.add_argument("--snapshot", default=os.environ.get("MEMKERNEL_SNAPSHOT", str(Path.home() / ".cache/memkernel/mcp_memory.npz")))
    ap.add_argument("--capacity-kb", type=int, default=None)
    ap.add_argument("--backend", default=None, help="Override retrieval backend (default: llama_cpp on Mac Metal)")
    ap.add_argument(
        "--keep-warm",
        type=float,
        default=float(os.environ.get("MEMKERNEL_KEEP_WARM_SECONDS", "0") or "0"),
        help="Opt-in active idle window in seconds to ping Metal every 750ms (0 disables to save laptop battery)",
    )
    args = ap.parse_args()
    return serve(MemKernelRuntime(Path(args.snapshot), capacity_kb=args.capacity_kb, backend=args.backend, keep_warm_s=args.keep_warm))


if __name__ == "__main__":
    sys.exit(main())
