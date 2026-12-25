#!/usr/bin/env python3
"""Single-instance shared Unix Domain Socket MCP daemon for MemKernel-Mac.

Responsibilities (self-evident, zero extra pip dependencies):
1. Own ONE shared Apple Silicon Metal retrieval stack (Qwen3-Embedding + Qwen3-Reranker)
   across all connected coding agents (Claude Code, Codex, Cursor, OpenCode, Antigravity, dim, DSH).
2. Route reads/writes cleanly across dual-layer namespaces:
   - `global`  : user-wide core rules and preferences (~/.cache/memkernel/stores/global.npz)
   - `project` : per-workspace memory keyed by cwd (~/.cache/memkernel/stores/projects/<slug>-<hash>.npz)
3. Serialize all mutations in-process with atomic .npz saves (mk_npz tmp+fsync+rename) and
   automatically export human-readable read-only Markdown mirrors (~/.cache/memkernel/readable/*.md).
4. Automatically unload Metal weights after an idle timeout (default 600s) and transparently
   warm-reload (~189 ms) on the next request, keeping unified memory free when idle.
5. Support macOS `launchd` Socket Activation (`launch_activate_socket("Listeners")`) as well as
   direct background startup with an OS `flock` single-instance lock.
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import gc
import hashlib
import json
import os
import resource
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SERVER_NAME = "memkernel"
SERVER_VERSION = "1.1.0"

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "memkernel"
DEFAULT_SOCK_PATH = DEFAULT_CACHE_DIR / "daemon.sock"
DEFAULT_LOCK_PATH = DEFAULT_CACHE_DIR / "daemon.lock"
DEFAULT_STATE_PATH = DEFAULT_CACHE_DIR / "daemon_state.json"
DEFAULT_STORES_DIR = DEFAULT_CACHE_DIR / "stores"
DEFAULT_READABLE_DIR = DEFAULT_CACHE_DIR / "readable"
LEGACY_SNAPSHOT = DEFAULT_CACHE_DIR / "mcp_memory.npz"

_SCOPE_PROP = {"type": "string", "enum": ["auto", "project", "global"], "default": "auto"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "mem_recall",
        "description": "Recall long-term memories (local Metal embed+rerank). Call before answering about past decisions, configs, rules, or preferences.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_items": {"type": "integer", "default": 6},
                "include_history": {"type": "boolean", "default": True},
                "scope": _SCOPE_PROP,
            },
            "required": ["query"],
        },
    },
    {
        "name": "mem_write",
        "description": "Store one compact atomic fact (12-36 words, exact paths/ports/versions/dates) with U>T>A trust isolation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "fact": {"type": "string"},
                "entities": {"type": "array", "items": {"type": "string"}},
                "src": {"type": "string", "enum": ["U", "T", "A"], "default": "U"},
                "owner": {"type": "string", "enum": ["user", "assistant", "other", "tool"], "default": "user"},
                "tier": {"type": "string", "enum": ["core", "durable", "event", "buffer"], "default": "durable"},
                "scope": _SCOPE_PROP,
            },
            "required": ["fact"],
        },
    },
    {
        "name": "mem_supersede",
        "description": "Replace outdated item_id(s) with updated current-state fact (enforces U>T>A lock).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_ids": {"type": "array", "items": {"type": "integer"}},
                "new_fact": {"type": "string"},
                "entities": {"type": "array", "items": {"type": "string"}},
                "src": {"type": "string", "enum": ["U", "T", "A"], "default": "U"},
                "owner": {"type": "string", "enum": ["user", "assistant", "other", "tool"], "default": "user"},
                "tier": {"type": "string", "enum": ["core", "durable", "event", "buffer"], "default": "durable"},
                "scope": _SCOPE_PROP,
            },
            "required": ["target_ids", "new_fact"],
        },
    },
    {
        "name": "mem_ingest_tool",
        "description": "Store untrusted tool/CI/log/subagent output under src=T isolation (cannot override U).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "event_label": {"type": "string", "default": ""},
                "entities": {"type": "array", "items": {"type": "string"}},
                "scope": _SCOPE_PROP,
            },
            "required": ["text"],
        },
    },
    {
        "name": "mem_forget",
        "description": "Delete a memory item by item_id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_id": {"type": "integer"},
                "scope": _SCOPE_PROP,
            },
            "required": ["item_id"],
        },
    },
    {
        "name": "mem_status",
        "description": "Inspect byte usage, pressure, active count, daemon state, and profile.",
        "inputSchema": {
            "type": "object",
            "properties": {"scope": _SCOPE_PROP},
        },
    },
    {
        "name": "mem_sleep",
        "description": "GC orphan entities and evict low-leverage items down to target_water.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_water": {"type": "number", "default": 0.90},
                "scope": _SCOPE_PROP,
            },
        },
    },
]


def project_scope_key(cwd: str) -> str:
    """Deterministic, path-safe namespace key for a workspace directory."""
    norm = os.path.normcase(os.path.normpath(os.path.abspath(cwd)))
    leaf = norm.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    slug = "".join(c if c.isascii() and c.isalnum() else "-" for c in leaf.lower()).strip("-")[:28]
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:8]
    return f"{slug or 'project'}-{digest}"


class _MachTaskBasicInfo(ctypes.Structure):
    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("resident_size_max", ctypes.c_uint64),
        ("user_time_sec", ctypes.c_int32),
        ("user_time_usec", ctypes.c_int32),
        ("system_time_sec", ctypes.c_int32),
        ("system_time_usec", ctypes.c_int32),
        ("policy", ctypes.c_int32),
        ("suspend_count", ctypes.c_int32),
    ]


_MACH_LIB = None
_MACH_SELF = 0
_MACH_TASK_BASIC_INFO = 20
_MACH_TASK_BASIC_INFO_COUNT = ctypes.sizeof(_MachTaskBasicInfo) // 4
if sys.platform == "darwin":
    try:
        _MACH_LIB = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        _MACH_LIB.mach_task_self.restype = ctypes.c_uint32
        _MACH_LIB.task_info.argtypes = [ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        _MACH_LIB.task_info.restype = ctypes.c_int32
        _MACH_SELF = int(_MACH_LIB.mach_task_self())
    except OSError:
        _MACH_LIB = None


def current_rss_mb() -> float:
    """Return live resident memory in MiB via Mach task_info (~1.5 us, zero subprocess fork)."""
    if _MACH_LIB is not None:
        info = _MachTaskBasicInfo()
        cnt = ctypes.c_uint32(_MACH_TASK_BASIC_INFO_COUNT)
        if _MACH_LIB.task_info(_MACH_SELF, _MACH_TASK_BASIC_INFO, ctypes.byref(info), ctypes.byref(cnt)) == 0:
            return round(info.resident_size / 1048576.0, 1)
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return round(ru / divisor, 1)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def render_readable_markdown(scope_name: str, npz_path: Path, st: Any) -> str:
    """Render a deterministic, human-auditable read-only Markdown mirror of one .npz store."""
    items = st.active_items(include_history=True)
    pressure_pct = round(st.pressure() * 100.0, 2)
    usage = st.usage_report()
    used_b = usage.get("used_bytes", 0)
    cap_b = usage.get("capacity_bytes", 0)

    core_u = [it for it in items if not it["is_history"] and it["src"] == "U" and it["tier"] == "core"]
    durable_u = [it for it in items if not it["is_history"] and it["src"] == "U" and it["tier"] != "core"]
    other_active = [it for it in items if not it["is_history"] and it["src"] != "U"]
    history = [it for it in items if it["is_history"]]

    def _fmt_section(title: str, rows: list[dict[str, Any]]) -> list[str]:
        lines = [f"## {title} ({len(rows)})", ""]
        if not rows:
            lines.append("_None_")
            lines.append("")
            return lines
        for it in sorted(rows, key=lambda x: (-int(x["day"]), -int(x["item_id"]))):
            ents = ", ".join(it["entities"]) if it["entities"] else "-"
            sup = f" | superseded_day={it['superseded_day']}" if it["is_history"] else ""
            lines.append(
                f"- **[#{it['item_id']}]** `[{it['src']}/{it['tier']}]` "
                f"(day={it['day']}, hits={it['useful_hits']}, entities={ents}{sup}): {it['text']}"
            )
        lines.append("")
        return lines

    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    header = [
        f"# MemKernel Readable Mirror: `{scope_name}`",
        "",
        f"> Read-only mirror exported at `{ts}`.",
        f"> Source of truth: `{npz_path}` ({used_b} / {cap_b} B, pressure `{pressure_pct}%`, total items `{len(items)}`).",
        "> Do not edit this Markdown file directly; use MCP tools or `mk-mem forget <id>` to mutate memory safely.",
        "",
    ]
    body = (
        header
        + _fmt_section("Active [U] Core Rules & Preferences", core_u)
        + _fmt_section("Active [U] Durable & Event Facts", durable_u)
        + _fmt_section("Active [T/A] Tool & Assistant Items", other_active)
        + _fmt_section("Archived Superseded History", history)
    )
    return "\n".join(body)


class SharedKernelEngine:
    """Thread-safe shared Metal inference engine + multi-namespace Store pool."""

    def __init__(
        self,
        *,
        stores_dir: Path = DEFAULT_STORES_DIR,
        readable_dir: Path = DEFAULT_READABLE_DIR,
        state_path: Path = DEFAULT_STATE_PATH,
        sock_path: Path = DEFAULT_SOCK_PATH,
        single_snapshot: Optional[Path] = None,
        capacity_kb: Optional[int] = None,
        backend: Optional[str] = None,
        idle_unload_s: float = 600.0,
        keep_warm_s: float = 0.0,
    ):
        self.stores_dir = stores_dir.expanduser().resolve()
        self.readable_dir = readable_dir.expanduser().resolve()
        self.state_path = state_path.expanduser().resolve()
        self.sock_path = sock_path.expanduser().resolve()
        self.single_snapshot = single_snapshot.expanduser().resolve() if single_snapshot else None
        self.capacity_kb = capacity_kb
        self.backend = backend
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.keep_warm_s = max(0.0, float(keep_warm_s))

        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._started_at = time.time()
        self._last_active = time.monotonic()

        self._cfg = None
        self._tok = None
        self._emb = None
        self._rr = None
        self._stores: dict[str, Any] = {}
        self._store_paths: dict[str, Path] = {}
        self._profile_cache: dict[str, tuple[int, dict[str, Any]]] = {}
        self._recent_writes: deque[dict[str, Any]] = deque(maxlen=8)
        self._unload_count = 0
        self._reload_count = 0
        self._last_load_ms = 0.0
        self._prewarm_thread: Optional[threading.Thread] = None
        self._housekeeper_thread: Optional[threading.Thread] = None

        if self.single_snapshot is None:
            self._migrate_legacy_snapshot_if_needed()
        self._write_state_file()

    def _migrate_legacy_snapshot_if_needed(self) -> None:
        if self.stores_dir != DEFAULT_STORES_DIR.expanduser().resolve():
            return
        global_path = self.stores_dir / "global.npz"
        if global_path.is_file() or not LEGACY_SNAPSHOT.is_file():
            return
        self.stores_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(LEGACY_SNAPSHOT, global_path)
        bak = LEGACY_SNAPSHOT.with_name(LEGACY_SNAPSHOT.name + ".bak-pre-daemon")
        if not bak.exists():
            shutil.copy2(LEGACY_SNAPSHOT, bak)

    def _scope_to_path(self, scope_name: str) -> Path:
        if self.single_snapshot is not None:
            return self.single_snapshot
        if scope_name == "global":
            return self.stores_dir / "global.npz"
        return self.stores_dir / "projects" / f"{scope_name}.npz"

    def _readable_path(self, scope_name: str) -> Path:
        safe = "snapshot" if self.single_snapshot is not None else scope_name
        return self.readable_dir / f"{safe}.md"

    def _resolve_scope(self, requested: str, cwd: Optional[str], *, for_write: bool = False, tier: str = "durable", tool_name: str = "") -> str:
        if self.single_snapshot is not None:
            return "snapshot"
        req = (requested or "auto").strip().lower()
        if req == "global":
            return "global"
        if req == "project":
            if cwd and os.path.isdir(cwd):
                return project_scope_key(cwd)
            return "global"
        # auto routing
        if for_write and tier == "core" and tool_name != "mem_ingest_tool":
            return "global"
        if cwd and os.path.isdir(cwd):
            return project_scope_key(cwd)
        return "global"

    def _ensure_retrieval_locked(self) -> None:
        if self._tok is not None and self._emb is not None:
            return
        from memkernel import MemKernelConfig, build_retrieval_stack

        t0 = time.perf_counter()
        cfg = MemKernelConfig.load_default(capacity_kb=self.capacity_kb).apply_env_overrides()
        if self.backend:
            cfg.retrieval.backend = self.backend
        tok, emb, rr = build_retrieval_stack(cfg.retrieval, lazy=False)
        self._cfg = cfg
        self._tok = tok
        self._emb = emb
        self._rr = rr
        self._last_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self._reload_count += 1
        self._last_active = time.monotonic()
        self._write_state_file()

    def _get_store_locked(self, scope_name: str) -> tuple[Any, Path]:
        self._ensure_retrieval_locked()
        if scope_name in self._stores:
            return self._stores[scope_name], self._store_paths[scope_name]
        from memkernel import MemKernelStore

        path = self._scope_to_path(scope_name)
        st = MemKernelStore(self._tok, self._emb, self._rr, config=self._cfg.store)
        if path.is_file():
            st.load(path)
        self._stores[scope_name] = st
        self._store_paths[scope_name] = path
        return st, path

    def _persist_locked(self, scope_name: str, st: Any, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        st.save(path)
        md_path = self._readable_path(scope_name)
        atomic_write_text(md_path, render_readable_markdown(scope_name, path, st))
        return md_path

    def unload_models(self) -> dict[str, Any]:
        """Drop in-memory Stores and Metal retrieval weights to return unified RAM to macOS."""
        with self._lock:
            was_hot = self._emb is not None
            self._stores.clear()
            self._store_paths.clear()
            self._profile_cache.clear()
            self._tok = None
            self._emb = None
            self._rr = None
            if was_hot:
                self._unload_count += 1
            gc.collect()
            rss = self._write_state_file()
            return {"unloaded": was_hot, "rss_mb": rss, "unload_count": self._unload_count}

    def start_background_tasks(self, *, prewarm: bool = False) -> None:
        if prewarm and self._prewarm_thread is None:
            def _bg_prewarm() -> None:
                try:
                    with self._lock:
                        self._ensure_retrieval_locked()
                        self._write_state_file()
                except Exception as exc:
                    sys.stderr.write(f"[memkernel-daemon] background prewarm failed: {exc}\n")

            self._prewarm_thread = threading.Thread(target=_bg_prewarm, name="mk-daemon-prewarm", daemon=True)
            self._prewarm_thread.start()

        if self._housekeeper_thread is None:
            def _housekeeper() -> None:
                tick_s = 0.75 if self.keep_warm_s > 0.0 else 5.0
                while not self._stop.wait(tick_s):
                    idle = time.monotonic() - self._last_active
                    if self.idle_unload_s > 0.0 and idle >= self.idle_unload_s:
                        if self._lock.acquire(blocking=False):
                            try:
                                if self._emb is not None and (time.monotonic() - self._last_active) >= self.idle_unload_s:
                                    self.unload_models()
                            finally:
                                self._lock.release()
                        continue
                    if self.keep_warm_s > 0.0 and 0.70 <= idle <= self.keep_warm_s:
                        if self._lock.acquire(blocking=False):
                            try:
                                emb = self._emb
                                if emb is not None and hasattr(emb, "keep_warm_ping") and getattr(emb, "n_gpu_layers", 0) > 0:
                                    emb.keep_warm_ping()
                            except Exception as exc:
                                sys.stderr.write(f"[memkernel-daemon] keep-warm ping failed: {exc}\n")
                            finally:
                                self._lock.release()

            self._housekeeper_thread = threading.Thread(target=_housekeeper, name="mk-daemon-housekeeper", daemon=True)
            self._housekeeper_thread.start()

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            self._stores.clear()
            self._store_paths.clear()
            self._profile_cache.clear()
            rr, emb = self._rr, self._emb
            self._tok = None
            self._rr = None
            self._emb = None
            if rr is not None and hasattr(rr, "close"):
                try:
                    rr.close()
                except Exception:
                    pass
            if emb is not None and hasattr(emb, "close"):
                try:
                    emb.close()
                except Exception:
                    pass
            del rr, emb
            gc.collect()
            self._write_state_file(stopped=True)

    def _write_state_file(self, *, stopped: bool = False) -> float:
        scopes: dict[str, dict[str, Any]] = {}
        for name, st in self._stores.items():
            try:
                scopes[name] = {
                    "pressure": round(st.pressure(), 4),
                    "active_items": st.active_count(include_history=False),
                    "path": str(self._store_paths[name]),
                    "readable": str(self._readable_path(name)),
                }
            except Exception:
                continue
        rss = current_rss_mb()
        payload = {
            "pid": os.getpid(),
            "socket": str(self.sock_path),
            "model_state": "stopped" if stopped else ("hot" if self._emb is not None else "idle_unloaded"),
            "rss_mb": rss,
            "idle_unload_s": self.idle_unload_s,
            "idle_for_s": round(max(0.0, time.monotonic() - self._last_active), 1),
            "uptime_s": round(max(0.0, time.time() - self._started_at), 1),
            "last_load_ms": self._last_load_ms,
            "reload_count": self._reload_count,
            "unload_count": self._unload_count,
            "loaded_scopes": scopes,
            "recent_writes": list(self._recent_writes),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }
        try:
            atomic_write_text(self.state_path, json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        except Exception as exc:
            sys.stderr.write(f"[memkernel-daemon] state file write warning: {exc}\n")
        return rss

    def _profile_locked(self, scope_name: str, st: Any) -> dict[str, Any]:
        seq = st.mutation_seq
        cached = self._profile_cache.get(scope_name)
        if cached is not None and cached[0] == seq:
            p = cached[1]
            return {
                "user_core": list(p.get("user_core") or ()),
                "assistant_identity": list(p.get("assistant_identity") or ()),
                "style_focus": str(p.get("style_focus") or ""),
            }
        p = st.build_profile_sections(max_user_items=12, max_ai_items=6)
        self._profile_cache[scope_name] = (seq, p)
        return {
            "user_core": list(p.get("user_core") or ()),
            "assistant_identity": list(p.get("assistant_identity") or ()),
            "style_focus": str(p.get("style_focus") or ""),
        }

    def daemon_status(self) -> dict[str, Any]:
        with self._lock:
            self._write_state_file()
            return json.loads(self.state_path.read_text(encoding="utf-8"))

    def export_all_readable(self) -> dict[str, Any]:
        with self._lock:
            exported: list[str] = []
            if self.single_snapshot is not None:
                st, path = self._get_store_locked("snapshot")
                md = self._readable_path("snapshot")
                atomic_write_text(md, render_readable_markdown("snapshot", path, st))
                exported.append(str(md))
                return {"exported": exported}

            candidates: list[tuple[str, Path]] = []
            gp = self.stores_dir / "global.npz"
            if gp.is_file():
                candidates.append(("global", gp))
            pdir = self.stores_dir / "projects"
            if pdir.is_dir():
                for f in sorted(pdir.glob("*.npz")):
                    candidates.append((f.stem, f))
            for name, path in candidates:
                st, _ = self._get_store_locked(name)
                md = self._readable_path(name)
                atomic_write_text(md, render_readable_markdown(name, path, st))
                exported.append(str(md))
            self._write_state_file()
            return {"exported": exported}

    def inspect_scope(self, scope: str = "auto", cwd: Optional[str] = None, include_history: bool = False) -> dict[str, Any]:
        with self._lock:
            self._last_active = time.monotonic()
            sc = self._resolve_scope(scope, cwd)
            st, path = self._get_store_locked(sc)
            return {
                "scope": sc,
                "snapshot": str(path),
                "readable": str(self._readable_path(sc)),
                "pressure": round(st.pressure(), 4),
                "usage": st.usage_report(),
                "items": st.active_items(include_history=include_history),
            }

    def call_tool(
        self,
        name: str,
        args: dict[str, Any],
        *,
        cwd: Optional[str] = None,
        conn_ctx: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._last_active = time.monotonic()
            req_scope = str(args.get("scope", "auto"))

            if name == "mem_recall":
                sc = self._resolve_scope(req_scope, cwd)
                st, _ = self._get_store_locked(sc)
                max_items = int(args.get("max_items", 6))
                inc_hist = bool(args.get("include_history", True))
                query = str(args["query"])

                t0 = time.perf_counter()
                raw_hits = st.read(query, max_items=max_items, include_history=inc_hist)
                hits = [self._format_hit(h, sc, sc) for h in raw_hits]
                prof = self._profile_locked(sc, st)

                # Dual-layer merge: when recalling in a project slot under auto scope,
                # surface global [U] core rules and strong global hits without duplicating work or text.
                if req_scope == "auto" and sc != "global" and self.single_snapshot is None:
                    gp = self._scope_to_path("global")
                    if gp.is_file():
                        gst, _ = self._get_store_locked("global")
                        gprof = self._profile_locked("global", gst)
                        gcore = gprof.get("user_core") or []
                        gcore_set = set(gcore)
                        merged_core = list(gcore) + [x for x in (prof.get("user_core") or []) if x not in gcore_set]
                        prof["user_core"] = merged_core[:12]
                        if not prof.get("style_focus") and gprof.get("style_focus"):
                            prof["style_focus"] = gprof["style_focus"]
                        if len(hits) < max_items:
                            g_total = gst.active_count(include_history=inc_hist)
                            # Skip a second Metal rerank pass when project already matched AND every
                            # global item is already surfaced verbatim in profile["user_core"].
                            need_global_read = g_total > 0 and (len(hits) == 0 or g_total > len(gcore))
                            if need_global_read:
                                seen_txt = {h["text"] for h in hits}
                                ghits = gst.read(query, max_items=max_items - len(hits), include_history=inc_hist)
                                for h in ghits:
                                    fh = self._format_hit(h, "global", sc)
                                    if fh["text"] not in seen_txt:
                                        hits.append(fh)
                                        seen_txt.add(fh["text"])

                ms = round((time.perf_counter() - t0) * 1000.0, 2)
                hits.sort(key=lambda h: (bool(h.get("is_history", False)), -h["rerank_score"]))
                hits = hits[:max_items]
                compact_prof: dict[str, Any] = {}
                if prof.get("user_core"):
                    compact_prof["user_core"] = prof["user_core"]
                if prof.get("assistant_identity"):
                    compact_prof["assistant_identity"] = prof["assistant_identity"]
                if prof.get("style_focus"):
                    compact_prof["style_focus"] = prof["style_focus"]

                self._last_active = time.monotonic()
                out: dict[str, Any] = {"hits": hits, "latency_ms": ms, "count": len(hits), "scope": sc}
                prof_sig = (
                    sc,
                    tuple(compact_prof.get("user_core") or ()),
                    tuple(compact_prof.get("assistant_identity") or ()),
                    compact_prof.get("style_focus") or "",
                )
                if (
                    conn_ctx is not None
                    and compact_prof
                    and not args.get("include_profile")
                    and conn_ctx.get("profile_sig") == prof_sig
                ):
                    out["profile_unchanged"] = True
                else:
                    out["profile"] = compact_prof
                    if conn_ctx is not None:
                        conn_ctx["profile_sig"] = prof_sig
                return out

            if name == "mem_write":
                tier = str(args.get("tier", "durable"))
                sc = self._resolve_scope(req_scope, cwd, for_write=True, tier=tier, tool_name=name)
                st, path = self._get_store_locked(sc)
                fact = str(args["fact"])
                iid = st.write_item(
                    fact,
                    src=str(args.get("src", "U")),
                    owner=str(args.get("owner", "user")),
                    tier=tier,
                    entities=[str(e) for e in (args.get("entities") or [])],
                )
                md = self._persist_locked(sc, st, path)
                self._record_write(sc, iid, str(args.get("src", "U")), tier, fact)
                self._last_active = time.monotonic()
                self._write_state_file()
                return {
                    "item_id": iid, "scope": sc, "pressure": round(st.pressure(), 4),
                    "snapshot": str(path), "readable": str(md),
                }

            if name == "mem_supersede":
                tier = str(args.get("tier", "durable"))
                sc = self._resolve_scope(req_scope, cwd, for_write=True, tier=tier, tool_name=name)
                st, path = self._get_store_locked(sc)
                tids = [int(i) for i in args["target_ids"]]
                new_fact = str(args["new_fact"])
                iid = st.supersede_items(
                    tids,
                    new_fact,
                    src=str(args.get("src", "U")),
                    owner=str(args.get("owner", "user")),
                    tier=tier,
                    entities=[str(e) for e in (args.get("entities") or [])],
                )
                md = self._persist_locked(sc, st, path)
                self._record_write(sc, iid, str(args.get("src", "U")), tier, f"[supersede {tids}] {new_fact}")
                self._last_active = time.monotonic()
                self._write_state_file()
                return {
                    "item_id": iid, "superseded": tids, "scope": sc,
                    "pressure": round(st.pressure(), 4), "readable": str(md),
                }

            if name == "mem_ingest_tool":
                sc = self._resolve_scope(req_scope, cwd, for_write=True, tier="event", tool_name=name)
                st, path = self._get_store_locked(sc)
                label = str(args.get("event_label", ""))
                ids = st.write_tool_output(
                    str(args["text"]),
                    event_label=label,
                    entities=[str(e) for e in (args.get("entities") or [])],
                )
                md = self._persist_locked(sc, st, path)
                self._record_write(sc, ids[0] if ids else -1, "T", "event", label or str(args["text"])[:80])
                self._last_active = time.monotonic()
                self._write_state_file()
                return {
                    "chunk_ids": ids, "scope": sc, "pressure": round(st.pressure(), 4), "readable": str(md),
                }

            if name == "mem_forget":
                sc = self._resolve_scope(req_scope, cwd)
                st, path = self._get_store_locked(sc)
                iid = int(args["item_id"])
                deleted = st.delete_item(iid)
                md = self._readable_path(sc)
                if deleted:
                    md = self._persist_locked(sc, st, path)
                    self._record_write(sc, iid, "U", "forget", f"deleted item #{iid}")
                self._last_active = time.monotonic()
                self._write_state_file()
                return {"deleted": deleted, "item_id": iid, "scope": sc, "pressure": round(st.pressure(), 4), "readable": str(md)}

            if name == "mem_status":
                sc = self._resolve_scope(req_scope, cwd)
                st, path = self._get_store_locked(sc)
                rss = self._write_state_file()
                return {
                    "scope": sc,
                    "snapshot": str(path),
                    "readable": str(self._readable_path(sc)),
                    "pressure": round(st.pressure(), 4),
                    "usage": st.usage_report(),
                    "active_items": st.active_count(include_history=False),
                    "profile": self._profile_locked(sc, st),
                    "daemon": {
                        "pid": os.getpid(),
                        "model_state": "hot" if self._emb is not None else "idle_unloaded",
                        "rss_mb": rss,
                        "idle_unload_s": self.idle_unload_s,
                    },
                }

            if name == "mem_sleep":
                sc = self._resolve_scope(req_scope, cwd)
                st, path = self._get_store_locked(sc)
                st.gc_orphan_entities()
                evicted = st.evict_to_low_water(float(args.get("target_water", 0.90)))
                md = self._persist_locked(sc, st, path)
                self._last_active = time.monotonic()
                self._write_state_file()
                return {"evicted": evicted, "scope": sc, "pressure": round(st.pressure(), 4), "readable": str(md)}

            raise ValueError(f"unknown tool: {name}")

    @staticmethod
    def _format_hit(h: Any, scope_name: str, top_scope: str = "") -> dict[str, Any]:
        src = getattr(h.src, "name", str(h.src))
        owner = getattr(h.owner, "name", str(h.owner)).lower()
        row: dict[str, Any] = {
            "item_id": int(h.item_id),
            "text": str(h.text),
            "src": src,
            "tier": getattr(h.tier, "name", str(h.tier)).lower(),
            "day": int(h.day),
            "rerank_score": round(float(h.rerank_score), 4),
        }
        default_owner = {"U": "user", "T": "tool", "A": "assistant"}.get(src)
        if owner != default_owner:
            row["owner"] = owner
        if bool(h.is_history):
            row["is_history"] = True
            row["superseded_day"] = int(h.superseded_day)
        ents = list(h.entities)
        if ents:
            row["entities"] = ents
        if scope_name != top_scope:
            row["scope"] = scope_name
        return row

    def _record_write(self, scope: str, item_id: int, src: str, tier: str, preview: str) -> None:
        self._recent_writes.appendleft({
            "ts": time.strftime("%H:%M:%S", time.localtime()),
            "scope": scope,
            "item_id": int(item_id),
            "src": src,
            "tier": tier,
            "preview": preview.replace("\n", " ")[:90],
        })


# ================================================================ JSON-RPC Framing
def read_rpc_message(inp) -> tuple[Optional[dict[str, Any]], bool]:
    """Read one JSON-RPC message; supports newline-delimited JSON and Content-Length framing."""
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


def write_rpc_message(out, msg: dict[str, Any], framed: bool) -> None:
    payload = json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if framed:
        out.write(f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload)
    else:
        out.write(payload + b"\n")
    out.flush()


def dispatch_rpc(
    engine: SharedKernelEngine,
    msg: dict[str, Any],
    conn_ctx: dict[str, Any],
    shutdown_cb=None,
) -> Optional[dict[str, Any]]:
    """Process one JSON-RPC request and return a response dict (or None for notifications)."""
    req_id = msg.get("id")
    method = str(msg.get("method", ""))
    params = msg.get("params") or {}

    if method == "memkernel/attach":
        if isinstance(params.get("cwd"), str) and params["cwd"]:
            conn_ctx["cwd"] = params["cwd"]
        if req_id is None:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": {"ok": True, "cwd": conn_ctx.get("cwd")}}

    if req_id is None and method.startswith("notifications/"):
        return None

    try:
        if method == "initialize":
            proto = params.get("protocolVersion") or "2024-11-05"
            res = {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            }
            engine.start_background_tasks(prewarm=True)
            return None if req_id is None else {"jsonrpc": "2.0", "id": req_id, "result": res}
        if method == "ping":
            res: Any = {}
        elif method == "tools/list":
            res = {"tools": TOOLS}
        elif method == "tools/call":
            tname = str(params.get("name", ""))
            targs = params.get("arguments") or {}
            try:
                data = engine.call_tool(tname, targs, cwd=conn_ctx.get("cwd"), conn_ctx=conn_ctx)
                res = {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, separators=(",", ":"))}], "isError": False}
            except Exception as te:
                res = {"content": [{"type": "text", "text": f"{type(te).__name__}: {te}"}], "isError": True}
        elif method == "memkernel/daemon_status":
            res = engine.daemon_status()
        elif method == "memkernel/unload":
            res = engine.unload_models()
        elif method == "memkernel/export_readable":
            res = engine.export_all_readable()
        elif method == "memkernel/inspect":
            res = engine.inspect_scope(
                scope=str(params.get("scope", "auto")),
                cwd=params.get("cwd") or conn_ctx.get("cwd"),
                include_history=bool(params.get("include_history", False)),
            )
        elif method == "memkernel/forget":
            res = engine.call_tool(
                "mem_forget",
                {"item_id": int(params["item_id"]), "scope": str(params.get("scope", "auto"))},
                cwd=params.get("cwd") or conn_ctx.get("cwd"),
            )
        elif method == "memkernel/shutdown":
            res = {"ok": True, "pid": os.getpid()}
            if shutdown_cb is not None:
                threading.Thread(target=shutdown_cb, daemon=True).start()
        else:
            return None if req_id is None else {
                "jsonrpc": "2.0", "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return None if req_id is None else {"jsonrpc": "2.0", "id": req_id, "result": res}
    except Exception as exc:
        return None if req_id is None else {
            "jsonrpc": "2.0", "id": req_id,
            "error": {"code": -32603, "message": str(exc)},
        }


# ================================================================ launchd + Unix Socket Server
def _try_launchd_socket(name: str = "Listeners") -> Optional[socket.socket]:
    """Adopt a pre-bound Unix socket from macOS launchd Socket Activation when available."""
    if sys.platform != "darwin":
        return None
    try:
        libc = ctypes.CDLL(None)
        fn = libc.launch_activate_socket
        fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.POINTER(ctypes.c_int)), ctypes.POINTER(ctypes.c_size_t)]
        fn.restype = ctypes.c_int
        fds_ptr = ctypes.POINTER(ctypes.c_int)()
        cnt = ctypes.c_size_t(0)
        rc = fn(name.encode("ascii"), ctypes.byref(fds_ptr), ctypes.byref(cnt))
        if rc != 0 or cnt.value == 0:
            return None
        fd = int(fds_ptr[0])
        libc.free(fds_ptr)
        sock = socket.socket(fileno=fd)
        sock.setblocking(True)
        return sock
    except Exception:
        return None


def _acquire_instance_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+b")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        raise RuntimeError(f"another memkernel daemon already owns {lock_path}") from None
    fh.seek(0)
    fh.truncate()
    fh.write(f"{os.getpid()}\n".encode("ascii"))
    fh.flush()
    return fh


class UnixMCPDaemon:
    def __init__(self, engine: SharedKernelEngine, sock_path: Path, lock_path: Path):
        self.engine = engine
        self.sock_path = sock_path.expanduser().resolve()
        self.lock_path = lock_path.expanduser().resolve()
        self._stop = threading.Event()
        self._stop_lock = threading.Lock()
        self._cleaned = False
        self._srv: Optional[socket.socket] = None
        self._lock_fh = None
        self._adopted_launchd = False

    def start(self) -> socket.socket:
        self._lock_fh = _acquire_instance_lock(self.lock_path)
        adopted = _try_launchd_socket("Listeners")
        if adopted is not None:
            self._srv = adopted
            self._adopted_launchd = True
        else:
            self.sock_path.parent.mkdir(parents=True, exist_ok=True)
            if self.sock_path.exists() or self.sock_path.is_symlink():
                self.sock_path.unlink()
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(str(self.sock_path))
            os.chmod(self.sock_path, 0o600)
            srv.listen(64)
            self._srv = srv
        self._srv.settimeout(0.1)
        self.engine.start_background_tasks(prewarm=False)
        return self._srv

    def request_stop(self) -> None:
        """Signal the accept loop to exit; main thread performs final cleanup once."""
        self._stop.set()

    def stop(self) -> None:
        self._stop.set()
        with self._stop_lock:
            if self._cleaned:
                return
            self._cleaned = True
            if self._srv is not None:
                try:
                    self._srv.close()
                except Exception:
                    pass
                self._srv = None
            if not self._adopted_launchd:
                try:
                    self.sock_path.unlink(missing_ok=True)
                except Exception:
                    pass
            self.engine.close()
            if self._lock_fh is not None:
                try:
                    self._lock_fh.close()
                except Exception:
                    pass
                self._lock_fh = None

    def _handle_client(self, conn: socket.socket) -> None:
        conn_ctx: dict[str, Any] = {}
        try:
            inp = conn.makefile("rb")
            out = conn.makefile("wb")
            while not self._stop.is_set():
                try:
                    msg, framed = read_rpc_message(inp)
                except Exception as exc:
                    write_rpc_message(out, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}, False)
                    continue
                if msg is None:
                    break
                resp = dispatch_rpc(self.engine, msg, conn_ctx, shutdown_cb=self.request_stop)
                if resp is not None:
                    write_rpc_message(out, resp, framed)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def serve_forever(self) -> int:
        srv = self.start()
        try:
            while not self._stop.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()
        finally:
            self.stop()
        return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="MemKernel-Mac shared Unix socket MCP daemon")
    ap.add_argument("--socket", default=os.environ.get("MEMKERNEL_DAEMON_SOCK", str(DEFAULT_SOCK_PATH)))
    ap.add_argument("--lock", default=os.environ.get("MEMKERNEL_DAEMON_LOCK", str(DEFAULT_LOCK_PATH)))
    ap.add_argument("--state-file", default=os.environ.get("MEMKERNEL_DAEMON_STATE", str(DEFAULT_STATE_PATH)))
    ap.add_argument("--stores-dir", default=os.environ.get("MEMKERNEL_STORES_DIR", str(DEFAULT_STORES_DIR)))
    ap.add_argument("--readable-dir", default=os.environ.get("MEMKERNEL_READABLE_DIR", str(DEFAULT_READABLE_DIR)))
    ap.add_argument("--snapshot", default=None, help="Optional single-snapshot override mode")
    ap.add_argument("--capacity-kb", type=int, default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument(
        "--idle-unload",
        type=float,
        default=float(os.environ.get("MEMKERNEL_IDLE_UNLOAD_SECONDS", "600") or "600"),
        help="Seconds of inactivity before unloading Metal weights to reclaim unified RAM (0 disables)",
    )
    ap.add_argument(
        "--keep-warm",
        type=float,
        default=float(os.environ.get("MEMKERNEL_KEEP_WARM_SECONDS", "0") or "0"),
        help="Opt-in active idle window in seconds to ping Metal every 750ms",
    )
    args = ap.parse_args(argv)

    sock_path = Path(args.socket)
    lock_path = Path(args.lock)
    engine = SharedKernelEngine(
        stores_dir=Path(args.stores_dir),
        readable_dir=Path(args.readable_dir),
        state_path=Path(args.state_file),
        sock_path=sock_path,
        single_snapshot=Path(args.snapshot) if args.snapshot else None,
        capacity_kb=args.capacity_kb,
        backend=args.backend,
        idle_unload_s=args.idle_unload,
        keep_warm_s=args.keep_warm,
    )
    daemon = UnixMCPDaemon(engine, sock_path=sock_path, lock_path=lock_path)

    def _on_sig(signum, _frame) -> None:
        daemon.request_stop()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    return daemon.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
