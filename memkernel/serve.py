"""Local HTTP memory service (`memkernel serve`): one store per project, one process per data directory.

- Loopback only. Every request needs the bearer token from `<data dir>/token`; foreign Host headers and
  anything sent by a browser are refused (DNS rebinding, CSRF).
- Writes are queued per project, committed after a short quiet period and saved atomically. A failed
  commit stays queued and is retried; failures show up in `/v1/health` and `/v1/state`.
- Trust: `/v1/ingest/turn` takes the user's own words [U] and the assistant's reply [A];
  `/v1/ingest/report` takes tool or subagent text, which can only ever become [T].
- The log never contains memory text, tokens or API keys.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from . import common as C
from .config import MemKernelConfig
from .embed import build_retrieval_stack
from .llm import build_llm_client
from .session import MemKernelSession

DEFAULT_PORT = 8849
MAX_BODY = 1024 * 1024
MAX_TEXT = 64 * 1024
MAX_QUERY = 2000
MAX_QUEUE = 200
BATCH_TURNS = 4
RETRY_CAP_S = 300.0
# Attempts before a batch is given up (and counted in `dropped`): an unreachable LLM gets over an hour,
# an LLM that keeps answering with invalid JSON gets three tries.
MAX_ATTEMPTS = 20
MAX_BAD_REPLIES = 3


class ServiceError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


# ================================================================== Data directory, token & lock
def default_data_dir() -> Path:
    """Per-user data directory. integrations/dsh/src/client.ts repeats this rule to find the token."""
    env = os.environ.get("MEMKERNEL_DATA_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "memkernel" / "serve"


def _restrict_to_user(path: Path) -> None:
    """Leave the current user as the only one with access, or raise."""
    if sys.platform != "win32":
        path.chmod(0o700 if path.is_dir() else 0o600)
        return
    system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    who = subprocess.run([str(system32 / "whoami.exe"), "/user", "/fo", "csv", "/nh"], capture_output=True, check=True)
    sid = who.stdout.decode("ascii", "ignore").strip().split('"')[-2]
    grant = f"*{sid}:(OI)(CI)F" if path.is_dir() else f"*{sid}:F"
    subprocess.run(
        [str(system32 / "icacls.exe"), str(path), "/inheritance:r", "/grant:r", grant], capture_output=True, check=True,
    )


def prepare_data_dir(path: Path) -> Path:
    if not path.is_dir():
        path.mkdir(parents=True)
        _restrict_to_user(path)
    return path.resolve()


def load_or_create_token(data_dir: Path) -> str:
    path = data_dir / "token"
    if not path.exists() or not path.read_text(encoding="ascii").strip():
        os.close(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600))
        _restrict_to_user(path)  # before the secret is written
        path.write_text(secrets.token_urlsafe(32), encoding="ascii")
    elif sys.platform != "win32":
        _restrict_to_user(path)
    return path.read_text(encoding="ascii").strip()


def lock_data_dir(data_dir: Path):
    """Take the OS lock that makes this process the only owner. The OS drops it even after a crash."""
    handle = open(data_dir / "lock", "a+b")
    try:
        if sys.platform == "win32":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError(f"another memkernel serve already owns {data_dir}") from None
    return handle


def project_key(project: str) -> str:
    """File stem for a project: a readable slug plus a hash. Never contains anything path-like."""
    norm = os.path.normcase(os.path.normpath(project))
    name = norm.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    slug = "".join(c if c.isascii() and c.isalnum() else "-" for c in name.lower()).strip("-")[:32]
    return f"{slug or 'project'}-{hashlib.sha256(norm.encode('utf-8')).hexdigest()[:16]}"


# ================================================================== One project
class Project:
    """One store. Its single writer thread commits queued jobs and saves the file."""

    def __init__(self, service: "MemoryService", key: str):
        self.key = key
        self.path = service.data_dir / f"{key}.npz"
        self.delay = service.commit_delay
        self.secret = service.api_key
        cfg = copy.deepcopy(service.config)
        self.cfg = cfg.session
        self.session = MemKernelSession(
            service.llm, service.tok, service.emb, service.rr,
            session_cfg=cfg.session, store_cfg=cfg.store, ops_cfg=cfg.ops, session_id=key,
        )
        if self.path.exists():
            try:
                self.session.load(self.path)
            except Exception as e:
                self.session.close()
                raise ServiceError(500, f"cannot load {self.path.name}; the file was left untouched: {e}") from e
        self.cond = threading.Condition()
        self.io_lock = threading.Lock()  # held while committing or saving
        self.queue: list[tuple[str, str, str]] = []  # ("turn", user, assistant) | ("report", task, text)
        self.dirty = False
        self.closing = False
        self.due = 0.0
        self.deadline = 0.0
        self.attempts = 0
        self.errors = 0
        self.dropped = 0
        self.committed = 0
        self.last_error: Optional[str] = None
        self.last_error_at: Optional[str] = None
        self.last_saved_at: Optional[str] = None
        self._profile_seq: int = -1
        self._profile_cache: list[str] = []
        self.thread = threading.Thread(target=self._run, name=f"memkernel-{key}", daemon=True)
        self.thread.start()

    # ---- requests
    def enqueue(self, job: tuple[str, str, str]) -> int:
        with self.cond:
            if self.closing:
                raise ServiceError(503, "service is shutting down")
            now = time.monotonic()
            if not self.queue:
                self.deadline = now + 10 * self.delay  # steady traffic must not postpone the commit forever
            self.queue.append(job)
            if len(self.queue) > MAX_QUEUE:
                self.queue.pop(0)
                self.dropped += 1
            if self.attempts == 0:
                self.due = min(now + self.delay, self.deadline)
            self.cond.notify_all()
            return len(self.queue)

    def recall(self, query: str, max_items: int) -> list[dict[str, Any]]:
        if len(query) > MAX_QUERY:
            query = query[:MAX_QUERY // 2] + " " + query[-MAX_QUERY // 2:]
        hits = self.session.recall(query, max_items=max_items)["hits"]
        return [
            {"text": h["text"], "src": h["src"], "day": h["day"], "superseded": h["is_history"]} for h in hits
        ]

    def profile(self) -> list[str]:
        """Lasting facts and rules about the user. [U] only: this text ends up in a system prompt."""
        st = self.session.store
        seq = st.mutation_seq
        if seq == self._profile_seq:
            return list(self._profile_cache)
        rows = [
            it for it in st.active_items(include_history=False)
            if it["src"] == "U" and it["owner"] == "user" and it["tier"] in ("core", "durable")
        ]
        rows.sort(key=lambda it: (it["tier"] != "core", -it["item_id"]))
        res = [it["text"] for it in rows[:self.cfg.profile_max_user]]
        self._profile_seq = seq
        self._profile_cache = res
        return list(res)

    def state(self, include_items: bool = False) -> dict[str, Any]:
        out = {
            "store": self.path.name,
            "pending": len(self.queue),
            "committed": self.committed,
            "dropped": self.dropped,
            "write_errors": self.errors,
            "failing": self.attempts > 0,
            "last_error": self.last_error,
            "last_error_at": self.last_error_at,
            "last_saved_at": self.last_saved_at,
            "usage": self.session.store.usage_report(),
        }
        if include_items:
            out["items"] = [
                {k: it[k] for k in ("text", "src", "owner", "tier", "day")}
                for it in self.session.store.active_items(include_history=False)
            ]
        return out

    def flush(self, timeout: float) -> bool:
        """Commit now. False when the time ran out or the queue could not be written."""
        if not self.io_lock.acquire(timeout=timeout):
            return False
        try:
            self._commit()
        finally:
            self.io_lock.release()
        return not self.queue and not self.dirty

    # ---- writer
    def _run(self) -> None:
        while True:
            with self.cond:
                while not self.closing and not (
                    (self.queue or self.dirty) and time.monotonic() >= self.due
                ):
                    wait = self.due - time.monotonic() if (self.queue or self.dirty) else None
                    self.cond.wait(wait)
                if self.closing:
                    return
            with self.io_lock:
                self._commit()

    def _commit(self) -> None:
        """Write queued jobs in order, then save. Stops at the first failure and keeps the rest queued."""
        while True:
            with self.cond:
                batch = self.queue[:1]
                if batch and batch[0][0] == "turn":
                    for job in self.queue[1:BATCH_TURNS]:
                        if job[0] != "turn":
                            break
                        batch.append(job)
            if not batch:
                break
            try:
                self._write(batch)
            except Exception as e:
                bad_reply = isinstance(e, ValueError)
                if self._failed(e) < (MAX_BAD_REPLIES if bad_reply else MAX_ATTEMPTS):
                    break
                self.dropped += len(batch)
            else:
                self.dirty = True
                self.committed += len(batch)
            with self.cond:
                self.attempts = 0
                # enqueue() may have dropped the oldest jobs meanwhile, so remove by identity
                done = {id(job) for job in batch}
                self.queue = [job for job in self.queue if id(job) not in done]
        if self.dirty:
            try:
                self._maybe_sleep()
                self._save()
            except Exception as e:
                self._failed(e)

    def _write(self, batch: list[tuple[str, str, str]]) -> None:
        kind, first, second = batch[0]
        if kind == "report":
            self.session.ingest_subagent_report(first, second)
            return
        before = self.session.write_error_count
        for _, user, assistant in batch:
            self.session.ingest_turn(user, assistant=assistant)
        self.session.flush()
        if self.session.write_error_count > before:
            raise ValueError(self.session.last_write_error)

    def _maybe_sleep(self) -> None:
        """Run the engine's own consolidation rule here, so that its failures are not mistaken for lost turns."""
        s = self.cfg
        if (
            s.auto_sleep_min_turns > 0 and self.session.turns_since_sleep >= s.auto_sleep_min_turns
            and self.session.store.pressure() >= s.auto_sleep_pressure
        ):
            try:
                self.session.sleep_now()
            except Exception as e:
                self._note_error(e)

    def _save(self) -> None:
        """Write a temp file next to the store, sync it, then replace the store in one step."""
        tmp = self.path.with_suffix(".tmp")
        self.session.save(tmp)
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp, self.path)
                break
            except PermissionError:  # Windows: a virus scanner or indexer has the file open
                if attempt == 4:
                    raise
                time.sleep(0.1 * (attempt + 1))
        self.dirty = False
        self.last_saved_at = C.now()
        if not self.queue:
            self.attempts = 0

    def _failed(self, e: Exception) -> int:
        with self.cond:
            self.attempts += 1
            self.due = time.monotonic() + min(RETRY_CAP_S, max(self.delay, 1.0) * 2 ** min(self.attempts, 10))
        self._note_error(e)
        return self.attempts

    def _note_error(self, e: Exception) -> None:
        # Provider errors can quote the request, so the text goes to the authenticated API only, not to the log.
        text = str(e)[:300]
        self.last_error = text.replace(self.secret, "***") if self.secret else text
        self.last_error_at = C.now()
        self.errors += 1
        C.log(f"write failed for {self.key} ({type(e).__name__}, {len(self.queue)} queued); see /v1/state")

    def close(self) -> None:
        with self.cond:
            self.closing = True
            self.cond.notify_all()
        self.thread.join()
        with self.io_lock:
            self._commit()
        if self.queue:
            C.log(f"{self.key}: {len(self.queue)} queued writes could not be stored before exit")
        self.session.close()


# ================================================================== Service
class MemoryService:
    """All projects of one data directory, sharing one LLM client and one set of model weights."""

    def __init__(self, config: MemKernelConfig, data_dir: Path | str, *, commit_delay: float = 3.0, mock_handler=None):
        self.data_dir = prepare_data_dir(Path(data_dir))
        self.lock_file = lock_data_dir(self.data_dir)
        try:
            self.token = load_or_create_token(self.data_dir)
            cfg = copy.deepcopy(config)
            # Conversation text must not end up in side files under the current directory.
            cfg.llm.use_cache = False
            cfg.llm.audit_path = None
            cfg.retrieval.use_cache = False
            # The writer thread retries on its own; do not let one request block it for minutes.
            cfg.llm.max_retries = min(cfg.llm.max_retries, 1)
            cfg.session.arm = "memkernel"
            cfg.session.model = cfg.session.model or cfg.llm.model
            cfg.session.window_k = BATCH_TURNS  # a batch is flushed as a whole, see Project._write
            if not cfg.session.auto_sleep_enabled:
                cfg.session.auto_sleep_min_turns = 0
            cfg.session.auto_sleep_enabled = False  # see Project._maybe_sleep
            self.config = cfg
            self.commit_delay = float(commit_delay)
            self.api_key = cfg.llm.api_key or os.environ.get(cfg.llm.api_key_env, "")
            self.llm = build_llm_client(cfg.llm, mock_handler=mock_handler)
            self.tok, self.emb, self.rr = build_retrieval_stack(cfg.retrieval, lazy=False)
            # C++ LlamaEmbedder/LlamaReranker already run Metal prewarm on GPU init; only warm CPU fallback.
            if cfg.retrieval.backend == "llama_cpp" and getattr(self.emb, "n_gpu_layers", 0) <= 0:
                self.emb.embed_query("warm up")
                if self.rr is not None:
                    self.rr.score("warm up", ["warm up"])
        except BaseException:
            self.lock_file.close()
            raise
        self.projects: dict[str, Project] = {}
        self.lock = threading.Lock()
        self.closing = False

    def project(self, name: str) -> Project:
        key = project_key(name)
        with self.lock:
            if self.closing:
                raise ServiceError(503, "service is shutting down")
            if key not in self.projects:
                self.projects[key] = Project(self, key)
            return self.projects[key]

    def health(self) -> dict[str, Any]:
        with self.lock:
            projects = list(self.projects.values())
        rows = [
            {"store": p.path.name, "pending": len(p.queue), "dropped": p.dropped, "write_errors": p.errors,
             "failing": p.attempts > 0, "last_error": p.last_error}
            for p in projects
        ]
        bad = any(r["failing"] or r["dropped"] for r in rows)
        return {"status": "degraded" if bad else "ok", "service": "memkernel", "projects": rows}

    def handle(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        if path not in ("/v1/recall", "/v1/profile", "/v1/ingest/turn", "/v1/ingest/report", "/v1/flush", "/v1/state"):
            raise ServiceError(404, "not found")
        project = self.project(_text(body, "project", limit=4096))
        if path == "/v1/recall":
            query = _text(body, "query")
            items = project.recall(query, min(_count(body, "max_items"), self.config.store.k_cand))
            return {"items": items, "profile": project.profile(), "failing": project.attempts > 0}
        if path == "/v1/profile":
            return {"profile": project.profile()}
        if path == "/v1/ingest/turn":
            # A turn needs the user's words: assistant text alone would leave the extractor to guess who spoke.
            job = ("turn", _text(body, "user"), _text(body, "assistant", required=False))
            return {"pending": project.enqueue(job)}
        if path == "/v1/ingest/report":
            job = ("report", _text(body, "task", required=False), _text(body, "text"))
            return {"pending": project.enqueue(job)}
        if path == "/v1/flush":
            return {"ok": project.flush(timeout=60.0), **project.state()}
        return project.state(include_items=body.get("items") is True)

    def close(self) -> None:
        with self.lock:
            self.closing = True
        for p in self.projects.values():
            p.close()
        self.emb.close()
        if self.rr is not None:
            self.rr.close()
        self.lock_file.close()


def _text(body: dict[str, Any], name: str, *, required: bool = True, limit: int = MAX_TEXT) -> str:
    value = body.get(name, "")
    if not isinstance(value, str):
        raise ServiceError(400, f"{name} must be a string")
    if required and not value.strip():
        raise ServiceError(400, f"{name} is required")
    if len(value) > limit:
        raise ServiceError(413, f"{name} is longer than {limit} characters")
    return value.encode("utf-8", "replace").decode("utf-8")  # lone surrogates cannot cross into C++


def _count(body: dict[str, Any], name: str, default: int = 8, limit: int = 100) -> int:
    value = body.get(name, default)
    if type(value) is not int or not 1 <= value <= limit:
        raise ServiceError(400, f"{name} must be an integer from 1 to {limit}")
    return value


# ================================================================== HTTP
class _Server(ThreadingHTTPServer):
    daemon_threads = False  # server_close() waits for running requests before the stores are closed
    allow_reuse_address = sys.platform != "win32"

    def server_bind(self) -> None:
        if sys.platform == "win32":  # nobody else may bind the same port and collect tokens
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_server(service: MemoryService, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        timeout = 15
        server_version = "memkernel"
        sys_version = ""

        def log_message(self, fmt, *args):
            pass

        def _reply(self, status: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorize(self) -> None:
            port = self.server.server_address[1]
            if self.headers.get("Host", "").lower() not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                raise ServiceError(403, "bad Host header")
            if any(self.headers.get(h) is not None for h in ("Origin", "Referer", "Sec-Fetch-Site")):
                raise ServiceError(403, "browser requests are not accepted")
            expected = f"Bearer {service.token}".encode("ascii")
            if not hmac.compare_digest(self.headers.get("Authorization", "").encode("utf-8", "replace"), expected):
                raise ServiceError(401, "missing or wrong token")

        def _body(self) -> dict[str, Any]:
            if self.headers.get_content_type() != "application/json":
                raise ServiceError(415, "Content-Type must be application/json")
            length = self.headers.get("Content-Length", "")
            if not (length.isascii() and length.isdigit()):
                raise ServiceError(411, "Content-Length is required")
            if int(length) > MAX_BODY:
                raise ServiceError(413, f"body is larger than {MAX_BODY} bytes")
            try:
                body = json.loads(self.rfile.read(int(length)).decode("utf-8"))
            except (ValueError, RecursionError):
                raise ServiceError(400, "body is not valid JSON") from None
            if not isinstance(body, dict):
                raise ServiceError(400, "body must be a JSON object")
            return body

        def _serve(self, method: str) -> None:
            try:
                self._authorize()
                if self.path == "/v1/health":
                    out = service.health()
                elif method == "POST":
                    out = service.handle(self.path, self._body())
                else:
                    raise ServiceError(405, "use POST")
                self._reply(200, out)
            except ServiceError as e:
                self._reply(e.status, {"error": str(e)})
            except OSError:
                pass  # the client went away
            except Exception as e:
                C.log(f"request failed: {self.path.split('?')[0]!r} ({type(e).__name__})")
                self._reply(500, {"error": f"internal error ({type(e).__name__})"})

        def do_GET(self):
            self._serve("GET")

        def do_POST(self):
            self._serve("POST")

    return _Server(("127.0.0.1", port), Handler)


# ================================================================== CLI
def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--config", default=None, help="Path to JSON/YAML config file")
    ap.add_argument("--provider", default="openai_compatible", help="Preset provider for the extraction LLM")
    ap.add_argument("--model", default=None, help="Override the extraction LLM model")
    ap.add_argument("--capacity-kb", type=int, default=128, help="Store size per project (without --config)")
    ap.add_argument("--data-dir", default=None, help="Stores, token and lock (default: per-user data directory)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--commit-delay", type=float, default=3.0, help="Quiet seconds before queued turns are committed")


def run(args: argparse.Namespace) -> int:
    os.umask(0o077)  # POSIX: stores are readable by this user only, also in an existing --data-dir
    if args.config:
        cfg = MemKernelConfig.from_file(args.config)
    else:
        cfg = MemKernelConfig.from_preset(args.capacity_kb, provider=args.provider)
        cfg.ops.tool_fallback_raw = False  # routine tool output without facts would crowd out real memories
    cfg.apply_env_overrides()
    if args.model:
        cfg.llm.model = cfg.session.model = args.model

    def _stop(*_: Any) -> None:
        raise KeyboardInterrupt

    stop_signals = [getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGBREAK") if hasattr(signal, n)]
    try:
        service = MemoryService(cfg, args.data_dir or default_data_dir(), commit_delay=args.commit_delay)
    except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
        print(f"memkernel serve: {e}", file=sys.stderr)
        return 1
    try:
        server = make_server(service, args.port)
    except OSError as e:
        service.close()
        print(f"memkernel serve: cannot listen on 127.0.0.1:{args.port}: {e}", file=sys.stderr)
        return 1
    for s in stop_signals:
        signal.signal(s, _stop)
    C.log(f"memkernel serve: http://127.0.0.1:{server.server_address[1]} data={service.data_dir}")
    C.log(f"conversation text is sent to {cfg.llm.base_url} (model {cfg.llm.model}) for fact extraction")
    if cfg.llm.provider != "mock" and not service.api_key:
        C.log(f"warning: ${cfg.llm.api_key_env} is not set; recall works, but new memories may not be written")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for s in stop_signals:
            signal.signal(s, signal.SIG_DFL)  # a second Ctrl+C ends the process at once
        C.log("stopping: writing queued memories")
        server.server_close()
        service.close()
    return 0
