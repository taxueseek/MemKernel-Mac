"""Pluggable embedding, 0-decode reranker, and tokenizer backends for MemKernel.

Supported backends:
1. llama_cpp: Native C++ llama.cpp Qwen3-Embedding-0.6B (128-dim Matryoshka int8) +
   Qwen3-Reranker-0.6B (shared-prefix KV cache, 2-row yes/no head, GPU CUDA & CPU AVX2).
2. openai_api: Any OpenAI-compatible `/v1/embeddings` API (cloud or llama.cpp/vLLM, zero local GPU).
3. cpu_hash:   Deterministic pure-CPU CharTokenizer + HashEmbedder + LexReranker (CI / offline / tests).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import common as C
from .config import RetrievalConfig


# ---------------------------------------------------------------- int8 quantization helpers
def quantize_int8(v: np.ndarray) -> tuple[np.ndarray, float]:
    v = np.asarray(v, dtype=np.float32)
    scale = float(np.max(np.abs(v))) or 1.0
    q = np.clip(np.rint(v / scale * 127.0), -127, 127).astype(np.int8)
    return q, float(np.float16(scale))


def quantize_rows_int8(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.atleast_2d(np.asarray(m, dtype=np.float32))
    qs, ss = zip(*(quantize_int8(r) for r in m)) if len(m) else ((), ())
    return (np.stack(qs) if qs else np.zeros((0, m.shape[1]), np.int8)), np.asarray(ss, dtype=np.float16)


def unit_rows_int8(q: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(q).astype(np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def trunc_renorm(x: np.ndarray, dim: int) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32)[..., :dim]
    n = np.linalg.norm(y, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return (y / n).astype(np.float32)


def resolve_gguf_path(spec: str) -> Path:
    """Resolve a GGUF file path across explicit paths, MEMKERNEL_MODEL_DIR, OS cache dirs, and data/models."""
    p = Path(spec).expanduser()
    if p.is_file():
        return p.resolve()
    candidates: list[Path] = []
    env_dir = os.environ.get("MEMKERNEL_MODEL_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser() / spec)
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        candidates.append(Path(local_app_data) / "memkernel" / "models" / spec)
    candidates.append(Path.home() / ".cache" / "memkernel" / "models" / spec)
    candidates.append(Path(__file__).resolve().parent.parent / "data" / "models" / spec)
    candidates.append(Path.cwd() / "data" / "models" / spec)
    for c in candidates:
        if c.is_file():
            return c.resolve()
    searched = ", ".join(str(c) for c in [p, *candidates])
    raise FileNotFoundError(f"GGUF model {spec!r} not found. Searched: {searched}")


# ---------------------------------------------------------------- Pure-CPU deterministic stack
class CharTokenizer:
    """Zero-dependency Unicode code-point tokenizer (for CPU tests & lightweight mode)."""

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in (text or "")]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(chr(int(i)) for i in ids)

    def count_tokens(self, text: str) -> int:
        return len(text or "")


class HashEmbedder:
    """Deterministic character 3-gram random-projection embedder (pure CPU)."""

    def __init__(self, dim: int = C.EMBED_FULL_DIM, buckets: int = 4096, seed: int = 47):
        self.full_dim = int(dim)
        rng = np.random.default_rng(seed)
        self.proj = rng.standard_normal((buckets, self.full_dim)).astype(np.float32)
        self.buckets = buckets
        self.gpu_lock = threading.RLock()

    def _one(self, text: str) -> np.ndarray:
        s = "".join(C.norm_key(text).split())
        v = np.zeros(self.full_dim, dtype=np.float32)
        for i in range(max(1, len(s) - 2)):
            g = s[i:i + 3]
            h = int.from_bytes(hashlib.md5(g.encode("utf-8")).digest()[:4], "little") % self.buckets
            v += self.proj[h]
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    def full_docs(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts]) if texts else np.zeros((0, self.full_dim), np.float32)

    def full_query(self, text: str) -> np.ndarray:
        return self._one(text)

    def embed_docs(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> np.ndarray:
        return trunc_renorm(self.full_docs(texts), dim)

    def embed_query(self, text: str, dim: int = C.EMBED_DIM) -> np.ndarray:
        return trunc_renorm(self.full_query(text), dim)

    def docs_int8(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> tuple[np.ndarray, np.ndarray]:
        return quantize_rows_int8(self.embed_docs(texts, dim))

    def embed_names(self, names: Sequence[str], dim: Optional[int] = None) -> np.ndarray:
        x = self.full_docs(list(names))
        return trunc_renorm(x, dim) if dim else x

    def stats(self) -> dict:
        return {"backend": "cpu_hash"}

    def close(self) -> None:
        pass


class LexReranker:
    """Pure-CPU lexical 2-gram overlap recognition gate (test double / no-GPU fallback)."""

    def __init__(self, sharpness: float = 8.0, center: float = 0.25):
        self.sharpness = float(sharpness)
        self.center = float(center)
        self.gpu_lock = threading.RLock()
        self.n_calls = 0
        self.n_pairs = 0

    @staticmethod
    def _grams(s: str) -> set[str]:
        k = "".join(C.norm_key(s).split())
        return {k[i:i + 2] for i in range(max(1, len(k) - 1))} if k else set()

    def score(
        self,
        query: str,
        docs: Sequence[str],
        instruction: Optional[str] = None,
        use_cache: Optional[bool] = None,
    ) -> list[float]:
        self.n_calls += 1
        self.n_pairs += len(docs)
        gq = self._grams(query)
        out = []
        for d in docs:
            gd = self._grams(d)
            ov = len(gq & gd) / max(1, min(len(gq), len(gd)))
            out.append(float(1.0 / (1.0 + np.exp(-self.sharpness * (ov - self.center)))))
        return out

    def stats(self) -> dict:
        return {"backend": "cpu_lex", "n_calls": self.n_calls, "n_pairs": self.n_pairs}

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- OpenAI-compatible Embeddings API
class OpenAIEmbeddingClient:
    """Zero-GPU OpenAI-compatible `/v1/embeddings` client (cloud API, llama.cpp, or vLLM)."""

    def __init__(
        self,
        base_url: str,
        model: str = "text-embedding-3-small",
        *,
        api_key: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        dim: int = C.EMBED_DIM,
        cache_dir: Optional[Path] = None,
        use_cache: bool = True,
        timeout_s: float = 45.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.url = self.base_url if self.base_url.endswith("/embeddings") else f"{self.base_url}/embeddings"
        self.model = model
        self._explicit_key = api_key
        self.api_key_env = api_key_env
        self.dim = int(dim)
        self.timeout_s = float(timeout_s)
        self.use_cache = bool(use_cache)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._cache: dict[str, np.ndarray] = {}
        self.n_requests = 0
        self.n_hit = 0
        self.gpu_lock = threading.RLock()

    def _get_key(self) -> str:
        if self._explicit_key:
            return self._explicit_key
        C.load_dotenv()
        return os.environ.get(self.api_key_env, "").strip()

    def _request(self, texts: list[str]) -> np.ndarray:
        headers = {"Content-Type": "application/json", "User-Agent": "memkernel/0.1"}
        key = self._get_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        payload = {"model": self.model, "input": texts}
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        self.n_requests += 1
        data = sorted(raw.get("data") or [], key=lambda d: int(d.get("index", 0)))
        mat = np.asarray([d["embedding"] for d in data], dtype=np.float32)
        return mat

    def _get(self, kind: str, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        keys = [hashlib.sha1(f"{self.model}\x00{kind}\x00{t}".encode("utf-8")).hexdigest() for t in texts]
        miss = [i for i, k in enumerate(keys) if (not self.use_cache) or (k not in self._cache)]
        if miss:
            uniq: dict[str, str] = {}
            for i in miss:
                uniq.setdefault(keys[i], texts[i])
            vecs = self._request(list(uniq.values()))
            for k, v in zip(uniq.keys(), vecs):
                if self.use_cache:
                    self._cache[k] = v
                else:
                    self._cache = {}
            if not self.use_cache:
                key_to_v = dict(zip(uniq.keys(), vecs))
                return np.stack([key_to_v[k] for k in keys]).astype(np.float32)
        self.n_hit += len(texts) - len(miss)
        return np.stack([self._cache[k] for k in keys]).astype(np.float32)

    def embed_docs(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> np.ndarray:
        mat = self._get("d", list(texts))
        return trunc_renorm(mat, min(dim, mat.shape[-1])) if len(mat) else np.zeros((0, dim), np.float32)

    def embed_query(self, text: str, dim: int = C.EMBED_DIM) -> np.ndarray:
        mat = self._get("q", [text])
        return trunc_renorm(mat[0], min(dim, mat.shape[-1]))

    def docs_int8(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> tuple[np.ndarray, np.ndarray]:
        return quantize_rows_int8(self.embed_docs(texts, dim))

    def embed_names(self, names: Sequence[str], dim: Optional[int] = None) -> np.ndarray:
        mat = self._get("d", list(names))
        if not len(mat):
            return np.zeros((0, dim or self.dim), np.float32)
        return trunc_renorm(mat, min(dim, mat.shape[-1])) if dim else trunc_renorm(mat, mat.shape[-1])

    def stats(self) -> dict:
        return {"backend": "openai_api", "model": self.model, "n_requests": self.n_requests, "n_hit": self.n_hit}

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- Native llama.cpp C++ stack
class LlamaCppTokenizer:
    """Tokenizer backed directly by the loaded llama.cpp embedder GGUF vocab (zero HF dependency)."""

    def __init__(self, embedder: "LlamaCppEmbedder"):
        self._embedder = embedder

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        self._embedder.load()
        return list(self._embedder._native.encode_tokens(text))

    def decode(self, ids: Sequence[int]) -> str:
        if not ids:
            return ""
        self._embedder.load()
        return str(self._embedder._native.decode_tokens([int(i) for i in ids]))

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))


class LlamaCppEmbedder:
    """Native C++ llama.cpp Qwen3-Embedding-0.6B with Matryoshka truncation, int8 quantization & disk cache."""

    def __init__(
        self,
        model_path: str = C.DEFAULT_EMBED_MODEL,
        *,
        device: Optional[str] = None,
        n_gpu_layers: int = 999,
        n_threads: int = 0,
        flash_attn: bool = True,
        max_len: int = 512,
        cache_dir: Path | str = ".memkernel_cache/retrieval",
        gpu_lock=None,
        lazy: bool = True,
        use_cache: bool = True,
    ):
        self.model_spec = str(model_path)
        self.device = device
        self.n_gpu_layers = 0 if (device and device.lower() == "cpu") else int(n_gpu_layers)
        self.n_threads = int(n_threads)
        self.flash_attn = bool(flash_attn)
        self.max_len = int(max_len)
        stem = Path(self.model_spec).stem
        self.cache_dir = Path(cache_dir) / f"emb_{stem}"
        self.gpu_lock = gpu_lock if gpu_lock is not None else threading.RLock()
        self.use_cache = bool(use_cache)
        self._native = None
        self._resolved_path: Optional[Path] = None
        self._keys: dict[str, int] = {}
        self._vecs: list[np.ndarray] = []
        self._dirty = 0
        self.n_forward = 0
        self.n_hit = 0
        self.forward_ms = 0.0
        self.load_ms = 0.0
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._load_cache()
        if not lazy:
            self.load()

    def _load_cache(self) -> None:
        kp, vp = self.cache_dir / "keys.json", self.cache_dir / "vecs.npy"
        if kp.exists() and vp.exists():
            keys = json.loads(kp.read_text(encoding="utf-8"))
            vecs = np.load(vp)
            if len(keys) == len(vecs):
                self._keys = {k: i for i, k in enumerate(keys)}
                self._vecs = [v for v in vecs]

    def flush(self) -> None:
        if not self._dirty or not self.use_cache:
            return
        keys = [None] * len(self._keys)
        for k, i in self._keys.items():
            keys[i] = k
        tmp_v = self.cache_dir / "vecs.tmp.npy"
        np.save(tmp_v, np.stack(self._vecs).astype(np.float16))
        tmp_v.replace(self.cache_dir / "vecs.npy")
        tmp_k = self.cache_dir / "keys.tmp.json"
        tmp_k.write_text(json.dumps(keys), encoding="utf-8")
        tmp_k.replace(self.cache_dir / "keys.json")
        self._dirty = 0

    @staticmethod
    def _key(kind: str, text: str) -> str:
        return hashlib.sha1((kind + "\x00" + text).encode("utf-8")).hexdigest()

    def load(self) -> float:
        if self._native is not None:
            return 0.0
        from . import _native as mk_native

        p = resolve_gguf_path(self.model_spec)
        self._resolved_path = p
        cfg = mk_native.LlamaBackendConfig()
        cfg.model_path = str(p)
        cfg.n_gpu_layers = self.n_gpu_layers
        eff_ctx = max(512, self.max_len)
        cfg.n_ctx = eff_ctx
        cfg.n_batch = eff_ctx
        cfg.n_ubatch = eff_ctx
        cfg.max_len = self.max_len
        cfg.n_threads = self.n_threads
        cfg.n_threads_batch = self.n_threads
        cfg.flash_attn = self.flash_attn
        with self.gpu_lock:
            self._native = mk_native.LlamaEmbedder(cfg)
        self.load_ms = round(float(self._native.load_ms), 1)
        return self.load_ms

    def _forward(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        self.load()
        t0 = time.perf_counter()
        with self.gpu_lock:
            res = np.asarray(self._native.embed_full(texts, is_query), dtype=np.float32)
        self.forward_ms += (time.perf_counter() - t0) * 1000.0
        self.n_forward += len(texts)
        return res

    def _get(self, kind: str, texts: list[str]) -> np.ndarray:
        if not self.use_cache:
            return self._forward(texts, is_query=(kind == "q"))
        keys = [self._key(kind, t) for t in texts]
        miss = [i for i, k in enumerate(keys) if k not in self._keys]
        if miss:
            uniq: dict[str, str] = {}
            for i in miss:
                uniq.setdefault(keys[i], texts[i])
            vecs = self._forward(list(uniq.values()), is_query=(kind == "q"))
            for k, v in zip(uniq.keys(), vecs):
                self._keys[k] = len(self._vecs)
                self._vecs.append(v.astype(np.float16))
            self._dirty += len(uniq)
            if self._dirty >= 2000:
                self.flush()
        self.n_hit += len(texts) - len(miss)
        return np.stack([self._vecs[self._keys[k]] for k in keys]).astype(np.float32)

    def full_docs(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        return self._get("d", texts) if texts else np.zeros((0, C.EMBED_FULL_DIM), np.float32)

    def full_query(self, text: str) -> np.ndarray:
        return self._get("q", [text])[0]

    def embed_docs(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> np.ndarray:
        return trunc_renorm(self.full_docs(texts), dim)

    def embed_query(self, text: str, dim: int = C.EMBED_DIM) -> np.ndarray:
        return trunc_renorm(self.full_query(text), dim)

    def docs_int8(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> tuple[np.ndarray, np.ndarray]:
        return quantize_rows_int8(self.embed_docs(texts, dim))

    def embed_names(self, names: Sequence[str], dim: Optional[int] = None) -> np.ndarray:
        x = self.full_docs(list(names))
        return trunc_renorm(x, dim) if dim else x

    def stats(self) -> dict:
        return {
            "backend": "llama_cpp",
            "model": str(self._resolved_path or self.model_spec),
            "n_gpu_layers": self.n_gpu_layers,
            "n_forward": self.n_forward,
            "n_hit": self.n_hit,
            "forward_ms": round(self.forward_ms, 1),
            "load_ms": self.load_ms,
        }

    def close(self) -> None:
        self.flush()
        self._native = None


class LlamaCppReranker:
    """Native C++ llama.cpp 0-decode shared-prefix Qwen3-Reranker-0.6B (2-row yes/no head)."""

    def __init__(
        self,
        model_path: str = C.DEFAULT_RERANK_MODEL,
        *,
        device: Optional[str] = None,
        n_gpu_layers: int = 999,
        chunk_size: int = 8,
        n_threads: int = 0,
        flash_attn: bool = True,
        max_len: int = 1024,
        cache_dir: Path | str = ".memkernel_cache/retrieval",
        gpu_lock=None,
        lazy: bool = True,
        use_cache: bool = True,
        instruction: str = C.RERANK_DEFAULT_INSTRUCTION,
    ):
        self.model_spec = str(model_path)
        self.device = device
        self.n_gpu_layers = 0 if (device and device.lower() == "cpu") else int(n_gpu_layers)
        self.chunk_size = max(1, int(chunk_size))
        self.n_threads = int(n_threads)
        self.flash_attn = bool(flash_attn)
        self.max_len = int(max_len)
        stem = Path(self.model_spec).stem
        self.cache_dir = Path(cache_dir) / f"rerank_{stem}"
        self.gpu_lock = gpu_lock if gpu_lock is not None else threading.RLock()
        self.use_cache = bool(use_cache)
        self.instruction = instruction
        self._native = None
        self._resolved_path: Optional[Path] = None
        self._cache: dict[str, float] = {}
        self._dirty = 0
        self.n_calls = 0
        self.n_pairs = 0
        self.n_hit = 0
        self.forward_ms = 0.0
        self.load_ms = 0.0
        self.last_ms = 0.0
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            p = self.cache_dir / "scores.json"
            if p.exists():
                self._cache = json.loads(p.read_text(encoding="utf-8"))
        if not lazy:
            self.load()

    def load(self) -> float:
        if self._native is not None:
            return 0.0
        from . import _native as mk_native

        p = resolve_gguf_path(self.model_spec)
        self._resolved_path = p
        cfg = mk_native.LlamaBackendConfig()
        cfg.model_path = str(p)
        cfg.n_gpu_layers = self.n_gpu_layers
        cfg.chunk_size = self.chunk_size
        n_ctx = max(self.max_len, 1024 if self.chunk_size <= 8 else (1536 if self.chunk_size <= 16 else 2048))
        n_ubatch = min(n_ctx, max(512, self.chunk_size * 64))
        cfg.n_ctx = n_ctx
        cfg.n_batch = n_ctx
        cfg.n_ubatch = n_ubatch
        cfg.max_len = self.max_len
        cfg.n_threads = self.n_threads
        cfg.n_threads_batch = self.n_threads
        cfg.flash_attn = self.flash_attn
        with self.gpu_lock:
            self._native = mk_native.LlamaReranker(cfg)
        self.load_ms = round(float(self._native.load_ms), 1)
        return self.load_ms

    @staticmethod
    def _ckey(instruction: str, query: str, doc: str) -> str:
        return hashlib.sha1(f"{instruction}\x00{query}\x00{doc}".encode("utf-8")).hexdigest()

    def flush(self) -> None:
        if not self._dirty or not self.use_cache:
            return
        tmp = self.cache_dir / "scores.tmp.json"
        tmp.write_text(json.dumps(self._cache), encoding="utf-8")
        tmp.replace(self.cache_dir / "scores.json")
        self._dirty = 0

    def score(
        self,
        query: str,
        docs: Sequence[str],
        instruction: Optional[str] = None,
        use_cache: Optional[bool] = None,
    ) -> list[float]:
        docs = list(docs)
        if not docs:
            return []
        ins = instruction or self.instruction
        cache_on = self.use_cache if use_cache is None else bool(use_cache)
        self.n_calls += 1
        self.n_pairs += len(docs)
        keys = [self._ckey(ins, query, d) for d in docs] if cache_on else []
        scores: list[Optional[float]] = [self._cache.get(k) for k in keys] if cache_on else [None] * len(docs)
        miss = [i for i, s in enumerate(scores) if s is None]
        self.n_hit += len(docs) - len(miss)
        if miss:
            self.load()
            sub = [docs[i] for i in miss]
            t0 = time.perf_counter()
            with self.gpu_lock:
                got = self._native.score(query, sub, ins)
            ms = (time.perf_counter() - t0) * 1000.0
            self.forward_ms += ms
            self.last_ms = ms
            for i, s in zip(miss, got):
                scores[i] = float(s)
                if cache_on:
                    self._cache[keys[i]] = float(s)
                    self._dirty += 1
            if cache_on and self._dirty >= 500:
                self.flush()
        else:
            self.last_ms = 0.0
        return [float(s) for s in scores]

    def stats(self) -> dict:
        return {
            "backend": "llama_cpp",
            "model": str(self._resolved_path or self.model_spec),
            "n_gpu_layers": self.n_gpu_layers,
            "chunk_size": self.chunk_size,
            "n_calls": self.n_calls,
            "n_pairs": self.n_pairs,
            "n_hit": self.n_hit,
            "forward_ms": round(self.forward_ms, 1),
            "load_ms": self.load_ms,
        }

    def close(self) -> None:
        self.flush()
        self._native = None


# ---------------------------------------------------------------- Factory
def build_retrieval_stack(cfg: RetrievalConfig, *, gpu_lock=None, lazy: bool = True):
    """Build (tokenizer, embedder, reranker_or_None) from RetrievalConfig."""
    backend = (cfg.backend or "llama_cpp").lower()
    lock = gpu_lock if gpu_lock is not None else threading.RLock()
    cache_root = Path(cfg.cache_dir)

    if backend == "cpu_hash":
        return CharTokenizer(), HashEmbedder(), (LexReranker() if cfg.rerank_enabled else None)

    if backend == "openai_api":
        if not cfg.embed_api_base_url:
            raise ValueError("retrieval.embed_api_base_url is required when backend='openai_api'")
        emb = OpenAIEmbeddingClient(
            base_url=cfg.embed_api_base_url,
            model=cfg.embed_api_model,
            api_key=cfg.embed_api_key,
            api_key_env=cfg.embed_api_key_env,
            dim=cfg.embed_dim,
            cache_dir=cache_root / "emb_api",
            use_cache=cfg.use_cache,
        )
        rr = LexReranker() if cfg.rerank_enabled else None
        return CharTokenizer(), emb, rr

    if backend == "llama_cpp":
        emb = LlamaCppEmbedder(
            model_path=cfg.embed_model,
            device=cfg.device,
            n_gpu_layers=cfg.n_gpu_layers,
            n_threads=cfg.n_threads,
            flash_attn=cfg.flash_attn,
            cache_dir=cache_root,
            gpu_lock=lock,
            lazy=lazy,
            use_cache=cfg.use_cache,
        )
        tok = LlamaCppTokenizer(emb)
        rr = (
            LlamaCppReranker(
                model_path=cfg.rerank_model,
                device=cfg.device,
                n_gpu_layers=cfg.n_gpu_layers,
                chunk_size=cfg.rerank_chunk_size,
                n_threads=cfg.n_threads,
                flash_attn=cfg.flash_attn,
                cache_dir=cache_root,
                gpu_lock=lock,
                lazy=lazy,
                use_cache=cfg.use_cache,
            )
            if cfg.rerank_enabled
            else None
        )
        return tok, emb, rr

    raise ValueError(f"unknown retrieval backend {cfg.backend!r}")
