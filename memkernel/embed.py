"""Pluggable embedding, 0-decode reranker, and tokenizer backends for MemKernel (Apple Silicon Metal)."""
from __future__ import annotations

import hashlib, json, os, threading, time, urllib.request, warnings
from pathlib import Path
from typing import Optional, Sequence
import numpy as np

from . import common as C
from .config import RetrievalConfig, _ENV_O


def quantize_int8(v: np.ndarray) -> tuple[np.ndarray, float]:
    v = np.asarray(v, dtype=np.float32); scale = float(np.max(np.abs(v))) or 1.0
    return np.clip(np.rint(v / scale * 127.0), -127, 127).astype(np.int8), float(np.float16(scale))


def quantize_rows_int8(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.atleast_2d(np.asarray(m, dtype=np.float32))
    if not len(m): return np.zeros((0, m.shape[1]), np.int8), np.zeros((0,), np.float16)
    qs, ss = zip(*(quantize_int8(r) for r in m))
    return np.stack(qs), np.asarray(ss, dtype=np.float16)


def unit_rows_int8(q: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(q).astype(np.float32); n = np.linalg.norm(x, axis=-1, keepdims=True); n[n == 0] = 1.0; return x / n


def trunc_renorm(x: np.ndarray, dim: int) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32)[..., :dim]; n = np.linalg.norm(y, axis=-1, keepdims=True); n[n == 0] = 1.0
    return (y / n).astype(np.float32)


def resolve_gguf_path(spec: str) -> Path:
    p = Path(spec).expanduser()
    if p.is_file(): return p.resolve()
    cands = [Path(e).expanduser() / spec] if (e := os.environ.get("MEMKERNEL_MODEL_DIR", "").strip()) else []
    cands += [Path.home() / ".cache" / "memkernel" / "models" / spec,
              Path(__file__).resolve().parent.parent / "data" / "models" / spec, Path.cwd() / "data" / "models" / spec]
    for c in cands:
        if c.is_file(): return c.resolve()
    raise FileNotFoundError(f"GGUF model {spec!r} not found. Searched: {', '.join(str(x) for x in [p, *cands])}")


def available_gguf(spec: str) -> str:
    """Return spec if found, otherwise its bf16/q8_0 counterpart when that file is installed."""
    def _exists(name: str) -> bool:
        try:
            resolve_gguf_path(name)
            return True
        except FileNotFoundError:
            return False

    if _exists(spec):
        return spec
    for a, b in (("-bf16.gguf", "-q8_0.gguf"), ("-q8_0.gguf", "-bf16.gguf")):
        if spec.endswith(a):
            alt = spec[: -len(a)] + b
            if _exists(alt):
                warnings.warn(f"GGUF model {spec!r} not found; using {alt}", stacklevel=3)
                return alt
    return spec


class CharTokenizer:
    def encode(self, text: str) -> list[int]: return [ord(c) for c in (text or "")]
    def decode(self, ids: Sequence[int]) -> str: return "".join(chr(int(i)) for i in ids)
    def count_tokens(self, text: str) -> int: return len(text or "")


class HashEmbedder:
    def __init__(self, dim: int = C.EMBED_FULL_DIM, buckets: int = 4096, seed: int = 47):
        self.full_dim, self.buckets, self.gpu_lock = int(dim), buckets, threading.RLock()
        self.proj = np.random.default_rng(seed).standard_normal((buckets, self.full_dim)).astype(np.float32)

    def _one(self, text: str) -> np.ndarray:
        s, v = "".join(C.norm_key(text).split()), np.zeros(self.full_dim, dtype=np.float32)
        for i in range(max(1, len(s) - 2)):
            v += self.proj[int.from_bytes(hashlib.md5(s[i:i + 3].encode("utf-8")).digest()[:4], "little") % self.buckets]
        return v / n if (n := float(np.linalg.norm(v))) > 0 else v

    def full_docs(self, texts: Sequence[str]) -> np.ndarray: return np.stack([self._one(t) for t in texts]) if texts else np.zeros((0, self.full_dim), np.float32)
    def full_query(self, text: str) -> np.ndarray: return self._one(text)
    def embed_docs(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> np.ndarray: return trunc_renorm(self.full_docs(texts), dim)
    def embed_query(self, text: str, dim: int = C.EMBED_DIM) -> np.ndarray: return trunc_renorm(self.full_query(text), dim)
    def docs_int8(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> tuple[np.ndarray, np.ndarray]: return quantize_rows_int8(self.embed_docs(texts, dim))
    def embed_names(self, names: Sequence[str], dim: Optional[int] = None) -> np.ndarray:
        x = self.full_docs(list(names)); return trunc_renorm(x, dim) if dim else x
    def stats(self) -> dict: return {"backend": "cpu_hash"}
    def close(self) -> None: pass


class LexReranker:
    def __init__(self, sharpness: float = 8.0, center: float = 0.25):
        self.sharpness, self.center, self.gpu_lock, self.n_calls, self.n_pairs = float(sharpness), float(center), threading.RLock(), 0, 0

    @staticmethod
    def _grams(s: str) -> set[str]:
        k = "".join(C.norm_key(s).split()); return {k[i:i + 2] for i in range(max(1, len(k) - 1))} if k else set()

    def score(self, query: str, docs: Sequence[str], instruction: Optional[str] = None, use_cache: Optional[bool] = None) -> list[float]:
        self.n_calls += 1; self.n_pairs += len(docs); gq = self._grams(query)
        return [float(1.0 / (1.0 + np.exp(-self.sharpness * (len(gq & (gd := self._grams(d))) / max(1, min(len(gq), len(gd))) - self.center)))) for d in docs]
    def stats(self) -> dict: return {"backend": "cpu_lex", "n_calls": self.n_calls, "n_pairs": self.n_pairs}
    def close(self) -> None: pass


class OpenAIEmbeddingClient:
    def __init__(self, base_url: str, model: str = "text-embedding-3-small", *, api_key: Optional[str] = None,
                 api_key_env: str = _ENV_O, dim: int = C.EMBED_DIM, cache_dir: Optional[Path] = None,
                 use_cache: bool = True, timeout_s: float = 45.0):
        b = base_url.rstrip("/"); self.base_url = b; self.url = b if b.endswith("/embeddings") else f"{b}/embeddings"
        self.model, self._explicit_key, self.api_key_env = model, api_key, api_key_env
        self.dim, self.timeout_s, self.use_cache = int(dim), float(timeout_s), bool(use_cache)
        self.cache_dir, self._cache, self.n_requests, self.n_hit, self.gpu_lock = (Path(cache_dir) if cache_dir else None), {}, 0, 0, threading.RLock()

    def _request(self, texts: list[str]) -> np.ndarray:
        headers = {"Content-Type": "application/json", "User-Agent": "memkernel/1.0"}
        if key := (self._explicit_key or (C.load_dotenv() or os.environ.get(self.api_key_env, "").strip())): headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(self.url, data=json.dumps({"model": self.model, "input": texts}, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp: raw = json.loads(resp.read().decode("utf-8"))
        self.n_requests += 1
        return np.asarray([d["embedding"] for d in sorted(raw.get("data") or [], key=lambda d: int(d.get("index", 0)))], dtype=np.float32)

    def _get(self, kind: str, texts: list[str]) -> np.ndarray:
        if not texts: return np.zeros((0, self.dim), dtype=np.float32)
        keys = [hashlib.sha1(f"{self.model}\x00{kind}\x00{t}".encode("utf-8")).hexdigest() for t in texts]
        miss = [i for i, k in enumerate(keys) if (not self.use_cache) or (k not in self._cache)]
        if miss:
            uniq = {keys[i]: texts[i] for i in miss}; vecs = self._request(list(uniq.values()))
            if not self.use_cache: kv = dict(zip(uniq.keys(), vecs)); return np.stack([kv[k] for k in keys]).astype(np.float32)
            for k, v in zip(uniq.keys(), vecs): self._cache[k] = v
        self.n_hit += len(texts) - len(miss)
        return np.stack([self._cache[k] for k in keys]).astype(np.float32)

    def embed_docs(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> np.ndarray:
        m = self._get("d", list(texts)); return trunc_renorm(m, min(dim, m.shape[-1])) if len(m) else np.zeros((0, dim), np.float32)
    def embed_query(self, text: str, dim: int = C.EMBED_DIM) -> np.ndarray:
        m = self._get("q", [text]); return trunc_renorm(m[0], min(dim, m.shape[-1]))
    def docs_int8(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> tuple[np.ndarray, np.ndarray]: return quantize_rows_int8(self.embed_docs(texts, dim))
    def embed_names(self, names: Sequence[str], dim: Optional[int] = None) -> np.ndarray:
        m = self._get("d", list(names)); return trunc_renorm(m, min(dim, m.shape[-1]) if dim else m.shape[-1]) if len(m) else np.zeros((0, dim or self.dim), np.float32)
    def stats(self) -> dict: return {"backend": "openai_api", "model": self.model, "n_requests": self.n_requests, "n_hit": self.n_hit}
    def close(self) -> None: pass


class LlamaCppTokenizer:
    def __init__(self, embedder: "LlamaCppEmbedder"): self._embedder = embedder
    def encode(self, text: str) -> list[int]:
        if not text: return []
        self._embedder.load(); return list(self._embedder._native.encode_tokens(text))
    def decode(self, ids: Sequence[int]) -> str:
        if not ids: return ""
        self._embedder.load(); return str(self._embedder._native.decode_tokens([int(i) for i in ids]))
    def count_tokens(self, text: str) -> int: return len(self.encode(text))


class LlamaCppEmbedder:
    def __init__(self, model_path: str = C.DEFAULT_EMBED_MODEL, *, device: Optional[str] = None,
                 n_gpu_layers: int = 999, n_threads: int = 0, flash_attn: bool = True, max_len: int = 512,
                 cache_dir: Path | str = ".memkernel_cache/retrieval", gpu_lock=None, lazy: bool = True, use_cache: bool = True):
        self.model_spec, self.device = available_gguf(str(model_path)), device
        self.n_gpu_layers = 0 if (device and device.lower() == "cpu") else int(n_gpu_layers)
        self.n_threads, self.flash_attn, self.max_len = int(n_threads), bool(flash_attn), int(max_len)
        self.cache_dir = Path(cache_dir) / f"emb_{Path(self.model_spec).stem}"
        self.gpu_lock = gpu_lock if gpu_lock is not None else threading.RLock()
        self.use_cache, self._native, self._resolved_path = bool(use_cache), None, None
        self._keys: dict[str, int] = {}; self._vecs: list[np.ndarray] = []; self._dirty = 0
        self.n_forward = self.n_hit = 0; self.forward_ms = self.load_ms = 0.0
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            kp, vp = self.cache_dir / "keys.json", self.cache_dir / "vecs.npy"
            if kp.exists() and vp.exists():
                ks, vs = json.loads(kp.read_text(encoding="utf-8")), np.load(vp)
                if len(ks) == len(vs): self._keys, self._vecs = {k: i for i, k in enumerate(ks)}, list(vs)
        if not lazy: self.load()

    def flush(self) -> None:
        if not self._dirty or not self.use_cache: return
        ks = [None] * len(self._keys)
        for k, i in self._keys.items(): ks[i] = k
        tv, tk = self.cache_dir / "vecs.tmp.npy", self.cache_dir / "keys.tmp.json"
        np.save(tv, np.stack(self._vecs).astype(np.float16)); tv.replace(self.cache_dir / "vecs.npy")
        tk.write_text(json.dumps(ks), encoding="utf-8"); tk.replace(self.cache_dir / "keys.json")
        self._dirty = 0

    @staticmethod
    def _key(kind: str, text: str) -> str: return hashlib.sha1((kind + "\x00" + text).encode("utf-8")).hexdigest()

    def load(self) -> float:
        if self._native is not None: return 0.0
        from . import _native as mk_native
        self._resolved_path = p = resolve_gguf_path(self.model_spec)
        cfg = mk_native.LlamaBackendConfig()
        cfg.model_path, cfg.n_gpu_layers, cfg.max_len, cfg.flash_attn, cfg.mem_cache = str(p), self.n_gpu_layers, self.max_len, self.flash_attn, True
        cfg.n_ctx = cfg.n_batch = max(512, self.max_len); cfg.n_ubatch = 512; cfg.n_threads = cfg.n_threads_batch = self.n_threads
        with self.gpu_lock:
            if self._native is not None: return 0.0
            self._native = mk_native.LlamaEmbedder(cfg)
        self.load_ms = round(float(self._native.load_ms), 1); return self.load_ms

    def _forward(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        self.load(); t0 = time.perf_counter()
        with self.gpu_lock: res = np.asarray(self._native.embed_full(texts, is_query), dtype=np.float32)
        self.forward_ms += (time.perf_counter() - t0) * 1000.0; self.n_forward += len(texts); return res

    def _get(self, kind: str, texts: list[str]) -> np.ndarray:
        if not self.use_cache: return self._forward(texts, is_query=(kind == "q"))
        keys = [self._key(kind, t) for t in texts]; miss = [i for i, k in enumerate(keys) if k not in self._keys]
        if miss:
            uniq = {keys[i]: texts[i] for i in miss}
            for k, v in zip(uniq.keys(), self._forward(list(uniq.values()), is_query=(kind == "q"))):
                self._keys[k] = len(self._vecs); self._vecs.append(v.astype(np.float16))
            self._dirty += len(uniq)
            if self._dirty >= 2000: self.flush()
        self.n_hit += len(texts) - len(miss)
        return np.stack([self._vecs[self._keys[k]] for k in keys]).astype(np.float32)

    def full_docs(self, texts: Sequence[str]) -> np.ndarray: return self._get("d", ts) if (ts := list(texts)) else np.zeros((0, C.EMBED_FULL_DIM), np.float32)
    def full_query(self, text: str) -> np.ndarray: return self._get("q", [text])[0]
    def embed_docs(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> np.ndarray: return trunc_renorm(self.full_docs(texts), dim)
    def embed_query(self, text: str, dim: int = C.EMBED_DIM) -> np.ndarray: return trunc_renorm(self.full_query(text), dim)
    def docs_int8(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> tuple[np.ndarray, np.ndarray]: return quantize_rows_int8(self.embed_docs(texts, dim))
    def embed_names(self, names: Sequence[str], dim: Optional[int] = None) -> np.ndarray:
        x = self.full_docs(list(names)); return trunc_renorm(x, dim) if dim else x
    def prewarm(self) -> float:
        self.load()
        with self.gpu_lock:
            return float(self._native.prewarm())

    def keep_warm_ping(self) -> float:
        self.load()
        with self.gpu_lock:
            return float(self._native.keep_warm_ping())

    def stats(self) -> dict:
        return {"backend": "llama_cpp", "model": str(self._resolved_path or self.model_spec), "n_gpu_layers": self.n_gpu_layers,
                "n_forward": self.n_forward, "n_hit": self.n_hit, "forward_ms": round(self.forward_ms, 1), "load_ms": self.load_ms}
    def close(self) -> None: self.flush(); self._native = None


class LlamaCppReranker:
    def __init__(self, model_path: str = C.DEFAULT_RERANK_MODEL, *, device: Optional[str] = None,
                 n_gpu_layers: int = 999, chunk_size: int = 8, n_threads: int = 0, flash_attn: bool = True,
                 max_len: int = 1024, cache_dir: Path | str = ".memkernel_cache/retrieval", gpu_lock=None,
                 lazy: bool = True, use_cache: bool = True, instruction: str = C.RERANK_DEFAULT_INSTRUCTION):
        self.model_spec, self.device = available_gguf(str(model_path)), device
        self.n_gpu_layers = 0 if (device and device.lower() == "cpu") else int(n_gpu_layers)
        self.chunk_size, self.n_threads, self.flash_attn, self.max_len = max(1, int(chunk_size)), int(n_threads), bool(flash_attn), int(max_len)
        self.cache_dir = Path(cache_dir) / f"rerank_{Path(self.model_spec).stem}"
        self.gpu_lock = gpu_lock if gpu_lock is not None else threading.RLock()
        self.use_cache, self.instruction, self._native, self._resolved_path = bool(use_cache), instruction, None, None
        self._cache: dict[str, float] = {}; self._dirty = 0; self.n_calls = self.n_pairs = self.n_hit = 0; self.forward_ms = self.load_ms = self.last_ms = 0.0
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            if (p := self.cache_dir / "scores.json").exists(): self._cache = json.loads(p.read_text(encoding="utf-8"))
        if not lazy: self.load()

    def load(self) -> float:
        if self._native is not None: return 0.0
        from . import _native as mk_native
        self._resolved_path = p = resolve_gguf_path(self.model_spec)
        cfg = mk_native.LlamaBackendConfig()
        cfg.model_path, cfg.n_gpu_layers, cfg.chunk_size, cfg.max_len = str(p), self.n_gpu_layers, self.chunk_size, self.max_len
        n_ctx = max(self.max_len, 1024 if self.chunk_size <= 8 else (1536 if self.chunk_size <= 16 else 2048))
        cfg.n_ctx = cfg.n_batch = n_ctx; cfg.n_ubatch = min(n_ctx, max(512, self.chunk_size * 48))
        cfg.n_threads = cfg.n_threads_batch = self.n_threads; cfg.flash_attn = cfg.mem_cache = True
        with self.gpu_lock:
            if self._native is not None: return 0.0
            self._native = mk_native.LlamaReranker(cfg)
        self.load_ms = round(float(self._native.load_ms), 1); return self.load_ms

    @staticmethod
    def _ckey(ins: str, q: str, d: str) -> str: return hashlib.sha1(f"{ins}\x00{q}\x00{d}".encode("utf-8")).hexdigest()

    def flush(self) -> None:
        if not self._dirty or not self.use_cache: return
        tmp = self.cache_dir / "scores.tmp.json"
        tmp.write_text(json.dumps(self._cache), encoding="utf-8"); tmp.replace(self.cache_dir / "scores.json"); self._dirty = 0

    def score(self, query: str, docs: Sequence[str], instruction: Optional[str] = None, use_cache: Optional[bool] = None) -> list[float]:
        if not (docs := list(docs)): return []
        ins, cache_on = instruction or self.instruction, (self.use_cache if use_cache is None else bool(use_cache))
        self.n_calls += 1; self.n_pairs += len(docs)
        keys = [self._ckey(ins, query, d) for d in docs] if cache_on else []
        scores: list[Optional[float]] = [self._cache.get(k) for k in keys] if cache_on else [None] * len(docs)
        miss = [i for i, s in enumerate(scores) if s is None]; self.n_hit += len(docs) - len(miss)
        if miss:
            self.load(); t0 = time.perf_counter()
            with self.gpu_lock: got = self._native.score(query, [docs[i] for i in miss], ins)
            ms = (time.perf_counter() - t0) * 1000.0; self.forward_ms += ms; self.last_ms = ms
            for i, s in zip(miss, got):
                scores[i] = float(s)
                if cache_on: self._cache[keys[i]] = float(s); self._dirty += 1
            if cache_on and self._dirty >= 500: self.flush()
        else: self.last_ms = 0.0
        return [float(s) for s in scores]

    def prewarm(self, instruction: Optional[str] = None) -> float:
        self.load()
        with self.gpu_lock:
            return float(self._native.prewarm(instruction or self.instruction))

    def stats(self) -> dict:
        return {"backend": "llama_cpp", "model": str(self._resolved_path or self.model_spec), "n_gpu_layers": self.n_gpu_layers,
                "chunk_size": self.chunk_size, "n_calls": self.n_calls, "n_pairs": self.n_pairs, "n_hit": self.n_hit,
                "forward_ms": round(self.forward_ms, 1), "load_ms": self.load_ms}
    def close(self) -> None: self.flush(); self._native = None


def build_retrieval_stack(cfg: RetrievalConfig, *, gpu_lock=None, lazy: bool = True):
    backend, lock, cache_root = (cfg.backend or "llama_cpp").lower(), (gpu_lock if gpu_lock is not None else threading.RLock()), Path(cfg.cache_dir)
    if backend == "cpu_hash": return CharTokenizer(), HashEmbedder(), (LexReranker() if cfg.rerank_enabled else None)
    if backend == "openai_api":
        if not cfg.embed_api_base_url: raise ValueError("retrieval.embed_api_base_url is required when backend='openai_api'")
        ek, eenv = cfg.embed_api_key, cfg.embed_api_key_env
        return (CharTokenizer(), OpenAIEmbeddingClient(cfg.embed_api_base_url, cfg.embed_api_model, api_key=ek,
                api_key_env=eenv, dim=cfg.embed_dim, cache_dir=cache_root / "emb_api", use_cache=cfg.use_cache),
                LexReranker() if cfg.rerank_enabled else None)
    if backend == "llama_cpp":
        emb = LlamaCppEmbedder(cfg.embed_model, device=cfg.device, n_gpu_layers=cfg.n_gpu_layers, n_threads=cfg.n_threads,
                               flash_attn=cfg.flash_attn, cache_dir=cache_root, gpu_lock=lock, lazy=True, use_cache=cfg.use_cache)
        rr = (LlamaCppReranker(cfg.rerank_model, device=cfg.device, n_gpu_layers=cfg.n_gpu_layers, chunk_size=cfg.rerank_chunk_size,
                               n_threads=cfg.n_threads, flash_attn=cfg.flash_attn, cache_dir=cache_root, gpu_lock=lock, lazy=True,
                               use_cache=cfg.use_cache) if cfg.rerank_enabled else None)
        if not lazy:
            emb.load()
            if rr is not None: rr.load()
        return LlamaCppTokenizer(emb), emb, rr
    raise ValueError(f"unknown retrieval backend {cfg.backend!r}")
