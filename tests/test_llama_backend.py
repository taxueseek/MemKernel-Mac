"""Unit and live GGUF smoke/accuracy tests for the native llama.cpp retrieval backend."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from memkernel.config import MemKernelConfig, RetrievalConfig
from memkernel.embed import (
    LlamaCppEmbedder,
    LlamaCppReranker,
    LlamaCppTokenizer,
    available_gguf,
    build_retrieval_stack,
    resolve_gguf_path,
)

ROOT = Path(__file__).resolve().parent.parent


def _has_gguf(name: str) -> bool:
    try:
        resolve_gguf_path(name)
        return True
    except FileNotFoundError:
        return False


def test_all_configs_load_with_llama_cpp_backend():
    for path in sorted((ROOT / "configs").glob("*.json")):
        cfg = MemKernelConfig.from_file(path)
        assert cfg.retrieval.backend == "llama_cpp", f"{path.name} expected llama_cpp"
        assert cfg.retrieval.embed_model.endswith(".gguf")
        assert cfg.retrieval.rerank_model.endswith(".gguf")


@pytest.mark.parametrize("wanted, other", [("bf16", "q8_0"), ("q8_0", "bf16")])
def test_missing_model_falls_back_to_other_precision(tmp_path, monkeypatch, recwarn, wanted, other):
    monkeypatch.setenv("MEMKERNEL_MODEL_DIR", str(tmp_path))
    spec = f"fake-{wanted}.gguf"
    assert available_gguf(spec) == spec  # neither exists: the error names the configured file
    (tmp_path / f"fake-{other}.gguf").touch()
    assert not recwarn
    with pytest.warns(UserWarning, match=f"using fake-{other}.gguf"):
        emb = LlamaCppEmbedder(spec, cache_dir=tmp_path / "cache")
    assert emb.cache_dir.name == f"emb_fake-{other}"  # never mixes vectors of two models in one cache
    (tmp_path / spec).touch()
    assert available_gguf(spec) == spec


def test_presets_default_to_downloadable_models():
    """Q8_0 files have public downloads, BF16 files do not. Only the benchmark preset keeps BF16."""
    for path in (ROOT / "configs").glob("*.json"):
        cfg = MemKernelConfig.from_file(path).retrieval
        ending = "-bf16.gguf" if path.name.startswith("benchmark_") else "-q8_0.gguf"
        assert cfg.embed_model.endswith(ending) and cfg.rerank_model.endswith(ending), path.name
    cfg = MemKernelConfig.from_preset(128).retrieval
    assert cfg.embed_model.endswith("-q8_0.gguf") and cfg.rerank_model.endswith("-q8_0.gguf")


def test_no_pytorch_import_in_memkernel_embed():
    src = (ROOT / "memkernel" / "embed.py").read_text(encoding="utf-8")
    assert "import torch" not in src
    assert "_RerankGraphs" not in src
    assert "local_qwen" not in src


def test_build_retrieval_stack_cpu_hash():
    tok, emb, rr = build_retrieval_stack(RetrievalConfig(backend="cpu_hash"))
    assert tok.count_tokens("hello") == 5
    v = emb.embed_query("hello", dim=128)
    assert v.shape == (128,)
    assert rr is not None and len(rr.score("hello", ["hello world"])) == 1


@pytest.mark.skipif(
    not (_has_gguf("qwen3-embedding-0.6b-q8_0.gguf") and _has_gguf("qwen3-reranker-0.6b-q8_0.gguf")),
    reason="Q8_0 GGUF models not present in data/models or MEMKERNEL_MODEL_DIR",
)
def test_llama_cpp_q8_gpu_embed_rerank_and_tokenizer(tmp_path):
    cfg = RetrievalConfig(
        backend="llama_cpp",
        embed_model="qwen3-embedding-0.6b-q8_0.gguf",
        rerank_model="qwen3-reranker-0.6b-q8_0.gguf",
        n_gpu_layers=999,
        rerank_chunk_size=8,
        use_cache=False,
        cache_dir=str(tmp_path / "cache_gpu"),
    )
    tok, emb, rr = build_retrieval_stack(cfg, lazy=True)
    assert isinstance(tok, LlamaCppTokenizer)
    assert isinstance(emb, LlamaCppEmbedder)
    assert isinstance(rr, LlamaCppReranker)

    try:
        sample = "Service svc-auth listens on port 54321 in Tokyo (2026-05-12)."
        ids = tok.encode(sample)
        assert len(ids) > 5 and tok.decode(ids) == sample

        q_vec = emb.embed_query("What port does svc-auth listen on?", dim=128)
        d_vecs = emb.embed_docs(
            [
                "svc-auth listens on port 54321 in production.",
                "Yesterday I baked banana bread with walnuts.",
            ],
            dim=128,
        )
        assert q_vec.shape == (128,) and d_vecs.shape == (2, 128)
        assert abs(float(np.linalg.norm(q_vec)) - 1.0) < 1e-3
        sims = d_vecs @ q_vec
        assert float(sims[0]) > float(sims[1]) + 0.15

        scores = rr.score(
            "What port does svc-auth listen on?",
            [
                "svc-auth listens on port 54321 in production.",
                "Yesterday I baked banana bread with walnuts.",
            ],
            use_cache=False,
        )
        assert len(scores) == 2
        assert scores[0] > 0.75 and scores[1] < 0.25
    finally:
        rr.close()
        emb.close()


@pytest.mark.skipif(
    not (_has_gguf("qwen3-embedding-0.6b-q8_0.gguf") and _has_gguf("qwen3-reranker-0.6b-q8_0.gguf")),
    reason="Q8_0 GGUF models not present in data/models or MEMKERNEL_MODEL_DIR",
)
def test_llama_cpp_q8_cpu_avx2_smoke(tmp_path):
    cfg = RetrievalConfig(
        backend="llama_cpp",
        embed_model="qwen3-embedding-0.6b-q8_0.gguf",
        rerank_model="qwen3-reranker-0.6b-q8_0.gguf",
        device="cpu",
        rerank_chunk_size=8,
        use_cache=False,
        cache_dir=str(tmp_path / "cache_cpu"),
    )
    tok, emb, rr = build_retrieval_stack(cfg, lazy=True)
    try:
        assert emb.n_gpu_layers == 0
        assert rr.n_gpu_layers == 0
        v = emb.embed_query("What port does svc-auth use?", dim=128)
        assert v.shape == (128,) and abs(float(np.linalg.norm(v)) - 1.0) < 1e-3
        scores = rr.score(
            "What port does svc-auth use?",
            [
                "svc-auth listens on port 54321 in production.",
                "Unrelated note about gardening roses.",
            ],
            use_cache=False,
        )
        assert len(scores) == 2
        assert scores[0] > scores[1]
    finally:
        rr.close()
        emb.close()
