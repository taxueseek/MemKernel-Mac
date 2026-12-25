"""Tests for Quench-inspired Apple Silicon optimizations in MemKernel-Mac."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from memkernel import _native as N
from memkernel import common as C
from memkernel.config import StoreConfig
from memkernel.embed import (
    LlamaCppEmbedder,
    LlamaCppReranker,
    LlamaCppTokenizer,
    resolve_gguf_path,
)
from memkernel.store import ItemKind, ItemOwner, ItemSrc, ItemTier, MemKernelStore

ROOT = Path(__file__).resolve().parent.parent


def _has_q8_models() -> bool:
    try:
        resolve_gguf_path("qwen3-embedding-0.6b-q8_0.gguf")
        resolve_gguf_path("qwen3-reranker-0.6b-q8_0.gguf")
        return True
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _has_q8_models(), reason="Q8_0 GGUF models not installed")
def test_embedder_prewarm_and_keep_warm_ping_preserve_vectors():
    ep = str(resolve_gguf_path("qwen3-embedding-0.6b-q8_0.gguf"))
    cfg = N.LlamaBackendConfig()
    cfg.model_path = ep
    cfg.n_gpu_layers = 999
    cfg.max_len = 512
    cfg.n_ctx = cfg.n_batch = 512
    cfg.n_ubatch = 512
    cfg.flash_attn = True
    cfg.mem_cache = False
    cfg.prewarm = True

    emb = N.LlamaEmbedder(cfg)
    assert hasattr(emb, "prewarm") and hasattr(emb, "keep_warm_ping")

    v_before = np.asarray(emb.embed_query("Which port does svc-auth listen on?", 128), dtype=np.float32)
    ping_ms = float(emb.keep_warm_ping())
    assert ping_ms >= 0.0
    v_after = np.asarray(emb.embed_query("Which port does svc-auth listen on?", 128), dtype=np.float32)

    assert abs(float(np.linalg.norm(v_before)) - 1.0) < 1e-3
    assert float(np.max(np.abs(v_before - v_after))) < 1e-4
    # Calling prewarm again when already warm should be a fast no-op
    assert float(emb.prewarm()) < 5.0


@pytest.mark.skipif(not _has_q8_models(), reason="Q8_0 GGUF models not installed")
def test_reranker_prewarm_crossover_and_fused_prefix_retention():
    rp = str(resolve_gguf_path("qwen3-reranker-0.6b-q8_0.gguf"))
    cfg = N.LlamaBackendConfig()
    cfg.model_path = rp
    cfg.n_gpu_layers = 999
    cfg.chunk_size = 8
    cfg.max_len = 1024
    cfg.n_ctx = cfg.n_batch = 1024
    cfg.n_ubatch = 512
    cfg.flash_attn = True
    cfg.mem_cache = False
    cfg.prewarm = True

    rr = N.LlamaReranker(cfg)
    assert hasattr(rr, "prewarm")
    # Re-calling prewarm with default instruction is idempotent
    assert float(rr.prewarm(C.RERANK_DEFAULT_INSTRUCTION)) < 5.0

    docs = [
        "svc-auth listens on port 54321 and requires TLS 1.3.",
        "svc-billing uses PostgreSQL as its database.",
        "The release freeze starts on 2027-01-15 and ends on 2027-01-20.",
        "TLS certificates must be rotated every 90 days.",
        "Backups are stored in the s3://company-backups bucket.",
        "User is allergic to peanuts.",
    ]

    # 1. Short query across B=5 (hits fused path under crossover) vs B=2 (fused) + prefix retention
    q_short = "svc-auth port?"
    s_b2 = rr.score(q_short, docs[:2], C.RERANK_DEFAULT_INSTRUCTION)
    # Same query on remaining docs must reuse retained seq-0 prefix accurately
    s_rest = rr.score(q_short, docs[2:], C.RERANK_DEFAULT_INSTRUCTION)
    s_all = rr.score(q_short, docs, C.RERANK_DEFAULT_INSTRUCTION)

    assert len(s_b2) == 2 and len(s_rest) == 4 and len(s_all) == 6
    assert s_b2[0] > 0.80 and s_b2[1] < 0.25
    for a, b in zip(s_b2 + s_rest, s_all):
        assert abs(a - b) < 2e-2, f"score mismatch across fused/retained paths: {a} vs {b}"

    # 2. Long query across B=4 (switches to 2-pass under roofline crossover) vs single-doc reference
    q_long = (
        "Please verify the production deployment settings, listening port, "
        "TLS certificate rotation schedule, and database engine for svc-auth?"
    )
    s_long_b4 = rr.score(q_long, docs[:4], C.RERANK_DEFAULT_INSTRUCTION)
    s_long_b1 = [rr.score(q_long, [d], C.RERANK_DEFAULT_INSTRUCTION)[0] for d in docs[:4]]
    assert s_long_b4[0] > 0.70
    for a, b in zip(s_long_b4, s_long_b1):
        assert abs(a - b) < 2e-2, f"long-query 2-pass vs B=1 mismatch: {a} vs {b}"


@pytest.mark.skipif(not _has_q8_models(), reason="Q8_0 GGUF models not installed")
def test_store_adaptive_cascade_preserves_multihop_paraphrase_and_zero_hit():
    emb = LlamaCppEmbedder("qwen3-embedding-0.6b-q8_0.gguf", lazy=False, use_cache=False)
    tok = LlamaCppTokenizer(emb)
    rr = LlamaCppReranker("qwen3-reranker-0.6b-q8_0.gguf", lazy=False, use_cache=False)
    try:
        st = MemKernelStore(tok, emb, rr, config=StoreConfig(capacity_kb=128, capacity_bytes=128 * 1024))
        for text, ents in [
            ("svc-auth listens on port 54321 and requires TLS 1.3.", ["svc-auth", "tls"]),
            ("svc-billing uses PostgreSQL as its database.", ["svc-billing", "database"]),
            ("TLS certificates must be rotated every 90 days.", ["tls", "certificates"]),
            ("Backups are stored in the s3://company-backups bucket.", ["backups", "s3"]),
            ("User is allergic to peanuts.", ["user", "allergy"]),
            ("Project Orion is led by Alice and deploys via svc-auth.", ["orion", "alice", "svc-auth"]),
            ("Alice works remotely from Zurich in CET timezone.", ["alice", "zurich"]),
        ]:
            st.write_item(text, kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER, tier=ItemTier.DURABLE, entities=ents)
        for ch in [
            "Good morning, how is the weather looking today?",
            "Haha, my cat knocked over the plant again.",
            "The sunset by the beach was really pretty.",
            "Lunch today was a tasty noodle bowl.",
            "My weekend plan is just reading a novel.",
        ]:
            st.write_item(ch, kind=ItemKind.EPISODIC, src=ItemSrc.A, owner=ItemOwner.ASSISTANT, tier=ItemTier.BUFFER, entities=["chitchat"])

        # Paraphrase recall (rank #1 coarse beats #0 coarse after rerank)
        hits_s3 = st.read("Where do automated database snapshots get archived in the cloud?", max_items=6)
        assert hits_s3 and "s3://company-backups" in hits_s3[0].text

        # Multi-fact TLS recall (must return BOTH TLS facts!)
        hits_tls = st.read("How often must TLS certificates be rotated?", max_items=6)
        tls_texts = [h.text for h in hits_tls]
        assert any("90 days" in t for t in tls_texts) and any("54321" in t for t in tls_texts)

        # 1-hop entity bridge (Project Orion -> svc-auth -> port 54321)
        hits_orion = st.read("Which port does Project Orion's authentication service use?", max_items=6)
        orion_texts = [h.text for h in hits_orion[:3]]
        assert any("54321" in t for t in orion_texts)

        # Zero-hit query must still return empty
        hits_zero = st.read("What is the quantum chromodynamics strong coupling constant at 91 GeV?", max_items=6)
        assert hits_zero == []
    finally:
        rr.close()
        emb.close()


def test_mk_mem_check_cli_reports_hardware_and_fit():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "mk_mem_ctl.py"), "check"],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert "Metal GPU" in out
    assert "Recommended preset" in out


def test_mcp_server_async_prewarm_and_keep_warm_option():
    with tempfile.TemporaryDirectory() as td:
        snap = str(Path(td) / "test.npz")
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "scripts" / "mcp_server.py"),
             "--snapshot", snap, "--backend", "cpu_hash", "--keep-warm", "2"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        assert proc.stdin and proc.stdout
        try:
            def rpc(req: dict):
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
                return json.loads(proc.stdout.readline()) if "id" in req else None

            t0 = time.perf_counter()
            init_resp = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
            init_ms = (time.perf_counter() - t0) * 1000.0
            assert init_resp["result"]["serverInfo"]["name"] == "memkernel"
            assert init_ms < 250.0  # non-blocking handshake

            rpc({"jsonrpc": "2.0", "method": "notifications/initialized"})
            w = rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                "name": "mem_write",
                "arguments": {"fact": "svc-auth listens on port 54321.", "entities": ["svc-auth"], "src": "U", "tier": "core"},
            }})
            assert not w["result"]["isError"]
            r = rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": "mem_recall", "arguments": {"query": "svc-auth port"},
            }})
            payload = json.loads(r["result"]["content"][0]["text"])
            assert payload["count"] >= 1 and "54321" in payload["hits"][0]["text"]
        finally:
            proc.stdin.close()
            proc.wait(timeout=5)
