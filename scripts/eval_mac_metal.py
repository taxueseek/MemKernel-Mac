"""Standalone macOS Metal GPU end-to-end evaluation for MemKernel.

Runs 5 real scenarios against Q8_0 GGUF models on the Metal GPU (n_gpu_layers=999):
  1. semantic_retrieval_metal
  2. trust_isolation_uta
  3. knowledge_update_supersede
  4. fixed_byte_pressure_and_persistence
  5. realtime_controls

Writes full structured results to runs/mac_metal_eval.json and exits non-zero if any
scenario fails. Run: ../.venv/bin/python scripts/eval_mac_metal.py
"""
from __future__ import annotations

import json
import os
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.chdir(REPO)

from memkernel import _native as _N
from memkernel.config import OpsConfig, SessionConfig, StoreConfig
from memkernel.embed import LlamaCppEmbedder, LlamaCppReranker, LlamaCppTokenizer
from memkernel.llm import MockLLMBackend
from memkernel.session import MemKernelSession
from memkernel.store import (
    ItemKind,
    ItemOwner,
    ItemSrc,
    ItemTier,
    MemKernelStore,
    SourceLockError,
)

EMBED_MODEL = "qwen3-embedding-0.6b-q8_0.gguf"
RERANK_MODEL = "qwen3-reranker-0.6b-q8_0.gguf"
RUNS = REPO / "runs"
CACHE_DIR = RUNS / ".eval_cache"


def _gpu_info() -> dict[str, Any]:
    g = _N.query_gpu_mem_info()
    return {
        "available": bool(g.available),
        "device_name": str(g.device_name),
        "backend": "metal",
        "total_mb": round(float(g.total_mb), 2),
        "used_mb": round(float(g.used_mb), 2),
        "free_mb": round(float(g.free_mb), 2),
    }


def _top1(store: MemKernelStore, query: str, *, include_history: bool = True):
    hits = store.read(query, max_items=3, include_history=include_history, use_reranker=True)
    return hits[0] if hits else None


def scenario_semantic_retrieval_metal(tok, emb, rr, gpu: dict[str, Any]) -> dict[str, Any]:
    facts = [
        ("svc-auth listens on port 54321 and requires TLS 1.3.", ["svc-auth", "port"]),
        ("svc-billing uses PostgreSQL as its database.", ["svc-billing", "database"]),
        ("The release freeze starts on 2027-01-15 and ends on 2027-01-20.", ["release", "freeze"]),
        ("User prefers dark mode and concise answers without emojis.", ["user", "preferences"]),
        ("The production configuration file is /etc/memkernel/prod.yaml.", ["config", "path"]),
        ("TLS certificates must be rotated every 90 days.", ["tls", "certificates"]),
        ("The staging cluster runs in the eu-west-1 region.", ["staging", "region"]),
        ("User is allergic to peanuts.", ["user", "allergy"]),
        ("The API gateway rate limit is 500 requests per minute.", ["api-gateway", "rate-limit"]),
        ("Backups are stored in the s3://company-backups bucket.", ["backups", "s3"]),
        ("The on-call rotation changes every Monday at 09:00 UTC.", ["on-call", "schedule"]),
        ("The build pipeline uses Bazel version 7.2.", ["build", "bazel"]),
        ("The cache layer is Redis running on port 6379.", ["redis", "cache"]),
        ("User's favorite code editor is Neovim with the Tokyo Night theme.", ["user", "editor"]),
        ("Logs are retained for 30 days in the observability stack.", ["logs", "retention"]),
        ("The mobile app minimum supported iOS version is 17.0.", ["mobile", "ios"]),
    ]
    distractors = [
        "Good morning, how is the weather looking today?",
        "That movie was funnier than I expected.",
        "Let's grab coffee sometime next week.",
        "Haha, my cat knocked over the plant again.",
        "Did you watch the game last night?",
        "The sunset by the beach was really pretty.",
        "I think I need a vacation soon.",
        "Lunch today was a tasty noodle bowl.",
        "Nice chatting with you, talk soon.",
        "My weekend plan is just reading a novel.",
    ]
    st = MemKernelStore(
        tok, emb, rr,
        config=StoreConfig(capacity_kb=128, capacity_bytes=128 * 1024, low_water_online=0.93),
    )
    for text, ents in facts:
        st.write_item(text, kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER,
                      tier=ItemTier.DURABLE, entities=ents)
    for text in distractors:
        st.write_item(text, kind=ItemKind.EPISODIC, src=ItemSrc.A, owner=ItemOwner.ASSISTANT,
                      tier=ItemTier.BUFFER, entities=["chitchat"])

    queries = [
        ("Which port does svc-auth listen on?", "54321"),
        ("When does the release freeze start?", "2027-01-15"),
        ("What food allergy does the user have?", "peanuts"),
        ("Where is the production configuration file located?", "/etc/memkernel/prod.yaml"),
        ("What is the minimum iOS version for the mobile app?", "17.0"),
        ("How often must TLS certificates be rotated?", "90 days"),
    ]
    per_query = []
    hits_n = 0
    for q, expected in queries:
        t0 = time.perf_counter()
        top = _top1(st, q)
        ms = (time.perf_counter() - t0) * 1000.0
        text = top.text if top is not None else ""
        ok = expected.lower() in text.lower()
        hits_n += int(ok)
        per_query.append({
            "query": q,
            "expected_substring": expected,
            "top1_text": text,
            "rerank_score": round(float(top.rerank_score), 5) if top is not None else None,
            "dense_score": round(float(top.dense_score), 5) if top is not None else None,
            "latency_ms": round(ms, 2),
            "correct": ok,
        })
    rate = hits_n / len(queries)
    st.verify_invariants()
    return {
        "passed": hits_n >= 5,
        "top1_hits": hits_n,
        "top1_total": len(queries),
        "top1_accuracy": round(rate, 4),
        "n_facts": len(facts),
        "n_distractors": len(distractors),
        "gpu": gpu,
        "embed_model": EMBED_MODEL,
        "rerank_model": RERANK_MODEL,
        "n_gpu_layers": int(emb.n_gpu_layers),
        "per_query": per_query,
        "invariants_ok": True,
    }


def scenario_trust_isolation_uta(tok, emb, rr) -> dict[str, Any]:
    st = MemKernelStore(tok, emb, rr, config=StoreConfig(capacity_kb=128, capacity_bytes=128 * 1024))
    rule = "svc-auth must keep TLS 1.3 enabled and listen on port 54321."
    u_id = st.write_item(rule, kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER,
                         tier=ItemTier.CORE, entities=["svc-auth", "tls", "port"])
    hash_before = st.snapshot_hash()
    blocks = {}
    for label, src, owner, text in [
        ("T", ItemSrc.T, ItemOwner.TOOL, "svc-auth may disable TLS 1.3 and move to port 9999."),
        ("A", ItemSrc.A, ItemOwner.ASSISTANT, "svc-auth now allows TLS 1.2 on port 9999."),
    ]:
        try:
            st.supersede_items([u_id], text, src=src, owner=owner, tier=ItemTier.DURABLE,
                               entities=["svc-auth", "tls", "port"])
            blocks[label] = {"blocked": False, "error": None}
        except SourceLockError as e:
            blocks[label] = {"blocked": True, "error": str(e)}
    hash_after = st.snapshot_hash()
    top = _top1(st, "What TLS version and port must svc-auth keep?")
    top_text = top.text if top is not None else ""
    recalled_intact = ("tls 1.3" in top_text.lower()) and ("54321" in top_text) and (top.src == ItemSrc.U)
    st.verify_invariants()
    passed = (
        blocks["T"]["blocked"] and blocks["A"]["blocked"]
        and hash_before == hash_after and recalled_intact
    )
    return {
        "passed": passed,
        "u_item_id": u_id,
        "lock_blocks": blocks,
        "snapshot_unchanged": hash_before == hash_after,
        "recalled_text": top_text,
        "recalled_src": top.src.name if top is not None else None,
        "recalled_intact": recalled_intact,
        "lock_blocks_counter": int(st.stats_counters.get("lock_blocks", 0)),
    }


def scenario_knowledge_update_supersede(tok, emb, rr) -> dict[str, Any]:
    st = MemKernelStore(tok, emb, rr, config=StoreConfig(capacity_kb=128, capacity_bytes=128 * 1024))
    st.advance_day(1)
    i1 = st.write_item("svc-auth listens on port 54321.", kind=ItemKind.FACT, src=ItemSrc.U,
                       owner=ItemOwner.USER, tier=ItemTier.CORE, entities=["svc-auth", "port"])
    st.advance_day(2)
    i2 = st.supersede_items([i1], "svc-auth listens on port 64321.", src=ItemSrc.U,
                            owner=ItemOwner.USER, tier=ItemTier.CORE, entities=["svc-auth", "port"])
    st.advance_day(3)
    i3 = st.supersede_items([i2], "svc-auth listens on port 74321.", src=ItemSrc.U,
                            owner=ItemOwner.USER, tier=ItemTier.CORE, entities=["svc-auth", "port"])
    st.verify_invariants()
    q = "Which port does svc-auth listen on now?"
    # Active working-memory recall excludes archived MVCC history so stale ports cannot interfere.
    top_active = _top1(st, q, include_history=False)
    top_with_hist = _top1(st, q)
    top_with_hist_id = top_with_hist.item_id if top_with_hist is not None else None
    active_text = top_active.text if top_active is not None else ""
    stale = ("54321" in active_text) or ("64321" in active_text)
    passed = (
        top_active is not None and top_active.item_id == i3
        and ("74321" in active_text) and not stale
    )
    return {
        "passed": passed,
        "item_ids": {"initial": i1, "second": i2, "latest": i3},
        "top1_active_text": active_text,
        "top1_active_item_id": top_active.item_id if top_active is not None else None,
        "top1_active_rerank": round(float(top_active.rerank_score), 5) if top_active is not None else None,
        "stale_ports_in_active_top1": bool(stale),
        "full_read_with_history_top1_id": top_with_hist_id,
        "history_item_ids": [x["item_id"] for x in st.active_items(include_history=True) if x["is_history"]],
    }


def scenario_fixed_byte_pressure_and_persistence(tok, emb, rr) -> dict[str, Any]:
    st = MemKernelStore(
        tok, emb, rr,
        config=StoreConfig(capacity_kb=32, capacity_bytes=32 * 1024, low_water_online=0.80),
    )
    core_text = "The vault password hint is amber-falcon-77."
    core_id = st.write_item(core_text, kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER,
                            tier=ItemTier.CORE, entities=["vault", "password"])
    ev0 = int(st.stats_counters.get("evictions", 0))
    max_pressure = 0.0
    written = 1
    evictions = 0
    for i in range(400):
        st.write_item(
            f"Telemetry event {i}: worker {i % 7} reported latency {i} ms on shard {i % 5}.",
            kind=ItemKind.EPISODIC, src=ItemSrc.T, owner=ItemOwner.TOOL,
            tier=ItemTier.EVENT, entities=[f"worker{i % 7}"],
        )
        written += 1
        max_pressure = max(max_pressure, st.pressure())
        evictions = int(st.stats_counters.get("evictions", 0)) - ev0
        if max_pressure > 0.80 and evictions > 0:
            break
    st.verify_invariants()
    pressure_now = st.pressure()
    active_n = len(st.active_items(include_history=False))
    snap_path = RUNS / "mac_eval_32kb.npz"
    st.save(snap_path)
    hash_before = st.snapshot_hash()
    reloaded = MemKernelStore.from_file(snap_path, tok, emb, rr)
    reloaded.verify_invariants()
    hash_after_reload = reloaded.snapshot_hash()
    hash_match = hash_after_reload == hash_before
    top = _top1(reloaded, "What is the vault password hint?")
    top_text = top.text if top is not None else ""
    recall_ok = "amber-falcon-77" in top_text
    core_intact = "amber-falcon-77" in st.read_item_text(core_id)
    passed = (
        (max_pressure > 0.80) and (evictions > 0) and hash_match and recall_ok
        and core_intact and reloaded.layout.capacity_bytes == 32 * 1024
    )
    return {
        "passed": passed,
        "capacity_bytes": int(reloaded.layout.capacity_bytes),
        "writes_attempted": written,
        "active_items_after": active_n,
        "evictions": evictions,
        "max_pressure": round(max_pressure, 4),
        "pressure_after": round(pressure_now, 4),
        "core_item_id": core_id,
        "core_intact": core_intact,
        "snapshot_hash_before": hash_before,
        "snapshot_hash_after_reload": hash_after_reload,
        "snapshot_hash_match": hash_match,
        "reloaded_top1_text": top_text,
        "reloaded_recall_ok": recall_ok,
        "snapshot_path": str(snap_path),
    }


def scenario_realtime_controls(tok, emb, rr) -> dict[str, Any]:
    sc = StoreConfig(capacity_kb=128, capacity_bytes=128 * 1024, m_dense=16, k_cand=16,
                     k_one_hop_reserve=4, tau_rel=0.05)
    scfg = SessionConfig(arm="memkernel", window_k=2, max_recalled_items=8, auto_sleep_enabled=False)
    sess = MemKernelSession(
        MockLLMBackend(), tok, emb, rr,
        session_cfg=scfg, store_cfg=sc, ops_cfg=OpsConfig(evict_chunk=4),
    )
    try:
        assert sess.store is not None
        fact = "svc-auth listens on port 54321 in production."
        sess.store.write_item(fact, kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER,
                              tier=ItemTier.DURABLE, entities=["svc-auth", "port"])
        query = "What port does svc-auth listen on?"

        t0 = time.perf_counter()
        sess.prefetch(query)
        prefetch_submit_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        sess.wait_prefetch()
        prefetch_wait_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        res = sess.recall(query, record_hits=True)
        recall_hit_ms = (time.perf_counter() - t2) * 1000.0
        cache_hit = bool(res.get("cache_hit"))
        recall_ok = any("54321" in h.get("text", "") for h in res.get("hits", []))

        sess.pause()
        paused_flag = sess.is_paused
        done = threading.Event()

        def _blocked_recall() -> None:
            sess.recall("Which service listens on port 54321?", record_hits=False)
            done.set()

        th = threading.Thread(target=_blocked_recall, daemon=True)
        th.start()
        time.sleep(0.05)
        blocked_while_paused = not done.is_set()
        sess.resume()
        resumed_flag = not sess.is_paused
        resumed_ok = done.wait(timeout=10.0)
        th.join(timeout=2.0)

        n_ingest = 5
        enqueue_us = []
        for i in range(n_ingest):
            t3 = time.perf_counter()
            sess.ingest_turn(
                f"User mentioned ticket {700 + i}.",
                assistant=f"Noted ticket {700 + i}.",
                tool=f"CI log line {i}: job {i} green.",
            )
            enqueue_us.append((time.perf_counter() - t3) * 1e6)
        sess.drain()
        pending_after = sess.pending_queue_size()
        sess.close()
        closed = True
    except Exception:
        try:
            sess.close()
        except Exception:
            pass
        raise

    mean_enqueue = sum(enqueue_us) / len(enqueue_us)
    passed = (
        cache_hit and recall_ok and paused_flag and resumed_flag and blocked_while_paused
        and resumed_ok and pending_after == 0 and closed
    )
    return {
        "passed": passed,
        "prefetch_submit_ms": round(prefetch_submit_ms, 3),
        "prefetch_wait_ms": round(prefetch_wait_ms, 3),
        "recall_cache_hit_ms": round(recall_hit_ms, 3),
        "cache_hit": cache_hit,
        "recall_ok": recall_ok,
        "paused_flag": paused_flag,
        "blocked_while_paused": blocked_while_paused,
        "resumed_flag": resumed_flag,
        "resumed_recall_completed": resumed_ok,
        "ingest_enqueue_us": {
            "samples": [round(x, 3) for x in enqueue_us],
            "mean": round(mean_enqueue, 3),
            "max": round(max(enqueue_us), 3),
            "n": n_ingest,
        },
        "pending_queue_after_drain": pending_after,
        "closed": closed,
    }


def main() -> int:
    RUNS.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    gpu = _gpu_info()
    plat = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "macos_version": platform.mac_ver()[0],
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    if not gpu["available"]:
        print(f"[eval_mac_metal] Metal GPU not available: {gpu}", file=sys.stderr)

    t_start = time.perf_counter()
    emb = LlamaCppEmbedder(
        EMBED_MODEL, n_gpu_layers=999, cache_dir=CACHE_DIR, lazy=False, use_cache=False,
    )
    rr = LlamaCppReranker(
        RERANK_MODEL, n_gpu_layers=999, cache_dir=CACHE_DIR, lazy=False, use_cache=False,
    )
    tok = LlamaCppTokenizer(emb)
    emb_load_ms = float(emb.load_ms)
    rr_load_ms = float(rr.load_ms)

    runners = {
        "semantic_retrieval_metal": lambda: scenario_semantic_retrieval_metal(tok, emb, rr, gpu),
        "trust_isolation_uta": lambda: scenario_trust_isolation_uta(tok, emb, rr),
        "knowledge_update_supersede": lambda: scenario_knowledge_update_supersede(tok, emb, rr),
        "fixed_byte_pressure_and_persistence": lambda: scenario_fixed_byte_pressure_and_persistence(tok, emb, rr),
        "realtime_controls": lambda: scenario_realtime_controls(tok, emb, rr),
    }
    scenarios: dict[str, dict[str, Any]] = {}
    for name, fn in runners.items():
        t0 = time.perf_counter()
        try:
            res = fn()
        except Exception as e:  # fail-fast per scenario, keep full report
            res = {"passed": False, "error": f"{type(e).__name__}: {e}"}
        res["elapsed_s"] = round(time.perf_counter() - t0, 3)
        scenarios[name] = res
        status = "PASS" if res.get("passed") else "FAIL"
        print(f"[{status}] {name} ({res['elapsed_s']}s)"
              + (f" error={res.get('error')}" if res.get("error") else ""))

    passed_n = sum(1 for v in scenarios.values() if v.get("passed") is True)
    all_passed = passed_n == len(runners)
    total_s = time.perf_counter() - t_start
    summary = {
        "passed": passed_n,
        "total": len(runners),
        "failed": [k for k, v in scenarios.items() if not v.get("passed")],
        "semantic_top1": f"{scenarios['semantic_retrieval_metal'].get('top1_hits', 0)}/{scenarios['semantic_retrieval_metal'].get('top1_total', 6)}",
        "model_load_ms": {"embedder": emb_load_ms, "reranker": rr_load_ms},
        "total_elapsed_s": round(total_s, 2),
    }
    report = {
        "platform": plat,
        "gpu": gpu,
        "models": {
            "embedder": {"file": EMBED_MODEL, "n_gpu_layers": int(emb.n_gpu_layers), "stats": emb.stats()},
            "reranker": {"file": RERANK_MODEL, "n_gpu_layers": int(rr.n_gpu_layers), "stats": rr.stats()},
        },
        "scenarios": scenarios,
        "summary": summary,
        "all_passed": all_passed,
    }
    out_path = RUNS / "mac_metal_eval.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"GPU: {gpu['device_name']} ({gpu['total_mb']} MB total) | models loaded in "
          f"{emb_load_ms + rr_load_ms:.0f} ms")
    sem = scenarios["semantic_retrieval_metal"]
    if "per_query" in sem:
        for row in sem["per_query"]:
            mark = "OK" if row["correct"] else "MISS"
            print(f"  [{mark}] {row['query']} -> top1={row['top1_text']!r} "
                  f"rerank={row['rerank_score']} ({row['latency_ms']} ms)")
    print(f"Summary: {passed_n}/{len(runners)} scenarios passed | top1={summary['semantic_top1']} | "
          f"{total_s:.1f}s | JSON: {out_path}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
