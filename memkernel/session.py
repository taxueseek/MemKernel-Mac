"""MemKernelSession: Thin Python shell over the C++ async write-queued Session engine (`libmemkernel`)."""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

from . import _native as _N
from . import common as C
from . import ops as O
from . import store as S
from .config import DEFAULT_PERSONA_PROMPT, MemKernelConfig, OpsConfig, SessionConfig, StoreConfig
from .embed import build_retrieval_stack, quantize_int8, unit_rows_int8
from .llm import build_llm_client

ARMS = ("memkernel", "nomem", "lru_rag", "full_context")


@dataclass
class ChatTurnResult:
    reply: str; arm: str; model: str
    tool_calls: list[dict] = field(default_factory=list)
    recalled: list[dict] = field(default_factory=list)
    trace: dict = field(default_factory=dict)
    prompt_tokens: int = 0; completion_tokens: int = 0; cached_tokens: int = 0; reasoning_tokens: int = 0
    latency_ms: float = 0.0; from_cache: bool = False; billing_source: str = ""
    cost: float = 0.0; allowance_usd: float = 0.0; auto_sleep_report: Optional[dict] = None; finish_reason: str = "stop"


@dataclass
class SubagentBrief:
    task: str; system_constraints: str; recalled_context: str; recalled_items: list[dict[str, Any]]; trace: dict[str, Any]
    def as_prompt(self) -> str:
        return "\n\n".join([b for b in (self.system_constraints, self.recalled_context, f"<task>\n{self.task}\n</task>") if b])


def _sleep_dict(r: _N.SleepResult) -> dict[str, Any]:
    return {"day": int(r.day), "pressure_before": float(r.pressure_before), "pressure_after": float(r.pressure_after),
            "reached_low_water": bool(r.reached_low_water), "n_clusters": int(r.n_clusters), "commits": int(r.commits),
            "rollbacks": int(r.rollbacks), "ops_applied": int(r.ops_applied), "ops_rejected": int(r.ops_rejected), "evicted": int(r.evicted)}


class LRURagStore:
    def __init__(self, tokenizer, embedder, capacity_bytes: int = 128 * 1024, dim: int = C.EMBED_DIM):
        self.tok, self.emb, self.capacity_bytes, self.dim = tokenizer, embedder, int(capacity_bytes), int(dim)
        self.entries: list[dict[str, Any]] = []; self._seq = self.used_bytes = 0

    def add(self, text: str, day: int = 1) -> None:
        clean = C.neutralize_xml(C.clean_text(text))
        ids = self.tok.encode(clean)[:120] if clean else []
        if not ids: return
        trimmed = self.tok.decode(ids); need = len(ids) * 3 + self.dim + 16
        while self.entries and self.used_bytes + need > self.capacity_bytes:
            self.entries.sort(key=lambda e: e["last_used"]); self.used_bytes -= self.entries.pop(0)["nbytes"]
        if need > self.capacity_bytes: return
        q, _ = quantize_int8(self.emb.embed_docs([trimmed], dim=self.dim)[0]); self._seq += 1
        self.entries.append({"id": self._seq, "text": trimmed, "day": day, "n_tokens": len(ids), "nbytes": need, "vec": q, "last_used": self._seq})
        self.used_bytes += need

    def read(self, query: str, top_k: int = 6, token_budget: int = 320, record_hits: bool = True) -> list[dict[str, Any]]:
        if not self.entries or not query.strip(): return []
        qv = self.emb.embed_query(C.clean_text(query), dim=self.dim).astype(np.float32)
        sims = unit_rows_int8(np.stack([e["vec"] for e in self.entries])) @ qv
        out, used_tok = [], 0
        for idx in np.argsort(-sims)[:max(top_k * 2, top_k)]:
            e = self.entries[int(idx)]
            if used_tok + e["n_tokens"] > token_budget and out: continue
            if record_hits: self._seq += 1; e["last_used"] = self._seq
            out.append({"item_id": e["id"], "text": e["text"], "src": "U", "owner": "user", "tier": "event",
                        "day": e["day"], "created": e["id"], "n_tokens": e["n_tokens"], "rerank_score": round(float(sims[int(idx)]), 4)})
            used_tok += e["n_tokens"]
            if len(out) >= top_k: break
        return out


class MemKernelSession:
    def __init__(self, llm, tokenizer, embedder, reranker=None, *, session_cfg: Optional[SessionConfig] = None,
                 store_cfg: Optional[StoreConfig] = None, ops_cfg: Optional[OpsConfig] = None, session_id: str = "memkernel-session"):
        self.llm, self.tok, self.emb, self.rr, self.cfg = llm, tokenizer, embedder, reranker, session_cfg or SessionConfig()
        if self.cfg.arm not in ARMS: raise ValueError(f"unknown arm {self.cfg.arm!r}, expected one of {ARMS}")
        self.session_id, self._cur_day, self._lock = session_id, 1, threading.RLock()
        self.store: Optional[S.MemKernelStore] = None; self.updater: Optional[O.MicroBatchUpdater] = None
        self.sleeper: Optional[O.NightlyConsolidator] = None; self.lru: Optional[LRURagStore] = None; self._native_sess: Optional[_N.Session] = None

        sc, oc = store_cfg or StoreConfig(), ops_cfg or OpsConfig(model=self.cfg.model)
        if self.cfg.arm == "memkernel":
            self.store = S.MemKernelStore(tokenizer, embedder, reranker, config=sc)
            self.updater, self.sleeper = O.MicroBatchUpdater(llm, oc), O.NightlyConsolidator(llm, oc)
            nsc = _N.SessionConfig()
            nsc.model, nsc.persona_prompt, nsc.caller_system = str(self.cfg.model or getattr(llm, "model", "")), self._resolve_persona_prompt(), str(self.cfg.caller_system or "")
            nsc.window_k, nsc.profile_max_user, nsc.profile_max_ai = int(self.cfg.window_k), int(self.cfg.profile_max_user), int(self.cfg.profile_max_ai)
            nsc.max_recalled_items, nsc.read_token_budget = int(self.cfg.max_recalled_items), int(self.cfg.read_token_budget or sc.read_token_budget)
            nsc.reply_max_tokens, nsc.reply_temperature = int(self.cfg.reply_max_tokens), float(self.cfg.reply_temperature)
            if self.cfg.reply_reasoning_effort is not None: nsc.reply_reasoning_effort = str(self.cfg.reply_reasoning_effort)
            nsc.full_context_max_tool_chars = int(self.cfg.full_context_max_tool_chars)
            nsc.auto_sleep_enabled, nsc.auto_sleep_min_turns = bool(self.cfg.auto_sleep_enabled), int(self.cfg.auto_sleep_min_turns)
            nsc.auto_sleep_pressure, nsc.auto_sleep_idle_seconds, nsc.session_id = float(self.cfg.auto_sleep_pressure), float(self.cfg.auto_sleep_idle_seconds), str(session_id)
            self._native_sess = _N.Session(self.store._native, O._ensure_native_llm(llm), nsc, O._to_native_ops_cfg(oc))
        elif self.cfg.arm == "lru_rag":
            assert sc.capacity_bytes is not None
            self.lru = LRURagStore(tokenizer, embedder, capacity_bytes=sc.capacity_bytes, dim=sc.dim)
        self.recent_turns: list[O.Turn] = []; self.all_turns: list[O.Turn] = []; self.turn_counter = 0

    @property
    def cur_day(self) -> int: return int(self._native_sess.cur_day) if self._native_sess is not None else self._cur_day
    @property
    def last_auto_sleep(self) -> Optional[dict[str, Any]]:
        return _sleep_dict(r) if (self._native_sess is not None and (r := self._native_sess.last_auto_sleep) is not None) else None
    @property
    def is_paused(self) -> bool: return bool(self._native_sess.is_paused) if self._native_sess is not None else False

    @classmethod
    def from_config(cls, config: MemKernelConfig, *, session_id: str = "memkernel-session", lazy_retrieval: bool = True, mock_handler=None) -> "MemKernelSession":
        llm = build_llm_client(config.llm, mock_handler=mock_handler)
        tok, emb, rr = build_retrieval_stack(config.retrieval, lazy=lazy_retrieval)
        if not config.session.model: config.session.model = config.llm.model
        return cls(llm, tok, emb, rr, session_cfg=config.session, store_cfg=config.store, ops_cfg=config.ops, session_id=session_id)

    def _resolve_persona_prompt(self) -> str:
        if self.cfg.persona_prompt_file and (p := Path(self.cfg.persona_prompt_file)).exists():
            if txt := p.read_text(encoding="utf-8").strip(): return txt
        return (self.cfg.persona_prompt or DEFAULT_PERSONA_PROMPT).strip()

    def _get_profile_sections(self):
        return self.store._native.build_profile_sections(int(self.cfg.profile_max_user), int(self.cfg.profile_max_ai)) if self.store else None

    def _format_profile_block(self, prof=None) -> str:
        prof = prof if prof is not None else self._get_profile_sections()
        return str(_N.format_profile_block(prof)) if prof is not None else ""

    def _build_system_prompt(self, prof=None) -> str:
        return str(_N.build_system_prompt(self._resolve_persona_prompt(), str(self.cfg.caller_system or ""), self._format_profile_block(prof)))

    @staticmethod
    def _format_recalled_block(hits: Sequence[dict[str, Any]], *, profile_texts: Optional[set[str]] = None) -> str:
        if not hits: return ""
        lines = [f"- [src={h['src']}, day={h['day']}{(', SUPERSEDED on day=' + str(h['superseded_day'])) if h.get('is_history') else ''}] {h['text']}"
                 for h in sorted(hits, key=lambda h: (int(h.get("day", 0)), int(h.get("created", 0)), int(h.get("item_id", 0))))
                 if not (profile_texts and not h.get("is_history") and str(h.get("text", "")) in profile_texts)]
        return "<recalled_memory>\n" + "\n".join(lines) + "\n</recalled_memory>" if lines else ""

    def _format_turn_user_content(self, user: str, tool: str = "", recalled_block: str = "") -> str:
        return str(_N.format_turn_user_content(str(user or ""), str(tool or ""), str(recalled_block or ""), int(self.cfg.full_context_max_tool_chars)))

    def _build_messages(self, user: str, *, tool: str = "", recalled_hits: Sequence[dict[str, Any]] = (), include_window: bool = True) -> list[dict[str, Any]]:
        prof = self._get_profile_sections()
        ptxts = (set(prof.user_core) | set(prof.assistant_identity)) if prof is not None else None
        msgs: list[dict[str, Any]] = [{"role": "system", "content": self._build_system_prompt(prof)}]
        hist = self.all_turns if self.cfg.arm == "full_context" else (self.recent_turns[-self.cfg.window_k:] if include_window and self.cfg.window_k > 0 else [])
        for t in hist:
            if u := self._format_turn_user_content(t.user, tool=t.tool): msgs.append({"role": "user", "content": u})
            if t.assistant: msgs.append({"role": "assistant", "content": t.assistant})
        msgs.append({"role": "user", "content": self._format_turn_user_content(user, tool=tool, recalled_block=self._format_recalled_block(recalled_hits, profile_texts=ptxts))})
        return msgs

    def drain(self) -> None:
        if self._native_sess is not None: self._native_sess.drain()
    def flush(self, *, include_window: bool = True) -> None:
        if self._native_sess is not None:
            if include_window:
                with self._lock: self.recent_turns.clear()
            self._native_sess.flush(bool(include_window))
    @property
    def write_error_count(self) -> int: return int(self._native_sess.write_error_count) if self._native_sess is not None else 0
    @property
    def last_write_error(self) -> str: return str(self._native_sess.last_write_error) if self._native_sess is not None else ""
    @property
    def turns_since_sleep(self) -> int: return int(self._native_sess.turns_since_sleep) if self._native_sess is not None else 0
    def pending_queue_size(self) -> int: return int(self._native_sess.pending_queue_size()) if self._native_sess is not None else 0

    def ingest_turn(self, user: str, *, assistant: str = "", tool: str = "", day: Optional[int] = None, sleep_on_day_change: bool = True) -> None:
        with self._lock:
            if day is not None and int(day) > self._cur_day: self._cur_day = int(day); self.recent_turns.clear()
            ref = self.turn_counter + (1 if self._native_sess is not None else 0)
            t = O.Turn(day=self._cur_day, user=user or "", assistant=assistant or "", tool=tool or "", ref=ref)
            self.turn_counter += 1
            if self._native_sess is None:
                if self.cfg.arm == "full_context": self.all_turns.append(t)
                if self.cfg.arm == "lru_rag" and self.lru is not None:
                    self.lru.add(t.user + (f"\n[A] {t.assistant}" if t.assistant else "") + (f"\n[T] {t.tool}" if t.tool else ""), day=t.day)
            if self.cfg.window_k > 0:
                self.recent_turns.append(t)
                if len(self.recent_turns) > self.cfg.window_k: self.recent_turns.pop(0)
        if self._native_sess is not None:
            self._native_sess.ingest_turn_async(str(user or ""), str(assistant or ""), str(tool or ""), None if day is None else int(day), bool(sleep_on_day_change))

    def advance_day(self, next_day: Optional[int] = None, *, consolidate: bool = False) -> Optional[dict[str, Any]]:
        if self._native_sess is not None:
            with self._lock: self.recent_turns.clear()
            r = self._native_sess.advance_day(None if next_day is None else int(next_day), bool(consolidate))
            self._cur_day = int(self._native_sess.cur_day)
            return _sleep_dict(r) if r is not None else None
        with self._lock:
            self.recent_turns.clear(); self._cur_day = (self._cur_day + 1) if next_day is None else max(self._cur_day + 1, int(next_day))
        return None

    def sleep_now(self, *, advance_day: bool = True, flush_window: bool = False) -> dict[str, Any]:
        if self._native_sess is not None:
            if flush_window:
                with self._lock: self.recent_turns.clear()
            r = self._native_sess.sleep_now(bool(advance_day), bool(flush_window))
            self._cur_day = int(self._native_sess.cur_day); return _sleep_dict(r)
        with self._lock:
            if flush_window: self.recent_turns.clear()
            if advance_day: self._cur_day += 1
            return {"day": self._cur_day, "arm": self.cfg.arm}

    def end_day(self, next_day: Optional[int] = None) -> dict[str, Any]:
        if self._native_sess is not None:
            with self._lock: self.recent_turns.clear()
            r = self._native_sess.end_day(None if next_day is None else int(next_day))
            self._cur_day = int(self._native_sess.cur_day); return _sleep_dict(r)
        with self._lock:
            self.recent_turns.clear(); self._cur_day = (self._cur_day + 1) if next_day is None else max(self._cur_day + 1, int(next_day))
            return {"day": self._cur_day, "arm": self.cfg.arm}

    def end_session(self) -> dict[str, Any]:
        if self._native_sess is not None:
            with self._lock: self.recent_turns.clear()
            r = self._native_sess.end_session(); self._cur_day = int(self._native_sess.cur_day); return _sleep_dict(r)
        return self.end_day(next_day=self._cur_day)

    def close(self) -> None:
        if self._native_sess is not None: self._native_sess.close()

    def build_subagent_brief(self, task: str, *, include_profile: bool = True, max_recalled: int = 8, token_budget: Optional[int] = None) -> SubagentBrief:
        if self.cfg.arm == "full_context":
            recs = [{"item_id": i, "day": int(t.day), "created": i, "src": "T", "text": f"[Task] {t.user}\n{t.tool}" if t.tool else str(t.user), "is_history": False}
                    for i, t in enumerate(self.all_turns, 1)]
            trace: dict[str, Any] = {"arm": "full_context", "n_history": len(recs)}
        else:
            recs, trace = self._retrieve(task, record_hits=True, max_items=max_recalled, token_budget=token_budget)
        prof = self._get_profile_sections() if include_profile else None
        ptxts = (set(prof.user_core) | set(prof.assistant_identity)) if prof is not None else None
        sys_parts = [p for p in (self.cfg.caller_system.strip(), self._format_profile_block(prof) if include_profile else "") if p]
        return SubagentBrief(task, "\n\n".join(sys_parts), self._format_recalled_block(recs, profile_texts=ptxts), recs, trace)

    def ingest_subagent_report(self, task: str, report: str, *, day: Optional[int] = None) -> dict[str, Any]:
        if self._native_sess is not None:
            r = self._native_sess.ingest_subagent_report(str(task), str(report), None if day is None else int(day))
            self._cur_day = int(self._native_sess.cur_day)
            return {"fact_ids": [int(i) for i in r.fact_ids], "chunk_ids": [int(i) for i in r.chunk_ids], "fabricated_rejected": int(r.fabricated_rejected)}
        if self.cfg.arm == "lru_rag" and self.lru is not None:
            self.lru.add(f"[Task] {task}\n{report}", day=self.cur_day); return {"fact_ids": [1], "chunk_ids": [], "fabricated_rejected": 0}
        if self.cfg.arm == "full_context":
            d = self.cur_day if day is None else int(day); self._cur_day = max(self._cur_day, d)
            self.all_turns.append(O.Turn(user=str(task), tool=str(report), day=d)); return {"fact_ids": [len(self.all_turns)], "chunk_ids": [], "fabricated_rejected": 0}
        return {"fact_ids": [], "chunk_ids": [], "fabricated_rejected": 0}

    def prefetch(self, partial_text: str, *, max_items: Optional[int] = None, token_budget: Optional[int] = None) -> None:
        if self._native_sess is not None:
            self._native_sess.prefetch(str(partial_text or ""), self.cfg.max_recalled_items if max_items is None else int(max_items),
                                       self.cfg.read_token_budget if token_budget is None else int(token_budget))
    def wait_prefetch(self) -> None:
        if self._native_sess is not None: self._native_sess.wait_prefetch()
    def pause(self) -> None:
        if self._native_sess is not None: self._native_sess.pause()
    def resume(self) -> None:
        if self._native_sess is not None: self._native_sess.resume()
    def set_gpu_priority(self, priority: int) -> bool:
        return bool(self._native_sess.set_gpu_priority(int(priority))) if self._native_sess is not None else bool(_N.set_gpu_priority(int(priority)))
    def set_cpu_affinity(self, cpus: Sequence[int], *, n_threads: int = 0) -> bool:
        return bool(self._native_sess.set_cpu_affinity([int(c) for c in cpus], int(n_threads))) if self._native_sess is not None else False

    def recall(self, query: str, *, record_hits: bool = True, max_items: Optional[int] = None, token_budget: Optional[int] = None) -> dict[str, Any]:
        recs, trace = self._retrieve(query, record_hits=record_hits, max_items=max_items, token_budget=token_budget)
        prof = self._get_profile_sections()
        ptxts = (set(prof.user_core) | set(prof.assistant_identity)) if prof is not None else None
        return {"hits": recs, "profile_block": self._format_profile_block(prof),
                "recalled_block": self._format_recalled_block(recs, profile_texts=ptxts),
                "cache_hit": bool(trace.get("cache_hit", False)), "trace": trace}

    def _retrieve(self, query: str, *, record_hits: bool = True, max_items: Optional[int] = None, token_budget: Optional[int] = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if self.cfg.arm == "memkernel" and self._native_sess is not None and self.store is not None:
            pkg = self._native_sess.recall(str(query or ""), bool(record_hits),
                                           self.cfg.max_recalled_items if max_items is None else int(max_items),
                                           self.cfg.read_token_budget if token_budget is None else int(token_budget))
            rr = pkg.read
            recs = [{"item_id": int(h.item_id), "text": h.text, "src": S.ItemSrc(int(h.src)).name, "owner": S.ItemOwner(int(h.owner)).name.lower(),
                     "tier": S.ItemTier(int(h.tier)).name.lower(), "day": int(h.day), "created": int(h.created), "n_tokens": int(h.n_tokens),
                     "rerank_score": float(h.rerank_score), "is_history": bool(h.is_history), "superseded_day": int(h.superseded_day)} for h in rr.hits]
            trace = {"query": rr.query_clean, "n_candidates": len(rr.candidates), "n_kept": len(rr.hits), "used_tokens": int(rr.used_tokens),
                     "tau_rel": float(rr.tau_rel), "use_reranker": bool(rr.use_reranker), "use_one_hop": bool(rr.use_one_hop), "cache_hit": bool(pkg.cache_hit),
                     "candidates": [{"item_id": int(h.item_id), "src": S.ItemSrc(int(h.src)).name, "tier": S.ItemTier(int(h.tier)).name.lower(),
                                     "day": int(h.day), "dense": float(h.dense_score), "sparse": float(h.sparse_score), "hop": float(h.hop_score),
                                     "coarse": float(h.coarse_score), "rerank": float(h.rerank_score), "is_history": bool(h.is_history), "text": h.text[:140]}
                                    for h in rr.candidates[:12]]}
            return recs, trace
        if self.cfg.arm == "lru_rag" and self.lru is not None:
            recs = self.lru.read(query, top_k=self.cfg.lru_top_k if max_items is None else int(max_items),
                                 token_budget=self.cfg.lru_token_budget if token_budget is None else int(token_budget), record_hits=record_hits)
            return recs, {"arm": "lru_rag", "n_kept": len(recs), "used_bytes": self.lru.used_bytes, "cache_hit": False}
        return [], {"arm": self.cfg.arm, "n_kept": 0, "cache_hit": False}

    def _call_kw(self, model, max_tokens, temperature, reasoning_effort, tag) -> dict[str, Any]:
        kw: dict[str, Any] = {"model": model or self.cfg.model, "max_tokens": int(self.cfg.reply_max_tokens if max_tokens is None else max_tokens),
                              "temperature": float(self.cfg.reply_temperature if temperature is None else temperature), "session_id": self.session_id, "tag": tag}
        if (eff := reasoning_effort if reasoning_effort is not None else self.cfg.reply_reasoning_effort) is not None: kw["reasoning_effort"] = eff
        return kw

    def _to_turn_result(self, resp, recs, trace, auto_sleep=None) -> ChatTurnResult:
        return ChatTurnResult(resp.content, self.cfg.arm, resp.model, resp.tool_calls, recs, trace, resp.prompt_tokens, resp.completion_tokens,
                              resp.cached_tokens, resp.reasoning_tokens, resp.latency_ms, resp.from_cache, resp.billing_source, resp.cost,
                              resp.allowance_usd, auto_sleep, getattr(resp, "finish_reason", "stop"))

    def chat_stream(self, user: str, *, tool: str = "", day: Optional[int] = None, model: Optional[str] = None, temperature: Optional[float] = None,
                    max_tokens: Optional[int] = None, reasoning_effort: Optional[str] = None, record_hits: bool = True, tag: str = "chat") -> Iterator[str]:
        if day is not None and int(day) > self.cur_day: self.end_day(int(day))
        recs, _ = self._retrieve(user, record_hits=record_hits)
        msgs, kw = self._build_messages(user, tool=tool, recalled_hits=recs, include_window=True), self._call_kw(model, max_tokens, temperature, reasoning_effort, tag)
        q: queue.Queue[Optional[str]] = queue.Queue(); err: list[BaseException] = []; holder: list[str] = []
        def _worker():
            try:
                if hasattr(self.llm, "chat_stream"): holder.append(self.llm.chat_stream(msgs, on_delta=q.put, **kw).content)
                else:
                    c = self.llm.chat(msgs, **kw).content; holder.append(c)
                    if c: q.put(c)
            except BaseException as exc: err.append(exc)
            finally: q.put(None)
        th = threading.Thread(target=_worker, daemon=True); th.start()
        while (chunk := q.get()) is not None: yield chunk
        th.join()
        if err: raise err[0]
        self.ingest_turn(user, assistant=(holder[0] if holder else ""), tool=tool)

    def chat(self, user: str, *, tool: str = "", day: Optional[int] = None, tools: Optional[list[dict]] = None, tool_choice: Any = None,
             model: Optional[str] = None, temperature: Optional[float] = None, max_tokens: Optional[int] = None,
             reasoning_effort: Optional[str] = None, record_hits: bool = True, tag: str = "chat", on_delta: Optional[Callable[[str], None]] = None) -> ChatTurnResult:
        if day is not None and int(day) > self.cur_day: self.end_day(int(day))
        recs, trace = self._retrieve(user, record_hits=record_hits)
        msgs, kw = self._build_messages(user, tool=tool, recalled_hits=recs, include_window=True), self._call_kw(model, max_tokens, temperature, reasoning_effort, tag)
        resp = (self.llm.chat_stream(msgs, on_delta=on_delta, **kw) if (on_delta is not None and hasattr(self.llm, "chat_stream") and tools is None)
                else self.llm.chat(msgs, tools=tools, tool_choice=tool_choice, **kw))
        self.ingest_turn(user, assistant=resp.content, tool=tool)
        return self._to_turn_result(resp, recs, trace, self.last_auto_sleep)

    def answer_probe(self, query: str, *, model: Optional[str] = None, temperature: Optional[float] = None,
                     max_tokens: Optional[int] = None, reasoning_effort: Optional[str] = None, tag: str = "probe") -> ChatTurnResult:
        recs, trace = self._retrieve(query, record_hits=False)
        resp = self.llm.chat(self._build_messages(query, recalled_hits=recs, include_window=False), **self._call_kw(model, max_tokens, temperature, reasoning_effort, tag))
        return self._to_turn_result(resp, recs, trace)

    def save(self, path: Path | str) -> None:
        if self._native_sess is not None: self._native_sess.save(str(path))
        elif self.store is not None: self.store.save(path)

    def load(self, path: Path | str) -> None:
        if self._native_sess is not None: self._native_sess.load(str(path)); self._cur_day = int(self._native_sess.cur_day)
        elif self.store is not None: self.store.load(path)

    def inspect_state(self) -> dict[str, Any]:
        base: dict[str, Any] = {"arm": self.cfg.arm, "day": self.cur_day, "turns": self.turn_counter,
                                "turns_since_sleep": self.turns_since_sleep,
                                "recent_window": len(self.recent_turns), "window_k": self.cfg.window_k, "pending_flush": self.pending_queue_size(),
                                "auto_sleep": {"enabled": self.cfg.auto_sleep_enabled, "min_turns": self.cfg.auto_sleep_min_turns, "pressure": self.cfg.auto_sleep_pressure}}
        if self.store is not None:
            base.update(usage=self.store.usage_report(), profile=self.store.build_profile_sections(self.cfg.profile_max_user, self.cfg.profile_max_ai),
                        active_items=self.store.active_items(), dirty_clusters=len(self.store.dirty_canonical_clusters()))
        elif self.lru is not None:
            base["usage"] = {"used_bytes": self.lru.used_bytes, "capacity_bytes": self.lru.capacity_bytes, "entries": len(self.lru.entries)}
        return base
