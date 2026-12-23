"""Thin Python wrapper over native C++ memory operations (`cpp/src/mk_ops.cpp`)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence

from . import _native as _N
from . import store as S
from .config import OpsConfig

EXTRACT_SYS: str = _N.EXTRACT_SYS
TOOL_EXTRACT_SYS: str = _N.TOOL_EXTRACT_SYS
SLEEP_SYS: str = _N.SLEEP_SYS
STYLE_SYS: str = _N.STYLE_SYS

MICRO_BATCH_SCHEMA: dict[str, Any] = json.loads(_N.micro_batch_schema_json())
TOOL_SCHEMA: dict[str, Any] = json.loads(_N.tool_schema_json())
SLEEP_SCHEMA: dict[str, Any] = json.loads(_N.sleep_schema_json())


@dataclass
class Turn:
    day: int
    user: str
    assistant: str = ""
    tool: str = ""
    ref: int = 0


def _to_native_turn(t: Turn) -> _N.Turn:
    return _N.Turn(int(t.day), str(t.user or ""), str(t.assistant or ""), str(t.tool or ""), int(t.ref))


def _to_native_ops_cfg(cfg: OpsConfig) -> _N.OpsConfig:
    c = _N.OpsConfig()
    for k, v in asdict(cfg).items():
        setattr(c, k, "" if (k == "model" and v is None) else v)
    return c


def _ensure_native_llm(llm) -> _N.LLMClient:
    if hasattr(llm, "_native") and isinstance(llm._native, _N.LLMClient):
        return llm._native
    nc = _N.LLMConfig()
    nc.provider, nc.base_url, nc.model, nc.use_cache, nc.audit_path = "custom", "http://127.0.0.1:1/custom", str(getattr(llm, "model", "custom-llm")), False, ""

    def _bridge(payload_str: str, _key: str, tag: str) -> _N.LLMResponse:
        p = json.loads(payload_str)
        r = llm.chat(p.get("messages") or [], model=p.get("model"), max_tokens=int(p.get("max_tokens", 512)),
                     temperature=float(p.get("temperature", 0.0)), response_format=p.get("response_format"), tag=tag)
        nr = _N.LLMResponse()
        for f in ("content", "model", "finish_reason", "prompt_tokens", "completion_tokens", "reasoning_tokens",
                  "cached_tokens", "billing_source", "cost", "allowance_usd", "latency_ms", "from_cache"):
            setattr(nr, f, getattr(r, f))
        return nr

    return _N.LLMClient(nc, override_fn=_bridge)


def check_hard_literal_provenance(fact: str, source_texts: Sequence[str]) -> tuple[bool, list[str]]:
    ok, miss = _N.check_hard_literal_provenance(str(fact), [str(s) for s in source_texts])
    return bool(ok), list(miss)


class ToolChannelIngestor:
    def __init__(self, llm, cfg: Optional[OpsConfig] = None):
        self.llm, self.cfg, self._native_llm = llm, cfg or OpsConfig(), _ensure_native_llm(llm)

    def ingest(self, store: S.MemKernelStore, turn: Turn, session_id: Optional[str] = None, prior_context: Sequence[Turn] = ()) -> dict[str, Any]:
        r = _N.run_tool_ingest(self._native_llm, _to_native_ops_cfg(self.cfg), store._native, _to_native_turn(turn), str(session_id or ""), [_to_native_turn(pt) for pt in prior_context])
        return {"chunk_ids": [int(i) for i in r.chunk_ids], "fact_ids": [int(i) for i in r.fact_ids], "fabricated_rejected": int(r.fabricated_rejected)}


class MicroBatchUpdater:
    def __init__(self, llm, cfg: Optional[OpsConfig] = None):
        self.llm, self.cfg, self._native_llm = llm, cfg or OpsConfig(), _ensure_native_llm(llm)
        self.tool_ingestor = ToolChannelIngestor(llm, self.cfg)

    def process(self, store: S.MemKernelStore, turns: Sequence[Turn], session_id: Optional[str] = None, prev_turns: Sequence[Turn] = ()) -> dict[str, Any]:
        r = _N.run_micro_batch(self._native_llm, _to_native_ops_cfg(self.cfg), store._native, [_to_native_turn(t) for t in turns], str(session_id or ""), [_to_native_turn(pt) for pt in prev_turns])
        return {"per_turn_ids": [[int(x) for x in row] for row in r.per_turn_ids], "n_ops": int(r.n_ops),
                "fabricated_rejected": int(r.fabricated_rejected), "lock_blocked": int(r.lock_blocked),
                "audit_triggered": int(r.audit_triggered), "audit_ops_added": int(r.audit_ops_added), "parse_ok": bool(r.parse_ok)}


class NightlyConsolidator:
    def __init__(self, llm, cfg: Optional[OpsConfig] = None):
        self.llm, self.cfg, self._native_llm = llm, cfg or OpsConfig(), _ensure_native_llm(llm)

    def sleep(self, store: S.MemKernelStore, *, day: Optional[int] = None, recent_user_notes: Sequence[str] = (), session_id: Optional[str] = None) -> dict[str, Any]:
        r = _N.run_sleep(self._native_llm, _to_native_ops_cfg(self.cfg), store._native, None if day is None else int(day), [str(x) for x in recent_user_notes], str(session_id or ""))
        return {"day": int(r.day), "pressure_before": float(r.pressure_before), "pressure_after": float(r.pressure_after),
                "reached_low_water": bool(r.reached_low_water), "n_clusters": int(r.n_clusters), "commits": int(r.commits),
                "rollbacks": int(r.rollbacks), "ops_applied": int(r.ops_applied), "ops_rejected": int(r.ops_rejected),
                "evicted": int(r.evicted), "lineage": [(int(nid), [int(t) for t in tids]) for nid, tids in r.lineage]}
