"""Thin Python binding wrapper around the native C++ MemKernel 5-zone semantic paging store (`libmemkernel`)."""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from . import _native as _N
from . import common as C
from .config import StoreConfig

TOKEN_BYTES, PAGE_HEADER_BYTES, DEFAULT_PAGE_TOKENS = 3, 4, 16
PAGE_BYTES = PAGE_HEADER_BYTES + DEFAULT_PAGE_TOKENS * TOKEN_BYTES
DEFAULT_DIM, INDEX_META_BYTES = C.EMBED_DIM, 8
INDEX_ENTRY_BYTES = DEFAULT_DIM + INDEX_META_BYTES
ITEM_ENTRY_BYTES, ENT_ENTRY_BYTES, NAME_BYTES_PER_ENT, EDGE_ENTRY_BYTES = 28, 14, 15, 4
NONE16, MAX_TOKEN_ID, DAY_SHIFT = 0xFFFF, (1 << 24) - 1, 20
TICK_MASK, MAX_DAY = (1 << DAY_SHIFT) - 1, (1 << (32 - DAY_SHIFT)) - 1
PF_USED = 1
IF_USED, IF_CHUNK, IF_MERGED, IF_DISTILLED, IF_HISTORY = 1, 2, 4, 8, 16
EF_USED, EF_DIRTY, EF_EVENT, EF_LITERAL = 1, 2, 4, 8

ITEM_DTYPE = np.dtype([
    ("item_id", "<u2"), ("head_page", "<u2"), ("n_tokens", "<u2"), ("n_pages", "u1"), ("n_index", "u1"),
    ("kind", "u1"), ("meta", "u1"), ("status", "u1"), ("flags", "u1"), ("created", "<u4"), ("last_hit", "<u4"),
    ("useful_hits", "<u2"), ("src_count", "<u2"), ("lit_count", "u1"), ("merge_gen", "u1"), ("parent_event", "<u2"),
])
ENT_DTYPE = np.dtype([("ent_id", "<u2"), ("canonical_id", "<u2"), ("name_off", "<u4"), ("name_len", "u1"), ("flags", "u1"), ("degree", "<u2"), ("last_day", "<u2")])
EDGE_DTYPE = np.dtype([("ent_id", "<u2"), ("item_id", "<u2")])
INDEX_META_DTYPE = np.dtype([("item_id", "<u2"), ("seg_off", "<u2"), ("seg_len", "<u2"), ("scale", "<f2")])

StoreError, InvariantError, SourceLockError, WriteRejectedError, TxBudgetError = (
    _N.StoreError, _N.InvariantError, _N.SourceLockError, _N.WriteRejectedError, _N.TxBudgetError
)


class ItemKind(IntEnum): BUFFER = 0; EPISODIC = 1; FACT = 2; STYLE_FOCUS = 3
class ItemSrc(IntEnum): U = 0; T = 1; A = 2
class ItemOwner(IntEnum): USER = 0; ASSISTANT = 1; OTHER = 2; TOOL = 3
class ItemTier(IntEnum): CORE = 0; DURABLE = 1; EVENT = 2; BUFFER = 3
class ItemStatus(IntEnum): FREE = 0; ACTIVE = 1


def pack_meta(src: ItemSrc, owner: ItemOwner, tier: ItemTier) -> int:
    return (int(src) & 0x3) | ((int(owner) & 0x3) << 2) | ((int(tier) & 0x3) << 4)


def unpack_meta(meta: int) -> tuple[ItemSrc, ItemOwner, ItemTier]:
    return ItemSrc(meta & 0x3), ItemOwner((meta >> 2) & 0x3), ItemTier((meta >> 4) & 0x3)


def as_src(v) -> ItemSrc: return v if isinstance(v, ItemSrc) else (ItemSrc[v.strip().upper()] if isinstance(v, str) else ItemSrc(int(v)))
def as_owner(v) -> ItemOwner:
    if isinstance(v, ItemOwner): return v
    if isinstance(v, str): return ItemOwner[k] if (k := v.strip().upper()) in ItemOwner.__members__ else ItemOwner.OTHER
    return ItemOwner(int(v))
def as_tier(v) -> ItemTier:
    if isinstance(v, ItemTier): return v
    if isinstance(v, str): return ItemTier[k] if (k := v.strip().upper()) in ItemTier.__members__ else ItemTier.EVENT
    return ItemTier(int(v))


@dataclass(frozen=True)
class StoreLayout:
    capacity_bytes: int; page_tokens: int; page_bytes: int; dim: int; index_entry_bytes: int
    P: int; I: int; M: int; E: int; G: int
    name_arena_bytes: int; tx_bytes: int; page_pool_bytes: int; index_bytes: int
    item_bytes: int; ent_bytes: int; edge_bytes: int; graph_bytes: int; layout_bytes: int; slack_bytes: int
    def as_dict(self) -> dict: return asdict(self)


def _to_native_config(cfg: StoreConfig) -> _N.StoreConfig:
    c = _N.StoreConfig()
    for k, v in asdict(cfg).items():
        if k == "capacity_kb": continue
        setattr(c, k, 0 if (k == "tx_bytes" and v is None) else v)
    return c


def _from_native_layout(L: _N.StoreLayout) -> StoreLayout:
    return StoreLayout(**{f: int(getattr(L, f)) for f in StoreLayout.__dataclass_fields__})


def compute_layout(capacity_bytes: int = 128 * 1024, page_tokens: int = DEFAULT_PAGE_TOKENS, dim: int = DEFAULT_DIM,
                   tx_bytes: Optional[int] = None, ent_mult: float = 0.95, edge_mult: float = 0.48,
                   index_mult: float = 1.42, item_mult: float = 0.95) -> StoreLayout:
    c = _N.StoreConfig()
    c.capacity_bytes, c.page_tokens, c.dim, c.tx_bytes = int(capacity_bytes), int(page_tokens), int(dim), 0 if tx_bytes is None else int(tx_bytes)
    c.ent_mult, c.edge_mult, c.index_mult, c.item_mult = float(ent_mult), float(edge_mult), float(index_mult), float(item_mult)
    return _from_native_layout(_N.compute_layout(c))


@dataclass
class ReadHit:
    item_id: int; text: str; kind: ItemKind; src: ItemSrc; owner: ItemOwner; tier: ItemTier
    day: int; n_tokens: int; dense_score: float; sparse_score: float; hop_score: float
    coarse_score: float; rerank_score: float; entities: list[str] = field(default_factory=list)
    is_history: bool = False; superseded_day: int = 0


def _from_native_hit(h: _N.ReadHit) -> ReadHit:
    return ReadHit(int(h.item_id), str(h.text), ItemKind(int(h.kind)), ItemSrc(int(h.src)), ItemOwner(int(h.owner)),
                   ItemTier(int(h.tier)), int(h.day), int(h.n_tokens), float(h.dense_score), float(h.sparse_score),
                   float(h.hop_score), float(h.coarse_score), float(h.rerank_score), list(h.entities),
                   bool(h.is_history), int(h.superseded_day))


class MemKernelStore:
    """Thin Python wrapper over native C++ `mk::Store` (`libmemkernel`)."""

    def __init__(self, tokenizer, embedder, reranker=None, config: Optional[StoreConfig] = None):
        self.tok, self.emb, self.rr, self.cfg = tokenizer, embedder, reranker, config or StoreConfig()
        assert self.cfg.capacity_bytes is not None
        # Zero-overhead direct C++ pointer path whenever LlamaCpp native engines are present
        native_emb = getattr(embedder, "_native", None) if not getattr(embedder, "use_cache", True) else None
        native_rr = getattr(reranker, "_native", None) if (reranker is not None and not getattr(reranker, "use_cache", True)) else None
        self._native = _N.Store(
            _to_native_config(self.cfg),
            tok=None if (native_emb is not None and getattr(tokenizer, "_embedder", None) is embedder) else tokenizer,
            emb=embedder, rr=reranker, native_emb=native_emb, native_rr=native_rr,
        )
        self.layout = _from_native_layout(self._native.layout)

    @property
    def pages(self) -> np.ndarray: return np.frombuffer(self._native.raw_pages_bytes(), dtype=np.uint8).reshape((self.layout.P, self.layout.page_bytes))
    @property
    def idx_vecs(self) -> np.ndarray: return np.frombuffer(self._native.raw_idx_vecs_bytes(), dtype=np.int8).reshape((self.layout.I, self.layout.dim))
    @property
    def idx_meta(self) -> np.ndarray: return np.frombuffer(self._native.raw_idx_meta_bytes(), dtype=INDEX_META_DTYPE)
    @property
    def items(self) -> np.ndarray: return np.frombuffer(self._native.raw_items_bytes(), dtype=ITEM_DTYPE)
    @property
    def ents(self) -> np.ndarray: return np.frombuffer(self._native.raw_ents_bytes(), dtype=ENT_DTYPE)
    @property
    def name_arena(self) -> np.ndarray: return np.frombuffer(self._native.raw_name_arena_bytes(), dtype=np.uint8)
    @property
    def edges(self) -> np.ndarray: return np.frombuffer(self._native.raw_edges_bytes(), dtype=EDGE_DTYPE)
    @property
    def cur_day(self) -> int: return int(self._native.cur_day)
    @property
    def tick(self) -> int: return int(self._native.tick)
    @property
    def style_item_id(self) -> int: return int(self._native.style_item_id)
    @property
    def mutation_seq(self) -> int: return int(self._native.mutation_seq)
    @property
    def stats_counters(self) -> dict[str, int]: return dict(self._native.counters())

    def buffer_bytes(self) -> int: return int(self._native.buffer_bytes())
    def snapshot_bytes(self): return self._native.snapshot_bytes()
    def restore_bytes(self, snap) -> None: self._native.restore_bytes(snap)
    def snapshot_hash(self) -> str: return str(self._native.snapshot_hash())
    def verify_invariants(self) -> None: self._native.verify_invariants()

    @contextmanager
    def transaction(self, staged_bytes: int = 0):
        self._native.begin_tx(int(staged_bytes))
        try:
            yield self
            self._native.commit_tx()
        except Exception:
            self._native.rollback_tx(); raise

    def tx_charge(self, n_bytes: int) -> None: self._native.tx_charge(int(n_bytes))
    def pressure(self) -> float: return float(self._native.pressure())
    def usage_report(self) -> dict[str, Any]: return json.loads(self._native.usage_json())
    def read_item_text(self, item_id: int) -> str: return str(self._native.read_item_text(int(item_id)))
    def get_entity_name(self, ent_id: int) -> str: return str(self._native.get_entity_name(int(ent_id)))
    def item_entities(self, item_id: int) -> list[str]: return list(self._native.item_entities(int(item_id)))
    def item_canonical_ids(self, item_id: int) -> set[int]: return {int(x) for x in self._native.item_canonical_ids(int(item_id))}
    def is_history_item(self, item_id: int) -> bool: return bool(self._native.is_history_item(int(item_id)))
    def active_count(self, *, include_history: bool = True) -> int: return int(self._native.active_count(include_history=bool(include_history)))

    def active_items(self, *, include_history: bool = True) -> list[dict[str, Any]]:
        return [{"item_id": int(it.item_id), "text": str(it.text), "kind": ItemKind(int(it.kind)).name,
                 "src": ItemSrc(int(it.src)).name, "owner": ItemOwner(int(it.owner)).name.lower(),
                 "tier": ItemTier(int(it.tier)).name.lower(), "day": int(it.day), "n_tokens": int(it.n_tokens),
                 "useful_hits": int(it.useful_hits), "entities": list(it.entities),
                 "is_history": bool(it.is_history), "superseded_day": int(it.superseded_day)}
                for it in self._native.active_items(include_history=bool(include_history))]

    def dirty_canonical_clusters(self) -> dict[int, list[int]]:
        return {int(c): [int(i) for i in ids] for c, ids in self._native.dirty_canonical_clusters()}

    def clear_dirty_flags(self) -> None: self._native.clear_dirty_flags()
    def compact_name_arena(self) -> int: return int(self._native.compact_name_arena())
    def gc_orphan_entities(self) -> int: return int(self._native.gc_orphan_entities())
    def shadow_price(self) -> float: return float(self._native.shadow_price())
    def _eviction_key(self, iid: int) -> tuple[int, float, int]:
        b, r, cr = self._native.eviction_key(int(iid)); return (int(b), float(r), int(cr))
    def _evict_one(self, *, protect: set[int] = frozenset(), allow_core: bool = True) -> Optional[int]:
        g = self._native.evict_one({int(x) for x in protect}, bool(allow_core)); return None if g is None else int(g)
    def evict_to_low_water(self, target_water: Optional[float] = None) -> int:
        return int(self._native.evict_to_low_water(None if target_water is None else float(target_water)))
    def _find_or_create_entity(self, raw_name: str, *, is_event: bool = False) -> Optional[int]:
        g = self._native.find_or_create_entity(str(raw_name), bool(is_event)); return None if g is None else int(g)
    def advance_day(self, day: Optional[int] = None) -> None: self._native.advance_day(None if day is None else int(day))

    def write_item(self, text: str, *, kind: ItemKind = ItemKind.FACT, src: ItemSrc | str = ItemSrc.U,
                   owner: ItemOwner | str = ItemOwner.USER, tier: ItemTier | str = ItemTier.DURABLE,
                   entities: Sequence[str] = (), parent_event: int = NONE16, flags: int = 0,
                   index_vec: bool = True, protect: set[int] = frozenset()) -> int:
        return int(self._native.write_item(str(text), kind=int(ItemKind(kind)), src=int(as_src(src)),
                   owner=int(as_owner(owner)), tier=int(as_tier(tier)), entities=[str(e) for e in entities],
                   parent_event=int(parent_event), flags=int(flags), index_vec=bool(index_vec),
                   protect={int(x) for x in protect}))

    def supersede_items(self, target_ids: Sequence[int], new_text: str, *, src: ItemSrc | str = ItemSrc.U,
                        owner: ItemOwner | str = ItemOwner.USER, tier: ItemTier | str = ItemTier.DURABLE,
                        entities: Sequence[str] = (), kind: ItemKind = ItemKind.FACT, is_merge: bool = False) -> int:
        return int(self._native.supersede_items([int(i) for i in target_ids], str(new_text), src=int(as_src(src)),
                   owner=int(as_owner(owner)), tier=int(as_tier(tier)), entities=[str(e) for e in entities],
                   kind=int(ItemKind(kind)), is_merge=bool(is_merge)))

    def delete_item(self, item_id: int) -> bool: return bool(self._native.delete_item(int(item_id)))
    def write_style_focus(self, text: str) -> int: return int(self._native.write_style_focus(str(text)))
    def write_tool_output(self, tool_text: str, *, event_label: str = "", entities: Sequence[str] = ()) -> list[int]:
        return [int(i) for i in self._native.write_tool_output(str(tool_text), str(event_label), [str(e) for e in entities])]

    def read(self, query: str, *, record_hits: bool = True, tau_rel: Optional[float] = None,
             token_budget: Optional[int] = None, max_items: Optional[int] = None, use_reranker: Optional[bool] = None,
             use_one_hop: Optional[bool] = None, include_history: bool = True, include_src_a: bool = True,
             return_trace: bool = False) -> list[ReadHit] | tuple[list[ReadHit], dict[str, Any]]:
        ro = _N.ReadOptions(); ro.record_hits, ro.include_history, ro.include_src_a = bool(record_hits), bool(include_history), bool(include_src_a)
        if tau_rel is not None: ro.tau_rel = float(tau_rel)
        if token_budget is not None: ro.token_budget = int(token_budget)
        if max_items is not None: ro.max_items = int(max_items)
        if use_reranker is not None: ro.use_reranker = bool(use_reranker)
        if use_one_hop is not None: ro.use_one_hop = bool(use_one_hop)
        res = self._native.read(str(query), ro)
        kept = [_from_native_hit(h) for h in res.hits]
        if not return_trace:
            return kept
        return kept, {
            "query": str(res.query_clean), "n_candidates": len(res.selected_iids), "n_kept": len(kept),
            "used_tokens": int(res.used_tokens), "tau_rel": float(res.tau_rel),
            "use_reranker": bool(res.use_reranker), "use_one_hop": bool(res.use_one_hop),
            "candidates": [{"item_id": int(h.item_id), "rerank": float(h.rerank_score), "coarse": float(h.coarse_score),
                            "dense": float(h.dense_score), "sparse": float(h.sparse_score), "hop": float(h.hop_score),
                            "src": ItemSrc(int(h.src)).name, "owner": ItemOwner(int(h.owner)).name.lower(),
                            "tier": ItemTier(int(h.tier)).name.lower(), "is_history": bool(h.is_history),
                            "superseded_day": int(h.superseded_day), "text": str(h.text)[:120]} for h in res.candidates],
        }

    def build_profile_sections(self, max_user_items: int = 12, max_ai_items: int = 6) -> dict[str, Any]:
        p = self._native.build_profile_sections(int(max_user_items), int(max_ai_items))
        return {"user_core": list(p.user_core), "assistant_identity": list(p.assistant_identity), "style_focus": str(p.style_focus)}

    def save(self, path: Path | str) -> None: self._native.save(str(path))
    def load(self, path: Path | str) -> None: self._native.load(str(path))

    @classmethod
    def from_file(cls, path: Path | str, tokenizer, embedder, reranker=None, **overrides) -> "MemKernelStore":
        meta = json.loads(bytes(np.load(path)["meta_json"]).decode("utf-8"))
        cfg = StoreConfig(capacity_bytes=int(meta["capacity_bytes"]), tx_bytes=int(meta["tx_bytes"]),
                          index_mult=float(meta.get("index_mult", 1.42)), ent_mult=float(meta.get("ent_mult", 0.95)),
                          edge_mult=float(meta.get("edge_mult", 0.48)), item_mult=float(meta.get("item_mult", 0.95)), **overrides)
        store = cls(tokenizer, embedder, reranker, config=cfg); store.load(path)
        return store
