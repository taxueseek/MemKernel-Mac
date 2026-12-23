"""Unified configuration system for MemKernel (configurable byte budget, pluggable LLMs, persona, prompt & sleep knobs)."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from . import common as C


def default_tx_bytes(capacity_bytes: int) -> int:
    """Compute a safe transaction workspace budget scaled to physical capacity."""
    if capacity_bytes <= 65536:
        return 2816
    # Scale gently up to 32 KB workspace for multi-MB stores while keeping overhead tiny
    return min(32768, max(2816, (capacity_bytes // 32) & ~63))


def recommended_k_cand(capacity_kb: int) -> int:
    """Recommended coarse candidate pool size before the 0-decode reranker gate."""
    if capacity_kb <= 48:
        return 16
    if capacity_kb < 128:
        return 24
    return 32


DEFAULT_PERSONA_PROMPT = (
    "You are a helpful, direct, natural assistant for both everyday conversation and software engineering."
)


@dataclass
class StoreConfig:
    """Configurable fixed-byte 5-zone semantic paging store configuration."""

    capacity_kb: int = 128
    capacity_bytes: Optional[int] = None
    page_tokens: int = 16
    dim: int = C.EMBED_DIM
    tx_bytes: Optional[int] = None
    # Tuned zone balance multipliers (locked from empirical 32 KB studies)
    index_mult: float = 1.42
    ent_mult: float = 0.95
    edge_mult: float = 0.48
    item_mult: float = 0.95
    # Watermarks & capacity guards
    low_water_online: float = 0.93
    low_water_sleep: float = 0.90
    low_water_archive: float = 0.75
    archive_superseded: bool = True
    history_coarse_penalty: float = 0.15
    max_entities_per_item: int = 3
    max_name_bytes: int = 28
    theta_syn: float = 0.84
    merge_entities_by_embedding: bool = True
    tool_chunk_tokens: int = 120
    tool_max_chunks: int = 6
    style_max_tokens: int = 60
    # Retrieval & recognition gate knobs
    m_dense: int = 24
    k_cand: int = 24
    k_one_hop_reserve: int = 6
    use_one_hop: bool = True
    use_reranker: bool = True
    use_tier_eviction: bool = True
    tau_rel: float = 0.05
    tau_gate: float = 0.10
    read_token_budget: int = 512
    # Unified Ring-0 v0.5 mathematical retrieval & rate-distortion knobs
    logdet_tau: float = 0.10
    logdet_gamma: float = 6.0
    logdet_beta: float = 1.0
    lex_weight: float = 0.25
    ent_weight: float = 0.15
    bridge_alpha: float = 0.20
    facloc_lam_e: float = 0.30
    facloc_lam_t: float = 0.15
    evict_alpha: float = 2.0
    evict_beta: float = 0.50
    # Integrity verification
    verify_every_op: bool = True

    def __post_init__(self) -> None:
        if self.capacity_bytes is None:
            self.capacity_bytes = int(self.capacity_kb) * 1024
        else:
            self.capacity_bytes = int(self.capacity_bytes)
            self.capacity_kb = self.capacity_bytes // 1024
        if self.capacity_bytes < C.MIN_CAPACITY_BYTES:
            raise ValueError(
                f"capacity_bytes={self.capacity_bytes} below minimum supported budget "
                f"{C.MIN_CAPACITY_BYTES} (32 KB)"
            )
        if self.tx_bytes is None:
            self.tx_bytes = default_tx_bytes(self.capacity_bytes)
        if self.k_cand < 1:
            raise ValueError(f"k_cand={self.k_cand} must be >= 1")
        if self.k_one_hop_reserve < 0 or (self.k_cand > 1 and self.k_one_hop_reserve >= self.k_cand):
            raise ValueError(
                f"k_one_hop_reserve={self.k_one_hop_reserve} must be in [0, k_cand-1] "
                f"(k_cand={self.k_cand}); scale k_one_hop_reserve with k_cand so 1-hop cannot crowd out dense recall."
            )


@dataclass
class LLMConfig:
    """Pluggable LLM backend configuration (OpenAI-compatible cloud or local servers, OpenCode Go, Mock)."""

    provider: str = "openai_compatible"  # openai_compatible | opencode_go | deepseek | openai | llama_cpp | vllm | mock
    base_url: str = "https://api.openai.com/v1"
    model: str = "deepseek-chat"
    fast_model: Optional[str] = None
    api_key: Optional[str] = None
    api_key_env: str = "OPENAI_API_KEY"
    # Optional provider parameters
    reasoning_effort: Optional[str] = None  # e.g. "none" for reasoning models supporting effort=none
    json_schema_mode: str = "strict"        # strict | json_object | prompt
    extra_headers: dict[str, str] = field(default_factory=dict)
    user_agent: str = "memkernel/1.0"
    timeout_s: float = 90.0
    max_retries: int = 4
    min_interval_s: float = 0.02
    use_cache: bool = True
    cache_dir: str = ".memkernel_cache/llm"
    audit_path: Optional[str] = ".memkernel_cache/llm_audit.jsonl"
    default_session_id: str = "memkernel-default"
    # OpenCode Go optional circuit breaker
    enforce_go_billing: bool = False
    usage_url: Optional[str] = None


@dataclass
class RetrievalConfig:
    """Pluggable embedding, reranker, and tokenizer configuration."""

    backend: str = "llama_cpp"  # llama_cpp | openai_api | cpu_hash
    embed_model: str = C.DEFAULT_EMBED_MODEL
    rerank_model: str = C.DEFAULT_RERANK_MODEL
    device: Optional[str] = None  # None/"cuda" -> GPU offload, "cpu" -> CPU AVX2 (n_gpu_layers=0)
    n_gpu_layers: int = 999
    rerank_chunk_size: int = 8
    n_threads: int = 0
    flash_attn: bool = True
    embed_dim: int = C.EMBED_DIM
    use_cache: bool = True
    cache_dir: str = ".memkernel_cache/retrieval"
    # For backend == "openai_api" (no local GPU required)
    embed_api_base_url: Optional[str] = None
    embed_api_key: Optional[str] = None
    embed_api_key_env: str = "OPENAI_API_KEY"
    embed_api_model: str = "text-embedding-3-small"
    rerank_enabled: bool = True


@dataclass
class OpsConfig:
    """Memory extraction, isolated [T] tool ingestion, and sleep consolidation knobs."""

    evict_chunk: int = 6
    k_ctx: int = 28
    include_core_in_ctx: bool = True
    extract_max_tokens: int = 1024
    tool_extract_enabled: bool = True
    tool_extract_max_tokens: int = 512
    tool_fallback_raw: bool = True
    sleep_enabled: bool = True
    sleep_max_clusters: int = 12
    sleep_max_tokens: int = 768
    update_style_focus: bool = True
    provenance_check: bool = True
    provenance_fallback_episodic: bool = True
    residual_audit_enabled: bool = True
    residual_cov_threshold: float = 0.65
    residual_uncovered_ratio: float = 0.55
    model: Optional[str] = None  # Optional override model for background memory ops


@dataclass
class SessionConfig:
    """Persona, prompt budget, sliding window, auto-sleep, and multi-arm comparison knobs."""

    arm: str = "memkernel"  # memkernel | nomem | lru_rag | full_context
    model: Optional[str] = None
    persona_prompt: str = DEFAULT_PERSONA_PROMPT
    persona_prompt_file: Optional[str] = None
    caller_system: str = ""
    # Prompt-size controlling parameters
    window_k: int = 4
    profile_max_user: int = 12
    profile_max_ai: int = 6
    max_recalled_items: int = 12
    read_token_budget: Optional[int] = 512
    reply_max_tokens: int = 512
    reply_temperature: float = 0.0
    # Optional per-reply reasoning_effort override (None = inherit llm.reasoning_effort; background write/sleep untouched).
    # When enabled (e.g. "low"/"medium"), raise reply_max_tokens (e.g. 2048) to avoid thinking tokens causing finish_reason="length".
    reply_reasoning_effort: Optional[str] = None
    full_context_max_tool_chars: int = 1800
    # Automatic background/inline sleep consolidation triggers
    auto_sleep_enabled: bool = True
    auto_sleep_min_turns: int = 40
    auto_sleep_pressure: float = 0.85
    auto_sleep_idle_seconds: float = 0.0
    auto_sleep_async: bool = False
    # Baseline arm parameters (for lru_rag comparison)
    lru_top_k: int = 8
    lru_token_budget: int = 512


@dataclass
class MemKernelConfig:
    """Top-level MemKernel configuration container."""

    store: StoreConfig = field(default_factory=StoreConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    ops: OpsConfig = field(default_factory=OpsConfig)
    session: SessionConfig = field(default_factory=SessionConfig)

    def __post_init__(self) -> None:
        if self.session.max_recalled_items > self.store.k_cand:
            raise ValueError(
                f"session.max_recalled_items={self.session.max_recalled_items} exceeds "
                f"store.k_cand={self.store.k_cand}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_file(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as e:
                raise RuntimeError("PyYAML is required to write YAML configs (`pip install pyyaml`).") from e
            p.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")
        else:
            C.write_json(p, self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemKernelConfig":
        data = dict(data or {})
        store_d = dict(data.get("store") or {})
        # Allow top-level shorthand capacity_kb
        if "capacity_kb" in data and "capacity_kb" not in store_d and "capacity_bytes" not in store_d:
            store_d["capacity_kb"] = data["capacity_kb"]
        return cls(
            store=StoreConfig(**store_d),
            llm=LLMConfig(**dict(data.get("llm") or {})),
            retrieval=RetrievalConfig(**dict(data.get("retrieval") or {})),
            ops=OpsConfig(**dict(data.get("ops") or {})),
            session=SessionConfig(**dict(data.get("session") or {})),
        )

    @classmethod
    def from_file(cls, path: Path | str) -> "MemKernelConfig":
        p = Path(path)
        raw = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as e:
                raise RuntimeError("PyYAML is required to read YAML configs (`pip install pyyaml`).") from e
            data = yaml.safe_load(raw) or {}
        else:
            data = json.loads(raw)
        return cls.from_dict(data)

    @classmethod
    def from_preset(cls, capacity_kb: int = 128, *, provider: str = "openai_compatible") -> "MemKernelConfig":
        """Create a balanced preset for any physical memory capacity (>= 32 KB)."""
        k_cand = recommended_k_cand(capacity_kb)
        store = StoreConfig(
            capacity_kb=capacity_kb,
            m_dense=k_cand,
            k_cand=k_cand,
            k_one_hop_reserve=4 if capacity_kb <= 48 else (6 if capacity_kb < 128 else 8),
            read_token_budget=320 if capacity_kb <= 48 else (512 if capacity_kb < 128 else 640),
        )
        llm = LLMConfig(provider=provider)
        if provider == "opencode_go":
            llm.base_url = "https://opencode.ai/inference/go/openai/v1"
            llm.usage_url = "https://opencode.ai/inference/go/v1/usage"
            llm.model = "deepseek-v4.1-flash"
            llm.fast_model = "deepseek-v4.1-flash-fast"
            llm.api_key_env = "OPENCODE_API_KEY"
            llm.reasoning_effort = "none"
            llm.enforce_go_billing = True
        elif provider == "deepseek":
            llm.base_url = "https://api.deepseek.com/v1"
            llm.model = "deepseek-chat"
            llm.api_key_env = "DEEPSEEK_API_KEY"
        elif provider == "llama_cpp":
            llm.base_url = "http://127.0.0.1:8080/v1"
            llm.model = "local-model"
            llm.api_key = "EMPTY"
            llm.json_schema_mode = "strict"
        elif provider == "vllm":
            llm.base_url = "http://127.0.0.1:8000/v1"
            llm.model = "Qwen/Qwen2.5-32B-Instruct"
            llm.api_key = "EMPTY"
        elif provider == "mock":
            llm.model = "mock-llm"

        ops = OpsConfig(
            evict_chunk=4,
            k_ctx=24 if capacity_kb <= 48 else (28 if capacity_kb <= 256 else 32),
            extract_max_tokens=1024 if capacity_kb <= 48 else 2048,
            sleep_max_clusters=12 if capacity_kb <= 256 else 20,
        )
        session = SessionConfig(
            model=llm.model,
            max_recalled_items=8 if capacity_kb <= 48 else (12 if capacity_kb < 128 else 14),
            read_token_budget=320 if capacity_kb <= 48 else (512 if capacity_kb < 128 else 640),
            auto_sleep_min_turns=24 if capacity_kb <= 48 else 40,
            auto_sleep_pressure=0.85,
        )
        retrieval = RetrievalConfig(backend="cpu_hash" if provider == "mock" else "llama_cpp")
        return cls(store=store, llm=llm, retrieval=retrieval, ops=ops, session=session)

    def apply_override_dict(self, data: dict[str, Any]) -> "MemKernelConfig":
        """Sparse-merge an override dict onto this config without dropping untouched defaults."""
        if not data:
            return self
        base = self.to_dict()
        ov = dict(data)
        if "capacity_kb" in ov:
            ov.setdefault("store", {})
            if isinstance(ov["store"], dict) and "capacity_kb" not in ov["store"] and "capacity_bytes" not in ov["store"]:
                ov["store"] = {**ov["store"], "capacity_kb": ov["capacity_kb"]}
        for section in ("store", "llm", "retrieval", "ops", "session"):
            sec_ov = ov.get(section)
            if isinstance(sec_ov, dict) and sec_ov:
                merged = {**base.get(section, {}), **sec_ov}
                if section == "store":
                    if "capacity_kb" in sec_ov and "capacity_bytes" not in sec_ov:
                        merged["capacity_bytes"] = None
                    if ("capacity_kb" in sec_ov or "capacity_bytes" in sec_ov) and "tx_bytes" not in sec_ov:
                        merged["tx_bytes"] = None
                base[section] = merged
        rebuilt = MemKernelConfig.from_dict(base)
        self.store = rebuilt.store
        self.llm = rebuilt.llm
        self.retrieval = rebuilt.retrieval
        self.ops = rebuilt.ops
        self.session = rebuilt.session
        return self

    def apply_user_overrides(self) -> "MemKernelConfig":
        """Apply optional sparse per-user overrides from ~/.config/memkernel/config.{json,yaml}."""
        if os.environ.get("MEMKERNEL_NO_USER_CONFIG", "").strip().lower() in ("1", "true", "yes"):
            return self
        cfg_dir = C.user_config_dir()
        for name in ("config.json", "config.yaml", "config.yml"):
            p = cfg_dir / name
            if not p.is_file():
                continue
            raw = p.read_text(encoding="utf-8")
            if p.suffix.lower() in (".yaml", ".yml"):
                try:
                    import yaml
                except ImportError as e:
                    raise RuntimeError("PyYAML is required to read YAML configs (`pip install pyyaml`).") from e
                data = yaml.safe_load(raw) or {}
            else:
                data = json.loads(raw) or {}
            if isinstance(data, dict):
                self.apply_override_dict(data)
            break
        return self

    @classmethod
    def load_default(
        cls,
        config_path: Optional[Path | str] = None,
        *,
        capacity_kb: Optional[int] = None,
        provider: Optional[str] = None,
    ) -> "MemKernelConfig":
        """Resolve CLI/WebUI config: explicit path -> MEMKERNEL_CONFIG -> macOS Metal preset -> generic preset,
        then layer optional per-user sparse overrides (~/.config/memkernel/config.json)."""
        if config_path:
            return cls.from_file(config_path)
        C.load_dotenv()
        env_cfg = os.environ.get("MEMKERNEL_CONFIG", "").strip()
        if env_cfg and provider is None and capacity_kb is None:
            p = Path(env_cfg).expanduser()
            if not p.is_file():
                repo_rel = Path(__file__).resolve().parent.parent / env_cfg
                if repo_rel.is_file():
                    p = repo_rel
            return cls.from_file(p).apply_user_overrides()
        if sys.platform == "darwin" and provider is None and capacity_kb is None:
            mac_preset = Path(__file__).resolve().parent.parent / "configs" / "mac_metal_128kb.json"
            if mac_preset.is_file():
                return cls.from_file(mac_preset).apply_user_overrides()
        cfg = cls.from_preset(capacity_kb or 128, provider=provider or "openai_compatible")
        if provider != "mock":
            cfg.apply_user_overrides()
        return cfg

    def apply_env_overrides(self) -> "MemKernelConfig":
        """Apply optional MEMKERNEL_* environment variable overrides."""
        C.load_dotenv()
        if os.environ.get("MEMKERNEL_CAPACITY_KB"):
            kb = int(os.environ["MEMKERNEL_CAPACITY_KB"])
            self.store = StoreConfig(
                **{**asdict(self.store), "capacity_kb": kb, "capacity_bytes": None, "tx_bytes": None}
            )
        if os.environ.get("MEMKERNEL_BASE_URL"):
            self.llm.base_url = os.environ["MEMKERNEL_BASE_URL"].strip()
        if os.environ.get("MEMKERNEL_MODEL"):
            m = os.environ["MEMKERNEL_MODEL"].strip()
            self.llm.model = m
            self.session.model = m
        if os.environ.get("MEMKERNEL_PROVIDER"):
            self.llm.provider = os.environ["MEMKERNEL_PROVIDER"].strip()
        if os.environ.get("MEMKERNEL_WINDOW_K"):
            self.session.window_k = max(0, int(os.environ["MEMKERNEL_WINDOW_K"]))
        if os.environ.get("MEMKERNEL_RETRIEVAL_BACKEND"):
            self.retrieval.backend = os.environ["MEMKERNEL_RETRIEVAL_BACKEND"].strip()
        return self
