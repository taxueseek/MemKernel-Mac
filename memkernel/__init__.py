"""MemKernel: Configurable fixed-byte semantic paging memory kernel for frontier LLM agents."""
from __future__ import annotations

__version__ = "1.1.0"

from .common import audit_elegance
from .config import LLMConfig, MemKernelConfig, OpsConfig, RetrievalConfig, SessionConfig, StoreConfig
from .embed import (
    CharTokenizer,
    HashEmbedder,
    LexReranker,
    LlamaCppEmbedder,
    LlamaCppReranker,
    LlamaCppTokenizer,
    OpenAIEmbeddingClient,
    build_retrieval_stack,
)
from .llm import (
    BillingViolationError,
    LLMRequestError,
    LLMResponse,
    MockLLMBackend,
    OpenAICompatibleClient,
    OpenCodeGoClient,
    build_llm_client,
)
from .ops import MicroBatchUpdater, NightlyConsolidator, ToolChannelIngestor, Turn, check_hard_literal_provenance
from .session import ChatTurnResult, LRURagStore, MemKernelSession, SubagentBrief
from .store import (
    InvariantError,
    ItemKind,
    ItemOwner,
    ItemSrc,
    ItemStatus,
    ItemTier,
    MemKernelStore,
    ReadHit,
    SourceLockError,
    StoreLayout,
    TxBudgetError,
    WriteRejectedError,
    compute_layout,
)

__all__ = [
    "__version__", "audit_elegance",
    "MemKernelConfig", "StoreConfig", "LLMConfig", "RetrievalConfig", "OpsConfig", "SessionConfig",
    "MemKernelStore", "StoreLayout", "ReadHit", "ItemKind", "ItemSrc", "ItemOwner", "ItemTier", "ItemStatus",
    "InvariantError", "SourceLockError", "WriteRejectedError", "TxBudgetError", "compute_layout",
    "LLMResponse", "LLMRequestError", "BillingViolationError",
    "OpenAICompatibleClient", "OpenCodeGoClient", "MockLLMBackend", "build_llm_client",
    "CharTokenizer", "HashEmbedder", "LexReranker", "LlamaCppTokenizer", "LlamaCppEmbedder",
    "LlamaCppReranker", "OpenAIEmbeddingClient", "build_retrieval_stack",
    "Turn", "MicroBatchUpdater", "ToolChannelIngestor", "NightlyConsolidator", "check_hard_literal_provenance",
    "MemKernelSession", "LRURagStore", "ChatTurnResult", "SubagentBrief",
]
