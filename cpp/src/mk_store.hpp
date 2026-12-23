#pragma once

#include "mk_llama.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mk {

// ================================================================ Physical byte constants
constexpr uint32_t kMinCapacityBytes  = 32 * 1024;
constexpr uint32_t kTokenBytes        = 3;
constexpr uint32_t kPageHeaderBytes   = 4;
constexpr uint32_t kDefaultPageTokens = 16;
constexpr uint32_t kIndexMetaBytes    = 8;
constexpr uint32_t kItemEntryBytes    = 28;
constexpr uint32_t kEntEntryBytes     = 14;
constexpr uint32_t kNameBytesPerEnt   = 15;
constexpr uint32_t kEdgeEntryBytes    = 4;
constexpr uint32_t kRefTxBytes        = 2816;
constexpr uint32_t kRefAvail          = 32768 - kRefTxBytes;
constexpr uint32_t kBaseE             = 112;
constexpr uint32_t kBaseG             = 384;
constexpr uint32_t kBaseI             = 72;
constexpr uint32_t kBaseM             = 112;

constexpr uint16_t kNone16            = 0xFFFFu;
constexpr uint32_t kMaxTokenId        = (1u << 24) - 1u;
constexpr uint32_t kDayShift          = 20;
constexpr uint32_t kTickMask          = (1u << kDayShift) - 1u;
constexpr uint32_t kMaxDay            = (1u << (32 - kDayShift)) - 1u;

constexpr uint8_t kPfUsed             = 1;
constexpr uint8_t kIfUsed             = 1;
constexpr uint8_t kIfChunk            = 2;
constexpr uint8_t kIfMerged           = 4;
constexpr uint8_t kIfDistilled        = 8;
constexpr uint8_t kIfHistory          = 16;
constexpr uint8_t kEfUsed             = 1;
constexpr uint8_t kEfDirty            = 2;
constexpr uint8_t kEfEvent            = 4;
constexpr uint8_t kEfLiteral          = 8;

// ================================================================ Binary record layouts (matches NumPy dtypes byte-for-byte)
#pragma pack(push, 1)
struct ItemRec {
    uint16_t item_id;
    uint16_t head_page;
    uint16_t n_tokens;
    uint8_t  n_pages;
    uint8_t  n_index;
    uint8_t  kind;
    uint8_t  meta;
    uint8_t  status;
    uint8_t  flags;
    uint32_t created;
    uint32_t last_hit;
    uint16_t useful_hits;
    uint16_t src_count;
    uint8_t  lit_count;
    uint8_t  merge_gen;
    uint16_t parent_event;
};
static_assert(sizeof(ItemRec) == kItemEntryBytes, "ItemRec must be 28 bytes");

struct EntRec {
    uint16_t ent_id;
    uint16_t canonical_id;
    uint32_t name_off;
    uint8_t  name_len;
    uint8_t  flags;
    uint16_t degree;
    uint16_t last_day;
};
static_assert(sizeof(EntRec) == kEntEntryBytes, "EntRec must be 14 bytes");

struct EdgeRec {
    uint16_t ent_id;
    uint16_t item_id;
};
static_assert(sizeof(EdgeRec) == kEdgeEntryBytes, "EdgeRec must be 4 bytes");

struct IndexMetaRec {
    uint16_t item_id;
    uint16_t seg_off;
    uint16_t seg_len;
    uint16_t scale_f16;
};
static_assert(sizeof(IndexMetaRec) == kIndexMetaBytes, "IndexMetaRec must be 8 bytes");
#pragma pack(pop)

// ================================================================ Enums & bit-packing
enum class ItemKind : uint8_t { BUFFER = 0, EPISODIC = 1, FACT = 2, STYLE_FOCUS = 3 };
enum class ItemSrc : uint8_t { U = 0, T = 1, A = 2 };
enum class ItemOwner : uint8_t { USER = 0, ASSISTANT = 1, OTHER = 2, TOOL = 3 };
enum class ItemTier : uint8_t { CORE = 0, DURABLE = 1, EVENT = 2, BUFFER = 3 };
enum class ItemStatus : uint8_t { FREE = 0, ACTIVE = 1 };

inline uint8_t pack_meta(ItemSrc src, ItemOwner owner, ItemTier tier) {
    return static_cast<uint8_t>(
        (static_cast<uint8_t>(src) & 0x3u) |
        ((static_cast<uint8_t>(owner) & 0x3u) << 2) |
        ((static_cast<uint8_t>(tier) & 0x3u) << 4)
    );
}

inline ItemSrc meta_src(uint8_t meta) { return static_cast<ItemSrc>(meta & 0x3u); }
inline ItemOwner meta_owner(uint8_t meta) { return static_cast<ItemOwner>((meta >> 2) & 0x3u); }
inline ItemTier meta_tier(uint8_t meta) { return static_cast<ItemTier>((meta >> 4) & 0x3u); }

inline int src_rank(ItemSrc s) {
    switch (s) {
        case ItemSrc::U: return 3;
        case ItemSrc::T: return 2;
        case ItemSrc::A: return 1;
    }
    return 1;
}

inline bool can_override(ItemSrc new_src, ItemSrc old_src) {
    return src_rank(new_src) >= src_rank(old_src);
}

inline uint32_t pack_ts(int32_t day, uint32_t tick) {
    uint32_t d = static_cast<uint32_t>(std::max<int32_t>(0, std::min<int32_t>(static_cast<int32_t>(kMaxDay), day)));
    return (d << kDayShift) | (tick & kTickMask);
}

inline int32_t ts_day(uint32_t ts) { return static_cast<int32_t>(ts >> kDayShift); }
inline uint32_t ts_tick(uint32_t ts) { return ts & kTickMask; }

const char * kind_name(ItemKind k);
const char * src_name(ItemSrc s);
const char * owner_name_lower(ItemOwner o);
const char * tier_name_lower(ItemTier t);

// ================================================================ Exceptions
class StoreError : public std::runtime_error { using std::runtime_error::runtime_error; };
class InvariantError : public StoreError { using StoreError::StoreError; };
class SourceLockError : public StoreError { using StoreError::StoreError; };
class WriteRejectedError : public StoreError { using StoreError::StoreError; };
class TxBudgetError : public StoreError { using StoreError::StoreError; };

// ================================================================ Config & Layout
uint64_t default_tx_bytes(uint64_t capacity_bytes);

struct StoreConfig {
    uint64_t capacity_bytes = 128 * 1024;
    int32_t  page_tokens = 16;
    int32_t  dim = kEmbedDefaultDim;
    uint64_t tx_bytes = 0;  // 0 -> default_tx_bytes(capacity_bytes)
    double   index_mult = 1.42;
    double   ent_mult = 0.95;
    double   edge_mult = 0.48;
    double   item_mult = 0.95;
    double   low_water_online = 0.93;
    double   low_water_sleep = 0.90;
    double   low_water_archive = 0.75;
    bool     archive_superseded = true;
    double   history_coarse_penalty = 0.15;
    int32_t  max_entities_per_item = 3;
    int32_t  max_name_bytes = 28;
    double   theta_syn = 0.84;
    bool     merge_entities_by_embedding = true;
    int32_t  tool_chunk_tokens = 120;
    int32_t  tool_max_chunks = 6;
    int32_t  style_max_tokens = 60;
    int32_t  m_dense = 24;
    int32_t  k_cand = 24;
    int32_t  k_one_hop_reserve = 6;
    bool     use_one_hop = true;
    bool     use_reranker = true;
    bool     use_tier_eviction = true;
    double   tau_rel = 0.05;
    double   tau_gate = 0.10;
    int32_t  read_token_budget = 512;
    // Unified Ring-0 v0.5 mathematical retrieval & rate-distortion knobs
    double   logdet_tau = 0.10;
    double   logdet_gamma = 6.0;
    double   logdet_beta = 1.0;
    double   lex_weight = 0.25;
    double   ent_weight = 0.15;
    double   bridge_alpha = 0.20;
    double   facloc_lam_e = 0.30;
    double   facloc_lam_t = 0.15;
    double   evict_alpha = 2.0;
    double   evict_beta = 0.50;
    bool     verify_every_op = true;
};

struct StoreLayout {
    uint64_t capacity_bytes = 0;
    int32_t  page_tokens = 0;
    int32_t  page_bytes = 0;
    int32_t  dim = 0;
    int32_t  index_entry_bytes = 0;
    int32_t  P = 0;
    int32_t  I = 0;
    int32_t  M = 0;
    int32_t  E = 0;
    int32_t  G = 0;
    uint64_t name_arena_bytes = 0;
    uint64_t tx_bytes = 0;
    uint64_t page_pool_bytes = 0;
    uint64_t index_bytes = 0;
    uint64_t item_bytes = 0;
    uint64_t ent_bytes = 0;
    uint64_t edge_bytes = 0;
    uint64_t graph_bytes = 0;
    uint64_t layout_bytes = 0;
    uint64_t slack_bytes = 0;
};

StoreLayout compute_layout(const StoreConfig & cfg);

// ================================================================ Model Provider Abstraction
struct ModelProvider {
    using TokenizeFn   = std::function<std::vector<int32_t>(const std::string &)>;
    using DetokenizeFn = std::function<std::string(const std::vector<int32_t> &)>;
    // Returns flat row-major float32 [texts.size() * dim] (if dim <= 0, full_dim).
    using EmbedFn      = std::function<std::vector<float>(const std::vector<std::string> &, bool /*is_query*/, int32_t /*dim*/)>;
    using RerankFn     = std::function<std::vector<float>(const std::string &, const std::vector<std::string> &, const std::string &)>;

    TokenizeFn   tokenize_cb;
    DetokenizeFn detokenize_cb;
    EmbedFn      embed_cb;
    RerankFn     rerank_cb;

    // Optional native C++ llama.cpp engines (either owned via shared_ptr or non-owning raw pointer).
    std::shared_ptr<LlamaEmbedder> owned_embedder;
    std::shared_ptr<LlamaReranker> owned_reranker;
    LlamaEmbedder * raw_embedder = nullptr;
    LlamaReranker * raw_reranker = nullptr;

    int32_t entity_embed_dim = kEmbedFullDim;
    LlamaReranker::PauseCheckFn pause_check;
    std::shared_ptr<GpuPauseGate> pause_gate;

    LlamaEmbedder * embedder() const { return raw_embedder ? raw_embedder : owned_embedder.get(); }
    LlamaReranker * reranker() const { return raw_reranker ? raw_reranker : owned_reranker.get(); }
    bool has_reranker() const { return static_cast<bool>(rerank_cb) || reranker() != nullptr; }

    std::vector<int32_t> tokenize(const std::string & text) const;
    std::string detokenize(const std::vector<int32_t> & ids) const;
    std::vector<float> embed_docs(const std::vector<std::string> & texts, int32_t dim, const std::function<bool()> & abort_check = nullptr) const;
    std::vector<float> embed_query(const std::string & text, int32_t dim, const std::function<bool()> & abort_check = nullptr) const;
    std::vector<float> embed_names(const std::vector<std::string> & names) const;
    std::vector<float> rerank(const std::string & query, const std::vector<std::string> & docs, const std::string & instruction, const std::function<bool()> & abort_check = nullptr) const;
};

// ================================================================ Read, Profile & Prompt types
struct ReadOptions {
    bool record_hits = true;
    std::optional<double> tau_rel;
    std::optional<int32_t> token_budget;
    std::optional<int32_t> max_items;
    std::optional<bool> use_reranker;
    std::optional<bool> use_one_hop;
    bool include_history = true;
    bool include_src_a = true;
};

struct ReadHit {
    uint16_t item_id = kNone16;
    std::string text;
    ItemKind kind = ItemKind::FACT;
    ItemSrc src = ItemSrc::U;
    ItemOwner owner = ItemOwner::USER;
    ItemTier tier = ItemTier::DURABLE;
    int32_t day = 1;
    uint32_t created = 0;
    int32_t n_tokens = 0;
    double dense_score = 0.0;
    double sparse_score = 0.0;
    double hop_score = 0.0;
    double coarse_score = 0.0;
    double rerank_score = 0.0;
    double rerank_raw = 0.0;
    std::vector<std::string> entities;
    bool is_history = false;
    int32_t superseded_day = 0;
};

struct ReadResult {
    std::string query_clean;
    std::vector<uint16_t> selected_iids;
    std::vector<ReadHit> candidates;  // all selected candidates in post-rerank order
    std::vector<ReadHit> hits;        // kept hits after gate & token budget
    int32_t used_tokens = 0;
    double tau_rel = 0.05;
    bool use_reranker = false;
    bool use_one_hop = true;
};

struct ProfileSections {
    std::vector<std::string> user_core;
    std::vector<std::string> assistant_identity;
    std::string style_focus;
};

struct ActiveItemInfo {
    uint16_t item_id = 0;
    std::string text;
    ItemKind kind = ItemKind::FACT;
    ItemSrc src = ItemSrc::U;
    ItemOwner owner = ItemOwner::USER;
    ItemTier tier = ItemTier::DURABLE;
    int32_t day = 1;
    uint32_t created = 0;
    int32_t n_tokens = 0;
    uint16_t useful_hits = 0;
    std::vector<std::string> entities;
    bool is_history = false;
    int32_t superseded_day = 0;
};

struct StoreSnapshot {
    std::vector<uint8_t> pages;
    std::vector<int8_t> idx_vecs;
    std::vector<IndexMetaRec> idx_meta;
    std::vector<ItemRec> items;
    std::vector<EntRec> ents;
    std::vector<uint8_t> name_arena;
    std::vector<EdgeRec> edges;
    uint32_t name_used = 0;
    int32_t cur_day = 1;
    uint32_t tick = 0;
    uint16_t style_item_id = kNone16;
};

struct ChatMessage {
    std::string role;
    std::string content;
};

// Prompt formatting constants & helpers (exact parity with memkernel/session.py)
extern const char * const kDefaultPersonaPrompt;
extern const char * const kKernelProtocolSys;

std::string format_profile_block(const ProfileSections & prof);
std::string format_recalled_block(
    const std::vector<ReadHit> & hits,
    const ProfileSections * dedup_profile = nullptr
);
std::string format_turn_user_content(
    const std::string & user,
    const std::string & tool = "",
    const std::string & recalled_block = "",
    size_t max_tool_chars = 1800
);
std::string build_system_prompt(
    const std::string & persona_prompt,
    const std::string & caller_system,
    const std::string & profile_block
);
std::vector<ChatMessage> build_probe_messages(
    const std::string & query,
    const std::vector<ReadHit> & hits,
    const ProfileSections & profile,
    const std::string & persona_prompt = kDefaultPersonaPrompt,
    const std::string & caller_system = ""
);

// ================================================================ Store (5-zone fixed-byte semantic paging engine)
class Store {
public:
    Store(const StoreConfig & cfg, ModelProvider provider);

    static std::unique_ptr<Store> from_file(
        const std::string & npz_path,
        ModelProvider provider,
        std::optional<StoreConfig> overrides = std::nullopt
    );

    const StoreConfig & config() const { return cfg_; }
    const StoreLayout & layout() const { return layout_; }
    ModelProvider & provider() { return provider_; }
    const ModelProvider & provider() const { return provider_; }

    // Byte accounting & integrity
    uint64_t buffer_bytes() const;
    void verify_invariants() const;
    std::string snapshot_hash() const;
    StoreSnapshot snapshot_bytes() const;
    void restore_bytes(const StoreSnapshot & snap);

    // Atomic transactions (supports nested calls on owning thread via tx_owner_)
    void begin_tx(uint64_t staged_bytes = 0);
    void tx_charge(uint64_t n_bytes);
    void commit_tx();
    void rollback_tx();

    // Watermarks & inspection
    double pressure() const;
    std::string usage_json() const;
    std::map<std::string, int64_t> counters() const;
    int32_t cur_day() const;
    uint32_t tick() const;
    uint16_t style_item_id() const;

    // Direct read-only raw buffer accessors (for thin Python/numpy view & inspection)
    const std::vector<uint8_t> & raw_pages() const { return pages_; }
    const std::vector<int8_t> & raw_idx_vecs() const { return idx_vecs_; }
    const std::vector<IndexMetaRec> & raw_idx_meta() const { return idx_meta_; }
    const std::vector<ItemRec> & raw_items() const { return items_; }
    const std::vector<EntRec> & raw_ents() const { return ents_; }
    const std::vector<uint8_t> & raw_name_arena() const { return name_arena_; }
    const std::vector<EdgeRec> & raw_edges() const { return edges_; }

    // Entity & item accessors
    std::string read_item_text(uint16_t item_id) const;
    std::string get_entity_name(uint16_t ent_id) const;
    std::vector<std::string> item_entities(uint16_t item_id) const;
    std::vector<uint16_t> item_canonical_ids(uint16_t item_id) const;
    bool is_history_item(uint16_t item_id) const;
    std::vector<ActiveItemInfo> active_items(bool include_history = true) const;
    std::vector<std::pair<uint16_t, std::vector<uint16_t>>> dirty_canonical_clusters() const;

    // Eviction & maintenance
    void clear_dirty_flags();
    int32_t compact_name_arena();
    int32_t gc_orphan_entities();
    int32_t evict_to_low_water(std::optional<double> target_water = std::nullopt);
    double shadow_price() const;
    std::tuple<int32_t, double, uint32_t> eviction_key(uint16_t iid) const;
    std::optional<uint16_t> evict_one(const std::unordered_set<uint16_t> & protect = {}, bool allow_core = true);

    // Writes
    void advance_day(std::optional<int32_t> day = std::nullopt);
    std::optional<uint16_t> find_or_create_entity(const std::string & raw_name, bool is_event = false);
    uint16_t write_item(
        const std::string & text,
        ItemKind kind = ItemKind::FACT,
        ItemSrc src = ItemSrc::U,
        ItemOwner owner = ItemOwner::USER,
        ItemTier tier = ItemTier::DURABLE,
        const std::vector<std::string> & entities = {},
        uint16_t parent_event = kNone16,
        uint8_t flags = 0,
        bool index_vec = true,
        const std::unordered_set<uint16_t> & protect = {}
    );
    uint16_t supersede_items(
        const std::vector<uint16_t> & target_ids,
        const std::string & new_text,
        ItemSrc src = ItemSrc::U,
        ItemOwner owner = ItemOwner::USER,
        ItemTier tier = ItemTier::DURABLE,
        const std::vector<std::string> & entities = {},
        ItemKind kind = ItemKind::FACT,
        bool is_merge = false
    );
    bool delete_item(uint16_t item_id);
    uint16_t write_style_focus(const std::string & text);
    std::vector<uint16_t> write_tool_output(
        const std::string & tool_text,
        const std::string & event_label = "",
        const std::vector<std::string> & entities = {}
    );

    // Read path & profile
    ReadResult read(const std::string & query, const ReadOptions & opts = {}, const std::function<bool()> & abort_check = nullptr);
    void touch_hits(const std::vector<uint16_t> & item_ids);
    ProfileSections build_profile_sections(int32_t max_user_items = 12, int32_t max_ai_items = 6) const;

    // Real-time coordination hooks (Stage 4)
    uint64_t mutation_seq() const { return mutation_seq_.load(std::memory_order_acquire); }
    void set_pause_gate(std::shared_ptr<GpuPauseGate> gate);
    bool set_cpu_affinity(const std::vector<int32_t> & cpus, int32_t n_threads = 0);

    // Persistence (.npz)
    void save(const std::string & npz_path) const;
    void load(const std::string & npz_path);

private:
    struct UsedCounts {
        int32_t pages = 0;
        int32_t index = 0;
        int32_t items = 0;
        int32_t ents = 0;
        int32_t edges = 0;
        uint32_t name_bytes = 0;
    };

    // Reentrant-for-tx-owner lock guards
    class ReadGuard {
    public:
        explicit ReadGuard(const Store & s);
    private:
        std::shared_lock<std::shared_mutex> lk_;
    };
    class WriteGuard {
    public:
        explicit WriteGuard(Store & s);
    private:
        std::unique_lock<std::shared_mutex> lk_;
    };

    bool is_tx_owner_unlocked() const {
        return in_tx_ && tx_owner_ == std::this_thread::get_id();
    }

    // Internal unlocked methods (caller must hold appropriate lock)
    void verify_invariants_unlocked() const;
    void check_inv_unlocked() const;
    UsedCounts used_counts_unlocked() const;
    double pressure_unlocked() const;
    StoreSnapshot snapshot_bytes_unlocked() const;
    void restore_bytes_unlocked(const StoreSnapshot & snap);

    std::vector<int32_t> read_page_tokens_unlocked(uint16_t head_page) const;
    std::string read_item_text_unlocked(uint16_t item_id) const;
    std::pair<uint16_t, uint8_t> alloc_pages_unlocked(const std::vector<int32_t> & tok_ids);
    void free_item_pages_unlocked(uint16_t head_page);

    std::string get_entity_name_unlocked(uint16_t ent_id) const;
    int32_t compact_name_arena_unlocked();
    int32_t gc_orphan_entities_unlocked();
    std::optional<uint16_t> find_or_create_entity_unlocked(const std::string & raw_name, bool is_event);
    bool add_edge_unlocked(uint16_t ent_id, uint16_t item_id);
    std::vector<std::string> item_entities_unlocked(uint16_t item_id) const;
    std::unordered_set<uint16_t> item_canonical_ids_unlocked(uint16_t item_id) const;
    bool is_history_item_unlocked(uint16_t item_id) const;

    bool delete_item_unlocked(uint16_t item_id);
    std::vector<double> compute_leverage_scores_unlocked() const;
    double shadow_price_unlocked() const;
    std::tuple<int32_t, double, uint32_t> eviction_key_unlocked(uint16_t iid, const std::vector<double> * leverage = nullptr) const;
    std::optional<uint16_t> evict_one_unlocked(const std::unordered_set<uint16_t> & protect, bool allow_core);
    void ensure_space_unlocked(
        int32_t need_pages, int32_t need_items, int32_t need_index,
        int32_t need_ents, int32_t need_edges, uint32_t need_name_bytes,
        const std::unordered_set<uint16_t> & protect
    );

    uint32_t next_ts_unlocked();
    void attach_index_vector_unlocked(uint16_t item_id, const std::string & text, const std::vector<float> * precomputed_vec = nullptr);
    uint16_t write_item_unlocked(
        const std::string & text,
        ItemKind kind, ItemSrc src, ItemOwner owner, ItemTier tier,
        const std::vector<std::string> & entities,
        uint16_t parent_event, uint8_t flags, bool index_vec,
        const std::unordered_set<uint16_t> & protect,
        const std::vector<float> * precomputed_vec = nullptr
    );

    StoreConfig cfg_;
    StoreLayout layout_;
    ModelProvider provider_;

    // Five fixed-size contiguous buffers (total bytes == layout_.layout_bytes - layout_.tx_bytes)
    std::vector<uint8_t> pages_;
    std::vector<int8_t> idx_vecs_;
    std::vector<IndexMetaRec> idx_meta_;
    std::vector<ItemRec> items_;
    std::vector<EntRec> ents_;
    std::vector<uint8_t> name_arena_;
    std::vector<EdgeRec> edges_;

    uint32_t name_used_ = 0;
    int32_t cur_day_ = 1;
    uint32_t tick_ = 0;
    uint16_t style_item_id_ = kNone16;

    // Concurrency & transaction state
    mutable std::shared_mutex rw_mu_;
    std::unique_lock<std::shared_mutex> tx_lock_;
    bool in_tx_ = false;
    std::thread::id tx_owner_{};
    uint64_t tx_staged_bytes_ = 0;
    std::vector<StoreSnapshot> tx_stack_;

    // Ephemeral entity embedding cache & lexical BM25 caches (not counted against physical byte budget)
    std::unordered_map<uint16_t, std::vector<float>> ent_emb_cache_;
    std::unordered_map<uint16_t, std::string> item_text_cache_;
    std::unordered_map<uint16_t, std::vector<std::string>> item_lex_cache_;
    void rebuild_lex_cache_unlocked();

    mutable std::mutex cnt_mu_;
    std::map<std::string, int64_t> counters_;
    std::atomic<uint64_t> mutation_seq_{0};
};

}  // namespace mk
