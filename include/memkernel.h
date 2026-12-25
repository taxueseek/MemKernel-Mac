#ifndef MEMKERNEL_H
#define MEMKERNEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MK_VERSION_MAJOR 1
#define MK_VERSION_MINOR 1
#define MK_VERSION_PATCH 0
#define MK_VERSION_STRING "1.2.1"

#if defined(_WIN32)
#  if defined(MK_BUILDING_DLL)
#    define MK_API __declspec(dllexport)
#  elif defined(MK_STATIC)
#    define MK_API
#  else
#    define MK_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) && __GNUC__ >= 4
#  define MK_API __attribute__((visibility("default")))
#else
#  define MK_API
#endif

typedef enum mk_status {
    MK_OK = 0, MK_ERR_INVALID_ARG = -1, MK_ERR_INVARIANT = -2, MK_ERR_SOURCE_LOCK = -3,
    MK_ERR_WRITE_REJECTED = -4, MK_ERR_TX_BUDGET = -5, MK_ERR_IO = -6, MK_ERR_BACKEND = -7,
    MK_ERR_INTERNAL = -8, MK_ERR_BILLING = -9, MK_ERR_LLM = -10
} mk_status_t;

MK_API const char * mk_last_error(void);

typedef enum mk_item_kind   { MK_KIND_BUFFER = 0, MK_KIND_EPISODIC = 1, MK_KIND_FACT = 2, MK_KIND_STYLE_FOCUS = 3 } mk_item_kind_t;
typedef enum mk_item_src    { MK_SRC_U = 0, MK_SRC_T = 1, MK_SRC_A = 2 } mk_item_src_t;
typedef enum mk_item_owner  { MK_OWNER_USER = 0, MK_OWNER_ASSISTANT = 1, MK_OWNER_OTHER = 2, MK_OWNER_TOOL = 3 } mk_item_owner_t;
typedef enum mk_item_tier   { MK_TIER_CORE = 0, MK_TIER_DURABLE = 1, MK_TIER_EVENT = 2, MK_TIER_BUFFER = 3 } mk_item_tier_t;
typedef enum mk_item_status { MK_ITEM_FREE = 0, MK_ITEM_ACTIVE = 1 } mk_item_status_t;
typedef enum mk_gpu_priority { MK_GPU_PRIO_LOW = -1, MK_GPU_PRIO_NORMAL = 0, MK_GPU_PRIO_HIGH = 1 } mk_gpu_priority_t;

#define MK_NONE16     0xFFFFu
#define MK_IF_USED    1u
#define MK_IF_CHUNK   2u
#define MK_IF_MERGED  4u
#define MK_IF_DISTILL 8u
#define MK_IF_HISTORY 16u

typedef struct mk_store_config {
    uint64_t capacity_bytes;
    int32_t  page_tokens, dim;
    uint32_t tx_bytes;
    double   index_mult, ent_mult, edge_mult, item_mult;
    double   low_water_online, low_water_sleep, low_water_archive;
    bool     archive_superseded;
    double   history_coarse_penalty;
    int32_t  max_entities_per_item, max_name_bytes;
    double   theta_syn;
    bool     merge_entities_by_embedding;
    int32_t  tool_chunk_tokens, tool_max_chunks, style_max_tokens;
    int32_t  m_dense, k_cand, k_one_hop_reserve;
    bool     use_one_hop, use_reranker, use_tier_eviction;
    double   tau_rel;
    int32_t  read_token_budget;
    bool     verify_every_op;
} mk_store_config_t;

typedef struct mk_layout {
    uint64_t capacity_bytes;
    int32_t  page_tokens, page_bytes, dim, index_entry_bytes;
    int32_t  P, I, M, E, G;
    uint64_t name_arena_bytes, tx_bytes, page_pool_bytes, index_bytes;
    uint64_t item_bytes, ent_bytes, edge_bytes, graph_bytes, layout_bytes, slack_bytes;
} mk_layout_t;

MK_API mk_store_config_t mk_store_config_default(uint64_t capacity_bytes);
MK_API mk_status_t       mk_compute_layout(const mk_store_config_t * cfg, mk_layout_t * out_layout);

typedef int (*mk_tokenize_fn)(void * user_data, const char * text, int32_t * out_ids, size_t max_ids, size_t * out_n_ids);
typedef int (*mk_detokenize_fn)(void * user_data, const int32_t * ids, size_t n_ids, char * out_buf, size_t buf_cap, size_t * out_len);
typedef int (*mk_embed_fn)(void * user_data, const char * const * texts, size_t n_texts, bool is_query, int32_t dim, float * out_vecs);
typedef int (*mk_rerank_fn)(void * user_data, const char * query, const char * const * docs, size_t n_docs, const char * instruction, float * out_scores);

typedef struct mk_model_provider {
    void *           user_data;
    mk_tokenize_fn   tokenize;
    mk_detokenize_fn detokenize;
    mk_embed_fn      embed;
    mk_rerank_fn     rerank;
    void *           borrowed_embed_llama_model;
    void *           borrowed_rerank_llama_model;
    const char *     embed_gguf_path;
    const char *     rerank_gguf_path;
    int32_t          n_gpu_layers, rerank_chunk_size, n_threads;
    bool             flash_attn;
} mk_model_provider_t;

MK_API mk_model_provider_t mk_model_provider_default(void);

typedef struct mk_store mk_store_t;
typedef struct mk_session mk_session_t;

typedef struct mk_write_options {
    mk_item_kind_t       kind;
    mk_item_src_t        src;
    mk_item_owner_t      owner;
    mk_item_tier_t       tier;
    const char * const * entities;
    size_t               n_entities;
    uint16_t             parent_event;
    uint8_t              flags;
    bool                 index_vec;
} mk_write_options_t;

typedef struct mk_read_options {
    bool    record_hits;
    double  tau_rel;
    int32_t token_budget, max_items, use_reranker, use_one_hop;
    bool    include_history, include_src_a;
} mk_read_options_t;

typedef struct mk_read_hit {
    uint16_t        item_id;
    char *          text;
    mk_item_kind_t  kind;
    mk_item_src_t   src;
    mk_item_owner_t owner;
    mk_item_tier_t  tier;
    int32_t         day;
    uint32_t        created;
    int32_t         n_tokens;
    double          dense_score, sparse_score, hop_score, coarse_score, rerank_score;
    char **         entities;
    size_t          n_entities;
    bool            is_history;
    int32_t         superseded_day;
} mk_read_hit_t;

typedef struct mk_read_result {
    mk_read_hit_t * hits;
    size_t          n_hits;
    uint16_t *      selected_iids;
    size_t          n_selected;
    int32_t         used_tokens;
    char *          profile_block;
    char *          recalled_block;
    bool            cache_hit;
} mk_read_result_t;

typedef struct mk_llm_config {
    const char * provider, * base_url, * model, * api_key, * api_key_env;
    const char * reasoning_effort, * json_schema_mode, * user_agent;
    const char * cache_dir, * audit_path, * default_session_id, * usage_url;
    double       timeout_s;
    int32_t      max_retries;
    double       min_interval_s;
    bool         use_cache, enforce_go_billing;
} mk_llm_config_t;

typedef struct mk_ops_config {
    int32_t      evict_chunk, k_ctx;
    bool         include_core_in_ctx;
    int32_t      extract_max_tokens;
    bool         tool_extract_enabled;
    int32_t      tool_extract_max_tokens;
    bool         tool_fallback_raw, sleep_enabled;
    int32_t      sleep_max_clusters, sleep_max_tokens;
    bool         update_style_focus, provenance_check, provenance_fallback_episodic;
    const char * model;
} mk_ops_config_t;

typedef struct mk_session_config {
    const char * model, * persona_prompt, * caller_system, * session_id;
    int32_t      window_k, profile_max_user, profile_max_ai, max_recalled_items;
    int32_t      read_token_budget, reply_max_tokens;
    double       reply_temperature;
    int32_t      full_context_max_tool_chars;
    bool         auto_sleep_enabled;
    int32_t      auto_sleep_min_turns;
    double       auto_sleep_pressure, auto_sleep_idle_seconds;
    const char * reply_reasoning_effort;
} mk_session_config_t;

typedef struct mk_recent_turn {
    int32_t day;
    char *  user;
    char *  assistant;
    char *  tool;
} mk_recent_turn_t;

MK_API mk_write_options_t  mk_write_options_default(void);
MK_API mk_read_options_t   mk_read_options_default(void);
MK_API mk_llm_config_t     mk_llm_config_default(void);
MK_API mk_ops_config_t     mk_ops_config_default(void);
MK_API mk_session_config_t mk_session_config_default(void);

MK_API mk_status_t mk_store_create(const mk_store_config_t * cfg, const mk_model_provider_t * provider, mk_store_t ** out_store);
MK_API mk_status_t mk_store_from_file(const char * npz_path, const mk_model_provider_t * provider, const mk_store_config_t * overrides, mk_store_t ** out_store);
MK_API void        mk_store_destroy(mk_store_t * store);
MK_API mk_status_t mk_store_save(const mk_store_t * store, const char * npz_path);
MK_API mk_status_t mk_store_load(mk_store_t * store, const char * npz_path);
MK_API mk_status_t mk_store_get_layout(const mk_store_t * store, mk_layout_t * out_layout);
MK_API mk_status_t mk_store_verify_invariants(const mk_store_t * store);
MK_API double      mk_store_pressure(const mk_store_t * store);
MK_API mk_status_t mk_store_snapshot_hash(const mk_store_t * store, char out_hex[65]);
MK_API mk_status_t mk_store_usage_json(const mk_store_t * store, char ** out_json);
MK_API mk_status_t mk_store_advance_day(mk_store_t * store, int32_t day);
MK_API mk_status_t mk_store_write_item(mk_store_t * store, const char * text, const mk_write_options_t * opts, uint16_t * out_item_id);
MK_API mk_status_t mk_store_supersede_items(mk_store_t * store, const uint16_t * target_ids, size_t n_targets, const char * new_text, const mk_write_options_t * opts, bool is_merge, uint16_t * out_item_id);
MK_API mk_status_t mk_store_delete_item(mk_store_t * store, uint16_t item_id, bool * out_deleted);
MK_API mk_status_t mk_store_write_style_focus(mk_store_t * store, const char * text, uint16_t * out_item_id);
MK_API mk_status_t mk_store_read_item_text(const mk_store_t * store, uint16_t item_id, char ** out_text);
MK_API mk_status_t mk_store_read(mk_store_t * store, const char * query, const mk_read_options_t * opts, int32_t profile_max_user, int32_t profile_max_ai, mk_read_result_t * out_result);
MK_API void        mk_read_result_free(mk_read_result_t * result);
MK_API mk_status_t mk_store_format_profile(const mk_store_t * store, int32_t max_user_items, int32_t max_ai_items, char ** out_profile_block);
MK_API void        mk_string_free(char * s);

MK_API mk_status_t mk_session_create(const mk_store_config_t * store_cfg, const mk_model_provider_t * provider, const mk_llm_config_t * llm_cfg, const mk_ops_config_t * ops_cfg, const mk_session_config_t * session_cfg, mk_session_t ** out_session);
MK_API void        mk_session_destroy(mk_session_t * session);
MK_API mk_status_t mk_session_recall(mk_session_t * session, const char * query, bool record_hits, int32_t max_items, int32_t token_budget, mk_read_result_t * out_result);
MK_API mk_status_t mk_session_ingest_turn(mk_session_t * session, const char * user_text, const char * assistant_text, const char * tool_text, int32_t day, bool sleep_on_day_change);
MK_API mk_status_t mk_session_prefetch(mk_session_t * session, const char * partial_text, int32_t max_items, int32_t token_budget);
MK_API mk_status_t mk_session_wait_prefetch(mk_session_t * session);
MK_API mk_status_t mk_session_pause(mk_session_t * session);
MK_API mk_status_t mk_session_resume(mk_session_t * session);
MK_API bool        mk_session_is_paused(const mk_session_t * session);
MK_API mk_status_t mk_session_set_gpu_priority(mk_session_t * session, mk_gpu_priority_t priority);
MK_API mk_status_t mk_session_set_cpu_affinity(mk_session_t * session, const int32_t * cpus, size_t n_cpus, int32_t n_threads);
MK_API mk_status_t mk_session_drain(mk_session_t * session);
MK_API size_t      mk_session_pending_queue(const mk_session_t * session);
MK_API double      mk_session_pressure(const mk_session_t * session);
MK_API mk_status_t mk_session_verify_invariants(const mk_session_t * session);
MK_API mk_status_t mk_session_get_recent_turns(const mk_session_t * session, mk_recent_turn_t ** out_turns, size_t * out_n_turns);
MK_API void        mk_recent_turns_free(mk_recent_turn_t * turns, size_t n_turns);
MK_API mk_status_t mk_session_flush(mk_session_t * session, bool include_window);
MK_API uint64_t    mk_session_write_error_count(const mk_session_t * session);
MK_API mk_status_t mk_session_last_write_error(const mk_session_t * session, char ** out_msg);
MK_API mk_status_t mk_session_advance_day(mk_session_t * session, int32_t next_day, bool consolidate);
MK_API mk_status_t mk_session_sleep_now(mk_session_t * session, bool advance_day_after, bool flush_window);
MK_API mk_status_t mk_session_end_day(mk_session_t * session, int32_t next_day);
MK_API mk_status_t mk_session_end_session(mk_session_t * session);
MK_API mk_status_t mk_session_save(mk_session_t * session, const char * npz_path);
MK_API mk_status_t mk_session_load(mk_session_t * session, const char * npz_path);
MK_API mk_status_t mk_session_snapshot_hash(mk_session_t * session, char out_hex[65]);

#ifdef __cplusplus
}
#endif

#endif /* MEMKERNEL_H */
