#include "memkernel.h"
#include "mk_llm.hpp"
#include "mk_ops.hpp"
#include "mk_session.hpp"
#include "mk_store.hpp"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct mk_store { std::shared_ptr<mk::Store> impl; };
struct mk_session { std::unique_ptr<mk::Session> impl; };

namespace {

thread_local std::string g_last_error;
inline void set_error(const std::string & m) { g_last_error = m; }
inline void clear_error() { g_last_error.clear(); }

char * dup_cstr(const std::string & s) {
    char * p = static_cast<char *>(std::malloc(s.size() + 1));
    if (p) { std::memcpy(p, s.data(), s.size()); p[s.size()] = '\0'; }
    return p;
}

mk_status_t translate_exception(const std::exception & e) {
    set_error(e.what());
    if (dynamic_cast<const mk::BillingViolationError *>(&e)) return MK_ERR_BILLING;
    if (dynamic_cast<const mk::LLMRequestError *>(&e)) return MK_ERR_LLM;
    if (dynamic_cast<const mk::InvariantError *>(&e)) return MK_ERR_INVARIANT;
    if (dynamic_cast<const mk::SourceLockError *>(&e)) return MK_ERR_SOURCE_LOCK;
    if (dynamic_cast<const mk::WriteRejectedError *>(&e)) return MK_ERR_WRITE_REJECTED;
    if (dynamic_cast<const mk::TxBudgetError *>(&e)) return MK_ERR_TX_BUDGET;
    if (dynamic_cast<const std::invalid_argument *>(&e)) return MK_ERR_INVALID_ARG;
    return MK_ERR_INTERNAL;
}

#define MK_TRY(...) try { clear_error(); __VA_ARGS__; return MK_OK; } \
    catch (const std::exception & e) { return translate_exception(e); } \
    catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
#define MK_CHECK(COND, MSG) do { if (!(COND)) { set_error(MSG); return MK_ERR_INVALID_ARG; } } while (0)
#define COPY_CFG(DST, SRC) do { \
    DST.capacity_bytes = SRC.capacity_bytes; DST.page_tokens = SRC.page_tokens; DST.dim = SRC.dim; \
    DST.index_mult = SRC.index_mult; DST.ent_mult = SRC.ent_mult; DST.edge_mult = SRC.edge_mult; DST.item_mult = SRC.item_mult; \
    DST.low_water_online = SRC.low_water_online; DST.low_water_sleep = SRC.low_water_sleep; DST.low_water_archive = SRC.low_water_archive; \
    DST.archive_superseded = SRC.archive_superseded; DST.history_coarse_penalty = SRC.history_coarse_penalty; \
    DST.max_entities_per_item = SRC.max_entities_per_item; DST.max_name_bytes = SRC.max_name_bytes; \
    DST.theta_syn = SRC.theta_syn; DST.merge_entities_by_embedding = SRC.merge_entities_by_embedding; \
    DST.tool_chunk_tokens = SRC.tool_chunk_tokens; DST.tool_max_chunks = SRC.tool_max_chunks; DST.style_max_tokens = SRC.style_max_tokens; \
    DST.m_dense = SRC.m_dense; DST.k_cand = SRC.k_cand; DST.k_one_hop_reserve = SRC.k_one_hop_reserve; \
    DST.use_one_hop = SRC.use_one_hop; DST.use_reranker = SRC.use_reranker; DST.use_tier_eviction = SRC.use_tier_eviction; \
    DST.tau_rel = SRC.tau_rel; DST.read_token_budget = SRC.read_token_budget; DST.verify_every_op = SRC.verify_every_op; \
} while (0)

mk::StoreConfig from_c_config(const mk_store_config_t * c) {
    mk::StoreConfig o;
    if (c) { COPY_CFG(o, (*c)); o.tx_bytes = c->tx_bytes; }
    return o;
}

mk_layout_t to_c_layout(const mk::StoreLayout & L) {
    return {L.capacity_bytes, L.page_tokens, L.page_bytes, L.dim, L.index_entry_bytes, L.P, L.I, L.M, L.E, L.G,
            L.name_arena_bytes, L.tx_bytes, L.page_pool_bytes, L.index_bytes, L.item_bytes, L.ent_bytes,
            L.edge_bytes, L.graph_bytes, L.layout_bytes, L.slack_bytes};
}

mk::ModelProvider from_c_provider(const mk_model_provider_t * p) {
    mk::ModelProvider out;
    if (!p) return out;
    void * ud = p->user_data;
    if (auto fn = p->tokenize) {
        out.tokenize_cb = [fn, ud](const std::string & text) {
            size_t n = 0; std::vector<int32_t> ids(text.size() + 16);
            if (fn(ud, text.c_str(), ids.data(), ids.size(), &n) != 0) throw std::runtime_error("tokenize cb failed");
            if (n > ids.size()) { ids.resize(n); if (fn(ud, text.c_str(), ids.data(), ids.size(), &n) != 0) throw std::runtime_error("tokenize cb retry failed"); }
            ids.resize(n); return ids;
        };
    }
    if (auto fn = p->detokenize) {
        out.detokenize_cb = [fn, ud](const std::vector<int32_t> & ids) {
            size_t len = 0; std::vector<char> buf(ids.size() * 8 + 64);
            if (fn(ud, ids.data(), ids.size(), buf.data(), buf.size(), &len) != 0) throw std::runtime_error("detokenize cb failed");
            if (len + 1 > buf.size()) { buf.resize(len + 1); if (fn(ud, ids.data(), ids.size(), buf.data(), buf.size(), &len) != 0) throw std::runtime_error("detokenize cb retry failed"); }
            return std::string(buf.data(), len);
        };
    }
    auto make_lc = [&](bool is_rr, const char * path) {
        mk::LlamaBackendConfig lc;
        if (path) lc.model_path = path;
        lc.n_gpu_layers = p->n_gpu_layers; lc.n_threads = lc.n_threads_batch = p->n_threads; lc.flash_attn = p->flash_attn;
        lc.chunk_size = is_rr && p->rerank_chunk_size > 0 ? p->rerank_chunk_size : 8;
        lc.n_ctx = lc.n_batch = (is_rr && lc.chunk_size > 8 ? 2048 : 1024); lc.n_ubatch = 512;
        return lc;
    };
    if (auto fn = p->embed) {
        out.embed_cb = [fn, ud](const std::vector<std::string> & texts, bool iq, int32_t dim) {
            std::vector<const char *> ptrs; ptrs.reserve(texts.size()); for (const auto & s : texts) ptrs.push_back(s.c_str());
            int32_t d = dim > 0 ? dim : mk::kEmbedFullDim; std::vector<float> v(texts.size() * size_t(d), 0.0f);
            if (fn(ud, ptrs.data(), ptrs.size(), iq, d, v.data()) != 0) throw std::runtime_error("embed cb failed");
            return v;
        };
    } else if (p->borrowed_embed_llama_model) out.owned_embedder = std::make_shared<mk::LlamaEmbedder>(static_cast<llama_model *>(p->borrowed_embed_llama_model), make_lc(false, nullptr));
    else if (p->embed_gguf_path && p->embed_gguf_path[0]) out.owned_embedder = std::make_shared<mk::LlamaEmbedder>(make_lc(false, p->embed_gguf_path));

    if (auto fn = p->rerank) {
        out.rerank_cb = [fn, ud](const std::string & q, const std::vector<std::string> & docs, const std::string & ins) {
            std::vector<const char *> ptrs; ptrs.reserve(docs.size()); for (const auto & d : docs) ptrs.push_back(d.c_str());
            std::vector<float> sc(docs.size(), 0.0f);
            if (fn(ud, q.c_str(), ptrs.data(), ptrs.size(), ins.c_str(), sc.data()) != 0) throw std::runtime_error("rerank cb failed");
            return sc;
        };
    } else if (p->borrowed_rerank_llama_model) out.owned_reranker = std::make_shared<mk::LlamaReranker>(static_cast<llama_model *>(p->borrowed_rerank_llama_model), make_lc(true, nullptr));
    else if (p->rerank_gguf_path && p->rerank_gguf_path[0]) out.owned_reranker = std::make_shared<mk::LlamaReranker>(make_lc(true, p->rerank_gguf_path));
    return out;
}

void fill_c_read_result(const mk::ReadResult & res, const std::string & prof_blk, const std::string & rec_blk, bool ch, mk_read_result_t * out) {
    out->used_tokens = res.used_tokens; out->profile_block = dup_cstr(prof_blk); out->recalled_block = dup_cstr(rec_blk); out->cache_hit = ch;
    if (!res.selected_iids.empty()) {
        out->n_selected = res.selected_iids.size();
        out->selected_iids = static_cast<uint16_t *>(std::malloc(res.selected_iids.size() * sizeof(uint16_t)));
        std::memcpy(out->selected_iids, res.selected_iids.data(), res.selected_iids.size() * sizeof(uint16_t));
    }
    if (!res.hits.empty()) {
        out->n_hits = res.hits.size();
        out->hits = static_cast<mk_read_hit_t *>(std::calloc(res.hits.size(), sizeof(mk_read_hit_t)));
        for (size_t i = 0; i < res.hits.size(); ++i) {
            const auto & h = res.hits[i]; auto & d = out->hits[i];
            d = {h.item_id, dup_cstr(h.text), mk_item_kind_t(h.kind), mk_item_src_t(h.src), mk_item_owner_t(h.owner),
                 mk_item_tier_t(h.tier), h.day, h.created, h.n_tokens, h.dense_score, h.sparse_score, h.hop_score,
                 h.coarse_score, h.rerank_score, nullptr, 0, h.is_history, h.superseded_day};
            if (!h.entities.empty()) {
                d.n_entities = h.entities.size();
                d.entities = static_cast<char **>(std::calloc(h.entities.size(), sizeof(char *)));
                for (size_t e = 0; e < h.entities.size(); ++e) d.entities[e] = dup_cstr(h.entities[e]);
            }
        }
    }
}

std::vector<std::string> copy_ents(const mk_write_options_t & o) {
    std::vector<std::string> v;
    for (size_t i = 0; i < o.n_entities; ++i) if (o.entities && o.entities[i]) v.emplace_back(o.entities[i]);
    return v;
}

}  // namespace

extern "C" {

const char * mk_last_error(void) { return g_last_error.c_str(); }
void mk_string_free(char * s) { std::free(s); }

mk_store_config_t mk_store_config_default(uint64_t cap) {
    mk::StoreConfig d; if (cap > 0) d.capacity_bytes = cap;
    mk_store_config_t c{}; COPY_CFG(c, d); return c;
}
mk_model_provider_t mk_model_provider_default(void) { mk_model_provider_t p{}; p.n_gpu_layers = 999; p.rerank_chunk_size = 8; p.flash_attn = true; return p; }
mk_write_options_t mk_write_options_default(void) { return {MK_KIND_FACT, MK_SRC_U, MK_OWNER_USER, MK_TIER_DURABLE, nullptr, 0, MK_NONE16, 0, true}; }
mk_read_options_t mk_read_options_default(void) { return {true, -1.0, 0, 0, -1, -1, true, true}; }
mk_llm_config_t mk_llm_config_default(void) {
    return {"openai_compatible", "https://api.openai.com/v1", "deepseek-flash", nullptr, "OPENAI_API_KEY", nullptr,
            "strict", "memkernel/1.0", ".memkernel_cache/llm", ".memkernel_cache/llm_audit.jsonl", "memkernel-default",
            nullptr, 90.0, 4, 0.02, false, false};
}
mk_ops_config_t mk_ops_config_default(void) { return {6, 28, true, 1024, true, 512, true, true, 12, 768, true, true, true, nullptr}; }
mk_session_config_t mk_session_config_default(void) {
    return {nullptr, mk::kDefaultPersonaPrompt, "", "memkernel-session", 4, 12, 6, 12, 512, 512, 0.0, 1800, true, 40, 0.85, 0.0, nullptr};
}

mk_status_t mk_compute_layout(const mk_store_config_t * cfg, mk_layout_t * out) { MK_CHECK(cfg && out, "null arg"); MK_TRY(*out = to_c_layout(mk::compute_layout(from_c_config(cfg)))); }
mk_status_t mk_store_create(const mk_store_config_t * cfg, const mk_model_provider_t * prov, mk_store_t ** out) {
    MK_CHECK(out, "out_store is null"); *out = nullptr;
    MK_TRY(auto h = std::make_unique<mk_store>(); h->impl = std::make_shared<mk::Store>(from_c_config(cfg), from_c_provider(prov)); *out = h.release());
}
mk_status_t mk_store_from_file(const char * p, const mk_model_provider_t * prov, const mk_store_config_t * ov, mk_store_t ** out) {
    MK_CHECK(p && out, "null arg"); *out = nullptr;
    MK_TRY(auto h = std::make_unique<mk_store>(); h->impl = std::shared_ptr<mk::Store>(mk::Store::from_file(p, from_c_provider(prov), ov ? std::optional<mk::StoreConfig>(from_c_config(ov)) : std::nullopt).release()); *out = h.release());
}
void mk_store_destroy(mk_store_t * s) { delete s; }
mk_status_t mk_store_save(const mk_store_t * s, const char * p) {
    MK_CHECK(s && s->impl && p, "null arg");
    try { clear_error(); s->impl->save(p); return MK_OK; } catch (const std::exception & e) { set_error(e.what()); return MK_ERR_IO; } catch (...) { set_error("unknown error"); return MK_ERR_INTERNAL; }
}
mk_status_t mk_store_load(mk_store_t * s, const char * p) { MK_CHECK(s && s->impl && p, "null arg"); MK_TRY(s->impl->load(p)); }
mk_status_t mk_store_get_layout(const mk_store_t * s, mk_layout_t * out) { MK_CHECK(s && s->impl && out, "null arg"); *out = to_c_layout(s->impl->layout()); return MK_OK; }
mk_status_t mk_store_verify_invariants(const mk_store_t * s) { MK_CHECK(s && s->impl, "null store"); MK_TRY(s->impl->verify_invariants()); }
double mk_store_pressure(const mk_store_t * s) { if (!s || !s->impl) return 0.0; try { return s->impl->pressure(); } catch (...) { return 0.0; } }
mk_status_t mk_store_snapshot_hash(const mk_store_t * s, char out[65]) {
    MK_CHECK(s && s->impl && out, "null arg"); MK_TRY(std::string h = s->impl->snapshot_hash(); std::memcpy(out, h.data(), 64); out[64] = '\0');
}
mk_status_t mk_store_usage_json(const mk_store_t * s, char ** out) { MK_CHECK(s && s->impl && out, "null arg"); *out = nullptr; MK_TRY(*out = dup_cstr(s->impl->usage_json()); if (!*out) return MK_ERR_INTERNAL); }
mk_status_t mk_store_advance_day(mk_store_t * s, int32_t d) { MK_CHECK(s && s->impl, "null store"); MK_TRY(s->impl->advance_day(d > 0 ? std::optional<int32_t>(d) : std::nullopt)); }
mk_status_t mk_store_write_item(mk_store_t * s, const char * text, const mk_write_options_t * opts, uint16_t * out_id) {
    MK_CHECK(s && s->impl && text, "null arg");
    MK_TRY(auto o = opts ? *opts : mk_write_options_default(); uint16_t id = s->impl->write_item(text, mk::ItemKind(o.kind), mk::ItemSrc(o.src), mk::ItemOwner(o.owner), mk::ItemTier(o.tier), copy_ents(o), o.parent_event, o.flags, o.index_vec); if (out_id) *out_id = id);
}
mk_status_t mk_store_supersede_items(mk_store_t * s, const uint16_t * tids, size_t nt, const char * txt, const mk_write_options_t * opts, bool is_m, uint16_t * out_id) {
    MK_CHECK(s && s->impl && txt, "null arg");
    MK_TRY(auto o = opts ? *opts : mk_write_options_default(); std::vector<uint16_t> tv(tids, tids ? tids + nt : nullptr); uint16_t id = s->impl->supersede_items(tv, txt, mk::ItemSrc(o.src), mk::ItemOwner(o.owner), mk::ItemTier(o.tier), copy_ents(o), mk::ItemKind(o.kind), is_m); if (out_id) *out_id = id);
}
mk_status_t mk_store_delete_item(mk_store_t * s, uint16_t id, bool * od) { MK_CHECK(s && s->impl, "null store"); MK_TRY(bool d = s->impl->delete_item(id); if (od) *od = d); }
mk_status_t mk_store_write_style_focus(mk_store_t * s, const char * txt, uint16_t * oid) { MK_CHECK(s && s->impl && txt, "null arg"); MK_TRY(uint16_t id = s->impl->write_style_focus(txt); if (oid) *oid = id); }
mk_status_t mk_store_read_item_text(const mk_store_t * s, uint16_t id, char ** out) { MK_CHECK(s && s->impl && out, "null arg"); *out = nullptr; MK_TRY(*out = dup_cstr(s->impl->read_item_text(id)); if (!*out) return MK_ERR_INTERNAL); }
mk_status_t mk_store_format_profile(const mk_store_t * s, int32_t mu, int32_t ma, char ** out) { MK_CHECK(s && s->impl && out, "null arg"); *out = nullptr; MK_TRY(*out = dup_cstr(mk::format_profile_block(s->impl->build_profile_sections(mu, ma))); if (!*out) return MK_ERR_INTERNAL); }

mk_status_t mk_store_read(mk_store_t * s, const char * q, const mk_read_options_t * opts, int32_t pu, int32_t pa, mk_read_result_t * out) {
    MK_CHECK(s && s->impl && q && out, "null arg"); std::memset(out, 0, sizeof(*out));
    try {
        clear_error(); mk::ReadOptions ro;
        if (opts) {
            ro.record_hits = opts->record_hits; ro.include_history = opts->include_history; ro.include_src_a = opts->include_src_a;
            if (opts->tau_rel >= 0.0) ro.tau_rel = opts->tau_rel; if (opts->token_budget > 0) ro.token_budget = opts->token_budget;
            if (opts->max_items > 0) ro.max_items = opts->max_items; if (opts->use_reranker >= 0) ro.use_reranker = (opts->use_reranker != 0);
            if (opts->use_one_hop >= 0) ro.use_one_hop = (opts->use_one_hop != 0);
        }
        auto res = s->impl->read(q, ro); auto prof = s->impl->build_profile_sections(pu, pa);
        fill_c_read_result(res, mk::format_profile_block(prof), mk::format_recalled_block(res.hits), false, out);
        return MK_OK;
    } catch (const std::exception & e) { mk_read_result_free(out); return translate_exception(e); }
    catch (...) { mk_read_result_free(out); set_error("unknown error"); return MK_ERR_INTERNAL; }
}

void mk_read_result_free(mk_read_result_t * r) {
    if (!r) return;
    if (r->hits) {
        for (size_t i = 0; i < r->n_hits; ++i) {
            std::free(r->hits[i].text);
            if (r->hits[i].entities) { for (size_t e = 0; e < r->hits[i].n_entities; ++e) std::free(r->hits[i].entities[e]); std::free(r->hits[i].entities); }
        }
        std::free(r->hits);
    }
    std::free(r->selected_iids); std::free(r->profile_block); std::free(r->recalled_block);
    std::memset(r, 0, sizeof(*r));
}

mk_status_t mk_session_create(const mk_store_config_t * scfg, const mk_model_provider_t * prov, const mk_llm_config_t * lcfg, const mk_ops_config_t * ocfg, const mk_session_config_t * secfg, mk_session_t ** out) {
    MK_CHECK(out, "out_session is null"); *out = nullptr;
    MK_TRY(
        auto store = std::make_shared<mk::Store>(from_c_config(scfg), from_c_provider(prov));
        mk::LLMConfig lc;
        if (lcfg) {
            if (lcfg->provider) lc.provider = lcfg->provider; if (lcfg->base_url) lc.base_url = lcfg->base_url;
            if (lcfg->model) lc.model = lcfg->model;
            if (const char * k = lcfg->api_key) lc.api_key = k;
            if (const char * ke = lcfg->api_key_env) lc.api_key_env = ke;
            if (lcfg->reasoning_effort && lcfg->reasoning_effort[0]) lc.reasoning_effort = lcfg->reasoning_effort;
            if (lcfg->json_schema_mode) lc.json_schema_mode = lcfg->json_schema_mode; if (lcfg->user_agent) lc.user_agent = lcfg->user_agent;
            lc.cache_dir = lcfg->cache_dir ? lcfg->cache_dir : ""; lc.audit_path = lcfg->audit_path ? lcfg->audit_path : "";
            if (lcfg->default_session_id) lc.default_session_id = lcfg->default_session_id; if (lcfg->usage_url) lc.usage_url = lcfg->usage_url;
            lc.timeout_s = lcfg->timeout_s; lc.max_retries = lcfg->max_retries; lc.min_interval_s = lcfg->min_interval_s;
            lc.use_cache = lcfg->use_cache; lc.enforce_go_billing = lcfg->enforce_go_billing;
        }
        mk::OpsConfig oc;
        if (ocfg) {
            oc.evict_chunk = ocfg->evict_chunk; oc.k_ctx = ocfg->k_ctx; oc.include_core_in_ctx = ocfg->include_core_in_ctx;
            oc.extract_max_tokens = ocfg->extract_max_tokens; oc.tool_extract_enabled = ocfg->tool_extract_enabled;
            oc.tool_extract_max_tokens = ocfg->tool_extract_max_tokens; oc.tool_fallback_raw = ocfg->tool_fallback_raw;
            oc.sleep_enabled = ocfg->sleep_enabled; oc.sleep_max_clusters = ocfg->sleep_max_clusters; oc.sleep_max_tokens = ocfg->sleep_max_tokens;
            oc.update_style_focus = ocfg->update_style_focus; oc.provenance_check = ocfg->provenance_check;
            oc.provenance_fallback_episodic = ocfg->provenance_fallback_episodic; if (ocfg->model) oc.model = ocfg->model;
        }
        mk::SessionConfig sc;
        if (secfg) {
            if (secfg->model) sc.model = secfg->model; if (secfg->persona_prompt) sc.persona_prompt = secfg->persona_prompt;
            if (secfg->caller_system) sc.caller_system = secfg->caller_system; if (secfg->session_id) sc.session_id = secfg->session_id;
            sc.window_k = secfg->window_k; sc.profile_max_user = secfg->profile_max_user; sc.profile_max_ai = secfg->profile_max_ai;
            sc.max_recalled_items = secfg->max_recalled_items; sc.read_token_budget = secfg->read_token_budget;
            sc.reply_max_tokens = secfg->reply_max_tokens; sc.reply_temperature = secfg->reply_temperature;
            sc.full_context_max_tool_chars = secfg->full_context_max_tool_chars; sc.auto_sleep_enabled = secfg->auto_sleep_enabled;
            sc.auto_sleep_min_turns = secfg->auto_sleep_min_turns; sc.auto_sleep_pressure = secfg->auto_sleep_pressure;
            sc.auto_sleep_idle_seconds = secfg->auto_sleep_idle_seconds;
            if (secfg->reply_reasoning_effort && secfg->reply_reasoning_effort[0]) sc.reply_reasoning_effort = secfg->reply_reasoning_effort;
        }
        auto h = std::make_unique<mk_session>(); h->impl = std::make_unique<mk::Session>(std::move(store), std::make_shared<mk::LLMClient>(lc), sc, oc); *out = h.release();
    );
}
void mk_session_destroy(mk_session_t * s) { delete s; }

mk_status_t mk_session_recall(mk_session_t * s, const char * q, bool rh, int32_t mi, int32_t tb, mk_read_result_t * out) {
    MK_CHECK(s && s->impl && q && out, "null arg"); std::memset(out, 0, sizeof(*out));
    try {
        clear_error();
        auto pkg = s->impl->recall(q, rh, mi > 0 ? std::optional<int32_t>(mi) : std::nullopt, tb > 0 ? std::optional<int32_t>(tb) : std::nullopt);
        fill_c_read_result(pkg.read, pkg.profile_block, pkg.recalled_block, pkg.cache_hit, out);
        return MK_OK;
    } catch (const std::exception & e) { mk_read_result_free(out); return translate_exception(e); }
    catch (...) { mk_read_result_free(out); set_error("unknown error"); return MK_ERR_INTERNAL; }
}
mk_status_t mk_session_ingest_turn(mk_session_t * s, const char * u, const char * a, const char * t, int32_t d, bool sodc) {
    MK_CHECK(s && s->impl, "null session"); MK_TRY(s->impl->ingest_turn_async(u ? u : "", a ? a : "", t ? t : "", d > 0 ? std::optional<int32_t>(d) : std::nullopt, sodc));
}
mk_status_t mk_session_prefetch(mk_session_t * s, const char * txt, int32_t mi, int32_t tb) {
    MK_CHECK(s && s->impl, "null session"); MK_TRY(s->impl->prefetch(txt ? txt : "", mi > 0 ? std::optional<int32_t>(mi) : std::nullopt, tb > 0 ? std::optional<int32_t>(tb) : std::nullopt));
}
mk_status_t mk_session_wait_prefetch(mk_session_t * s) { MK_CHECK(s && s->impl, "null session"); MK_TRY(s->impl->wait_prefetch()); }
mk_status_t mk_session_pause(mk_session_t * s) { MK_CHECK(s && s->impl, "null session"); MK_TRY(s->impl->pause()); }
mk_status_t mk_session_resume(mk_session_t * s) { MK_CHECK(s && s->impl, "null session"); MK_TRY(s->impl->resume()); }
bool mk_session_is_paused(const mk_session_t * s) { return s && s->impl && s->impl->is_paused(); }
mk_status_t mk_session_set_gpu_priority(mk_session_t * s, mk_gpu_priority_t p) { MK_CHECK(s && s->impl, "null session"); MK_TRY(s->impl->set_gpu_priority(int32_t(p))); }
mk_status_t mk_session_set_cpu_affinity(mk_session_t * s, const int32_t * cpus, size_t n, int32_t nt) {
    MK_CHECK(s && s->impl, "null session"); MK_TRY(s->impl->set_cpu_affinity((cpus && n) ? std::vector<int32_t>(cpus, cpus + n) : std::vector<int32_t>{}, nt));
}
mk_status_t mk_session_drain(mk_session_t * s) { MK_CHECK(s && s->impl, "null session"); MK_TRY(s->impl->drain()); }
size_t mk_session_pending_queue(const mk_session_t * s) { return (s && s->impl) ? s->impl->pending_queue_size() : 0; }
double mk_session_pressure(const mk_session_t * s) {
    if (!s || !s->impl) { set_error("null session"); return 0.0; }
    try { clear_error(); return s->impl->store().pressure(); } catch (const std::exception & e) { set_error(e.what()); return 0.0; }
}
mk_status_t mk_session_verify_invariants(const mk_session_t * s) { MK_CHECK(s && s->impl, "null session"); MK_TRY(s->impl->store().verify_invariants()); }
mk_status_t mk_session_get_recent_turns(const mk_session_t * s, mk_recent_turn_t ** out_t, size_t * out_n) {
    MK_CHECK(s && s->impl && out_t && out_n, "null arg"); *out_t = nullptr; *out_n = 0;
    MK_TRY(
        auto turns = s->impl->recent_turns(); if (turns.empty()) return MK_OK;
        auto * arr = static_cast<mk_recent_turn_t *>(std::calloc(turns.size(), sizeof(mk_recent_turn_t)));
        if (!arr) { set_error("out of memory"); return MK_ERR_INTERNAL; }
        for (size_t i = 0; i < turns.size(); ++i) {
            arr[i] = {turns[i].day, dup_cstr(turns[i].user), dup_cstr(turns[i].assistant), dup_cstr(turns[i].tool)};
            if (!arr[i].user || !arr[i].assistant || !arr[i].tool) { mk_recent_turns_free(arr, turns.size()); set_error("out of memory"); return MK_ERR_INTERNAL; }
        }
        *out_t = arr; *out_n = turns.size();
    );
}
void mk_recent_turns_free(mk_recent_turn_t * t, size_t n) {
    if (!t) return;
    for (size_t i = 0; i < n; ++i) { std::free(t[i].user); std::free(t[i].assistant); std::free(t[i].tool); }
    std::free(t);
}
mk_status_t mk_session_flush(mk_session_t * s, bool iw) { MK_CHECK(s && s->impl, "null session"); MK_TRY(s->impl->flush(iw)); }
uint64_t mk_session_write_error_count(const mk_session_t * s) { return (s && s->impl) ? s->impl->write_error_count() : 0; }
mk_status_t mk_session_last_write_error(const mk_session_t * s, char ** out) { MK_CHECK(s && s->impl && out, "null arg"); *out = nullptr; MK_TRY(*out = dup_cstr(s->impl->last_write_error()); if (!*out) return MK_ERR_INTERNAL); }
mk_status_t mk_session_advance_day(mk_session_t * s, int32_t nd, bool con) { MK_CHECK(s && s->impl, "null session"); MK_TRY(s->impl->advance_day(nd > 0 ? std::optional<int32_t>(nd) : std::nullopt, con)); }
mk_status_t mk_session_sleep_now(mk_session_t * s, bool ada, bool fw) { MK_CHECK(s && s->impl, "null session"); MK_TRY(s->impl->sleep_now(ada, fw)); }
mk_status_t mk_session_end_day(mk_session_t * s, int32_t nd) { MK_CHECK(s && s->impl, "null session"); MK_TRY(s->impl->end_day(nd > 0 ? std::optional<int32_t>(nd) : std::nullopt)); }
mk_status_t mk_session_end_session(mk_session_t * s) { MK_CHECK(s && s->impl, "null session"); MK_TRY(s->impl->end_session()); }
mk_status_t mk_session_save(mk_session_t * s, const char * p) { MK_CHECK(s && s->impl && p, "null arg"); MK_TRY(s->impl->save(p)); }
mk_status_t mk_session_load(mk_session_t * s, const char * p) { MK_CHECK(s && s->impl && p, "null arg"); MK_TRY(s->impl->load(p)); }
mk_status_t mk_session_snapshot_hash(mk_session_t * s, char out[65]) {
    MK_CHECK(s && s->impl && out, "null arg"); MK_TRY(s->impl->drain(); std::string h = s->impl->store().snapshot_hash(); std::memcpy(out, h.data(), 64); out[64] = '\0');
}

}  // extern "C"
