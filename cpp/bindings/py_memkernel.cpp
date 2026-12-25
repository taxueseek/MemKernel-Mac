#include "mk_llama.hpp"
#include "mk_llm.hpp"
#include "mk_ops.hpp"
#include "mk_session.hpp"
#include "mk_store.hpp"
#include "mk_text.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_set.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <memory>

namespace nb = nanobind;
using json = nlohmann::json;

namespace {

template <typename T>
nb::ndarray<nb::numpy, float, nb::ndim<2>> to_np2d(const std::vector<float> & flat, size_t n, size_t d) {
    float * buf = new float[flat.size()];
    if (!flat.empty()) std::memcpy(buf, flat.data(), flat.size() * sizeof(float));
    nb::capsule owner(buf, [](void * p) noexcept { delete[] static_cast<float *>(p); });
    return nb::ndarray<nb::numpy, float, nb::ndim<2>>(buf, {n, d}, owner);
}

struct PyStore {
    std::shared_ptr<mk::Store> impl;
    PyObject * py_tok = nullptr, * py_emb = nullptr, * py_rr = nullptr;

    PyStore(const mk::StoreConfig & cfg, nb::object tok_obj, nb::object emb_obj, nb::object rr_obj,
            mk::LlamaEmbedder * native_emb, mk::LlamaReranker * native_rr) {
        mk::ModelProvider p;
        if (native_emb) { p.raw_embedder = native_emb; p.entity_embed_dim = native_emb->full_dim(); }
        if (native_rr) p.raw_reranker = native_rr;
        if (!tok_obj.is_none()) {
            py_tok = tok_obj.inc_ref().ptr();
            p.tokenize_cb = [this](const std::string & text) {
                nb::gil_scoped_acquire g;
                if (!py_tok) throw std::runtime_error("tokenizer cleared");
                return nb::cast<std::vector<int32_t>>(nb::handle(py_tok).attr("encode")(text));
            };
            p.detokenize_cb = [this](const std::vector<int32_t> & ids) {
                nb::gil_scoped_acquire g;
                if (!py_tok) throw std::runtime_error("tokenizer cleared");
                return nb::cast<std::string>(nb::handle(py_tok).attr("decode")(ids));
            };
        }
        if (!emb_obj.is_none() && !native_emb) {
            py_emb = emb_obj.inc_ref().ptr();
            p.embed_cb = [this](const std::vector<std::string> & texts, bool iq, int32_t dim) {
                nb::gil_scoped_acquire g;
                if (!py_emb) throw std::runtime_error("embedder cleared");
                nb::handle h(py_emb);
                nb::object arr = (iq && texts.size() == 1) ? h.attr("embed_query")(texts[0], nb::arg("dim") = dim)
                               : (dim == mk::kEmbedFullDim && nb::hasattr(h, "embed_names") ? h.attr("embed_names")(texts)
                                                                                            : h.attr("embed_docs")(texts, nb::arg("dim") = dim));
                nb::object np = nb::module_::import_("numpy");
                nb::object cont = np.attr("ascontiguousarray")(arr, nb::arg("dtype") = np.attr("float32")).attr("ravel")();
                auto view = nb::cast<nb::ndarray<const float, nb::c_contig, nb::device::cpu>>(cont);
                return std::vector<float>(view.data(), view.data() + view.size());
            };
        }
        if (!rr_obj.is_none() && !native_rr) {
            py_rr = rr_obj.inc_ref().ptr();
            p.rerank_cb = [this](const std::string & q, const std::vector<std::string> & docs, const std::string & ins) {
                nb::gil_scoped_acquire g;
                if (!py_rr) throw std::runtime_error("reranker cleared");
                return nb::cast<std::vector<float>>(nb::handle(py_rr).attr("score")(q, docs, nb::arg("instruction") = ins));
            };
        }
        impl = std::make_shared<mk::Store>(cfg, std::move(p));
    }

    void clear_py_refs() {
        if (impl) { auto & p = impl->provider(); p.tokenize_cb = nullptr; p.detokenize_cb = nullptr; p.embed_cb = nullptr; p.rerank_cb = nullptr; }
        Py_CLEAR(py_tok); Py_CLEAR(py_emb); Py_CLEAR(py_rr);
    }
    ~PyStore() { if (Py_IsInitialized()) { nb::gil_scoped_acquire g; clear_py_refs(); } }
    mk::Store & st() { return *impl; }
    const mk::Store & st() const { return *impl; }
};

struct PyLLMClient {
    std::shared_ptr<mk::LLMClient> impl;
    PyObject * py_override = nullptr;

    PyLLMClient(const mk::LLMConfig & cfg, nb::object ov_obj) {
        mk::LLMClient::OverrideFn ov;
        if (!ov_obj.is_none()) {
            py_override = ov_obj.inc_ref().ptr();
            ov = [this](const json & payload, const std::string & ck, const std::string & tag) -> std::optional<mk::LLMResponse> {
                nb::gil_scoped_acquire g;
                if (!py_override) return std::nullopt;
                nb::object res = nb::handle(py_override)(payload.dump(-1, ' ', false, json::error_handler_t::replace), ck, tag);
                if (res.is_none()) return std::nullopt;
                if (nb::isinstance<mk::LLMResponse>(res)) return nb::cast<mk::LLMResponse>(res);
                std::string s = nb::cast<std::string>(res);
                try {
                    json j = json::parse(s);
                    if (j.is_object() && j.contains("content")) { auto r = mk::LLMResponse::from_cache_json(j); r.from_cache = j.value("from_cache", false); return r; }
                } catch (...) {}
                mk::LLMResponse r; r.content = s; r.model = impl ? impl->config().model : "mock-llm"; r.billing_source = "mock";
                return r;
            };
        }
        impl = std::make_shared<mk::LLMClient>(cfg, std::move(ov));
    }
    void clear_py_refs() { if (impl) impl->set_override_handler(nullptr); Py_CLEAR(py_override); }
    ~PyLLMClient() { if (Py_IsInitialized()) { nb::gil_scoped_acquire g; clear_py_refs(); } }
};

struct PySession {
    std::unique_ptr<mk::Session> impl;
    PyObject * py_store = nullptr, * py_llm = nullptr;

    PySession(nb::object s_obj, nb::object l_obj, const mk::SessionConfig & sc, const mk::OpsConfig & oc) {
        auto & ps = nb::cast<PyStore &>(s_obj);
        auto & pl = nb::cast<PyLLMClient &>(l_obj);
        py_store = s_obj.inc_ref().ptr(); py_llm = l_obj.inc_ref().ptr();
        impl = std::make_unique<mk::Session>(ps.impl, pl.impl, sc, oc);
    }
    void close() { { nb::gil_scoped_release r; impl.reset(); } Py_CLEAR(py_store); Py_CLEAR(py_llm); }
    ~PySession() { if (Py_IsInitialized()) { nb::gil_scoped_acquire g; close(); } else impl.reset(); }
};

int pystore_tr(PyObject * s, visitproc visit, void * arg) { Py_VISIT(Py_TYPE(s)); if (nb::inst_ready(s)) { auto * p = nb::inst_ptr<PyStore>(s); Py_VISIT(p->py_tok); Py_VISIT(p->py_emb); Py_VISIT(p->py_rr); } return 0; }
int pystore_cl(PyObject * s) { if (nb::inst_ready(s)) nb::inst_ptr<PyStore>(s)->clear_py_refs(); return 0; }
int pyllm_tr(PyObject * s, visitproc visit, void * arg) { Py_VISIT(Py_TYPE(s)); if (nb::inst_ready(s)) Py_VISIT(nb::inst_ptr<PyLLMClient>(s)->py_override); return 0; }
int pyllm_cl(PyObject * s) { if (nb::inst_ready(s)) nb::inst_ptr<PyLLMClient>(s)->clear_py_refs(); return 0; }
int pysess_tr(PyObject * s, visitproc visit, void * arg) { Py_VISIT(Py_TYPE(s)); if (nb::inst_ready(s)) { auto * p = nb::inst_ptr<PySession>(s); Py_VISIT(p->py_store); Py_VISIT(p->py_llm); } return 0; }
int pysess_cl(PyObject * s) { if (nb::inst_ready(s)) nb::inst_ptr<PySession>(s)->close(); return 0; }

PyType_Slot pystore_slots[] = {{Py_tp_traverse, (void *) pystore_tr}, {Py_tp_clear, (void *) pystore_cl}, {0, nullptr}};
PyType_Slot pyllm_slots[]   = {{Py_tp_traverse, (void *) pyllm_tr},   {Py_tp_clear, (void *) pyllm_cl},   {0, nullptr}};
PyType_Slot pysess_slots[]  = {{Py_tp_traverse, (void *) pysess_tr},  {Py_tp_clear, (void *) pysess_cl},  {0, nullptr}};

}  // namespace

#define RW(C, F) .def_rw(#F, &C::F)
#define RO(C, F) .def_ro(#F, &C::F)

NB_MODULE(_native, m) {
    m.doc() = "MemKernel native C++ core (Apple Silicon Metal llama.cpp, fixed-byte store & async session)";

    auto exc_store = nb::exception<mk::StoreError>(m, "StoreError");
    nb::exception<mk::InvariantError>(m, "InvariantError", PyExc_AssertionError);
    nb::exception<mk::SourceLockError>(m, "SourceLockError", exc_store);
    nb::exception<mk::WriteRejectedError>(m, "WriteRejectedError", exc_store);
    nb::exception<mk::TxBudgetError>(m, "TxBudgetError", exc_store);
    nb::exception<mk::BillingViolationError>(m, "BillingViolationError");
    nb::exception<mk::LLMRequestError>(m, "LLMRequestError");

    m.def("clean_text", &mk::clean_text);
    m.def("norm_key", &mk::norm_key);
    m.def("neutralize_xml", &mk::neutralize_xml);
    m.def("extract_hard_literals", &mk::extract_hard_literals);
    m.def("truncate_bytes_utf8", &mk::truncate_bytes_utf8);
    m.def("sha256_text", &mk::sha256_text);
    m.def("check_hard_literal_provenance", &mk::check_hard_literal_provenance);
    m.def("llm_cache_key_json", [](const std::string & s) { return mk::llm_cache_key(json::parse(s)); });
    m.def("verify_go_billing_json", [](const std::string & s) { auto b = mk::verify_go_billing(json::parse(s)); return std::make_tuple(b.billing_source, b.cost, b.allowance_usd); });
    m.attr("EXTRACT_SYS") = mk::kExtractSys; m.attr("TOOL_EXTRACT_SYS") = mk::kToolExtractSys;
    m.attr("SLEEP_SYS") = mk::kSleepSys; m.attr("STYLE_SYS") = mk::kStyleSys;
    m.def("micro_batch_schema_json", []() { return mk::micro_batch_schema().dump(); });
    m.def("tool_schema_json", []() { return mk::tool_schema().dump(); });
    m.def("sleep_schema_json", []() { return mk::sleep_schema().dump(); });

    nb::class_<mk::GpuMemInfo>(m, "GpuMemInfo")
        RO(mk::GpuMemInfo, available) RO(mk::GpuMemInfo, device_name) RO(mk::GpuMemInfo, free_mb) RO(mk::GpuMemInfo, total_mb) RO(mk::GpuMemInfo, used_mb);
    m.def("query_gpu_mem_info", &mk::query_gpu_mem_info);

    nb::class_<mk::LlamaBackendConfig>(m, "LlamaBackendConfig").def(nb::init<>())
        RW(mk::LlamaBackendConfig, model_path) RW(mk::LlamaBackendConfig, n_gpu_layers) RW(mk::LlamaBackendConfig, n_ctx)
        RW(mk::LlamaBackendConfig, n_batch) RW(mk::LlamaBackendConfig, n_ubatch) RW(mk::LlamaBackendConfig, n_threads)
        RW(mk::LlamaBackendConfig, n_threads_batch) RW(mk::LlamaBackendConfig, max_len) RW(mk::LlamaBackendConfig, chunk_size)
        RW(mk::LlamaBackendConfig, flash_attn) RW(mk::LlamaBackendConfig, mem_cache) RW(mk::LlamaBackendConfig, prewarm);

    nb::class_<mk::LlamaEmbedder>(m, "LlamaEmbedder")
        .def(nb::init<const mk::LlamaBackendConfig &>())
        .def_prop_ro("full_dim", &mk::LlamaEmbedder::full_dim)
        .def_prop_ro("load_ms", &mk::LlamaEmbedder::load_ms)
        .def("clear_cache", &mk::LlamaEmbedder::clear_cache)
        .def("prewarm", [](mk::LlamaEmbedder & s) { nb::gil_scoped_release r; return s.prewarm(); })
        .def("keep_warm_ping", [](mk::LlamaEmbedder & s) { nb::gil_scoped_release r; return s.keep_warm_ping(); })
        .def("encode_tokens", [](const mk::LlamaEmbedder & s, const std::string & t) { return mk::LlamaTokenizer(s.vocab()).encode(t, false, false); })
        .def("decode_tokens", [](const mk::LlamaEmbedder & s, const std::vector<int32_t> & ids) { return mk::LlamaTokenizer(s.vocab()).decode(ids, true); })
        .def("embed_full", [](mk::LlamaEmbedder & s, const std::vector<std::string> & texts, bool iq) {
            std::vector<float> flat; { nb::gil_scoped_release r; flat = s.embed_full(texts, iq); }
            return to_np2d<float>(flat, texts.size(), size_t(s.full_dim()));
        }, nb::arg("texts"), nb::arg("is_query") = false)
        .def("embed_docs", [](mk::LlamaEmbedder & s, const std::vector<std::string> & texts, int32_t dim) {
            std::vector<float> flat; { nb::gil_scoped_release r; flat = s.embed_docs(texts, dim); }
            return to_np2d<float>(flat, texts.size(), size_t(dim > 0 ? dim : s.full_dim()));
        }, nb::arg("texts"), nb::arg("dim") = mk::kEmbedDefaultDim)
        .def("embed_query", [](mk::LlamaEmbedder & s, const std::string & t, int32_t dim) {
            std::vector<float> v; { nb::gil_scoped_release r; v = s.embed_query(t, dim); }
            float * buf = new float[v.size()]; if (!v.empty()) std::memcpy(buf, v.data(), v.size() * sizeof(float));
            return nb::ndarray<nb::numpy, float, nb::ndim<1>>(buf, {v.size()}, nb::capsule(buf, [](void * p) noexcept { delete[] static_cast<float *>(p); }));
        }, nb::arg("text"), nb::arg("dim") = mk::kEmbedDefaultDim)
        .def("set_threads", &mk::LlamaEmbedder::set_threads);

    nb::class_<mk::LlamaReranker>(m, "LlamaReranker")
        .def(nb::init<const mk::LlamaBackendConfig &>())
        .def_prop_ro("load_ms", &mk::LlamaReranker::load_ms)
        .def_prop_ro("chunk_size", &mk::LlamaReranker::chunk_size)
        .def("clear_cache", &mk::LlamaReranker::clear_cache)
        .def("prewarm", [](mk::LlamaReranker & s, const std::string & ins) {
            nb::gil_scoped_release r; return s.prewarm(ins);
        }, nb::arg("instruction") = mk::kRerankDefaultInstruction)
        .def("score", [](mk::LlamaReranker & s, const std::string & q, const std::vector<std::string> & docs, const std::string & ins) {
            nb::gil_scoped_release r; return s.score(q, docs, ins);
        }, nb::arg("query"), nb::arg("docs"), nb::arg("instruction") = mk::kRerankDefaultInstruction)
        .def("set_threads", &mk::LlamaReranker::set_threads);

    m.def("default_tx_bytes", &mk::default_tx_bytes);
    nb::class_<mk::StoreConfig>(m, "StoreConfig").def(nb::init<>())
        RW(mk::StoreConfig, capacity_bytes) RW(mk::StoreConfig, page_tokens) RW(mk::StoreConfig, dim) RW(mk::StoreConfig, tx_bytes)
        RW(mk::StoreConfig, index_mult) RW(mk::StoreConfig, ent_mult) RW(mk::StoreConfig, edge_mult) RW(mk::StoreConfig, item_mult)
        RW(mk::StoreConfig, low_water_online) RW(mk::StoreConfig, low_water_sleep) RW(mk::StoreConfig, low_water_archive)
        RW(mk::StoreConfig, archive_superseded) RW(mk::StoreConfig, history_coarse_penalty) RW(mk::StoreConfig, max_entities_per_item)
        RW(mk::StoreConfig, max_name_bytes) RW(mk::StoreConfig, theta_syn) RW(mk::StoreConfig, merge_entities_by_embedding)
        RW(mk::StoreConfig, tool_chunk_tokens) RW(mk::StoreConfig, tool_max_chunks) RW(mk::StoreConfig, style_max_tokens)
        RW(mk::StoreConfig, m_dense) RW(mk::StoreConfig, k_cand) RW(mk::StoreConfig, k_one_hop_reserve)
        RW(mk::StoreConfig, use_one_hop) RW(mk::StoreConfig, use_reranker) RW(mk::StoreConfig, use_tier_eviction)
        RW(mk::StoreConfig, tau_rel) RW(mk::StoreConfig, tau_gate) RW(mk::StoreConfig, read_token_budget)
        RW(mk::StoreConfig, logdet_tau) RW(mk::StoreConfig, logdet_gamma) RW(mk::StoreConfig, logdet_beta)
        RW(mk::StoreConfig, lex_weight) RW(mk::StoreConfig, ent_weight) RW(mk::StoreConfig, bridge_alpha)
        RW(mk::StoreConfig, facloc_lam_e) RW(mk::StoreConfig, facloc_lam_t) RW(mk::StoreConfig, evict_alpha)
        RW(mk::StoreConfig, evict_beta) RW(mk::StoreConfig, verify_every_op);

    nb::class_<mk::StoreLayout>(m, "StoreLayout")
        RO(mk::StoreLayout, capacity_bytes) RO(mk::StoreLayout, page_tokens) RO(mk::StoreLayout, page_bytes) RO(mk::StoreLayout, dim)
        RO(mk::StoreLayout, index_entry_bytes) RO(mk::StoreLayout, P) RO(mk::StoreLayout, I) RO(mk::StoreLayout, M)
        RO(mk::StoreLayout, E) RO(mk::StoreLayout, G) RO(mk::StoreLayout, name_arena_bytes) RO(mk::StoreLayout, tx_bytes)
        RO(mk::StoreLayout, page_pool_bytes) RO(mk::StoreLayout, index_bytes) RO(mk::StoreLayout, item_bytes) RO(mk::StoreLayout, ent_bytes)
        RO(mk::StoreLayout, edge_bytes) RO(mk::StoreLayout, graph_bytes) RO(mk::StoreLayout, layout_bytes) RO(mk::StoreLayout, slack_bytes);
    m.def("compute_layout", &mk::compute_layout);

    nb::class_<mk::ReadOptions>(m, "ReadOptions").def(nb::init<>())
        RW(mk::ReadOptions, record_hits) RW(mk::ReadOptions, tau_rel) RW(mk::ReadOptions, token_budget) RW(mk::ReadOptions, max_items)
        RW(mk::ReadOptions, use_reranker) RW(mk::ReadOptions, use_one_hop) RW(mk::ReadOptions, include_history) RW(mk::ReadOptions, include_src_a);

    nb::class_<mk::ReadHit>(m, "ReadHit")
        RO(mk::ReadHit, item_id) RO(mk::ReadHit, text)
        .def_prop_ro("kind", [](const mk::ReadHit & h) { return int(h.kind); })
        .def_prop_ro("src", [](const mk::ReadHit & h) { return int(h.src); })
        .def_prop_ro("owner", [](const mk::ReadHit & h) { return int(h.owner); })
        .def_prop_ro("tier", [](const mk::ReadHit & h) { return int(h.tier); })
        RO(mk::ReadHit, day) RO(mk::ReadHit, created) RO(mk::ReadHit, n_tokens) RO(mk::ReadHit, dense_score)
        RO(mk::ReadHit, sparse_score) RO(mk::ReadHit, hop_score) RO(mk::ReadHit, coarse_score) RO(mk::ReadHit, rerank_score)
        RO(mk::ReadHit, rerank_raw) RO(mk::ReadHit, entities) RO(mk::ReadHit, is_history) RO(mk::ReadHit, superseded_day);

    nb::class_<mk::ReadResult>(m, "ReadResult")
        RO(mk::ReadResult, query_clean) RO(mk::ReadResult, selected_iids) RO(mk::ReadResult, candidates)
        RO(mk::ReadResult, hits) RO(mk::ReadResult, used_tokens) RO(mk::ReadResult, tau_rel)
        RO(mk::ReadResult, use_reranker) RO(mk::ReadResult, use_one_hop);

    nb::class_<mk::ProfileSections>(m, "ProfileSections").def(nb::init<>())
        RW(mk::ProfileSections, user_core) RW(mk::ProfileSections, assistant_identity) RW(mk::ProfileSections, style_focus);

    nb::class_<mk::ActiveItemInfo>(m, "ActiveItemInfo")
        RO(mk::ActiveItemInfo, item_id) RO(mk::ActiveItemInfo, text)
        .def_prop_ro("kind", [](const mk::ActiveItemInfo & i) { return int(i.kind); })
        .def_prop_ro("src", [](const mk::ActiveItemInfo & i) { return int(i.src); })
        .def_prop_ro("owner", [](const mk::ActiveItemInfo & i) { return int(i.owner); })
        .def_prop_ro("tier", [](const mk::ActiveItemInfo & i) { return int(i.tier); })
        RO(mk::ActiveItemInfo, day) RO(mk::ActiveItemInfo, created) RO(mk::ActiveItemInfo, n_tokens)
        RO(mk::ActiveItemInfo, useful_hits) RO(mk::ActiveItemInfo, entities) RO(mk::ActiveItemInfo, is_history) RO(mk::ActiveItemInfo, superseded_day);

    nb::class_<mk::StoreSnapshot>(m, "StoreSnapshot");
    nb::class_<mk::ChatMessage>(m, "ChatMessage") RO(mk::ChatMessage, role) RO(mk::ChatMessage, content);

    m.def("format_profile_block", &mk::format_profile_block);
    m.def("format_recalled_block", &mk::format_recalled_block);
    m.def("format_turn_user_content", &mk::format_turn_user_content, nb::arg("user"), nb::arg("tool") = "", nb::arg("recalled_block") = "", nb::arg("max_tool_chars") = 1800);
    m.def("build_system_prompt", &mk::build_system_prompt);
    m.def("build_probe_messages", &mk::build_probe_messages, nb::arg("query"), nb::arg("hits"), nb::arg("profile"), nb::arg("persona_prompt") = mk::kDefaultPersonaPrompt, nb::arg("caller_system") = "");

    nb::class_<PyStore>(m, "Store", nb::type_slots(pystore_slots))
        .def(nb::init<const mk::StoreConfig &, nb::object, nb::object, nb::object, mk::LlamaEmbedder *, mk::LlamaReranker *>(),
             nb::arg("cfg"), nb::arg("tok") = nb::none(), nb::arg("emb") = nb::none(), nb::arg("rr") = nb::none(),
             nb::arg("native_emb") = nullptr, nb::arg("native_rr") = nullptr)
        .def_prop_ro("layout", [](const PyStore & s) { return s.st().layout(); })
        .def_prop_ro("cur_day", [](const PyStore & s) { return s.st().cur_day(); })
        .def_prop_ro("tick", [](const PyStore & s) { return s.st().tick(); })
        .def_prop_ro("style_item_id", [](const PyStore & s) { return s.st().style_item_id(); })
        .def_prop_ro("mutation_seq", [](const PyStore & s) { return s.st().mutation_seq(); })
        .def("buffer_bytes", [](const PyStore & s) { return s.st().buffer_bytes(); })
        .def("verify_invariants", [](const PyStore & s) { nb::gil_scoped_release r; s.st().verify_invariants(); })
        .def("snapshot_hash", [](const PyStore & s) { nb::gil_scoped_release r; return s.st().snapshot_hash(); })
        .def("snapshot_bytes", [](const PyStore & s) { return s.st().snapshot_bytes(); })
        .def("restore_bytes", [](PyStore & s, const mk::StoreSnapshot & sn) { s.st().restore_bytes(sn); })
        .def("begin_tx", [](PyStore & s, uint64_t b) { s.st().begin_tx(b); }, nb::arg("staged_bytes") = 0)
        .def("tx_charge", [](PyStore & s, uint64_t b) { s.st().tx_charge(b); })
        .def("commit_tx", [](PyStore & s) { s.st().commit_tx(); })
        .def("rollback_tx", [](PyStore & s) { s.st().rollback_tx(); })
        .def("pressure", [](const PyStore & s) { return s.st().pressure(); })
        .def("usage_json", [](const PyStore & s) { return s.st().usage_json(); })
        .def("counters", [](const PyStore & s) { return s.st().counters(); })
        .def("raw_pages_bytes", [](const PyStore & s) { const auto & v = s.st().raw_pages(); return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size()); })
        .def("raw_idx_vecs_bytes", [](const PyStore & s) { const auto & v = s.st().raw_idx_vecs(); return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size()); })
        .def("raw_idx_meta_bytes", [](const PyStore & s) { const auto & v = s.st().raw_idx_meta(); return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(mk::IndexMetaRec)); })
        .def("raw_items_bytes", [](const PyStore & s) { const auto & v = s.st().raw_items(); return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(mk::ItemRec)); })
        .def("raw_ents_bytes", [](const PyStore & s) { const auto & v = s.st().raw_ents(); return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(mk::EntRec)); })
        .def("raw_name_arena_bytes", [](const PyStore & s) { const auto & v = s.st().raw_name_arena(); return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size()); })
        .def("raw_edges_bytes", [](const PyStore & s) { const auto & v = s.st().raw_edges(); return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(mk::EdgeRec)); })
        .def("read_item_text", [](const PyStore & s, uint16_t id) { nb::gil_scoped_release r; return s.st().read_item_text(id); })
        .def("get_entity_name", [](const PyStore & s, uint16_t id) { return s.st().get_entity_name(id); })
        .def("item_entities", [](const PyStore & s, uint16_t id) { return s.st().item_entities(id); })
        .def("item_canonical_ids", [](const PyStore & s, uint16_t id) { return s.st().item_canonical_ids(id); })
        .def("is_history_item", [](const PyStore & s, uint16_t id) { return s.st().is_history_item(id); })
        .def("active_count", [](const PyStore & s, bool ih) { return s.st().active_count(ih); }, nb::arg("include_history") = true)
        .def("active_items", [](const PyStore & s, bool ih) { nb::gil_scoped_release r; return s.st().active_items(ih); }, nb::arg("include_history") = true)
        .def("dirty_canonical_clusters", [](const PyStore & s) { return s.st().dirty_canonical_clusters(); })
        .def("clear_dirty_flags", [](PyStore & s) { s.st().clear_dirty_flags(); })
        .def("compact_name_arena", [](PyStore & s) { return s.st().compact_name_arena(); })
        .def("gc_orphan_entities", [](PyStore & s) { return s.st().gc_orphan_entities(); })
        .def("evict_to_low_water", [](PyStore & s, std::optional<double> w) { return s.st().evict_to_low_water(w); }, nb::arg("target_water") = std::nullopt)
        .def("shadow_price", [](const PyStore & s) { return s.st().shadow_price(); })
        .def("eviction_key", [](const PyStore & s, uint16_t id) { return s.st().eviction_key(id); })
        .def("evict_one", [](PyStore & s, const std::unordered_set<uint16_t> & p, bool ac) { return s.st().evict_one(p, ac); }, nb::arg("protect") = std::unordered_set<uint16_t>{}, nb::arg("allow_core") = true)
        .def("advance_day", [](PyStore & s, std::optional<int32_t> d) { s.st().advance_day(d); }, nb::arg("day") = std::nullopt)
        .def("find_or_create_entity", [](PyStore & s, const std::string & rn, bool ev) { nb::gil_scoped_release r; return s.st().find_or_create_entity(rn, ev); }, nb::arg("raw_name"), nb::arg("is_event") = false)
        .def("write_item", [](PyStore & s, const std::string & t, int k, int src, int o, int tr, const std::vector<std::string> & e, uint16_t pe, uint8_t fl, bool iv, const std::unordered_set<uint16_t> & pr) {
            nb::gil_scoped_release r; return s.st().write_item(t, mk::ItemKind(k), mk::ItemSrc(src), mk::ItemOwner(o), mk::ItemTier(tr), e, pe, fl, iv, pr);
        }, nb::arg("text"), nb::arg("kind") = 2, nb::arg("src") = 0, nb::arg("owner") = 0, nb::arg("tier") = 1, nb::arg("entities") = std::vector<std::string>{}, nb::arg("parent_event") = mk::kNone16, nb::arg("flags") = 0, nb::arg("index_vec") = true, nb::arg("protect") = std::unordered_set<uint16_t>{})
        .def("supersede_items", [](PyStore & s, const std::vector<uint16_t> & tids, const std::string & nt, int src, int o, int tr, const std::vector<std::string> & e, int k, bool im) {
            nb::gil_scoped_release r; return s.st().supersede_items(tids, nt, mk::ItemSrc(src), mk::ItemOwner(o), mk::ItemTier(tr), e, mk::ItemKind(k), im);
        }, nb::arg("target_ids"), nb::arg("new_text"), nb::arg("src") = 0, nb::arg("owner") = 0, nb::arg("tier") = 1, nb::arg("entities") = std::vector<std::string>{}, nb::arg("kind") = 2, nb::arg("is_merge") = false)
        .def("delete_item", [](PyStore & s, uint16_t id) { return s.st().delete_item(id); })
        .def("write_style_focus", [](PyStore & s, const std::string & t) { nb::gil_scoped_release r; return s.st().write_style_focus(t); })
        .def("write_tool_output", [](PyStore & s, const std::string & t, const std::string & ev, const std::vector<std::string> & e) { nb::gil_scoped_release r; return s.st().write_tool_output(t, ev, e); }, nb::arg("tool_text"), nb::arg("event_label") = "", nb::arg("entities") = std::vector<std::string>{})
        .def("read", [](PyStore & s, const std::string & q, const mk::ReadOptions & o) { nb::gil_scoped_release r; return s.st().read(q, o); }, nb::arg("query"), nb::arg("opts") = mk::ReadOptions{})
        .def("build_profile_sections", [](const PyStore & s, int32_t mu, int32_t ma) { nb::gil_scoped_release r; return s.st().build_profile_sections(mu, ma); }, nb::arg("max_user_items") = 12, nb::arg("max_ai_items") = 6)
        .def("save", [](const PyStore & s, const std::string & p) { nb::gil_scoped_release r; s.st().save(p); })
        .def("load", [](PyStore & s, const std::string & p) { nb::gil_scoped_release r; s.st().load(p); });

    nb::class_<mk::LLMConfig>(m, "LLMConfig").def(nb::init<>())
        RW(mk::LLMConfig, provider) RW(mk::LLMConfig, base_url) RW(mk::LLMConfig, model) RW(mk::LLMConfig, fast_model)
        RW(mk::LLMConfig, api_key) RW(mk::LLMConfig, api_key_env) RW(mk::LLMConfig, reasoning_effort) RW(mk::LLMConfig, json_schema_mode)
        RW(mk::LLMConfig, extra_headers) RW(mk::LLMConfig, user_agent) RW(mk::LLMConfig, timeout_s) RW(mk::LLMConfig, max_retries)
        RW(mk::LLMConfig, min_interval_s) RW(mk::LLMConfig, use_cache) RW(mk::LLMConfig, cache_dir) RW(mk::LLMConfig, audit_path)
        RW(mk::LLMConfig, default_session_id) RW(mk::LLMConfig, enforce_go_billing) RW(mk::LLMConfig, usage_url);

    nb::class_<mk::LLMResponse>(m, "LLMResponse").def(nb::init<>())
        RW(mk::LLMResponse, content) RW(mk::LLMResponse, model) RW(mk::LLMResponse, finish_reason)
        .def_prop_ro("tool_calls_json", [](const mk::LLMResponse & r) { return r.tool_calls.dump(); })
        RW(mk::LLMResponse, prompt_tokens) RW(mk::LLMResponse, completion_tokens) RW(mk::LLMResponse, reasoning_tokens)
        RW(mk::LLMResponse, cached_tokens) RW(mk::LLMResponse, billing_source) RW(mk::LLMResponse, cost)
        RW(mk::LLMResponse, allowance_usd) RW(mk::LLMResponse, latency_ms) RW(mk::LLMResponse, from_cache)
        .def_prop_ro("raw_usage_json", [](const mk::LLMResponse & r) { return r.raw_usage.dump(); });

    nb::class_<mk::ChatRequestOptions>(m, "ChatRequestOptions").def(nb::init<>())
        RW(mk::ChatRequestOptions, model) RW(mk::ChatRequestOptions, max_tokens) RW(mk::ChatRequestOptions, temperature)
        RW(mk::ChatRequestOptions, session_id) RW(mk::ChatRequestOptions, reasoning_effort) RW(mk::ChatRequestOptions, use_cache) RW(mk::ChatRequestOptions, tag);

    nb::class_<PyLLMClient>(m, "LLMClient", nb::type_slots(pyllm_slots))
        .def(nb::init<const mk::LLMConfig &, nb::object>(), nb::arg("cfg"), nb::arg("override_fn") = nb::none())
        .def_prop_ro("chat_url", [](const PyLLMClient & c) { return c.impl->chat_url(); })
        .def("chat_json_str", [](PyLLMClient & c, const std::string & mj, const mk::ChatRequestOptions & opts, const std::string & rfj, const std::string & tj, const std::string & tcj) {
            mk::ChatRequestOptions o = opts;
            if (!rfj.empty()) o.response_format = json::parse(rfj);
            if (!tj.empty()) o.tools = json::parse(tj);
            if (!tcj.empty()) o.tool_choice = json::parse(tcj);
            json msgs = json::parse(mj); nb::gil_scoped_release r; return c.impl->chat(msgs, o);
        }, nb::arg("messages_json"), nb::arg("opts") = mk::ChatRequestOptions{}, nb::arg("response_format_json") = "", nb::arg("tools_json") = "", nb::arg("tool_choice_json") = "")
        .def("chat_structured", [](PyLLMClient & c, const std::string & mj, const std::string & sn, const std::string & sj, const mk::ChatRequestOptions & opts) {
            json msgs = json::parse(mj), sch = json::parse(sj);
            std::pair<std::optional<json>, mk::LLMResponse> pr;
            { nb::gil_scoped_release r; pr = c.impl->chat_json(msgs, sn, sch, opts); }
            return std::make_pair(pr.first ? std::optional<std::string>(pr.first->dump(-1, ' ', false, json::error_handler_t::replace)) : std::nullopt, pr.second);
        }, nb::arg("messages_json"), nb::arg("schema_name"), nb::arg("schema_json"), nb::arg("opts") = mk::ChatRequestOptions{})
        .def("chat_stream", [](PyLLMClient & c, const std::string & mj, nb::object on_d, const mk::ChatRequestOptions & opts) {
            json msgs = json::parse(mj);
            mk::LLMClient::StreamDeltaFn cb;
            if (!on_d.is_none()) cb = [&on_d](const std::string & d) { nb::gil_scoped_acquire g; on_d(d); };
            nb::gil_scoped_release r; return c.impl->chat_stream(msgs, cb, opts);
        }, nb::arg("messages_json"), nb::arg("on_delta") = nb::none(), nb::arg("opts") = mk::ChatRequestOptions{})
        .def("get_usage_json", [](PyLLMClient & c) { nb::gil_scoped_release r; return c.impl->get_usage().dump(); })
        .def("stats_json", [](const PyLLMClient & c) { return c.impl->stats_json().dump(); });

    nb::class_<mk::Turn>(m, "Turn").def(nb::init<>())
        .def(nb::init<int32_t, std::string, std::string, std::string, int32_t>(), nb::arg("day"), nb::arg("user"), nb::arg("assistant") = "", nb::arg("tool") = "", nb::arg("ref") = 0)
        RW(mk::Turn, day) RW(mk::Turn, user) RW(mk::Turn, assistant) RW(mk::Turn, tool) RW(mk::Turn, ref);

    nb::class_<mk::OpsConfig>(m, "OpsConfig").def(nb::init<>())
        RW(mk::OpsConfig, evict_chunk) RW(mk::OpsConfig, k_ctx) RW(mk::OpsConfig, include_core_in_ctx) RW(mk::OpsConfig, extract_max_tokens)
        RW(mk::OpsConfig, tool_extract_enabled) RW(mk::OpsConfig, tool_extract_max_tokens) RW(mk::OpsConfig, tool_fallback_raw)
        RW(mk::OpsConfig, sleep_enabled) RW(mk::OpsConfig, sleep_max_clusters) RW(mk::OpsConfig, sleep_max_tokens)
        RW(mk::OpsConfig, update_style_focus) RW(mk::OpsConfig, provenance_check) RW(mk::OpsConfig, provenance_fallback_episodic)
        RW(mk::OpsConfig, residual_audit_enabled) RW(mk::OpsConfig, residual_cov_threshold) RW(mk::OpsConfig, residual_uncovered_ratio) RW(mk::OpsConfig, model);

    nb::class_<mk::ToolIngestResult>(m, "ToolIngestResult") RO(mk::ToolIngestResult, chunk_ids) RO(mk::ToolIngestResult, fact_ids) RO(mk::ToolIngestResult, fabricated_rejected);
    nb::class_<mk::MicroBatchResult>(m, "MicroBatchResult") RO(mk::MicroBatchResult, per_turn_ids) RO(mk::MicroBatchResult, n_ops) RO(mk::MicroBatchResult, fabricated_rejected) RO(mk::MicroBatchResult, lock_blocked) RO(mk::MicroBatchResult, audit_triggered) RO(mk::MicroBatchResult, audit_ops_added) RO(mk::MicroBatchResult, parse_ok);
    nb::class_<mk::SleepResult>(m, "SleepResult") RO(mk::SleepResult, day) RO(mk::SleepResult, pressure_before) RO(mk::SleepResult, pressure_after) RO(mk::SleepResult, reached_low_water) RO(mk::SleepResult, n_clusters) RO(mk::SleepResult, commits) RO(mk::SleepResult, rollbacks) RO(mk::SleepResult, ops_applied) RO(mk::SleepResult, ops_rejected) RO(mk::SleepResult, evicted) RO(mk::SleepResult, lineage);

    m.def("run_tool_ingest", [](PyLLMClient & l, const mk::OpsConfig & c, PyStore & s, const mk::Turn & t, const std::string & sid, const std::vector<mk::Turn> & pr) {
        nb::gil_scoped_release r; return mk::ToolChannelIngestor(l.impl, c).ingest(s.st(), t, sid, pr);
    }, nb::arg("llm"), nb::arg("cfg"), nb::arg("store"), nb::arg("turn"), nb::arg("session_id") = "", nb::arg("prior_context") = std::vector<mk::Turn>{});
    m.def("run_micro_batch", [](PyLLMClient & l, const mk::OpsConfig & c, PyStore & s, const std::vector<mk::Turn> & ts, const std::string & sid, const std::vector<mk::Turn> & pr) {
        nb::gil_scoped_release r; return mk::MicroBatchUpdater(l.impl, c).process(s.st(), ts, sid, pr);
    }, nb::arg("llm"), nb::arg("cfg"), nb::arg("store"), nb::arg("turns"), nb::arg("session_id") = "", nb::arg("prev_turns") = std::vector<mk::Turn>{});
    m.def("run_sleep", [](PyLLMClient & l, const mk::OpsConfig & c, PyStore & s, std::optional<int32_t> d, const std::vector<std::string> & n, const std::string & sid) {
        nb::gil_scoped_release r; return mk::NightlyConsolidator(l.impl, c).sleep(s.st(), d, n, sid);
    }, nb::arg("llm"), nb::arg("cfg"), nb::arg("store"), nb::arg("day") = std::nullopt, nb::arg("recent_user_notes") = std::vector<std::string>{}, nb::arg("session_id") = "");

    nb::class_<mk::SessionConfig>(m, "SessionConfig").def(nb::init<>())
        RW(mk::SessionConfig, model) RW(mk::SessionConfig, persona_prompt) RW(mk::SessionConfig, caller_system)
        RW(mk::SessionConfig, window_k) RW(mk::SessionConfig, profile_max_user) RW(mk::SessionConfig, profile_max_ai)
        RW(mk::SessionConfig, max_recalled_items) RW(mk::SessionConfig, read_token_budget) RW(mk::SessionConfig, reply_max_tokens)
        RW(mk::SessionConfig, reply_temperature) RW(mk::SessionConfig, reply_reasoning_effort) RW(mk::SessionConfig, full_context_max_tool_chars)
        RW(mk::SessionConfig, auto_sleep_enabled) RW(mk::SessionConfig, auto_sleep_min_turns) RW(mk::SessionConfig, auto_sleep_pressure)
        RW(mk::SessionConfig, auto_sleep_idle_seconds) RW(mk::SessionConfig, session_id);

    nb::class_<mk::RecallPackage>(m, "RecallPackage")
        RO(mk::RecallPackage, read) RO(mk::RecallPackage, profile) RO(mk::RecallPackage, profile_block) RO(mk::RecallPackage, recalled_block) RO(mk::RecallPackage, cache_hit);
    nb::class_<mk::ChatResult>(m, "ChatResult")
        RO(mk::ChatResult, reply) RO(mk::ChatResult, model) RO(mk::ChatResult, finish_reason)
        .def_prop_ro("tool_calls_json", [](const mk::ChatResult & r) { return r.tool_calls.dump(); })
        RO(mk::ChatResult, recall) RO(mk::ChatResult, prompt_tokens) RO(mk::ChatResult, completion_tokens)
        RO(mk::ChatResult, cached_tokens) RO(mk::ChatResult, reasoning_tokens) RO(mk::ChatResult, latency_ms)
        RO(mk::ChatResult, from_cache) RO(mk::ChatResult, billing_source) RO(mk::ChatResult, cost) RO(mk::ChatResult, allowance_usd);

    nb::class_<PySession>(m, "Session", nb::type_slots(pysess_slots))
        .def(nb::init<nb::object, nb::object, const mk::SessionConfig &, const mk::OpsConfig &>(), nb::arg("store"), nb::arg("llm"), nb::arg("session_cfg") = mk::SessionConfig{}, nb::arg("ops_cfg") = mk::OpsConfig{})
        .def_prop_ro("cur_day", [](const PySession & s) { return s.impl->cur_day(); })
        .def_prop_ro("turn_counter", [](const PySession & s) { return s.impl->turn_counter(); })
        .def_prop_ro("turns_since_sleep", [](const PySession & s) { return s.impl->turns_since_sleep(); })
        .def_prop_ro("last_auto_sleep", [](const PySession & s) { return s.impl->last_auto_sleep(); })
        .def_prop_ro("is_paused", [](const PySession & s) { return s.impl->is_paused(); })
        .def("set_persona_prompt", [](PySession & s, const std::string & p) { s.impl->set_persona_prompt(p); })
        .def("pending_queue_size", [](const PySession & s) { return s.impl->pending_queue_size(); })
        .def("prefetch", [](PySession & s, const std::string & pt, std::optional<int32_t> mi, std::optional<int32_t> tb) { nb::gil_scoped_release r; s.impl->prefetch(pt, mi, tb); }, nb::arg("partial_text"), nb::arg("max_items") = std::nullopt, nb::arg("token_budget") = std::nullopt)
        .def("wait_prefetch", [](PySession & s) { nb::gil_scoped_release r; s.impl->wait_prefetch(); })
        .def("pause", [](PySession & s) { nb::gil_scoped_release r; s.impl->pause(); })
        .def("resume", [](PySession & s) { nb::gil_scoped_release r; s.impl->resume(); })
        .def("set_gpu_priority", [](PySession & s, int32_t p) { return s.impl->set_gpu_priority(p); }, nb::arg("priority_level"))
        .def("set_cpu_affinity", [](PySession & s, const std::vector<int32_t> & c, int32_t nt) { nb::gil_scoped_release r; return s.impl->set_cpu_affinity(c, nt); }, nb::arg("cpus"), nb::arg("n_threads") = 0)
        .def("recall", [](PySession & s, const std::string & q, bool rh, std::optional<int32_t> mi, std::optional<int32_t> tb) { nb::gil_scoped_release r; return s.impl->recall(q, rh, mi, tb); }, nb::arg("query"), nb::arg("record_hits") = true, nb::arg("max_items") = std::nullopt, nb::arg("token_budget") = std::nullopt)
        .def("build_messages_json", [](const PySession & s, const std::string & u, const std::string & t, const std::vector<mk::ReadHit> & h, bool iw) { nb::gil_scoped_release r; return s.impl->build_messages(u, t, h, iw).dump(-1, ' ', false, json::error_handler_t::replace); }, nb::arg("user"), nb::arg("tool") = "", nb::arg("recalled_hits") = std::vector<mk::ReadHit>{}, nb::arg("include_window") = true)
        .def("ingest_turn_async", [](PySession & s, const std::string & u, const std::string & a, const std::string & t, std::optional<int32_t> d, bool sodc) { nb::gil_scoped_release r; s.impl->ingest_turn_async(u, a, t, d, sodc); }, nb::arg("user"), nb::arg("assistant") = "", nb::arg("tool") = "", nb::arg("day") = std::nullopt, nb::arg("sleep_on_day_change") = true)
        .def("drain", [](PySession & s) { nb::gil_scoped_release r; s.impl->drain(); })
        .def("flush", [](PySession & s, bool include_window) { nb::gil_scoped_release r; s.impl->flush(include_window); }, nb::arg("include_window") = true)
        .def_prop_ro("write_error_count", [](const PySession & s) { return s.impl->write_error_count(); })
        .def_prop_ro("last_write_error", [](const PySession & s) { return s.impl->last_write_error(); })
        .def("advance_day", [](PySession & s, std::optional<int32_t> nd, bool con) { nb::gil_scoped_release r; return s.impl->advance_day(nd, con); }, nb::arg("next_day") = std::nullopt, nb::arg("consolidate") = false)
        .def("sleep_now", [](PySession & s, bool ada, bool fw) { nb::gil_scoped_release r; return s.impl->sleep_now(ada, fw); }, nb::arg("advance_day") = true, nb::arg("flush_window") = false)
        .def("end_day", [](PySession & s, std::optional<int32_t> nd) { nb::gil_scoped_release r; return s.impl->end_day(nd); }, nb::arg("next_day") = std::nullopt)
        .def("end_session", [](PySession & s) { nb::gil_scoped_release r; return s.impl->end_session(); })
        .def("ingest_subagent_report", [](PySession & s, const std::string & t, const std::string & rp, std::optional<int32_t> d) { nb::gil_scoped_release r; return s.impl->ingest_subagent_report(t, rp, d); }, nb::arg("task"), nb::arg("report"), nb::arg("day") = std::nullopt)
        .def("chat", [](PySession & s, const std::string & u, const std::string & t, std::optional<int32_t> d, bool rh, const std::string & tag, nb::object on_d, std::optional<std::string> reff, std::optional<int32_t> mt) {
            mk::LLMClient::StreamDeltaFn cb;
            if (!on_d.is_none()) cb = [&on_d](const std::string & delta) { nb::gil_scoped_acquire g; on_d(delta); };
            nb::gil_scoped_release r; return s.impl->chat(u, t, d, rh, tag, cb, reff, mt);
        }, nb::arg("user"), nb::arg("tool") = "", nb::arg("day") = std::nullopt, nb::arg("record_hits") = true, nb::arg("tag") = "chat", nb::arg("on_delta") = nb::none(), nb::arg("reasoning_effort") = std::nullopt, nb::arg("max_tokens") = std::nullopt)
        .def("answer_probe", [](PySession & s, const std::string & q, const std::string & tag, std::optional<std::string> reff, std::optional<int32_t> mt) {
            nb::gil_scoped_release r; return s.impl->answer_probe(q, tag, reff, mt);
        }, nb::arg("query"), nb::arg("tag") = "probe", nb::arg("reasoning_effort") = std::nullopt, nb::arg("max_tokens") = std::nullopt)
        .def("save", [](PySession & s, const std::string & p) { nb::gil_scoped_release r; s.impl->save(p); })
        .def("load", [](PySession & s, const std::string & p) { nb::gil_scoped_release r; s.impl->load(p); })
        .def("close", &PySession::close);

    m.def("set_gpu_priority", &mk::set_gpu_priority, nb::arg("priority_level"));
    m.def("get_gpu_priority", &mk::get_gpu_priority);
}
