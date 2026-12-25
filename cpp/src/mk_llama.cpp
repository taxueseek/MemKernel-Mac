#include "mk_llama.hpp"

#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#ifdef __APPLE__
#  include <sys/sysctl.h>
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
#  include <arm_neon.h>
#endif

namespace mk {

namespace {

using Clock = std::chrono::steady_clock;
inline double elapsed_ms(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
void quiet_log_cb(enum ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr); }

int32_t resolve_threads(int32_t req) {
    if (req > 0) return req;
#ifdef __APPLE__
    int32_t pcores = 0; size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) return pcores;
#endif
    int32_t hc = int32_t(std::thread::hardware_concurrency());
    return hc > 0 ? hc : 4;
}

std::string rerank_head_str(const std::string & ins, const std::string & q) {
    return "<Instruct>: " + ins + "\n<Query>: " + q + "\n<Document>:";
}
std::string rerank_body_str(const std::string & ins, const std::string & q, const std::string & doc) {
    return "<Instruct>: " + ins + "\n<Query>: " + q + "\n<Document>: " + doc;
}

inline void add_seq_tokens(llama_batch_ext * batch, llama_seq_id sid, const int32_t * toks, size_t n, llama_pos pos0, bool output_last = true) {
    for (size_t i = 0; i < n; ++i) {
        int32_t bi = llama_batch_ext_add_token(batch, sid, toks[i]);
        llama_pos pos = pos0 + llama_pos(i);
        llama_batch_ext_set_pos(batch, bi, &pos);
        llama_batch_ext_set_output_embd(batch, bi, output_last && (i + 1 == n));
    }
}

template <class Map, class Val>
void cache_put(Map & cache, std::deque<std::string> & order, size_t max_entries, std::string key, Val val) {
    if (cache.size() >= max_entries && !order.empty()) { cache.erase(order.front()); order.pop_front(); }
    order.push_back(key);
    cache.emplace(std::move(key), std::move(val));
}

llama_model * load_gguf_model(const LlamaBackendConfig & cfg, const char * tag) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = cfg.n_gpu_layers;
    llama_model * m = llama_model_load_from_file(cfg.model_path.c_str(), mp);
    if (!m) throw std::runtime_error(std::string(tag) + ": failed to load GGUF: " + cfg.model_path);
    return m;
}

struct ScopedGpuChunk {
    GpuPauseGate * gate = nullptr;
    bool entered = false;
    ScopedGpuChunk(GpuPauseGate * g, const std::function<bool()> & ac) : gate(g) {
        if (gate) { if (!gate->enter(ac)) throw std::runtime_error("MemKernel: aborted by pause_check"); entered = true; }
        else if (ac && !ac()) throw std::runtime_error("MemKernel: aborted by pause_check");
    }
    ~ScopedGpuChunk() { if (entered && gate) gate->leave(); }
    ScopedGpuChunk(const ScopedGpuChunk &) = delete;
    ScopedGpuChunk & operator=(const ScopedGpuChunk &) = delete;
};

std::atomic<int32_t> g_gpu_priority_level{0};

}  // namespace

void ensure_llama_backend_init() {
    static std::once_flag once;
    std::call_once(once, []() {
        const char * v = std::getenv("MEMKERNEL_LLAMA_VERBOSE");
        if (!v || std::strcmp(v, "1") != 0) llama_log_set(quiet_log_cb, nullptr);
        llama_backend_init();
    });
}

GpuMemInfo query_gpu_mem_info() {
    ensure_llama_backend_init();
    GpuMemInfo info;
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) return info;
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(dev, &free_b, &total_b);
    info.available = true;
    const char * nm = ggml_backend_dev_name(dev);
    info.device_name = nm ? nm : "GPU";
    info.free_mb = double(free_b) / 1048576.0;
    info.total_mb = double(total_b) / 1048576.0;
    info.used_mb = double(total_b - free_b) / 1048576.0;
    return info;
}

// ================================================================ GpuPauseGate
bool GpuPauseGate::enter(const std::function<bool()> & ac) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&]() { return shutdown_ || (ac && !ac()) || !paused_; });
    if (shutdown_ || (ac && !ac())) return false;
    active_ += 1;
    return true;
}
void GpuPauseGate::leave() {
    std::lock_guard<std::mutex> lk(mu_);
    if (active_ > 0) active_ -= 1;
    if (active_ == 0 && paused_) ack_cv_.notify_all();
}
void GpuPauseGate::pause() {
    std::unique_lock<std::mutex> lk(mu_);
    if (shutdown_) return;
    paused_ = true;
    ack_cv_.wait(lk, [&]() { return shutdown_ || active_ == 0; });
}
void GpuPauseGate::resume() { { std::lock_guard<std::mutex> lk(mu_); paused_ = false; } cv_.notify_all(); }
void GpuPauseGate::notify_abort() { cv_.notify_all(); }
void GpuPauseGate::shutdown() { { std::lock_guard<std::mutex> lk(mu_); shutdown_ = true; paused_ = false; } cv_.notify_all(); ack_cv_.notify_all(); }
bool GpuPauseGate::is_paused() const { std::lock_guard<std::mutex> lk(mu_); return paused_; }
int32_t GpuPauseGate::active_chunks() const { std::lock_guard<std::mutex> lk(mu_); return active_; }

bool set_gpu_priority(int32_t level) {
    ensure_llama_backend_init();
    g_gpu_priority_level.store(level < 0 ? -1 : (level > 0 ? 1 : 0), std::memory_order_relaxed);
    return llama_supports_gpu_offload();
}
int32_t get_gpu_priority() { return g_gpu_priority_level.load(std::memory_order_relaxed); }
bool apply_thread_cpu_affinity(std::uintptr_t, const std::vector<int32_t> &) { return false; }

// ================================================================ Vector math (ARM64 NEON)
float l2_normalize_inplace(float * v, int32_t dim) {
    double sum_sq = 0.0; int32_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4 <= dim; i += 4) { float32x4_t x = vld1q_f32(v + i); acc = vfmaq_f32(acc, x, x); }
    sum_sq = double(vaddvq_f32(acc));
#endif
    for (; i < dim; ++i) sum_sq += double(v[i]) * double(v[i]);
    float norm = float(std::sqrt(sum_sq));
    if (norm > 0.0f) {
        float inv = 1.0f / norm; int32_t j = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t vinv = vdupq_n_f32(inv);
        for (; j + 4 <= dim; j += 4) vst1q_f32(v + j, vmulq_f32(vld1q_f32(v + j), vinv));
#endif
        for (; j < dim; ++j) v[j] *= inv;
    }
    return norm;
}

void trunc_renorm(const float * src, int32_t full_dim, float * dst, int32_t dim) {
    int32_t n = std::min(full_dim, dim);
    std::memcpy(dst, src, size_t(n) * sizeof(float));
    if (n < dim) std::memset(dst + n, 0, size_t(dim - n) * sizeof(float));
    l2_normalize_inplace(dst, dim);
}

uint16_t float_to_fp16(float f) {
    uint32_t bits = 0; std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u, mant = bits & 0x7FFFFFu;
    int32_t exp = int32_t((bits >> 23) & 0xFFu) - 112;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u; int shift = 14 - exp;
        uint32_t hm = mant >> shift, rem = mant & ((1u << shift) - 1u), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hm & 1u))) hm += 1u;
        return uint16_t(sign | hm);
    }
    if (exp >= 31) return uint16_t(sign | (exp == 143 && mant ? (0x7E00u | (mant >> 13)) : 0x7C00u));
    uint32_t hm = mant >> 13, rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) { if (++hm == 0x400u) { hm = 0; if (++exp >= 31) return uint16_t(sign | 0x7C00u); } }
    return uint16_t(sign | (uint32_t(exp) << 10) | hm);
}

float fp16_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16, exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, bits = 0;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else { exp = 113; while ((mant & 0x400u) == 0) { mant <<= 1; --exp; } bits = sign | (exp << 23) | ((mant & 0x3FFu) << 13); }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    float out = 0.0f; std::memcpy(&out, &bits, sizeof(out));
    return out;
}

void quantize_int8(const float * src, int32_t dim, int8_t * dst, uint16_t * out_scale_f16) {
    float scale = 0.0f;
    for (int32_t i = 0; i < dim; ++i) scale = std::max(scale, std::fabs(src[i]));
    if (scale == 0.0f) scale = 1.0f;
    for (int32_t i = 0; i < dim; ++i) dst[i] = int8_t(std::max(-127.0f, std::min(127.0f, std::nearbyintf((src[i] / scale) * 127.0f))));
    if (out_scale_f16) *out_scale_f16 = float_to_fp16(scale);
}

// ================================================================ LlamaTokenizer
LlamaTokenizer::LlamaTokenizer(const llama_vocab * vocab) : vocab_(vocab) {
    if (!vocab_) throw std::invalid_argument("LlamaTokenizer: null vocab");
}

std::vector<int32_t> LlamaTokenizer::encode(const std::string & text, bool add_special, bool parse_special) const {
    if (text.empty()) return {};
    int32_t cap = int32_t(text.size()) + 16;
    std::vector<int32_t> toks(cap);
    int32_t n = llama_tokenize(vocab_, text.data(), int32_t(text.size()), toks.data(), cap, add_special, parse_special);
    if (n < 0) { toks.resize(size_t(-n)); n = llama_tokenize(vocab_, text.data(), int32_t(text.size()), toks.data(), -n, add_special, parse_special); }
    if (n < 0) throw std::runtime_error("llama_tokenize failed");
    toks.resize(size_t(n));
    return toks;
}

std::string LlamaTokenizer::decode(const int32_t * ids, size_t n_ids, bool remove_special) const {
    if (!ids || n_ids == 0) return "";
    int32_t cap = int32_t(n_ids * 8 + 64);
    std::string out(size_t(cap), '\0');
    int32_t n = llama_detokenize(vocab_, ids, int32_t(n_ids), out.data(), cap, remove_special, false);
    if (n == INT32_MIN) throw std::runtime_error("llama_detokenize overflow");
    if (n < 0) { out.resize(size_t(-n + 1)); n = llama_detokenize(vocab_, ids, int32_t(n_ids), out.data(), -n + 1, remove_special, false); }
    if (n < 0) throw std::runtime_error("llama_detokenize failed");
    out.resize(size_t(n));
    return out;
}

int32_t LlamaTokenizer::count_tokens(const std::string & text) const { return int32_t(encode(text, false, false).size()); }

// ================================================================ LlamaEmbedder
LlamaEmbedder::LlamaEmbedder(const LlamaBackendConfig & cfg) : cfg_(cfg), own_model_(true) {
    ensure_llama_backend_init(); auto t0 = Clock::now();
    model_ = load_gguf_model(cfg_, "LlamaEmbedder");
    init_context(cfg_); load_ms_ = elapsed_ms(t0);
}

LlamaEmbedder::LlamaEmbedder(llama_model * borrowed, const LlamaBackendConfig & cfg) : cfg_(cfg), model_(borrowed), own_model_(false) {
    ensure_llama_backend_init();
    if (!model_) throw std::invalid_argument("LlamaEmbedder: null borrowed model");
    auto t0 = Clock::now(); init_context(cfg_); load_ms_ = elapsed_ms(t0);
}

void LlamaEmbedder::init_context(const LlamaBackendConfig & cfg) {
    llama_context_params cp = llama_context_default_params();
    const int32_t min_ctx = std::max(512, cfg.max_len > 0 ? cfg.max_len : 512);
    const int32_t eff_ctx = cfg.n_ctx > 0 ? std::max(min_ctx, cfg.n_ctx) : min_ctx;
    cp.embeddings = true; cp.pooling_type = LLAMA_POOLING_TYPE_LAST; cp.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL; cp.kv_unified = true;
    cp.n_ctx = cp.n_batch = uint32_t(eff_ctx);
    cp.n_ubatch = uint32_t(std::min(eff_ctx, cfg.n_ubatch > 0 ? std::max(512, cfg.n_ubatch) : 512));
    cp.n_seq_max = 17;  // seq 0 persistent query prefix, 1..16 batch slots
    cp.n_threads = resolve_threads(cfg.n_threads);
    cp.n_threads_batch = resolve_threads(cfg.n_threads_batch > 0 ? cfg.n_threads_batch : cfg.n_threads);
    cp.flash_attn_type = (cfg.n_gpu_layers > 0 && cfg.flash_attn) ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.offload_kqv = cp.op_offload = (cfg.n_gpu_layers > 0);
    cp.no_perf = true;

    ctx_ = llama_init_from_model(model_, cp);
    if (!ctx_) { if (own_model_ && model_) { llama_model_free(model_); model_ = nullptr; } throw std::runtime_error("LlamaEmbedder: failed to create llama_context"); }
    batch_ = llama_batch_ext_init(ctx_);
    full_dim_ = llama_model_n_embd_out(model_);
    const llama_vocab * v = llama_model_get_vocab(model_);
    eos_id_ = llama_vocab_get_add_eos(v) ? llama_vocab_eos(v) : -1;
    q_prefix_ids_ = LlamaTokenizer(v).encode(std::string("Instruct: ") + kEmbedQueryTask + "\nQuery:", false, false);
    if (cfg.n_gpu_layers > 0 && cfg.prewarm) {
        ensure_query_prefix_locked();
    }
}

LlamaEmbedder::~LlamaEmbedder() { if (batch_) llama_batch_ext_free(batch_); if (ctx_) llama_free(ctx_); if (own_model_ && model_) llama_model_free(model_); }
const llama_vocab * LlamaEmbedder::vocab() const { return llama_model_get_vocab(model_); }
void LlamaEmbedder::clear_cache() { std::lock_guard<std::mutex> lk(mu_); cache_.clear(); cache_order_.clear(); }
double LlamaEmbedder::prewarm() {
    std::lock_guard<std::mutex> lk(mu_);
    if (q_prefix_warm_ || q_prefix_ids_.empty()) return 0.0;
    auto t0 = Clock::now();
    ensure_query_prefix_locked();
    return elapsed_ms(t0);
}
double LlamaEmbedder::keep_warm_ping() {
    std::lock_guard<std::mutex> lk(mu_);
    auto t0 = Clock::now();
    ensure_query_prefix_locked();
    llama_memory_t mem = llama_get_memory(ctx_);
    int32_t tok = eos_id_ >= 0 ? eos_id_ : (!q_prefix_ids_.empty() ? q_prefix_ids_.back() : 0);
    llama_memory_seq_rm(mem, 1, -1, -1);
    llama_batch_ext_clear(batch_);
    add_seq_tokens(batch_, 1, &tok, 1, 0);
    int32_t rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_);
    llama_memory_seq_rm(mem, 1, -1, -1);
    if (rc != 0) throw std::runtime_error("LlamaEmbedder: keep_warm_ping decode failed");
    return elapsed_ms(t0);
}
void LlamaEmbedder::set_threads(int32_t nt, int32_t ntb) { std::lock_guard<std::mutex> lk(mu_); llama_set_n_threads(ctx_, resolve_threads(nt), resolve_threads(ntb)); }
bool LlamaEmbedder::set_cpu_affinity(const std::vector<int32_t> &, int32_t nt) { if (nt > 0) set_threads(nt, nt); return true; }

std::vector<int32_t> LlamaEmbedder::tokenize_for_embed(const std::string & text) const {
    auto toks = LlamaTokenizer(llama_model_get_vocab(model_)).encode(text, false, false);
    int32_t ml = std::max(8, cfg_.max_len);
    if (eos_id_ >= 0) { if (int32_t(toks.size()) > ml - 1) toks.resize(size_t(ml - 1)); toks.push_back(eos_id_); }
    else if (int32_t(toks.size()) > ml) toks.resize(size_t(ml));
    if (toks.empty() && eos_id_ >= 0) toks.push_back(eos_id_);
    return toks;
}

void LlamaEmbedder::ensure_query_prefix_locked() {
    if (q_prefix_warm_ || q_prefix_ids_.empty()) return;
    llama_memory_clear(llama_get_memory(ctx_), false);
    llama_batch_ext_clear(batch_);
    add_seq_tokens(batch_, 0, q_prefix_ids_.data(), q_prefix_ids_.size(), 0, false);
    if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) == 0) q_prefix_warm_ = true;
}

std::vector<float> LlamaEmbedder::embed_full(
    const std::vector<std::string> & texts, bool is_query, GpuPauseGate * gate, const std::function<bool()> & ac
) {
    if (texts.empty()) return {};
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<float> out(texts.size() * size_t(full_dim_), 0.0f);
    std::vector<size_t> miss_idx; std::vector<std::string> miss_keys;
    miss_idx.reserve(texts.size());

    if (cfg_.mem_cache) {
        for (size_t i = 0; i < texts.size(); ++i) {
            std::string ck; ck.reserve(texts[i].size() + 2); ck.push_back(is_query ? 'q' : 'd'); ck.push_back('\0'); ck += texts[i];
            if (auto it = cache_.find(ck); it != cache_.end()) std::memcpy(out.data() + i * size_t(full_dim_), it->second.data(), size_t(full_dim_) * sizeof(float));
            else { miss_idx.push_back(i); miss_keys.push_back(std::move(ck)); }
        }
        if (miss_idx.empty()) return out;
    } else {
        for (size_t i = 0; i < texts.size(); ++i) miss_idx.push_back(i);
    }

    llama_memory_t mem = llama_get_memory(ctx_);
    const int32_t max_toks = int32_t(llama_n_ubatch(ctx_));

    // Fast path: single query with persistent seq-0 KV prefix reuse (~18 static tokens skipped)
    if (is_query && miss_idx.size() == 1 && !q_prefix_ids_.empty()) {
        auto full_toks = tokenize_for_embed(std::string("Instruct: ") + kEmbedQueryTask + "\nQuery:" + texts[miss_idx[0]]);
        if (full_toks.size() > q_prefix_ids_.size() &&
            std::equal(q_prefix_ids_.begin(), q_prefix_ids_.end(), full_toks.begin()) &&
            int32_t(full_toks.size()) <= int32_t(llama_n_ctx(ctx_)) - 16) {
            ScopedGpuChunk guard(gate, ac);
            ensure_query_prefix_locked();
            if (q_prefix_warm_) {
                const int32_t P = int32_t(q_prefix_ids_.size());
                llama_memory_seq_rm(mem, 1, -1, -1);
                llama_memory_seq_cp(mem, 0, 1, 0, P);
                llama_batch_ext_clear(batch_);
                add_seq_tokens(batch_, 1, full_toks.data() + P, full_toks.size() - size_t(P), P);
                if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) throw std::runtime_error("LlamaEmbedder: query prefix-reuse decode failed");
                const float * emb = llama_get_embeddings_seq(ctx_, 1);
                if (!emb) throw std::runtime_error("LlamaEmbedder: null query embedding");
                float * dst = out.data() + miss_idx[0] * size_t(full_dim_);
                std::memcpy(dst, emb, size_t(full_dim_) * sizeof(float));
                l2_normalize_inplace(dst, full_dim_);
                llama_memory_seq_rm(mem, 1, -1, -1);
                if (cfg_.mem_cache) cache_put(cache_, cache_order_, kMaxCacheEntries, std::move(miss_keys[0]), std::vector<float>(dst, dst + full_dim_));
                return out;
            }
        }
    }

    std::vector<std::vector<int32_t>> seqs; seqs.reserve(miss_idx.size());
    for (size_t mi : miss_idx)
        seqs.push_back(tokenize_for_embed(is_query ? (std::string("Instruct: ") + kEmbedQueryTask + "\nQuery:" + texts[mi]) : texts[mi]));

    const int32_t max_seqs = 16;
    const int32_t ctx_lim = int32_t(llama_n_ctx(ctx_)) - (q_prefix_warm_ ? int32_t(q_prefix_ids_.size()) + 16 : 0);
    for (size_t idx = 0; idx < seqs.size();) {
        ScopedGpuChunk guard(gate, ac);
        if (q_prefix_warm_) for (int32_t s = 1; s <= max_seqs; ++s) llama_memory_seq_rm(mem, s, -1, -1);
        else llama_memory_clear(mem, false);
        llama_batch_ext_clear(batch_);

        int32_t cur_seqs = 0, cur_toks = 0;
        std::vector<size_t> batch_m;
        while (idx < seqs.size() && cur_seqs < max_seqs) {
            int32_t len = int32_t(seqs[idx].size());
            if (cur_seqs > 0 && (cur_toks + len > max_toks || cur_toks + len > ctx_lim)) break;
            add_seq_tokens(batch_, cur_seqs + 1, seqs[idx].data(), seqs[idx].size(), 0);
            batch_m.push_back(idx); cur_seqs += 1; cur_toks += len; idx += 1;
        }
        if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) throw std::runtime_error("LlamaEmbedder: llama_process failed");
        for (int32_t s = 0; s < cur_seqs; ++s) {
            const float * emb = llama_get_embeddings_seq(ctx_, s + 1);
            if (!emb) throw std::runtime_error("LlamaEmbedder: null sequence embedding");
            const size_t bm = batch_m[size_t(s)];
            float * dst = out.data() + miss_idx[bm] * size_t(full_dim_);
            std::memcpy(dst, emb, size_t(full_dim_) * sizeof(float));
            l2_normalize_inplace(dst, full_dim_);
            if (cfg_.mem_cache) cache_put(cache_, cache_order_, kMaxCacheEntries, std::move(miss_keys[bm]), std::vector<float>(dst, dst + full_dim_));
        }
    }
    return out;
}

std::vector<float> LlamaEmbedder::embed_docs(const std::vector<std::string> & texts, int32_t dim, GpuPauseGate * g, const std::function<bool()> & ac) {
    if (texts.empty()) return {};
    auto full = embed_full(texts, false, g, ac);
    if (dim <= 0 || dim == full_dim_) return full;
    std::vector<float> out(texts.size() * size_t(dim), 0.0f);
    for (size_t i = 0; i < texts.size(); ++i) trunc_renorm(full.data() + i * size_t(full_dim_), full_dim_, out.data() + i * size_t(dim), dim);
    return out;
}

std::vector<float> LlamaEmbedder::embed_query(const std::string & text, int32_t dim, GpuPauseGate * g, const std::function<bool()> & ac) {
    auto full = embed_full({text}, true, g, ac);
    if (dim <= 0 || dim == full_dim_) return full;
    std::vector<float> out(size_t(dim), 0.0f);
    trunc_renorm(full.data(), full_dim_, out.data(), dim);
    return out;
}

// ================================================================ LlamaReranker
LlamaReranker::LlamaReranker(const LlamaBackendConfig & cfg) : cfg_(cfg), own_model_(true) {
    ensure_llama_backend_init(); auto t0 = Clock::now();
    model_ = load_gguf_model(cfg_, "LlamaReranker");
    init_context(cfg_); load_ms_ = elapsed_ms(t0);
}

LlamaReranker::LlamaReranker(llama_model * borrowed, const LlamaBackendConfig & cfg) : cfg_(cfg), model_(borrowed), own_model_(false) {
    ensure_llama_backend_init();
    if (!model_) throw std::invalid_argument("LlamaReranker: null borrowed model");
    auto t0 = Clock::now(); init_context(cfg_); load_ms_ = elapsed_ms(t0);
}

void LlamaReranker::init_context(const LlamaBackendConfig & cfg) {
    chunk_size_ = std::max(1, std::min(32, cfg.chunk_size > 0 ? cfg.chunk_size : 8));
    max_len_ = std::max(256, cfg.max_len > 0 ? cfg.max_len : 1024);
    const int32_t min_ctx = std::max(max_len_, (chunk_size_ + 1) * 64 + 192);
    const int32_t n_ctx = cfg.n_ctx > 0 ? std::max(min_ctx, cfg.n_ctx) : min_ctx;
    const int32_t n_ubatch = std::min(n_ctx, cfg.n_ubatch > 0 ? std::max(512, cfg.n_ubatch) : std::max(512, chunk_size_ * 48));

    llama_context_params cp = llama_context_default_params();
    cp.embeddings = true; cp.pooling_type = LLAMA_POOLING_TYPE_RANK; cp.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL; cp.kv_unified = true;
    cp.n_ctx = uint32_t(n_ctx); cp.n_ubatch = uint32_t(n_ubatch);
    cp.n_batch = uint32_t(std::max(n_ubatch, cfg.n_batch > 0 ? std::min(n_ctx, cfg.n_batch) : n_ctx));
    cp.n_seq_max = uint32_t(chunk_size_ + 1);
    cp.n_threads = resolve_threads(cfg.n_threads);
    cp.n_threads_batch = resolve_threads(cfg.n_threads_batch > 0 ? cfg.n_threads_batch : cfg.n_threads);
    cp.flash_attn_type = (cfg.n_gpu_layers > 0 && cfg.flash_attn) ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.offload_kqv = cp.op_offload = (cfg.n_gpu_layers > 0);
    cp.no_perf = true;

    ctx_ = llama_init_from_model(model_, cp);
    if (!ctx_) { if (own_model_ && model_) { llama_model_free(model_); model_ = nullptr; } throw std::runtime_error("LlamaReranker: failed to create llama_context"); }
    batch_ = llama_batch_ext_init(ctx_);
    prefix_ids_ = tokenize_raw(kRerankPrefix, true);
    suffix_ids_ = tokenize_raw(kRerankSuffix, true);
    if (cfg.n_gpu_layers > 0 && cfg.prewarm) {
        auto ins_ids = tokenize_raw(std::string("<Instruct>: ") + kRerankDefaultInstruction + "\n<Query>:", false);
        std::vector<int32_t> p_ids;
        p_ids.reserve(prefix_ids_.size() + ins_ids.size());
        p_ids.insert(p_ids.end(), prefix_ids_.begin(), prefix_ids_.end());
        p_ids.insert(p_ids.end(), ins_ids.begin(), ins_ids.end());
        if (!p_ids.empty() && int32_t(p_ids.size()) <= int32_t(llama_n_ubatch(ctx_))) {
            llama_memory_clear(llama_get_memory(ctx_), false);
            llama_batch_ext_clear(batch_);
            add_seq_tokens(batch_, 0, p_ids.data(), p_ids.size(), 0, false);
            if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) == 0) cached_prefix_ids_ = std::move(p_ids);
            else llama_memory_clear(llama_get_memory(ctx_), false);
        }
    }
}

LlamaReranker::~LlamaReranker() { if (batch_) llama_batch_ext_free(batch_); if (ctx_) llama_free(ctx_); if (own_model_ && model_) llama_model_free(model_); }
void LlamaReranker::clear_cache() { std::lock_guard<std::mutex> lk(mu_); cache_.clear(); cache_order_.clear(); doc_tail_cache_.clear(); doc_tail_order_.clear(); }
double LlamaReranker::prewarm(const std::string & instruction) {
    std::lock_guard<std::mutex> lk(mu_);
    auto ins_ids = tokenize_raw(std::string("<Instruct>: ") + instruction + "\n<Query>:", false);
    std::vector<int32_t> p_ids;
    p_ids.reserve(prefix_ids_.size() + ins_ids.size());
    p_ids.insert(p_ids.end(), prefix_ids_.begin(), prefix_ids_.end());
    p_ids.insert(p_ids.end(), ins_ids.begin(), ins_ids.end());
    if (p_ids.empty() || int32_t(p_ids.size()) > int32_t(llama_n_ubatch(ctx_))) return 0.0;
    if (cached_prefix_ids_.size() >= p_ids.size() &&
        std::equal(p_ids.begin(), p_ids.end(), cached_prefix_ids_.begin())) {
        return 0.0;
    }
    auto t0 = Clock::now();
    llama_memory_t mem = llama_get_memory(ctx_);
    llama_memory_clear(mem, false);
    cached_prefix_ids_.clear();
    llama_batch_ext_clear(batch_);
    add_seq_tokens(batch_, 0, p_ids.data(), p_ids.size(), 0, false);
    if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) {
        llama_memory_clear(mem, false);
        throw std::runtime_error("LlamaReranker: prewarm decode failed");
    }
    cached_prefix_ids_ = std::move(p_ids);
    return elapsed_ms(t0);
}
void LlamaReranker::set_threads(int32_t nt, int32_t ntb) { std::lock_guard<std::mutex> lk(mu_); llama_set_n_threads(ctx_, resolve_threads(nt), resolve_threads(ntb)); }
bool LlamaReranker::set_cpu_affinity(const std::vector<int32_t> &, int32_t nt) { if (nt > 0) set_threads(nt, nt); return true; }
std::vector<int32_t> LlamaReranker::tokenize_raw(const std::string & text, bool ps) const { return LlamaTokenizer(llama_model_get_vocab(model_)).encode(text, false, ps); }

std::vector<float> LlamaReranker::score_shared_prefix(
    const std::vector<int32_t> & p_ids, const std::vector<std::vector<int32_t>> & tails,
    const PauseCheckFn & pc, GpuPauseGate * gate
) {
    llama_memory_t mem = llama_get_memory(ctx_);
    auto reset_kv_and_cache = [&]() { cached_prefix_ids_.clear(); llama_memory_clear(mem, false); };
    const int32_t P = int32_t(p_ids.size()), max_bt = int32_t(llama_n_ubatch(ctx_)), max_ct = int32_t(llama_n_ctx(ctx_));
    int32_t lcp = 0; const int32_t prev_p = int32_t(cached_prefix_ids_.size());
    while (lcp < P && lcp < prev_p && p_ids[size_t(lcp)] == cached_prefix_ids_[size_t(lcp)]) ++lcp;

    // Fused 1-pass Metal rerank governed by calibrated roofline crossover:
    // On Apple Silicon Metal, a 2nd GPU pass costs ~11-15ms dispatch overhead while recomputing
    // 1 extra query token in a fused 1-pass costs ~0.12ms.
    constexpr int64_t kFusedMaxExtraTokens = 96;
    const int32_t B_all = int32_t(tails.size()), q_diff = P - lcp;
    int32_t total_tail = 0; for (const auto & t : tails) total_tail += int32_t(t.size());
    const int64_t extra_q_toks = int64_t(B_all - 1) * int64_t(q_diff);
    if (lcp >= 40 && q_diff > 0 && B_all <= chunk_size_ &&
        extra_q_toks <= kFusedMaxExtraTokens &&
        total_tail + B_all * q_diff <= std::min(max_bt, max_ct - lcp - 16)) {
        ScopedGpuChunk guard(gate, pc);
        if (prev_p > lcp) { llama_memory_seq_rm(mem, 0, lcp, -1); cached_prefix_ids_.resize(size_t(lcp)); }
        for (int32_t c = 1; c <= chunk_size_; ++c) llama_memory_seq_rm(mem, c, -1, -1);
        for (int32_t c = 0; c < B_all; ++c) llama_memory_seq_cp(mem, 0, c + 1, 0, lcp);
        llama_batch_ext_clear(batch_);
        for (int32_t c = 0; c < B_all; ++c) {
            add_seq_tokens(batch_, c + 1, p_ids.data() + lcp, size_t(q_diff), lcp, false);
            add_seq_tokens(batch_, c + 1, tails[size_t(c)].data(), tails[size_t(c)].size(), P, true);
        }
        if (int32_t rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_); rc != 0) {
            reset_kv_and_cache();
            throw std::runtime_error("LlamaReranker: fused decode failed rc=" + std::to_string(rc));
        }
        std::vector<float> out(tails.size(), 0.0f);
        for (int32_t c = 0; c < B_all; ++c) {
            const float * pr = llama_get_embeddings_seq(ctx_, c + 1);
            if (!pr) { reset_kv_and_cache(); throw std::runtime_error("LlamaReranker: null fused rank output"); }
            out[size_t(c)] = pr[0];
        }
        // Promote seq 1's newly computed [lcp, P) query KV into seq 0 (metadata-only bitmask op)
        llama_memory_seq_cp(mem, 1, 0, lcp, P);
        cached_prefix_ids_ = p_ids;
        for (int32_t c = 0; c < B_all; ++c) llama_memory_seq_rm(mem, c + 1, -1, -1);
        return out;
    }

    if (lcp < P || prev_p != P) {
        ScopedGpuChunk guard(gate, pc);
        if (lcp == 0) llama_memory_clear(mem, false);
        else { llama_memory_seq_rm(mem, 0, lcp, -1); for (int32_t c = 1; c <= chunk_size_; ++c) llama_memory_seq_rm(mem, c, -1, -1); }
        if (lcp < P) {
            llama_batch_ext_clear(batch_);
            add_seq_tokens(batch_, 0, p_ids.data() + lcp, size_t(P - lcp), lcp, false);
            if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) {
                reset_kv_and_cache();
                throw std::runtime_error("LlamaReranker: prefix decode failed");
            }
        }
        cached_prefix_ids_ = p_ids;
    }

    std::vector<size_t> order(tails.size());
    for (size_t i = 0; i < tails.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return tails[a].size() < tails[b].size(); });

    std::vector<float> out(tails.size(), 0.0f);
    for (size_t idx = 0; idx < order.size();) {
        ScopedGpuChunk guard(gate, pc);
        const int32_t kv_avail = max_ct - P - 16;
        int32_t B = 0, tsum = 0;
        while (idx + size_t(B) < order.size() && B < chunk_size_) {
            int32_t tl = int32_t(tails[order[idx + size_t(B)]].size());
            if (B > 0 && (tsum + tl > max_bt || tsum + tl > kv_avail)) break;
            tsum += tl; B += 1;
        }
        for (int32_t c = 0; c < B; ++c) llama_memory_seq_cp(mem, 0, c + 1, 0, P);
        llama_batch_ext_clear(batch_);
        for (int32_t c = 0; c < B; ++c) {
            const auto & tail = tails[order[idx + size_t(c)]];
            add_seq_tokens(batch_, c + 1, tail.data(), tail.size(), P);
        }
        if (int32_t rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_); rc != 0) {
            reset_kv_and_cache();
            throw std::runtime_error("LlamaReranker: tail decode failed rc=" + std::to_string(rc));
        }
        for (int32_t c = 0; c < B; ++c) {
            const float * pr = llama_get_embeddings_seq(ctx_, c + 1);
            if (!pr) { reset_kv_and_cache(); throw std::runtime_error("LlamaReranker: null rank output"); }
            out[order[idx + size_t(c)]] = pr[0];
            llama_memory_seq_rm(mem, c + 1, -1, -1);
        }
        idx += size_t(B);
    }
    return out;
}

std::vector<float> LlamaReranker::score_full_fallback(
    const std::string & q, const std::vector<std::string> & docs, const std::string & ins,
    const PauseCheckFn & pc, GpuPauseGate * gate
) {
    cached_prefix_ids_.clear();
    llama_memory_t mem = llama_get_memory(ctx_);
    const int32_t cap = std::max(16, max_len_ - int32_t(prefix_ids_.size() + suffix_ids_.size()));
    std::vector<float> out(docs.size(), 0.0f);
    for (size_t i = 0; i < docs.size(); ++i) {
        ScopedGpuChunk guard(gate, pc);
        auto body = tokenize_raw(rerank_body_str(ins, q, docs[i]), false);
        if (int32_t(body.size()) > cap) body.resize(size_t(cap));
        std::vector<int32_t> full; full.reserve(prefix_ids_.size() + body.size() + suffix_ids_.size());
        full.insert(full.end(), prefix_ids_.begin(), prefix_ids_.end());
        full.insert(full.end(), body.begin(), body.end());
        full.insert(full.end(), suffix_ids_.begin(), suffix_ids_.end());
        llama_memory_clear(mem, false);
        llama_batch_ext_clear(batch_);
        add_seq_tokens(batch_, 0, full.data(), full.size(), 0);
        if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) throw std::runtime_error("LlamaReranker: fallback decode failed");
        const float * pr = llama_get_embeddings_seq(ctx_, 0);
        if (!pr) throw std::runtime_error("LlamaReranker: null fallback rank output");
        out[i] = pr[0];
    }
    return out;
}

std::vector<float> LlamaReranker::score(
    const std::string & q, const std::vector<std::string> & docs, const std::string & ins,
    const PauseCheckFn & pc, GpuPauseGate * gate
) {
    if (docs.empty()) return {};
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<float> out(docs.size(), 0.0f);
    std::vector<size_t> miss_idx; std::vector<std::string> miss_docs, miss_keys;
    miss_idx.reserve(docs.size()); miss_docs.reserve(docs.size());

    if (cfg_.mem_cache) {
        for (size_t i = 0; i < docs.size(); ++i) {
            std::string ck; ck.reserve(ins.size() + q.size() + docs[i].size() + 2);
            ck += ins; ck.push_back('\0'); ck += q; ck.push_back('\0'); ck += docs[i];
            if (auto it = cache_.find(ck); it != cache_.end()) out[i] = it->second;
            else { miss_idx.push_back(i); miss_docs.push_back(docs[i]); miss_keys.push_back(std::move(ck)); }
        }
        if (miss_idx.empty()) return out;
    } else {
        for (size_t i = 0; i < docs.size(); ++i) miss_idx.push_back(i);
        miss_docs = docs;
    }

    auto head_ids = tokenize_raw(rerank_head_str(ins, q), false);
    std::vector<std::vector<int32_t>> tails; tails.reserve(miss_docs.size());
    bool can_share = !head_ids.empty(); int32_t max_tail = 0;
    if (can_share) {
        for (const auto & d : miss_docs) {
            auto dit = doc_tail_cache_.find(d);
            if (dit != doc_tail_cache_.end()) {
                max_tail = std::max(max_tail, int32_t(dit->second.size()));
                tails.push_back(dit->second);
            } else {
                auto d_toks = tokenize_raw(" " + d, false);
                if (d_toks.empty()) { can_share = false; break; }
                std::vector<int32_t> tail; tail.reserve(d_toks.size() + suffix_ids_.size());
                tail.insert(tail.end(), d_toks.begin(), d_toks.end());
                tail.insert(tail.end(), suffix_ids_.begin(), suffix_ids_.end());
                max_tail = std::max(max_tail, int32_t(tail.size()));
                cache_put(doc_tail_cache_, doc_tail_order_, kMaxDocTailCacheEntries, d, tail);
                tails.push_back(std::move(tail));
            }
        }
    }

    const int32_t P = int32_t(prefix_ids_.size() + head_ids.size());
    std::vector<float> got;
    if (!can_share || P + max_tail > max_len_) {
        got = score_full_fallback(q, miss_docs, ins, pc, gate);
    } else {
        std::vector<int32_t> p_ids; p_ids.reserve(size_t(P));
        p_ids.insert(p_ids.end(), prefix_ids_.begin(), prefix_ids_.end());
        p_ids.insert(p_ids.end(), head_ids.begin(), head_ids.end());
        got = score_shared_prefix(p_ids, tails, pc, gate);
    }
    for (size_t k = 0; k < miss_idx.size(); ++k) {
        out[miss_idx[k]] = got[k];
        if (cfg_.mem_cache) cache_put(cache_, cache_order_, kMaxCacheEntries, std::move(miss_keys[k]), got[k]);
    }
    return out;
}

}  // namespace mk
