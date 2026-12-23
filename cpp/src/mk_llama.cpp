#include "mk_llama.hpp"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#elif defined(__linux__)
#  include <dlfcn.h>
#  include <pthread.h>
#  include <sched.h>
#elif defined(__APPLE__)
#  include <dlfcn.h>
#  include <pthread.h>
#  include <sys/sysctl.h>
#endif

namespace mk {

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void quiet_log_cb(enum ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

int32_t resolve_threads(int32_t req) {
    if (req > 0) return req;
#ifdef __APPLE__
    // On Apple Silicon, using performance cores avoids E-core synchronization stalls and lowers CPU draw.
    int32_t perf_cores = 0;
    size_t sz = sizeof(perf_cores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &perf_cores, &sz, nullptr, 0) == 0 && perf_cores > 0) {
        return perf_cores;
    }
#endif
    int32_t hc = static_cast<int32_t>(std::thread::hardware_concurrency());
    if (hc <= 0) return 4;
    return std::max(1, hc);
}

std::string rerank_body_str(const std::string & ins, const std::string & query, const std::string & doc) {
    std::string s;
    s.reserve(ins.size() + query.size() + doc.size() + 48);
    s += "<Instruct>: ";
    s += ins;
    s += "\n<Query>: ";
    s += query;
    s += "\n<Document>: ";
    s += doc;
    return s;
}

std::string rerank_head_str(const std::string & ins, const std::string & query) {
    std::string s;
    s.reserve(ins.size() + query.size() + 40);
    s += "<Instruct>: ";
    s += ins;
    s += "\n<Query>: ";
    s += query;
    s += "\n<Document>:";
    return s;
}

}  // namespace

void ensure_llama_backend_init() {
    static std::once_flag once;
    std::call_once(once, []() {
        const char * verbose = std::getenv("MEMKERNEL_LLAMA_VERBOSE");
        if (!verbose || std::strcmp(verbose, "1") != 0) {
            llama_log_set(quiet_log_cb, nullptr);
        }
        llama_backend_init();
    });
}

GpuMemInfo query_gpu_mem_info() {
    ensure_llama_backend_init();
    GpuMemInfo info;
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        return info;
    }
    size_t free_b = 0;
    size_t total_b = 0;
    ggml_backend_dev_memory(dev, &free_b, &total_b);
    info.available = true;
    const char * nm = ggml_backend_dev_name(dev);
    info.device_name = nm ? nm : "GPU";
    info.free_mb = static_cast<double>(free_b) / (1024.0 * 1024.0);
    info.total_mb = static_cast<double>(total_b) / (1024.0 * 1024.0);
    info.used_mb = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
    return info;
}

// ================================================================ GpuPauseGate
bool GpuPauseGate::enter(const std::function<bool()> & abort_check) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&]() {
        if (shutdown_) return true;
        if (abort_check && !abort_check()) return true;
        return !paused_;
    });
    if (shutdown_ || (abort_check && !abort_check())) {
        return false;
    }
    active_ += 1;
    return true;
}

void GpuPauseGate::leave() {
    std::lock_guard<std::mutex> lk(mu_);
    if (active_ > 0) active_ -= 1;
    if (active_ == 0 && paused_) {
        ack_cv_.notify_all();
    }
}

void GpuPauseGate::pause() {
    std::unique_lock<std::mutex> lk(mu_);
    if (shutdown_) return;
    paused_ = true;
    ack_cv_.wait(lk, [&]() { return shutdown_ || active_ == 0; });
}

void GpuPauseGate::resume() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        paused_ = false;
    }
    cv_.notify_all();
}

void GpuPauseGate::notify_abort() {
    cv_.notify_all();
}

void GpuPauseGate::shutdown() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        shutdown_ = true;
        paused_ = false;
    }
    cv_.notify_all();
    ack_cv_.notify_all();
}

bool GpuPauseGate::is_paused() const {
    std::lock_guard<std::mutex> lk(mu_);
    return paused_;
}

int32_t GpuPauseGate::active_chunks() const {
    std::lock_guard<std::mutex> lk(mu_);
    return active_;
}

namespace {

struct ScopedGpuChunk {
    GpuPauseGate * gate = nullptr;
    bool entered = false;

    ScopedGpuChunk(GpuPauseGate * g, const std::function<bool()> & abort_check) : gate(g) {
        if (gate) {
            if (!gate->enter(abort_check)) {
                throw std::runtime_error("MemKernel: aborted by pause_check");
            }
            entered = true;
        } else if (abort_check && !abort_check()) {
            throw std::runtime_error("MemKernel: aborted by pause_check");
        }
    }
    ~ScopedGpuChunk() {
        if (entered && gate) {
            gate->leave();
        }
    }
    ScopedGpuChunk(const ScopedGpuChunk &) = delete;
    ScopedGpuChunk & operator=(const ScopedGpuChunk &) = delete;
};

std::atomic<int32_t> g_gpu_priority_level{0};

using TpNewFn = struct ggml_threadpool * (*)(struct ggml_threadpool_params *);
using TpFreeFn = void (*)(struct ggml_threadpool *);

#ifdef _WIN32
constexpr const char * kGgmlCpuLib  = "ggml-cpu.dll";
#elif defined(__APPLE__)
constexpr const char * kGgmlCpuLib  = "libggml-cpu.dylib";
#else
constexpr const char * kGgmlCpuLib  = "libggml-cpu.so";
#endif

void * resolve_sym_optional(const char * lib_name, const char * sym_name) {
#ifdef _WIN32
    if (!lib_name || !sym_name) return nullptr;
    HMODULE h = GetModuleHandleA(lib_name);
    if (!h) {
        h = LoadLibraryA(lib_name);
    }
    if (!h) return nullptr;
    return reinterpret_cast<void *>(GetProcAddress(h, sym_name));
#elif defined(__linux__) || defined(__APPLE__)
    void * sym = dlsym(RTLD_DEFAULT, sym_name);
    if (sym) return sym;
    if (lib_name) {
        void * h = dlopen(lib_name, RTLD_LAZY | RTLD_NOLOAD);
        if (!h) h = dlopen(lib_name, RTLD_LAZY | RTLD_LOCAL);
        if (h) return dlsym(h, sym_name);
    }
    return nullptr;
#else
    (void)lib_name;
    (void)sym_name;
    return nullptr;
#endif
}

struct ggml_threadpool * create_pinned_threadpool(const std::vector<int32_t> & cpus, int32_t n_threads) {
    auto fn_new = reinterpret_cast<TpNewFn>(resolve_sym_optional(kGgmlCpuLib, "ggml_threadpool_new"));
    if (!fn_new) return nullptr;
    int32_t nt = n_threads > 0 ? n_threads : (!cpus.empty() ? static_cast<int32_t>(cpus.size()) : resolve_threads(0));
    struct ggml_threadpool_params params = ggml_threadpool_params_default(nt);
    if (!cpus.empty()) {
        std::memset(params.cpumask, 0, sizeof(params.cpumask));
        bool any = false;
        for (int32_t c : cpus) {
            if (c >= 0 && c < GGML_MAX_N_THREADS) {
                params.cpumask[c] = true;
                any = true;
            }
        }
        if (any) {
            params.strict_cpu = true;
        }
    }
    return fn_new(&params);
}

void destroy_pinned_threadpool(struct ggml_threadpool * tp) {
    if (!tp) return;
    auto fn_free = reinterpret_cast<TpFreeFn>(resolve_sym_optional(kGgmlCpuLib, "ggml_threadpool_free"));
    if (fn_free) fn_free(tp);
}

int32_t clamp_gpu_priority_level(int32_t priority_level) {
    return (priority_level < 0) ? -1 : ((priority_level > 0) ? 1 : 0);
}

// Apply the MemKernel priority level (-1/0/+1) to one llama.cpp context using the
// per-context hardware range API. The new llama.cpp stream-priority path caches one
// CUDA stream per priority and swaps via an event (no CUDA graph flush).
void apply_context_stream_priority(llama_context * ctx, int32_t priority_level) {
#ifdef MK_HAS_STREAM_PRIORITY
    if (!ctx) return;
    int32_t hw_prio = 0;
    int32_t least = 0;
    int32_t greatest = 0;
    if (llama_get_stream_priority_range(ctx, &least, &greatest)) {
        if (priority_level > 0) {
            hw_prio = greatest;
        } else if (priority_level < 0) {
            hw_prio = least;
        }
    }
    llama_set_stream_priority(ctx, hw_prio);
#else
    (void)ctx;
    (void)priority_level;
#endif
}

}  // namespace

bool set_gpu_priority(int32_t priority_level) {
    ensure_llama_backend_init();
    g_gpu_priority_level.store(clamp_gpu_priority_level(priority_level), std::memory_order_relaxed);
    return llama_supports_gpu_offload();
}

int32_t get_gpu_priority() {
    return g_gpu_priority_level.load(std::memory_order_relaxed);
}

bool apply_thread_cpu_affinity(std::uintptr_t native_thread_handle, const std::vector<int32_t> & cpus) {
#ifdef _WIN32
    if (cpus.empty() || native_thread_handle == 0) return false;
    DWORD_PTR mask = 0;
    const int max_bits = static_cast<int>(sizeof(DWORD_PTR) * 8);
    for (int32_t c : cpus) {
        if (c >= 0 && c < max_bits) {
            mask |= (static_cast<DWORD_PTR>(1) << c);
        }
    }
    if (mask == 0) return false;
    return SetThreadAffinityMask(reinterpret_cast<HANDLE>(native_thread_handle), mask) != 0;
#elif defined(__linux__)
    if (cpus.empty() || native_thread_handle == 0) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    bool any = false;
    for (int32_t c : cpus) {
        if (c >= 0 && c < CPU_SETSIZE) {
            CPU_SET(static_cast<size_t>(c), &set);
            any = true;
        }
    }
    if (!any) return false;
    return pthread_setaffinity_np(static_cast<pthread_t>(native_thread_handle), sizeof(cpu_set_t), &set) == 0;
#else
    (void)native_thread_handle;
    (void)cpus;
    return false;
#endif
}

float l2_normalize_inplace(float * v, int32_t dim) {
    double sum_sq = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
        double x = static_cast<double>(v[i]);
        sum_sq += x * x;
    }
    float norm = static_cast<float>(std::sqrt(sum_sq));
    if (norm > 0.0f) {
        float inv = 1.0f / norm;
        for (int32_t i = 0; i < dim; ++i) {
            v[i] *= inv;
        }
    }
    return norm;
}

void trunc_renorm(const float * src, int32_t full_dim, float * dst, int32_t dim) {
    int32_t n = std::min(full_dim, dim);
    for (int32_t i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
    for (int32_t i = n; i < dim; ++i) {
        dst[i] = 0.0f;
    }
    l2_normalize_inplace(dst, dim);
}

uint16_t float_to_fp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        int shift = 14 - exp;
        uint32_t half_m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_m & 1u))) {
            half_m += 1u;
        }
        return static_cast<uint16_t>(sign | half_m);
    }
    if (exp >= 31) {
        if (exp == 128 + 15 && mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t half_m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        half_m += 1u;
        if (half_m == 0x400u) {
            half_m = 0;
            exp += 1;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
}

float fp16_to_float(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

void quantize_int8(const float * src, int32_t dim, int8_t * dst, uint16_t * out_scale_f16) {
    float scale = 0.0f;
    for (int32_t i = 0; i < dim; ++i) {
        float a = std::fabs(src[i]);
        if (a > scale) scale = a;
    }
    if (scale == 0.0f) scale = 1.0f;
    for (int32_t i = 0; i < dim; ++i) {
        // Match NumPy `np.rint((v / scale) * 127.0)` rounding order & round-half-to-even exactly
        float r = std::nearbyintf((src[i] / scale) * 127.0f);
        if (r < -127.0f) r = -127.0f;
        if (r > 127.0f) r = 127.0f;
        dst[i] = static_cast<int8_t>(r);
    }
    if (out_scale_f16) {
        *out_scale_f16 = float_to_fp16(scale);
    }
}

// ---------------------------------------------------------------- LlamaTokenizer
LlamaTokenizer::LlamaTokenizer(const llama_vocab * vocab) : vocab_(vocab) {
    if (!vocab_) throw std::invalid_argument("LlamaTokenizer: null vocab");
}

std::vector<int32_t> LlamaTokenizer::encode(const std::string & text, bool add_special, bool parse_special) const {
    if (text.empty()) return {};
    int32_t cap = static_cast<int32_t>(text.size()) + 16;
    std::vector<int32_t> toks(cap);
    int32_t n = llama_tokenize(vocab_, text.data(), static_cast<int32_t>(text.size()),
                               toks.data(), cap, add_special, parse_special);
    if (n < 0) {
        cap = -n;
        toks.resize(cap);
        n = llama_tokenize(vocab_, text.data(), static_cast<int32_t>(text.size()),
                           toks.data(), cap, add_special, parse_special);
    }
    if (n < 0) throw std::runtime_error("llama_tokenize failed");
    toks.resize(static_cast<size_t>(n));
    return toks;
}

std::string LlamaTokenizer::decode(const int32_t * ids, size_t n_ids, bool remove_special) const {
    if (!ids || n_ids == 0) return "";
    int32_t cap = static_cast<int32_t>(n_ids * 8 + 64);
    std::string out(static_cast<size_t>(cap), '\0');
    int32_t n = llama_detokenize(vocab_, ids, static_cast<int32_t>(n_ids),
                                 out.data(), cap, remove_special, /*unparse_special=*/false);
    if (n == INT32_MIN) {
        throw std::runtime_error("llama_detokenize overflow");
    }
    if (n < 0) {
        cap = -n + 1;
        out.resize(static_cast<size_t>(cap));
        n = llama_detokenize(vocab_, ids, static_cast<int32_t>(n_ids),
                             out.data(), cap, remove_special, /*unparse_special=*/false);
    }
    if (n < 0) throw std::runtime_error("llama_detokenize failed");
    out.resize(static_cast<size_t>(n));
    return out;
}

int32_t LlamaTokenizer::count_tokens(const std::string & text) const {
    return static_cast<int32_t>(encode(text, false, false).size());
}

// ---------------------------------------------------------------- LlamaEmbedder
LlamaEmbedder::LlamaEmbedder(const LlamaBackendConfig & cfg) : cfg_(cfg), own_model_(true) {
    ensure_llama_backend_init();
    auto t0 = Clock::now();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = cfg_.n_gpu_layers;
    model_ = llama_model_load_from_file(cfg_.model_path.c_str(), mparams);
    if (!model_) {
        throw std::runtime_error("LlamaEmbedder: failed to load GGUF: " + cfg_.model_path);
    }
    init_context(cfg_);
    load_ms_ = elapsed_ms(t0);
}

LlamaEmbedder::LlamaEmbedder(llama_model * borrowed_model, const LlamaBackendConfig & cfg)
    : cfg_(cfg), model_(borrowed_model), own_model_(false) {
    ensure_llama_backend_init();
    if (!model_) throw std::invalid_argument("LlamaEmbedder: null borrowed model");
    auto t0 = Clock::now();
    init_context(cfg_);
    load_ms_ = elapsed_ms(t0);
}

void LlamaEmbedder::init_context(const LlamaBackendConfig & cfg) {
    llama_context_params cparams = llama_context_default_params();
    cparams.embeddings = true;
    cparams.pooling_type = LLAMA_POOLING_TYPE_LAST;
    cparams.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
    cparams.kv_unified = true;
    // Use compact KV cache & ubatch for embedder (max_len=512; avoids unnecessary GPU/unified RAM reservation)
    const int32_t min_ctx = std::max(512, cfg.max_len > 0 ? cfg.max_len : 512);
    int32_t eff_ctx = (cfg.n_ctx > 0) ? std::max(min_ctx, cfg.n_ctx) : min_ctx;
    int32_t eff_batch = (cfg.n_batch > 0) ? std::min(eff_ctx, std::max(min_ctx, cfg.n_batch)) : eff_ctx;
    int32_t eff_ubatch = (cfg.n_ubatch > 0) ? std::min(eff_batch, std::max(512, cfg.n_ubatch)) : eff_batch;
    cparams.n_ctx = static_cast<uint32_t>(eff_ctx);
    cparams.n_batch = static_cast<uint32_t>(eff_batch);
    cparams.n_ubatch = static_cast<uint32_t>(eff_ubatch);
    cparams.n_seq_max = 16;
    cparams.n_threads = resolve_threads(cfg.n_threads);
    cparams.n_threads_batch = resolve_threads(cfg.n_threads_batch > 0 ? cfg.n_threads_batch : cfg.n_threads);
    const bool use_fa = (cfg.n_gpu_layers > 0 && cfg.flash_attn);
    cparams.flash_attn_type = use_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (use_fa) {
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
    }
    cparams.offload_kqv = (cfg.n_gpu_layers > 0);
    cparams.op_offload = (cfg.n_gpu_layers > 0);
    cparams.no_perf = true;

    ctx_ = llama_init_from_model(model_, cparams);
    if (!ctx_) {
        if (own_model_ && model_) {
            llama_model_free(model_);
            model_ = nullptr;
        }
        throw std::runtime_error("LlamaEmbedder: failed to create llama_context");
    }
    batch_ = llama_batch_ext_init(ctx_);
    applied_priority_level_ = g_gpu_priority_level.load(std::memory_order_relaxed);
    apply_context_stream_priority(ctx_, applied_priority_level_);
    full_dim_ = llama_model_n_embd_out(model_);
    const llama_vocab * v = llama_model_get_vocab(model_);
    if (llama_vocab_get_add_eos(v)) {
        eos_id_ = llama_vocab_eos(v);
    } else {
        eos_id_ = -1;
    }
}

void LlamaEmbedder::clear_threadpool_locked() {
    if (threadpool_) {
        if (ctx_) llama_detach_threadpool(ctx_);
        destroy_pinned_threadpool(threadpool_);
        threadpool_ = nullptr;
    }
}

void LlamaEmbedder::sync_stream_priority_locked() {
    const int32_t level = g_gpu_priority_level.load(std::memory_order_relaxed);
    if (level == applied_priority_level_) return;
    apply_context_stream_priority(ctx_, level);
    applied_priority_level_ = level;
}

LlamaEmbedder::~LlamaEmbedder() {
    clear_threadpool_locked();
    if (batch_) llama_batch_ext_free(batch_);
    if (ctx_) llama_free(ctx_);
    if (own_model_ && model_) llama_model_free(model_);
}

const llama_vocab * LlamaEmbedder::vocab() const {
    return llama_model_get_vocab(model_);
}

void LlamaEmbedder::set_threads(int32_t n_threads, int32_t n_threads_batch) {
    std::lock_guard<std::mutex> lk(mu_);
    llama_set_n_threads(ctx_, resolve_threads(n_threads), resolve_threads(n_threads_batch));
}

bool LlamaEmbedder::set_cpu_affinity(const std::vector<int32_t> & cpus, int32_t n_threads) {
    std::lock_guard<std::mutex> lk(mu_);
    if (n_threads > 0) {
        llama_set_n_threads(ctx_, n_threads, n_threads);
    }
    clear_threadpool_locked();
    if (cpus.empty()) return true;
    threadpool_ = create_pinned_threadpool(cpus, n_threads);
    if (!threadpool_) return false;
    llama_attach_threadpool(ctx_, threadpool_, threadpool_);
    return true;
}

std::vector<int32_t> LlamaEmbedder::tokenize_for_embed(const std::string & text) const {
    const llama_vocab * v = llama_model_get_vocab(model_);
    int32_t cap = static_cast<int32_t>(text.size()) + 16;
    std::vector<int32_t> toks(cap);
    // Tokenize without auto-special first so truncation always preserves trailing EOS (151643) like HF tokenizer
    int32_t n = llama_tokenize(v, text.data(), static_cast<int32_t>(text.size()),
                               toks.data(), cap, /*add_special=*/false, /*parse_special=*/false);
    if (n < 0) {
        cap = -n;
        toks.resize(cap);
        n = llama_tokenize(v, text.data(), static_cast<int32_t>(text.size()),
                           toks.data(), cap, /*add_special=*/false, /*parse_special=*/false);
    }
    if (n < 0) throw std::runtime_error("LlamaEmbedder: tokenize failed");
    toks.resize(static_cast<size_t>(n));

    int32_t max_len = std::max(8, cfg_.max_len);
    if (eos_id_ >= 0) {
        if (static_cast<int32_t>(toks.size()) > max_len - 1) {
            toks.resize(static_cast<size_t>(max_len - 1));
        }
        toks.push_back(eos_id_);
    } else if (static_cast<int32_t>(toks.size()) > max_len) {
        toks.resize(static_cast<size_t>(max_len));
    }
    if (toks.empty() && eos_id_ >= 0) {
        toks.push_back(eos_id_);
    }
    return toks;
}

std::vector<float> LlamaEmbedder::embed_full(
    const std::vector<std::string> & texts,
    bool is_query,
    GpuPauseGate * gate,
    const std::function<bool()> & abort_check
) {
    if (texts.empty()) return {};
    std::lock_guard<std::mutex> lk(mu_);
    sync_stream_priority_locked();

    std::vector<std::vector<int32_t>> seqs;
    seqs.reserve(texts.size());
    for (const auto & t : texts) {
        if (is_query) {
            std::string q = std::string("Instruct: ") + kEmbedQueryTask + "\nQuery:" + t;
            seqs.push_back(tokenize_for_embed(q));
        } else {
            seqs.push_back(tokenize_for_embed(t));
        }
    }

    std::vector<float> out(texts.size() * static_cast<size_t>(full_dim_), 0.0f);
    const int32_t max_seqs = 16;
    const int32_t max_toks = static_cast<int32_t>(llama_n_ubatch(ctx_));
    llama_memory_t mem = llama_get_memory(ctx_);

    size_t idx = 0;
    const llama_token pad_tok = (eos_id_ >= 0) ? eos_id_ : 0;
    while (idx < seqs.size()) {
        ScopedGpuChunk chunk_guard(gate, abort_check);
        llama_memory_clear(mem, false);
        llama_batch_ext_clear(batch_);

        int32_t cur_seqs = 0;
        int32_t cur_toks = 0;
        std::vector<size_t> batch_orig_idx;

        if (seqs.size() == 1) {
            const int32_t real_len = static_cast<int32_t>(seqs[0].size());
            int32_t pad_len = real_len;
#if !defined(__APPLE__)
            // Right-pad to static bucket only on CUDA GPU builds so CUDA Graphs reuse across queries.
            // Apple Metal and CPU have no CUDA Graphs, so right-padding only wastes FLOPs.
            if (cfg_.n_gpu_layers > 0) {
                static constexpr int32_t kEmbBuckets[] = {32, 64, 96, 128, 192, 256, 384, 512};
                for (int32_t b : kEmbBuckets) {
                    if (real_len <= b && b <= max_toks) {
                        pad_len = b;
                        break;
                    }
                }
            }
#endif
            for (int32_t p = 0; p < pad_len; ++p) {
                llama_token tid = (p < real_len) ? seqs[0][static_cast<size_t>(p)] : pad_tok;
                int32_t bi = llama_batch_ext_add_token(batch_, /*seq_id=*/0, tid);
                if (bi < 0) throw std::runtime_error("LlamaEmbedder: llama_batch_ext_add_token failed");
                llama_pos pos = p;
                llama_batch_ext_set_pos(batch_, bi, &pos);
                // Mark ONLY the real last token as output -> prunes layer-27 FFN & ignores right-pad
                llama_batch_ext_set_output_embd(batch_, bi, p == real_len - 1);
            }
            batch_orig_idx.push_back(0);
            cur_seqs = 1;
            idx = 1;
        } else {
            while (idx < seqs.size() && cur_seqs < max_seqs) {
                int32_t len = static_cast<int32_t>(seqs[idx].size());
                if (cur_seqs > 0 && cur_toks + len > max_toks) break;
                llama_seq_id sid = cur_seqs;
                for (int32_t p = 0; p < len; ++p) {
                    int32_t bi = llama_batch_ext_add_token(batch_, sid, seqs[idx][static_cast<size_t>(p)]);
                    if (bi < 0) throw std::runtime_error("LlamaEmbedder: llama_batch_ext_add_token failed");
                    llama_pos pos = p;
                    llama_batch_ext_set_pos(batch_, bi, &pos);
                    llama_batch_ext_set_output_embd(batch_, bi, p == len - 1);
                }
                batch_orig_idx.push_back(idx);
                cur_seqs += 1;
                cur_toks += len;
                idx += 1;
            }
        }

        int32_t rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_);
        if (rc != 0) {
            throw std::runtime_error("LlamaEmbedder: llama_process failed with rc=" + std::to_string(rc));
        }
        for (int32_t s = 0; s < cur_seqs; ++s) {
            const float * emb = llama_get_embeddings_seq(ctx_, s);
            if (!emb) throw std::runtime_error("LlamaEmbedder: null sequence embedding");
            float * dst = out.data() + batch_orig_idx[static_cast<size_t>(s)] * static_cast<size_t>(full_dim_);
            std::memcpy(dst, emb, static_cast<size_t>(full_dim_) * sizeof(float));
            l2_normalize_inplace(dst, full_dim_);
        }
    }
    return out;
}

std::vector<float> LlamaEmbedder::embed_docs(
    const std::vector<std::string> & texts,
    int32_t dim,
    GpuPauseGate * gate,
    const std::function<bool()> & abort_check
) {
    if (texts.empty()) return {};
    auto full = embed_full(texts, /*is_query=*/false, gate, abort_check);
    if (dim <= 0 || dim == full_dim_) return full;
    std::vector<float> out(texts.size() * static_cast<size_t>(dim), 0.0f);
    for (size_t i = 0; i < texts.size(); ++i) {
        trunc_renorm(full.data() + i * static_cast<size_t>(full_dim_), full_dim_,
                     out.data() + i * static_cast<size_t>(dim), dim);
    }
    return out;
}

std::vector<float> LlamaEmbedder::embed_query(
    const std::string & text,
    int32_t dim,
    GpuPauseGate * gate,
    const std::function<bool()> & abort_check
) {
    auto full = embed_full({text}, /*is_query=*/true, gate, abort_check);
    if (dim <= 0 || dim == full_dim_) return full;
    std::vector<float> out(static_cast<size_t>(dim), 0.0f);
    trunc_renorm(full.data(), full_dim_, out.data(), dim);
    return out;
}

// ---------------------------------------------------------------- LlamaReranker
LlamaReranker::LlamaReranker(const LlamaBackendConfig & cfg) : cfg_(cfg), own_model_(true) {
    ensure_llama_backend_init();
    auto t0 = Clock::now();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = cfg_.n_gpu_layers;
    model_ = llama_model_load_from_file(cfg_.model_path.c_str(), mparams);
    if (!model_) {
        throw std::runtime_error("LlamaReranker: failed to load GGUF: " + cfg_.model_path);
    }
    init_context(cfg_);
    load_ms_ = elapsed_ms(t0);
}

LlamaReranker::LlamaReranker(llama_model * borrowed_model, const LlamaBackendConfig & cfg)
    : cfg_(cfg), model_(borrowed_model), own_model_(false) {
    ensure_llama_backend_init();
    if (!model_) throw std::invalid_argument("LlamaReranker: null borrowed model");
    auto t0 = Clock::now();
    init_context(cfg_);
    load_ms_ = elapsed_ms(t0);
}

void LlamaReranker::init_context(const LlamaBackendConfig & cfg) {
    chunk_size_ = std::max(1, std::min(32, cfg.chunk_size > 0 ? cfg.chunk_size : 8));
    max_len_ = std::max(256, cfg.max_len > 0 ? cfg.max_len : 1024);

    // Right-size KV cache and ubatch separately: score_shared_prefix packs tails up to llama_n_ubatch(),
    // so decoupling n_ubatch from n_ctx avoids reserving oversized GPU compute buffers.
    const int32_t min_ctx = std::max(max_len_, (chunk_size_ + 1) * 64 + 256);
    const int32_t n_ctx = (cfg.n_ctx > 0) ? std::max(min_ctx, cfg.n_ctx) : min_ctx;
    const int32_t default_ubatch = std::min(n_ctx, std::max(512, chunk_size_ * 64));
    const int32_t n_ubatch = (cfg.n_ubatch > 0)
        ? std::min(n_ctx, std::max(512, cfg.n_ubatch))
        : default_ubatch;
    const int32_t n_batch = std::max(n_ubatch, (cfg.n_batch > 0) ? std::min(n_ctx, cfg.n_batch) : n_ctx);

    llama_context_params cparams = llama_context_default_params();
    cparams.embeddings = true;
    cparams.pooling_type = LLAMA_POOLING_TYPE_RANK;
    cparams.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
    cparams.kv_unified = true;
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_batch = static_cast<uint32_t>(n_batch);
    cparams.n_ubatch = static_cast<uint32_t>(n_ubatch);
    cparams.n_seq_max = static_cast<uint32_t>(chunk_size_ + 1);  // seq 0 = prefix, 1..chunk_size = tails
    cparams.n_threads = resolve_threads(cfg.n_threads);
    cparams.n_threads_batch = resolve_threads(cfg.n_threads_batch > 0 ? cfg.n_threads_batch : cfg.n_threads);
    const bool use_fa = (cfg.n_gpu_layers > 0 && cfg.flash_attn);
    cparams.flash_attn_type = use_fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    if (use_fa) {
        cparams.type_k = GGML_TYPE_Q8_0;
        cparams.type_v = GGML_TYPE_Q8_0;
    }
    cparams.offload_kqv = (cfg.n_gpu_layers > 0);
    cparams.op_offload = (cfg.n_gpu_layers > 0);
    cparams.no_perf = true;

    ctx_ = llama_init_from_model(model_, cparams);
    if (!ctx_) {
        if (own_model_ && model_) {
            llama_model_free(model_);
            model_ = nullptr;
        }
        throw std::runtime_error("LlamaReranker: failed to create llama_context");
    }
    batch_ = llama_batch_ext_init(ctx_);
    applied_priority_level_ = g_gpu_priority_level.load(std::memory_order_relaxed);
    apply_context_stream_priority(ctx_, applied_priority_level_);

    prefix_ids_ = tokenize_raw(kRerankPrefix, /*parse_special=*/true);
    suffix_ids_ = tokenize_raw(kRerankSuffix, /*parse_special=*/true);
}

void LlamaReranker::clear_threadpool_locked() {
    if (threadpool_) {
        if (ctx_) llama_detach_threadpool(ctx_);
        destroy_pinned_threadpool(threadpool_);
        threadpool_ = nullptr;
    }
}

void LlamaReranker::sync_stream_priority_locked() {
    const int32_t level = g_gpu_priority_level.load(std::memory_order_relaxed);
    if (level == applied_priority_level_) return;
    apply_context_stream_priority(ctx_, level);
    applied_priority_level_ = level;
}

LlamaReranker::~LlamaReranker() {
    clear_threadpool_locked();
    if (batch_) llama_batch_ext_free(batch_);
    if (ctx_) llama_free(ctx_);
    if (own_model_ && model_) llama_model_free(model_);
}

void LlamaReranker::set_threads(int32_t n_threads, int32_t n_threads_batch) {
    std::lock_guard<std::mutex> lk(mu_);
    llama_set_n_threads(ctx_, resolve_threads(n_threads), resolve_threads(n_threads_batch));
}

bool LlamaReranker::set_cpu_affinity(const std::vector<int32_t> & cpus, int32_t n_threads) {
    std::lock_guard<std::mutex> lk(mu_);
    if (n_threads > 0) {
        llama_set_n_threads(ctx_, n_threads, n_threads);
    }
    clear_threadpool_locked();
    if (cpus.empty()) return true;
    threadpool_ = create_pinned_threadpool(cpus, n_threads);
    if (!threadpool_) return false;
    llama_attach_threadpool(ctx_, threadpool_, threadpool_);
    return true;
}

std::vector<int32_t> LlamaReranker::tokenize_raw(const std::string & text, bool parse_special) const {
    if (text.empty()) return {};
    const llama_vocab * v = llama_model_get_vocab(model_);
    int32_t cap = static_cast<int32_t>(text.size()) + 16;
    std::vector<int32_t> toks(cap);
    int32_t n = llama_tokenize(v, text.data(), static_cast<int32_t>(text.size()),
                               toks.data(), cap, /*add_special=*/false, parse_special);
    if (n < 0) {
        cap = -n;
        toks.resize(cap);
        n = llama_tokenize(v, text.data(), static_cast<int32_t>(text.size()),
                           toks.data(), cap, /*add_special=*/false, parse_special);
    }
    if (n < 0) throw std::runtime_error("LlamaReranker: tokenize failed");
    toks.resize(static_cast<size_t>(n));
    return toks;
}

std::vector<float> LlamaReranker::score_shared_prefix(
    const std::vector<int32_t> & p_ids,
    const std::vector<std::vector<int32_t>> & tails,
    const PauseCheckFn & pause_check,
    GpuPauseGate * gate
) {
    llama_memory_t mem = llama_get_memory(ctx_);
    const int32_t P = static_cast<int32_t>(p_ids.size());
    const int32_t max_batch_toks = static_cast<int32_t>(llama_n_ubatch(ctx_));
    const int32_t max_ctx_toks = static_cast<int32_t>(llama_n_ctx(ctx_));

    // Step 1: Prefill shared prefix ONCE into seq 0 (pos 0..P-1); mark only last token as output
    static const bool kProf = (std::getenv("MEMKERNEL_LLAMA_PROFILE") && std::strcmp(std::getenv("MEMKERNEL_LLAMA_PROFILE"), "1") == 0);
    double t_clear = 0.0;
    double t_prefix = 0.0;
    {
        ScopedGpuChunk prefix_guard(gate, pause_check);
        auto tp0 = Clock::now();
        llama_memory_clear(mem, false);
        t_clear = elapsed_ms(tp0);
        auto tp1 = Clock::now();
        llama_batch_ext_clear(batch_);
        for (int32_t p = 0; p < P; ++p) {
            int32_t bi = llama_batch_ext_add_token(batch_, /*seq_id=*/0, p_ids[static_cast<size_t>(p)]);
            if (bi < 0) throw std::runtime_error("LlamaReranker: prefix add_token failed");
            llama_pos pos = p;
            llama_batch_ext_set_pos(batch_, bi, &pos);
            llama_batch_ext_set_output_embd(batch_, bi, p == P - 1);
        }
        if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) {
            throw std::runtime_error("LlamaReranker: prefix decode failed");
        }
        t_prefix = elapsed_ms(tp1);
    }
    double t_tails_total = 0.0;
    double t_rm_total = 0.0;
    int32_t n_chunks = 0;

    // Sort tail indices by length so each chunk of B docs has balanced token count
    std::vector<size_t> order(tails.size());
    for (size_t i = 0; i < tails.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return tails[a].size() < tails[b].size();
    });

    // Step 2: Evaluate candidate tails in chunks of up to chunk_size_ via zero-copy seq_cp(0 -> 1..B)
    // Packed variable-length (zero wasted padding tokens) + explicit output_embd on last token only
    // (prunes layer-27 FFN & output_norm to B tokens instead of sum(L_c)).
    std::vector<float> out(tails.size(), 0.0f);
    size_t idx = 0;
    while (idx < order.size()) {
        ScopedGpuChunk chunk_guard(gate, pause_check);

        const int32_t kv_avail = max_ctx_toks - P - 16;
        int32_t B = 0;
        int32_t tail_tok_sum = 0;
        while (idx + static_cast<size_t>(B) < order.size() && B < chunk_size_) {
            int32_t tl = static_cast<int32_t>(tails[order[idx + static_cast<size_t>(B)]].size());
            if (B > 0 && (tail_tok_sum + tl > max_batch_toks || tail_tok_sum + tl > kv_avail)) {
                break;
            }
            tail_tok_sum += tl;
            B += 1;
        }

        auto tc0 = Clock::now();
        // Zero-copy share prefix KV cells [0, P) from seq 0 into seq 1..B
        for (int32_t c = 0; c < B; ++c) {
            llama_memory_seq_cp(mem, /*src=*/0, /*dst=*/c + 1, /*p0=*/0, /*p1=*/P);
        }

        llama_batch_ext_clear(batch_);
        for (int32_t c = 0; c < B; ++c) {
            const auto & tail = tails[order[idx + static_cast<size_t>(c)]];
            const int32_t real_len = static_cast<int32_t>(tail.size());
            const llama_seq_id sid = c + 1;
            for (int32_t j = 0; j < real_len; ++j) {
                int32_t bi = llama_batch_ext_add_token(batch_, sid, tail[static_cast<size_t>(j)]);
                if (bi < 0) throw std::runtime_error("LlamaReranker: tail add_token failed");
                llama_pos pos = P + static_cast<llama_pos>(j);
                llama_batch_ext_set_pos(batch_, bi, &pos);
                llama_batch_ext_set_output_embd(batch_, bi, j == real_len - 1);
            }
        }

        int32_t rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_);
        if (rc != 0) {
            throw std::runtime_error("LlamaReranker: tail decode failed rc=" + std::to_string(rc));
        }
        t_tails_total += elapsed_ms(tc0);

        for (int32_t c = 0; c < B; ++c) {
            const float * probs = llama_get_embeddings_seq(ctx_, c + 1);
            if (!probs) throw std::runtime_error("LlamaReranker: null rank output for seq");
            // cls.output.weight rows are [yes, no]; llama-graph.cpp applies softmax -> probs[0] = P(yes)
            out[order[idx + static_cast<size_t>(c)]] = probs[0];
        }

        auto tr0 = Clock::now();
        // Remove tail sequences (1..B) while preserving shared prefix cells owned by seq 0
        for (int32_t c = 0; c < B; ++c) {
            llama_memory_seq_rm(mem, c + 1, -1, -1);
        }
        t_rm_total += elapsed_ms(tr0);
        n_chunks += 1;
        idx += static_cast<size_t>(B);
    }
    if (kProf) {
        std::fprintf(stderr, "[mk_prof] P=%d n_docs=%zu chunks=%d clear=%.2fms prefix=%.2fms tails=%.2fms rm=%.2fms\n",
                     P, tails.size(), n_chunks, t_clear, t_prefix, t_tails_total, t_rm_total);
    }
    return out;
}

std::vector<float> LlamaReranker::score_full_fallback(
    const std::string & query,
    const std::vector<std::string> & docs,
    const std::string & instruction,
    const PauseCheckFn & pause_check,
    GpuPauseGate * gate
) {
    llama_memory_t mem = llama_get_memory(ctx_);
    const int32_t cap = std::max(16, max_len_ - static_cast<int32_t>(prefix_ids_.size() + suffix_ids_.size()));
    std::vector<float> out(docs.size(), 0.0f);

    for (size_t i = 0; i < docs.size(); ++i) {
        ScopedGpuChunk chunk_guard(gate, pause_check);
        auto body = tokenize_raw(rerank_body_str(instruction, query, docs[i]), /*parse_special=*/false);
        if (static_cast<int32_t>(body.size()) > cap) {
            body.resize(static_cast<size_t>(cap));
        }
        std::vector<int32_t> full;
        full.reserve(prefix_ids_.size() + body.size() + suffix_ids_.size());
        full.insert(full.end(), prefix_ids_.begin(), prefix_ids_.end());
        full.insert(full.end(), body.begin(), body.end());
        full.insert(full.end(), suffix_ids_.begin(), suffix_ids_.end());

        llama_memory_clear(mem, false);
        llama_batch_ext_clear(batch_);
        for (size_t p = 0; p < full.size(); ++p) {
            int32_t bi = llama_batch_ext_add_token(batch_, 0, full[p]);
            llama_pos pos = static_cast<llama_pos>(p);
            llama_batch_ext_set_pos(batch_, bi, &pos);
            llama_batch_ext_set_output_embd(batch_, bi, p + 1 == full.size());
        }
        if (llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_) != 0) {
            throw std::runtime_error("LlamaReranker: fallback decode failed");
        }
        const float * probs = llama_get_embeddings_seq(ctx_, 0);
        if (!probs) throw std::runtime_error("LlamaReranker: null fallback rank output");
        out[i] = probs[0];
    }
    return out;
}

std::vector<float> LlamaReranker::score(
    const std::string & query,
    const std::vector<std::string> & docs,
    const std::string & instruction,
    const PauseCheckFn & pause_check,
    GpuPauseGate * gate
) {
    if (docs.empty()) return {};
    std::lock_guard<std::mutex> lk(mu_);
    sync_stream_priority_locked();

    // Mirror memkernel/embed.py:_shared_tails exact BPE boundary check
    auto head_ids = tokenize_raw(rerank_head_str(instruction, query), /*parse_special=*/false);
    std::vector<std::vector<int32_t>> tails;
    tails.reserve(docs.size());

    bool can_share = true;
    int32_t max_tail = 0;
    for (const auto & d : docs) {
        auto body = tokenize_raw(rerank_body_str(instruction, query, d), /*parse_special=*/false);
        if (body.size() <= head_ids.size() ||
            !std::equal(head_ids.begin(), head_ids.end(), body.begin())) {
            can_share = false;
            break;
        }
        std::vector<int32_t> tail;
        tail.reserve((body.size() - head_ids.size()) + suffix_ids_.size());
        tail.insert(tail.end(), body.begin() + static_cast<ptrdiff_t>(head_ids.size()), body.end());
        tail.insert(tail.end(), suffix_ids_.begin(), suffix_ids_.end());
        max_tail = std::max(max_tail, static_cast<int32_t>(tail.size()));
        tails.push_back(std::move(tail));
    }

    const int32_t P = static_cast<int32_t>(prefix_ids_.size() + head_ids.size());
    if (!can_share || P + max_tail > max_len_) {
        return score_full_fallback(query, docs, instruction, pause_check, gate);
    }

    std::vector<int32_t> p_ids;
    p_ids.reserve(static_cast<size_t>(P));
    p_ids.insert(p_ids.end(), prefix_ids_.begin(), prefix_ids_.end());
    p_ids.insert(p_ids.end(), head_ids.begin(), head_ids.end());
    return score_shared_prefix(p_ids, tails, pause_check, gate);
}

}  // namespace mk
