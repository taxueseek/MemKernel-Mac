#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;
struct llama_context;
struct llama_vocab;
struct llama_batch_ext;

namespace mk {

constexpr int32_t kEmbedFullDim = 1024;
constexpr int32_t kEmbedDefaultDim = 128;

constexpr const char * kEmbedQueryTask = "Given a question, retrieve the stored memory notes that answer it";
constexpr const char * kRerankDefaultInstruction = "Given a question, retrieve the stored memory notes that answer it";
constexpr const char * kRerankSystem =
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    "Note that the answer can only be \"yes\" or \"no\".";
constexpr const char * kRerankPrefix =
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. "
    "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n";
constexpr const char * kRerankSuffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

void ensure_llama_backend_init();

struct GpuMemInfo { bool available = false; std::string device_name; double free_mb = 0.0, total_mb = 0.0, used_mb = 0.0; };
GpuMemInfo query_gpu_mem_info();

class GpuPauseGate {
public:
    bool enter(const std::function<bool()> & abort_check = nullptr);
    void leave();
    void pause();
    void resume();
    void notify_abort();
    void shutdown();
    bool is_paused() const;
    int32_t active_chunks() const;
private:
    mutable std::mutex mu_;
    std::condition_variable cv_, ack_cv_;
    bool paused_ = false, shutdown_ = false;
    int32_t active_ = 0;
};

bool set_gpu_priority(int32_t priority_level);
int32_t get_gpu_priority();
bool apply_thread_cpu_affinity(std::uintptr_t native_thread_handle, const std::vector<int32_t> & cpus);

float l2_normalize_inplace(float * v, int32_t dim);
void trunc_renorm(const float * src, int32_t full_dim, float * dst, int32_t dim);
void quantize_int8(const float * src, int32_t dim, int8_t * dst, uint16_t * out_scale_f16);
uint16_t float_to_fp16(float f);
float fp16_to_float(uint16_t h);

struct LlamaBackendConfig {
    std::string model_path;
    int32_t n_gpu_layers = 999, n_ctx = 1024, n_batch = 1024, n_ubatch = 512;
    int32_t n_threads = 0, n_threads_batch = 0, max_len = 512, chunk_size = 8;
    bool flash_attn = true, mem_cache = true, prewarm = true;
};

class LlamaTokenizer {
public:
    explicit LlamaTokenizer(const llama_vocab * vocab);
    std::vector<int32_t> encode(const std::string & text, bool add_special = false, bool parse_special = false) const;
    std::string decode(const int32_t * ids, size_t n_ids, bool remove_special = true) const;
    std::string decode(const std::vector<int32_t> & ids, bool remove_special = true) const { return decode(ids.data(), ids.size(), remove_special); }
    int32_t count_tokens(const std::string & text) const;
private:
    const llama_vocab * vocab_ = nullptr;
};

class LlamaEmbedder {
public:
    explicit LlamaEmbedder(const LlamaBackendConfig & cfg);
    LlamaEmbedder(llama_model * borrowed_model, const LlamaBackendConfig & cfg);
    ~LlamaEmbedder();
    LlamaEmbedder(const LlamaEmbedder &) = delete;
    LlamaEmbedder & operator=(const LlamaEmbedder &) = delete;

    const llama_vocab * vocab() const;
    int32_t full_dim() const { return full_dim_; }
    double load_ms() const { return load_ms_; }
    void clear_cache();
    double prewarm();
    double keep_warm_ping();
    std::vector<float> embed_full(const std::vector<std::string> & texts, bool is_query, GpuPauseGate * gate = nullptr, const std::function<bool()> & abort_check = nullptr);
    std::vector<float> embed_docs(const std::vector<std::string> & texts, int32_t dim = kEmbedDefaultDim, GpuPauseGate * gate = nullptr, const std::function<bool()> & abort_check = nullptr);
    std::vector<float> embed_query(const std::string & text, int32_t dim = kEmbedDefaultDim, GpuPauseGate * gate = nullptr, const std::function<bool()> & abort_check = nullptr);
    void set_threads(int32_t n_threads, int32_t n_threads_batch);
    bool set_cpu_affinity(const std::vector<int32_t> & cpus, int32_t n_threads = 0);

private:
    void init_context(const LlamaBackendConfig & cfg);
    std::vector<int32_t> tokenize_for_embed(const std::string & text) const;
    void ensure_query_prefix_locked();

    LlamaBackendConfig cfg_;
    llama_model * model_ = nullptr;
    bool own_model_ = false, q_prefix_warm_ = false;
    llama_context * ctx_ = nullptr;
    llama_batch_ext * batch_ = nullptr;
    int32_t full_dim_ = kEmbedFullDim, eos_id_ = 151643;
    double load_ms_ = 0.0;
    std::vector<int32_t> q_prefix_ids_;
    std::unordered_map<std::string, std::vector<float>> cache_;
    std::deque<std::string> cache_order_;
    static constexpr size_t kMaxCacheEntries = 4096;
    mutable std::mutex mu_;
};

class LlamaReranker {
public:
    using PauseCheckFn = std::function<bool()>;
    explicit LlamaReranker(const LlamaBackendConfig & cfg);
    LlamaReranker(llama_model * borrowed_model, const LlamaBackendConfig & cfg);
    ~LlamaReranker();
    LlamaReranker(const LlamaReranker &) = delete;
    LlamaReranker & operator=(const LlamaReranker &) = delete;

    double load_ms() const { return load_ms_; }
    int32_t chunk_size() const { return chunk_size_; }
    void clear_cache();
    double prewarm(const std::string & instruction = kRerankDefaultInstruction);
    std::vector<float> score(const std::string & query, const std::vector<std::string> & docs, const std::string & instruction = kRerankDefaultInstruction, const PauseCheckFn & pause_check = nullptr, GpuPauseGate * gate = nullptr);
    void set_threads(int32_t n_threads, int32_t n_threads_batch);
    bool set_cpu_affinity(const std::vector<int32_t> & cpus, int32_t n_threads = 0);

private:
    void init_context(const LlamaBackendConfig & cfg);
    std::vector<int32_t> tokenize_raw(const std::string & text, bool parse_special) const;
    std::vector<float> score_shared_prefix(const std::vector<int32_t> & prefix_tokens, const std::vector<std::vector<int32_t>> & tails, const PauseCheckFn & pause_check, GpuPauseGate * gate);
    std::vector<float> score_full_fallback(const std::string & query, const std::vector<std::string> & docs, const std::string & instruction, const PauseCheckFn & pause_check, GpuPauseGate * gate);

    LlamaBackendConfig cfg_;
    llama_model * model_ = nullptr;
    bool own_model_ = false;
    llama_context * ctx_ = nullptr;
    llama_batch_ext * batch_ = nullptr;
    std::vector<int32_t> prefix_ids_, suffix_ids_, cached_prefix_ids_;
    int32_t chunk_size_ = 8, max_len_ = 1024;
    double load_ms_ = 0.0;
    std::unordered_map<std::string, float> cache_;
    std::deque<std::string> cache_order_;
    std::unordered_map<std::string, std::vector<int32_t>> doc_tail_cache_;
    std::deque<std::string> doc_tail_order_;
    static constexpr size_t kMaxCacheEntries = 16384;
    static constexpr size_t kMaxDocTailCacheEntries = 4096;
    mutable std::mutex mu_;
};

}  // namespace mk
