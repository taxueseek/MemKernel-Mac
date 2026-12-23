#pragma once

#include "mk_llm.hpp"
#include "mk_ops.hpp"
#include "mk_store.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace mk {

struct SessionConfig {
    std::string model;
    std::string persona_prompt = kDefaultPersonaPrompt;
    std::string caller_system;
    int32_t window_k = 4;
    int32_t profile_max_user = 12;
    int32_t profile_max_ai = 6;
    int32_t max_recalled_items = 12;
    int32_t read_token_budget = 512;
    int32_t reply_max_tokens = 512;
    double reply_temperature = 0.0;
    std::optional<std::string> reply_reasoning_effort;  // nullopt -> inherit LLMConfig::reasoning_effort
    int32_t full_context_max_tool_chars = 1800;
    bool auto_sleep_enabled = true;
    int32_t auto_sleep_min_turns = 40;
    double auto_sleep_pressure = 0.85;
    double auto_sleep_idle_seconds = 0.0;
    std::string session_id = "memkernel-session";
};

struct RecallPackage {
    ReadResult read;
    ProfileSections profile;
    std::string profile_block;
    std::string recalled_block;
    bool cache_hit = false;
};

struct ChatResult {
    std::string reply;
    std::string model;
    std::string finish_reason = "stop";
    nlohmann::json tool_calls = nlohmann::json::array();
    ReadResult recall;
    int64_t prompt_tokens = 0;
    int64_t completion_tokens = 0;
    int64_t cached_tokens = 0;
    int64_t reasoning_tokens = 0;
    double latency_ms = 0.0;
    bool from_cache = false;
    std::string billing_source;
    double cost = 0.0;
    double allowance_usd = 0.0;
};

// Async write-queued Session engine:
// - Background worker thread processes all micro-batch extractions and sleep consolidations in strict FIFO order.
// - Reads (`recall`) and conversation turns (`ingest_turn_async`) NEVER block on write extraction or sleep.
// - Exclusive store lock is acquired only during brief in-memory commit inside `Store`.
class Session {
public:
    Session(
        std::shared_ptr<Store> store,
        std::shared_ptr<LLMClient> llm,
        const SessionConfig & session_cfg = {},
        const OpsConfig & ops_cfg = {}
    );
    ~Session();

    Session(const Session &) = delete;
    Session & operator=(const Session &) = delete;

    Store & store() { return *store_; }
    const Store & store() const { return *store_; }
    LLMClient & llm() { return *llm_; }
    const LLMClient & llm() const { return *llm_; }
    const SessionConfig & config() const { return cfg_; }

    // ---- Real-time voice / streaming interfaces (Stage 4)
    // Speculative non-blocking prefetch on partial ASR text (latest-wins coalescing).
    void prefetch(
        const std::string & partial_text,
        std::optional<int32_t> max_items = std::nullopt,
        std::optional<int32_t> token_budget = std::nullopt
    );
    // Block until any pending/in-flight prefetch finishes.
    void wait_prefetch();

    // Pause / resume GPU inference at chunk boundaries (<= 8 rerank docs per chunk).
    // pause() blocks until any currently executing GPU chunk finishes and yields the GPU.
    void pause();
    void resume();
    bool is_paused() const;

    // GPU stream priority (-1 = low/background, 0 = normal, +1 = high) & CPU thread affinity.
    bool set_gpu_priority(int32_t priority_level);
    bool set_cpu_affinity(const std::vector<int32_t> & cpus, int32_t n_threads = 0);

    // ---- Non-blocking read path (returns cached prefetch on exact clean-text hit; never waits on write queue)
    RecallPackage recall(
        const std::string & query,
        bool record_hits = true,
        std::optional<int32_t> max_items = std::nullopt,
        std::optional<int32_t> token_budget = std::nullopt
    );

    nlohmann::json build_messages(
        const std::string & user,
        const std::string & tool = "",
        const std::vector<ReadHit> & recalled_hits = {},
        bool include_window = true,
        const ProfileSections * prebuilt_profile = nullptr
    ) const;

    // ---- Non-blocking async write enqueue (returns in < 0.05 ms; worker runs extraction/sleep in FIFO order)
    void ingest_turn_async(
        const std::string & user,
        const std::string & assistant = "",
        const std::string & tool = "",
        std::optional<int32_t> day = std::nullopt,
        bool sleep_on_day_change = true
    );

    // Snapshot of live recent turns (sliding window + any evicted turns not yet committed to Store).
    std::vector<Turn> recent_turns() const;

    // Wait until all queued background writes & sleeps have finished (throws last worker error if any).
    void drain();
    size_t pending_queue_size() const;
    int32_t cur_day() const;
    int32_t turn_counter() const;
    int32_t turns_since_sleep() const;
    std::optional<SleepResult> last_auto_sleep() const;
    void set_persona_prompt(const std::string & persona);

    // Flush pending writes without advancing the day or triggering sleep consolidation.
    // When include_window is true, moves recent_turns_ into the flush batch as well.
    // Blocks until the flush job completes on the background worker.
    void flush(bool include_window = true);

    // Background write-error observability.
    uint64_t write_error_count() const;
    std::string last_write_error() const;

    // Synchronous day / sleep / subagent operations (execute strictly in FIFO order via worker)
    std::optional<SleepResult> advance_day(std::optional<int32_t> next_day = std::nullopt, bool consolidate = false);
    SleepResult sleep_now(bool advance_day_after = true, bool flush_window = false);
    SleepResult end_day(std::optional<int32_t> next_day = std::nullopt);
    SleepResult end_session();
    ToolIngestResult ingest_subagent_report(const std::string & task, const std::string & report, std::optional<int32_t> day = std::nullopt);

    // Online chat / probe (chat enqueues turn asynchronously so reply returns without waiting for extraction!)
    ChatResult chat(
        const std::string & user,
        const std::string & tool = "",
        std::optional<int32_t> day = std::nullopt,
        bool record_hits = true,
        const std::string & tag = "chat",
        const LLMClient::StreamDeltaFn & on_delta = nullptr,
        std::optional<std::string> reasoning_effort = std::nullopt,
        std::optional<int32_t> max_tokens = std::nullopt
    );

    ChatResult answer_probe(
        const std::string & query,
        const std::string & tag = "probe",
        std::optional<std::string> reasoning_effort = std::nullopt,
        std::optional<int32_t> max_tokens = std::nullopt
    );

    // Persistence (drains queue before saving to ensure clean consistent snapshot)
    void save(const std::string & npz_path);
    void load(const std::string & npz_path);

private:
    enum class JobKind {
        INGEST_TURN,
        ADVANCE_DAY,
        SLEEP_NOW,
        END_DAY,
        INGEST_SUBAGENT_REPORT,
        FLUSH,
    };

    struct Job {
        JobKind kind = JobKind::INGEST_TURN;
        std::string user;
        std::string assistant;
        std::string tool;
        std::optional<int32_t> day;
        uint64_t live_seq = 0;
        bool flag1 = false;  // sleep_on_day_change / consolidate / advance_day_after / include_window
        bool flag2 = false;  // flush_window
        std::shared_ptr<std::promise<std::optional<SleepResult>>> sleep_prom;
        std::shared_ptr<std::promise<ToolIngestResult>> tool_prom;
        std::shared_ptr<std::promise<void>> flush_prom;
    };

    struct PrefetchReq {
        std::string query_clean;
        int32_t max_items = 12;
        int32_t token_budget = 512;
        uint64_t gen = 0;
    };

    struct PrefetchCache {
        bool valid = false;
        std::string query_clean;
        int32_t max_items = 0;
        int32_t token_budget = 0;
        uint64_t store_seq = 0;
        RecallPackage pkg;
    };

    void worker_loop();
    void prefetch_loop();
    void record_write_error(const std::exception_ptr & eptr);
    RecallPackage run_recall_fresh(
        const std::string & q_clean,
        bool record_hits,
        int32_t max_items,
        int32_t token_budget,
        const std::function<bool()> & abort_check = nullptr
    );
    void exec_ingest_turn(const Job & j);
    std::optional<SleepResult> exec_advance_day(std::optional<int32_t> next_day, bool consolidate);
    SleepResult exec_sleep_now(bool advance_day_after, bool flush_window);
    SleepResult exec_end_day(std::optional<int32_t> next_day);
    ToolIngestResult exec_ingest_subagent(const std::string & task, const std::string & report, std::optional<int32_t> day);
    void flush_pending_worker(bool force, bool clear_window = false);
    bool should_auto_sleep_worker() const;
    void maybe_auto_sleep_worker();
    void push_turn_worker(const Turn & t, uint64_t live_seq);
    void trim_live_turns_locked();
    void mark_flushed_through(uint64_t max_seq, bool clear_window);

    std::shared_ptr<Store> store_;
    std::shared_ptr<LLMClient> llm_;
    SessionConfig cfg_;
    OpsConfig ops_cfg_;
    MicroBatchUpdater updater_;
    NightlyConsolidator sleeper_;

    // Immediate zero-blind-spot live window mirror for non-blocking recall/build_messages:
    // holds recent window_k turns PLUS any evicted turns still awaiting/undergoing Store commit.
    struct LiveTurn {
        uint64_t seq = 0;
        Turn turn;
    };
    mutable std::mutex win_mu_;
    std::deque<LiveTurn> live_turns_;
    uint64_t next_live_seq_ = 1;
    uint64_t flushed_through_seq_ = 0;

    // Worker-owned deterministic write-pipeline state (accessed exclusively by worker thread!)
    int32_t cur_day_ = 1;
    std::atomic<int32_t> cur_day_atomic_{1};
    int32_t turn_counter_ = 0;
    std::atomic<int32_t> turn_counter_atomic_{0};
    int32_t turns_since_sleep_ = 0;
    std::atomic<int32_t> turns_since_sleep_atomic_{0};
    mutable std::mutex sleep_res_mu_;
    std::optional<SleepResult> last_auto_sleep_;
    double last_activity_s_ = 0.0;
    std::vector<Turn> recent_turns_;
    std::vector<uint64_t> recent_seqs_;
    std::vector<Turn> pending_flush_;
    std::vector<uint64_t> pending_seqs_;
    std::vector<Turn> prev_flushed_;
    std::vector<std::string> recent_user_notes_;

    // Background worker FIFO queue
    mutable std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::condition_variable idle_cv_;
    std::deque<Job> queue_;
    bool worker_busy_ = false;
    bool stop_ = false;
    std::exception_ptr worker_err_;
    std::thread worker_;

    // Background write-error observability (updated whenever worker_loop catches an exception)
    std::atomic<uint64_t> write_error_count_{0};
    mutable std::mutex write_err_mu_;
    std::string last_write_error_;

    // Real-time GPU pause gate & speculative prefetch worker (Stage 4)
    std::shared_ptr<GpuPauseGate> pause_gate_;
    mutable std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    std::condition_variable pf_done_cv_;
    std::atomic<uint64_t> pf_gen_{0};
    std::optional<PrefetchReq> pf_pending_;
    bool pf_busy_ = false;
    PrefetchReq pf_inflight_;
    uint64_t pf_inflight_seq_ = 0;
    PrefetchCache pf_cache_;
    bool pf_stop_ = false;
    std::thread pf_thread_;
};

}  // namespace mk
