#include "mk_session.hpp"
#include "mk_text.hpp"

#include <chrono>
#include <type_traits>

namespace mk {

using json = nlohmann::json;

namespace {

double steady_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename HandleT>
std::uintptr_t native_handle_to_uintptr(HandleT h) {
    if constexpr (std::is_pointer_v<HandleT>) {
        return reinterpret_cast<std::uintptr_t>(h);
    } else {
        return static_cast<std::uintptr_t>(h);
    }
}

}  // namespace

Session::Session(
    std::shared_ptr<Store> store,
    std::shared_ptr<LLMClient> llm,
    const SessionConfig & session_cfg,
    const OpsConfig & ops_cfg
)
    : store_(std::move(store)),
      llm_(std::move(llm)),
      cfg_(session_cfg),
      ops_cfg_(ops_cfg),
      updater_(llm_, ops_cfg),
      sleeper_(llm_, ops_cfg),
      last_activity_s_(steady_sec()),
      pause_gate_(std::make_shared<GpuPauseGate>()) {
    if (cfg_.model.empty() && llm_) {
        cfg_.model = llm_->config().model;
    }
    if (store_) {
        cur_day_ = store_->cur_day();
        cur_day_atomic_.store(cur_day_);
        store_->set_pause_gate(pause_gate_);
    }
    worker_ = std::thread(&Session::worker_loop, this);
    pf_thread_ = std::thread(&Session::prefetch_loop, this);
}

Session::~Session() {
    if (pause_gate_) {
        pause_gate_->shutdown();
    }
    {
        std::lock_guard<std::mutex> lk(pf_mu_);
        pf_stop_ = true;
        pf_pending_.reset();
    }
    pf_gen_.fetch_add(1, std::memory_order_release);
    pf_cv_.notify_all();
    pf_done_cv_.notify_all();
    if (pf_thread_.joinable()) {
        pf_thread_.join();
    }
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        stop_ = true;
    }
    q_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

void Session::record_write_error(const std::exception_ptr & eptr) {
    std::string msg = "unknown error";
    try {
        if (eptr) std::rethrow_exception(eptr);
    } catch (const std::exception & e) {
        if (e.what() && e.what()[0] != '\0') msg = e.what();
    } catch (...) {
        msg = "unknown error";
    }
    write_error_count_.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(write_err_mu_);
    last_write_error_ = std::move(msg);
}

void Session::worker_loop() {
    while (true) {
        Job job;
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            q_cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) break;
            job = std::move(queue_.front());
            queue_.pop_front();
            worker_busy_ = true;
        }

        try {
            switch (job.kind) {
                case JobKind::INGEST_TURN:
                    exec_ingest_turn(job);
                    break;
                case JobKind::ADVANCE_DAY: {
                    auto r = exec_advance_day(job.day, job.flag1);
                    if (job.sleep_prom) job.sleep_prom->set_value(std::move(r));
                    break;
                }
                case JobKind::SLEEP_NOW: {
                    auto r = exec_sleep_now(job.flag1, job.flag2);
                    if (job.sleep_prom) job.sleep_prom->set_value(std::move(r));
                    break;
                }
                case JobKind::END_DAY: {
                    auto r = exec_end_day(job.day);
                    if (job.sleep_prom) job.sleep_prom->set_value(std::move(r));
                    break;
                }
                case JobKind::INGEST_SUBAGENT_REPORT: {
                    auto r = exec_ingest_subagent(job.user, job.tool, job.day);
                    if (job.tool_prom) job.tool_prom->set_value(std::move(r));
                    break;
                }
                case JobKind::FLUSH: {
                    if (job.flag1 && !recent_turns_.empty()) {
                        pending_flush_.insert(pending_flush_.end(), recent_turns_.begin(), recent_turns_.end());
                        recent_turns_.clear();
                        pending_seqs_.insert(pending_seqs_.end(), recent_seqs_.begin(), recent_seqs_.end());
                        recent_seqs_.clear();
                    }
                    flush_pending_worker(true, job.flag1);
                    if (job.flush_prom) job.flush_prom->set_value();
                    break;
                }
            }
        } catch (...) {
            auto eptr = std::current_exception();
            record_write_error(eptr);
            if (job.flush_prom) {
                job.flush_prom->set_exception(eptr);
            } else if (job.sleep_prom) {
                job.sleep_prom->set_exception(eptr);
            } else if (job.tool_prom) {
                job.tool_prom->set_exception(eptr);
            } else {
                std::lock_guard<std::mutex> lk(q_mu_);
                if (!worker_err_) worker_err_ = eptr;
            }
        }

        {
            std::lock_guard<std::mutex> lk(q_mu_);
            worker_busy_ = false;
        }
        idle_cv_.notify_all();
    }
}

void Session::trim_live_turns_locked() {
    const size_t keep_min = cfg_.window_k > 0 ? static_cast<size_t>(cfg_.window_k) : 0;
    while (live_turns_.size() > keep_min && live_turns_.front().seq <= flushed_through_seq_) {
        live_turns_.pop_front();
    }
    const size_t hard_cap = std::max<size_t>(
        keep_min + static_cast<size_t>(std::max<int32_t>(1, ops_cfg_.evict_chunk)) * 2,
        16
    );
    while (live_turns_.size() > hard_cap) {
        live_turns_.pop_front();
    }
}

void Session::mark_flushed_through(uint64_t max_seq, bool clear_window) {
    std::lock_guard<std::mutex> lk(win_mu_);
    if (max_seq > flushed_through_seq_) {
        flushed_through_seq_ = max_seq;
    }
    if (clear_window) {
        while (!live_turns_.empty() && live_turns_.front().seq <= flushed_through_seq_) {
            live_turns_.pop_front();
        }
    } else {
        trim_live_turns_locked();
    }
}

void Session::flush_pending_worker(bool force, bool clear_window) {
    if (pending_flush_.empty()) {
        if (clear_window) {
            mark_flushed_through(0, true);
        }
        return;
    }
    const int32_t chunk = std::max<int32_t>(1, ops_cfg_.evict_chunk);
    if (!force && static_cast<int32_t>(pending_flush_.size()) < chunk) return;

    std::vector<Turn> batch = std::move(pending_flush_);
    pending_flush_.clear();
    std::vector<uint64_t> batch_seqs = std::move(pending_seqs_);
    pending_seqs_.clear();
    uint64_t max_seq = 0;
    for (uint64_t s : batch_seqs) {
        if (s > max_seq) max_seq = s;
    }

    updater_.process(*store_, batch, cfg_.session_id, prev_flushed_);
    mark_flushed_through(max_seq, clear_window);
    if (batch.size() > 2) {
        prev_flushed_.assign(batch.end() - 2, batch.end());
    } else {
        prev_flushed_ = std::move(batch);
    }
}

bool Session::should_auto_sleep_worker() const {
    if (!cfg_.auto_sleep_enabled || !store_) return false;
    if (cfg_.auto_sleep_min_turns > 0) {
        if (turns_since_sleep_ >= cfg_.auto_sleep_min_turns && store_->pressure() >= cfg_.auto_sleep_pressure) {
            return true;
        }
    }
    if (cfg_.auto_sleep_idle_seconds > 0.0 && turns_since_sleep_ > 0) {
        if ((steady_sec() - last_activity_s_) >= cfg_.auto_sleep_idle_seconds) {
            return true;
        }
    }
    return false;
}

void Session::maybe_auto_sleep_worker() {
    if (should_auto_sleep_worker()) {
        SleepResult rep = exec_sleep_now(true, false);
        std::lock_guard<std::mutex> lk(sleep_res_mu_);
        last_auto_sleep_ = std::move(rep);
    }
}

void Session::push_turn_worker(const Turn & t, uint64_t live_seq) {
    turn_counter_ += 1;
    turn_counter_atomic_.store(turn_counter_);
    turns_since_sleep_ += 1;
    turns_since_sleep_atomic_.store(turns_since_sleep_);
    if (!t.user.empty()) {
        recent_user_notes_.push_back(t.user);
        if (recent_user_notes_.size() > 12) {
            recent_user_notes_.erase(recent_user_notes_.begin(), recent_user_notes_.end() - 12);
        }
    }
    if (cfg_.window_k <= 0) {
        pending_flush_.push_back(t);
        pending_seqs_.push_back(live_seq);
        flush_pending_worker(false);
    } else {
        recent_turns_.push_back(t);
        recent_seqs_.push_back(live_seq);
        if (static_cast<int32_t>(recent_turns_.size()) > cfg_.window_k) {
            Turn evicted = std::move(recent_turns_.front());
            recent_turns_.erase(recent_turns_.begin());
            uint64_t evicted_seq = recent_seqs_.front();
            recent_seqs_.erase(recent_seqs_.begin());
            pending_flush_.push_back(std::move(evicted));
            pending_seqs_.push_back(evicted_seq);
            flush_pending_worker(false);
        }
    }
    maybe_auto_sleep_worker();
    last_activity_s_ = steady_sec();
}

void Session::exec_ingest_turn(const Job & j) {
    if (j.day.has_value() && *j.day > cur_day_) {
        exec_advance_day(*j.day, j.flag1);
    }
    Turn t{cur_day_, j.user, j.assistant, j.tool, turn_counter_};
    push_turn_worker(t, j.live_seq);
}

std::optional<SleepResult> Session::exec_advance_day(std::optional<int32_t> next_day, bool consolidate) {
    std::optional<SleepResult> rep;
    if (consolidate) {
        rep = exec_sleep_now(false, true);
    } else {
        if (!recent_turns_.empty()) {
            pending_flush_.insert(pending_flush_.end(), recent_turns_.begin(), recent_turns_.end());
            recent_turns_.clear();
            pending_seqs_.insert(pending_seqs_.end(), recent_seqs_.begin(), recent_seqs_.end());
            recent_seqs_.clear();
        }
        flush_pending_worker(false, true);
    }
    cur_day_ = next_day.has_value() ? std::max(cur_day_ + 1, *next_day) : (cur_day_ + 1);
    cur_day_atomic_.store(cur_day_);
    if (store_) store_->advance_day(cur_day_);
    return rep;
}

SleepResult Session::exec_sleep_now(bool advance_day_after, bool flush_window) {
    if (flush_window && !recent_turns_.empty()) {
        pending_flush_.insert(pending_flush_.end(), recent_turns_.begin(), recent_turns_.end());
        recent_turns_.clear();
        pending_seqs_.insert(pending_seqs_.end(), recent_seqs_.begin(), recent_seqs_.end());
        recent_seqs_.clear();
    }
    flush_pending_worker(true, flush_window);
    SleepResult rep = sleeper_.sleep(*store_, cur_day_, recent_user_notes_, cfg_.session_id);
    turns_since_sleep_ = 0;
    turns_since_sleep_atomic_.store(0);
    if (advance_day_after) {
        cur_day_ += 1;
        cur_day_atomic_.store(cur_day_);
        if (store_) store_->advance_day(cur_day_);
    }
    return rep;
}

SleepResult Session::exec_end_day(std::optional<int32_t> next_day) {
    SleepResult rep = exec_sleep_now(false, true);
    cur_day_ = next_day.has_value() ? std::max(cur_day_ + 1, *next_day) : (cur_day_ + 1);
    cur_day_atomic_.store(cur_day_);
    if (store_) store_->advance_day(cur_day_);
    return rep;
}

ToolIngestResult Session::exec_ingest_subagent(
    const std::string & task,
    const std::string & report,
    std::optional<int32_t> day
) {
    if (day.has_value() && *day > cur_day_) {
        exec_advance_day(*day, false);
    }
    Turn t{cur_day_, "Subagent task: " + task, "", report, turn_counter_};
    std::vector<Turn> prior = prev_flushed_;
    prior.insert(prior.end(), recent_turns_.begin(), recent_turns_.end());
    if (prior.size() > 2) prior.erase(prior.begin(), prior.end() - 2);
    return updater_.tool_ingestor().ingest(*store_, t, cfg_.session_id, prior);
}

// ================================================================ Public API & Real-Time Prefetch / Pause
RecallPackage Session::run_recall_fresh(
    const std::string & q_clean,
    bool record_hits,
    int32_t max_items,
    int32_t token_budget,
    const std::function<bool()> & abort_check
) {
    ReadOptions ro;
    ro.record_hits = record_hits;
    ro.max_items = max_items;
    ro.token_budget = token_budget;

    RecallPackage pkg;
    pkg.read = store_->read(q_clean, ro, abort_check);
    pkg.profile = store_->build_profile_sections(cfg_.profile_max_user, cfg_.profile_max_ai);
    pkg.profile_block = format_profile_block(pkg.profile);
    pkg.recalled_block = format_recalled_block(pkg.read.hits, &pkg.profile);
    pkg.cache_hit = false;
    return pkg;
}

void Session::prefetch_loop() {
    while (true) {
        PrefetchReq req;
        uint64_t seq0 = 0;
        {
            std::unique_lock<std::mutex> lk(pf_mu_);
            pf_cv_.wait(lk, [&]() { return pf_stop_ || pf_pending_.has_value(); });
            if (pf_stop_) break;
            req = std::move(*pf_pending_);
            pf_pending_.reset();
            pf_busy_ = true;
            pf_inflight_ = req;
            seq0 = store_ ? store_->mutation_seq() : 0;
            pf_inflight_seq_ = seq0;
        }

        const uint64_t my_gen = req.gen;
        auto abort_check = [this, my_gen]() -> bool {
            return pf_gen_.load(std::memory_order_acquire) == my_gen;
        };

        bool ok = false;
        RecallPackage pkg;
        try {
            if (store_ && abort_check()) {
                pkg = run_recall_fresh(req.query_clean, /*record_hits=*/false, req.max_items, req.token_budget, abort_check);
                ok = abort_check();
            }
        } catch (...) {
            // Speculative prefetch aborted (superseded or paused-shutdown) or transient error: ignore cleanly.
            ok = false;
        }

        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            if (ok && store_ && store_->mutation_seq() == seq0 && pf_gen_.load(std::memory_order_acquire) == my_gen) {
                pf_cache_.valid = true;
                pf_cache_.query_clean = req.query_clean;
                pf_cache_.max_items = req.max_items;
                pf_cache_.token_budget = req.token_budget;
                pf_cache_.store_seq = seq0;
                pf_cache_.pkg = std::move(pkg);
            }
            pf_busy_ = false;
        }
        pf_done_cv_.notify_all();
    }
}

void Session::prefetch(
    const std::string & partial_text,
    std::optional<int32_t> max_items,
    std::optional<int32_t> token_budget
) {
    if (!store_) return;
    const std::string q_clean = clean_text(partial_text);
    if (q_clean.empty()) return;
    const int32_t cap = max_items.value_or(cfg_.max_recalled_items);
    const int32_t bud = token_budget.value_or(cfg_.read_token_budget);
    const uint64_t cur_seq = store_->mutation_seq();

    {
        std::lock_guard<std::mutex> lk(pf_mu_);
        if (pf_cache_.valid &&
            pf_cache_.query_clean == q_clean &&
            pf_cache_.max_items == cap &&
            pf_cache_.token_budget == bud &&
            pf_cache_.store_seq == cur_seq) {
            return;  // Already cached for exact same query & store state
        }
        if (pf_busy_ &&
            !pf_pending_.has_value() &&
            pf_inflight_.query_clean == q_clean &&
            pf_inflight_.max_items == cap &&
            pf_inflight_.token_budget == bud &&
            pf_inflight_seq_ == cur_seq) {
            return;  // Already running for exact same query
        }
        const uint64_t g = pf_gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
        pf_pending_ = PrefetchReq{q_clean, cap, bud, g};
    }
    if (pause_gate_) pause_gate_->notify_abort();
    pf_cv_.notify_one();
}

void Session::wait_prefetch() {
    std::unique_lock<std::mutex> lk(pf_mu_);
    pf_done_cv_.wait(lk, [&]() { return pf_stop_ || (!pf_pending_.has_value() && !pf_busy_); });
}

void Session::pause() {
    if (pause_gate_) pause_gate_->pause();
}

void Session::resume() {
    if (pause_gate_) pause_gate_->resume();
}

bool Session::is_paused() const {
    return pause_gate_ ? pause_gate_->is_paused() : false;
}

bool Session::set_gpu_priority(int32_t priority_level) {
    return mk::set_gpu_priority(priority_level);
}

bool Session::set_cpu_affinity(const std::vector<int32_t> & cpus, int32_t n_threads) {
    bool ok = true;
    if (!cpus.empty()) {
        if (worker_.joinable()) {
            ok = apply_thread_cpu_affinity(native_handle_to_uintptr(worker_.native_handle()), cpus) && ok;
        }
        if (pf_thread_.joinable()) {
            ok = apply_thread_cpu_affinity(native_handle_to_uintptr(pf_thread_.native_handle()), cpus) && ok;
        }
    }
    if (store_) {
        ok = store_->set_cpu_affinity(cpus, n_threads) && ok;
    }
    return ok;
}

RecallPackage Session::recall(
    const std::string & query,
    bool record_hits,
    std::optional<int32_t> max_items,
    std::optional<int32_t> token_budget
) {
    const std::string q_clean = clean_text(query);
    const int32_t cap = max_items.value_or(cfg_.max_recalled_items);
    const int32_t bud = token_budget.value_or(cfg_.read_token_budget);
    const uint64_t cur_seq = store_->mutation_seq();

    auto try_take_cache = [&](std::unique_lock<std::mutex> & lk) -> std::optional<RecallPackage> {
        const uint64_t live_seq = store_->mutation_seq();
        if (pf_cache_.valid &&
            pf_cache_.query_clean == q_clean &&
            pf_cache_.max_items == cap &&
            pf_cache_.token_budget == bud &&
            pf_cache_.store_seq == live_seq) {
            RecallPackage hit_pkg = pf_cache_.pkg;
            hit_pkg.cache_hit = true;
            lk.unlock();
            if (record_hits && !hit_pkg.read.hits.empty()) {
                std::vector<uint16_t> iids;
                iids.reserve(hit_pkg.read.hits.size());
                for (const auto & h : hit_pkg.read.hits) {
                    if (!h.is_history) iids.push_back(h.item_id);
                }
                if (!iids.empty()) store_->touch_hits(iids);
            }
            return hit_pkg;
        }
        return std::nullopt;
    };

    {
        std::unique_lock<std::mutex> lk(pf_mu_);
        if (auto cached = try_take_cache(lk)) {
            return std::move(*cached);
        }
        // If an identical prefetch is already running (or queued next), join it instead of duplicating GPU work!
        bool matching_inflight =
            pf_busy_ && !pf_pending_.has_value() &&
            pf_inflight_.query_clean == q_clean &&
            pf_inflight_.max_items == cap &&
            pf_inflight_.token_budget == bud &&
            pf_inflight_seq_ == cur_seq;
        bool matching_pending =
            pf_pending_.has_value() &&
            pf_pending_->query_clean == q_clean &&
            pf_pending_->max_items == cap &&
            pf_pending_->token_budget == bud;
        if (matching_inflight || matching_pending) {
            pf_done_cv_.wait(lk, [&]() { return pf_stop_ || (!pf_pending_.has_value() && !pf_busy_); });
            if (auto cached = try_take_cache(lk)) {
                return std::move(*cached);
            }
        } else if (pf_busy_ || pf_pending_.has_value()) {
            // Different final query: supersede stale speculative prefetch so it yields GPU at next chunk boundary
            pf_pending_.reset();
            pf_gen_.fetch_add(1, std::memory_order_acq_rel);
            if (pause_gate_) pause_gate_->notify_abort();
        }
    }

    return run_recall_fresh(q_clean, record_hits, cap, bud, nullptr);
}

json Session::build_messages(
    const std::string & user,
    const std::string & tool,
    const std::vector<ReadHit> & recalled_hits,
    bool include_window,
    const ProfileSections * prebuilt_profile
) const {
    ProfileSections owned_prof;
    const ProfileSections & prof = prebuilt_profile
        ? *prebuilt_profile
        : (owned_prof = store_->build_profile_sections(cfg_.profile_max_user, cfg_.profile_max_ai));
    std::string sys_prompt = build_system_prompt(cfg_.persona_prompt, cfg_.caller_system, format_profile_block(prof));
    json msgs = json::array();
    msgs.push_back({{"role", "system"}, {"content", sys_prompt}});

    if (include_window) {
        std::vector<Turn> hist = recent_turns();
        for (const auto & t : hist) {
            std::string u_txt = format_turn_user_content(t.user, t.tool, "", static_cast<size_t>(cfg_.full_context_max_tool_chars));
            if (!u_txt.empty()) msgs.push_back({{"role", "user"}, {"content", u_txt}});
            if (!t.assistant.empty()) msgs.push_back({{"role", "assistant"}, {"content", t.assistant}});
        }
    }

    std::string rec_block = format_recalled_block(recalled_hits, &prof);
    msgs.push_back({
        {"role", "user"},
        {"content", format_turn_user_content(user, tool, rec_block, static_cast<size_t>(cfg_.full_context_max_tool_chars))},
    });
    return msgs;
}

std::vector<Turn> Session::recent_turns() const {
    std::lock_guard<std::mutex> lk(win_mu_);
    std::vector<Turn> out;
    out.reserve(live_turns_.size());
    for (const auto & lt : live_turns_) {
        out.push_back(lt.turn);
    }
    return out;
}

void Session::ingest_turn_async(
    const std::string & user,
    const std::string & assistant,
    const std::string & tool,
    std::optional<int32_t> day,
    bool sleep_on_day_change
) {
    // Immediately record turn in live window mirror so consecutive recalls / sessions see it
    // with zero latency and zero blind spot until committed into Store.
    uint64_t seq = 0;
    {
        std::lock_guard<std::mutex> lk(win_mu_);
        seq = next_live_seq_++;
        live_turns_.push_back(LiveTurn{
            seq,
            Turn{day.value_or(cur_day_atomic_.load()), user, assistant, tool, 0},
        });
        trim_live_turns_locked();
    }

    Job j;
    j.kind = JobKind::INGEST_TURN;
    j.user = user;
    j.assistant = assistant;
    j.tool = tool;
    j.day = day;
    j.live_seq = seq;
    j.flag1 = sleep_on_day_change;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        queue_.push_back(std::move(j));
    }
    q_cv_.notify_one();
}

void Session::drain() {
    std::exception_ptr err;
    {
        std::unique_lock<std::mutex> lk(q_mu_);
        idle_cv_.wait(lk, [&]() { return queue_.empty() && !worker_busy_; });
        err = worker_err_;
        worker_err_ = nullptr;
    }
    if (err) std::rethrow_exception(err);
}

size_t Session::pending_queue_size() const {
    std::lock_guard<std::mutex> lk(q_mu_);
    return queue_.size() + (worker_busy_ ? 1 : 0);
}

int32_t Session::cur_day() const { return cur_day_atomic_.load(); }
int32_t Session::turn_counter() const { return turn_counter_atomic_.load(); }
int32_t Session::turns_since_sleep() const { return turns_since_sleep_atomic_.load(); }
std::optional<SleepResult> Session::last_auto_sleep() const {
    std::lock_guard<std::mutex> lk(sleep_res_mu_);
    return last_auto_sleep_;
}
void Session::set_persona_prompt(const std::string & persona) {
    std::lock_guard<std::mutex> lk(win_mu_);
    cfg_.persona_prompt = persona;
}

void Session::flush(bool include_window) {
    auto prom = std::make_shared<std::promise<void>>();
    auto fut = prom->get_future();
    Job j;
    j.kind = JobKind::FLUSH;
    j.flag1 = include_window;
    j.flush_prom = prom;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        queue_.push_back(std::move(j));
    }
    q_cv_.notify_one();
    fut.get();
}

uint64_t Session::write_error_count() const {
    return write_error_count_.load(std::memory_order_relaxed);
}

std::string Session::last_write_error() const {
    std::lock_guard<std::mutex> lk(write_err_mu_);
    return last_write_error_;
}

std::optional<SleepResult> Session::advance_day(std::optional<int32_t> next_day, bool consolidate) {
    auto prom = std::make_shared<std::promise<std::optional<SleepResult>>>();
    auto fut = prom->get_future();
    Job j;
    j.kind = JobKind::ADVANCE_DAY;
    j.day = next_day;
    j.flag1 = consolidate;
    j.sleep_prom = prom;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        queue_.push_back(std::move(j));
    }
    q_cv_.notify_one();
    return fut.get();
}

SleepResult Session::sleep_now(bool advance_day_after, bool flush_window) {
    auto prom = std::make_shared<std::promise<std::optional<SleepResult>>>();
    auto fut = prom->get_future();
    Job j;
    j.kind = JobKind::SLEEP_NOW;
    j.flag1 = advance_day_after;
    j.flag2 = flush_window;
    j.sleep_prom = prom;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        queue_.push_back(std::move(j));
    }
    q_cv_.notify_one();
    auto r = fut.get();
    return r.value_or(SleepResult{});
}

SleepResult Session::end_day(std::optional<int32_t> next_day) {
    auto prom = std::make_shared<std::promise<std::optional<SleepResult>>>();
    auto fut = prom->get_future();
    Job j;
    j.kind = JobKind::END_DAY;
    j.day = next_day;
    j.sleep_prom = prom;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        queue_.push_back(std::move(j));
    }
    q_cv_.notify_one();
    auto r = fut.get();
    return r.value_or(SleepResult{});
}

SleepResult Session::end_session() {
    drain();
    return end_day(cur_day_atomic_.load());
}

ToolIngestResult Session::ingest_subagent_report(
    const std::string & task,
    const std::string & report,
    std::optional<int32_t> day
) {
    auto prom = std::make_shared<std::promise<ToolIngestResult>>();
    auto fut = prom->get_future();
    Job j;
    j.kind = JobKind::INGEST_SUBAGENT_REPORT;
    j.user = task;
    j.tool = report;
    j.day = day;
    j.tool_prom = prom;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        queue_.push_back(std::move(j));
    }
    q_cv_.notify_one();
    return fut.get();
}

ChatResult Session::chat(
    const std::string & user,
    const std::string & tool,
    std::optional<int32_t> day,
    bool record_hits,
    const std::string & tag,
    const LLMClient::StreamDeltaFn & on_delta,
    std::optional<std::string> reasoning_effort,
    std::optional<int32_t> max_tokens
) {
    if (day.has_value() && *day > cur_day_atomic_.load()) {
        end_day(*day);
    }
    auto pkg = recall(user, record_hits);
    json msgs = build_messages(user, tool, pkg.read.hits, true, &pkg.profile);

    ChatRequestOptions ro;
    ro.model = cfg_.model;
    ro.max_tokens = max_tokens.value_or(cfg_.reply_max_tokens);
    ro.temperature = cfg_.reply_temperature;
    ro.session_id = cfg_.session_id;
    ro.reasoning_effort = reasoning_effort.has_value() ? reasoning_effort : cfg_.reply_reasoning_effort;
    ro.tag = tag;

    LLMResponse resp = on_delta ? llm_->chat_stream(msgs, on_delta, ro) : llm_->chat(msgs, ro);

    // Enqueue turn asynchronously — chat() returns immediately without blocking on extraction or sleep!
    ingest_turn_async(user, resp.content, tool, std::nullopt, true);

    ChatResult out;
    out.reply = resp.content;
    out.model = resp.model;
    out.finish_reason = resp.finish_reason;
    out.tool_calls = resp.tool_calls;
    out.recall = std::move(pkg.read);
    out.prompt_tokens = resp.prompt_tokens;
    out.completion_tokens = resp.completion_tokens;
    out.cached_tokens = resp.cached_tokens;
    out.reasoning_tokens = resp.reasoning_tokens;
    out.latency_ms = resp.latency_ms;
    out.from_cache = resp.from_cache;
    out.billing_source = resp.billing_source;
    out.cost = resp.cost;
    out.allowance_usd = resp.allowance_usd;
    return out;
}

ChatResult Session::answer_probe(
    const std::string & query,
    const std::string & tag,
    std::optional<std::string> reasoning_effort,
    std::optional<int32_t> max_tokens
) {
    auto pkg = recall(query, false);
    json msgs = build_messages(query, "", pkg.read.hits, false, &pkg.profile);

    ChatRequestOptions ro;
    ro.model = cfg_.model;
    ro.max_tokens = max_tokens.value_or(cfg_.reply_max_tokens);
    ro.temperature = cfg_.reply_temperature;
    ro.session_id = cfg_.session_id;
    ro.reasoning_effort = reasoning_effort.has_value() ? reasoning_effort : cfg_.reply_reasoning_effort;
    ro.tag = tag;

    LLMResponse resp = llm_->chat(msgs, ro);
    ChatResult out;
    out.reply = resp.content;
    out.model = resp.model;
    out.finish_reason = resp.finish_reason;
    out.tool_calls = resp.tool_calls;
    out.recall = std::move(pkg.read);
    out.prompt_tokens = resp.prompt_tokens;
    out.completion_tokens = resp.completion_tokens;
    out.cached_tokens = resp.cached_tokens;
    out.reasoning_tokens = resp.reasoning_tokens;
    out.latency_ms = resp.latency_ms;
    out.from_cache = resp.from_cache;
    out.billing_source = resp.billing_source;
    out.cost = resp.cost;
    out.allowance_usd = resp.allowance_usd;
    return out;
}

void Session::save(const std::string & npz_path) {
    // Wait for the worker queue to become idle without aborting on a historical worker_err_,
    // so the store snapshot is consistent and save() remains resilient after earlier failed writes.
    {
        std::unique_lock<std::mutex> lk(q_mu_);
        idle_cv_.wait(lk, [&]() { return queue_.empty() && !worker_busy_; });
    }
    store_->save(npz_path);
}

void Session::load(const std::string & npz_path) {
    drain();
    recent_turns_.clear();
    recent_seqs_.clear();
    pending_flush_.clear();
    pending_seqs_.clear();
    prev_flushed_.clear();
    recent_user_notes_.clear();
    {
        std::lock_guard<std::mutex> lk(win_mu_);
        live_turns_.clear();
        flushed_through_seq_ = 0;
    }
    store_->load(npz_path);
    cur_day_ = store_->cur_day();
    cur_day_atomic_.store(cur_day_);
}

}  // namespace mk
