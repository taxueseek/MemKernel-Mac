#include "mk_session.hpp"
#include "mk_text.hpp"

#include <chrono>

namespace mk {

using json = nlohmann::json;

namespace {
inline double steady_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

Session::Session(std::shared_ptr<Store> store, std::shared_ptr<LLMClient> llm, const SessionConfig & sc, const OpsConfig & oc)
    : store_(std::move(store)), llm_(std::move(llm)), cfg_(sc), ops_cfg_(oc),
      updater_(llm_, oc), sleeper_(llm_, oc), last_activity_s_(steady_sec()),
      pause_gate_(std::make_shared<GpuPauseGate>()) {
    if (cfg_.model.empty() && llm_) cfg_.model = llm_->config().model;
    if (store_) { cur_day_ = store_->cur_day(); cur_day_atomic_.store(cur_day_); store_->set_pause_gate(pause_gate_); }
    worker_ = std::thread(&Session::worker_loop, this);
    pf_thread_ = std::thread(&Session::prefetch_loop, this);
}

Session::~Session() {
    if (pause_gate_) pause_gate_->shutdown();
    { std::lock_guard<std::mutex> lk(pf_mu_); pf_stop_ = true; pf_pending_.reset(); }
    pf_gen_.fetch_add(1, std::memory_order_release);
    pf_cv_.notify_all(); pf_done_cv_.notify_all();
    if (pf_thread_.joinable()) pf_thread_.join();
    { std::lock_guard<std::mutex> lk(q_mu_); stop_ = true; }
    q_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void Session::record_write_error(const std::exception_ptr & eptr) {
    std::string msg = "unknown error";
    try { if (eptr) std::rethrow_exception(eptr); }
    catch (const std::exception & e) { if (e.what() && e.what()[0]) msg = e.what(); }
    catch (...) {}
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
            job = std::move(queue_.front()); queue_.pop_front(); worker_busy_ = true;
        }
        try {
            switch (job.kind) {
                case JobKind::INGEST_TURN: exec_ingest_turn(job); break;
                case JobKind::ADVANCE_DAY: if (job.sleep_prom) job.sleep_prom->set_value(exec_advance_day(job.day, job.flag1)); break;
                case JobKind::SLEEP_NOW: if (job.sleep_prom) job.sleep_prom->set_value(exec_sleep_now(job.flag1, job.flag2)); break;
                case JobKind::END_DAY: if (job.sleep_prom) job.sleep_prom->set_value(exec_end_day(job.day)); break;
                case JobKind::INGEST_SUBAGENT_REPORT: if (job.tool_prom) job.tool_prom->set_value(exec_ingest_subagent(job.user, job.tool, job.day)); break;
                case JobKind::FLUSH:
                    if (job.flag1 && !recent_turns_.empty()) {
                        pending_flush_.insert(pending_flush_.end(), recent_turns_.begin(), recent_turns_.end()); recent_turns_.clear();
                        pending_seqs_.insert(pending_seqs_.end(), recent_seqs_.begin(), recent_seqs_.end()); recent_seqs_.clear();
                    }
                    flush_pending_worker(true, job.flag1);
                    if (job.flush_prom) job.flush_prom->set_value();
                    break;
            }
        } catch (...) {
            auto ep = std::current_exception(); record_write_error(ep);
            if (job.flush_prom) job.flush_prom->set_exception(ep);
            else if (job.sleep_prom) job.sleep_prom->set_exception(ep);
            else if (job.tool_prom) job.tool_prom->set_exception(ep);
            else { std::lock_guard<std::mutex> lk(q_mu_); if (!worker_err_) worker_err_ = ep; }
        }
        { std::lock_guard<std::mutex> lk(q_mu_); worker_busy_ = false; }
        idle_cv_.notify_all();
    }
}

size_t Session::live_turns_soft_cap() const {
    size_t keep = cfg_.window_k > 0 ? size_t(cfg_.window_k) : 0;
    return std::max<size_t>(keep + size_t(std::max<int32_t>(1, ops_cfg_.evict_chunk)) * 2, 16);
}

void Session::trim_live_turns_locked() {
    size_t keep = cfg_.window_k > 0 ? size_t(cfg_.window_k) : 0;
    while (live_turns_.size() > keep && live_turns_.front().seq <= flushed_through_seq_) live_turns_.pop_front();
    // Never drop turns still awaiting commit; only bound turns whose commit already failed.
    size_t cap = live_turns_soft_cap();
    while (live_turns_.size() > cap && live_turns_.front().seq <= failed_through_seq_) live_turns_.pop_front();
}

void Session::mark_flushed_through(uint64_t max_seq, bool clear_w) {
    std::lock_guard<std::mutex> lk(win_mu_);
    flushed_through_seq_ = std::max(flushed_through_seq_, max_seq);
    if (clear_w) while (!live_turns_.empty() && live_turns_.front().seq <= flushed_through_seq_) live_turns_.pop_front();
    else trim_live_turns_locked();
}

void Session::flush_pending_worker(bool force, bool clear_w) {
    if (pending_flush_.empty()) { if (clear_w) mark_flushed_through(0, true); return; }
    if (!force && int32_t(pending_flush_.size()) < std::max<int32_t>(1, ops_cfg_.evict_chunk)) return;
    auto batch = std::move(pending_flush_); pending_flush_.clear();
    uint64_t mseq = 0; for (uint64_t s : pending_seqs_) mseq = std::max(mseq, s);
    pending_seqs_.clear();
    try {
        if (!updater_.process(*store_, batch, cfg_.session_id, prev_flushed_).parse_ok) {
            record_write_error(std::make_exception_ptr(
                std::runtime_error("memory extraction returned no valid JSON; batch not stored")));
        }
    } catch (...) {
        std::lock_guard<std::mutex> lk(win_mu_);
        failed_through_seq_ = std::max(failed_through_seq_, mseq);
        trim_live_turns_locked();
        throw;
    }
    mark_flushed_through(mseq, clear_w);
    if (batch.size() > 2) prev_flushed_.assign(batch.end() - 2, batch.end());
    else prev_flushed_ = std::move(batch);
}

bool Session::should_auto_sleep_worker() const {
    if (!cfg_.auto_sleep_enabled || !store_) return false;
    if (cfg_.auto_sleep_min_turns > 0 && turns_since_sleep_ >= cfg_.auto_sleep_min_turns && store_->pressure() >= cfg_.auto_sleep_pressure) return true;
    return cfg_.auto_sleep_idle_seconds > 0.0 && turns_since_sleep_ > 0 && (steady_sec() - last_activity_s_) >= cfg_.auto_sleep_idle_seconds;
}

void Session::maybe_auto_sleep_worker() {
    if (should_auto_sleep_worker()) {
        auto rep = exec_sleep_now(true, false);
        std::lock_guard<std::mutex> lk(sleep_res_mu_); last_auto_sleep_ = std::move(rep);
    }
}

void Session::push_turn_worker(const Turn & t, uint64_t lseq) {
    turn_counter_atomic_.store(++turn_counter_);
    turns_since_sleep_atomic_.store(++turns_since_sleep_);
    if (!t.user.empty()) {
        recent_user_notes_.push_back(t.user);
        if (recent_user_notes_.size() > 12) recent_user_notes_.erase(recent_user_notes_.begin(), recent_user_notes_.end() - 12);
    }
    if (cfg_.window_k <= 0) {
        pending_flush_.push_back(t); pending_seqs_.push_back(lseq); flush_pending_worker(false);
    } else {
        recent_turns_.push_back(t); recent_seqs_.push_back(lseq);
        if (int32_t(recent_turns_.size()) > cfg_.window_k) {
            pending_flush_.push_back(std::move(recent_turns_.front())); recent_turns_.erase(recent_turns_.begin());
            pending_seqs_.push_back(recent_seqs_.front()); recent_seqs_.erase(recent_seqs_.begin());
            flush_pending_worker(false);
        }
    }
    maybe_auto_sleep_worker();
    last_activity_s_ = steady_sec();
}

void Session::exec_ingest_turn(const Job & j) {
    if (j.day && *j.day > cur_day_) exec_advance_day(*j.day, j.flag1);
    push_turn_worker({cur_day_, j.user, j.assistant, j.tool, turn_counter_}, j.live_seq);
}

std::optional<SleepResult> Session::exec_advance_day(std::optional<int32_t> nd, bool con) {
    std::optional<SleepResult> rep;
    if (con) rep = exec_sleep_now(false, true);
    else {
        if (!recent_turns_.empty()) {
            pending_flush_.insert(pending_flush_.end(), recent_turns_.begin(), recent_turns_.end()); recent_turns_.clear();
            pending_seqs_.insert(pending_seqs_.end(), recent_seqs_.begin(), recent_seqs_.end()); recent_seqs_.clear();
        }
        flush_pending_worker(false, true);
    }
    cur_day_ = nd ? std::max(cur_day_ + 1, *nd) : (cur_day_ + 1);
    cur_day_atomic_.store(cur_day_);
    if (store_) store_->advance_day(cur_day_);
    return rep;
}

SleepResult Session::exec_sleep_now(bool ada, bool fw) {
    if (fw && !recent_turns_.empty()) {
        pending_flush_.insert(pending_flush_.end(), recent_turns_.begin(), recent_turns_.end()); recent_turns_.clear();
        pending_seqs_.insert(pending_seqs_.end(), recent_seqs_.begin(), recent_seqs_.end()); recent_seqs_.clear();
    }
    flush_pending_worker(true, fw);
    auto rep = sleeper_.sleep(*store_, cur_day_, recent_user_notes_, cfg_.session_id);
    turns_since_sleep_ = 0; turns_since_sleep_atomic_.store(0);
    if (ada) { cur_day_ += 1; cur_day_atomic_.store(cur_day_); if (store_) store_->advance_day(cur_day_); }
    return rep;
}

SleepResult Session::exec_end_day(std::optional<int32_t> nd) {
    auto rep = exec_sleep_now(false, true);
    cur_day_ = nd ? std::max(cur_day_ + 1, *nd) : (cur_day_ + 1);
    cur_day_atomic_.store(cur_day_);
    if (store_) store_->advance_day(cur_day_);
    return rep;
}

ToolIngestResult Session::exec_ingest_subagent(const std::string & task, const std::string & report, std::optional<int32_t> day) {
    if (day && *day > cur_day_) exec_advance_day(*day, false);
    std::vector<Turn> prior = prev_flushed_;
    prior.insert(prior.end(), recent_turns_.begin(), recent_turns_.end());
    if (prior.size() > 2) prior.erase(prior.begin(), prior.end() - 2);
    return updater_.tool_ingestor().ingest(*store_, {cur_day_, "Subagent task: " + task, "", report, turn_counter_}, cfg_.session_id, prior);
}

RecallPackage Session::run_recall_fresh(const std::string & qc, bool rh, int32_t mi, int32_t tb, const std::function<bool()> & ac) {
    ReadOptions ro; ro.record_hits = rh; ro.max_items = mi; ro.token_budget = tb;
    RecallPackage pkg;
    pkg.read = store_->read(qc, ro, ac);
    pkg.profile = store_->build_profile_sections(cfg_.profile_max_user, cfg_.profile_max_ai);
    pkg.profile_block = format_profile_block(pkg.profile);
    pkg.recalled_block = format_recalled_block(pkg.read.hits, &pkg.profile);
    pkg.cache_hit = false;
    return pkg;
}

void Session::prefetch_loop() {
    while (true) {
        PrefetchReq req; uint64_t seq0 = 0;
        {
            std::unique_lock<std::mutex> lk(pf_mu_);
            pf_cv_.wait(lk, [&]() { return pf_stop_ || pf_pending_.has_value(); });
            if (pf_stop_) break;
            req = std::move(*pf_pending_); pf_pending_.reset();
            pf_busy_ = true; pf_inflight_ = req;
            seq0 = pf_inflight_seq_ = store_ ? store_->mutation_seq() : 0;
        }
        auto ac = [this, g = req.gen]() { return pf_gen_.load(std::memory_order_acquire) == g; };
        bool ok = false; RecallPackage pkg;
        try { if (store_ && ac()) { pkg = run_recall_fresh(req.query_clean, false, req.max_items, req.token_budget, ac); ok = ac(); } }
        catch (...) { ok = false; }
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            if (ok && store_ && store_->mutation_seq() == seq0 && ac())
                pf_cache_ = {true, req.query_clean, req.max_items, req.token_budget, seq0, std::move(pkg)};
            pf_busy_ = false;
        }
        pf_done_cv_.notify_all();
    }
}

void Session::prefetch(const std::string & pt, std::optional<int32_t> mi, std::optional<int32_t> tb) {
    if (!store_) return;
    std::string qc = clean_text(pt); if (qc.empty()) return;
    int32_t cap = mi.value_or(cfg_.max_recalled_items), bud = tb.value_or(cfg_.read_token_budget);
    uint64_t seq = store_->mutation_seq();
    {
        std::lock_guard<std::mutex> lk(pf_mu_);
        if (pf_cache_.valid && pf_cache_.query_clean == qc && pf_cache_.max_items == cap && pf_cache_.token_budget == bud && pf_cache_.store_seq == seq) return;
        if (pf_busy_ && !pf_pending_ && pf_inflight_.query_clean == qc && pf_inflight_.max_items == cap && pf_inflight_.token_budget == bud && pf_inflight_seq_ == seq) return;
        pf_pending_ = {qc, cap, bud, pf_gen_.fetch_add(1, std::memory_order_acq_rel) + 1};
    }
    if (pause_gate_) pause_gate_->notify_abort();
    pf_cv_.notify_one();
}

void Session::wait_prefetch() {
    std::unique_lock<std::mutex> lk(pf_mu_);
    pf_done_cv_.wait(lk, [&]() { return pf_stop_ || (!pf_pending_ && !pf_busy_); });
}
void Session::pause() { if (pause_gate_) pause_gate_->pause(); }
void Session::resume() { if (pause_gate_) pause_gate_->resume(); }
bool Session::is_paused() const { return pause_gate_ && pause_gate_->is_paused(); }
bool Session::set_gpu_priority(int32_t p) { return mk::set_gpu_priority(p); }
bool Session::set_cpu_affinity(const std::vector<int32_t> & cpus, int32_t nt) { return store_ ? store_->set_cpu_affinity(cpus, nt) : true; }

RecallPackage Session::recall(const std::string & query, bool rh, std::optional<int32_t> mi, std::optional<int32_t> tb) {
    std::string qc = clean_text(query);
    int32_t cap = mi.value_or(cfg_.max_recalled_items), bud = tb.value_or(cfg_.read_token_budget);
    uint64_t seq = store_->mutation_seq();

    auto take_cache = [&](std::unique_lock<std::mutex> & lk) -> std::optional<RecallPackage> {
        if (pf_cache_.valid && pf_cache_.query_clean == qc && pf_cache_.max_items == cap &&
            pf_cache_.token_budget == bud && pf_cache_.store_seq == store_->mutation_seq()) {
            auto pkg = pf_cache_.pkg; pkg.cache_hit = true; lk.unlock();
            if (rh && !pkg.read.hits.empty()) {
                std::vector<uint16_t> ids;
                for (const auto & h : pkg.read.hits) if (!h.is_history) ids.push_back(h.item_id);
                if (!ids.empty()) store_->touch_hits(ids);
            }
            return pkg;
        }
        return std::nullopt;
    };

    {
        std::unique_lock<std::mutex> lk(pf_mu_);
        if (auto c = take_cache(lk)) return std::move(*c);
        bool match_inf = pf_busy_ && !pf_pending_ && pf_inflight_.query_clean == qc && pf_inflight_.max_items == cap && pf_inflight_.token_budget == bud && pf_inflight_seq_ == seq;
        bool match_pen = pf_pending_ && pf_pending_->query_clean == qc && pf_pending_->max_items == cap && pf_pending_->token_budget == bud;
        if (match_inf || match_pen) {
            pf_done_cv_.wait(lk, [&]() { return pf_stop_ || (!pf_pending_ && !pf_busy_); });
            if (auto c = take_cache(lk)) return std::move(*c);
        } else if (pf_busy_ || pf_pending_) {
            pf_pending_.reset(); pf_gen_.fetch_add(1, std::memory_order_acq_rel);
            if (pause_gate_) pause_gate_->notify_abort();
        }
    }
    return run_recall_fresh(qc, rh, cap, bud, nullptr);
}

json Session::build_messages(const std::string & user, const std::string & tool, const std::vector<ReadHit> & hits, bool iw, const ProfileSections * pre_prof) const {
    ProfileSections owned;
    const auto & prof = pre_prof ? *pre_prof : (owned = store_->build_profile_sections(cfg_.profile_max_user, cfg_.profile_max_ai));
    json msgs = json::array({{{"role", "system"}, {"content", build_system_prompt(cfg_.persona_prompt, cfg_.caller_system, format_profile_block(prof))}}});
    if (iw) {
        const std::vector<Turn> hist = recent_turns();
        const size_t cap = live_turns_soft_cap();
        for (size_t i = hist.size() > cap ? hist.size() - cap : 0; i < hist.size(); ++i) {
            const Turn & t = hist[i];
            if (auto u = format_turn_user_content(t.user, t.tool, "", size_t(cfg_.full_context_max_tool_chars)); !u.empty()) msgs.push_back({{"role", "user"}, {"content", u}});
            if (!t.assistant.empty()) msgs.push_back({{"role", "assistant"}, {"content", t.assistant}});
        }
    }
    msgs.push_back({{"role", "user"}, {"content", format_turn_user_content(user, tool, format_recalled_block(hits, &prof), size_t(cfg_.full_context_max_tool_chars))}});
    return msgs;
}

std::vector<Turn> Session::recent_turns() const {
    std::lock_guard<std::mutex> lk(win_mu_);
    std::vector<Turn> out; out.reserve(live_turns_.size());
    for (const auto & lt : live_turns_) out.push_back(lt.turn);
    return out;
}

void Session::ingest_turn_async(const std::string & u, const std::string & a, const std::string & t, std::optional<int32_t> d, bool sodc) {
    uint64_t seq = 0;
    {
        std::lock_guard<std::mutex> lk(win_mu_);
        seq = next_live_seq_++;
        live_turns_.push_back({seq, {d.value_or(cur_day_atomic_.load()), u, a, t, 0}});
        trim_live_turns_locked();
    }
    Job j; j.kind = JobKind::INGEST_TURN; j.user = u; j.assistant = a; j.tool = t; j.day = d; j.live_seq = seq; j.flag1 = sodc;
    { std::lock_guard<std::mutex> lk(q_mu_); queue_.push_back(std::move(j)); }
    q_cv_.notify_one();
}

void Session::drain() {
    std::exception_ptr err;
    { std::unique_lock<std::mutex> lk(q_mu_); idle_cv_.wait(lk, [&]() { return queue_.empty() && !worker_busy_; }); err = worker_err_; worker_err_ = nullptr; }
    if (err) std::rethrow_exception(err);
}
size_t Session::pending_queue_size() const { std::lock_guard<std::mutex> lk(q_mu_); return queue_.size() + (worker_busy_ ? 1 : 0); }
int32_t Session::cur_day() const { return cur_day_atomic_.load(); }
int32_t Session::turn_counter() const { return turn_counter_atomic_.load(); }
int32_t Session::turns_since_sleep() const { return turns_since_sleep_atomic_.load(); }
std::optional<SleepResult> Session::last_auto_sleep() const { std::lock_guard<std::mutex> lk(sleep_res_mu_); return last_auto_sleep_; }
void Session::set_persona_prompt(const std::string & p) { std::lock_guard<std::mutex> lk(win_mu_); cfg_.persona_prompt = p; }
uint64_t Session::write_error_count() const { return write_error_count_.load(std::memory_order_relaxed); }
std::string Session::last_write_error() const { std::lock_guard<std::mutex> lk(write_err_mu_); return last_write_error_; }

void Session::flush(bool iw) {
    auto p = std::make_shared<std::promise<void>>(); auto f = p->get_future();
    Job j; j.kind = JobKind::FLUSH; j.flag1 = iw; j.flush_prom = p;
    { std::lock_guard<std::mutex> lk(q_mu_); queue_.push_back(std::move(j)); }
    q_cv_.notify_one(); f.get();
}
std::optional<SleepResult> Session::advance_day(std::optional<int32_t> nd, bool con) {
    auto p = std::make_shared<std::promise<std::optional<SleepResult>>>(); auto f = p->get_future();
    Job j; j.kind = JobKind::ADVANCE_DAY; j.day = nd; j.flag1 = con; j.sleep_prom = p;
    { std::lock_guard<std::mutex> lk(q_mu_); queue_.push_back(std::move(j)); }
    q_cv_.notify_one(); return f.get();
}
SleepResult Session::sleep_now(bool ada, bool fw) {
    auto p = std::make_shared<std::promise<std::optional<SleepResult>>>(); auto f = p->get_future();
    Job j; j.kind = JobKind::SLEEP_NOW; j.flag1 = ada; j.flag2 = fw; j.sleep_prom = p;
    { std::lock_guard<std::mutex> lk(q_mu_); queue_.push_back(std::move(j)); }
    q_cv_.notify_one(); return f.get().value_or(SleepResult{});
}
SleepResult Session::end_day(std::optional<int32_t> nd) {
    auto p = std::make_shared<std::promise<std::optional<SleepResult>>>(); auto f = p->get_future();
    Job j; j.kind = JobKind::END_DAY; j.day = nd; j.sleep_prom = p;
    { std::lock_guard<std::mutex> lk(q_mu_); queue_.push_back(std::move(j)); }
    q_cv_.notify_one(); return f.get().value_or(SleepResult{});
}
SleepResult Session::end_session() { drain(); return end_day(cur_day_atomic_.load()); }
ToolIngestResult Session::ingest_subagent_report(const std::string & t, const std::string & rp, std::optional<int32_t> d) {
    auto p = std::make_shared<std::promise<ToolIngestResult>>(); auto f = p->get_future();
    Job j; j.kind = JobKind::INGEST_SUBAGENT_REPORT; j.user = t; j.tool = rp; j.day = d; j.tool_prom = p;
    { std::lock_guard<std::mutex> lk(q_mu_); queue_.push_back(std::move(j)); }
    q_cv_.notify_one(); return f.get();
}

static ChatResult to_chat_result(const LLMResponse & resp, ReadResult && rr) {
    return {resp.content, resp.model, resp.finish_reason, resp.tool_calls, std::move(rr),
            resp.prompt_tokens, resp.completion_tokens, resp.cached_tokens, resp.reasoning_tokens,
            resp.latency_ms, resp.from_cache, resp.billing_source, resp.cost, resp.allowance_usd};
}

ChatResult Session::chat(const std::string & u, const std::string & t, std::optional<int32_t> d, bool rh, const std::string & tag,
                         const LLMClient::StreamDeltaFn & on_d, std::optional<std::string> reff, std::optional<int32_t> mt) {
    if (d && *d > cur_day_atomic_.load()) end_day(*d);
    auto pkg = recall(u, rh);
    auto msgs = build_messages(u, t, pkg.read.hits, true, &pkg.profile);
    ChatRequestOptions ro; ro.model = cfg_.model; ro.max_tokens = mt.value_or(cfg_.reply_max_tokens);
    ro.temperature = cfg_.reply_temperature; ro.session_id = cfg_.session_id;
    ro.reasoning_effort = reff ? reff : cfg_.reply_reasoning_effort; ro.tag = tag;
    LLMResponse resp = on_d ? llm_->chat_stream(msgs, on_d, ro) : llm_->chat(msgs, ro);
    ingest_turn_async(u, resp.content, t, std::nullopt, true);
    return to_chat_result(resp, std::move(pkg.read));
}

ChatResult Session::answer_probe(const std::string & q, const std::string & tag, std::optional<std::string> reff, std::optional<int32_t> mt) {
    auto pkg = recall(q, false);
    auto msgs = build_messages(q, "", pkg.read.hits, false, &pkg.profile);
    ChatRequestOptions ro; ro.model = cfg_.model; ro.max_tokens = mt.value_or(cfg_.reply_max_tokens);
    ro.temperature = cfg_.reply_temperature; ro.session_id = cfg_.session_id;
    ro.reasoning_effort = reff ? reff : cfg_.reply_reasoning_effort; ro.tag = tag;
    return to_chat_result(llm_->chat(msgs, ro), std::move(pkg.read));
}

void Session::save(const std::string & p) {
    { std::unique_lock<std::mutex> lk(q_mu_); idle_cv_.wait(lk, [&]() { return queue_.empty() && !worker_busy_; }); }
    store_->save(p);
}

void Session::load(const std::string & p) {
    drain();
    recent_turns_.clear(); recent_seqs_.clear(); pending_flush_.clear(); pending_seqs_.clear();
    prev_flushed_.clear(); recent_user_notes_.clear();
    { std::lock_guard<std::mutex> lk(win_mu_); live_turns_.clear(); flushed_through_seq_ = 0; failed_through_seq_ = 0; }
    store_->load(p);
    cur_day_ = store_->cur_day(); cur_day_atomic_.store(cur_day_);
}

}  // namespace mk
