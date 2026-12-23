#include "mk_llm.hpp"
#include "mk_text.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>

namespace mk {

using json = nlohmann::json;

namespace {

inline double monotonic_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline double py_round(double x, int nd) {
    double p = 1.0; for (int i = 0; i < nd; ++i) p *= 10.0;
    return std::nearbyint(x * p) / p;
}
std::string now_str() {
    std::time_t t = std::time(nullptr); std::tm tm_b{}; localtime_r(&t, &tm_b);
    char buf[32]; std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm_b);
    return buf;
}
std::string trim_ws(std::string s) {
    size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}
bool starts_with(const std::string & s, const std::string & p) { return s.size() >= p.size() && s.compare(0, p.size(), p) == 0; }
bool ends_with(const std::string & s, const std::string & p) { return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0; }

void load_dotenv_file(const std::filesystem::path & path) {
    std::ifstream ifs(path);
    for (std::string line; std::getline(ifs, line);) {
        line = trim_ws(line);
        if (line.empty() || line[0] == '#') continue;
        auto eq = line.find('='); if (eq == std::string::npos) continue;
        std::string k = trim_ws(line.substr(0, eq)), v = trim_ws(line.substr(eq + 1));
        if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') || (v.front() == '\'' && v.back() == '\''))) v = v.substr(1, v.size() - 2);
        if (!k.empty() && !v.empty()) setenv(k.c_str(), v.c_str(), 0);
    }
}

void ensure_curl_and_env() {
    static std::once_flag once;
    std::call_once(once, []() {
        curl_global_init(CURL_GLOBAL_DEFAULT);
        load_dotenv_file(".env");
        if (const char * xdg = std::getenv("XDG_CONFIG_HOME"); xdg && xdg[0]) load_dotenv_file(std::filesystem::path(xdg) / "memkernel" / ".env");
        else if (const char * home = std::getenv("HOME"); home && home[0]) load_dotenv_file(std::filesystem::path(home) / ".config" / "memkernel" / ".env");
    });
}

size_t curl_str_cb(char * ptr, size_t sz, size_t nm, void * ud) {
    static_cast<std::string *>(ud)->append(ptr, sz * nm); return sz * nm;
}
size_t curl_hdr_cb(char * ptr, size_t sz, size_t nm, void * ud) {
    std::string line(ptr, sz * nm), low = to_lower_utf8(line);
    if (starts_with(low, "retry-after:")) *static_cast<std::string *>(ud) = trim_ws(line.substr(12));
    return sz * nm;
}

struct SseState {
    std::string buf, content, model, finish = "stop", raw_err;
    json usage = json::object();
    LLMClient::StreamDeltaFn on_delta;
};

size_t curl_sse_cb(char * ptr, size_t sz, size_t nm, void * ud) {
    size_t tot = sz * nm;
    auto & st = *static_cast<SseState *>(ud);
    st.buf.append(ptr, tot);
    if (st.raw_err.size() < 1000) st.raw_err.append(ptr, std::min(tot, 1000 - st.raw_err.size()));
    size_t pos = 0;
    for (size_t nl; (nl = st.buf.find('\n', pos)) != std::string::npos; pos = nl + 1) {
        std::string line = st.buf.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!starts_with(line, "data:")) continue;
        std::string data = trim_ws(line.substr(5));
        if (data.empty() || data == "[DONE]") continue;
        try {
            json ch = json::parse(data);
            if (ch.contains("model") && ch["model"].is_string()) st.model = ch["model"].get<std::string>();
            if (ch.contains("usage") && ch["usage"].is_object()) st.usage = ch["usage"];
            if (ch.contains("choices") && ch["choices"].is_array() && !ch["choices"].empty()) {
                const auto & c0 = ch["choices"][0];
                if (c0.contains("finish_reason") && c0["finish_reason"].is_string()) st.finish = c0["finish_reason"].get<std::string>();
                if (c0.contains("delta") && c0["delta"].is_object() && c0["delta"].contains("content") && c0["delta"]["content"].is_string()) {
                    std::string piece = c0["delta"]["content"].get<std::string>();
                    if (!piece.empty()) { st.content += piece; if (st.on_delta) st.on_delta(piece); }
                }
            }
        } catch (...) {}
    }
    if (pos) st.buf.erase(0, pos);
    return tot;
}

void write_cache_atomic(const std::string & cfile, const LLMResponse & resp) {
    if (cfile.empty() || resp.finish_reason == "length") return;
    std::filesystem::path cp(cfile), tmp(cfile + ".tmp");
    std::filesystem::create_directories(cp.parent_path());
    { std::ofstream ofs(tmp, std::ios::trunc); ofs << resp.to_cache_json().dump(-1, ' ', false, json::error_handler_t::replace); }
    std::filesystem::rename(tmp, cp);
}

void fill_usage_fields(LLMResponse & resp, const json & usage, bool enforce_go) {
    if (enforce_go) {
        if (usage.empty()) throw BillingViolationError("missing usage metadata in OpenCode Go response");
        auto bi = verify_go_billing(usage);
        resp.billing_source = bi.billing_source; resp.cost = bi.cost; resp.allowance_usd = bi.allowance_usd;
    } else {
        resp.billing_source = (usage.contains("opencode") && usage["opencode"].is_object())
            ? usage["opencode"].value("billing_source", std::string("standard")) : "standard";
        resp.cost = (usage.contains("cost") && usage["cost"].is_number()) ? usage["cost"].get<double>() : 0.0;
    }
    if (usage.is_object()) {
        resp.prompt_tokens = usage.value("prompt_tokens", int64_t(0));
        resp.completion_tokens = usage.value("completion_tokens", int64_t(0));
        if (usage.contains("completion_tokens_details") && usage["completion_tokens_details"].is_object())
            resp.reasoning_tokens = usage["completion_tokens_details"].value("reasoning_tokens", int64_t(0));
        if (usage.contains("prompt_tokens_details") && usage["prompt_tokens_details"].is_object())
            resp.cached_tokens = usage["prompt_tokens_details"].value("cached_tokens", int64_t(0));
    }
}

}  // namespace

json LLMResponse::to_cache_json() const {
    return {{"content", content}, {"model", model}, {"finish_reason", finish_reason}, {"tool_calls", tool_calls},
            {"prompt_tokens", prompt_tokens}, {"completion_tokens", completion_tokens}, {"reasoning_tokens", reasoning_tokens},
            {"cached_tokens", cached_tokens}, {"billing_source", billing_source}, {"cost", cost},
            {"allowance_usd", allowance_usd}, {"latency_ms", latency_ms}, {"raw_usage", raw_usage}};
}

LLMResponse LLMResponse::from_cache_json(const json & d) {
    LLMResponse r;
    r.content = d.value("content", std::string("")); r.model = d.value("model", std::string(""));
    r.finish_reason = d.value("finish_reason", std::string("stop"));
    if (d.contains("tool_calls") && d["tool_calls"].is_array()) r.tool_calls = d["tool_calls"];
    r.prompt_tokens = d.value("prompt_tokens", int64_t(0)); r.completion_tokens = d.value("completion_tokens", int64_t(0));
    r.reasoning_tokens = d.value("reasoning_tokens", int64_t(0)); r.cached_tokens = d.value("cached_tokens", int64_t(0));
    r.billing_source = d.value("billing_source", std::string("")); r.cost = d.value("cost", 0.0);
    r.allowance_usd = d.value("allowance_usd", 0.0); r.latency_ms = d.value("latency_ms", 0.0);
    r.from_cache = true;
    if (d.contains("raw_usage") && d["raw_usage"].is_object()) r.raw_usage = d["raw_usage"];
    return r;
}

std::optional<json> extract_json_object(const std::string & text) {
    std::string s = trim_ws(text);
    if (s.empty()) return std::nullopt;
    try { auto j = json::parse(s); if (j.is_object()) return j; } catch (...) {}
    auto lo = s.find('{'), hi = s.rfind('}');
    if (lo != std::string::npos && hi != std::string::npos && hi > lo) {
        try { auto j = json::parse(s.substr(lo, hi - lo + 1)); if (j.is_object()) return j; } catch (...) {}
    }
    return std::nullopt;
}

GoBillingInfo verify_go_billing(const json & usage) {
    if (!usage.is_object() || !usage.contains("opencode") || !usage["opencode"].is_object())
        throw BillingViolationError("missing usage.opencode metadata: " + usage.dump());
    const auto & oc = usage["opencode"];
    std::string src = oc.value("billing_source", std::string(""));
    double cost = (oc.contains("cost") && oc["cost"].is_number()) ? oc["cost"].get<double>()
                : ((usage.contains("cost") && usage["cost"].is_number()) ? usage["cost"].get<double>() : -1.0);
    double allow = 0.0;
    for (const char * k : {"allowance", "allowance_usd", "usage_usd"})
        if (oc.contains(k) && oc[k].is_number()) { allow = oc[k].get<double>(); break; }
    if ((src != "go" && src != "go-plus") || cost != 0.0)
        throw BillingViolationError("OpenCode Go circuit breaker tripped: billing_source='" + src + "', cost=" + std::to_string(cost));
    return {src, cost, allow};
}

std::string llm_cache_key(const json & payload) {
    return sha256_text(payload.dump(-1, ' ', false, json::error_handler_t::replace));
}

LLMClient::LLMClient(const LLMConfig & cfg, OverrideFn ov) : cfg_(cfg), override_fn_(std::move(ov)) {
    base_url_ = cfg_.base_url;
    while (!base_url_.empty() && base_url_.back() == '/') base_url_.pop_back();
    chat_url_ = ends_with(base_url_, "/chat/completions") ? base_url_ : (base_url_ + "/chat/completions");
    if (cfg_.enforce_go_billing) {
        std::string pref = std::string(kOpenCodeGoBase) + "/";
        if (!starts_with(chat_url_, pref)) throw BillingViolationError("refusing non-Go chat endpoint: " + chat_url_);
        if (!cfg_.usage_url.empty() && !starts_with(cfg_.usage_url, pref)) throw BillingViolationError("refusing non-Go usage endpoint: " + cfg_.usage_url);
    }
}

std::string LLMClient::resolve_api_key() const {
    if (!cfg_.api_key.empty()) return cfg_.api_key;
    ensure_curl_and_env();
    const char * v = std::getenv(cfg_.api_key_env.c_str());
    return v ? trim_ws(v) : "";
}

std::string LLMClient::cache_file_path(const std::string & model, const std::string & key) const {
    if (cfg_.cache_dir.empty()) return "";
    std::string sm = model; for (char & c : sm) if (c == '/' || c == ':') c = '_';
    return (std::filesystem::path(cfg_.cache_dir) / sm / key.substr(0, 2) / (key + ".json")).string();
}

json LLMClient::build_payload(const json & messages, const ChatRequestOptions & opts, bool stream) const {
    json p = {{"model", opts.model.empty() ? cfg_.model : opts.model}, {"messages", messages},
              {"max_tokens", int64_t(opts.max_tokens)}, {"temperature", opts.temperature}};
    auto eff = opts.reasoning_effort ? opts.reasoning_effort : cfg_.reasoning_effort;
    if (eff && !eff->empty()) p["reasoning_effort"] = *eff;
    if (opts.response_format) p["response_format"] = *opts.response_format;
    if (opts.tools) p["tools"] = *opts.tools;
    if (opts.tool_choice) p["tool_choice"] = *opts.tool_choice;
    if (stream) { p["stream"] = true; p["stream_options"] = {{"include_usage", true}}; }
    return p;
}

std::vector<std::string> LLMClient::build_headers(const std::string & sid) const {
    std::vector<std::string> h = {"Content-Type: application/json", "User-Agent: " + cfg_.user_agent};
    if (std::string k = resolve_api_key(); !k.empty()) h.push_back("Authorization: Bearer " + k);
    for (const auto & [k, v] : cfg_.extra_headers) h.push_back(k + ": " + v);
    std::string s = sid.empty() ? cfg_.default_session_id : sid;
    if (!s.empty() && cfg_.enforce_go_billing) h.push_back("x-opencode-session: " + s);
    return h;
}

json LLMClient::http_json(const std::string & url, const json * payload, const std::string & sid) {
    ensure_curl_and_env();
    const std::string body = payload ? payload->dump(-1, ' ', false, json::error_handler_t::replace) : "";
    const auto hdrs = build_headers(sid);
    std::mt19937 rng(std::random_device{}());
    std::string last_err;
    const long t_ms = static_cast<long>(std::max(1000.0, cfg_.timeout_s * 1000.0));

    for (int att = 0; att <= cfg_.max_retries; ++att) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            double wait = cfg_.min_interval_s - (monotonic_sec() - last_req_monotonic_);
            if (wait > 0.0) std::this_thread::sleep_for(std::chrono::duration<double>(wait));
            last_req_monotonic_ = monotonic_sec();
        }
        CURL * easy = curl_easy_init();
        if (!easy) throw LLMRequestError("curl_easy_init failed");
        curl_slist * sl = nullptr; for (const auto & h : hdrs) sl = curl_slist_append(sl, h.c_str());
        std::string resp_body, retry_after; long code = 0;
        curl_easy_setopt(easy, CURLOPT_URL, url.c_str());
        curl_easy_setopt(easy, CURLOPT_HTTPHEADER, sl);
        curl_easy_setopt(easy, CURLOPT_USERAGENT, cfg_.user_agent.c_str());
        curl_easy_setopt(easy, CURLOPT_WRITEFUNCTION, curl_str_cb);
        curl_easy_setopt(easy, CURLOPT_WRITEDATA, &resp_body);
        curl_easy_setopt(easy, CURLOPT_HEADERFUNCTION, curl_hdr_cb);
        curl_easy_setopt(easy, CURLOPT_HEADERDATA, &retry_after);
        curl_easy_setopt(easy, CURLOPT_TIMEOUT_MS, t_ms);
        curl_easy_setopt(easy, CURLOPT_CONNECTTIMEOUT_MS, std::min<long>(15000, t_ms));
        curl_easy_setopt(easy, CURLOPT_NOSIGNAL, 1L);
        if (payload) { curl_easy_setopt(easy, CURLOPT_POST, 1L); curl_easy_setopt(easy, CURLOPT_POSTFIELDS, body.data()); curl_easy_setopt(easy, CURLOPT_POSTFIELDSIZE, long(body.size())); }
        else curl_easy_setopt(easy, CURLOPT_HTTPGET, 1L);
        CURLcode rc = curl_easy_perform(easy);
        curl_easy_getinfo(easy, CURLINFO_RESPONSE_CODE, &code);
        curl_slist_free_all(sl); curl_easy_cleanup(easy);

        auto backoff = [&](double cap) {
            std::uniform_real_distribution<double> j(0.1, 0.4);
            std::this_thread::sleep_for(std::chrono::duration<double>(std::min(cap, std::pow(1.5, att) + j(rng))));
        };
        if (rc != CURLE_OK) { last_err = curl_easy_strerror(rc); if (att < cfg_.max_retries) { backoff(15.0); continue; } throw LLMRequestError("request error: " + last_err); }
        if (code < 200 || code >= 300) {
            if ((code == 429 || code == 500 || code == 502 || code == 503 || code == 504) && att < cfg_.max_retries) {
                if (!retry_after.empty() && std::all_of(retry_after.begin(), retry_after.end(), ::isdigit))
                    std::this_thread::sleep_for(std::chrono::duration<double>(std::stod(retry_after)));
                else backoff(20.0);
                last_err = "HTTP " + std::to_string(code); continue;
            }
            throw LLMRequestError("HTTP " + std::to_string(code) + " from " + url + ": " + resp_body.substr(0, 500));
        }
        try { return json::parse(resp_body); }
        catch (const std::exception & e) { last_err = e.what(); if (att < cfg_.max_retries) { backoff(15.0); continue; } throw LLMRequestError("JSON parse error: " + last_err); }
    }
    throw LLMRequestError("exhausted retries: " + last_err);
}

LLMResponse LLMClient::http_stream(const std::string & url, const json & payload, const std::string & sid, const std::string & req_model, const StreamDeltaFn & on_delta) {
    ensure_curl_and_env();
    std::string body = payload.dump(-1, ' ', false, json::error_handler_t::replace);
    auto hdrs = build_headers(sid);
    SseState st; st.model = req_model; st.on_delta = on_delta;
    CURL * easy = curl_easy_init();
    if (!easy) throw LLMRequestError("curl_easy_init failed");
    curl_slist * sl = nullptr; for (const auto & h : hdrs) sl = curl_slist_append(sl, h.c_str());
    long t_ms = static_cast<long>(std::max(1000.0, cfg_.timeout_s * 1000.0)), code = 0;
    curl_easy_setopt(easy, CURLOPT_URL, url.c_str());
    curl_easy_setopt(easy, CURLOPT_HTTPHEADER, sl);
    curl_easy_setopt(easy, CURLOPT_USERAGENT, cfg_.user_agent.c_str());
    curl_easy_setopt(easy, CURLOPT_WRITEFUNCTION, curl_sse_cb);
    curl_easy_setopt(easy, CURLOPT_WRITEDATA, &st);
    curl_easy_setopt(easy, CURLOPT_TIMEOUT_MS, t_ms);
    curl_easy_setopt(easy, CURLOPT_CONNECTTIMEOUT_MS, std::min<long>(15000, t_ms));
    curl_easy_setopt(easy, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(easy, CURLOPT_POST, 1L);
    curl_easy_setopt(easy, CURLOPT_POSTFIELDS, body.data());
    curl_easy_setopt(easy, CURLOPT_POSTFIELDSIZE, long(body.size()));
    double t0 = monotonic_sec();
    CURLcode rc = curl_easy_perform(easy);
    double lat = (monotonic_sec() - t0) * 1000.0;
    curl_easy_getinfo(easy, CURLINFO_RESPONSE_CODE, &code);
    curl_slist_free_all(sl); curl_easy_cleanup(easy);
    if (rc != CURLE_OK) throw LLMRequestError(std::string("stream error: ") + curl_easy_strerror(rc));
    if (code < 200 || code >= 300) throw LLMRequestError("HTTP " + std::to_string(code) + ": " + st.raw_err.substr(0, 500));

    LLMResponse resp;
    resp.content = std::move(st.content); resp.model = st.model.empty() ? req_model : st.model;
    resp.finish_reason = st.finish; resp.latency_ms = lat; resp.raw_usage = st.usage;
    fill_usage_fields(resp, st.usage, cfg_.enforce_go_billing);
    return resp;
}

void LLMClient::record_audit(const LLMResponse & r, const std::string & sid, const std::string & tag) const {
    if (cfg_.audit_path.empty()) return;
    json row = {{"ts", now_str()}, {"tag", tag}, {"model", r.model}, {"session_id", sid}, {"from_cache", r.from_cache},
                {"latency_ms", py_round(r.latency_ms, 1)}, {"finish_reason", r.finish_reason},
                {"prompt_tokens", r.prompt_tokens}, {"completion_tokens", r.completion_tokens},
                {"reasoning_tokens", r.reasoning_tokens}, {"cached_tokens", r.cached_tokens},
                {"billing_source", r.billing_source}, {"cost", r.cost}, {"allowance_usd", py_round(r.allowance_usd, 6)}};
    try {
        std::lock_guard<std::mutex> lk(audit_mu_);
        std::filesystem::path p(cfg_.audit_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream(p, std::ios::app) << row.dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
    } catch (...) {}
}

void LLMClient::record_live_stats(const LLMResponse & r) {
    std::lock_guard<std::mutex> lk(mu_);
    n_live_calls_ += 1; total_prompt_tokens_ += r.prompt_tokens; total_completion_tokens_ += r.completion_tokens;
    total_reasoning_tokens_ += r.reasoning_tokens; total_cached_tokens_ += r.cached_tokens;
    total_allowance_usd_ += r.allowance_usd; total_cost_usd_ += r.cost; live_latencies_ms_.push_back(r.latency_ms);
}

LLMResponse LLMClient::chat(const json & messages, const ChatRequestOptions & opts) {
    const std::string m = opts.model.empty() ? cfg_.model : opts.model;
    const std::string sid = opts.session_id.empty() ? cfg_.default_session_id : opts.session_id;
    const json payload = build_payload(messages, opts, false);
    const std::string key = llm_cache_key(payload);

    OverrideFn ov; { std::lock_guard<std::mutex> lk(mu_); ov = override_fn_; }
    if (ov) {
        if (auto got = ov(payload, key, opts.tag)) {
            if (got->from_cache) { std::lock_guard<std::mutex> lk(mu_); n_cache_hits_ += 1; } else record_live_stats(*got);
            record_audit(*got, sid, opts.tag);
            return *got;
        }
    }

    const std::string cfile = opts.use_cache.value_or(cfg_.use_cache) ? cache_file_path(m, key) : "";
    if (!cfile.empty() && std::filesystem::exists(cfile)) {
        std::ifstream ifs(cfile); LLMResponse resp = LLMResponse::from_cache_json(json::parse(ifs));
        { std::lock_guard<std::mutex> lk(mu_); n_cache_hits_ += 1; }
        record_audit(resp, sid, opts.tag); return resp;
    }

    double t0 = monotonic_sec();
    json raw = http_json(chat_url_, &payload, sid);
    double lat = (monotonic_sec() - t0) * 1000.0;
    json usage = (raw.contains("usage") && raw["usage"].is_object()) ? raw["usage"] : json::object();
    if (!raw.contains("choices") || !raw["choices"].is_array() || raw["choices"].empty())
        throw LLMRequestError("empty choices in LLM response: " + raw.dump().substr(0, 400));
    const auto & ch0 = raw["choices"][0];
    const auto & msg = (ch0.contains("message") && ch0["message"].is_object()) ? ch0["message"] : json::object();

    LLMResponse resp;
    resp.content = (msg.contains("content") && msg["content"].is_string()) ? msg["content"].get<std::string>() : "";
    resp.model = (raw.contains("model") && raw["model"].is_string()) ? raw["model"].get<std::string>() : m;
    resp.finish_reason = (ch0.contains("finish_reason") && ch0["finish_reason"].is_string()) ? ch0["finish_reason"].get<std::string>() : "stop";
    if (msg.contains("tool_calls") && msg["tool_calls"].is_array()) resp.tool_calls = msg["tool_calls"];
    resp.latency_ms = lat; resp.raw_usage = usage;
    fill_usage_fields(resp, usage, cfg_.enforce_go_billing);
    record_live_stats(resp);
    write_cache_atomic(cfile, resp);
    record_audit(resp, sid, opts.tag);
    return resp;
}

std::pair<std::optional<json>, LLMResponse> LLMClient::chat_json(const json & messages, const std::string & sname, const json & schema, const ChatRequestOptions & opts) {
    std::string mode = to_lower_utf8(cfg_.json_schema_mode.empty() ? "strict" : cfg_.json_schema_mode);
    ChatRequestOptions ro = opts; json rm = messages;
    if (mode == "strict") ro.response_format = {{"type", "json_schema"}, {"json_schema", {{"name", sname}, {"strict", true}, {"schema", schema}}}};
    else if (mode == "json_object") ro.response_format = {{"type", "json_object"}};
    else {
        ro.response_format = std::nullopt;
        if (rm.is_array() && !rm.empty() && rm.back().is_object())
            rm.back()["content"] = rm.back().value("content", std::string("")) + "\n\nRespond ONLY with a valid JSON object.";
    }
    LLMResponse resp = chat(rm, ro);
    if (resp.finish_reason == "length" || clean_text(resp.content).empty()) return {std::nullopt, std::move(resp)};
    return {extract_json_object(resp.content), std::move(resp)};
}

LLMResponse LLMClient::chat_stream(const json & messages, const StreamDeltaFn & on_delta, const ChatRequestOptions & opts) {
    const std::string m = opts.model.empty() ? cfg_.model : opts.model;
    const std::string sid = opts.session_id.empty() ? cfg_.default_session_id : opts.session_id;
    const json pnc = build_payload(messages, opts, false);
    const std::string key = llm_cache_key(pnc);

    OverrideFn ov; { std::lock_guard<std::mutex> lk(mu_); ov = override_fn_; }
    if (ov) {
        if (auto got = ov(pnc, key, opts.tag)) {
            if (on_delta && !got->content.empty()) on_delta(got->content);
            record_live_stats(*got); record_audit(*got, sid, opts.tag); return *got;
        }
    }
    const std::string cfile = opts.use_cache.value_or(cfg_.use_cache) ? cache_file_path(m, key) : "";
    if (!cfile.empty() && std::filesystem::exists(cfile)) {
        std::ifstream ifs(cfile); LLMResponse resp = LLMResponse::from_cache_json(json::parse(ifs));
        if (on_delta && !resp.content.empty()) on_delta(resp.content);
        { std::lock_guard<std::mutex> lk(mu_); n_cache_hits_ += 1; }
        record_audit(resp, sid, opts.tag); return resp;
    }
    LLMResponse resp = http_stream(chat_url_, build_payload(messages, opts, true), sid, m, on_delta);
    record_live_stats(resp);
    write_cache_atomic(cfile, resp);
    record_audit(resp, sid, opts.tag);
    return resp;
}

json LLMClient::get_usage() { return cfg_.usage_url.empty() ? json{{"stats", stats_json()}} : http_json(cfg_.usage_url, nullptr, ""); }

json LLMClient::stats_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    json lat = {{"n", 0}};
    if (!live_latencies_ms_.empty()) {
        auto v = live_latencies_ms_; std::sort(v.begin(), v.end());
        auto pct = [&](double q) {
            double k = double(v.size() - 1) * q; size_t lo = size_t(k), hi = std::min(lo + 1, v.size() - 1);
            return v[lo] + (v[hi] - v[lo]) * (k - double(lo));
        };
        double sum = 0.0; for (double x : v) sum += x;
        lat = {{"n", v.size()}, {"mean", py_round(sum / v.size(), 1)}, {"p50", py_round(pct(0.5), 1)},
               {"p95", py_round(pct(0.95), 1)}, {"min", py_round(v.front(), 1)}, {"max", py_round(v.back(), 1)}};
    }
    return {{"base_url", base_url_}, {"model", cfg_.model}, {"n_live_calls", n_live_calls_}, {"n_cache_hits", n_cache_hits_},
            {"total_prompt_tokens", total_prompt_tokens_}, {"total_completion_tokens", total_completion_tokens_},
            {"total_reasoning_tokens", total_reasoning_tokens_}, {"total_cached_tokens", total_cached_tokens_},
            {"total_allowance_usd", py_round(total_allowance_usd_, 6)}, {"total_cost_usd", py_round(total_cost_usd_, 6)},
            {"live_latency_ms", lat}};
}

}  // namespace mk
