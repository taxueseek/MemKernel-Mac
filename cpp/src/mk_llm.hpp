#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mk {

constexpr const char * kOpenCodeGoBase = "https://opencode.ai/inference/go";
constexpr const char * kEnv = "OPENAI_API_KEY";

class BillingViolationError : public std::runtime_error { using std::runtime_error::runtime_error; };
class LLMRequestError : public std::runtime_error { using std::runtime_error::runtime_error; };

struct LLMConfig {
    std::string provider = "openai_compatible", base_url = "https://api.openai.com/v1";
    std::string model = "deepseek-flash", fast_model, api_key;
    std::string api_key_env = kEnv;
    std::optional<std::string> reasoning_effort;
    std::string json_schema_mode = "strict", user_agent = "memkernel/1.0";
    std::map<std::string, std::string> extra_headers;
    double timeout_s = 90.0;
    int32_t max_retries = 4;
    double min_interval_s = 0.02;
    bool use_cache = false, enforce_go_billing = false;
    std::string cache_dir = ".memkernel_cache/llm", audit_path = ".memkernel_cache/llm_audit.jsonl";
    std::string default_session_id = "memkernel-default", usage_url;
};

struct LLMResponse {
    std::string content, model, finish_reason = "stop", billing_source;
    nlohmann::json tool_calls = nlohmann::json::array(), raw_usage = nlohmann::json::object();
    int64_t prompt_tokens = 0, completion_tokens = 0, reasoning_tokens = 0, cached_tokens = 0;
    double cost = 0.0, allowance_usd = 0.0, latency_ms = 0.0;
    bool from_cache = false;

    nlohmann::json to_cache_json() const;
    static LLMResponse from_cache_json(const nlohmann::json & j);
};

struct ChatRequestOptions {
    std::string model, session_id, tag;
    int32_t max_tokens = 512;
    double temperature = 0.0;
    std::optional<nlohmann::json> response_format, tools, tool_choice;
    std::optional<std::string> reasoning_effort;
    std::optional<bool> use_cache;
};

struct GoBillingInfo { std::string billing_source; double cost = 0.0, allowance_usd = 0.0; };

std::optional<nlohmann::json> extract_json_object(const std::string & text);
GoBillingInfo verify_go_billing(const nlohmann::json & usage);
std::string llm_cache_key(const nlohmann::json & payload);

class LLMClient {
public:
    using OverrideFn = std::function<std::optional<LLMResponse>(const nlohmann::json &, const std::string &, const std::string &)>;
    using StreamDeltaFn = std::function<void(const std::string &)>;

    explicit LLMClient(const LLMConfig & cfg, OverrideFn override_fn = nullptr);

    const LLMConfig & config() const { return cfg_; }
    const std::string & chat_url() const { return chat_url_; }
    void set_override_handler(OverrideFn fn) { std::lock_guard<std::mutex> lk(mu_); override_fn_ = std::move(fn); }

    LLMResponse chat(const nlohmann::json & messages, const ChatRequestOptions & opts = {});
    std::pair<std::optional<nlohmann::json>, LLMResponse> chat_json(const nlohmann::json & messages, const std::string & schema_name, const nlohmann::json & schema, const ChatRequestOptions & opts = {});
    LLMResponse chat_stream(const nlohmann::json & messages, const StreamDeltaFn & on_delta, const ChatRequestOptions & opts = {});
    nlohmann::json get_usage();
    nlohmann::json stats_json() const;

private:
    std::string resolve_api_key() const;
    std::string cache_file_path(const std::string & model, const std::string & key) const;
    nlohmann::json build_payload(const nlohmann::json & messages, const ChatRequestOptions & opts, bool stream) const;
    std::vector<std::string> build_headers(const std::string & session_id) const;
    nlohmann::json http_json(const std::string & url, const nlohmann::json * payload, const std::string & session_id);
    LLMResponse http_stream(const std::string & url, const nlohmann::json & payload, const std::string & session_id, const std::string & req_model, const StreamDeltaFn & on_delta);
    void record_audit(const LLMResponse & resp, const std::string & session_id, const std::string & tag) const;
    void record_live_stats(const LLMResponse & resp);

    LLMConfig cfg_;
    std::string base_url_, chat_url_;
    OverrideFn override_fn_;
    mutable std::mutex mu_, audit_mu_;
    double last_req_monotonic_ = 0.0, total_allowance_usd_ = 0.0, total_cost_usd_ = 0.0;
    int64_t n_live_calls_ = 0, n_cache_hits_ = 0, total_prompt_tokens_ = 0, total_completion_tokens_ = 0;
    int64_t total_reasoning_tokens_ = 0, total_cached_tokens_ = 0;
    std::vector<double> live_latencies_ms_;
};

}  // namespace mk
