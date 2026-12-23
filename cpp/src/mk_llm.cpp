#include "mk_llm.hpp"
#include "mk_text.hpp"

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <winhttp.h>
#else
#  include <dlfcn.h>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <thread>

namespace mk {

using json = nlohmann::json;

namespace {

#ifdef _WIN32
// ================================================================ Native Windows WinHTTP transport
std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return L"";
    std::wstring out(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
    return out;
}

std::string wide_to_utf8(const std::wstring & ws) {
    if (ws.empty()) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return "";
    std::string out(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), out.data(), n, nullptr, nullptr);
    return out;
}

std::string win32_error_str(DWORD err) {
    return "WinHTTP error " + std::to_string(static_cast<unsigned long>(err));
}

struct WinHttpHandle {
    HINTERNET h = nullptr;
    WinHttpHandle() = default;
    explicit WinHttpHandle(HINTERNET handle) : h(handle) {}
    ~WinHttpHandle() {
        if (h) WinHttpCloseHandle(h);
    }
    WinHttpHandle(const WinHttpHandle &) = delete;
    WinHttpHandle & operator=(const WinHttpHandle &) = delete;
    HINTERNET get() const { return h; }
    explicit operator bool() const { return h != nullptr; }
};

struct ParsedWinUrl {
    bool is_https = false;
    std::wstring host;
    INTERNET_PORT port = INTERNET_DEFAULT_HTTP_PORT;
    std::wstring path_and_query;
};

ParsedWinUrl parse_winhttp_url(const std::string & url) {
    std::wstring url_w = utf8_to_wide(url);
    std::vector<wchar_t> host_buf(url_w.size() + 2, L'\0');
    std::vector<wchar_t> path_buf(url_w.size() + 2, L'\0');
    std::vector<wchar_t> extra_buf(url_w.size() + 2, L'\0');

    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    uc.lpszHostName = host_buf.data();
    uc.dwHostNameLength = static_cast<DWORD>(host_buf.size());
    uc.lpszUrlPath = path_buf.data();
    uc.dwUrlPathLength = static_cast<DWORD>(path_buf.size());
    uc.lpszExtraInfo = extra_buf.data();
    uc.dwExtraInfoLength = static_cast<DWORD>(extra_buf.size());

    if (!WinHttpCrackUrl(url_w.c_str(), static_cast<DWORD>(url_w.size()), 0, &uc)) {
        throw LLMRequestError("invalid URL for WinHTTP: " + url + " (" + win32_error_str(GetLastError()) + ")");
    }
    ParsedWinUrl out;
    out.is_https = (uc.nScheme == INTERNET_SCHEME_HTTPS);
    out.host.assign(uc.lpszHostName, uc.dwHostNameLength);
    out.port = uc.nPort;
    out.path_and_query.assign(uc.lpszUrlPath, uc.dwUrlPathLength);
    if (uc.dwExtraInfoLength > 0) {
        out.path_and_query.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    }
    if (out.path_and_query.empty()) out.path_and_query = L"/";
    return out;
}

std::wstring build_winhttp_headers(const std::vector<std::string> & hdr_lines) {
    std::wstring out;
    for (const auto & h : hdr_lines) {
        std::string low = h.substr(0, std::min<size_t>(11, h.size()));
        for (char & c : low) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (low == "user-agent:") continue;
        out += utf8_to_wide(h);
        out += L"\r\n";
    }
    return out;
}
#else
// ================================================================ Dynamic libcurl.so.4 loader
// Standard frozen ABI values from <curl/curl.h>
constexpr int kCurlGlobalDefault         = 3;
constexpr int kCurleOk                   = 0;
constexpr int kCurloptWriteData          = 10001;
constexpr int kCurloptUrl                = 10002;
constexpr int kCurloptPostFields         = 10015;
constexpr int kCurloptUserAgent          = 10018;
constexpr int kCurloptHttpHeader         = 10023;
constexpr int kCurloptHeaderData         = 10029;
constexpr int kCurloptWriteFunction      = 20011;
constexpr int kCurloptHeaderFunction     = 20079;
constexpr int kCurloptPost               = 47;
constexpr int kCurloptPostFieldSize      = 60;
constexpr int kCurloptHttpGet            = 80;
constexpr int kCurloptNoSignal           = 99;
constexpr int kCurloptTimeoutMs          = 155;
constexpr int kCurloptConnectTimeoutMs   = 156;
constexpr int kCurlinfoResponseCode      = 0x200002;

struct curl_slist;
using CURL = void;

struct CurlApi {
    void * handle = nullptr;
    int (*global_init)(long) = nullptr;
    CURL * (*easy_init)() = nullptr;
    void (*easy_cleanup)(CURL *) = nullptr;
    int (*easy_setopt)(CURL *, int, ...) = nullptr;
    int (*easy_perform)(CURL *) = nullptr;
    int (*easy_getinfo)(CURL *, int, ...) = nullptr;
    const char * (*easy_strerror)(int) = nullptr;
    curl_slist * (*slist_append)(curl_slist *, const char *) = nullptr;
    void (*slist_free_all)(curl_slist *) = nullptr;

    static const CurlApi & get() {
        static CurlApi api = load();
        return api;
    }

private:
    static CurlApi load() {
        CurlApi a;
#ifdef __APPLE__
        static const char * const kLibs[] = {"/usr/lib/libcurl.4.dylib", "libcurl.4.dylib", "libcurl.dylib"};
#else
        static const char * const kLibs[] = {"libcurl.so.4", "libcurl.so", "libcurl-gnutls.so.4"};
#endif
        for (const char * name : kLibs) {
            a.handle = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (a.handle) break;
        }
        if (!a.handle) {
            throw LLMRequestError("failed to dlopen libcurl for HTTPS LLM requests");
        }
        auto load_sym = [&](const char * sym) {
            void * p = dlsym(a.handle, sym);
            if (!p) throw LLMRequestError(std::string("missing libcurl symbol: ") + sym);
            return p;
        };
        a.global_init   = reinterpret_cast<decltype(a.global_init)>(load_sym("curl_global_init"));
        a.easy_init     = reinterpret_cast<decltype(a.easy_init)>(load_sym("curl_easy_init"));
        a.easy_cleanup  = reinterpret_cast<decltype(a.easy_cleanup)>(load_sym("curl_easy_cleanup"));
        a.easy_setopt   = reinterpret_cast<decltype(a.easy_setopt)>(load_sym("curl_easy_setopt"));
        a.easy_perform  = reinterpret_cast<decltype(a.easy_perform)>(load_sym("curl_easy_perform"));
        a.easy_getinfo  = reinterpret_cast<decltype(a.easy_getinfo)>(load_sym("curl_easy_getinfo"));
        a.easy_strerror = reinterpret_cast<decltype(a.easy_strerror)>(load_sym("curl_easy_strerror"));
        a.slist_append  = reinterpret_cast<decltype(a.slist_append)>(load_sym("curl_slist_append"));
        a.slist_free_all = reinterpret_cast<decltype(a.slist_free_all)>(load_sym("curl_slist_free_all"));
        a.global_init(kCurlGlobalDefault);
        return a;
    }
};
#endif

double monotonic_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

std::string now_str() {
    std::time_t t = std::time(nullptr);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm_buf);
    return std::string(buf);
}

void setenv_no_overwrite(const std::string & k, const std::string & v) {
#ifdef _WIN32
    if (std::getenv(k.c_str()) == nullptr) {
        _putenv_s(k.c_str(), v.c_str());
    }
#else
    setenv(k.c_str(), v.c_str(), 0 /* do not overwrite existing */);
#endif
}

void atomic_replace_file(const std::filesystem::path & tmp, const std::filesystem::path & dst) {
#ifdef _WIN32
    if (!MoveFileExW(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::error_code ec;
        std::filesystem::remove(dst, ec);
        std::filesystem::rename(tmp, dst);
    }
#else
    std::filesystem::rename(tmp, dst);
#endif
}

double py_round(double x, int nd) {
    double p = 1.0;
    for (int i = 0; i < nd; ++i) p *= 10.0;
    return std::nearbyint(x * p) / p;
}

void load_dotenv_file(const std::filesystem::path & path) {
    std::ifstream ifs(path);
    if (!ifs) return;
    std::string line;
    auto trim = [](std::string s) {
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.erase(s.begin());
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
        return s;
    };
    while (std::getline(ifs, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = trim(line.substr(0, eq));
        std::string v = trim(line.substr(eq + 1));
        if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') || (v.front() == '\'' && v.back() == '\''))) {
            v = v.substr(1, v.size() - 2);
        }
        if (!k.empty() && !v.empty()) {
            setenv_no_overwrite(k, v);
        }
    }
}

void load_dotenv_once() {
    static std::once_flag once;
    std::call_once(once, []() {
        load_dotenv_file(".env");
#ifdef _WIN32
        if (const char * appdata = std::getenv("APPDATA"); appdata && appdata[0]) {
            load_dotenv_file(std::filesystem::path(appdata) / "memkernel" / ".env");
        }
#else
        if (const char * xdg = std::getenv("XDG_CONFIG_HOME"); xdg && xdg[0]) {
            load_dotenv_file(std::filesystem::path(xdg) / "memkernel" / ".env");
        } else if (const char * home = std::getenv("HOME"); home && home[0]) {
            load_dotenv_file(std::filesystem::path(home) / ".config" / "memkernel" / ".env");
        }
#endif
    });
}

#ifndef _WIN32
size_t curl_write_string_cb(char * ptr, size_t size, size_t nmemb, void * userdata) {
    auto * out = static_cast<std::string *>(userdata);
    out->append(ptr, size * nmemb);
    return size * nmemb;
}

struct HeaderCapture {
    std::string retry_after;
};

size_t curl_header_cb(char * ptr, size_t size, size_t nmemb, void * userdata) {
    const size_t total = size * nmemb;
    auto * cap = static_cast<HeaderCapture *>(userdata);
    std::string line(ptr, total);
    std::string low = line;
    for (char & c : low) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    if (low.rfind("retry-after:", 0) == 0) {
        std::string v = line.substr(12);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
        while (!v.empty() && (v.back() == '\r' || v.back() == '\n' || v.back() == ' ')) v.pop_back();
        cap->retry_after = v;
    }
    return total;
}
#endif

bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool starts_with(const std::string & s, const std::string & prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

struct SseStreamState {
    std::string line_buf;
    std::string full_content;
    std::string model;
    std::string finish_reason = "stop";
    json usage = json::object();
    std::string raw_err;
    LLMClient::StreamDeltaFn on_delta;
};

void feed_sse_chunk(SseStreamState & st, const char * ptr, size_t total) {
    st.line_buf.append(ptr, total);
    if (st.raw_err.size() < 1000) {
        st.raw_err.append(ptr, std::min<size_t>(total, 1000 - st.raw_err.size()));
    }

    size_t pos = 0;
    while (true) {
        auto nl = st.line_buf.find('\n', pos);
        if (nl == std::string::npos) break;
        std::string line = st.line_buf.substr(pos, nl - pos);
        pos = nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!starts_with(line, "data:")) continue;
        std::string data = line.substr(5);
        while (!data.empty() && data.front() == ' ') data.erase(data.begin());
        if (data.empty() || data == "[DONE]") continue;
        try {
            json chunk = json::parse(data);
            if (chunk.contains("model") && chunk["model"].is_string()) {
                st.model = chunk["model"].get<std::string>();
            }
            if (chunk.contains("usage") && chunk["usage"].is_object()) {
                st.usage = chunk["usage"];
            }
            if (chunk.contains("choices") && chunk["choices"].is_array() && !chunk["choices"].empty()) {
                const auto & ch0 = chunk["choices"][0];
                if (ch0.contains("finish_reason") && ch0["finish_reason"].is_string()) {
                    st.finish_reason = ch0["finish_reason"].get<std::string>();
                }
                if (ch0.contains("delta") && ch0["delta"].is_object()) {
                    const auto & delta = ch0["delta"];
                    if (delta.contains("content") && delta["content"].is_string()) {
                        std::string piece = delta["content"].get<std::string>();
                        if (!piece.empty()) {
                            st.full_content += piece;
                            if (st.on_delta) st.on_delta(piece);
                        }
                    }
                }
            }
        } catch (...) {}
    }
    if (pos > 0) st.line_buf.erase(0, pos);
}

}  // namespace

// ================================================================ LLMResponse serialization
json LLMResponse::to_cache_json() const {
    return json{
        {"content", content},
        {"model", model},
        {"finish_reason", finish_reason},
        {"tool_calls", tool_calls},
        {"prompt_tokens", prompt_tokens},
        {"completion_tokens", completion_tokens},
        {"reasoning_tokens", reasoning_tokens},
        {"cached_tokens", cached_tokens},
        {"billing_source", billing_source},
        {"cost", cost},
        {"allowance_usd", allowance_usd},
        {"latency_ms", latency_ms},
        {"raw_usage", raw_usage},
    };
}

LLMResponse LLMResponse::from_cache_json(const json & d) {
    LLMResponse r;
    r.content = d.value("content", std::string(""));
    r.model = d.value("model", std::string(""));
    r.finish_reason = d.value("finish_reason", std::string("stop"));
    if (d.contains("tool_calls") && d["tool_calls"].is_array()) r.tool_calls = d["tool_calls"];
    r.prompt_tokens = d.value("prompt_tokens", int64_t(0));
    r.completion_tokens = d.value("completion_tokens", int64_t(0));
    r.reasoning_tokens = d.value("reasoning_tokens", int64_t(0));
    r.cached_tokens = d.value("cached_tokens", int64_t(0));
    r.billing_source = d.value("billing_source", std::string(""));
    r.cost = d.value("cost", 0.0);
    r.allowance_usd = d.value("allowance_usd", 0.0);
    r.latency_ms = d.value("latency_ms", 0.0);
    r.from_cache = true;
    if (d.contains("raw_usage") && d["raw_usage"].is_object()) r.raw_usage = d["raw_usage"];
    return r;
}

std::optional<json> extract_json_object(const std::string & text) {
    std::string s = text;
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\n' || s.front() == '\r')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\n' || s.back() == '\r')) s.pop_back();
    if (s.empty()) return std::nullopt;
    try {
        json obj = json::parse(s);
        if (obj.is_object()) return obj;
    } catch (...) {}
    auto lo = s.find('{');
    auto hi = s.rfind('}');
    if (lo != std::string::npos && hi != std::string::npos && hi > lo) {
        try {
            json obj = json::parse(s.substr(lo, hi - lo + 1));
            if (obj.is_object()) return obj;
        } catch (...) {}
    }
    return std::nullopt;
}

GoBillingInfo verify_go_billing(const json & usage) {
    if (!usage.is_object() || !usage.contains("opencode") || !usage["opencode"].is_object()) {
        throw BillingViolationError("missing usage.opencode metadata: " + usage.dump());
    }
    const auto & oc = usage["opencode"];
    std::string src = oc.value("billing_source", std::string(""));
    double cost = -1.0;
    if (oc.contains("cost") && oc["cost"].is_number()) {
        cost = oc["cost"].get<double>();
    } else if (usage.contains("cost") && usage["cost"].is_number()) {
        cost = usage["cost"].get<double>();
    }
    double allowance = 0.0;
    for (const char * k : {"allowance", "allowance_usd", "usage_usd"}) {
        if (oc.contains(k) && oc[k].is_number()) {
            allowance = oc[k].get<double>();
            break;
        }
    }
    if ((src != "go" && src != "go-plus") || cost != 0.0) {
        throw BillingViolationError(
            "OpenCode Go circuit breaker tripped: billing_source='" + src + "', cost=" + std::to_string(cost)
        );
    }
    return GoBillingInfo{src, cost, allowance};
}

std::string llm_cache_key(const json & payload) {
    // nlohmann::json::dump() sorts object keys lexicographically, uses compact separators ("," and ":"),
    // preserves raw UTF-8 (ensure_ascii=False), and formats double 0.0 as "0.0" — matching Python json.dumps!
    std::string blob = payload.dump(-1, ' ', false, json::error_handler_t::replace);
    return sha256_text(blob);
}

// ================================================================ LLMClient
LLMClient::LLMClient(const LLMConfig & cfg, OverrideFn override_fn)
    : cfg_(cfg), override_fn_(std::move(override_fn)) {
    base_url_ = cfg_.base_url;
    while (!base_url_.empty() && base_url_.back() == '/') base_url_.pop_back();
    chat_url_ = ends_with(base_url_, "/chat/completions") ? base_url_ : (base_url_ + "/chat/completions");

    if (cfg_.enforce_go_billing) {
        std::string prefix = std::string(kOpenCodeGoBase) + "/";
        if (!starts_with(chat_url_, prefix)) {
            throw BillingViolationError("refusing non-Go chat endpoint: " + chat_url_);
        }
        if (!cfg_.usage_url.empty() && !starts_with(cfg_.usage_url, prefix)) {
            throw BillingViolationError("refusing non-Go usage endpoint: " + cfg_.usage_url);
        }
    }
}

std::string LLMClient::resolve_api_key() const {
    if (!cfg_.api_key.empty()) return cfg_.api_key;
    load_dotenv_once();
    const char * v = std::getenv(cfg_.api_key_env.c_str());
    if (!v) return "";
    std::string s(v);
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.pop_back();
    return s;
}

std::string LLMClient::cache_file_path(const std::string & model, const std::string & key) const {
    if (cfg_.cache_dir.empty()) return "";
    std::string safe_m = model;
    for (char & c : safe_m) if (c == '/' || c == ':') c = '_';
    return (std::filesystem::path(cfg_.cache_dir) / safe_m / key.substr(0, 2) / (key + ".json")).string();
}

json LLMClient::build_payload(const json & messages, const ChatRequestOptions & opts, bool stream) const {
    const std::string m = opts.model.empty() ? cfg_.model : opts.model;
    json payload = {
        {"model", m},
        {"messages", messages},
        {"max_tokens", static_cast<int64_t>(opts.max_tokens)},
        {"temperature", static_cast<double>(opts.temperature)},
    };
    const auto eff = opts.reasoning_effort.has_value() ? opts.reasoning_effort : cfg_.reasoning_effort;
    if (eff.has_value() && !eff->empty()) {
        payload["reasoning_effort"] = *eff;
    }
    if (opts.response_format.has_value()) {
        payload["response_format"] = *opts.response_format;
    }
    if (opts.tools.has_value()) {
        payload["tools"] = *opts.tools;
    }
    if (opts.tool_choice.has_value()) {
        payload["tool_choice"] = *opts.tool_choice;
    }
    if (stream) {
        payload["stream"] = true;
        payload["stream_options"] = json{{"include_usage", true}};
    }
    return payload;
}

std::vector<std::string> LLMClient::build_headers(const std::string & session_id) const {
    std::vector<std::string> hdrs;
    hdrs.push_back("Content-Type: application/json");
    hdrs.push_back("User-Agent: " + cfg_.user_agent);
    std::string key = resolve_api_key();
    if (!key.empty()) {
        hdrs.push_back("Authorization: Bearer " + key);
    }
    for (const auto & kv : cfg_.extra_headers) {
        hdrs.push_back(kv.first + ": " + kv.second);
    }
    std::string sid = session_id.empty() ? cfg_.default_session_id : session_id;
    if (!sid.empty() && cfg_.enforce_go_billing) {
        hdrs.push_back("x-opencode-session: " + sid);
    }
    return hdrs;
}

json LLMClient::http_json(const std::string & url, const json * payload, const std::string & session_id) {
    const std::string body_str = payload ? payload->dump(-1, ' ', false, json::error_handler_t::replace) : "";
    const auto hdr_lines = build_headers(session_id);
    std::mt19937 rng(std::random_device{}());
    std::string last_err;

#ifdef _WIN32
    const ParsedWinUrl parsed = parse_winhttp_url(url);
    const std::wstring ua_w = utf8_to_wide(cfg_.user_agent.empty() ? "memkernel/1.0" : cfg_.user_agent);
    const std::wstring hdrs_w = build_winhttp_headers(hdr_lines);
    const int timeout_ms = static_cast<int>(std::max(1000.0, cfg_.timeout_s * 1000.0));
    const int connect_ms = std::min(15000, timeout_ms);
#else
    const auto & curl = CurlApi::get();
#endif

    for (int attempt = 0; attempt <= cfg_.max_retries; ++attempt) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            const double now_s = monotonic_sec();
            const double wait_s = cfg_.min_interval_s - (now_s - last_req_monotonic_);
            if (wait_s > 0.0) {
                std::this_thread::sleep_for(std::chrono::duration<double>(wait_s));
            }
            last_req_monotonic_ = monotonic_sec();
        }

        std::string resp_body;
        std::string retry_after;
        long http_code = 0;
        bool transport_ok = false;

#ifdef _WIN32
        WinHttpHandle hSession(WinHttpOpen(
            ua_w.c_str(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
            WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0
        ));
        if (!hSession) {
            hSession.h = WinHttpOpen(
                ua_w.c_str(), WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0
            );
        }
        if (!hSession) {
            last_err = win32_error_str(GetLastError());
        } else {
            WinHttpSetTimeouts(hSession.get(), connect_ms, connect_ms, timeout_ms, timeout_ms);
            WinHttpHandle hConnect(WinHttpConnect(hSession.get(), parsed.host.c_str(), parsed.port, 0));
            if (!hConnect) {
                last_err = win32_error_str(GetLastError());
            } else {
                const wchar_t * verb = payload ? L"POST" : L"GET";
                DWORD req_flags = parsed.is_https ? WINHTTP_FLAG_SECURE : 0;
                WinHttpHandle hRequest(WinHttpOpenRequest(
                    hConnect.get(), verb, parsed.path_and_query.c_str(), nullptr,
                    WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, req_flags
                ));
                if (!hRequest) {
                    last_err = win32_error_str(GetLastError());
                } else {
                    if (!hdrs_w.empty()) {
                        WinHttpAddRequestHeaders(
                            hRequest.get(), hdrs_w.c_str(), static_cast<DWORD>(hdrs_w.size()),
                            WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE
                        );
                    }
                    LPVOID send_ptr = (payload && !body_str.empty())
                        ? const_cast<char *>(body_str.data())
                        : WINHTTP_NO_REQUEST_DATA;
                    DWORD send_len = payload ? static_cast<DWORD>(body_str.size()) : 0;
                    if (!WinHttpSendRequest(hRequest.get(), WINHTTP_NO_ADDITIONAL_HEADERS, 0, send_ptr, send_len, send_len, 0) ||
                        !WinHttpReceiveResponse(hRequest.get(), nullptr)) {
                        last_err = win32_error_str(GetLastError());
                    } else {
                        DWORD status_dw = 0;
                        DWORD status_sz = sizeof(status_dw);
                        WinHttpQueryHeaders(
                            hRequest.get(), WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &status_dw, &status_sz, WINHTTP_NO_HEADER_INDEX
                        );
                        http_code = static_cast<long>(status_dw);

                        wchar_t ra_buf[64]{};
                        DWORD ra_sz = sizeof(ra_buf);
                        if (WinHttpQueryHeaders(
                                hRequest.get(), WINHTTP_QUERY_RETRY_AFTER, WINHTTP_HEADER_NAME_BY_INDEX,
                                ra_buf, &ra_sz, WINHTTP_NO_HEADER_INDEX) && ra_sz > 0) {
                            retry_after = wide_to_utf8(std::wstring(ra_buf, ra_sz / sizeof(wchar_t)));
                            while (!retry_after.empty() && (retry_after.back() == '\0' || retry_after.back() == ' ' || retry_after.back() == '\r' || retry_after.back() == '\n')) {
                                retry_after.pop_back();
                            }
                        }

                        transport_ok = true;
                        char chunk[8192];
                        DWORD n_read = 0;
                        while (true) {
                            if (!WinHttpReadData(hRequest.get(), chunk, sizeof(chunk), &n_read)) {
                                transport_ok = false;
                                last_err = win32_error_str(GetLastError());
                                break;
                            }
                            if (n_read == 0) break;
                            resp_body.append(chunk, static_cast<size_t>(n_read));
                        }
                    }
                }
            }
        }
#else
        CURL * easy = curl.easy_init();
        if (!easy) throw LLMRequestError("curl_easy_init failed");

        curl_slist * slist = nullptr;
        for (const auto & h : hdr_lines) slist = curl.slist_append(slist, h.c_str());

        HeaderCapture hcap;
        const long timeout_ms = static_cast<long>(std::max(1000.0, cfg_.timeout_s * 1000.0));

        curl.easy_setopt(easy, kCurloptUrl, url.c_str());
        curl.easy_setopt(easy, kCurloptHttpHeader, slist);
        curl.easy_setopt(easy, kCurloptUserAgent, cfg_.user_agent.c_str());
        curl.easy_setopt(easy, kCurloptWriteFunction, curl_write_string_cb);
        curl.easy_setopt(easy, kCurloptWriteData, &resp_body);
        curl.easy_setopt(easy, kCurloptHeaderFunction, curl_header_cb);
        curl.easy_setopt(easy, kCurloptHeaderData, &hcap);
        curl.easy_setopt(easy, kCurloptTimeoutMs, timeout_ms);
        curl.easy_setopt(easy, kCurloptConnectTimeoutMs, std::min<long>(15000, timeout_ms));
        curl.easy_setopt(easy, kCurloptNoSignal, 1L);
        if (payload) {
            curl.easy_setopt(easy, kCurloptPost, 1L);
            curl.easy_setopt(easy, kCurloptPostFields, body_str.data());
            curl.easy_setopt(easy, kCurloptPostFieldSize, static_cast<long>(body_str.size()));
        } else {
            curl.easy_setopt(easy, kCurloptHttpGet, 1L);
        }

        int rc = curl.easy_perform(easy);
        curl.easy_getinfo(easy, kCurlinfoResponseCode, &http_code);
        curl.slist_free_all(slist);
        curl.easy_cleanup(easy);

        if (rc == kCurleOk) {
            transport_ok = true;
            retry_after = std::move(hcap.retry_after);
        } else {
            last_err = curl.easy_strerror(rc);
        }
#endif

        if (!transport_ok) {
            if (attempt < cfg_.max_retries) {
                std::uniform_real_distribution<double> jitter(0.1, 0.4);
                double sleep_s = std::min(15.0, std::pow(1.5, attempt) + jitter(rng));
                std::this_thread::sleep_for(std::chrono::duration<double>(sleep_s));
                continue;
            }
            throw LLMRequestError("request error for " + url + ": " + last_err);
        }

        if (http_code < 200 || http_code >= 300) {
            if ((http_code == 429 || http_code == 500 || http_code == 502 || http_code == 503 || http_code == 504) &&
                attempt < cfg_.max_retries) {
                double sleep_s = 0.0;
                bool parsed_ra = false;
                if (!retry_after.empty() &&
                    std::all_of(retry_after.begin(), retry_after.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
                    sleep_s = std::stod(retry_after);
                    parsed_ra = true;
                }
                if (!parsed_ra) {
                    std::uniform_real_distribution<double> jitter(0.1, 0.5);
                    sleep_s = std::min(20.0, std::pow(1.5, attempt) + jitter(rng));
                }
                std::this_thread::sleep_for(std::chrono::duration<double>(sleep_s));
                last_err = "HTTP " + std::to_string(http_code);
                continue;
            }
            throw LLMRequestError("HTTP " + std::to_string(http_code) + " from " + url + ": " + resp_body.substr(0, 500));
        }

        try {
            return json::parse(resp_body);
        } catch (const std::exception & e) {
            last_err = e.what();
            if (attempt < cfg_.max_retries) {
                std::uniform_real_distribution<double> jitter(0.1, 0.4);
                std::this_thread::sleep_for(std::chrono::duration<double>(std::min(15.0, std::pow(1.5, attempt) + jitter(rng))));
                continue;
            }
            throw LLMRequestError("JSON parse error from " + url + ": " + last_err);
        }
    }
    throw LLMRequestError("exhausted retries for " + url + ": " + last_err);
}

LLMResponse LLMClient::http_stream(
    const std::string & url,
    const json & payload,
    const std::string & session_id,
    const std::string & req_model,
    const StreamDeltaFn & on_delta
) {
    const std::string body_str = payload.dump(-1, ' ', false, json::error_handler_t::replace);
    const auto hdr_lines = build_headers(session_id);

    SseStreamState state;
    state.model = req_model;
    state.on_delta = on_delta;

    long http_code = 0;
    const double t0 = monotonic_sec();

#ifdef _WIN32
    const ParsedWinUrl parsed = parse_winhttp_url(url);
    const std::wstring ua_w = utf8_to_wide(cfg_.user_agent.empty() ? "memkernel/1.0" : cfg_.user_agent);
    const std::wstring hdrs_w = build_winhttp_headers(hdr_lines);
    const int timeout_ms = static_cast<int>(std::max(1000.0, cfg_.timeout_s * 1000.0));
    const int connect_ms = std::min(15000, timeout_ms);

    WinHttpHandle hSession(WinHttpOpen(
        ua_w.c_str(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
        WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0
    ));
    if (!hSession) {
        hSession.h = WinHttpOpen(
            ua_w.c_str(), WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
            WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0
        );
    }
    if (!hSession) throw LLMRequestError("stream request error: " + win32_error_str(GetLastError()));
    WinHttpSetTimeouts(hSession.get(), connect_ms, connect_ms, timeout_ms, timeout_ms);

    WinHttpHandle hConnect(WinHttpConnect(hSession.get(), parsed.host.c_str(), parsed.port, 0));
    if (!hConnect) throw LLMRequestError("stream request error: " + win32_error_str(GetLastError()));

    DWORD req_flags = parsed.is_https ? WINHTTP_FLAG_SECURE : 0;
    WinHttpHandle hRequest(WinHttpOpenRequest(
        hConnect.get(), L"POST", parsed.path_and_query.c_str(), nullptr,
        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, req_flags
    ));
    if (!hRequest) throw LLMRequestError("stream request error: " + win32_error_str(GetLastError()));

    if (!hdrs_w.empty()) {
        WinHttpAddRequestHeaders(
            hRequest.get(), hdrs_w.c_str(), static_cast<DWORD>(hdrs_w.size()),
            WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE
        );
    }
    LPVOID send_ptr = !body_str.empty() ? const_cast<char *>(body_str.data()) : WINHTTP_NO_REQUEST_DATA;
    DWORD send_len = static_cast<DWORD>(body_str.size());
    if (!WinHttpSendRequest(hRequest.get(), WINHTTP_NO_ADDITIONAL_HEADERS, 0, send_ptr, send_len, send_len, 0) ||
        !WinHttpReceiveResponse(hRequest.get(), nullptr)) {
        throw LLMRequestError("stream request error: " + win32_error_str(GetLastError()));
    }

    DWORD status_dw = 0;
    DWORD status_sz = sizeof(status_dw);
    WinHttpQueryHeaders(
        hRequest.get(), WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
        WINHTTP_HEADER_NAME_BY_INDEX, &status_dw, &status_sz, WINHTTP_NO_HEADER_INDEX
    );
    http_code = static_cast<long>(status_dw);

    char chunk[4096];
    DWORD n_read = 0;
    while (true) {
        if (!WinHttpReadData(hRequest.get(), chunk, sizeof(chunk), &n_read)) {
            throw LLMRequestError("stream request error: " + win32_error_str(GetLastError()));
        }
        if (n_read == 0) break;
        feed_sse_chunk(state, chunk, static_cast<size_t>(n_read));
    }
    const double lat_ms = (monotonic_sec() - t0) * 1000.0;
#else
    const auto & curl = CurlApi::get();
    auto sse_write_cb = [](char * ptr, size_t size, size_t nmemb, void * ud) -> size_t {
        const size_t total = size * nmemb;
        feed_sse_chunk(*static_cast<SseStreamState *>(ud), ptr, total);
        return total;
    };

    CURL * easy = curl.easy_init();
    if (!easy) throw LLMRequestError("curl_easy_init failed");
    curl_slist * slist = nullptr;
    for (const auto & h : hdr_lines) slist = curl.slist_append(slist, h.c_str());

    const long timeout_ms = static_cast<long>(std::max(1000.0, cfg_.timeout_s * 1000.0));
    curl.easy_setopt(easy, kCurloptUrl, url.c_str());
    curl.easy_setopt(easy, kCurloptHttpHeader, slist);
    curl.easy_setopt(easy, kCurloptUserAgent, cfg_.user_agent.c_str());
    curl.easy_setopt(easy, kCurloptWriteFunction, static_cast<size_t(*)(char*, size_t, size_t, void*)>(sse_write_cb));
    curl.easy_setopt(easy, kCurloptWriteData, &state);
    curl.easy_setopt(easy, kCurloptTimeoutMs, timeout_ms);
    curl.easy_setopt(easy, kCurloptConnectTimeoutMs, std::min<long>(15000, timeout_ms));
    curl.easy_setopt(easy, kCurloptNoSignal, 1L);
    curl.easy_setopt(easy, kCurloptPost, 1L);
    curl.easy_setopt(easy, kCurloptPostFields, body_str.data());
    curl.easy_setopt(easy, kCurloptPostFieldSize, static_cast<long>(body_str.size()));

    int rc = curl.easy_perform(easy);
    const double lat_ms = (monotonic_sec() - t0) * 1000.0;
    curl.easy_getinfo(easy, kCurlinfoResponseCode, &http_code);
    curl.slist_free_all(slist);
    curl.easy_cleanup(easy);

    if (rc != kCurleOk) {
        throw LLMRequestError(std::string("stream request error: ") + curl.easy_strerror(rc));
    }
#endif
    if (http_code < 200 || http_code >= 300) {
        throw LLMRequestError("HTTP " + std::to_string(http_code) + " from " + url + ": " + state.raw_err.substr(0, 500));
    }

    LLMResponse resp;
    resp.content = std::move(state.full_content);
    resp.model = state.model.empty() ? req_model : state.model;
    resp.finish_reason = state.finish_reason;
    resp.latency_ms = lat_ms;
    resp.from_cache = false;
    resp.raw_usage = state.usage;

    if (cfg_.enforce_go_billing && !state.usage.empty()) {
        auto bi = verify_go_billing(state.usage);
        resp.billing_source = bi.billing_source;
        resp.cost = bi.cost;
        resp.allowance_usd = bi.allowance_usd;
    } else if (cfg_.enforce_go_billing) {
        throw BillingViolationError("missing usage metadata in streamed OpenCode Go response");
    } else {
        resp.billing_source = "standard";
        resp.cost = state.usage.value("cost", 0.0);
    }

    if (state.usage.is_object()) {
        resp.prompt_tokens = state.usage.value("prompt_tokens", int64_t(0));
        resp.completion_tokens = state.usage.value("completion_tokens", int64_t(0));
        if (state.usage.contains("completion_tokens_details") && state.usage["completion_tokens_details"].is_object()) {
            resp.reasoning_tokens = state.usage["completion_tokens_details"].value("reasoning_tokens", int64_t(0));
        }
        if (state.usage.contains("prompt_tokens_details") && state.usage["prompt_tokens_details"].is_object()) {
            resp.cached_tokens = state.usage["prompt_tokens_details"].value("cached_tokens", int64_t(0));
        }
    }
    return resp;
}

void LLMClient::record_audit(const LLMResponse & resp, const std::string & session_id, const std::string & tag) const {
    if (cfg_.audit_path.empty()) return;
    json row = {
        {"ts", now_str()},
        {"tag", tag},
        {"model", resp.model},
        {"session_id", session_id},
        {"from_cache", resp.from_cache},
        {"latency_ms", py_round(resp.latency_ms, 1)},
        {"finish_reason", resp.finish_reason},
        {"prompt_tokens", resp.prompt_tokens},
        {"completion_tokens", resp.completion_tokens},
        {"reasoning_tokens", resp.reasoning_tokens},
        {"cached_tokens", resp.cached_tokens},
        {"billing_source", resp.billing_source},
        {"cost", resp.cost},
        {"allowance_usd", py_round(resp.allowance_usd, 6)},
    };
    try {
        std::lock_guard<std::mutex> lk(audit_mu_);
        std::filesystem::path p(cfg_.audit_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream ofs(p, std::ios::app);
        ofs << row.dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
    } catch (...) {}
}

void LLMClient::record_live_stats(const LLMResponse & resp) {
    std::lock_guard<std::mutex> lk(mu_);
    n_live_calls_ += 1;
    total_prompt_tokens_ += resp.prompt_tokens;
    total_completion_tokens_ += resp.completion_tokens;
    total_reasoning_tokens_ += resp.reasoning_tokens;
    total_cached_tokens_ += resp.cached_tokens;
    total_allowance_usd_ += resp.allowance_usd;
    total_cost_usd_ += resp.cost;
    live_latencies_ms_.push_back(resp.latency_ms);
}

LLMResponse LLMClient::chat(const json & messages, const ChatRequestOptions & opts) {
    const std::string m = opts.model.empty() ? cfg_.model : opts.model;
    const std::string sid = opts.session_id.empty() ? cfg_.default_session_id : opts.session_id;
    const json payload = build_payload(messages, opts, false);
    const std::string key = llm_cache_key(payload);

    // Optional intercept callback (mock / host LLM / deterministic stub)
    OverrideFn ov;
    {
        std::lock_guard<std::mutex> lk(mu_);
        ov = override_fn_;
    }
    if (ov) {
        if (auto got = ov(payload, key, opts.tag)) {
            if (got->from_cache) {
                std::lock_guard<std::mutex> lk(mu_);
                n_cache_hits_ += 1;
            } else {
                record_live_stats(*got);
            }
            record_audit(*got, sid, opts.tag);
            return *got;
        }
    }

    const bool cache_on = opts.use_cache.value_or(cfg_.use_cache);
    const std::string cfile = cache_on ? cache_file_path(m, key) : "";
    if (!cfile.empty() && std::filesystem::exists(cfile)) {
        std::ifstream ifs(cfile);
        json cached = json::parse(ifs);
        LLMResponse resp = LLMResponse::from_cache_json(cached);
        {
            std::lock_guard<std::mutex> lk(mu_);
            n_cache_hits_ += 1;
        }
        record_audit(resp, sid, opts.tag);
        return resp;
    }

    const double t0 = monotonic_sec();
    json raw = http_json(chat_url_, &payload, sid);
    const double lat_ms = (monotonic_sec() - t0) * 1000.0;

    json usage = (raw.contains("usage") && raw["usage"].is_object()) ? raw["usage"] : json::object();
    std::string billing_src;
    double cost = 0.0;
    double allowance = 0.0;
    if (cfg_.enforce_go_billing) {
        auto bi = verify_go_billing(usage);
        billing_src = bi.billing_source;
        cost = bi.cost;
        allowance = bi.allowance_usd;
    } else {
        if (usage.contains("opencode") && usage["opencode"].is_object()) {
            billing_src = usage["opencode"].value("billing_source", std::string("standard"));
        } else {
            billing_src = "standard";
        }
        cost = (usage.contains("cost") && usage["cost"].is_number()) ? usage["cost"].get<double>() : 0.0;
    }

    if (!raw.contains("choices") || !raw["choices"].is_array() || raw["choices"].empty()) {
        throw LLMRequestError("empty choices in LLM response: " + raw.dump().substr(0, 400));
    }
    const auto & ch0 = raw["choices"][0];
    const auto & msg = (ch0.contains("message") && ch0["message"].is_object()) ? ch0["message"] : json::object();

    LLMResponse resp;
    resp.content = (msg.contains("content") && msg["content"].is_string()) ? msg["content"].get<std::string>() : "";
    resp.model = (raw.contains("model") && raw["model"].is_string()) ? raw["model"].get<std::string>() : m;
    resp.finish_reason = (ch0.contains("finish_reason") && ch0["finish_reason"].is_string()) ? ch0["finish_reason"].get<std::string>() : "stop";
    if (msg.contains("tool_calls") && msg["tool_calls"].is_array()) resp.tool_calls = msg["tool_calls"];
    resp.prompt_tokens = usage.value("prompt_tokens", int64_t(0));
    resp.completion_tokens = usage.value("completion_tokens", int64_t(0));
    if (usage.contains("completion_tokens_details") && usage["completion_tokens_details"].is_object()) {
        resp.reasoning_tokens = usage["completion_tokens_details"].value("reasoning_tokens", int64_t(0));
    }
    if (usage.contains("prompt_tokens_details") && usage["prompt_tokens_details"].is_object()) {
        resp.cached_tokens = usage["prompt_tokens_details"].value("cached_tokens", int64_t(0));
    }
    resp.billing_source = billing_src;
    resp.cost = cost;
    resp.allowance_usd = allowance;
    resp.latency_ms = lat_ms;
    resp.from_cache = false;
    resp.raw_usage = usage;

    record_live_stats(resp);

    if (!cfile.empty() && resp.finish_reason != "length") {
        std::filesystem::path cp(cfile);
        std::filesystem::create_directories(cp.parent_path());
        std::filesystem::path tmp = cp;
        tmp += ".tmp";
        {
            std::ofstream ofs(tmp, std::ios::trunc);
            ofs << resp.to_cache_json().dump(-1, ' ', false, json::error_handler_t::replace);
        }
        atomic_replace_file(tmp, cp);
    }

    record_audit(resp, sid, opts.tag);
    return resp;
}

std::pair<std::optional<json>, LLMResponse> LLMClient::chat_json(
    const json & messages,
    const std::string & schema_name,
    const json & schema,
    const ChatRequestOptions & opts
) {
    std::string mode = to_lower_utf8(cfg_.json_schema_mode.empty() ? "strict" : cfg_.json_schema_mode);
    ChatRequestOptions req_opts = opts;
    json req_msgs = messages;
    if (mode == "strict") {
        req_opts.response_format = json{
            {"type", "json_schema"},
            {"json_schema", {{"name", schema_name}, {"strict", true}, {"schema", schema}}},
        };
    } else if (mode == "json_object") {
        req_opts.response_format = json{{"type", "json_object"}};
    } else {
        req_opts.response_format = std::nullopt;
        if (req_msgs.is_array() && !req_msgs.empty() && req_msgs.back().is_object()) {
            std::string prev = req_msgs.back().value("content", std::string(""));
            req_msgs.back()["content"] = prev + "\n\nRespond ONLY with a valid JSON object.";
        }
    }

    LLMResponse resp = chat(req_msgs, req_opts);
    std::string trimmed = clean_text(resp.content);
    if (resp.finish_reason == "length" || trimmed.empty()) {
        return {std::nullopt, std::move(resp)};
    }
    return {extract_json_object(resp.content), std::move(resp)};
}

LLMResponse LLMClient::chat_stream(
    const json & messages,
    const StreamDeltaFn & on_delta,
    const ChatRequestOptions & opts
) {
    const std::string m = opts.model.empty() ? cfg_.model : opts.model;
    const std::string sid = opts.session_id.empty() ? cfg_.default_session_id : opts.session_id;
    const json payload_nc = build_payload(messages, opts, false);
    const std::string key = llm_cache_key(payload_nc);

    // Check override or cache first (replay cached content via on_delta if hit)
    OverrideFn ov;
    {
        std::lock_guard<std::mutex> lk(mu_);
        ov = override_fn_;
    }
    if (ov) {
        if (auto got = ov(payload_nc, key, opts.tag)) {
            if (on_delta && !got->content.empty()) on_delta(got->content);
            record_live_stats(*got);
            record_audit(*got, sid, opts.tag);
            return *got;
        }
    }

    const bool cache_on = opts.use_cache.value_or(cfg_.use_cache);
    const std::string cfile = cache_on ? cache_file_path(m, key) : "";
    if (!cfile.empty() && std::filesystem::exists(cfile)) {
        std::ifstream ifs(cfile);
        LLMResponse resp = LLMResponse::from_cache_json(json::parse(ifs));
        if (on_delta && !resp.content.empty()) on_delta(resp.content);
        {
            std::lock_guard<std::mutex> lk(mu_);
            n_cache_hits_ += 1;
        }
        record_audit(resp, sid, opts.tag);
        return resp;
    }

    json payload = build_payload(messages, opts, true);
    LLMResponse resp = http_stream(chat_url_, payload, sid, m, on_delta);
    record_live_stats(resp);

    if (!cfile.empty() && resp.finish_reason != "length") {
        std::filesystem::path cp(cfile);
        std::filesystem::create_directories(cp.parent_path());
        std::filesystem::path tmp = cp;
        tmp += ".tmp";
        {
            std::ofstream ofs(tmp, std::ios::trunc);
            ofs << resp.to_cache_json().dump(-1, ' ', false, json::error_handler_t::replace);
        }
        atomic_replace_file(tmp, cp);
    }
    record_audit(resp, sid, opts.tag);
    return resp;
}

json LLMClient::get_usage() {
    if (cfg_.usage_url.empty()) {
        return json{{"stats", stats_json()}};
    }
    return http_json(cfg_.usage_url, nullptr, "");
}

json LLMClient::stats_json() const {
    std::lock_guard<std::mutex> lk(mu_);
    json lat = {{"n", 0}};
    if (!live_latencies_ms_.empty()) {
        auto v = live_latencies_ms_;
        std::sort(v.begin(), v.end());
        auto pct = [&](double q) {
            double k = static_cast<double>(v.size() - 1) * q;
            size_t lo = static_cast<size_t>(k);
            size_t hi = std::min(lo + 1, v.size() - 1);
            return v[lo] + (v[hi] - v[lo]) * (k - static_cast<double>(lo));
        };
        double sum = 0.0;
        for (double x : v) sum += x;
        lat = {
            {"n", v.size()},
            {"mean", py_round(sum / static_cast<double>(v.size()), 1)},
            {"p50", py_round(pct(0.5), 1)},
            {"p95", py_round(pct(0.95), 1)},
            {"min", py_round(v.front(), 1)},
            {"max", py_round(v.back(), 1)},
        };
    }
    return json{
        {"base_url", base_url_},
        {"model", cfg_.model},
        {"n_live_calls", n_live_calls_},
        {"n_cache_hits", n_cache_hits_},
        {"total_prompt_tokens", total_prompt_tokens_},
        {"total_completion_tokens", total_completion_tokens_},
        {"total_reasoning_tokens", total_reasoning_tokens_},
        {"total_cached_tokens", total_cached_tokens_},
        {"total_allowance_usd", py_round(total_allowance_usd_, 6)},
        {"total_cost_usd", py_round(total_cost_usd_, 6)},
        {"live_latency_ms", lat},
    };
}

}  // namespace mk
