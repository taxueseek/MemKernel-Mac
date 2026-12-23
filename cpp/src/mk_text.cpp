#include "mk_text.hpp"
#include "unicode.h"

extern "C" {
#include "hash/sha256/sha256.h"
}

#include <algorithm>
#include <cstring>
#include <unordered_set>

namespace mk {

namespace {

inline bool is_ascii_upper(uint32_t c) { return c >= 'A' && c <= 'Z'; }
inline bool is_ascii_lower(uint32_t c) { return c >= 'a' && c <= 'z'; }
inline bool is_ascii_alpha(uint32_t c) { return is_ascii_upper(c) || is_ascii_lower(c); }
inline bool is_ascii_digit(uint32_t c) { return c >= '0' && c <= '9'; }
inline bool is_ascii_alnum_u(uint32_t c) { return is_ascii_alpha(c) || is_ascii_digit(c) || c == '_'; }
inline char ascii_lower_ch(char c) { return (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c; }
inline bool is_ctrl_strip(uint32_t c) { return c <= 0x08u || c == 0x0Bu || c == 0x0Cu || (c >= 0x0Eu && c <= 0x1Fu) || c == 0x7Fu; }
inline bool is_ascii_ws(uint32_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

inline bool is_all_ascii(const std::string & s) {
    for (unsigned char c : s) if (c >= 0x80u) return false;
    return true;
}

inline bool is_unicode_word_char(uint32_t cp) {
    if (cp < 128u) return is_ascii_alnum_u(cp);
    if (cp >= 0x4E00u && cp <= 0x9FFFu) return true;
    auto fl = unicode_cpt_flags_from_cpt(cp);
    return fl.is_letter || fl.is_number;
}

inline bool is_unicode_ws(uint32_t cp) {
    if (cp < 128u) return is_ascii_ws(cp);
    if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) ||
        cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) return true;
    return unicode_cpt_flags_from_cpt(cp).is_whitespace;
}

std::vector<uint32_t> normalize_nfkc_cpts(const std::string & text) {
    auto raw = unicode_cpts_from_utf8(text);
    std::vector<uint32_t> compat;
    compat.reserve(raw.size());
    for (uint32_t cp : raw) {
        if (cp >= 0xFF01u && cp <= 0xFF5Eu) compat.push_back(cp - 0xFEE0u);
        else if (cp == 0x3000u || cp == 0x00A0u || (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x202Fu || cp == 0x205Fu) compat.push_back(' ');
        else if (cp == 0x2026u) { compat.push_back('.'); compat.push_back('.'); compat.push_back('.'); }
        else if (cp == 0x00B2u) compat.push_back('2');
        else if (cp == 0x00B3u) compat.push_back('3');
        else if (cp == 0x00B9u) compat.push_back('1');
        else if (cp == 0xFB00u) { compat.push_back('f'); compat.push_back('f'); }
        else if (cp == 0xFB01u) { compat.push_back('f'); compat.push_back('i'); }
        else if (cp == 0xFB02u) { compat.push_back('f'); compat.push_back('l'); }
        else if (cp == 0xFB03u) { compat.push_back('f'); compat.push_back('f'); compat.push_back('i'); }
        else if (cp == 0xFB04u) { compat.push_back('f'); compat.push_back('f'); compat.push_back('l'); }
        else compat.push_back(cp);
    }
    return unicode_cpts_normalize_nfc(compat);
}

inline void append_cp(std::string & out, uint32_t cp) {
    if (cp < 0x80u) out.push_back(static_cast<char>(cp));
    else out += unicode_cpt_to_utf8(cp);
}

}  // namespace

std::string clean_text(const std::string & text) {
    if (text.empty()) return "";
    std::string out;
    out.reserve(text.size());
    bool in_ws = true;
    if (is_all_ascii(text)) {
        for (unsigned char c : text) {
            if (is_ctrl_strip(c) || is_ascii_ws(c)) {
                if (!in_ws) { out.push_back(' '); in_ws = true; }
            } else { in_ws = false; out.push_back(static_cast<char>(c)); }
        }
    } else {
        for (uint32_t cp : normalize_nfkc_cpts(text)) {
            if (is_ctrl_strip(cp) || is_unicode_ws(cp)) {
                if (!in_ws) { out.push_back(' '); in_ws = true; }
            } else { in_ws = false; append_cp(out, cp); }
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::string norm_key(const std::string & text) {
    if (text.empty()) return "";
    std::string out;
    out.reserve(text.size());
    bool in_ws = true;
    if (is_all_ascii(text)) {
        for (unsigned char c : text) {
            char low = ascii_lower_ch(static_cast<char>(c));
            if (is_ascii_alnum_u(static_cast<uint32_t>(low))) { in_ws = false; out.push_back(low); }
            else if (!in_ws) { out.push_back(' '); in_ws = true; }
        }
    } else {
        for (uint32_t cp : normalize_nfkc_cpts(text)) {
            uint32_t low = cp < 128u ? static_cast<uint32_t>(ascii_lower_ch(static_cast<char>(cp))) : unicode_tolower(cp);
            if (is_unicode_word_char(low)) { in_ws = false; append_cp(out, low); }
            else if (!in_ws) { out.push_back(' '); in_ws = true; }
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::string neutralize_xml(const std::string & text) {
    if (text.empty() || text.find('<') == std::string::npos) return text;
    static const char * const kTags[] = {"recalled_memory","tool_response","assistant","profile","memory","system","user"};
    std::string out;
    out.reserve(text.size());
    const size_t n = text.size();
    for (size_t i = 0; i < n;) {
        if (text[i] == '<') {
            size_t j = i + 1 + (i + 1 < n && text[i + 1] == '/' ? 1 : 0);
            bool matched = false;
            for (const char * tag : kTags) {
                size_t tl = std::strlen(tag);
                if (j + tl <= n) {
                    bool eq = true;
                    for (size_t k = 0; k < tl; ++k) if (ascii_lower_ch(text[j + k]) != tag[k]) { eq = false; break; }
                    if (eq) {
                        size_t after = j + tl;
                        bool b_ok = (after == n);
                        if (!b_ok) { size_t off = after; b_ok = !is_unicode_word_char(unicode_cpt_from_utf8(text, off)); }
                        if (b_ok) {
                            size_t close = text.find('>', after);
                            if (close != std::string::npos) {
                                size_t s = i, e = close + 1;
                                while (s < e && (text[s] == '<' || text[s] == '>')) ++s;
                                while (e > s && (text[e - 1] == '<' || text[e - 1] == '>')) --e;
                                out.push_back('['); out.append(text, s, e - s); out.push_back(']');
                                i = close + 1; matched = true; break;
                            }
                        }
                    }
                }
            }
            if (matched) continue;
        }
        out.push_back(text[i++]);
    }
    return out;
}

std::vector<std::string> extract_hard_literals(const std::string & text) {
    std::vector<std::string> out;
    if (text.empty()) return out;
    auto cpts = unicode_cpts_from_utf8(text);
    const size_t n = cpts.size();
    std::unordered_set<std::string> seen;
    auto is_d1 = [](uint32_t c) { return c == '.' || c == '/' || c == ':' || c == '_' || c == '\\' || c == '-'; };
    auto is_d4 = [](uint32_t c) { return c == '-' || c == '/' || c == '.' || c == ':'; };

    for (size_t i = 0; i < n;) {
        if (!is_ascii_alnum_u(cpts[i]) || (i > 0 && is_unicode_word_char(cpts[i - 1]))) { ++i; continue; }
        size_t end = 0;
        if (is_ascii_alpha(cpts[i]) || cpts[i] == '_') {
            size_t j = i + 1; bool has_d = false;
            while (j < n) {
                if (is_ascii_alnum_u(cpts[j])) {
                    if (cpts[j] == '_' && j + 1 < n && is_ascii_alnum_u(cpts[j + 1])) has_d = true;
                    ++j;
                } else if (is_d1(cpts[j]) && j + 1 < n && is_ascii_alnum_u(cpts[j + 1])) { has_d = true; ++j; }
                else break;
            }
            if (has_d && (j == n || !is_unicode_word_char(cpts[j]))) end = j;
        }
        if (!end && i + 1 < n && is_ascii_upper(cpts[i]) && is_ascii_upper(cpts[i + 1])) {
            size_t j = i + 2;
            while (j < n && (is_ascii_upper(cpts[j]) || is_ascii_digit(cpts[j]) || cpts[j] == '_')) ++j;
            if (j == n || !is_unicode_word_char(cpts[j])) end = j;
        }
        if (!end && is_ascii_lower(cpts[i])) {
            size_t j = i; while (j < n && is_ascii_lower(cpts[j])) ++j;
            if (j > i && j < n && is_ascii_upper(cpts[j])) {
                ++j; while (j < n && (is_ascii_alpha(cpts[j]) || is_ascii_digit(cpts[j]))) ++j;
                if (j == n || !is_unicode_word_char(cpts[j])) end = j;
            }
        }
        if (!end && is_ascii_digit(cpts[i])) {
            size_t j = i; while (j < n && is_ascii_digit(cpts[j])) ++j;
            bool grp = false;
            while (j + 1 < n && is_d4(cpts[j]) && is_ascii_digit(cpts[j + 1])) {
                grp = true; ++j; while (j < n && is_ascii_digit(cpts[j])) ++j;
            }
            if ((grp || (j - i >= 3)) && (j == n || !is_unicode_word_char(cpts[j]))) end = j;
        }
        if (end > i) {
            std::string tok, low;
            tok.reserve(end - i); low.reserve(end - i);
            for (size_t k = i; k < end; ++k) { char c = char(cpts[k]); tok.push_back(c); low.push_back(ascii_lower_ch(c)); }
            if (seen.insert(low).second) out.push_back(std::move(tok));
            i = end;
        } else ++i;
    }
    return out;
}

std::string truncate_bytes_utf8(const std::string & text, size_t max_bytes) {
    if (text.size() <= max_bytes) return text;
    if (max_bytes == 0) return "";
    size_t end = max_bytes, lead = end;
    while (lead > 0 && (uint8_t(text[lead - 1]) & 0xC0u) == 0x80u) --lead;
    if (lead > 0) {
        uint8_t b = uint8_t(text[lead - 1]);
        size_t exp = (b < 0x80u) ? 1 : ((b & 0xE0u) == 0xC0u ? 2 : ((b & 0xF0u) == 0xE0u ? 3 : 4));
        if (lead - 1 + exp > max_bytes) end = lead - 1;
    }
    return text.substr(0, end);
}

std::string to_lower_utf8(const std::string & text) {
    if (text.empty()) return "";
    if (is_all_ascii(text)) {
        std::string out = text;
        for (char & c : out) c = ascii_lower_ch(c);
        return out;
    }
    auto cpts = unicode_cpts_from_utf8(text);
    std::string out; out.reserve(text.size());
    for (uint32_t cp : cpts) append_cp(out, cp < 128u ? uint32_t(ascii_lower_ch(char(cp))) : unicode_tolower(cp));
    return out;
}

size_t utf8_codepoint_len(const std::string & text) {
    size_t n = 0;
    for (unsigned char c : text) if ((c & 0xC0u) != 0x80u) ++n;
    return n;
}

std::string utf8_slice_codepoints(const std::string & text, size_t max_cp) {
    if (text.empty() || max_cp == 0) return "";
    size_t cp = 0, i = 0, n = text.size();
    while (i < n && cp < max_cp) {
        unsigned char c = uint8_t(text[i]);
        size_t step = c < 0x80u ? 1 : ((c & 0xE0u) == 0xC0u ? 2 : ((c & 0xF0u) == 0xE0u ? 3 : 4));
        if (i + step > n) break;
        i += step; ++cp;
    }
    return text.substr(0, i);
}

std::string sha256_hex(const std::vector<std::pair<const uint8_t *, size_t>> & chunks) {
    sha256_t ctx; sha256_init(&ctx);
    for (const auto & ch : chunks) if (ch.first && ch.second > 0) sha256_update(&ctx, ch.first, ch.second);
    unsigned char d[SHA256_DIGEST_SIZE]; sha256_final(&ctx, d);
    static const char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) { out[2 * i] = kHex[(d[i] >> 4) & 0xF]; out[2 * i + 1] = kHex[d[i] & 0xF]; }
    return out;
}

std::string sha256_text(const std::string & text) {
    return sha256_hex({{reinterpret_cast<const uint8_t *>(text.data()), text.size()}});
}

}  // namespace mk
