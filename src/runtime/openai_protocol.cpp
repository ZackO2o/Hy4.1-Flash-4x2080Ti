#include "huateng/openai_protocol.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <sstream>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace huateng {
namespace protocol {


std::string sanitize_utf8(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            ++i;
        } else if ((c & 0xE0) == 0xC0) {
            if (i + 1 < n && (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80) {
                out.append(s, i, 2);
                i += 2;
            } else {
                ++i;
            }
        } else if ((c & 0xF0) == 0xE0) {
            if (i + 2 < n &&
                (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0) == 0x80) {
                out.append(s, i, 3);
                i += 3;
            } else {
                ++i;
            }
        } else if ((c & 0xF8) == 0xF0) {
            if (i + 3 < n &&
                (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80 &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0) == 0x80 &&
                (static_cast<unsigned char>(s[i + 3]) & 0xC0) == 0x80) {
                out.append(s, i, 4);
                i += 4;
            } else {
                ++i;
            }
        } else {
            ++i; // Drop stray invalid UTF-8 byte
        }
    }
    return out;
}

// Extracts the longest valid complete UTF-8 prefix from `buf`, leaving only 0..3 trailing incomplete bytes.
std::string pop_complete_utf8_prefix(std::string& buf) {
    const size_t n = buf.size();
    if (n == 0) return {};
    size_t valid_end = n;
    // Inspect up to the last 3 bytes for an incomplete leading byte of a multi-byte UTF-8 sequence.
    const size_t scan_start = (n > 3) ? (n - 3) : 0;
    for (size_t i = n; i > scan_start; --i) {
        unsigned char c = static_cast<unsigned char>(buf[i - 1]);
        if ((c & 0xC0) == 0x80) continue; // continuation byte
        size_t need = 1;
        if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        if ((i - 1) + need > n) {
            valid_end = i - 1;
        }
        break;
    }
    if (valid_end == 0) return {};
    std::string out = buf.substr(0, valid_end);
    buf.erase(0, valid_end);
    return out;
}

std::string json_escape(const std::string& raw) {
    std::string s = sanitize_utf8(raw);
    std::string o;
    o.reserve(s.size() + 16);
    for (unsigned char uc : s) {
        char c = static_cast<char>(uc);
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (uc < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(uc));
            o += buf;
        } else {
            o.push_back(c);
        }
    }
    return o;
}

void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool parse_hex4(const std::string& s, size_t pos, uint32_t& out) {
    if (pos + 4 > s.size()) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        char ch = s[pos + i];
        v <<= 4;
        if (ch >= '0' && ch <= '9') v |= static_cast<uint32_t>(ch - '0');
        else if (ch >= 'a' && ch <= 'f') v |= static_cast<uint32_t>(10 + ch - 'a');
        else if (ch >= 'A' && ch <= 'F') v |= static_cast<uint32_t>(10 + ch - 'A');
        else return false;
    }
    out = v;
    return true;
}

// Parse JSON string starting at opening quote `pos` -> advances `pos` past closing quote
std::string parse_json_str_at(const std::string& s, size_t& pos) {
    std::string val;
    if (pos >= s.size() || s[pos] != '"') return val;
    ++pos;
    while (pos < s.size() && s[pos] != '"') {
        if (s[pos] == '\\' && pos + 1 < s.size()) {
            ++pos;
            if (s[pos] == 'n') val.push_back('\n');
            else if (s[pos] == 'r') val.push_back('\r');
            else if (s[pos] == 't') val.push_back('\t');
            else if (s[pos] == 'b') val.push_back('\b');
            else if (s[pos] == 'f') val.push_back('\f');
            else if (s[pos] == 'u') {
                uint32_t cp = 0;
                if (parse_hex4(s, pos + 1, cp)) {
                    pos += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 < s.size() &&
                        s[pos + 1] == '\\' && s[pos + 2] == 'u') {
                        uint32_t lo = 0;
                        if (parse_hex4(s, pos + 3, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            pos += 6;
                        }
                    }
                    append_utf8_cp(val, cp);
                }
            } else {
                val.push_back(s[pos]);
            }
        } else {
            val.push_back(s[pos]);
        }
        ++pos;
    }
    if (pos < s.size() && s[pos] == '"') ++pos;
    return val;
}

// Skip any JSON value cleanly (string, object, array, number, bool, null)
void skip_json_val(const std::string& s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
    if (pos >= s.size()) return;
    if (s[pos] == '"') { (void)parse_json_str_at(s, pos); return; }
    if (s[pos] == '{' || s[pos] == '[') {
        char open = s[pos], close = (open == '{') ? '}' : ']';
        int depth = 0;
        while (pos < s.size()) {
            if (s[pos] == '"') { (void)parse_json_str_at(s, pos); continue; }
            if (s[pos] == open) ++depth;
            else if (s[pos] == close) { --depth; ++pos; if (depth <= 0) break; continue; }
            ++pos;
        }
        return;
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']') ++pos;
}

// Top-level JSON key scanner: locates value slice for `key` ONLY at object depth 1,
// completely ignoring any matching key names inside nested `"messages"` or user text!
bool find_top_level_json_val(const std::string& body, const std::string& key,
                             size_t& out_start, size_t& out_end) {
    size_t i = 0;
    const size_t n = body.size();
    auto skip_ws = [&]() {
        while (i < n && (body[i] == ' ' || body[i] == '\t' || body[i] == '\n' || body[i] == '\r')) ++i;
    };
    auto skip_str = [&]() {
        if (i >= n || body[i] != '"') return;
        ++i;
        while (i < n && body[i] != '"') {
            if (body[i] == '\\' && i + 1 < n) ++i;
            ++i;
        }
        if (i < n) ++i;
    };
    auto skip_val = [&]() {
        skip_ws();
        if (i >= n) return;
        if (body[i] == '"') { skip_str(); return; }
        if (body[i] == '{' || body[i] == '[') {
            char open = body[i], close = (open == '{') ? '}' : ']';
            int depth = 0;
            while (i < n) {
                if (body[i] == '"') { skip_str(); continue; }
                if (body[i] == open) ++depth;
                else if (body[i] == close) { --depth; ++i; if (depth <= 0) break; continue; }
                ++i;
            }
            return;
        }
        while (i < n && body[i] != ',' && body[i] != '}' && body[i] != ']') ++i;
    };
    skip_ws();
    if (i >= n || body[i] != '{') return false;
    ++i;
    while (i < n) {
        skip_ws();
        if (i >= n || body[i] == '}') break;
        if (body[i] == ',') { ++i; continue; }
        if (body[i] != '"') break;
        size_t k0 = i + 1;
        skip_str();
        size_t k1 = (i > 0) ? (i - 1) : k0;
        skip_ws();
        if (i < n && body[i] == ':') ++i;
        skip_ws();
        size_t v0 = i;
        skip_val();
        size_t v1 = i;
        while (v1 > v0 && (body[v1 - 1] == ' ' || body[v1 - 1] == '\t' || body[v1 - 1] == '\n' || body[v1 - 1] == '\r')) --v1;
        if (k1 - k0 == key.size() && body.compare(k0, key.size(), key) == 0) {
            out_start = v0;
            out_end = v1;
            return true;
        }
    }
    return false;
}

// Official Hy4.1 chat_template.jinja `tool_to_json` sanitizer:
//   - Drops tools where `"defer_loading": true`
//   - Strips top-level `"defer_loading"` and `"strict"` metadata keys from tool JSON
static std::string sanitize_tool_def_json(const std::string& raw_obj, bool& out_deferred) {
    out_deferred = false;
    size_t i = 0;
    const size_t n = raw_obj.size();
    auto skip_ws = [&]() {
        while (i < n && (raw_obj[i] == ' ' || raw_obj[i] == '\t' || raw_obj[i] == '\n' || raw_obj[i] == '\r')) ++i;
    };
    skip_ws();
    if (i >= n || raw_obj[i] != '{') return raw_obj;
    ++i;
    std::string out = "{";
    bool first = true;
    while (i < n) {
        skip_ws();
        if (i >= n || raw_obj[i] == '}') break;
        if (raw_obj[i] == ',') { ++i; continue; }
        if (raw_obj[i] != '"') return raw_obj;
        size_t kp = i;
        std::string key = parse_json_str_at(raw_obj, kp);
        i = kp;
        skip_ws();
        if (i < n && raw_obj[i] == ':') ++i;
        skip_ws();
        size_t v0 = i;
        skip_json_val(raw_obj, i);
        size_t v1 = i;
        while (v1 > v0 && (raw_obj[v1 - 1] == ' ' || raw_obj[v1 - 1] == '\t' || raw_obj[v1 - 1] == '\n' || raw_obj[v1 - 1] == '\r')) --v1;
        if (key == "defer_loading") {
            if (v1 - v0 == 4 && raw_obj.compare(v0, 4, "true") == 0) out_deferred = true;
            continue;
        }
        if (key == "strict") continue;
        if (!first) out += ", ";
        first = false;
        out += "\"" + json_escape(key) + "\": ";
        out.append(raw_obj, v0, v1 - v0);
    }
    out += "}";
    return out;
}

// Parse OpenAI top-level "tools": [ {"type":"function","function":{...}}, ... ] array.
void parse_tools_array(const std::string& body, std::vector<std::string>& out_tool_defs) {
    out_tool_defs.clear();
    size_t ts = 0, te = 0;
    if (!find_top_level_json_val(body, "tools", ts, te)) return;
    if (ts >= te || body[ts] != '[') return;
    size_t p = ts + 1;
    while (p < te) {
        while (p < te && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r' || body[p] == ',')) ++p;
        if (p >= te || body[p] == ']') break;
        size_t s0 = p;
        skip_json_val(body, p);
        std::string item = body.substr(s0, p - s0);
        // Unwrap {"type":"function","function":{...}} -> {...} matching official chat_template.jinja!
        std::string fn_json;
        size_t fs = 0, fe = 0;
        if (find_top_level_json_val(item, "function", fs, fe) && fs < fe && item[fs] == '{') {
            fn_json = item.substr(fs, fe - fs);
        } else if (!item.empty() && item[0] == '{') {
            fn_json = std::move(item);
        }
        if (!fn_json.empty()) {
            bool deferred = false;
            std::string clean = sanitize_tool_def_json(fn_json, deferred);
            if (!deferred && !clean.empty()) {
                out_tool_defs.push_back(std::move(clean));
            }
        }
    }
}

// Extract declared tool names and per-parameter JSON Schema types (for lossless argument typing).
ToolParamTypes extract_tool_param_types(const std::vector<std::string>& tool_defs) {
    ToolParamTypes reg;
    for (const auto& td : tool_defs) {
        std::string tname = top_json_str(td, "name", "");
        if (tname.empty()) continue;
        auto& pmap = reg[tname];
        size_t ps = 0, pe = 0;
        if (!find_top_level_json_val(td, "parameters", ps, pe) || ps >= pe || td[ps] != '{') continue;
        std::string params_obj = td.substr(ps, pe - ps);
        size_t prs = 0, pre = 0;
        if (!find_top_level_json_val(params_obj, "properties", prs, pre) || prs >= pre || params_obj[prs] != '{') continue;
        std::string props = params_obj.substr(prs, pre - prs);
        size_t i = 1;
        const size_t n = props.size();
        while (i < n) {
            while (i < n && (props[i] == ' ' || props[i] == '\t' || props[i] == '\n' || props[i] == '\r' || props[i] == ',')) ++i;
            if (i >= n || props[i] == '}') break;
            if (props[i] != '"') break;
            std::string pname = parse_json_str_at(props, i);
            while (i < n && (props[i] == ' ' || props[i] == '\t' || props[i] == '\n' || props[i] == '\r')) ++i;
            if (i < n && props[i] == ':') ++i;
            while (i < n && (props[i] == ' ' || props[i] == '\t' || props[i] == '\n' || props[i] == '\r')) ++i;
            size_t v0 = i;
            skip_json_val(props, i);
            if (v0 < i && props[v0] == '{') {
                std::string pobj = props.substr(v0, i - v0);
                size_t ts = 0, te = 0;
                if (find_top_level_json_val(pobj, "type", ts, te) && ts < te) {
                    if (pobj[ts] == '"') {
                        size_t qp = ts;
                        pmap[pname] = parse_json_str_at(pobj, qp);
                    } else if (pobj[ts] == '[') {
                        // Union type e.g. ["string", "null"] -> pick first non-null type
                        size_t ap = ts + 1;
                        while (ap < te) {
                            while (ap < te && (pobj[ap] == ' ' || pobj[ap] == '\t' || pobj[ap] == '\n' || pobj[ap] == '\r' || pobj[ap] == ',')) ++ap;
                            if (ap >= te || pobj[ap] == ']') break;
                            if (pobj[ap] == '"') {
                                std::string t = parse_json_str_at(pobj, ap);
                                if (!t.empty() && t != "null") { pmap[pname] = std::move(t); break; }
                            } else {
                                skip_json_val(pobj, ap);
                            }
                        }
                    }
                }
            }
        }
    }
    return reg;
}

namespace {

static const char* const kToolOpenMarkers[] = {
    "<tool_calls:opensource>",
    "<tool_call:opensource>",
    "<|调用|>",
    "<｜调用｜>",
    "< | 调用 | >",
    "<|DSML|",
    "<｜DSML｜",
    "< | DSML |",
    "< ｜DSML｜",
    "<dsml:",
};

static const char* const kGenericXmlToolMarkers[] = {
    "<tool_call>",
    "<tool_calls>",
    "<function_calls>",
    "<functions.",
};

} // namespace

size_t find_tool_tag_start(const std::string& s, size_t* out_match_len, bool include_generic_xml) {
    size_t best = std::string::npos;
    size_t best_len = 0;
    auto scan = [&](const char* const* arr, size_t n) {
        for (size_t k = 0; k < n; ++k) {
            const char* m = arr[k];
            size_t pos = s.find(m);
            if (pos != std::string::npos && (best == std::string::npos || pos < best)) {
                best = pos;
                best_len = std::strlen(m);
            }
        }
    };
    scan(kToolOpenMarkers, sizeof(kToolOpenMarkers) / sizeof(kToolOpenMarkers[0]));
    if (include_generic_xml) {
        scan(kGenericXmlToolMarkers, sizeof(kGenericXmlToolMarkers) / sizeof(kGenericXmlToolMarkers[0]));
    }
    if (out_match_len) *out_match_len = best_len;
    return best;
}

// Returns earliest tail offset in `s` that is a proper prefix of any tool-call opening marker
// (or `s.size()` if no tail prefix matches), enabling zero-leak SSE holdback with 0 latency on normal prose.
size_t tool_tag_prefix_holdback_pos(const std::string& s, bool include_generic_xml) {
    if (s.empty()) return 0;
    constexpr size_t kMaxMarkerLen = 24;
    const size_t scan_from = (s.size() > kMaxMarkerLen) ? (s.size() - kMaxMarkerLen) : 0;
    for (size_t i = scan_from; i < s.size(); ++i) {
        if (s[i] != '<') continue;
        const size_t rem = s.size() - i;
        for (const char* m : kToolOpenMarkers) {
            const size_t mlen = std::strlen(m);
            if (rem < mlen && s.compare(i, rem, m, rem) == 0) {
                return i;
            }
        }
        if (include_generic_xml) {
            for (const char* m : kGenericXmlToolMarkers) {
                const size_t mlen = std::strlen(m);
                if (rem < mlen && s.compare(i, rem, m, rem) == 0) {
                    return i;
                }
            }
        }
    }
    return s.size();
}

std::string top_json_str(const std::string& body, const std::string& key, const std::string& def) {
    size_t s = 0, e = 0;
    if (!find_top_level_json_val(body, key, s, e) || s >= e || body[s] != '"') return def;
    size_t p = s;
    return parse_json_str_at(body, p);
}

int32_t top_json_int(const std::string& body, const std::string& key, int32_t def) {
    size_t s = 0, e = 0;
    if (!find_top_level_json_val(body, key, s, e) || s >= e) return def;
    char* endp = nullptr;
    long v = std::strtol(body.c_str() + s, &endp, 10);
    return (endp && endp > body.c_str() + s) ? static_cast<int32_t>(v) : def;
}

bool top_json_u64(const std::string& body, const std::string& key, uint64_t& out) {
    size_t s = 0, e = 0;
    if (!find_top_level_json_val(body, key, s, e) || s >= e || body[s] < '0' || body[s] > '9') return false;
    char* endp = nullptr;
    unsigned long long v = std::strtoull(body.c_str() + s, &endp, 10);
    if (!endp || endp == body.c_str() + s) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

float top_json_float(const std::string& body, const std::string& key, float def) {
    size_t s = 0, e = 0;
    if (!find_top_level_json_val(body, key, s, e) || s >= e) return def;
    char* endp = nullptr;
    float v = std::strtof(body.c_str() + s, &endp);
    return (endp && endp > body.c_str() + s) ? v : def;
}

int32_t top_json_tristate_bool(const std::string& body, const std::string& key) {
    size_t s = 0, e = 0;
    if (!find_top_level_json_val(body, key, s, e) || s >= e) return -1;
    if (e - s == 4 && body.compare(s, 4, "true") == 0) return 1;
    if (e - s == 5 && body.compare(s, 5, "false") == 0) return 0;
    return -1;
}

bool top_json_bool(const std::string& body, const std::string& key, bool def) {
    int32_t v = top_json_tristate_bool(body, key);
    return (v < 0) ? def : (v != 0);
}

bool parse_top_json_pos_int_or_null(const std::string& body, const std::string& key,
                                    bool& out_present_non_null, int32_t& out_val) {
    out_present_non_null = false;
    out_val = 0;
    size_t s = 0, e = 0;
    if (!find_top_level_json_val(body, key, s, e) || s >= e) return true;
    if (e - s == 4 && body.compare(s, 4, "null") == 0) return true;
    out_present_non_null = true;
    uint64_t v = 0;
    for (size_t i = s; i < e; ++i) {
        char c = body[i];
        if (c < '0' || c > '9') return false;
        if (v > (static_cast<uint64_t>(INT32_MAX) - 9ULL) / 10ULL) return false;
        v = v * 10ULL + static_cast<uint64_t>(c - '0');
    }
    if (v == 0 || v > static_cast<uint64_t>(INT32_MAX)) return false;
    out_val = static_cast<int32_t>(v);
    return true;
}

bool contains_hy41_image_special_token(const std::string& text) {
    static const char* kImgToks[3] = {
        "<｜hy_image\xe2\x96\x81" "start:opensource｜>",
        "<｜hy_image\xe2\x96\x81" "pad:opensource｜>",
        "<｜hy_image\xe2\x96\x81" "end:opensource｜>"
    };
    for (const char* tok : kImgToks) {
        if (text.find(tok) != std::string::npos) return true;
    }
    return false;
}

// Parse full OpenAI "messages": [ {"role":..., "content": "..." | [...], "tool_calls":[...]} ] array!
// Emits official Hy4.1 inline <｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>
// at the exact position of every image_url (supporting multi-image & multi-turn vision conversations!).
void parse_chat_messages(const std::string& body,
                         std::vector<huateng::ChatMessage>& out_msgs,
                         std::vector<std::string>& out_img_urls,
                         bool* out_has_injected_img_tok) {
    out_msgs.clear();
    out_img_urls.clear();
    if (out_has_injected_img_tok) *out_has_injected_img_tok = false;
    size_t ms = 0, me = 0;
    if (!find_top_level_json_val(body, "messages", ms, me) || ms >= me || body[ms] != '[') return;
    size_t p = ms + 1;
    auto skip_ws = [&]() {
        while (p < me && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r' || body[p] == ',')) ++p;
    };
    static const std::string kHyImgTag =
        "<｜hy_image\xe2\x96\x81" "start:opensource｜>"
        "<｜hy_image\xe2\x96\x81" "pad:opensource｜>"
        "<｜hy_image\xe2\x96\x81" "end:opensource｜>";
    while (p < me) {
        skip_ws();
        if (p >= me || body[p] == ']') break;
        if (body[p] != '{') { skip_json_val(body, p); continue; }
        size_t obj_start = p;
        skip_json_val(body, p);
        std::string obj = body.substr(obj_start, p - obj_start);

        huateng::ChatMessage cm;
        cm.role = top_json_str(obj, "role", "user");
        cm.reasoning = top_json_str(obj, "reasoning_content", "");
        if (cm.reasoning.empty()) cm.reasoning = top_json_str(obj, "reasoning", "");
        if (out_has_injected_img_tok && contains_hy41_image_special_token(cm.reasoning)) {
            *out_has_injected_img_tok = true;
        }
        cm.tool_call_id = top_json_str(obj, "tool_call_id", "");

        size_t cs = 0, ce = 0;
        if (find_top_level_json_val(obj, "content", cs, ce) && cs < ce) {
            if (obj[cs] == '"') {
                size_t cq = cs;
                cm.content = parse_json_str_at(obj, cq);
                if (out_has_injected_img_tok && contains_hy41_image_special_token(cm.content)) {
                    *out_has_injected_img_tok = true;
                }
            } else if (obj[cs] == '{') {
                // Handle JSON-object tool content (non-string) gracefully without dropping it!
                cm.content = obj.substr(cs, ce - cs);
            } else if (obj[cs] == '[') {
                size_t ap = cs + 1;
                while (ap < ce) {
                    while (ap < ce && (obj[ap] == ' ' || obj[ap] == '\t' || obj[ap] == '\n' || obj[ap] == '\r' || obj[ap] == ',')) ++ap;
                    if (ap >= ce || obj[ap] == ']') break;
                    size_t is0 = ap;
                    skip_json_val(obj, ap);
                    std::string item = obj.substr(is0, ap - is0);
                    std::string itype = top_json_str(item, "type", "");
                    if (itype == "text") {
                        std::string t = top_json_str(item, "text", "");
                        if (out_has_injected_img_tok && contains_hy41_image_special_token(t)) {
                            *out_has_injected_img_tok = true;
                        }
                        if (!cm.content.empty() && !t.empty()) cm.content += "\n";
                        cm.content += t;
                    } else if (itype == "image_url" || itype == "image") {
                        std::string u;
                        size_t ius = 0, iue = 0;
                        if (find_top_level_json_val(item, "image_url", ius, iue) && ius < iue) {
                            if (item[ius] == '{') u = top_json_str(item.substr(ius, iue - ius), "url", "");
                            else if (item[ius] == '"') { size_t iq = ius; u = parse_json_str_at(item, iq); }
                        }
                        if (u.empty()) u = top_json_str(item, "url", "");
                        if (u.empty()) u = top_json_str(item, "image", "");
                        if (!u.empty() && out_img_urls.size() < 8) {
                            cm.content += kHyImgTag;
                            out_img_urls.push_back(std::move(u));
                        }
                    }
                }
            }
        }

        // Parse assistant history tool_calls[] for full multi-turn agent tool loops!
        size_t tcs = 0, tce = 0;
        if (find_top_level_json_val(obj, "tool_calls", tcs, tce) && tcs < tce && obj[tcs] == '[') {
            size_t tp = tcs + 1;
            while (tp < tce) {
                while (tp < tce && (obj[tp] == ' ' || obj[tp] == '\t' || obj[tp] == '\n' || obj[tp] == '\r' || obj[tp] == ',')) ++tp;
                if (tp >= tce || obj[tp] == ']') break;
                size_t ts0 = tp;
                skip_json_val(obj, tp);
                std::string tc_obj = obj.substr(ts0, tp - ts0);
                huateng::ToolCallItem tci;
                tci.id = top_json_str(tc_obj, "id", "");
                size_t fs = 0, fe = 0;
                if (find_top_level_json_val(tc_obj, "function", fs, fe) && fs < fe && tc_obj[fs] == '{') {
                    std::string fn_obj = tc_obj.substr(fs, fe - fs);
                    tci.name = top_json_str(fn_obj, "name", "");
                    size_t as = 0, ae = 0;
                    if (find_top_level_json_val(fn_obj, "arguments", as, ae) && as < ae) {
                        if (fn_obj[as] == '"') {
                            size_t aq = as;
                            tci.arguments_json = parse_json_str_at(fn_obj, aq);
                        } else {
                            tci.arguments_json = fn_obj.substr(as, ae - as);
                        }
                    }
                }
                if (!tci.name.empty()) cm.tool_calls.push_back(std::move(tci));
            }
        }
        out_msgs.push_back(std::move(cm));
    }
}

// Strict RFC-8259 JSON literal validator:
//   - Accepts true, false, null
//   - Accepts valid JSON numbers (rejects leading-zero strings like "010123" or "+5"!)
//   - Accepts structurally valid JSON objects {...} / arrays [...] (rejects "{hello}" or "{1, 2}"!)
bool is_json_literal_value(const std::string& v) {
    if (v.empty()) return false;
    if (v == "true" || v == "false" || v == "null") return true;
    const size_t n = v.size();
    if (v[0] == '{' || v[0] == '[') {
        size_t i = 0;
        auto skip_ws = [&]() {
            while (i < n && (v[i] == ' ' || v[i] == '\t' || v[i] == '\n' || v[i] == '\r')) ++i;
        };
        std::function<bool(int)> check_val = [&](int depth) -> bool {
            if (depth > 32) return false;
            skip_ws();
            if (i >= n) return false;
            if (v[i] == '"') {
                ++i;
                while (i < n && v[i] != '"') {
                    if (v[i] == '\\') { if (++i >= n) return false; }
                    else if (static_cast<unsigned char>(v[i]) < 0x20) return false;
                    ++i;
                }
                if (i >= n) return false;
                ++i;
                return true;
            }
            if (v[i] == '{') {
                ++i;
                skip_ws();
                if (i < n && v[i] == '}') { ++i; return true; }
                while (i < n) {
                    skip_ws();
                    if (i >= n || v[i] != '"') return false;
                    if (!check_val(depth + 1)) return false;
                    skip_ws();
                    if (i >= n || v[i] != ':') return false;
                    ++i;
                    if (!check_val(depth + 1)) return false;
                    skip_ws();
                    if (i < n && v[i] == ',') { ++i; continue; }
                    if (i < n && v[i] == '}') { ++i; return true; }
                    return false;
                }
                return false;
            }
            if (v[i] == '[') {
                ++i;
                skip_ws();
                if (i < n && v[i] == ']') { ++i; return true; }
                while (i < n) {
                    if (!check_val(depth + 1)) return false;
                    skip_ws();
                    if (i < n && v[i] == ',') { ++i; continue; }
                    if (i < n && v[i] == ']') { ++i; return true; }
                    return false;
                }
                return false;
            }
            if (v.compare(i, 4, "true") == 0)  { i += 4; return true; }
            if (v.compare(i, 5, "false") == 0) { i += 5; return true; }
            if (v.compare(i, 4, "null") == 0)  { i += 4; return true; }
            size_t ns0 = i;
            if (v[i] == '-') ++i;
            if (i >= n || v[i] < '0' || v[i] > '9') return false;
            if (v[i] == '0') {
                ++i;
                if (i < n && v[i] >= '0' && v[i] <= '9') return false; // leading zero forbidden
            } else {
                while (i < n && v[i] >= '0' && v[i] <= '9') ++i;
            }
            if (i < n && v[i] == '.') {
                ++i;
                if (i >= n || v[i] < '0' || v[i] > '9') return false;
                while (i < n && v[i] >= '0' && v[i] <= '9') ++i;
            }
            if (i < n && (v[i] == 'e' || v[i] == 'E')) {
                ++i;
                if (i < n && (v[i] == '+' || v[i] == '-')) ++i;
                if (i >= n || v[i] < '0' || v[i] > '9') return false;
                while (i < n && v[i] >= '0' && v[i] <= '9') ++i;
            }
            return i > ns0;
        };
        if (!check_val(0)) return false;
        skip_ws();
        return (i == n);
    }
    // Strict RFC-8259 JSON number check (no leading '+', no leading '0' before digit, no trailing garbage)
    size_t i = 0;
    if (v[i] == '-') ++i;
    if (i >= n || v[i] < '0' || v[i] > '9') return false;
    if (v[i] == '0') {
        ++i;
        if (i < n && v[i] >= '0' && v[i] <= '9') return false;
    } else {
        while (i < n && v[i] >= '0' && v[i] <= '9') ++i;
    }
    if (i < n && v[i] == '.') {
        ++i;
        if (i >= n || v[i] < '0' || v[i] > '9') return false;
        while (i < n && v[i] >= '0' && v[i] <= '9') ++i;
    }
    if (i < n && (v[i] == 'e' || v[i] == 'E')) {
        ++i;
        if (i < n && (v[i] == '+' || v[i] == '-')) ++i;
        if (i >= n || v[i] < '0' || v[i] > '9') return false;
        while (i < n && v[i] >= '0' && v[i] <= '9') ++i;
    }
    return (i == n);
}

// Parse OpenAI top-level "stop": "..." | ["...", ...] (up to 8 non-empty stop sequences).
void parse_stop_sequences(const std::string& body, std::vector<std::string>& out_stops) {
    out_stops.clear();
    size_t s = 0, e = 0;
    if (!find_top_level_json_val(body, "stop", s, e) || s >= e) return;
    if (body[s] == '"') {
        size_t p = s;
        std::string st = parse_json_str_at(body, p);
        if (!st.empty()) out_stops.push_back(std::move(st));
    } else if (body[s] == '[') {
        size_t p = s + 1;
        while (p < e && out_stops.size() < 8) {
            while (p < e && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r' || body[p] == ',')) ++p;
            if (p >= e || body[p] == ']') break;
            if (body[p] == '"') {
                std::string st = parse_json_str_at(body, p);
                if (!st.empty()) out_stops.push_back(std::move(st));
            } else {
                skip_json_val(body, p);
            }
        }
    }
}

// Trims `text` at the earliest occurrence of any stop sequence; returns true if trimmed.
bool trim_at_stop_sequences(std::string& text, const std::vector<std::string>& stops) {
    if (stops.empty() || text.empty()) return false;
    size_t earliest = std::string::npos;
    for (const auto& s : stops) {
        if (s.empty()) continue;
        size_t p = text.find(s);
        if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
            earliest = p;
        }
    }
    if (earliest != std::string::npos) {
        text.resize(earliest);
        return true;
    }
    return false;
}

std::string make_openai_error_json(const std::string& msg, const std::string& type) {
    return "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"" + json_escape(type) + "\",\"code\":null}}";
}

namespace {

std::string trim_ascii_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\n' || s[a] == '\r' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

bool is_declared_tool(const ToolParamTypes* param_types, const std::string& name) {
    if (name.empty()) return false;
    if (!param_types || param_types->empty()) return true;
    return param_types->find(name) != param_types->end();
}

std::string lookup_param_type(const ToolParamTypes* param_types,
                              const std::string& tool_name,
                              const std::string& arg_name) {
    if (!param_types) return {};
    auto it = param_types->find(tool_name);
    if (it == param_types->end()) return {};
    auto pit = it->second.find(arg_name);
    return (pit == it->second.end()) ? std::string{} : pit->second;
}

void write_typed_arg_json(std::ostringstream& args,
                          const std::string& raw_val,
                          const std::string& expected_type,
                          bool force_string) {
    if (force_string || expected_type == "string") {
        args << "\"" << json_escape(raw_val) << "\"";
        return;
    }
    std::string v_trim = trim_ascii_ws(raw_val);
    if (is_json_literal_value(v_trim)) {
        args << v_trim;
    } else {
        args << "\"" << json_escape(raw_val) << "\"";
    }
}

// Parse a complete JSON object {"name":"...", "arguments":{...}|"..."} (in any key order) into ToolCallItem.
bool parse_json_tool_call_obj(const std::string& json_obj,
                              const ToolParamTypes* param_types,
                              uint64_t seq_id,
                              huateng::ToolCallItem& out_item) {
    if (!is_json_literal_value(json_obj) || json_obj.empty() || json_obj[0] != '{') return false;
    std::string fn_name = top_json_str(json_obj, "name", "");
    if (fn_name.empty() || !is_declared_tool(param_types, fn_name)) return false;

    std::string args_json = "{}";
    size_t as = 0, ae = 0;
    if (find_top_level_json_val(json_obj, "arguments", as, ae) && as < ae) {
        if (json_obj[as] == '{') {
            args_json = json_obj.substr(as, ae - as);
            if (!is_json_literal_value(args_json)) return false;
        } else if (json_obj[as] == '"') {
            size_t qp = as;
            std::string unesc = trim_ascii_ws(parse_json_str_at(json_obj, qp));
            if (unesc.empty()) {
                args_json = "{}";
            } else if (unesc[0] == '{' && is_json_literal_value(unesc)) {
                args_json = std::move(unesc);
            } else {
                return false;
            }
        } else {
            return false;
        }
    }
    out_item.id = "call_ht_" + std::to_string(seq_id);
    out_item.name = std::move(fn_name);
    out_item.arguments_json = std::move(args_json);
    return true;
}

// Extract attribute value like name="foo" inside an XML-like opening tag slice.
std::string extract_xml_attr(const std::string& tag, const std::string& attr_name) {
    std::string needle = attr_name + "=\"";
    size_t p = tag.find(needle);
    if (p == std::string::npos) return {};
    size_t v0 = p + needle.size();
    size_t v1 = tag.find('"', v0);
    return (v1 != std::string::npos) ? tag.substr(v0, v1 - v0) : std::string{};
}

} // namespace

// Production-hardened Hy4.1 tool-call parser:
//   1. Strict closure enforcement: truncated (unclosed) tool calls are NEVER emitted as valid `tool_calls`.
//   2. Schema-aware argument typing: `type: "string"` arguments are never coerced to JSON objects/numbers.
//   3. JSON-inside-native-tag & drifted `<|调用|>` / `<|DSML|>` recovery (strictly whitelisted by declared tools).
//   4. Trailing hallucination hygiene: drifted tail tags after valid tool blocks never leak into `content`.
bool parse_hy41_tool_calls(const std::string& content_in,
                           std::string& out_clean_content,
                           std::vector<huateng::ToolCallItem>& out_calls,
                           const ToolParamTypes* param_types,
                           bool* out_truncated,
                           bool allow_fallback_formats) {
    out_calls.clear();
    out_clean_content = content_in;
    if (out_truncated) *out_truncated = false;

    static const std::string kTCallsB = "<tool_calls:opensource>";
    static const std::string kTCallsE = "</tool_calls:opensource>";
    static const std::string kTCallB  = "<tool_call:opensource>";
    static const std::string kTCallE  = "</tool_call:opensource>";
    static const std::string kArgKB   = "<arg_key:opensource>";
    static const std::string kArgKE   = "</arg_key:opensource>";
    static const std::string kArgVB   = "<arg_value:opensource>";
    static const std::string kArgVE   = "</arg_value:opensource>";
    static std::atomic<uint64_t> tc_seq{1};

    // -------------------------------------------------------------------------
    // Path 1: Native Hy4.1 <tool_calls:opensource> / <tool_call:opensource>
    // -------------------------------------------------------------------------
    size_t blk_start = content_in.find(kTCallsB);
    size_t search_from = 0;
    size_t blk_end = std::string::npos;
    bool has_native_block = false;
    if (blk_start != std::string::npos) {
        has_native_block = true;
        search_from = blk_start + kTCallsB.size();
        size_t ce = content_in.find(kTCallsE, search_from);
        if (ce != std::string::npos) {
            blk_end = ce + kTCallsE.size();
        } else {
            blk_end = content_in.size();
            if (out_truncated) *out_truncated = true;
        }
    } else {
        blk_start = content_in.find(kTCallB);
        if (blk_start != std::string::npos) {
            has_native_block = true;
            search_from = blk_start;
            size_t last_ce = content_in.rfind(kTCallE);
            if (last_ce != std::string::npos && last_ce >= blk_start) {
                blk_end = last_ce + kTCallE.size();
                if (content_in.find(kTCallB, blk_end) != std::string::npos) {
                    blk_end = content_in.size();
                    if (out_truncated) *out_truncated = true;
                }
            } else {
                blk_end = content_in.size();
                if (out_truncated) *out_truncated = true;
            }
        }
    }

    if (has_native_block) {
        size_t pos = search_from;
        while (pos < blk_end) {
            size_t cs = content_in.find(kTCallB, pos);
            if (cs == std::string::npos || cs >= blk_end) break;
            size_t body_s = cs + kTCallB.size();
            size_t ce = content_in.find(kTCallE, body_s);
            if (ce == std::string::npos || ce > blk_end) {
                // Unclosed <tool_call:opensource> -> truncated! Do NOT emit half-cut command.
                if (out_truncated) *out_truncated = true;
                break;
            }
            std::string body = content_in.substr(body_s, ce - body_s);
            size_t first_key = body.find(kArgKB);

            if (first_key == std::string::npos) {
                std::string trimmed = trim_ascii_ws(body);
                if (!trimmed.empty() && trimmed.front() == '{' && trimmed.back() == '}') {
                    // Fallback 1b: JSON object inside native <tool_call:opensource>...</tool_call:opensource>
                    huateng::ToolCallItem tci;
                    if (parse_json_tool_call_obj(trimmed, param_types, tc_seq.fetch_add(1), tci)) {
                        out_calls.push_back(std::move(tci));
                    }
                } else if (!trimmed.empty() && trimmed.find('<') == std::string::npos &&
                           trimmed.find('{') == std::string::npos && trimmed.find('\n') == std::string::npos) {
                    // Zero-argument native call: <tool_call:opensource>get_time</tool_call:opensource>
                    if (is_declared_tool(param_types, trimmed)) {
                        huateng::ToolCallItem tci;
                        tci.id = "call_ht_" + std::to_string(tc_seq.fetch_add(1));
                        tci.name = std::move(trimmed);
                        tci.arguments_json = "{}";
                        out_calls.push_back(std::move(tci));
                    }
                }
                pos = ce + kTCallE.size();
                continue;
            }

            std::string fn_name = trim_ascii_ws(body.substr(0, first_key));
            std::ostringstream args;
            args << "{";
            bool first_arg = true;
            bool call_truncated = false;
            size_t ap = first_key;
            while (ap < body.size()) {
                size_t ks = body.find(kArgKB, ap);
                if (ks == std::string::npos) break;
                size_t ke = body.find(kArgKE, ks + kArgKB.size());
                if (ke == std::string::npos) { call_truncated = true; break; }
                std::string k = body.substr(ks + kArgKB.size(), ke - (ks + kArgKB.size()));
                size_t vs = body.find(kArgVB, ke + kArgKE.size());
                if (vs == std::string::npos) { call_truncated = true; break; }
                size_t ve = body.find(kArgVE, vs + kArgVB.size());
                if (ve == std::string::npos) { call_truncated = true; break; }
                std::string v = body.substr(vs + kArgVB.size(), ve - (vs + kArgVB.size()));
                if (!first_arg) args << ",";
                first_arg = false;
                args << "\"" << json_escape(k) << "\":";
                write_typed_arg_json(args, v, lookup_param_type(param_types, fn_name, k), false);
                ap = ve + kArgVE.size();
            }
            args << "}";

            if (call_truncated) {
                if (out_truncated) *out_truncated = true;
            } else if (!fn_name.empty()) {
                huateng::ToolCallItem tci;
                tci.id = "call_ht_" + std::to_string(tc_seq.fetch_add(1));
                tci.name = std::move(fn_name);
                tci.arguments_json = args.str();
                out_calls.push_back(std::move(tci));
            }
            pos = ce + kTCallE.size();
        }

        if (out_calls.empty()) return false;
        out_clean_content = content_in.substr(0, blk_start);
        if (blk_end < content_in.size()) {
            std::string tail = strip_hy41_tool_blocks(content_in.substr(blk_end));
            if (!tail.empty()) {
                if (!out_clean_content.empty() && out_clean_content.back() != '\n') out_clean_content += "\n";
                out_clean_content += tail;
            }
        }
        while (!out_clean_content.empty() && (out_clean_content.back() == '\n' || out_clean_content.back() == '\r' || out_clean_content.back() == ' ')) {
            out_clean_content.pop_back();
        }
        return true;
    }

    if (!allow_fallback_formats || !param_types || param_types->empty()) return false;

    // -------------------------------------------------------------------------
    // Path 2: Drifted `<|调用|>` / `<｜调用｜>` / `< | 调用 | >` + JSON object
    //         (e.g. `< | 调用 | >{"arguments":{...},"name":"pwsh"} < | DSML | ...`)
    // -------------------------------------------------------------------------
    {
        static const char* const kCallMarkers[] = {"<|调用|>", "<｜调用｜>", "< | 调用 | >"};
        size_t first_hit = std::string::npos;
        size_t pos = 0;
        while (pos < content_in.size()) {
            size_t hit = std::string::npos;
            size_t mlen = 0;
            for (const char* m : kCallMarkers) {
                size_t p = content_in.find(m, pos);
                if (p != std::string::npos && (hit == std::string::npos || p < hit)) {
                    hit = p;
                    mlen = std::strlen(m);
                }
            }
            if (hit == std::string::npos) break;
            if (first_hit == std::string::npos) first_hit = hit;
            size_t j = hit + mlen;
            while (j < content_in.size() && (content_in[j] == ' ' || content_in[j] == '\t' || content_in[j] == '\n' || content_in[j] == '\r')) ++j;
            if (j >= content_in.size() || content_in[j] != '{') {
                if (out_truncated) *out_truncated = true;
                break;
            }
            size_t j_end = j;
            skip_json_val(content_in, j_end);
            if (j_end <= j + 1 || content_in[j_end - 1] != '}') {
                if (out_truncated) *out_truncated = true;
                break;
            }
            std::string obj = content_in.substr(j, j_end - j);
            huateng::ToolCallItem tci;
            if (parse_json_tool_call_obj(obj, param_types, tc_seq.fetch_add(1), tci)) {
                out_calls.push_back(std::move(tci));
            }
            pos = j_end;
        }
        if (!out_calls.empty()) {
            out_clean_content = content_in.substr(0, first_hit);
            while (!out_clean_content.empty() && (out_clean_content.back() == '\n' || out_clean_content.back() == '\r' || out_clean_content.back() == ' ')) {
                out_clean_content.pop_back();
            }
            return true;
        }
    }

    // -------------------------------------------------------------------------
    // Path 3: Drifted `<|DSML|invoke name="...">...<|DSML|parameter name="...">...</|DSML|invoke>`
    // -------------------------------------------------------------------------
    {
        static const char* const kDsmlInvB[] = {"<|DSML|invoke", "<｜DSML｜invoke", "< | DSML | invoke"};
        static const char* const kDsmlInvE[] = {"</|DSML|invoke>", "</｜DSML｜invoke>", "</ | DSML | invoke>"};
        static const char* const kDsmlParB[] = {"<|DSML|parameter", "<｜DSML｜parameter", "< | DSML | parameter"};
        static const char* const kDsmlParE[] = {"</|DSML|parameter>", "</｜DSML｜parameter>", "</ | DSML | parameter>"};
        auto find_any = [](const std::string& s, const char* const* arr, size_t cnt, size_t from, size_t& out_len) -> size_t {
            size_t best = std::string::npos;
            out_len = 0;
            for (size_t i = 0; i < cnt; ++i) {
                size_t p = s.find(arr[i], from);
                if (p != std::string::npos && (best == std::string::npos || p < best)) {
                    best = p;
                    out_len = std::strlen(arr[i]);
                }
            }
            return best;
        };

        size_t first_hit = std::string::npos;
        size_t pos = 0;
        while (pos < content_in.size()) {
            size_t mlen = 0;
            size_t is = find_any(content_in, kDsmlInvB, 3, pos, mlen);
            if (is == std::string::npos) break;
            if (first_hit == std::string::npos) first_hit = is;
            size_t gt = content_in.find('>', is + mlen);
            if (gt == std::string::npos) { if (out_truncated) *out_truncated = true; break; }
            std::string open_tag = content_in.substr(is, gt - is + 1);
            std::string fn_name = extract_xml_attr(open_tag, "name");
            size_t elen = 0;
            size_t ie = find_any(content_in, kDsmlInvE, 3, gt + 1, elen);
            if (ie == std::string::npos) { if (out_truncated) *out_truncated = true; break; }
            std::string body = content_in.substr(gt + 1, ie - (gt + 1));

            if (is_declared_tool(param_types, fn_name)) {
                std::ostringstream args;
                args << "{";
                bool first_arg = true;
                bool par_trunc = false;
                size_t pp = 0;
                while (pp < body.size()) {
                    size_t plen = 0;
                    size_t ps = find_any(body, kDsmlParB, 3, pp, plen);
                    if (ps == std::string::npos) break;
                    size_t pgt = body.find('>', ps + plen);
                    if (pgt == std::string::npos) { par_trunc = true; break; }
                    std::string ptag = body.substr(ps, pgt - ps + 1);
                    std::string pname = extract_xml_attr(ptag, "name");
                    bool is_str_attr = (extract_xml_attr(ptag, "string") == "true");
                    size_t pelen = 0;
                    size_t pe = find_any(body, kDsmlParE, 3, pgt + 1, pelen);
                    if (pe == std::string::npos) { par_trunc = true; break; }
                    std::string pval = body.substr(pgt + 1, pe - (pgt + 1));
                    if (!pname.empty()) {
                        if (!first_arg) args << ",";
                        first_arg = false;
                        args << "\"" << json_escape(pname) << "\":";
                        write_typed_arg_json(args, pval, lookup_param_type(param_types, fn_name, pname), is_str_attr);
                    }
                    pp = pe + pelen;
                }
                args << "}";
                if (par_trunc) {
                    if (out_truncated) *out_truncated = true;
                } else {
                    huateng::ToolCallItem tci;
                    tci.id = "call_ht_" + std::to_string(tc_seq.fetch_add(1));
                    tci.name = std::move(fn_name);
                    tci.arguments_json = args.str();
                    out_calls.push_back(std::move(tci));
                }
            }
            pos = ie + elen;
        }
        if (!out_calls.empty()) {
            size_t cut = first_hit;
            // Also strip optional outer `<|DSML|function_calls>` wrapper if immediately preceding
            static const char* const kDsmlWrap[] = {"<|DSML|function_calls>", "<｜DSML｜function_calls>", "< | DSML | function_calls>"};
            for (const char* w : kDsmlWrap) {
                size_t wp = content_in.rfind(w, first_hit);
                if (wp != std::string::npos && wp < cut) cut = wp;
            }
            out_clean_content = content_in.substr(0, cut);
            while (!out_clean_content.empty() && (out_clean_content.back() == '\n' || out_clean_content.back() == '\r' || out_clean_content.back() == ' ')) {
                out_clean_content.pop_back();
            }
            return true;
        }
    }

    return false;
}

std::string serialize_tool_calls_json(const std::vector<huateng::ToolCallItem>& calls, bool with_index) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "{";
        if (with_index) oss << "\"index\":" << i << ",";
        oss << "\"id\":\"" << json_escape(calls[i].id)
            << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_escape(calls[i].name)
            << "\",\"arguments\":\"" << json_escape(calls[i].arguments_json) << "\"}}";
    }
    oss << "]";
    return oss.str();
}

// Split optional <think:opensource>...</think:opensource> (or </think:opensource>) into (reasoning, content).
// Always strips any spontaneous <think:opensource>...</think:opensource> block even when enable_thinking=false
// so internal special tags NEVER leak to production clients.
void split_hy41_thinking(const std::string& raw, bool enable_thinking,
                         std::string& out_reasoning, std::string& out_content) {
    out_reasoning.clear();
    out_content = raw;
    static const std::string kThinkB = "<think:opensource>";
    static const std::string kThinkE = "</think:opensource>";
    const bool has_think_tag = (raw.find(kThinkB) != std::string::npos || raw.find(kThinkE) != std::string::npos);
    if (!enable_thinking && !has_think_tag) return;
    std::string s = raw;
    if (s.rfind(kThinkB, 0) == 0) s = s.substr(kThinkB.size());
    size_t end_pos = s.find(kThinkE);
    if (end_pos != std::string::npos) {
        out_reasoning = s.substr(0, end_pos);
        out_content = s.substr(end_pos + kThinkE.size());
        // Trim leading newlines between </think:opensource> and final answer
        size_t first_non_nl = out_content.find_first_not_of("\r\n");
        if (first_non_nl != std::string::npos) out_content = out_content.substr(first_non_nl);
    } else if (enable_thinking) {
        // Still thinking when max_tokens was hit
        out_reasoning = s;
        out_content.clear();
    } else {
        // Strip stray unclosed opening/closing think tags in no_think mode
        out_content = s;
    }
    if (!enable_thinking) {
        auto erase_all = [&](std::string& dst, const std::string& tok) {
            size_t p = 0;
            while ((p = dst.find(tok, p)) != std::string::npos) dst.erase(p, tok.size());
        };
        erase_all(out_content, kThinkB);
        erase_all(out_content, kThinkE);
    }
}


// Zero-dependency C++20 Base64 + PPM(P6) RGB image loader & bilinear resizer to multiple of 32
std::vector<uint8_t> decode_base64(const std::string& in) {
    static const int8_t T[128] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c >= 128 || T[c] < 0) continue;
        val = (val << 6) + T[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<uint8_t>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

bool parse_ppm_bytes(const uint8_t* data, size_t len, std::vector<float>& out_rgb, int32_t& out_h, int32_t& out_w) {
    if (len < 12 || data[0] != 'P' || data[1] != '6') return false;
    size_t i = 2;
    auto skip_ws_c = [&]() {
        while (i < len) {
            if (data[i] == '#') { while (i < len && data[i] != '\n') ++i; }
            else if (data[i] == ' ' || data[i] == '\t' || data[i] == '\r' || data[i] == '\n') ++i;
            else break;
        }
    };
    auto read_int = [&]() -> int32_t {
        skip_ws_c();
        int32_t v = 0;
        while (i < len && data[i] >= '0' && data[i] <= '9') v = v * 10 + (data[i++] - '0');
        return v;
    };
    int32_t w = read_int(), h = read_int(), maxv = read_int();
    if (i < len && (data[i] == ' ' || data[i] == '\t' || data[i] == '\r' || data[i] == '\n')) ++i;
    if (w <= 0 || h <= 0 || maxv <= 0 || i + static_cast<size_t>(w) * h * 3 > len) return false;

    // Resize to nearest multiple of 32 (clamped 64..2048 matching official HYV4VLImageProcessor) & normalize to [-1, +1]
    out_w = std::max(64, std::min(2048, ((w + 16) / 32) * 32));
    out_h = std::max(64, std::min(2048, ((h + 16) / 32) * 32));
    out_rgb.resize(static_cast<size_t>(out_h) * out_w * 3);
    const uint8_t* px = data + i;
    const float inv_m = 2.0f / static_cast<float>(maxv);
    for (int32_t y = 0; y < out_h; ++y) {
        int32_t sy = std::min(h - 1, (y * h) / out_h);
        for (int32_t x = 0; x < out_w; ++x) {
            int32_t sx = std::min(w - 1, (x * w) / out_w);
            const uint8_t* sp = px + (static_cast<size_t>(sy) * w + sx) * 3;
            float* dp = out_rgb.data() + (static_cast<size_t>(y) * out_w + x) * 3;
            dp[0] = sp[0] * inv_m - 1.0f;
            dp[1] = sp[1] * inv_m - 1.0f;
            dp[2] = sp[2] * inv_m - 1.0f;
        }
    }
    return true;
}

// Safe sandboxed PNG/JPEG/WebP/BMP/GIF -> P6 PPM converter via fork+pipe+execvp (no shell, no temp files).
bool transcode_image_to_ppm_via_pil(const uint8_t* raw, size_t len, std::vector<uint8_t>& out_ppm) {
    if (!raw || len < 8 || len > 12ULL * 1024 * 1024) return false;
    int in_pipe[2], out_pipe[2];
    if (pipe(in_pipe) != 0) return false;
    if (pipe(out_pipe) != 0) { close(in_pipe[0]); close(in_pipe[1]); return false; }

    pid_t pid = fork();
    if (pid < 0) {
        close(in_pipe[0]); close(in_pipe[1]); close(out_pipe[0]); close(out_pipe[1]);
        return false;
    }
    if (pid == 0) {
        dup2(in_pipe[0], STDIN_FILENO);
        dup2(out_pipe[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { dup2(devnull, STDERR_FILENO); close(devnull); }
        close(in_pipe[0]); close(in_pipe[1]); close(out_pipe[0]); close(out_pipe[1]);
        const char* py_code =
            "import io,math,sys\n"
            "from PIL import Image,ImageOps\n"
            "Image.MAX_IMAGE_PIXELS=25000000\n"
            "img=Image.open(io.BytesIO(sys.stdin.buffer.read()))\n"
            "img=ImageOps.exif_transpose(img)\n"
            "if img.mode in ('I;16','I;16B','I;16L','I;16N','I','F'):\n"
            "  img=img.convert('I')\n"
            "  lo,hi=img.getextrema()\n"
            "  scale=255.0/max(float(hi),255.0) if hi>255 else 1.0\n"
            "  img=img.point(lambda p: p*scale,'L').convert('RGB')\n"
            "elif img.mode in ('RGBA','LA') or (img.mode=='P' and 'transparency' in img.info):\n"
            "  bg=Image.new('RGB',img.size,(255,255,255))\n"
            "  rgba=img.convert('RGBA')\n"
            "  bg.paste(rgba,mask=rgba.split()[-1])\n"
            "  img=bg\n"
            "else:\n"
            "  img=img.convert('RGB')\n"
            "w,h=img.size\n"
            "max_px,min_px=1024*1024,64*64\n"
            "if w*h>max_px:\n"
            "  sc=math.sqrt(max_px/(w*h)); w,h=w*sc,h*sc\n"
            "elif w*h<min_px:\n"
            "  sc=math.sqrt(min_px/(w*h)); w,h=w*sc,h*sc\n"
            "nw=max(64,min(2048,int(round(w/32.0))*32))\n"
            "nh=max(64,min(2048,int(round(h/32.0))*32))\n"
            "if (nw,nh)!=img.size: img=img.resize((nw,nh),Image.Resampling.LANCZOS)\n"
            "buf=io.BytesIO(); img.save(buf,format='PPM'); sys.stdout.buffer.write(buf.getvalue())\n";
        char* const argv[] = {
            const_cast<char*>("python3"),
            const_cast<char*>("-c"),
            const_cast<char*>(py_code),
            nullptr
        };
        execvp("python3", argv);
        _exit(127);
    }

    close(in_pipe[0]);
    close(out_pipe[1]);
    // Write raw bytes in a dedicated feeder thread to avoid pipe deadlock on large images.
    std::thread writer([fd = in_pipe[1], raw, len]() {
        size_t off = 0;
        while (off < len) {
            ssize_t w = write(fd, raw + off, len - off);
            if (w <= 0) break;
            off += static_cast<size_t>(w);
        }
        close(fd);
    });
    out_ppm.clear();
    uint8_t rbuf[16384];
    while (true) {
        ssize_t r = read(out_pipe[0], rbuf, sizeof(rbuf));
        if (r <= 0) break;
        if (out_ppm.size() + static_cast<size_t>(r) > 8ULL * 1024 * 1024) break;
        out_ppm.insert(out_ppm.end(), rbuf, rbuf + r);
    }
    close(out_pipe[0]);
    writer.join();
    int wstatus = 0;
    waitpid(pid, &wstatus, 0);
    return (WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0 && out_ppm.size() >= 12);
}

bool decode_any_image_bytes(const uint8_t* raw, size_t len, std::vector<float>& out_rgb, int32_t& out_h, int32_t& out_w) {
    if (!raw || len < 8) return false;
    if (raw[0] == 'P' && raw[1] == '6') {
        return parse_ppm_bytes(raw, len, out_rgb, out_h, out_w);
    }
    std::vector<uint8_t> ppm;
    if (!transcode_image_to_ppm_via_pil(raw, len, ppm)) return false;
    return parse_ppm_bytes(ppm.data(), ppm.size(), out_rgb, out_h, out_w);
}

bool load_image_from_url_or_path(const std::string& url, std::vector<float>& out_rgb, int32_t& out_h, int32_t& out_w) {
    if (url.empty()) return false;
    if (url.rfind("data:", 0) == 0) {
        size_t comma = url.find(',');
        if (comma == std::string::npos) return false;
        auto raw = decode_base64(url.substr(comma + 1));
        return decode_any_image_bytes(raw.data(), raw.size(), out_rgb, out_h, out_w);
    }
    if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0) {
        return false; // Local server does not fetch arbitrary remote URLs (SSRF-safe)
    }
    std::string path = (url.rfind("file://", 0) == 0) ? url.substr(7) : url;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return decode_any_image_bytes(raw.data(), raw.size(), out_rgb, out_h, out_w);
}


std::string strip_hy41_tool_blocks(const std::string& content_in, bool include_generic_xml) {
    // Zero-leak tool-call & drifted-markup suppressor (cleans native, stray arg, generic XML, and DSML/调用 tails).
    std::string out = content_in;
    auto erase_pair = [&](const std::string& open_t, const std::string& close_t) {
        while (true) {
            size_t b = out.find(open_t);
            if (b == std::string::npos) break;
            size_t e = out.find(close_t, b + open_t.size());
            if (e == std::string::npos) {
                out.erase(b);
                break;
            }
            out.erase(b, (e + close_t.size()) - b);
        }
    };
    auto erase_literal = [&](const char* tok) {
        const size_t tlen = std::strlen(tok);
        size_t p = 0;
        while ((p = out.find(tok, p)) != std::string::npos) out.erase(p, tlen);
    };
    erase_pair("<tool_calls:opensource>", "</tool_calls:opensource>");
    erase_pair("<tool_call:opensource>", "</tool_call:opensource>");
    erase_pair("<arg_key:opensource>", "</arg_key:opensource>");
    erase_pair("<arg_value:opensource>", "</arg_value:opensource>");
    if (include_generic_xml) {
        erase_pair("<tool_calls>", "</tool_calls>");
        erase_pair("<tool_call>", "</tool_call>");
        erase_pair("<function_calls>", "</function_calls>");
        static const char* const kGenClosers[] = {
            "</tool_calls>", "</tool_call>", "</function_calls>",
        };
        for (const char* sc : kGenClosers) erase_literal(sc);
    }
    static const char* const kStrayClosers[] = {
        "</tool_calls:opensource>", "</tool_call:opensource>",
        "</arg_key:opensource>", "</arg_value:opensource>",
    };
    for (const char* sc : kStrayClosers) erase_literal(sc);
    // Truncate any drifted DSML, mixed-width spacing, generic `<functions.`, or <|调用|> tail markup
    static const char* const kDriftTails[] = {
        "<|DSML|", "<｜DSML｜", "< | DSML |", "< ｜DSML｜",
        "</|DSML|", "</｜DSML｜", "</ | DSML |", "</ ｜DSML｜",
        "<dsml:", "</dsml:",
        "<|调用|>", "<｜调用｜>", "< | 调用 | >",
    };
    size_t cut = std::string::npos;
    for (const char* dt : kDriftTails) {
        size_t p = out.find(dt);
        if (p != std::string::npos && (cut == std::string::npos || p < cut)) cut = p;
    }
    if (include_generic_xml) {
        size_t p = out.find("<functions.");
        if (p != std::string::npos && (cut == std::string::npos || p < cut)) cut = p;
    }
    if (cut != std::string::npos) out.erase(cut);
    while (!out.empty() && (out.front() == '\n' || out.front() == '\r' || out.front() == ' ')) out.erase(out.begin());
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
    return out;
}

void parse_anthropic_request(const std::string& body,
                             std::vector<ChatMessage>& out_msgs,
                             std::vector<std::string>& out_tool_defs,
                             std::vector<std::string>& out_img_urls) {
    out_msgs.clear();
    out_tool_defs.clear();
    out_img_urls.clear();

    // 1. Optional top-level "system": string OR array of {"type":"text","text":"..."}
    {
        size_t ss = 0, se = 0;
        if (find_top_level_json_val(body, "system", ss, se) && ss < se) {
            std::string sys_txt;
            if (body[ss] == '"') {
                size_t p = ss;
                sys_txt = parse_json_str_at(body, p);
            } else if (body[ss] == '[') {
                size_t p = ss + 1;
                while (p < se) {
                    while (p < se && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r' || body[p] == ',')) ++p;
                    if (p >= se || body[p] == ']') break;
                    size_t bs = p;
                    skip_json_val(body, p);
                    std::string blk = body.substr(bs, std::min(p, se) - bs);
                    std::string t = top_json_str(blk, "text", "");
                    if (!t.empty()) {
                        if (!sys_txt.empty()) sys_txt += "\n";
                        sys_txt += t;
                    }
                }
            }
            if (!sys_txt.empty()) out_msgs.push_back({"system", sys_txt, "", "", {}});
        }
    }

    // 2. Optional top-level "tools": [{"name":"...","description":"...","input_schema":{...}}]
    //    Map Anthropic `input_schema` -> OpenAI/Hy4.1 `parameters`!
    {
        size_t ts = 0, te = 0;
        if (find_top_level_json_val(body, "tools", ts, te) && ts < te && body[ts] == '[') {
            size_t p = ts + 1;
            while (p < te) {
                while (p < te && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r' || body[p] == ',')) ++p;
                if (p >= te || body[p] == ']') break;
                size_t bs = p;
                skip_json_val(body, p);
                std::string tobj = body.substr(bs, std::min(p, te) - bs);
                std::string tname = top_json_str(tobj, "name", "");
                std::string tdesc = top_json_str(tobj, "description", "");
                std::string params = "{}";
                size_t is = 0, ie = 0;
                if (find_top_level_json_val(tobj, "input_schema", is, ie) && is < ie) {
                    params = tobj.substr(is, ie - is);
                } else if (find_top_level_json_val(tobj, "parameters", is, ie) && is < ie) {
                    params = tobj.substr(is, ie - is);
                }
                if (!tname.empty()) {
                    out_tool_defs.push_back("{\"name\":\"" + json_escape(tname) +
                                            "\",\"description\":\"" + json_escape(tdesc) +
                                            "\",\"parameters\":" + params + "}");
                }
            }
        }
    }

    // 3. "messages": [{"role":"user"|"assistant", "content": "..." | [blocks...]}]
    size_t ms = 0, me = 0;
    if (!find_top_level_json_val(body, "messages", ms, me) || ms >= me || body[ms] != '[') return;
    size_t p = ms + 1;
    while (p < me) {
        while (p < me && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r' || body[p] == ',')) ++p;
        if (p >= me || body[p] == ']') break;
        size_t os = p;
        skip_json_val(body, p);
        std::string mobj = body.substr(os, std::min(p, me) - os);
        std::string role = top_json_str(mobj, "role", "user");
        size_t cs = 0, ce = 0;
        if (!find_top_level_json_val(mobj, "content", cs, ce) || cs >= ce) continue;

        if (mobj[cs] == '"') {
            size_t q = cs;
            out_msgs.push_back({role, parse_json_str_at(mobj, q), "", "", {}});
            continue;
        }
        if (mobj[cs] != '[') continue;

        ChatMessage cm;
        cm.role = role;
        std::vector<ChatMessage> extra_tool_results;
        size_t bp = cs + 1;
        while (bp < ce) {
            while (bp < ce && (mobj[bp] == ' ' || mobj[bp] == '\t' || mobj[bp] == '\n' || mobj[bp] == '\r' || mobj[bp] == ',')) ++bp;
            if (bp >= ce || mobj[bp] == ']') break;
            size_t bs = bp;
            skip_json_val(mobj, bp);
            std::string blk = mobj.substr(bs, std::min(bp, ce) - bs);
            std::string btype = top_json_str(blk, "type", "");
            if (btype == "text") {
                std::string t = top_json_str(blk, "text", "");
                if (!t.empty()) {
                    if (!cm.content.empty()) cm.content += "\n";
                    cm.content += t;
                }
            } else if (btype == "thinking") {
                std::string th = top_json_str(blk, "thinking", "");
                if (!th.empty()) {
                    if (!cm.reasoning.empty()) cm.reasoning += "\n";
                    cm.reasoning += th;
                }
            } else if (btype == "image") {
                size_t srcs = 0, srce = 0;
                if (find_top_level_json_val(blk, "source", srcs, srce) && srcs < srce && blk[srcs] == '{') {
                    std::string sobj = blk.substr(srcs, srce - srcs);
                    std::string mtype = top_json_str(sobj, "media_type", "image/png");
                    std::string b64 = top_json_str(sobj, "data", "");
                    if (!b64.empty()) {
                        static const std::string kHyImgTag =
                            "<｜hy_image\xe2\x96\x81" "start:opensource｜>"
                            "<｜hy_image\xe2\x96\x81" "pad:opensource｜>"
                            "<｜hy_image\xe2\x96\x81" "end:opensource｜>";
                        out_img_urls.push_back("data:" + mtype + ";base64," + b64);
                        cm.content += kHyImgTag;
                    }
                }
            } else if (btype == "tool_use") {
                ToolCallItem tci;
                tci.id = top_json_str(blk, "id", "toolu_ht");
                tci.name = top_json_str(blk, "name", "");
                size_t ins = 0, ine = 0;
                if (find_top_level_json_val(blk, "input", ins, ine) && ins < ine) {
                    tci.arguments_json = blk.substr(ins, ine - ins);
                } else {
                    tci.arguments_json = "{}";
                }
                if (!tci.name.empty()) cm.tool_calls.push_back(std::move(tci));
            } else if (btype == "tool_result") {
                ChatMessage tr;
                tr.role = "tool";
                tr.tool_call_id = top_json_str(blk, "tool_use_id", "");
                const bool is_err = top_json_bool(blk, "is_error", false);
                size_t rcs = 0, rce = 0;
                std::string rtxt;
                if (find_top_level_json_val(blk, "content", rcs, rce) && rcs < rce) {
                    if (blk[rcs] == '"') {
                        size_t rq = rcs;
                        rtxt = parse_json_str_at(blk, rq);
                    } else if (blk[rcs] == '[') {
                        size_t rp = rcs + 1;
                        while (rp < rce) {
                            while (rp < rce && (blk[rp] == ' ' || blk[rp] == '\t' || blk[rp] == '\n' || blk[rp] == '\r' || blk[rp] == ',')) ++rp;
                            if (rp >= rce || blk[rp] == ']') break;
                            size_t rbs = rp;
                            skip_json_val(blk, rp);
                            std::string rblk = blk.substr(rbs, std::min(rp, rce) - rbs);
                            if (top_json_str(rblk, "type", "") == "text") {
                                if (!rtxt.empty()) rtxt += "\n";
                                rtxt += top_json_str(rblk, "text", "");
                            }
                        }
                    } else {
                        rtxt = blk.substr(rcs, rce - rcs);
                    }
                }
                tr.content = is_err ? ("[ERROR] " + rtxt) : rtxt;
                extra_tool_results.push_back(std::move(tr));
            }
        }
        if (!cm.content.empty() || !cm.reasoning.empty() || !cm.tool_calls.empty()) {
            out_msgs.push_back(std::move(cm));
        }
        for (auto& tr : extra_tool_results) out_msgs.push_back(std::move(tr));
    }
}

} // namespace protocol
} // namespace huateng
