#include "huateng/openai_protocol.hpp"
#include "huateng/json_fsm.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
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

// Zero-allocation string skipper (avoids heap allocation & unescaping when scanning past strings!)
static inline void skip_json_str_fast(const std::string& s, size_t& pos, size_t lim) {
    if (pos >= lim || s[pos] != '"') return;
    ++pos;
    while (pos < lim && s[pos] != '"') {
        if (s[pos] == '\\' && pos + 1 < lim) ++pos;
        ++pos;
    }
    if (pos < lim && s[pos] == '"') ++pos;
}

// Skip any JSON value cleanly (string, object, array, number, bool, null) with zero allocations!
void skip_json_val(const std::string& s, size_t& pos) {
    const size_t n = s.size();
    while (pos < n && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
    if (pos >= n) return;
    if (s[pos] == '"') { skip_json_str_fast(s, pos, n); return; }
    if (s[pos] == '{' || s[pos] == '[') {
        char open = s[pos], close = (open == '{') ? '}' : ']';
        int depth = 0;
        while (pos < n) {
            if (s[pos] == '"') { skip_json_str_fast(s, pos, n); continue; }
            if (s[pos] == open) ++depth;
            else if (s[pos] == close) { --depth; ++pos; if (depth <= 0) break; continue; }
            ++pos;
        }
        return;
    }
    while (pos < n && s[pos] != ',' && s[pos] != '}' && s[pos] != ']') ++pos;
}

bool TopLevelJsonIndex::parse(const std::string& json_body, size_t obj_start, size_t obj_end) {
    body = &json_body;
    slices.clear();
    const size_t n = std::min(json_body.size(), obj_end);
    size_t i = obj_start;
    auto skip_ws = [&]() {
        while (i < n && (json_body[i] == ' ' || json_body[i] == '\t' || json_body[i] == '\n' || json_body[i] == '\r')) ++i;
    };
    auto skip_val_bounded = [&]() {
        skip_ws();
        if (i >= n) return;
        if (json_body[i] == '"') { skip_json_str_fast(json_body, i, n); return; }
        if (json_body[i] == '{' || json_body[i] == '[') {
            char open = json_body[i], close = (open == '{') ? '}' : ']';
            int depth = 0;
            while (i < n) {
                if (json_body[i] == '"') { skip_json_str_fast(json_body, i, n); continue; }
                if (json_body[i] == open) ++depth;
                else if (json_body[i] == close) { --depth; ++i; if (depth <= 0) break; continue; }
                ++i;
            }
            return;
        }
        while (i < n && json_body[i] != ',' && json_body[i] != '}' && json_body[i] != ']') ++i;
    };
    skip_ws();
    if (i >= n || json_body[i] != '{') return false;
    ++i;
    slices.reserve(32);
    while (i < n) {
        skip_ws();
        if (i >= n || json_body[i] == '}') break;
        if (json_body[i] == ',') { ++i; continue; }
        if (json_body[i] != '"') break;
        const size_t k0 = i + 1;
        skip_json_str_fast(json_body, i, n);
        const size_t k1 = (i > k0) ? (i - 1) : k0;
        skip_ws();
        if (i < n && json_body[i] == ':') ++i;
        skip_ws();
        const size_t v0 = i;
        skip_val_bounded();
        size_t v1 = i;
        while (v1 > v0 && (json_body[v1 - 1] == ' ' || json_body[v1 - 1] == '\t' || json_body[v1 - 1] == '\n' || json_body[v1 - 1] == '\r')) --v1;
        // Preserve first occurrence semantics matching find_top_level_json_val!
        slices.emplace(json_body.substr(k0, k1 - k0), std::make_pair(v0, v1));
    }
    return true;
}

bool TopLevelJsonIndex::find(const std::string& key, size_t& out_start, size_t& out_end) const {
    auto it = slices.find(key);
    if (it == slices.end()) return false;
    out_start = it->second.first;
    out_end   = it->second.second;
    return true;
}

std::string TopLevelJsonIndex::str(const std::string& key, const std::string& def) const {
    size_t s = 0, e = 0;
    if (!body || !find(key, s, e) || s >= e || (*body)[s] != '"') return def;
    size_t p = s;
    return parse_json_str_at(*body, p);
}

int32_t TopLevelJsonIndex::i32(const std::string& key, int32_t def) const {
    size_t s = 0, e = 0;
    if (!body || !find(key, s, e) || s >= e) return def;
    char* endp = nullptr;
    long v = std::strtol(body->c_str() + s, &endp, 10);
    return (endp && endp > body->c_str() + s) ? static_cast<int32_t>(v) : def;
}

bool TopLevelJsonIndex::u64(const std::string& key, uint64_t& out) const {
    size_t s = 0, e = 0;
    if (!body || !find(key, s, e) || s >= e || (*body)[s] < '0' || (*body)[s] > '9') return false;
    char* endp = nullptr;
    unsigned long long v = std::strtoull(body->c_str() + s, &endp, 10);
    if (!endp || endp == body->c_str() + s) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

float TopLevelJsonIndex::f32(const std::string& key, float def) const {
    size_t s = 0, e = 0;
    if (!body || !find(key, s, e) || s >= e) return def;
    char* endp = nullptr;
    float v = std::strtof(body->c_str() + s, &endp);
    return (endp && endp > body->c_str() + s) ? v : def;
}

int32_t TopLevelJsonIndex::tristate_bool(const std::string& key) const {
    size_t s = 0, e = 0;
    if (!body || !find(key, s, e) || s >= e) return -1;
    if (e - s == 4 && body->compare(s, 4, "true") == 0) return 1;
    if (e - s == 5 && body->compare(s, 5, "false") == 0) return 0;
    return -1;
}

bool TopLevelJsonIndex::boolean(const std::string& key, bool def) const {
    int32_t v = tristate_bool(key);
    return (v < 0) ? def : (v != 0);
}

bool TopLevelJsonIndex::pos_int_or_null(const std::string& key, bool& out_present_non_null, int32_t& out_val) const {
    out_present_non_null = false;
    out_val = 0;
    size_t s = 0, e = 0;
    if (!body || !find(key, s, e) || s >= e) return true;
    if (e - s == 4 && body->compare(s, 4, "null") == 0) return true;
    out_present_non_null = true;
    uint64_t v = 0;
    for (size_t i = s; i < e; ++i) {
        char c = (*body)[i];
        if (c < '0' || c > '9') return false;
        if (v > (static_cast<uint64_t>(INT32_MAX) - 9ULL) / 10ULL) return false;
        v = v * 10ULL + static_cast<uint64_t>(c - '0');
    }
    if (v == 0 || v > static_cast<uint64_t>(INT32_MAX)) return false;
    out_val = static_cast<int32_t>(v);
    return true;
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
void parse_tools_array(const std::string& body, std::vector<std::string>& out_tool_defs,
                       const TopLevelJsonIndex* idx_opt) {
    out_tool_defs.clear();
    size_t ts = 0, te = 0;
    const bool ok = idx_opt ? idx_opt->find("tools", ts, te) : find_top_level_json_val(body, "tools", ts, te);
    if (!ok) return;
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
        if ((!find_top_level_json_val(td, "parameters", ps, pe) || ps >= pe || td[ps] != '{') &&
            (!find_top_level_json_val(td, "input_schema", ps, pe) || ps >= pe || td[ps] != '{')) continue;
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

enum class DriftedTagKind : uint8_t {
    NONE = 0,
    CALL_OPEN = 1,   // <|调用|>, <｜调用｜>, < | 调用 | >, < ｜ 调用 ｜ >, etc.
    DSML_OPEN = 2,   // <|DSML|..., <｜DSML｜..., < | DSML |..., <dsml:...
    DSML_CLOSE = 3,  // </|DSML|..., </｜DSML｜..., </ | DSML |..., </dsml:...
    CALL_CLOSE = 4,  // </|调用|>, </｜调用｜>, </ | 调用 | >, etc.
};

inline bool match_open_angle_at(const std::string& s, size_t i, size_t& adv) {
    if (i < s.size() && s[i] == '<') { adv = 1; return true; }
    if (i + 3 <= s.size() && s.compare(i, 3, "\xef\xbc\x9c") == 0) { // ＜ U+FF1C
        adv = 3;
        return true;
    }
    return false;
}

inline bool match_close_angle_at(const std::string& s, size_t i, size_t& adv) {
    if (i < s.size() && s[i] == '>') { adv = 1; return true; }
    if (i + 3 <= s.size() && s.compare(i, 3, "\xef\xbc\x9e") == 0) { // ＞ U+FF1E
        adv = 3;
        return true;
    }
    return false;
}

inline bool is_open_angle_partial_at_end(const std::string& s, size_t i) {
    const size_t rem = s.size() - i;
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (rem == 1 && c0 == 0xEF) return true;
    if (rem == 2 && c0 == 0xEF && static_cast<unsigned char>(s[i + 1]) == 0xBC) return true;
    return false;
}

inline bool is_close_angle_partial_at_end(const std::string& s, size_t i) {
    return is_open_angle_partial_at_end(s, i);
}

inline void skip_drifted_ws(const std::string& s, size_t& i) {
    const size_t n = s.size();
    for (int sp = 0; sp < 4 && i < n; ++sp) {
        if (s[i] == ' ' || s[i] == '\t') { ++i; continue; }
        if (i + 2 <= n && s.compare(i, 2, "\xc2\xa0") == 0) { i += 2; continue; } // NBSP U+00A0
        if (i + 3 <= n && (s.compare(i, 3, "\xe3\x80\x80") == 0 || // 　 U+3000
                           s.compare(i, 3, "\xe2\x96\x81") == 0)) { // ▁ U+2581
            i += 3;
            continue;
        }
        break;
    }
}

inline bool match_pipe_at(const std::string& s, size_t i, size_t& adv) {
    if (i < s.size() && s[i] == '|') { adv = 1; return true; }
    if (i + 2 <= s.size() && s.compare(i, 2, "\xc2\xa6") == 0) { // ¦ U+00A6
        adv = 2;
        return true;
    }
    if (i + 3 <= s.size() &&
        (s.compare(i, 3, "\xef\xbd\x9c") == 0 || // ｜ U+FF5C
         s.compare(i, 3, "\xe2\x94\x82") == 0 || // │ U+2502
         s.compare(i, 3, "\xe2\x94\x83") == 0 || // ┃ U+2503
         s.compare(i, 3, "\xe2\x88\xa3") == 0)) { // ∣ U+2223
        adv = 3;
        return true;
    }
    return false;
}

inline bool is_pipe_partial_at_end(const std::string& s, size_t i) {
    const size_t rem = s.size() - i;
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (rem == 1 && (c0 == 0xEF || c0 == 0xE2 || c0 == 0xC2)) return true;
    if (rem == 2) {
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        if ((c0 == 0xEF && c1 == 0xBD) || (c0 == 0xE2 && (c1 == 0x94 || c1 == 0x88))) return true;
    }
    return false;
}

inline bool eq_ci_ascii(const std::string& s, size_t pos, const char* lit, size_t len) {
    if (pos + len > s.size()) return false;
    for (size_t k = 0; k < len; ++k) {
        unsigned char a = static_cast<unsigned char>(s[pos + k]);
        unsigned char b = static_cast<unsigned char>(lit[k]);
        if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<unsigned char>(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

inline size_t find_next_open_angle(const std::string& s, size_t from) {
    size_t a = s.find('<', from);
    size_t b = s.find("\xef\xbc\x9c", from);
    if (a == std::string::npos) return b;
    if (b == std::string::npos) return a;
    return (a < b) ? a : b;
}

// Universal deterministic matcher for ALL spacing / halfwidth-or-fullwidth angle (`<`/`＜`, `>`/`＞`) /
// halfwidth-or-fullwidth pipe (`|`/`｜`/`│`/`∣`) variants of `<|调用|>`, `<|DSML|`, `</|DSML|`, `<dsml:`, `</dsml:`.
bool match_drifted_tag_at(const std::string& s, size_t pos, size_t& out_len, DriftedTagKind& out_kind) {
    out_len = 0;
    out_kind = DriftedTagKind::NONE;
    const size_t n = s.size();
    size_t aadv = 0;
    if (!match_open_angle_at(s, pos, aadv)) return false;
    size_t i = pos + aadv;
    bool is_close = false;
    if (i < n && s[i] == '/') { is_close = true; ++i; }

    // <dsml: / </dsml: / <DSML| / </DSML| / <DSML｜ / </DSML｜ / <DSML> / </DSML>
    if (eq_ci_ascii(s, i, "dsml", 4)) {
        size_t j = i + 4;
        if (j < n && s[j] == ':') {
            out_len = (j + 1) - pos;
            out_kind = is_close ? DriftedTagKind::DSML_CLOSE : DriftedTagKind::DSML_OPEN;
            return true;
        }
        skip_drifted_ws(s, j);
        size_t padv2 = 0, cadv = 0;
        if (match_pipe_at(s, j, padv2)) {
            out_len = (j + padv2) - pos;
            out_kind = is_close ? DriftedTagKind::DSML_CLOSE : DriftedTagKind::DSML_OPEN;
            return true;
        }
        if (match_close_angle_at(s, j, cadv)) {
            out_len = (j + cadv) - pos;
            out_kind = is_close ? DriftedTagKind::DSML_CLOSE : DriftedTagKind::DSML_OPEN;
            return true;
        }
    }

    skip_drifted_ws(s, i);
    size_t padv = 0;
    if (!match_pipe_at(s, i, padv)) return false;
    i += padv;
    skip_drifted_ws(s, i);

    // Keyword 0: DeepSeek/Kimi native tool markers `<｜tool▁calls▁begin｜>` / `<|tool_call_begin|>` / `<|tool_calls_`
    if (eq_ci_ascii(s, i, "tool\xe2\x96\x81", 7) || eq_ci_ascii(s, i, "tool_call", 9)) {
        out_len = i - pos;
        out_kind = is_close ? DriftedTagKind::DSML_CLOSE : DriftedTagKind::DSML_OPEN;
        return true;
    }

    // Keyword 1: `调用` (6 UTF-8 bytes) -> optional spaces + closing pipe + optional spaces + `>`/`＞`
    if (i + 6 <= n && s.compare(i, 6, "\xe8\xb0\x83\xe7\x94\xa8") == 0) {
        i += 6;
        skip_drifted_ws(s, i);
        size_t padv2 = 0;
        if (!match_pipe_at(s, i, padv2)) return false;
        i += padv2;
        skip_drifted_ws(s, i);
        size_t cadv = 0;
        if (!match_close_angle_at(s, i, cadv)) return false;
        i += cadv;
        out_len = i - pos;
        out_kind = is_close ? DriftedTagKind::CALL_CLOSE : DriftedTagKind::CALL_OPEN;
        return true;
    }

    // Keyword 2: `DSML` (case-insensitive) -> optional spaces + closing pipe (`|` or `｜`)
    if (eq_ci_ascii(s, i, "dsml", 4)) {
        i += 4;
        skip_drifted_ws(s, i);
        size_t padv2 = 0;
        if (!match_pipe_at(s, i, padv2)) return false;
        i += padv2;
        out_len = i - pos;
        out_kind = is_close ? DriftedTagKind::DSML_CLOSE : DriftedTagKind::DSML_OPEN;
        return true;
    }

    return false;
}

// Exact proper-prefix predicate for SSE streaming holdback: returns true iff `s[pos..end)`
// can still extend into ANY drifted `<|调用|>` / `＜｜调用｜＞` / `<|DSML|` marker (0 latency on normal prose!).
bool is_drifted_tag_prefix_at(const std::string& s, size_t pos) {
    const size_t n = s.size();
    if (pos >= n) return false;
    if (is_open_angle_partial_at_end(s, pos)) return true;
    size_t aadv = 0;
    if (!match_open_angle_at(s, pos, aadv)) return false;
    size_t i = pos + aadv;
    if (i == n) return true;
    if (s[i] == '/') { ++i; if (i == n) return true; }

    // Prefix of `dsml:` / `dsml|` / `dsml｜` / `dsml>`
    {
        const size_t rem = n - i;
        if (rem < 4 && eq_ci_ascii(s, i, "dsml", rem)) return true;
        if (rem >= 4 && eq_ci_ascii(s, i, "dsml", 4)) {
            size_t j = i + 4;
            skip_drifted_ws(s, j);
            if (j == n || is_pipe_partial_at_end(s, j) || is_close_angle_partial_at_end(s, j)) return true;
        }
    }

    skip_drifted_ws(s, i);
    if (i == n) return true;
    if (is_pipe_partial_at_end(s, i)) return true;
    size_t padv = 0;
    if (!match_pipe_at(s, i, padv)) return false;
    i += padv;
    if (i == n) return true;
    skip_drifted_ws(s, i);
    if (i == n) return true;

    const size_t rem = n - i;
    // Proper prefix of `调用` (6 UTF-8 bytes) or full `调用` awaiting closing pipe / `>`/`＞`
    {
        static const char kCallUtf8[] = "\xe8\xb0\x83\xe7\x94\xa8";
        if (rem < 6) {
            if (s.compare(i, rem, kCallUtf8, rem) == 0) return true;
        } else if (s.compare(i, 6, kCallUtf8, 6) == 0) {
            size_t j = i + 6;
            skip_drifted_ws(s, j);
            if (j == n || is_pipe_partial_at_end(s, j)) return true;
            size_t padv2 = 0;
            if (match_pipe_at(s, j, padv2)) {
                j += padv2;
                skip_drifted_ws(s, j);
                if (j == n || is_close_angle_partial_at_end(s, j)) return true;
            }
        }
    }
    // Proper prefix of `DSML` or full `DSML` awaiting closing pipe, or `tool▁` / `tool_call`
    if (rem < 4) {
        if (eq_ci_ascii(s, i, "dsml", rem) || eq_ci_ascii(s, i, "tool", rem)) return true;
    } else if (eq_ci_ascii(s, i, "dsml", 4)) {
        size_t j = i + 4;
        skip_drifted_ws(s, j);
        if (j == n || is_pipe_partial_at_end(s, j)) return true;
    } else if ((rem < 7 && eq_ci_ascii(s, i, "tool\xe2\x96\x81", rem)) ||
               (rem < 9 && eq_ci_ascii(s, i, "tool_call", rem))) {
        return true;
    }
    return false;
}

static const char* const kToolOpenMarkers[] = {
    "<tool_calls:opensource>",
    "<tool_call:opensource>",
};

static const char* const kGenericXmlToolMarkers[] = {
    "<tool_call>",
    "<tool_calls>",
    "<tool_name>",
    "<function_calls>",
    "<functions.",
    "<invoke ",
    "<invoke>",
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
        // Pseudo-tool JSON / commentary leak markers (only scanned when stripping non-tool leaks)
        static const char* const kPseudoLeakMarkers[] = {
            "[{\"recipient_name\"",
            "[{\"recipient_name\":",
            "{\"recipient_name\"",
            "assistant to=functions.",
            "to=functions.",
            "[](/*/commentary",
            "[](/commentary",
            "[](commentary",
            "\xef\xbd\x9c" "DSML" "\xef\xbd\x9c",
            "\xef\xbd\x9c" "dsml" "\xef\xbd\x9c",
            "|DSML|",
            "|dsml|",
            "</invoke>",
            "</parameter>",
            "</function_calls>",
        };
        for (const char* m : kPseudoLeakMarkers) {
            size_t pos = s.find(m);
            if (pos != std::string::npos) {
                // For JSON recipient_name objects, verify "functions." or "parameters" appears nearby (or at buffer tail)
                // so ordinary prose mentioning recipient_name is never touched.
                if ((m[0] == '[' && m[1] == '{') || m[0] == '{') {
                    const size_t tail = s.size() - pos;
                    const bool confirmed = (s.find("functions.", pos) != std::string::npos) ||
                                           (s.find("\"parameters\"", pos) != std::string::npos) ||
                                           (tail <= 64);
                    if (!confirmed) continue;
                }
                if (best == std::string::npos || pos < best) {
                    best = pos;
                    best_len = std::strlen(m);
                }
            }
        }
    }
    // Universal scan for ALL drifted `<|调用|>` / `＜｜调用｜＞` / `<|DSML|` / `</|DSML|` / `<dsml:` variants
    for (size_t pos = find_next_open_angle(s, 0); pos != std::string::npos; pos = find_next_open_angle(s, pos + 1)) {
        if (best != std::string::npos && pos >= best) break;
        size_t mlen = 0;
        DriftedTagKind kind = DriftedTagKind::NONE;
        if (match_drifted_tag_at(s, pos, mlen, kind)) {
            best = pos;
            best_len = mlen;
            break;
        }
    }
    if (out_match_len) *out_match_len = best_len;
    return best;
}

// Returns earliest tail offset in `s` that is a proper prefix of any tool-call opening marker
// (or `s.size()` if no tail prefix matches), enabling zero-leak SSE holdback with 0 latency on normal prose.
size_t tool_tag_prefix_holdback_pos(const std::string& s, bool include_generic_xml) {
    if (s.empty()) return 0;
    constexpr size_t kMaxMarkerLen = 40;
    const size_t scan_from = (s.size() > kMaxMarkerLen) ? (s.size() - kMaxMarkerLen) : 0;
    for (size_t i = scan_from; i < s.size(); ++i) {
        const unsigned char uc = static_cast<unsigned char>(s[i]);
        if (include_generic_xml && (uc == '[' || uc == '{' || uc == 't' || uc == 'a' || uc == '|' || uc == 0xEF)) {
            const size_t rem = s.size() - i;
            static const char* const kPseudoPrefixes[] = {
                "[{\"recipient_name\"",
                "{\"recipient_name\"",
                "assistant to=functions.",
                "to=functions.",
                "[](/*/commentary",
                "[](/commentary",
                "[](commentary",
                "\xef\xbd\x9c" "DSML" "\xef\xbd\x9c",
                "\xef\xbd\x9c" "dsml" "\xef\xbd\x9c",
                "|DSML|",
                "|dsml|",
            };
            for (const char* m : kPseudoPrefixes) {
                const size_t mlen = std::strlen(m);
                if (rem < mlen && s.compare(i, rem, m, rem) == 0) {
                    return i;
                }
            }
        }
        if (uc != '<' && uc != 0xEF) continue;
        if (uc == '<') {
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
        if (is_drifted_tag_prefix_at(s, i)) {
            return i;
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
                         bool* out_has_injected_img_tok,
                         const TopLevelJsonIndex* idx_opt) {
    out_msgs.clear();
    out_img_urls.clear();
    if (out_has_injected_img_tok) *out_has_injected_img_tok = false;
    size_t ms = 0, me = 0;
    const bool found_msgs = idx_opt ? idx_opt->find("messages", ms, me)
                                    : find_top_level_json_val(body, "messages", ms, me);
    if (!found_msgs || ms >= me || body[ms] != '[') return;
    size_t p = ms + 1;
    auto skip_ws = [&]() {
        while (p < me && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r' || body[p] == ',')) ++p;
    };
    static const std::string kHyImgTag =
        "<｜hy_image\xe2\x96\x81" "start:opensource｜>"
        "<｜hy_image\xe2\x96\x81" "pad:opensource｜>"
        "<｜hy_image\xe2\x96\x81" "end:opensource｜>";
    TopLevelJsonIndex msg_idx;
    while (p < me) {
        skip_ws();
        if (p >= me || body[p] == ']') break;
        if (body[p] != '{') { skip_json_val(body, p); continue; }
        const size_t obj_start = p;
        skip_json_val(body, p);
        const size_t obj_end = p;
        // Single-pass zero-copy index directly on `body[obj_start..obj_end)` (0 message copy + 1 scan vs 6!)
        msg_idx.parse(body, obj_start, obj_end);

        huateng::ChatMessage cm;
        cm.role = msg_idx.str("role", "user");
        cm.reasoning = msg_idx.str("reasoning_content", "");
        if (cm.reasoning.empty()) cm.reasoning = msg_idx.str("reasoning", "");
        if (out_has_injected_img_tok && contains_hy41_image_special_token(cm.reasoning)) {
            *out_has_injected_img_tok = true;
        }
        cm.tool_call_id = msg_idx.str("tool_call_id", "");

        size_t cs = 0, ce = 0;
        if (msg_idx.find("content", cs, ce) && cs < ce) {
            if (body[cs] == '"') {
                size_t cq = cs;
                cm.content = parse_json_str_at(body, cq);
                if (out_has_injected_img_tok && contains_hy41_image_special_token(cm.content)) {
                    *out_has_injected_img_tok = true;
                }
            } else if (body[cs] == '{') {
                // Handle JSON-object tool content (non-string) gracefully without dropping it!
                cm.content = body.substr(cs, ce - cs);
            } else if (body[cs] == '[') {
                size_t ap = cs + 1;
                while (ap < ce) {
                    while (ap < ce && (body[ap] == ' ' || body[ap] == '\t' || body[ap] == '\n' || body[ap] == '\r' || body[ap] == ',')) ++ap;
                    if (ap >= ce || body[ap] == ']') break;
                    size_t is0 = ap;
                    skip_json_val(body, ap);
                    std::string item = body.substr(is0, ap - is0);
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
        if (msg_idx.find("tool_calls", tcs, tce) && tcs < tce && body[tcs] == '[') {
            size_t tp = tcs + 1;
            TopLevelJsonIndex tc_idx, fn_idx;
            while (tp < tce) {
                while (tp < tce && (body[tp] == ' ' || body[tp] == '\t' || body[tp] == '\n' || body[tp] == '\r' || body[tp] == ',')) ++tp;
                if (tp >= tce || body[tp] == ']') break;
                const size_t ts0 = tp;
                skip_json_val(body, tp);
                tc_idx.parse(body, ts0, tp);
                huateng::ToolCallItem tci;
                tci.id = tc_idx.str("id", "");
                size_t fs = 0, fe = 0;
                if (tc_idx.find("function", fs, fe) && fs < fe && body[fs] == '{') {
                    fn_idx.parse(body, fs, fe);
                    tci.name = fn_idx.str("name", "");
                    size_t as = 0, ae = 0;
                    if (fn_idx.find("arguments", as, ae) && as < ae) {
                        if (body[as] == '"') {
                            size_t aq = as;
                            tci.arguments_json = parse_json_str_at(body, aq);
                        } else {
                            tci.arguments_json = body.substr(as, ae - as);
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
void parse_stop_sequences(const std::string& body, std::vector<std::string>& out_stops,
                          const TopLevelJsonIndex* idx_opt) {
    out_stops.clear();
    size_t s = 0, e = 0;
    const bool ok = idx_opt ? idx_opt->find("stop", s, e) : find_top_level_json_val(body, "stop", s, e);
    if (!ok || s >= e) return;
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

std::string make_openai_error_json(const std::string& msg,
                                   const std::string& type,
                                   const std::string& code) {
    std::string code_json = code.empty() ? "null" : ("\"" + json_escape(code) + "\"");
    return "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"" +
           json_escape(type) + "\",\"code\":" + code_json + "}}";
}

bool validate_response_format_obj(const std::string& rf_obj,
                                  bool allow_flat_schema,
                                  std::string& out_type,
                                  std::string& out_schema_str,
                                  std::string& out_err_msg,
                                  std::string& out_err_code) {
    out_type.clear();
    out_schema_str.clear();
    out_err_msg.clear();
    out_err_code.clear();
    if (rf_obj.empty() || rf_obj.front() != '{' || !is_json_literal_value(rf_obj)) {
        out_err_msg = "response_format must be a valid JSON object";
        out_err_code = "invalid_parameter";
        return false;
    }
    out_type = top_json_str(rf_obj, "type", "");
    if (out_type.empty()) {
        out_err_msg = "response_format requires a non-empty string 'type'";
        out_err_code = "invalid_parameter";
        return false;
    }
    if (out_type == "text" || out_type == "json_object" || out_type == "vision_box_2d") {
        return true;
    }
    if (out_type == "json_schema") {
        auto validate_schema_obj = [&](const std::string& schema_val, const char* label) -> bool {
            if (!is_json_literal_value(schema_val)) {
                out_err_msg = std::string(label) + " must be a valid JSON object";
                out_err_code = "invalid_json_schema";
                return false;
            }
            size_t ts = 0, te = 0;
            if (find_top_level_json_val(schema_val, "type", ts, te) && ts < te) {
                auto is_legal_js_type = [](const std::string& t) {
                    return t == "object" || t == "array" || t == "string" ||
                           t == "integer" || t == "number" || t == "boolean" || t == "null";
                };
                if (schema_val[ts] == '"') {
                    size_t q = ts;
                    std::string t = parse_json_str_at(schema_val, q);
                    if (!is_legal_js_type(t)) {
                        out_err_msg = std::string(label) + " has unsupported JSON Schema type '" + t + "'";
                        out_err_code = "invalid_json_schema";
                        return false;
                    }
                } else if (schema_val[ts] == '[') {
                    size_t p = ts + 1;
                    bool saw_any = false;
                    while (p < te) {
                        while (p < te && (schema_val[p] == ' ' || schema_val[p] == '\t' || schema_val[p] == '\n' || schema_val[p] == '\r')) ++p;
                        if (p >= te || schema_val[p] == ']') break;
                        if (schema_val[p] != '"') {
                            out_err_msg = std::string(label) + ".type array must contain strings";
                            out_err_code = "invalid_json_schema";
                            return false;
                        }
                        std::string t = parse_json_str_at(schema_val, p);
                        if (!is_legal_js_type(t)) {
                            out_err_msg = std::string(label) + " has unsupported JSON Schema type '" + t + "'";
                            out_err_code = "invalid_json_schema";
                            return false;
                        }
                        saw_any = true;
                        while (p < te && (schema_val[p] == ' ' || schema_val[p] == '\t' || schema_val[p] == '\n' || schema_val[p] == '\r')) ++p;
                        if (p < te && schema_val[p] == ',') ++p;
                    }
                    if (!saw_any) {
                        out_err_msg = std::string(label) + ".type array must be non-empty";
                        out_err_code = "invalid_json_schema";
                        return false;
                    }
                } else {
                    out_err_msg = std::string(label) + ".type must be a string or array of strings";
                    out_err_code = "invalid_json_schema";
                    return false;
                }
            }
            return true;
        };
        size_t jss = 0, jse = 0;
        if (find_top_level_json_val(rf_obj, "json_schema", jss, jse) && jss < jse) {
            if (rf_obj[jss] != '{') {
                out_err_msg = "response_format.json_schema must be a JSON object";
                out_err_code = "invalid_json_schema";
                return false;
            }
            std::string js_obj = rf_obj.substr(jss, jse - jss);
            size_t ss = 0, se = 0;
            if (!find_top_level_json_val(js_obj, "schema", ss, se) || ss >= se || js_obj[ss] != '{') {
                out_err_msg = "response_format.json_schema requires a JSON object 'schema'";
                out_err_code = "invalid_json_schema";
                return false;
            }
            std::string schema_val = js_obj.substr(ss, se - ss);
            if (!validate_schema_obj(schema_val, "response_format.json_schema.schema")) return false;
            out_schema_str = std::move(schema_val);
            return true;
        }
        if (allow_flat_schema) {
            size_t ss = 0, se = 0;
            if (find_top_level_json_val(rf_obj, "schema", ss, se) && ss < se && rf_obj[ss] == '{') {
                std::string schema_val = rf_obj.substr(ss, se - ss);
                if (!validate_schema_obj(schema_val, "format.schema")) return false;
                out_schema_str = std::move(schema_val);
                return true;
            }
        }
        out_err_msg = "response_format type 'json_schema' requires a 'json_schema' object with a valid 'schema'";
        out_err_code = "invalid_json_schema";
        return false;
    }
    out_err_msg = "Unsupported response_format.type '" + out_type + "'";
    out_err_code = "invalid_parameter";
    return false;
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
    if (expected_type == "boolean") {
        std::string lo = v_trim;
        if (lo.size() >= 2 && ((lo.front() == '"' && lo.back() == '"') || (lo.front() == '\'' && lo.back() == '\''))) {
            lo = trim_ascii_ws(lo.substr(1, lo.size() - 2));
        }
        for (char& ch : lo) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        if (lo == "true")  { args << "true";  return; }
        if (lo == "false") { args << "false"; return; }
    }
    if (expected_type == "integer" || expected_type == "number") {
        std::string num = v_trim;
        if (num.size() >= 2 && ((num.front() == '"' && num.back() == '"') || (num.front() == '\'' && num.back() == '\''))) {
            num = trim_ascii_ws(num.substr(1, num.size() - 2));
        }
        if (!num.empty() && (num[0] == '-' || (num[0] >= '0' && num[0] <= '9')) && is_json_literal_value(num)) {
            args << num;
            return;
        }
    }
    if (is_json_literal_value(v_trim)) {
        args << v_trim;
        return;
    }
    // Safe Python-style single-quoted list recovery (e.g. `['ctrl', 'shift', 'p']`) for declared array params.
    if (expected_type == "array" && v_trim.size() >= 2 && v_trim.front() == '[' && v_trim.back() == ']' &&
        v_trim.find('"') == std::string::npos && v_trim.find('\'') != std::string::npos) {
        std::string conv = v_trim;
        for (char& ch : conv) {
            if (ch == '\'') ch = '"';
        }
        if (is_json_literal_value(conv)) {
            args << conv;
            return;
        }
    }
    args << "\"" << json_escape(raw_val) << "\"";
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

// Unescape a potentially sloppy JSON string body (preserves raw Windows backslashes like \Users, \Scripts).
std::string unescape_lenient_json_str_body(const std::string& inner) {
    std::string out;
    out.reserve(inner.size());
    const size_t n = inner.size();
    for (size_t i = 0; i < n; ++i) {
        if (inner[i] == '\\' && i + 1 < n) {
            char nx = inner[i + 1];
            const bool looks_win_path =
                (i > 0 && i + 2 < n &&
                 (std::isalnum(static_cast<unsigned char>(inner[i - 1])) || inner[i - 1] == '_' || inner[i - 1] == ':') &&
                 (std::isalnum(static_cast<unsigned char>(inner[i + 2])) || inner[i + 2] == '_'));
            if (nx == '"')      { out.push_back('"'); ++i; continue; }
            if (nx == '\\')     { out.push_back('\\'); ++i; continue; }
            if (nx == '/')      { out.push_back('/'); ++i; continue; }
            if (nx == 'n' && !looks_win_path) { out.push_back('\n'); ++i; continue; }
            if (nx == 'r' && !looks_win_path) { out.push_back('\r'); ++i; continue; }
            if (nx == 't' && !looks_win_path) { out.push_back('\t'); ++i; continue; }
            if (nx == 'b' && !looks_win_path) { out.push_back('\b'); ++i; continue; }
            if (nx == 'f' && !looks_win_path) { out.push_back('\f'); ++i; continue; }
            if (nx == 'u') {
                uint32_t cp = 0;
                if (parse_hex4(inner, i + 2, cp)) {
                    i += 5;
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 < n &&
                        inner[i + 1] == '\\' && inner[i + 2] == 'u') {
                        uint32_t lo = 0;
                        if (parse_hex4(inner, i + 3, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            i += 6;
                        }
                    }
                    append_utf8_cp(out, cp);
                    continue;
                }
            }
            // Keep unrecognized raw backslash verbatim (e.g., Windows paths `C:\Users\...`, `.venv\Scripts\...`)
            out.push_back('\\');
            continue;
        }
        out.push_back(inner[i]);
    }
    return out;
}

// Resilient declared-schema JSON repair fallback for drifted `<|调用|>{...}` tool calls whose string values
// contain unescaped PowerShell/shell quotes or raw Windows backslashes (strictly whitelisted by declared tools!).
bool repair_drifted_json_tool_call_obj(const std::string& slice,
                                       const ToolParamTypes* param_types,
                                       uint64_t seq_id,
                                       huateng::ToolCallItem& out_item) {
    if (!param_types || param_types->empty() || slice.size() < 8 || slice.front() != '{') return false;
    size_t last_brace = slice.rfind('}');
    if (last_brace == std::string::npos || last_brace < 2) return false;
    std::string raw = slice.substr(0, last_brace + 1);

    // 1. Locate exact declared `"name":"<tool>"` (matches only whitelisted declared tools!)
    std::string fn_name;
    size_t name_key_pos = std::string::npos;
    for (const auto& kv : *param_types) {
        const std::string& cand = kv.first;
        size_t p = 0;
        while ((p = raw.find("\"name\"", p)) != std::string::npos) {
            size_t q = p + 6;
            while (q < raw.size() && (raw[q] == ' ' || raw[q] == '\t' || raw[q] == '\n' || raw[q] == '\r')) ++q;
            if (q < raw.size() && raw[q] == ':') {
                ++q;
                while (q < raw.size() && (raw[q] == ' ' || raw[q] == '\t' || raw[q] == '\n' || raw[q] == '\r')) ++q;
                std::string quoted = "\"" + cand + "\"";
                if (q + quoted.size() <= raw.size() && raw.compare(q, quoted.size(), quoted) == 0) {
                    // Prefer last occurrence (outer `"name"` field after `"arguments":{...}`)
                    fn_name = cand;
                    name_key_pos = p;
                }
            }
            p += 6;
        }
    }
    if (fn_name.empty()) return false;

    // 2. Locate `"arguments"` object body `{ ... }`
    size_t arg_key = raw.find("\"arguments\"");
    if (arg_key == std::string::npos) {
        out_item.id = "call_ht_" + std::to_string(seq_id);
        out_item.name = std::move(fn_name);
        out_item.arguments_json = "{}";
        return true;
    }
    size_t ao = arg_key + 11;
    while (ao < raw.size() && (raw[ao] == ' ' || raw[ao] == '\t' || raw[ao] == '\n' || raw[ao] == '\r')) ++ao;
    if (ao >= raw.size() || raw[ao] != ':') return false;
    ++ao;
    while (ao < raw.size() && (raw[ao] == ' ' || raw[ao] == '\t' || raw[ao] == '\n' || raw[ao] == '\r')) ++ao;
    if (ao >= raw.size() || raw[ao] != '{') return false;
    size_t body_start = ao + 1;

    // Find closing `}` of `"arguments"` object (before `,"name"` if name follows, or inner `}` before outer `}`)
    size_t body_end = std::string::npos;
    if (name_key_pos > body_start) {
        size_t comma_before_name = raw.rfind(',', name_key_pos);
        if (comma_before_name != std::string::npos && comma_before_name > body_start) {
            body_end = raw.rfind('}', comma_before_name);
        }
    } else {
        size_t outer_end = raw.rfind('}');
        if (outer_end != std::string::npos && outer_end > body_start) {
            body_end = raw.rfind('}', outer_end - 1);
        }
    }
    if (body_end == std::string::npos || body_end < body_start) return false;
    std::string abody = raw.substr(body_start, body_end - body_start);

    // 3. Locate every declared parameter key anchor (`"<param>":`) inside `abody`
    const auto& pmap = param_types->at(fn_name);
    struct KeyAnchor {
        size_t key_pos;
        size_t val_start;
        std::string name;
        std::string type;
    };
    std::vector<KeyAnchor> anchors;
    for (const auto& pk : pmap) {
        const std::string pat = "\"" + pk.first + "\"";
        size_t p = 0;
        while ((p = abody.find(pat, p)) != std::string::npos) {
            size_t q = p + pat.size();
            while (q < abody.size() && (abody[q] == ' ' || abody[q] == '\t' || abody[q] == '\n' || abody[q] == '\r')) ++q;
            if (q < abody.size() && abody[q] == ':') {
                // Must sit at start of object OR immediately after `,` (skipping whitespace)
                size_t prev = p;
                while (prev > 0 && (abody[prev - 1] == ' ' || abody[prev - 1] == '\t' || abody[prev - 1] == '\n' || abody[prev - 1] == '\r')) --prev;
                if (prev == 0 || abody[prev - 1] == ',') {
                    anchors.push_back({p, q + 1, pk.first, pk.second});
                    break;
                }
            }
            p += pat.size();
        }
    }
    // Also discover undeclared/extra top-level JSON keys (e.g. partial schema omitting optional `timeoutMs`/`workdir`)
    // matching strict boundary: (<value-end>) `,` ws `"<ident>"` ws `:` ws (<json-val-start>)
    {
        const size_t an = abody.size();
        for (size_t p = 0; p + 4 < an; ++p) {
            if (abody[p] != '"') continue;
            size_t prev = p;
            while (prev > 0 && (abody[prev - 1] == ' ' || abody[prev - 1] == '\t' || abody[prev - 1] == '\n' || abody[prev - 1] == '\r')) --prev;
            if (prev > 0) {
                if (abody[prev - 1] != ',') continue;
                size_t bv = prev - 1;
                while (bv > 0 && (abody[bv - 1] == ' ' || abody[bv - 1] == '\t' || abody[bv - 1] == '\n' || abody[bv - 1] == '\r')) --bv;
                if (bv == 0) continue;
                const char vc = abody[bv - 1];
                const bool valid_val_end = (vc == '"' || vc == '}' || vc == ']' || (vc >= '0' && vc <= '9') || vc == 'e' || vc == 'l');
                if (!valid_val_end) continue;
            }
            size_t ke = p + 1;
            if (ke >= an || !(std::isalpha(static_cast<unsigned char>(abody[ke])) || abody[ke] == '_')) continue;
            while (ke < an && (std::isalnum(static_cast<unsigned char>(abody[ke])) || abody[ke] == '_' || abody[ke] == '-')) ++ke;
            const size_t klen = ke - (p + 1);
            if (klen == 0 || klen > 64 || ke >= an || abody[ke] != '"') continue;
            size_t q = ke + 1;
            while (q < an && (abody[q] == ' ' || abody[q] == '\t' || abody[q] == '\n' || abody[q] == '\r')) ++q;
            if (q >= an || abody[q] != ':') continue;
            size_t vs = q + 1;
            while (vs < an && (abody[vs] == ' ' || abody[vs] == '\t' || abody[vs] == '\n' || abody[vs] == '\r')) ++vs;
            if (vs >= an) continue;
            const char sc = abody[vs];
            const bool valid_val_start = (sc == '"' || sc == '{' || sc == '[' || sc == '-' || (sc >= '0' && sc <= '9') || sc == 't' || sc == 'f' || sc == 'n');
            if (!valid_val_start) continue;
            std::string kname = abody.substr(p + 1, klen);
            bool dup = false;
            for (const auto& a : anchors) {
                if (a.key_pos == p || a.name == kname) { dup = true; break; }
            }
            if (!dup) {
                std::string ktype;
                auto it = pmap.find(kname);
                if (it != pmap.end()) ktype = it->second;
                else if (sc == '"') ktype = "string";
                anchors.push_back({p, q + 1, std::move(kname), std::move(ktype)});
            }
        }
    }
    if (anchors.empty()) {
        if (trim_ascii_ws(abody).empty()) {
            out_item.id = "call_ht_" + std::to_string(seq_id);
            out_item.name = std::move(fn_name);
            out_item.arguments_json = "{}";
            return true;
        }
        return false;
    }
    std::sort(anchors.begin(), anchors.end(), [](const KeyAnchor& a, const KeyAnchor& b) {
        return a.key_pos < b.key_pos;
    });

    // 4. Slice each parameter value between consecutive anchors & emit strict RFC-8259 JSON
    std::ostringstream oss;
    oss << "{";
    for (size_t idx = 0; idx < anchors.size(); ++idx) {
        size_t vs = anchors[idx].val_start;
        size_t ve = (idx + 1 < anchors.size()) ? anchors[idx + 1].key_pos : abody.size();
        while (ve > vs && (abody[ve - 1] == ' ' || abody[ve - 1] == '\t' || abody[ve - 1] == '\n' || abody[ve - 1] == '\r')) --ve;
        if (idx + 1 < anchors.size() && ve > vs && abody[ve - 1] == ',') --ve;
        std::string raw_val = trim_ascii_ws(abody.substr(vs, ve - vs));

        if (idx > 0) oss << ",";
        oss << "\"" << json_escape(anchors[idx].name) << "\":";
        // Repair drifted stray closing `}` or doubled/tripled quotes appended right after a string value
        // (e.g. `"command":"...""},"description":...` or `"command":"...""","description":...`)
        if (anchors[idx].type == "string" && raw_val.size() >= 3 && raw_val.front() == '"') {
            if (raw_val.back() == '}' && raw_val[raw_val.size() - 2] == '"') {
                raw_val.pop_back();
            }
            while (raw_val.size() >= 3 && raw_val.back() == '"' && raw_val[raw_val.size() - 2] == '"') {
                size_t qcnt = 0;
                for (size_t qi = 0; qi < raw_val.size(); ++qi) {
                    if (raw_val[qi] == '"' && (qi == 0 || raw_val[qi - 1] != '\\')) ++qcnt;
                }
                if ((qcnt & 1U) || (raw_val.size() >= 4 && raw_val[raw_val.size() - 3] == '"')) {
                    raw_val.pop_back();
                } else {
                    break;
                }
            }
        }
        const bool looks_quoted = (raw_val.size() >= 2 && raw_val.front() == '"' && raw_val.back() == '"');
        if (anchors[idx].type == "string" || looks_quoted) {
            std::string inner = looks_quoted ? raw_val.substr(1, raw_val.size() - 2) : raw_val;
            std::string clean = unescape_lenient_json_str_body(inner);
            oss << "\"" << json_escape(clean) << "\"";
        } else {
            write_typed_arg_json(oss, raw_val, anchors[idx].type, false);
        }
    }
    oss << "}";
    std::string rebuilt = oss.str();
    if (!is_json_literal_value(rebuilt)) return false;

    out_item.id = "call_ht_" + std::to_string(seq_id);
    out_item.name = std::move(fn_name);
    out_item.arguments_json = std::move(rebuilt);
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
    //         (scope-aware boundary checks protect embedded literal tags inside argument strings!)
    // -------------------------------------------------------------------------
    auto skip_ws_idx = [](const std::string& s, size_t idx, size_t lim) -> size_t {
        while (idx < lim && (s[idx] == ' ' || s[idx] == '\t' || s[idx] == '\n' || s[idx] == '\r')) ++idx;
        return idx;
    };
    auto find_structural_tcall_end = [&](size_t from, size_t lim) -> size_t {
        size_t scan = from;
        while (scan < lim) {
            size_t cand = content_in.find(kTCallE, scan);
            if (cand == std::string::npos || cand >= lim) return std::string::npos;
            size_t nxt = skip_ws_idx(content_in, cand + kTCallE.size(), lim);
            if (nxt >= lim ||
                content_in.compare(nxt, kTCallB.size(), kTCallB) == 0 ||
                content_in.compare(nxt, kTCallsE.size(), kTCallsE) == 0) {
                return cand;
            }
            scan = cand + kTCallE.size();
        }
        return std::string::npos;
    };
    auto find_structural_arg_val_end = [&](const std::string& body, size_t from) -> size_t {
        const size_t blim = body.size();
        size_t scan = from;
        while (scan < blim) {
            size_t cand = body.find(kArgVE, scan);
            if (cand == std::string::npos) return std::string::npos;
            size_t nxt = skip_ws_idx(body, cand + kArgVE.size(), blim);
            if (nxt >= blim || body.compare(nxt, kArgKB.size(), kArgKB) == 0) {
                return cand;
            }
            scan = cand + kArgVE.size();
        }
        return std::string::npos;
    };

    size_t blk_start = content_in.find(kTCallsB);
    size_t search_from = 0;
    size_t blk_end = std::string::npos;
    bool has_native_block = false;
    if (blk_start != std::string::npos) {
        has_native_block = true;
        search_from = blk_start + kTCallsB.size();
        size_t ce = content_in.rfind(kTCallsE);
        if (ce != std::string::npos && ce >= search_from) {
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
            size_t ce = find_structural_tcall_end(body_s, blk_end);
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
                    const uint64_t sid = tc_seq.fetch_add(1);
                    if (parse_json_tool_call_obj(trimmed, param_types, sid, tci) ||
                        repair_drifted_json_tool_call_obj(trimmed, param_types, sid, tci)) {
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
                size_t ve = find_structural_arg_val_end(body, vs + kArgVB.size());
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
    // Path 2: Drifted `<|调用|>` / `<｜调用｜>` / `< | 调用 | >` / `< ｜ 调用 ｜ >` + JSON object
    //         (supports both strict RFC-8259 JSON and resilient declared-schema repair for unescaped shell quotes!)
    // -------------------------------------------------------------------------
    {
        size_t first_hit = std::string::npos;
        size_t pos = 0;
        while (pos < content_in.size()) {
            size_t hit = std::string::npos;
            size_t mlen = 0;
            for (size_t scan = find_next_open_angle(content_in, pos); scan != std::string::npos; scan = find_next_open_angle(content_in, scan + 1)) {
                DriftedTagKind kind = DriftedTagKind::NONE;
                size_t kl = 0;
                if (match_drifted_tag_at(content_in, scan, kl, kind) && kind == DriftedTagKind::CALL_OPEN) {
                    hit = scan;
                    mlen = kl;
                    break;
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
            bool parsed_one = false;
            if (j_end > j + 1 && content_in[j_end - 1] == '}') {
                std::string obj = content_in.substr(j, j_end - j);
                huateng::ToolCallItem tci;
                if (parse_json_tool_call_obj(obj, param_types, tc_seq.fetch_add(1), tci)) {
                    out_calls.push_back(std::move(tci));
                    parsed_one = true;
                    pos = j_end;
                }
            }
            if (!parsed_one) {
                // Resilient declared-schema repair: slice up to next drifted tag (`<|DSML|`, `<|调用|>`) or end
                size_t slice_end = content_in.size();
                for (size_t scan = find_next_open_angle(content_in, j + 1); scan != std::string::npos; scan = find_next_open_angle(content_in, scan + 1)) {
                    DriftedTagKind nk = DriftedTagKind::NONE;
                    size_t nkl = 0;
                    if (match_drifted_tag_at(content_in, scan, nkl, nk)) {
                        slice_end = scan;
                        break;
                    }
                }
                std::string cand_slice = content_in.substr(j, slice_end - j);
                huateng::ToolCallItem tci;
                if (repair_drifted_json_tool_call_obj(cand_slice, param_types, tc_seq.fetch_add(1), tci)) {
                    out_calls.push_back(std::move(tci));
                    pos = slice_end;
                } else {
                    if (out_truncated) *out_truncated = true;
                    break;
                }
            }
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
        auto find_dsml_tag = [](const std::string& s, bool want_close, const char* kw, size_t from, size_t& out_end) -> size_t {
            const size_t kw_len = std::strlen(kw);
            for (size_t scan = find_next_open_angle(s, from); scan != std::string::npos; scan = find_next_open_angle(s, scan + 1)) {
                DriftedTagKind k = DriftedTagKind::NONE;
                size_t ml = 0;
                if (!match_drifted_tag_at(s, scan, ml, k)) continue;
                if (want_close && k != DriftedTagKind::DSML_CLOSE) continue;
                if (!want_close && k != DriftedTagKind::DSML_OPEN) continue;
                size_t p = scan + ml;
                while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
                if (p + kw_len <= s.size() && s.compare(p, kw_len, kw) == 0) {
                    out_end = p + kw_len;
                    return scan;
                }
            }
            return std::string::npos;
        };

        size_t first_hit = std::string::npos;
        size_t pos = 0;
        while (pos < content_in.size()) {
            size_t tag_after = 0;
            size_t is = find_dsml_tag(content_in, false, "invoke", pos, tag_after);
            if (is == std::string::npos) break;
            if (first_hit == std::string::npos) first_hit = is;
            size_t gt = content_in.find('>', tag_after);
            if (gt == std::string::npos) { if (out_truncated) *out_truncated = true; break; }
            std::string open_tag = content_in.substr(is, gt - is + 1);
            std::string fn_name = extract_xml_attr(open_tag, "name");
            size_t close_after = 0;
            size_t ie = find_dsml_tag(content_in, true, "invoke", gt + 1, close_after);
            if (ie == std::string::npos) { if (out_truncated) *out_truncated = true; break; }
            size_t ie_gt = content_in.find('>', close_after);
            if (ie_gt == std::string::npos) { if (out_truncated) *out_truncated = true; break; }
            std::string body = content_in.substr(gt + 1, ie - (gt + 1));

            if (is_declared_tool(param_types, fn_name)) {
                std::ostringstream args;
                args << "{";
                bool first_arg = true;
                bool par_trunc = false;
                size_t pp = 0;
                while (pp < body.size()) {
                    size_t pafter = 0;
                    size_t ps = find_dsml_tag(body, false, "parameter", pp, pafter);
                    if (ps == std::string::npos) break;
                    size_t pgt = body.find('>', pafter);
                    if (pgt == std::string::npos) { par_trunc = true; break; }
                    std::string ptag = body.substr(ps, pgt - ps + 1);
                    std::string pname = extract_xml_attr(ptag, "name");
                    bool is_str_attr = (extract_xml_attr(ptag, "string") == "true");
                    size_t peafter = 0;
                    size_t pe = find_dsml_tag(body, true, "parameter", pgt + 1, peafter);
                    if (pe == std::string::npos) { par_trunc = true; break; }
                    size_t pe_gt = body.find('>', peafter);
                    if (pe_gt == std::string::npos) { par_trunc = true; break; }
                    std::string pval = body.substr(pgt + 1, pe - (pgt + 1));
                    if (!pname.empty()) {
                        if (!first_arg) args << ",";
                        first_arg = false;
                        args << "\"" << json_escape(pname) << "\":";
                        write_typed_arg_json(args, pval, lookup_param_type(param_types, fn_name, pname), is_str_attr);
                    }
                    pp = pe_gt + 1;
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
            pos = ie_gt + 1;
        }
        if (!out_calls.empty()) {
            size_t cut = first_hit;
            // Also strip optional outer `<|DSML|function_calls>` wrapper if immediately preceding
            size_t wrap_after = 0;
            size_t wp = find_dsml_tag(content_in, false, "function_calls", 0, wrap_after);
            if (wp != std::string::npos && wp < cut) cut = wp;
            out_clean_content = content_in.substr(0, cut);
            while (!out_clean_content.empty() && (out_clean_content.back() == '\n' || out_clean_content.back() == '\r' || out_clean_content.back() == ' ')) {
                out_clean_content.pop_back();
            }
            return true;
        }
    }

    // -------------------------------------------------------------------------
    // Path 4: Drifted generic `<tool_call>{...}</tool_call>` (strictly whitelisted by declared tools!)
    // -------------------------------------------------------------------------
    {
        static const std::string kGenB = "<tool_call>";
        static const std::string kGenE = "</tool_call>";
        size_t first_hit = std::string::npos;
        size_t pos = 0;
        while (pos < content_in.size()) {
            size_t gs = content_in.find(kGenB, pos);
            if (gs == std::string::npos) break;
            if (first_hit == std::string::npos) first_hit = gs;
            size_t ge = content_in.find(kGenE, gs + kGenB.size());
            if (ge == std::string::npos) { if (out_truncated) *out_truncated = true; break; }
            std::string body = trim_ascii_ws(content_in.substr(gs + kGenB.size(), ge - (gs + kGenB.size())));
            if (!body.empty() && body.front() == '{') {
                huateng::ToolCallItem tci;
                const uint64_t sid = tc_seq.fetch_add(1);
                if (parse_json_tool_call_obj(body, param_types, sid, tci) ||
                    repair_drifted_json_tool_call_obj(body, param_types, sid, tci)) {
                    out_calls.push_back(std::move(tci));
                }
            }
            pos = ge + kGenE.size();
        }
        if (!out_calls.empty()) {
            out_clean_content = content_in.substr(0, first_hit);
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
        // Reasoning (think) region is STRICTLY strip-only: unclosed thinking when max_tokens/EOS hits
        // stays in `out_reasoning` (never promoted to executable tool_calls!), and internal tool/DSML
        // tags are sanitized out below while keeping all thinking prose intact!
        out_reasoning = s;
        out_content.clear();
    } else {
        // Strip stray unclosed opening/closing think tags in no_think mode
        out_content = s;
    }
    // Sanitize internal `:opensource`, bare self-quoted XML tool tags, and drifted DSML/调用 markers
    // out of reasoning_content so template self-quotes during CoT never trigger raw-tag leakage alarms!
    if (!out_reasoning.empty()) {
        static const char* const kInternalTags[] = {
            "<tool_calls:opensource>", "</tool_calls:opensource>",
            "<tool_call:opensource>",  "</tool_call:opensource>",
            "<arg_key:opensource>",    "</arg_key:opensource>",
            "<arg_value:opensource>",  "</arg_value:opensource>",
            "<tool_response:opensource>", "</tool_response:opensource>",
            "<tool_calls>", "</tool_calls>",
            "<tool_call>",  "</tool_call>",
            "<arg_key>",    "</arg_key>",
            "<arg_value>",  "</arg_value>",
            "<function_calls>", "</function_calls>",
        };
        for (const char* tag : kInternalTags) {
            const size_t tlen = std::strlen(tag);
            size_t p = 0;
            while ((p = out_reasoning.find(tag, p)) != std::string::npos) {
                out_reasoning.erase(p, tlen);
            }
        }
        for (size_t pos = find_next_open_angle(out_reasoning, 0); pos != std::string::npos; ) {
            DriftedTagKind dk = DriftedTagKind::NONE;
            size_t dlen = 0;
            if (match_drifted_tag_at(out_reasoning, pos, dlen, dk)) {
                size_t erase_len = dlen;
                if (dk == DriftedTagKind::DSML_OPEN || dk == DriftedTagKind::DSML_CLOSE) {
                    size_t gt = out_reasoning.find('>', pos + dlen);
                    size_t fgt = out_reasoning.find("\xef\xbc\x9e", pos + dlen);
                    if (fgt != std::string::npos && (gt == std::string::npos || fgt < gt)) {
                        if (fgt - pos <= 160) erase_len = (fgt + 3) - pos;
                    } else if (gt != std::string::npos && gt - pos <= 160) {
                        erase_len = (gt + 1) - pos;
                    }
                }
                out_reasoning.erase(pos, erase_len);
                pos = find_next_open_angle(out_reasoning, pos);
            } else {
                pos = find_next_open_angle(out_reasoning, pos + 1);
            }
        }
        // Also strip pipe-only DSML markers (`｜DSML｜` / `|DSML|`) & commentary pseudo-calls from reasoning_content
        static const char* const kReasoningDsmlStray[] = {
            "\xef\xbd\x9c" "DSML" "\xef\xbd\x9c",
            "\xef\xbd\x9c" "dsml" "\xef\xbd\x9c",
            "|DSML|", "|dsml|",
            "[](/*/commentary", "[](/commentary",
        };
        for (const char* tag : kReasoningDsmlStray) {
            const size_t tlen = std::strlen(tag);
            size_t p = 0;
            while ((p = out_reasoning.find(tag, p)) != std::string::npos) {
                size_t gt = out_reasoning.find('>', p + tlen);
                size_t erase_len = (gt != std::string::npos && gt - p <= 120) ? ((gt + 1) - p) : tlen;
                out_reasoning.erase(p, erase_len);
            }
        }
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
    // Truncate any drifted DSML, fullwidth `＜｜调用｜＞`, mixed-width spacing, generic `<functions.`, or `<|调用|>` tail markup
    size_t cut = std::string::npos;
    for (size_t pos = find_next_open_angle(out, 0); pos != std::string::npos; pos = find_next_open_angle(out, pos + 1)) {
        DriftedTagKind dk = DriftedTagKind::NONE;
        size_t dlen = 0;
        if (match_drifted_tag_at(out, pos, dlen, dk)) {
            cut = pos;
            break;
        }
    }
    if (include_generic_xml) {
        size_t p = out.find("<functions.");
        if (p != std::string::npos && (cut == std::string::npos || p < cut)) cut = p;
        size_t pl = find_tool_tag_start(out, nullptr, true);
        if (pl != std::string::npos && (cut == std::string::npos || pl < cut)) cut = pl;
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
                std::string ttype = top_json_str(tobj, "type", "");
                std::string tname = top_json_str(tobj, "name", "");
                std::string tdesc = top_json_str(tobj, "description", "");
                std::string params = "{}";
                size_t is = 0, ie = 0;
                if (find_top_level_json_val(tobj, "input_schema", is, ie) && is < ie) {
                    params = tobj.substr(is, ie - is);
                } else if (find_top_level_json_val(tobj, "parameters", is, ie) && is < ie) {
                    params = tobj.substr(is, ie - is);
                } else if (!ttype.empty() && ttype != "custom" && ttype != "function") {
                    // Hosted/built-in Anthropic tool descriptor (e.g. bash_20250124, text_editor_*, web_search_*)
                    if (tname.empty()) tname = ttype;
                    if (tdesc.empty()) tdesc = "Built-in tool (" + ttype + ")";
                    if (ttype.rfind("bash_", 0) == 0) {
                        params = "{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}},\"required\":[\"command\"]}";
                    } else if (ttype.rfind("web_search_", 0) == 0) {
                        params = "{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"}},\"required\":[\"query\"]}";
                    } else {
                        params = "{\"type\":\"object\",\"properties\":{}}";
                    }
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

RequestPriority parse_priority_str(const std::string& p) {
    if (p == "critical")   return RequestPriority::CRITICAL;
    if (p == "worker")     return RequestPriority::WORKER;
    if (p == "background") return RequestPriority::BACKGROUND;
    return RequestPriority::INTERACTIVE;
}

bool parse_response_format_fsm(const std::string& body,
                               const std::string& key,
                               bool allow_flat_schema,
                               std::shared_ptr<const CompiledJsonSchema>& out_fsm,
                               std::string& out_sys_hint,
                               std::string& out_err_msg,
                               std::string& out_err_code,
                               const TopLevelJsonIndex* idx_opt) {
    out_fsm.reset();
    out_sys_hint.clear();
    out_err_msg.clear();
    out_err_code.clear();
    size_t rfs = 0, rfe = 0;
    const bool found = idx_opt ? idx_opt->find(key, rfs, rfe) : find_top_level_json_val(body, key, rfs, rfe);
    if (!found || rfs >= rfe) return true;
    std::string rf_raw = body.substr(rfs, rfe - rfs);
    if (rf_raw == "null") return true;
    std::string rf_type, schema_str;
    if (!validate_response_format_obj(rf_raw, allow_flat_schema, rf_type, schema_str, out_err_msg, out_err_code)) {
        return false;
    }
    if (rf_type == "json_object") {
        out_sys_hint = "Respond with a single valid RFC-8259 JSON object only. Do not include markdown code fences or explanatory prose.";
        out_fsm = std::make_shared<CompiledJsonSchema>();
    } else if (rf_type == "vision_box_2d") {
        out_sys_hint = "Locate target objects and respond ONLY with a valid JSON object matching "
                       "{\"boxes\":[{\"label\":\"...\",\"box_2d\":[ymin,xmin,ymax,xmax]}]} with coordinates normalized 0..1000.";
        out_fsm = std::make_shared<CompiledJsonSchema>(CompiledJsonSchema::make_vision_box_2d());
    } else if (rf_type == "json_schema") {
        out_sys_hint = "Respond ONLY with a single raw JSON data object (NOT the schema definition itself, no markdown code fences) whose fields match this JSON Schema: " + schema_str;
        out_fsm = std::make_shared<CompiledJsonSchema>(CompiledJsonSchema::parse_from_json(schema_str));
    }
    return true;
}

void resolve_thinking_params(const std::string& body,
                             int32_t max_new_tokens,
                             bool& out_enable_thinking,
                             int32_t& out_think_budget,
                             const TopLevelJsonIndex* idx_opt) {
    auto get_str = [&](const std::string& k) -> std::string {
        return idx_opt ? idx_opt->str(k, "") : top_json_str(body, k, "");
    };
    auto get_i32 = [&](const std::string& k) -> int32_t {
        return idx_opt ? idx_opt->i32(k, 0) : top_json_int(body, k, 0);
    };
    auto get_tri = [&](const std::string& k) -> int32_t {
        return idx_opt ? idx_opt->tristate_bool(k) : top_json_tristate_bool(body, k);
    };
    auto find_k = [&](const std::string& k, size_t& s, size_t& e) -> bool {
        return idx_opt ? idx_opt->find(k, s, e) : find_top_level_json_val(body, k, s, e);
    };

    std::string effort = get_str("reasoning_effort");
    int32_t effort_num = 0;
    if (effort.empty()) {
        const int32_t iv = get_i32("reasoning_effort");
        if (iv >= 1 && iv <= 100) effort_num = iv;
    } else if (std::all_of(effort.begin(), effort.end(), [](unsigned char c) { return std::isdigit(c); })) {
        const int32_t iv = std::atoi(effort.c_str());
        if (iv >= 1 && iv <= 100) effort_num = iv;
    }
    {
        size_t rs = 0, re = 0;
        if (find_k("reasoning", rs, re) && rs < re && body[rs] == '{') {
            std::string r_eff = top_json_str(body.substr(rs, re - rs), "effort", "");
            if (!r_eff.empty()) effort = std::move(r_eff);
        }
    }
    int32_t ethink = get_tri("enable_thinking");
    if (ethink < 0) {
        size_t ctks = 0, ctke = 0;
        if (find_k("chat_template_kwargs", ctks, ctke) && ctks < ctke && body[ctks] == '{') {
            std::string ctk_obj = body.substr(ctks, ctke - ctks);
            ethink = top_json_tristate_bool(ctk_obj, "enable_thinking");
            if (ethink < 0) ethink = top_json_tristate_bool(ctk_obj, "thinking");
        }
    }
    if (ethink < 0) {
        std::string tmode = get_str("thinking_mode");
        if (tmode == "on" || tmode == "enabled" || tmode == "true") ethink = 1;
        else if (tmode == "off" || tmode == "disabled" || tmode == "false") ethink = 0;
    }
    int32_t think_obj_budget = 0;
    {
        size_t ts = 0, te = 0;
        if (find_k("thinking", ts, te) && ts < te) {
            if (body[ts] == '{') {
                std::string tobj = body.substr(ts, te - ts);
                std::string ttype = top_json_str(tobj, "type", "");
                if (ttype == "enabled") ethink = 1;
                else if (ttype == "disabled") ethink = 0;
                think_obj_budget = std::max(0, top_json_int(tobj, "budget_tokens", 0));
            } else if (body.compare(ts, 4, "true") == 0) {
                ethink = 1;
            } else if (body.compare(ts, 5, "false") == 0) {
                ethink = 0;
            }
        }
    }
    bool en = (effort == "xhigh" || effort == "high" || effort == "medium" || effort == "low" ||
               effort_num > 0 || ethink == 1);
    if (effort == "no_think" || effort == "none" || effort == "off" || ethink == 0) en = false;

    int32_t budget = std::max(0, get_i32("max_thinking_tokens"));
    if (budget <= 0) budget = std::max(0, get_i32("thinking_budget"));
    if (budget <= 0) budget = think_obj_budget;
    const bool has_explicit_budget = (budget > 0);
    // Ultra-tight output caps (<= 48 tokens, e.g. high + max_tokens=30) cannot fit both CoT and a
    // final answer; forcing </think> mid-thought causes the model to resume CoT in content and hit length.
    // Disable auto-thinking unless the caller explicitly passed a thinking budget.
    if (en && !has_explicit_budget && max_new_tokens > 0 && max_new_tokens <= 48) {
        en = false;
        budget = 0;
    }
    if (budget <= 0 && en) {
        if (effort_num > 0) {
            const int32_t ref_cap = (max_new_tokens > 0) ? std::min(max_new_tokens, 16384) : 4096;
            budget = std::max(128, (ref_cap * effort_num) / 100);
        } else if (effort == "low")         budget = 512;
        else if (effort == "medium") budget = 1280;
        else if (effort == "xhigh")  budget = 8192;
    }
    // Never let effort-derived budgets bypass the SVG/vector-markup cap on 2K..6K requests
    // (explicit caller thinking_budget / max_thinking_tokens is always honored!).
    if (en && !has_explicit_budget && max_new_tokens >= 2048 && max_new_tokens <= 6144) {
        const bool is_svg = (body.find("<svg") != std::string::npos || body.find("viewBox") != std::string::npos ||
                             body.find("SVG") != std::string::npos || body.find("svg") != std::string::npos ||
                             body.find("\xE7\x9F\xA2\xE9\x87\x8F\xE5\x9B\xBE") != std::string::npos);
        if (is_svg) {
            const int32_t svg_cap = std::min<int32_t>(320, max_new_tokens / 12);
            budget = (budget > 0) ? std::min(budget, svg_cap) : svg_cap;
        }
    }
    if (budget > 0 && max_new_tokens > 1) {
        const int32_t reserve_ans = std::min<int32_t>(
            std::max<int32_t>(64, (max_new_tokens * 25) / 100),
            std::max<int32_t>(1, max_new_tokens / 2));
        budget = std::min(budget, std::max<int32_t>(1, max_new_tokens - reserve_ans));
    } else if (max_new_tokens <= 1) {
        budget = 0;
    }
    out_enable_thinking = en;
    out_think_budget = budget;
}

bool finalize_assistant_reply(const std::string& raw_reply,
                              bool enable_thinking,
                              const std::vector<std::string>& stop_sequences,
                              bool has_tools,
                              bool suppress_tool_tags,
                              const ToolParamTypes* param_types,
                              std::string& out_reasoning,
                              std::string& out_content,
                              std::vector<ToolCallItem>& out_calls,
                              bool& out_stopped,
                              bool suppressed_tool_attempt) {
    out_calls.clear();
    split_hy41_thinking(raw_reply, enable_thinking, out_reasoning, out_content);
    out_stopped = trim_at_stop_sequences(out_content, stop_sequences);
    std::string clean_content;
    bool tc_truncated = false;
    const bool has_calls = has_tools && !out_stopped &&
                           parse_hy41_tool_calls(out_content, clean_content, out_calls,
                                                 param_types, &tc_truncated, true);
    if (has_calls) {
        // Scrub any stray DSML / drifted tags that preceded a valid tool call!
        out_content = (find_tool_tag_start(clean_content, nullptr, true) != std::string::npos)
            ? strip_hy41_tool_blocks(clean_content, true)
            : std::move(clean_content);
    } else if (tc_truncated || suppress_tool_tags || suppressed_tool_attempt ||
               find_tool_tag_start(out_content, nullptr, true) != std::string::npos) {
        const std::string before_strip = out_content;
        out_content = strip_hy41_tool_blocks(out_content, true);
        const bool actually_stripped = (out_content.size() != before_strip.size());
        if (!has_tools && (actually_stripped || suppressed_tool_attempt)) {
            auto has_refusal = [](const std::string& s) {
                std::string lo;
                lo.reserve(s.size());
                for (unsigned char c : s) lo.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : static_cast<char>(c));
                return lo.find("cannot") != std::string::npos || lo.find("can't") != std::string::npos ||
                       lo.find("don't have") != std::string::npos || lo.find("no tools") != std::string::npos ||
                       lo.find("unable") != std::string::npos || lo.find("not available") != std::string::npos ||
                       s.find("\xE6\x97\xA0\xE6\xB3\x95") != std::string::npos || // 无法
                       s.find("\xE4\xB8\x8D\xE8\x83\xBD") != std::string::npos || // 不能
                       s.find("\xE6\xB2\xA1\xE6\x9C\x89") != std::string::npos;   // 没有
            };
            if (out_content.empty() || (out_content.size() < 200 && !has_refusal(out_content))) {
                out_content = "I cannot execute tool calls or run external commands in this session because no tools are available.";
            }
        }
    }
    return has_calls;
}

} // namespace protocol
} // namespace huateng
