#include "huateng/sampler.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

namespace huateng {

TokenSampler::TokenSampler(uint64_t seed) : rng_(seed) {}

int32_t TokenSampler::sample(std::vector<float>& logits,
                             const std::vector<int32_t>& history,
                             const SamplingParams& params) {
    const int32_t V = static_cast<int32_t>(logits.size());
    if (V <= 0) return 0;

    // 1. Apply repetition penalty on recent history window (last 128 tokens)
    if (params.repetition_penalty > 1.0f && !history.empty()) {
        size_t start = (history.size() > 128) ? (history.size() - 128) : 0;
        for (size_t i = start; i < history.size(); ++i) {
            int32_t id = history[i];
            if (id >= 0 && id < V) {
                if (logits[id] > 0.0f) logits[id] /= params.repetition_penalty;
                else                   logits[id] *= params.repetition_penalty;
            }
        }
    }

    // 1b. Zero-leak logit-level special-tag & drifted-protocol suppression (always blocks <|调用|>/<|DSML|>)
    {
        const int32_t* hptr = history.empty() ? nullptr : history.data();
        const size_t hsz = history.size();
        // Check raw top-1 before masking so we record suppressed tool attempts & avoid premature EOS (otok=1 empty reply!)
        int32_t raw_top = 0;
        if (params.suppress_tool_tags) {
            float raw_mv = logits[0];
            for (int32_t i = 1; i < V; ++i) {
                if (logits[i] > raw_mv) { raw_mv = logits[i]; raw_top = i; }
            }
            if (is_native_tool_token(raw_top) || is_drifted_tool_drift_token(raw_top, hptr, hsz)) {
                if (params.suppressed_tool_hit) *params.suppressed_tool_hit = true;
                if (hsz < 64 && 120025 < V) logits[120025] = -1e9f;
            }
        }
        if (!params.enable_thinking) {
            if (120029 < V) logits[120029] = -1e9f;
            if (120030 < V) logits[120030] = -1e9f;
        }
        static const int32_t kDriftTids[24] = {
            5663, 1528, 4722, 66074, 3020, 3937, 93705, 84471, 93082,
            6881, 24102, 8117, 29180, 46073, 67876, 92195,
            3989, 2001, 13113, 21106,
            50, 82, 11124, 225
        };
        for (int32_t dt : kDriftTids) {
            if (dt < V && is_drifted_tool_drift_token(dt, hptr, hsz)) logits[dt] = -1e9f;
        }
        if (params.suppress_tool_tags) {
            for (int32_t id = 120033; id <= 120043 && id < V; ++id) {
                if (id != 120039) logits[id] = -1e9f;
            }
            if (is_suppressed_special_token(47807, true, params.enable_thinking, hptr, hsz) && 47807 < V) logits[47807] = -1e9f;
            if (is_suppressed_special_token(48304, true, params.enable_thinking, hptr, hsz) && 48304 < V) logits[48304] = -1e9f;
        }
    }

    // 2. Greedy fast path
    if (params.greedy || params.temperature <= 1e-5f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int32_t i = 1; i < V; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }

    // 3. Top-K partial sort + Temperature softmax + Top-P nucleus truncation
    int32_t k = (params.top_k > 0 && params.top_k < V) ? params.top_k : std::min<int32_t>(V, 128);
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });

    float max_l = logits[idx[0]];
    float inv_t = 1.0f / params.temperature;
    std::vector<float> probs(k);
    float sum_p = 0.0f;
    for (int32_t i = 0; i < k; ++i) {
        float p = std::exp((logits[idx[i]] - max_l) * inv_t);
        probs[i] = p;
        sum_p += p;
    }
    float inv_sum = (sum_p > 1e-12f) ? (1.0f / sum_p) : 1.0f;
    for (int32_t i = 0; i < k; ++i) probs[i] *= inv_sum;

    // Nucleus (Top-P) cutoff
    int32_t cutoff = k;
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        float cum = 0.0f;
        for (int32_t i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= params.top_p) {
                cutoff = i + 1;
                break;
            }
        }
    }

    float renorm = 0.0f;
    for (int32_t i = 0; i < cutoff; ++i) renorm += probs[i];
    std::uniform_real_distribution<float> u(0.0f, renorm);
    float r = u(rng_);
    float acc = 0.0f;
    for (int32_t i = 0; i < cutoff; ++i) {
        acc += probs[i];
        if (r <= acc) return idx[i];
    }
    return idx[0];
}

namespace {

inline double ht_counter_u01_f64(uint64_t key) {
    // Exact bit-aligned SplitMix64 mixer matching GPU DFly2.1 `counter_gumbel` top-24 bits
    // so DFly2.1 drafts & Target Top-256 verifier share the EXACT SAME Gumbel field (optimal coupling)!
    uint64_t z = key;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    double u = static_cast<double>(z >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    if (u < 1e-12) u = 1e-12;
    if (u > 1.0 - 1e-12) u = 1.0 - 1e-12;
    return u;
}

} // namespace

int32_t TokenSampler::sample_top256_coupled_gumbel(
    std::pair<float, int32_t>* cands,
    int32_t count,
    const std::vector<int32_t>& history,
    const SamplingParams& params,
    int32_t abs_pos) {
    if (!cands || count <= 0) return 0;

    // 1. Optional repetition penalty over recent 128-token history window
    if (params.repetition_penalty > 1.0001f && !history.empty()) {
        const size_t h_end = history.size();
        const size_t h_beg = (h_end > 128) ? (h_end - 128) : 0;
        for (int32_t i = 0; i < count; ++i) {
            const int32_t tid = cands[i].second;
            if (tid < 0 || !std::isfinite(cands[i].first)) continue;
            for (size_t h = h_beg; h < h_end; ++h) {
                if (history[h] == tid) {
                    if (cands[i].first > 0.0f) cands[i].first /= params.repetition_penalty;
                    else                       cands[i].first *= params.repetition_penalty;
                    break;
                }
            }
        }
    }

    // 1b. Zero-leak logit-level special-tag & drifted-protocol suppression (always blocks <|调用|>/<|DSML|>)
    {
        const int32_t* hptr = history.empty() ? nullptr : history.data();
        const size_t hsz = history.size();
        // If top-1 before suppression was a native tool call while still early (<64 tok), also suppress
        // premature EOS (120025) on this step so the model doesn't stop mid-sentence after ":".
        bool raw_top_was_tool = false;
        if (params.suppress_tool_tags) {
            float mx_v = -1e30f;
            int32_t mx_id = -1;
            for (int32_t i = 0; i < count; ++i) {
                if (cands[i].second >= 0 && std::isfinite(cands[i].first) && cands[i].first > mx_v) {
                    mx_v = cands[i].first;
                    mx_id = cands[i].second;
                }
            }
            const bool is_tool_attempt = is_native_tool_token(mx_id) || is_drifted_tool_drift_token(mx_id, hptr, hsz);
            if (is_tool_attempt && params.suppressed_tool_hit) *params.suppressed_tool_hit = true;
            raw_top_was_tool = (hsz < 64 && is_tool_attempt);
        }
        for (int32_t i = 0; i < count; ++i) {
            if (is_suppressed_special_token(cands[i].second, params.suppress_tool_tags, params.enable_thinking, hptr, hsz) ||
                (raw_top_was_tool && cands[i].second == 120025)) {
                cands[i].first = -1e30f;
            }
        }
    }

    // 2. Deterministic sort: finite logits descending, tie-break by smaller token_id
    std::sort(cands, cands + count, [](const std::pair<float, int32_t>& a,
                                       const std::pair<float, int32_t>& b) {
        const bool af = (a.second >= 0 && std::isfinite(a.first));
        const bool bf = (b.second >= 0 && std::isfinite(b.first));
        if (af != bf) return af;
        if (!af) return a.second < b.second;
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    if (cands[0].second < 0 || !std::isfinite(cands[0].first)) return 0;
    if (params.greedy || params.temperature <= 0.01f || !std::isfinite(params.temperature)) {
        return cands[0].second;
    }

    // 3. Top-K truncation + FP64 stabilized softmax
    int32_t valid_n = 0;
    while (valid_n < count && cands[valid_n].second >= 0 && std::isfinite(cands[valid_n].first)) {
        ++valid_n;
    }
    if (valid_n <= 0) return 0;
    int32_t k_lim = (params.top_k > 0 && params.top_k < valid_n) ? params.top_k : valid_n;
    if (k_lim > 256) k_lim = 256;

    const double temp = std::min<double>(4.0, static_cast<double>(params.temperature));
    const double tp = std::isfinite(params.top_p)
        ? std::max(0.01, std::min(1.0, static_cast<double>(params.top_p)))
        : 1.0;
    const double max_lg = static_cast<double>(cands[0].first);

    double probs[256];
    int32_t tids[256];
    double sum_p = 0.0;
    for (int32_t i = 0; i < k_lim; ++i) {
        double p = std::exp((static_cast<double>(cands[i].first) - max_lg) / temp);
        probs[i] = p;
        tids[i] = cands[i].second;
        sum_p += p;
    }
    if (sum_p <= 0.0 || !std::isfinite(sum_p)) return tids[0];

    // 4. Nucleus (Top-P) cutoff
    int32_t keep = 0;
    double cum = 0.0;
    const double inv_sum = 1.0 / sum_p;
    for (int32_t i = 0; i < k_lim; ++i) {
        cum += probs[i] * inv_sum;
        ++keep;
        if (cum >= tp) break;
    }
    if (keep < 1) keep = 1;

    // 5. Stateless Counter-Based Coupled Gumbel-Max keyed strictly on (seed, abs_pos, tid)
    const uint64_t pos_key = params.seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(abs_pos)) * 0x9E3779B97F4A7C15ULL);
    int32_t best_tid = tids[0];
    double best_score = -1e300;
    for (int32_t i = 0; i < keep; ++i) {
        if (probs[i] <= 0.0) continue;
        const uint64_t h = pos_key ^ (static_cast<uint64_t>(static_cast<uint32_t>(tids[i])) * 0xBF58476D1CE4E5B9ULL);
        const double u = ht_counter_u01_f64(h);
        const double gumbel = -std::log(-std::log(u));
        const double score = std::log(probs[i]) + gumbel;
        if (score > best_score || (score == best_score && tids[i] < best_tid)) {
            best_score = score;
            best_tid = tids[i];
        }
    }
    return best_tid;
}

std::string TokenSampler::format_hy41_chat(const std::string& system_prompt,
                                           const std::string& user_message,
                                           bool enable_thinking) {
    std::vector<ChatMessage> msgs;
    if (!system_prompt.empty()) msgs.push_back({"system", system_prompt, "", "", {}});
    msgs.push_back({"user", user_message, "", "", {}});
    return format_hy41_messages(msgs, enable_thinking);
}

namespace {

bool parse_hex4_u32(const std::string& s, size_t pos, uint32_t& out) {
    if (pos + 4 > s.size()) return false;
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
        char ch = s[pos + k];
        v <<= 4;
        if (ch >= '0' && ch <= '9') v |= static_cast<uint32_t>(ch - '0');
        else if (ch >= 'a' && ch <= 'f') v |= static_cast<uint32_t>(10 + ch - 'a');
        else if (ch >= 'A' && ch <= 'F') v |= static_cast<uint32_t>(10 + ch - 'A');
        else return false;
    }
    out = v;
    return true;
}

void append_utf8_codepoint(std::string& out, uint32_t cp) {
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

// Full RFC-8259 JSON object parser for tool_calls[].function.arguments
// (supports \n, \r, \t, \b, \f, \/, \", \\, and \uXXXX + UTF-16 surrogate pairs without corruption!).
void parse_json_obj_kv(const std::string& s, std::vector<std::pair<std::string, std::string>>& out) {
    out.clear();
    size_t i = 0;
    const size_t n = s.size();
    auto skip_ws = [&]() {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    };
    auto read_str = [&]() -> std::string {
        std::string r;
        if (i >= n || s[i] != '"') return r;
        ++i;
        while (i < n && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < n) {
                ++i;
                if (s[i] == 'n') r.push_back('\n');
                else if (s[i] == 'r') r.push_back('\r');
                else if (s[i] == 't') r.push_back('\t');
                else if (s[i] == 'b') r.push_back('\b');
                else if (s[i] == 'f') r.push_back('\f');
                else if (s[i] == 'u') {
                    uint32_t cp = 0;
                    if (parse_hex4_u32(s, i + 1, cp)) {
                        i += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 < n &&
                            s[i + 1] == '\\' && s[i + 2] == 'u') {
                            uint32_t lo = 0;
                            if (parse_hex4_u32(s, i + 3, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                i += 6;
                            }
                        }
                        append_utf8_codepoint(r, cp);
                    }
                } else {
                    r.push_back(s[i]);
                }
            } else {
                r.push_back(s[i]);
            }
            ++i;
        }
        if (i < n && s[i] == '"') ++i;
        return r;
    };
    skip_ws();
    if (i >= n || s[i] != '{') return;
    ++i;
    while (i < n) {
        skip_ws();
        if (i >= n || s[i] == '}') break;
        if (s[i] == ',') { ++i; continue; }
        if (s[i] != '"') break;
        std::string key = read_str();
        skip_ws();
        if (i < n && s[i] == ':') ++i;
        skip_ws();
        std::string val;
        if (i < n && s[i] == '"') {
            val = read_str();
        } else {
            size_t v0 = i;
            int depth = 0;
            while (i < n) {
                if (s[i] == '"') { (void)read_str(); continue; }
                if (s[i] == '{' || s[i] == '[') ++depth;
                else if (s[i] == '}' || s[i] == ']') {
                    if (depth == 0) break;
                    --depth;
                } else if (s[i] == ',' && depth == 0) {
                    break;
                }
                ++i;
            }
            size_t v1 = i;
            while (v1 > v0 && (s[v1 - 1] == ' ' || s[v1 - 1] == '\t' || s[v1 - 1] == '\n' || s[v1 - 1] == '\r')) --v1;
            val = s.substr(v0, v1 - v0);
        }
        out.emplace_back(std::move(key), std::move(val));
    }
}

} // namespace

std::string TokenSampler::format_hy41_messages(const std::vector<ChatMessage>& messages,
                                               bool enable_thinking,
                                               const std::vector<std::string>& tool_defs_json,
                                               LoopGuardAction* out_guard) {
    if (out_guard) *out_guard = LoopGuardAction{};
    // Exact official Tencent-Hunyuan/Hy4.1-flash chat_template.jinja renderer (multi-turn + tools).
    static const std::string kStart    = "<｜hy_start:opensource｜>";
    static const std::string kMiddle   = "<｜hy_middle:opensource｜>";
    static const std::string kEnd      = "<｜hy_end:opensource｜>";
    static const std::string kRMode    = "<｜reasoning_mode:opensource｜>";
    static const std::string kThinkB   = "<think:opensource>";
    static const std::string kThinkE   = "</think:opensource>";
    static const std::string kTCallsB  = "<tool_calls:opensource>";
    static const std::string kTCallsE  = "</tool_calls:opensource>";
    static const std::string kTCallB   = "<tool_call:opensource>";
    static const std::string kTCallE   = "</tool_call:opensource>";
    static const std::string kArgKeyB  = "<arg_key:opensource>";
    static const std::string kArgKeyE  = "</arg_key:opensource>";
    static const std::string kArgValB  = "<arg_value:opensource>";
    static const std::string kArgValE  = "</arg_value:opensource>";
    static const std::string kTRespB   = "<tool_response:opensource>";
    static const std::string kTRespE   = "</tool_response:opensource>";
    const std::string effort = enable_thinking ? "high" : "no_think";

    // Build official # Tools block when tool definitions are provided.
    std::string tools_block;
    if (!tool_defs_json.empty()) {
        tools_block += "# Tools\n\nYou may call one or more functions to assist with the user query.";
        tools_block += "\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (size_t i = 0; i < tool_defs_json.size(); ++i) {
            if (i > 0) tools_block += "\n";
            tools_block += tool_defs_json[i];
        }
        tools_block += "\n</tools>\n\n";
        tools_block += "For function call returns, you should first print " + kTCallsB;
        tools_block += "\nFor each function call, you should return object like:\n";
        tools_block += kTCallB + "{function-name}"
                     + kArgKeyB + "{arg-key-1}" + kArgKeyE
                     + kArgValB + "{arg-value-1}" + kArgValE
                     + kArgKeyB + "{arg-key-2}" + kArgKeyE
                     + kArgValB + "{arg-value-2}" + kArgValE
                     + "..." + kTCallE;
        tools_block += "\nAt the end of function call returns, you should print " + kTCallsE;
    }

    // Merge leading system / developer (OpenAI 2025+ role) prompts with optional tools_block & reasoning_mode token.
    std::string sys_text;
    for (const auto& m : messages) {
        if (m.role == "system" || m.role == "developer") {
            if (!sys_text.empty()) sys_text += "\n";
            sys_text += m.content;
        }
    }
    std::string combined_sys = tools_block;
    if (!tools_block.empty() && !sys_text.empty()) combined_sys += "\n\n";
    combined_sys += sys_text;

    std::string out;
    out += kStart + "system" + kMiddle + combined_sys + kRMode + "reasoning_effort:" + effort + kEnd;

    // Official chat_template.jinja preserved_thinking + last_user_index alignment:
    //   - With tools: preserved_thinking = true (keep reasoning across all history turns)
    //   - Without tools: keep reasoning only for turns strictly after last_user_index
    const bool preserved_thinking = !tool_defs_json.empty();
    auto is_ws_only = [](const std::string& s) -> bool {
        for (char c : s) {
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') return false;
        }
        return true;
    };
    // Drop trailing completely-empty assistant turn (often left behind after a network/restart interruption)
    // so we properly open a fresh assistant header instead of emitting a bare `<｜hy_end:opensource｜>`.
    size_t eff_N = messages.size();
    while (eff_N > 0 && messages[eff_N - 1].role == "assistant" &&
           messages[eff_N - 1].tool_calls.empty() &&
           messages[eff_N - 1].reasoning.empty() &&
           is_ws_only(messages[eff_N - 1].content)) {
        --eff_N;
    }

    int last_user_idx = -1;
    for (size_t idx = 0; idx < eff_N; ++idx) {
        if (messages[idx].role == "user") last_user_idx = static_cast<int>(idx);
    }

    // Sanitize any raw drifted `<|调用|>` / `< | 调用 | >` / `<|DSML|` markup left in historical assistant
    // content (e.g. from an interrupted turn or older server version) so in-context copying cannot lock onto it.
    auto scrub_drifted_assistant_hist = [&](const std::string& txt) -> std::string {
        if (tool_defs_json.empty() || txt.find('<') == std::string::npos) return txt;
        size_t cut = std::string::npos;
        static const char* const kDriftedPats[] = {
            "<|调用", "<｜调用", "＜｜调用", "< | 调用", "< ｜ 调用",
            "<|DSML", "<｜DSML", "＜｜DSML", "< | DSML", "< ｜ DSML",
        };
        for (const char* pat : kDriftedPats) {
            size_t p = txt.find(pat);
            if (p != std::string::npos && (cut == std::string::npos || p < cut)) cut = p;
        }
        if (cut == std::string::npos) return txt;
        std::string clean = txt.substr(0, cut);
        while (!clean.empty() && (clean.back() == ' ' || clean.back() == '\t' || clean.back() == '\n' || clean.back() == '\r')) {
            clean.pop_back();
        }
        return clean;
    };

    // Deterministic per-message historical reasoning scrubber (100% KV-prefix-cache invariant!):
    // If a past turn's reasoning_content contains a severe verbatim repetition spiral (same >=40-byte
    // substring repeated >=4 times consecutively), truncate the repeated tail so old looping thoughts
    // cannot poison subsequent turns via in-context copying, while leaving normal reasoning untouched.
    auto scrub_looping_reasoning = [](const std::string& r) -> std::string {
        if (r.size() < 240) return r;
        const size_t n = r.size();
        for (size_t p = 40; p <= 256 && p * 4 <= n; ++p) {
            const size_t tail0 = n - p;
            if (r.compare(tail0 - p, p, r, tail0, p) == 0 &&
                r.compare(tail0 - 2 * p, p, r, tail0, p) == 0 &&
                r.compare(tail0 - 3 * p, p, r, tail0, p) == 0) {
                size_t keep = tail0 - 3 * p;
                while (keep >= p && r.compare(keep - p, p, r, tail0, p) == 0) keep -= p;
                return r.substr(0, keep + p);
            }
        }
        return r;
    };

    // Universal cross-turn loop & stagnation guard (period 1..8 cycles, non-consecutive exact/near-dup
    // tool stalls, consecutive timeout/error stagnation with parallel multi-tool aggregation, and
    // progress-aware tool-turn runway):
    //   - Zero KV prefix disruption: appends a concise note ONLY to the very last message.
    //   - Stage 1 (PIVOT): keeps tools enabled, opens bounded <=320-tok micro-thinking on no_think turns
    //     + diversifies sampling to shatter induction-head copy locks autonomously.
    //   - Stage 2 (BREAK): pauses tool calling for this turn so the user immediately receives a clear reply.
    bool append_cycle_break = false;
    bool hard_suppress_tools = false;
    bool is_turn_cap_reason = false;
    std::string loop_tool_name;
    int loop_dup_count = 0;
    int consec_non_poll_turns = 0;
    int consec_all_tool_turns = 0;
    int consec_timeout_turns = 0;
    int consec_error_turns = 0;
    const char* loop_reason = "";
    if (eff_N >= 6 && messages[eff_N - 1].role != "assistant") {
        auto fnv1a_str = [](const std::string& s) -> uint64_t {
            uint64_t h = 14695981039346656037ULL;
            for (unsigned char ch : s) {
                h ^= static_cast<uint64_t>(ch);
                h *= 1099511628211ULL;
            }
            return h;
        };
        // Recognize client harness injections (system reminders, time wrappers, loop warnings, synthetic
        // image filename captions) while preserving genuine human questions/statements inside brackets!
        auto is_reminder_user = [](const std::string& s) -> bool {
            if (s.find("system-reminder") != std::string::npos ||
                s.find("system_reminder") != std::string::npos ||
                s.find("[SYSTEM") != std::string::npos ||
                s.find("[Time context") != std::string::npos ||
                s.find("<loop-warning") != std::string::npos ||
                s.find("[loop warning") != std::string::npos ||
                s.find("You appear to be stuck") != std::string::npos) {
                return true;
            }
            size_t a = 0, b = s.size();
            while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
            while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
            const size_t len = b - a;
            if (len >= 12 && len <= 120 && s[a] == '[' && s[b - 1] == ']') {
                std::string inner = s.substr(a + 1, len - 2);
                std::string lo;
                lo.reserve(inner.size());
                for (unsigned char c : inner) lo.push_back(static_cast<char>(std::tolower(c)));
                const bool is_img_prefix = (lo.rfind("image:", 0) == 0 || lo.rfind("attached image", 0) == 0);
                const bool looks_human_prose = (inner.find('?') != std::string::npos ||
                                                inner.find("\xef\xbc\x9f") != std::string::npos ||
                                                lo.find("wrong") != std::string::npos ||
                                                lo.find("blank") != std::string::npos ||
                                                inner.find("\xe9\x94\x99") != std::string::npos ||
                                                inner.find("\xe4\xbd\x86") != std::string::npos);
                if (is_img_prefix && !looks_human_prose) return true;
            }
            return false;
        };
        auto is_hex_ch = [](unsigned char c) -> bool {
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        };
        auto is_dig = [](unsigned char c) -> bool { return c >= '0' && c <= '9'; };
        // Fold canonical UUIDs (8-4-4-4-12), dynamic hex/job IDs (>=8 hex chars with >=2 digits), and
        // full ISO dates (YYYY-MM-DD / YYYY/MM/DD) while preserving 2-part pagination/ranges (1-10, 1/12)!
        auto normalize_dynamic_ids = [&](const std::string& s) -> std::string {
            std::string r;
            r.reserve(s.size());
            const size_t n = s.size();
            for (size_t i = 0; i < n; ) {
                if (i + 10 <= n &&
                    is_dig(s[i]) && is_dig(s[i + 1]) && is_dig(s[i + 2]) && is_dig(s[i + 3]) &&
                    (s[i + 4] == '-' || s[i + 4] == '/') &&
                    is_dig(s[i + 5]) && is_dig(s[i + 6]) && s[i + 7] == s[i + 4] &&
                    is_dig(s[i + 8]) && is_dig(s[i + 9])) {
                    r += "<DATE>";
                    i += 10;
                    continue;
                }
                if (is_hex_ch(static_cast<unsigned char>(s[i]))) {
                    size_t j = i;
                    int digits = 0, dashes = 0;
                    while (j < n && (is_hex_ch(static_cast<unsigned char>(s[j])) || s[j] == '-')) {
                        if (is_dig(s[j])) ++digits;
                        else if (s[j] == '-') ++dashes;
                        ++j;
                    }
                    while (j > i && s[j - 1] == '-') { --j; --dashes; }
                    const size_t len = j - i;
                    const bool is_num_range = (dashes == 1 && static_cast<size_t>(digits + dashes) == len && len <= 11);
                    if (!is_num_range && len >= 8 && digits >= 2) {
                        r += "<ID>";
                        i = j;
                        continue;
                    }
                }
                r.push_back(s[i++]);
            }
            return r;
        };
        auto is_polling_tool = [](const std::string& name) -> bool {
            std::string lo;
            lo.reserve(name.size());
            for (unsigned char c : name) lo.push_back(static_cast<char>(std::tolower(c)));
            return lo.find("job_output") != std::string::npos ||
                   lo.find("check_job") != std::string::npos ||
                   lo.find("get_job") != std::string::npos ||
                   lo.find("poll") != std::string::npos ||
                   lo.find("wait") != std::string::npos ||
                   lo == "sleep";
        };
        auto is_user_reply_tool = [](const std::string& name) -> bool {
            std::string lo;
            lo.reserve(name.size());
            for (unsigned char c : name) lo.push_back(static_cast<char>(std::tolower(c)));
            return lo == "ask_user" || lo == "ask_back" || lo == "answer_work" ||
                   lo == "reply_user" || lo == "final_answer";
        };
        auto is_doc_read_tool = [](const std::string& name) -> bool {
            std::string lo;
            lo.reserve(name.size());
            for (unsigned char c : name) lo.push_back(static_cast<char>(std::tolower(c)));
            return lo == "read" || lo == "read_file" || lo == "view_file" ||
                   lo == "glob" || lo == "grep" || lo == "find" || lo == "search";
        };
        // Authoritative single-tool-output classifier (explicit `Exit code: 0` is success; avoids doc prose FP)
        auto classify_tool_output = [](const std::string& txt, bool doc_read,
                                       bool& out_timeout, bool& out_err) {
            out_timeout = false;
            out_err = false;
            if (txt.empty()) return;
            int exit_code = -1;
            {
                std::string lo;
                const size_t scan_beg = (txt.size() > 512) ? (txt.size() - 512) : 0;
                lo.reserve(txt.size() - scan_beg);
                for (size_t k = scan_beg; k < txt.size(); ++k) {
                    lo.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(txt[k]))));
                }
                for (const char* pat : {"exit code:", "exit_code:", "exit status:"}) {
                    size_t p = lo.rfind(pat);
                    if (p != std::string::npos) {
                        size_t q = p + std::strlen(pat);
                        while (q < lo.size() && (lo[q] == ' ' || lo[q] == '\t')) ++q;
                        if (q < lo.size() && lo[q] >= '0' && lo[q] <= '9') {
                            exit_code = std::atoi(lo.c_str() + q);
                            break;
                        }
                    }
                }
            }
            if (exit_code == 0) return;
            if (exit_code > 0) out_err = true;
            if (doc_read && exit_code < 0) {
                if (txt.size() < 400 &&
                    (txt.find("[ERROR]") != std::string::npos ||
                     txt.find("No such file") != std::string::npos ||
                     txt.find("ENOENT") != std::string::npos ||
                     txt.find("Permission denied") != std::string::npos)) {
                    out_err = true;
                }
                return;
            }
            if (txt.find("TimeoutError") != std::string::npos ||
                txt.find("timed out") != std::string::npos ||
                txt.find("ETIMEDOUT") != std::string::npos ||
                txt.find("ReadTimeout") != std::string::npos ||
                txt.find("context deadline exceeded") != std::string::npos ||
                txt.find("Command timed out") != std::string::npos) {
                out_timeout = true;
                out_err = true;
                return;
            }
            if (!out_err &&
                (txt.find("[stderr]") != std::string::npos ||
                 txt.find("[ERROR]") != std::string::npos ||
                 txt.find("Traceback (most recent call last):") != std::string::npos ||
                 txt.find("ObjectNotFound:") != std::string::npos ||
                 txt.find("ConnectionRefusedError") != std::string::npos ||
                 txt.find("PermissionDenied") != std::string::npos ||
                 txt.find("CommandNotFoundException") != std::string::npos)) {
                out_err = true;
            }
        };
        auto make_asst_sig = [&](const ChatMessage& m) -> std::string {
            if (!m.tool_calls.empty()) {
                std::string sig = "TC:";
                for (const auto& tc : m.tool_calls) {
                    sig += tc.name;
                    sig.push_back('\x1f');
                    std::vector<std::pair<std::string, std::string>> kvs;
                    parse_json_obj_kv(tc.arguments_json, kvs);
                    if (!kvs.empty()) {
                        std::sort(kvs.begin(), kvs.end());
                        for (const auto& kv : kvs) {
                            sig += kv.first;
                            sig.push_back('=');
                            sig += kv.second;
                            sig.push_back('\x1e');
                        }
                    } else {
                        sig += tc.arguments_json;
                    }
                    sig.push_back('\x1d');
                }
                return sig;
            }
            std::string ct = scrub_drifted_assistant_hist(m.content);
            size_t a = 0, b = ct.size();
            while (a < b && (ct[a] == ' ' || ct[a] == '\t' || ct[a] == '\n' || ct[a] == '\r')) ++a;
            while (b > a && (ct[b - 1] == ' ' || ct[b - 1] == '\t' || ct[b - 1] == '\n' || ct[b - 1] == '\r')) --b;
            if (b > a) return "TXT:" + std::to_string(fnv1a_str(ct.substr(a, b - a)));
            if (!m.reasoning.empty()) return "RSN:" + std::to_string(fnv1a_str(m.reasoning));
            return "EMPTY";
        };

        // Build sorted unique 4-byte FNV-1a shingles of non-metadata tool args (for fuzzy tweaked-command detection)
        auto make_cmd_shingles = [&](const ChatMessage& m) -> std::vector<uint32_t> {
            std::string body;
            for (const auto& tc : m.tool_calls) {
                std::vector<std::pair<std::string, std::string>> kvs;
                parse_json_obj_kv(tc.arguments_json, kvs);
                if (!kvs.empty()) {
                    std::sort(kvs.begin(), kvs.end());
                    for (const auto& kv : kvs) {
                        if (kv.first == "description" || kv.first == "timeout" ||
                            kv.first == "timeoutMs" || kv.first == "timeout_ms" || kv.first == "workdir") {
                            continue;
                        }
                        body += kv.first;
                        body.push_back('=');
                        body += kv.second;
                        body.push_back('\n');
                    }
                } else {
                    body += tc.arguments_json;
                }
            }
            body = normalize_dynamic_ids(body);
            // Only fuzzy-match substantial commands (>=48 bytes) so short distinct checks never false-trigger
            if (body.size() < 48) return {};
            std::vector<uint32_t> sh;
            sh.reserve(body.size() - 3);
            for (size_t i = 0; i + 4 <= body.size(); ++i) {
                uint32_t h = 2166136261u;
                for (size_t k = 0; k < 4; ++k) {
                    h ^= static_cast<unsigned char>(body[i + k]);
                    h *= 16777619u;
                }
                sh.push_back(h);
            }
            std::sort(sh.begin(), sh.end());
            sh.erase(std::unique(sh.begin(), sh.end()), sh.end());
            return sh;
        };
        auto shingle_jaccard = [](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) -> float {
            if (a.empty() || b.empty()) return 0.0f;
            size_t i = 0, j = 0, inter = 0;
            while (i < a.size() && j < b.size()) {
                if (a[i] == b[j]) { ++inter; ++i; ++j; }
                else if (a[i] < b[j]) ++i;
                else ++j;
            }
            const size_t uni = a.size() + b.size() - inter;
            return uni > 0 ? static_cast<float>(inter) / static_cast<float>(uni) : 0.0f;
        };

        struct AsstTurnInfo {
            std::string sig;
            std::string norm_sig;
            std::string primary_tool;
            std::vector<uint32_t> cmd_shingles;
            bool is_tool_call = false;
            bool pure_polling = false;
            bool is_user_reply = false;
            bool all_doc_read = false;
            bool has_timeout = false;
            bool has_error = false;
            uint64_t resp_hash = 0;
            uint64_t norm_resp_hash = 0;
            bool has_tool_resp = false;
            bool has_non_reminder_user = false;
            uint64_t user_hash = 0;
        };
        const bool trailing_human_user =
            (messages[eff_N - 1].role == "user" && !is_reminder_user(messages[eff_N - 1].content));
        std::vector<AsstTurnInfo> rev_turns;
        rev_turns.reserve(32);
        size_t cur_end = eff_N;
        for (size_t i = eff_N; i > 0 && rev_turns.size() < 32; --i) {
            const size_t idx = i - 1;
            if (messages[idx].role != "assistant") continue;
            AsstTurnInfo ti;
            ti.sig = make_asst_sig(messages[idx]);
            ti.norm_sig = normalize_dynamic_ids(ti.sig);
            ti.is_tool_call = !messages[idx].tool_calls.empty();
            if (ti.is_tool_call) {
                ti.primary_tool = messages[idx].tool_calls[0].name;
                ti.pure_polling = true;
                ti.all_doc_read = true;
                for (const auto& tc : messages[idx].tool_calls) {
                    if (!is_polling_tool(tc.name)) ti.pure_polling = false;
                    if (!is_doc_read_tool(tc.name)) ti.all_doc_read = false;
                    if (is_user_reply_tool(tc.name)) ti.is_user_reply = true;
                }
                if (!ti.pure_polling && !ti.is_user_reply) ti.cmd_shingles = make_cmd_shingles(messages[idx]);
            }
            uint64_t rh = 14695981039346656037ULL;
            uint64_t nrh = 14695981039346656037ULL;
            uint64_t uh = 14695981039346656037ULL;
            for (size_t j = idx + 1; j < cur_end; ++j) {
                if (messages[j].role == "tool") {
                    ti.has_tool_resp = true;
                    bool m_to = false, m_er = false;
                    classify_tool_output(messages[j].content, ti.all_doc_read, m_to, m_er);
                    if (m_to) ti.has_timeout = true;
                    if (m_er) ti.has_error = true;
                }
                if (messages[j].role == "user") {
                    if (!is_reminder_user(messages[j].content)) ti.has_non_reminder_user = true;
                    uh ^= fnv1a_str(messages[j].content);
                    uh *= 1099511628211ULL;
                }
                std::string rc = messages[j].role + ":" + messages[j].content;
                rh ^= fnv1a_str(rc);
                rh *= 1099511628211ULL;
                nrh ^= fnv1a_str(normalize_dynamic_ids(rc));
                nrh *= 1099511628211ULL;
            }
            ti.resp_hash = rh;
            ti.norm_resp_hash = nrh;
            ti.user_hash = uh;
            if (!rev_turns.empty()) {
                if (ti.is_user_reply) break;
                if (ti.has_non_reminder_user && (ti.has_tool_resp || ti.user_hash != rev_turns.back().user_hash)) {
                    break;
                }
            }
            rev_turns.push_back(std::move(ti));
            cur_end = idx;
            if (rev_turns.size() == 1 && (rev_turns[0].is_user_reply || (trailing_human_user && rev_turns[0].is_tool_call))) {
                break;
            }
        }
        std::reverse(rev_turns.begin(), rev_turns.end());
        const size_t cs = rev_turns.size();

        // 1. Period-1..5 consecutive cycle detection (using normalized signatures to resist random job_ids)
        if (cs >= 3 &&
            rev_turns[cs - 1].sig == rev_turns[cs - 2].sig &&
            rev_turns[cs - 2].sig == rev_turns[cs - 3].sig) {
            append_cycle_break = true;
            loop_reason = "cycle_p1";
            loop_tool_name = rev_turns[cs - 1].primary_tool;
            loop_dup_count = 3;
            if (cs >= 4 && rev_turns[cs - 3].sig == rev_turns[cs - 4].sig) {
                hard_suppress_tools = rev_turns[cs - 1].is_tool_call;
                loop_dup_count = 4;
            }
        } else if (cs >= 4 &&
                   rev_turns[cs - 1].norm_sig == rev_turns[cs - 3].norm_sig &&
                   rev_turns[cs - 2].norm_sig == rev_turns[cs - 4].norm_sig &&
                   rev_turns[cs - 1].norm_sig != rev_turns[cs - 2].norm_sig) {
            const bool has_non_poll_exact =
                (!rev_turns[cs - 1].pure_polling && rev_turns[cs - 1].sig == rev_turns[cs - 3].sig) ||
                (!rev_turns[cs - 2].pure_polling && rev_turns[cs - 2].sig == rev_turns[cs - 4].sig);
            const bool beat5 = (cs >= 5 && rev_turns[cs - 3].norm_sig == rev_turns[cs - 5].norm_sig);
            const bool same_resp = (rev_turns[cs - 1].norm_resp_hash == rev_turns[cs - 3].norm_resp_hash &&
                                    rev_turns[cs - 2].norm_resp_hash == rev_turns[cs - 4].norm_resp_hash);
            auto is_paging_progress = [](const AsstTurnInfo& a, const AsstTurnInfo& b) -> bool {
                if (a.norm_resp_hash == b.norm_resp_hash) return false;
                if (a.all_doc_read && b.all_doc_read) return true;
                return a.sig != b.sig &&
                       (a.sig.find("offset=") != std::string::npos ||
                        a.sig.find("page=") != std::string::npos ||
                        a.sig.find("cursor=") != std::string::npos ||
                        a.sig.find("StartLine=") != std::string::npos ||
                        a.sig.find("start_line=") != std::string::npos);
            };
            const bool paging_ok = is_paging_progress(rev_turns[cs - 1], rev_turns[cs - 3]) ||
                                   is_paging_progress(rev_turns[cs - 2], rev_turns[cs - 4]);
            if (!paging_ok && has_non_poll_exact && (beat5 || same_resp)) {
                append_cycle_break = true;
                loop_reason = "cycle_p2";
                loop_tool_name = !rev_turns[cs - 1].pure_polling ? rev_turns[cs - 1].primary_tool
                                                                 : rev_turns[cs - 2].primary_tool;
                loop_dup_count = beat5 ? 3 : 2;
                if (cs >= 6 &&
                    rev_turns[cs - 3].norm_sig == rev_turns[cs - 5].norm_sig &&
                    rev_turns[cs - 4].norm_sig == rev_turns[cs - 6].norm_sig) {
                    hard_suppress_tools = (rev_turns[cs - 1].is_tool_call || rev_turns[cs - 2].is_tool_call);
                    loop_dup_count = 3;
                }
            }
        } else {
            for (size_t p = 3; p <= 8 && cs >= 2 * p; ++p) {
                bool cyc = true;
                bool has_non_poll_exact = false;
                bool any_paging_progress = false;
                std::string cand_tool;
                for (size_t k = 0; k < p; ++k) {
                    const auto& a = rev_turns[cs - 1 - k];
                    const auto& b = rev_turns[cs - 1 - p - k];
                    if (a.norm_sig != b.norm_sig) { cyc = false; break; }
                    if (!a.pure_polling && a.sig == b.sig) {
                        has_non_poll_exact = true;
                        if (cand_tool.empty()) cand_tool = a.primary_tool;
                    }
                    if (a.norm_resp_hash != b.norm_resp_hash &&
                        (a.all_doc_read ||
                         (a.sig != b.sig &&
                          (a.sig.find("offset=") != std::string::npos ||
                           a.sig.find("page=") != std::string::npos ||
                           a.sig.find("cursor=") != std::string::npos ||
                           a.sig.find("StartLine=") != std::string::npos ||
                           a.sig.find("start_line=") != std::string::npos)))) {
                        any_paging_progress = true;
                    }
                }
                if (!cyc || !has_non_poll_exact || any_paging_progress) continue;
                // Strict primitive-period check: reject p if a proper divisor d|p already forms a norm_sig cycle,
                // preventing incremental p=1/p=2 reads or builds from falsely firing cycle_p3_8!
                bool has_proper_divisor = false;
                for (size_t d = 1; d < p; ++d) {
                    if ((p % d) != 0) continue;
                    bool d_cyc = true;
                    for (size_t k = 0; k + d < 2 * p; ++k) {
                        if (rev_turns[cs - 1 - k].norm_sig != rev_turns[cs - 1 - k - d].norm_sig) {
                            d_cyc = false;
                            break;
                        }
                    }
                    if (d_cyc) { has_proper_divisor = true; break; }
                }
                if (has_proper_divisor) continue;
                append_cycle_break = true;
                loop_reason = "cycle_p3_8";
                loop_tool_name = cand_tool;
                loop_dup_count = 2;
                if (cs >= 2 * p + 1 &&
                    rev_turns[cs - 1 - p].norm_sig == rev_turns[cs - 1 - 2 * p].norm_sig) {
                    hard_suppress_tools = !cand_tool.empty();
                    loop_dup_count = 3;
                }
                break;
            }
        }

        // 2. Non-consecutive duplicate tool-call stall in the last 16 turns (catches A->B->A->C->job_output->A!)
        //    Requires exact un-normalized `(tool, args)` match so legitimate distinct commands + job_output
        //    never false-trigger. Checks the last 3 turns so an interleaved job_output cannot hide the stall.
        if (cs >= 3) {
            const size_t win_beg = (cs > 16) ? (cs - 16) : 0;
            const size_t probe_beg = (cs > 3) ? (cs - 3) : 0;
            int best_dup = 0;
            int best_same_resp = 0;
            bool best_polling = false;
            std::string best_tool;
            for (size_t pi = cs; pi > probe_beg; --pi) {
                const auto& cur = rev_turns[pi - 1];
                if (!cur.is_tool_call) continue;
                int dup = 0;
                int same_r = 0;
                for (size_t j = win_beg; j < cs; ++j) {
                    if (rev_turns[j].sig == cur.sig) {
                        ++dup;
                        if (rev_turns[j].norm_resp_hash == cur.norm_resp_hash) ++same_r;
                    }
                }
                const bool trig_soft = cur.pure_polling ? (dup >= 4 && same_r >= 3) : (dup >= 3);
                if (trig_soft && dup > best_dup) {
                    best_dup = dup;
                    best_same_resp = same_r;
                    best_polling = cur.pure_polling;
                    best_tool = cur.primary_tool;
                }
            }
            if (best_dup > 0) {
                append_cycle_break = true;
                if (best_dup > loop_dup_count) {
                    loop_dup_count = best_dup;
                    loop_tool_name = best_tool;
                    loop_reason = best_polling ? "dup_poll_stall" : "dup_tool_stall";
                }
                const bool trig_hard = best_polling ? (best_dup >= 6 && best_same_resp >= 4) : (best_dup >= 4);
                if (trig_hard) {
                    hard_suppress_tools = true;
                }
            }
        }

        // 3. Near-duplicate / slightly-tweaked tool-call spiral (e.g. changing tail -40 -> -60, IP, or description)
        if (cs >= 3 && !hard_suppress_tools) {
            const size_t win_beg = (cs > 14) ? (cs - 14) : 0;
            const size_t probe_beg = (cs > 2) ? (cs - 2) : 0;
            int best_ndup = 0;
            std::string best_ntool;
            for (size_t pi = cs; pi > probe_beg; --pi) {
                const auto& cur = rev_turns[pi - 1];
                if (!cur.is_tool_call || cur.pure_polling || cur.cmd_shingles.empty()) continue;
                int ndup = 0;
                for (size_t j = win_beg; j < cs; ++j) {
                    const auto& o = rev_turns[j];
                    if (!o.is_tool_call || o.pure_polling || o.primary_tool != cur.primary_tool) continue;
                    if (o.sig == cur.sig || shingle_jaccard(cur.cmd_shingles, o.cmd_shingles) >= 0.70f) {
                        ++ndup;
                    }
                }
                if (ndup >= 3 && ndup > best_ndup) {
                    best_ndup = ndup;
                    best_ntool = cur.primary_tool;
                }
            }
            if (best_ndup >= 3) {
                append_cycle_break = true;
                if (best_ndup > loop_dup_count) {
                    loop_dup_count = best_ndup;
                    loop_tool_name = best_ntool;
                    loop_reason = "near_dup_tool_stall";
                }
                if (best_ndup >= 4) {
                    hard_suppress_tools = true;
                }
            }
        }

        // 4. Consecutive Timeout (Pivot@3 / Break@5) & Error (Pivot@6 / Break@8) Stagnation Breaker
        //    plus Progress-Aware Consecutive Autonomous Tool-Turn Runway (22 progressing / 14 struggling).
        if (!trailing_human_user) {
            bool timeout_streak_open = true;
            bool error_streak_open = true;
            for (size_t k = cs; k > 0; --k) {
                const auto& t = rev_turns[k - 1];
                if (!t.is_tool_call || t.is_user_reply) break;
                ++consec_all_tool_turns;
                if (!t.pure_polling) ++consec_non_poll_turns;
                if (timeout_streak_open) {
                    if (t.has_timeout) ++consec_timeout_turns;
                    else timeout_streak_open = false;
                }
                if (error_streak_open) {
                    if (t.has_error || t.has_timeout) ++consec_error_turns;
                    else error_streak_open = false;
                }
            }
        }
        if (!hard_suppress_tools && consec_timeout_turns >= 3) {
            append_cycle_break = true;
            if (consec_timeout_turns >= 5) hard_suppress_tools = true;
            if (loop_reason[0] == '\0' || consec_timeout_turns >= 5) {
                loop_reason = "timeout_stagnation";
                loop_dup_count = consec_timeout_turns;
                loop_tool_name = rev_turns[cs - 1].primary_tool;
            }
        } else if (!hard_suppress_tools && consec_error_turns >= 6) {
            append_cycle_break = true;
            if (consec_error_turns >= 8) hard_suppress_tools = true;
            if (loop_reason[0] == '\0' || consec_error_turns >= 8) {
                loop_reason = "error_stagnation";
                loop_dup_count = consec_error_turns;
                loop_tool_name = rev_turns[cs - 1].primary_tool;
            }
        }

        const bool struggling_streak = (consec_error_turns >= 2 || consec_timeout_turns >= 1);
        int hard_non_poll_cap = struggling_streak ? 14 : 22;
        if (const char* env_cap = std::getenv("HUATENG_MAX_CONSEC_TOOL_TURNS")) {
            int v = std::atoi(env_cap);
            if (v >= 4 && v <= 60) hard_non_poll_cap = v;
        }
        const int soft_non_poll_cap = std::max(3, hard_non_poll_cap - 4);
        const int hard_all_cap = hard_non_poll_cap + 4;
        const int soft_all_cap = soft_non_poll_cap + 4;
        if (consec_non_poll_turns >= hard_non_poll_cap || consec_all_tool_turns >= hard_all_cap) {
            append_cycle_break = true;
            hard_suppress_tools = true;
            if (loop_reason[0] == '\0') {
                loop_reason = "tool_turn_cap";
                is_turn_cap_reason = true;
                loop_dup_count = consec_non_poll_turns;
                loop_tool_name = rev_turns[cs - 1].primary_tool;
            }
        } else if (!append_cycle_break &&
                   (consec_non_poll_turns >= soft_non_poll_cap || consec_all_tool_turns >= soft_all_cap)) {
            append_cycle_break = true;
            loop_reason = "tool_turn_checkpoint";
            is_turn_cap_reason = true;
            loop_dup_count = consec_non_poll_turns;
            loop_tool_name = rev_turns[cs - 1].primary_tool;
        }
    }

    // Autonomous Micro-Thinking Loop Pivot: on Stage 1 (PIVOT) in no_think mode, open bounded <=320-tok
    // <think:opensource> while keeping tools enabled to shatter induction-head copy locks without breaking tasks!
    const bool activate_pivot_micro_think =
        (append_cycle_break && !hard_suppress_tools && !enable_thinking && out_guard != nullptr);
    if (out_guard && append_cycle_break) {
        out_guard->stage = hard_suppress_tools ? LoopGuardAction::BREAK : LoopGuardAction::PIVOT;
        out_guard->enable_micro_think = activate_pivot_micro_think;
        out_guard->force_suppress_tools = hard_suppress_tools;
        out_guard->reason = loop_reason;
    }
    if (append_cycle_break && out_guard) {
        std::printf("[HuaTeng Cross-Turn LoopGuard] mode=%s reason=%s tool=%s dup=%d consec=%d/%d to=%d err=%d mthink=%d msgs=%zu\n",
                    hard_suppress_tools ? "HARD_BREAK" : "PIVOT",
                    loop_reason,
                    loop_tool_name.empty() ? "(text)" : loop_tool_name.c_str(),
                    loop_dup_count, consec_non_poll_turns, consec_all_tool_turns,
                    consec_timeout_turns, consec_error_turns,
                    activate_pivot_micro_think ? 1 : 0, eff_N);
        std::fflush(stdout);
    }

    std::string loop_break_note;
    if (append_cycle_break) {
        if (is_turn_cap_reason && hard_suppress_tools) {
            loop_break_note =
                "\n[SYSTEM NOTE: You have already executed " + std::to_string(consec_non_poll_turns) +
                " consecutive tool calls (" + std::to_string(consec_all_tool_turns) +
                " turns) without replying to the user. Tool calling is paused for this turn so the user is not left waiting. "
                "Immediately write a clear, concise status report / final answer summarizing what you checked, what you found, any blockers, and suggested next steps.]";
        } else if (is_turn_cap_reason) {
            loop_break_note =
                "\n[SYSTEM NOTE: You have already executed " + std::to_string(consec_non_poll_turns) +
                " consecutive tool calls without replying to the user. Briefly assess if you already have enough information—if so, reply concisely to the user now; otherwise take one focused next step.]";
        } else if (hard_suppress_tools) {
            loop_break_note =
                "\n[SYSTEM NOTE: Repeated failure/loop detected (" + std::string(loop_reason) + ", " +
                (loop_tool_name.empty() ? std::string("same command") : ("tool '" + loop_tool_name + "'")) +
                " x" + std::to_string(loop_dup_count) +
                "). Tool calling is paused for this turn. "
                "Directly summarize what you already tried, what you found, and what is blocked in a concise reply to the user.]";
        } else {
            loop_break_note =
                "\n[SYSTEM NOTE: " + std::string(loop_reason) + " detected (" +
                (loop_tool_name.empty()
                    ? std::string("recent sequence")
                    : ("tool '" + loop_tool_name + "'")) +
                " x" + std::to_string(loop_dup_count) +
                " without progress). Think briefly (<=100 words) about why the previous attempts did not work, then DO NOT repeat or tweak the same failing command—either pivot to a genuinely different action or reply concisely to the user now.]";
        }
    }

    // Render conversation turns, clustering consecutive tool responses & reordering by preceding tool_call_id!
    bool last_is_assistant = false;
    std::vector<std::string> prev_tool_call_ids;
    for (size_t idx = 0; idx < eff_N; ++idx) {
        const auto& m = messages[idx];
        if (m.role == "system" || m.role == "developer") continue;
        if (m.role == "user") {
            const bool is_final_msg = (idx + 1 == eff_N);
            out += kStart + "user" + kMiddle + m.content;
            if (append_cycle_break && is_final_msg) out += loop_break_note;
            out += kEnd;
            last_is_assistant = false;
            prev_tool_call_ids.clear();
        } else if (m.role == "assistant") {
            const bool emit_reasoning = enable_thinking && !m.reasoning.empty() &&
                                        (preserved_thinking || static_cast<int>(idx) > last_user_idx);
            const std::string clean_body_txt = scrub_drifted_assistant_hist(m.content);
            std::string body = emit_reasoning
                ? (kThinkB + scrub_looping_reasoning(m.reasoning) + kThinkE + clean_body_txt)
                : (kThinkB + kThinkE + clean_body_txt);
            out += kStart + "assistant" + kMiddle + body;
            prev_tool_call_ids.clear();
            if (!m.tool_calls.empty()) {
                bool ids_complete = true;
                std::vector<std::string> ids_tmp;
                ids_tmp.reserve(m.tool_calls.size());
                out += kTCallsB;
                for (const auto& tc : m.tool_calls) {
                    if (!tc.id.empty()) ids_tmp.push_back(tc.id);
                    else ids_complete = false;
                    out += kTCallB + tc.name;
                    std::vector<std::pair<std::string, std::string>> kvs;
                    parse_json_obj_kv(tc.arguments_json, kvs);
                    for (const auto& kv : kvs) {
                        out += kArgKeyB + kv.first + kArgKeyE + kArgValB + kv.second + kArgValE;
                    }
                    out += kTCallE;
                }
                out += kTCallsE;
                if (ids_complete) prev_tool_call_ids = std::move(ids_tmp);
            }
            out += kEnd;
            last_is_assistant = true;
        } else if (m.role == "tool") {
            size_t end_idx = idx;
            while (end_idx + 1 < eff_N && messages[end_idx + 1].role == "tool") ++end_idx;
            const size_t cluster_len = end_idx - idx + 1;
            std::vector<size_t> order;
            bool matched = false;
            if (!prev_tool_call_ids.empty() && prev_tool_call_ids.size() == cluster_len) {
                matched = true;
                order.reserve(cluster_len);
                for (const auto& want_id : prev_tool_call_ids) {
                    size_t hit_cnt = 0, hit_pos = idx;
                    for (size_t j = idx; j <= end_idx; ++j) {
                        if (messages[j].tool_call_id == want_id) { ++hit_cnt; hit_pos = j; }
                    }
                    if (hit_cnt == 1) order.push_back(hit_pos);
                    else { matched = false; break; }
                }
            }
            const bool is_final_tool_cluster = (end_idx + 1 == eff_N);
            out += kStart + "tool" + kMiddle;
            if (matched) {
                for (size_t k = 0; k < order.size(); ++k) {
                    out += kTRespB + messages[order[k]].content;
                    if (append_cycle_break && is_final_tool_cluster && k + 1 == order.size()) {
                        out += loop_break_note;
                    }
                    out += kTRespE;
                }
            } else {
                for (size_t j = idx; j <= end_idx; ++j) {
                    out += kTRespB + messages[j].content;
                    if (append_cycle_break && is_final_tool_cluster && j == end_idx) {
                        out += loop_break_note;
                    }
                    out += kTRespE;
                }
            }
            out += kEnd;
            idx = end_idx;
            last_is_assistant = false;
            prev_tool_call_ids.clear();
        } else {
            out += kStart + m.role + kMiddle + m.content + kEnd;
            last_is_assistant = false;
            prev_tool_call_ids.clear();
        }
    }

    if (!last_is_assistant) {
        if (enable_thinking || activate_pivot_micro_think) {
            out += kStart + "assistant" + kMiddle + kThinkB;
        } else {
            out += kStart + "assistant" + kMiddle + kThinkB + kThinkE;
        }
    }
    return out;
}

} // namespace huateng
