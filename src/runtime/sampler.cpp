#include "huateng/sampler.hpp"

#include <algorithm>
#include <cmath>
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
        if (!params.enable_thinking) {
            if (120029 < V) logits[120029] = -1e9f;
            if (120030 < V) logits[120030] = -1e9f;
        }
        static const int32_t kDriftTids[18] = {
            5663, 1528, 4722, 66074, 3020, 3937, 93705,
            6881, 24102, 8117, 29180, 46073, 67876, 92195,
            3989, 2001, 13113, 21106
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
        if (params.suppress_tool_tags && hsz < 64) {
            float mx_v = -1e30f;
            int32_t mx_id = -1;
            for (int32_t i = 0; i < count; ++i) {
                if (cands[i].second >= 0 && std::isfinite(cands[i].first) && cands[i].first > mx_v) {
                    mx_v = cands[i].first;
                    mx_id = cands[i].second;
                }
            }
            raw_top_was_tool = is_native_tool_token(mx_id);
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
                                               const std::vector<std::string>& tool_defs_json) {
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

    // Cross-turn repeating tool-call cycle detector (zero-false-positive, zero KV prefix disruption):
    // Detects 1-cycle (A,A,A) or 2-cycle (A,B,A,B with identical outputs, or A,B,A,B,A) repeating tool calls
    // since the last user turn — breaks resumed-session infinite tool loops cleanly by appending a short
    // system state note only to the final tool_response!
    bool append_tool_cycle_break = false;
    if (!tool_defs_json.empty() && eff_N >= 6 && messages[eff_N - 1].role == "tool") {
        auto make_call_sig = [](const std::vector<ToolCallItem>& calls) -> std::string {
            std::string sig;
            for (const auto& tc : calls) {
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
        };
        std::vector<std::string> call_sigs;
        std::vector<uint64_t> resp_hashes;
        const size_t scan_beg = (last_user_idx >= 0) ? static_cast<size_t>(last_user_idx + 1) : 0;
        for (size_t idx = scan_beg; idx < eff_N; ++idx) {
            if (messages[idx].role == "assistant" && !messages[idx].tool_calls.empty()) {
                call_sigs.push_back(make_call_sig(messages[idx].tool_calls));
                uint64_t rh = 14695981039346656037ULL;
                size_t j = idx + 1;
                while (j < eff_N && messages[j].role == "tool") {
                    for (unsigned char ch : messages[j].content) {
                        rh ^= static_cast<uint64_t>(ch);
                        rh *= 1099511628211ULL;
                    }
                    rh ^= 0xFFULL;
                    rh *= 1099511628211ULL;
                    ++j;
                }
                resp_hashes.push_back(rh);
            }
        }
        const size_t cs = call_sigs.size();
        if (cs >= 3 && call_sigs[cs - 1] == call_sigs[cs - 2] && call_sigs[cs - 2] == call_sigs[cs - 3]) {
            append_tool_cycle_break = true;
        } else if (cs >= 4 &&
                   call_sigs[cs - 1] == call_sigs[cs - 3] &&
                   call_sigs[cs - 2] == call_sigs[cs - 4] &&
                   call_sigs[cs - 1] != call_sigs[cs - 2]) {
            if ((cs >= 5 && call_sigs[cs - 3] == call_sigs[cs - 5]) ||
                (resp_hashes[cs - 1] == resp_hashes[cs - 3] && resp_hashes[cs - 2] == resp_hashes[cs - 4])) {
                append_tool_cycle_break = true;
            }
        }
    }

    // Sanitize any raw drifted `<|调用|>` / `< | 调用 | >` / `<|DSML|` markup left in historical assistant
    // content (e.g. from an interrupted turn or older server version) so in-context copying cannot lock onto it.
    auto scrub_drifted_assistant_hist = [&](const std::string& txt) -> std::string {
        if (tool_defs_json.empty() || txt.find('<') == std::string::npos) return txt;
        size_t cut = std::string::npos;
        static const char* const kDriftedPats[] = {
            "<|调用|>", "<｜调用｜>", "< | 调用 | >", "< ｜ 调用 ｜ >",
            "<|DSML|", "<｜DSML｜>", "< | DSML |", "< ｜ DSML ｜",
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

    // Render conversation turns, clustering consecutive tool responses & reordering by preceding tool_call_id!
    bool last_is_assistant = false;
    std::vector<std::string> prev_tool_call_ids;
    for (size_t idx = 0; idx < eff_N; ++idx) {
        const auto& m = messages[idx];
        if (m.role == "system" || m.role == "developer") continue;
        if (m.role == "user") {
            out += kStart + "user" + kMiddle + m.content + kEnd;
            last_is_assistant = false;
            prev_tool_call_ids.clear();
        } else if (m.role == "assistant") {
            const bool emit_reasoning = enable_thinking && !m.reasoning.empty() &&
                                        (preserved_thinking || static_cast<int>(idx) > last_user_idx);
            const std::string clean_body_txt = scrub_drifted_assistant_hist(m.content);
            std::string body = emit_reasoning
                ? (kThinkB + m.reasoning + kThinkE + clean_body_txt)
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
            static const std::string kLoopBreakNote =
                "\n[SYSTEM NOTE: The exact same tool call sequence has already repeated consecutively with unchanged results. "
                "Do NOT invoke the same tool/arguments again. Proceed directly to a different action or provide your final answer based on the outputs already obtained.]";
            out += kStart + "tool" + kMiddle;
            if (matched) {
                for (size_t k = 0; k < order.size(); ++k) {
                    out += kTRespB + messages[order[k]].content;
                    if (append_tool_cycle_break && is_final_tool_cluster && k + 1 == order.size()) {
                        out += kLoopBreakNote;
                    }
                    out += kTRespE;
                }
            } else {
                for (size_t j = idx; j <= end_idx; ++j) {
                    out += kTRespB + messages[j].content;
                    if (append_tool_cycle_break && is_final_tool_cluster && j == end_idx) {
                        out += kLoopBreakNote;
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
        if (enable_thinking) {
            out += kStart + "assistant" + kMiddle + kThinkB;
        } else {
            out += kStart + "assistant" + kMiddle + kThinkB + kThinkE;
        }
    }
    return out;
}

} // namespace huateng
