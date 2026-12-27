#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace huateng {

struct CompiledJsonSchema;

// 4-tier anti-starvation scheduling priority (0 = highest, 3 = lowest)
enum class RequestPriority : int32_t {
    CRITICAL    = 0,
    INTERACTIVE = 1,
    WORKER      = 2,
    BACKGROUND  = 3,
};

struct ToolCallItem {
    std::string id;
    std::string name;
    std::string arguments_json; // JSON object string, e.g. {"city":"Beijing"}
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning;
    std::string tool_call_id;
    std::vector<ToolCallItem> tool_calls;
};

struct SamplingParams {
    float   temperature = 0.7f;
    float   top_p = 0.9f;
    int32_t top_k = 40;
    float   repetition_penalty = 1.05f;
    int32_t max_new_tokens = 2048;
    uint64_t seed = 42;
    bool    greedy = false;
    // Thinking Budget & Loop Guard (prevents runaway thinking exhausting max_new_tokens!)
    bool    enable_thinking = false;
    int32_t max_thinking_tokens = 0; // 0 = auto budget
    bool    loop_guard = true;
    std::vector<std::string> stop_sequences; // OpenAI `stop` strings (up to 8)
    // Optional per-tenant/user cache isolation scope (from OpenAI `user` field)
    std::string tenant_scope;
    // 4-tier priority, deterministic JSON/Schema FSM, active socket cancel probe, tool-leak suppressor
    RequestPriority priority = RequestPriority::INTERACTIVE;
    std::shared_ptr<const CompiledJsonSchema> json_schema_fsm;
    std::function<bool()> cancel_check; // returns true if client TCP socket closed (<250ms reclaim!)
    std::function<void()> keepalive_tick; // emits SSE `: keepalive\n\n` every ~5s during long prefill/tool spans
    bool suppress_tool_tags = false;
    // Opt-in pre-prefill noise stripping & 0-ULP confidence hallucination audit (OFF by default!)
    bool strip_noise_prefill = false;
    bool confidence_audit = false;
    bool allow_prefix_pin = false;
    // OpenAI Predicted Outputs (`"prediction": {"type":"content","content":"..."}`)
    std::string prediction_text;
    // Optional pre-encoded prompt token IDs (avoids double BPE tokenization on 1M prompts!)
    std::vector<int32_t> pre_encoded_ids;
};

class TokenSampler {
public:
    explicit TokenSampler(uint64_t seed = 42);

    // Samples next token ID from host FP32 logits [vocab_size]
    int32_t sample(std::vector<float>& logits,
                   const std::vector<int32_t>& history,
                   const SamplingParams& params);

    // Exact Stateless Counter-Based Coupled Gumbel-Max over TP4 Top-256 FP16 candidates!
    //   - 0% bias (exact categorical P(X=i) = p_i over top_k + top_p + rep_pen + temperature)
    //   - 100% draft-invariant: keyed strictly on (seed, abs_pos, token_id)
    //   - Unlocks full-speed DFly2.1 + SpecMem at T>0 AND mixed-temperature C=16 Continuous Batching!
    static int32_t sample_top256_coupled_gumbel(
        std::pair<float, int32_t>* cands,
        int32_t count,
        const std::vector<int32_t>& history,
        const SamplingParams& params,
        int32_t abs_pos);

    // O(1) logit-level special-tag suppressor:
    //   - When suppress_tool_tags=true: masks Hy4.1 native tool special tokens (120033..120038, 120040..120043)
    //     and BPE pseudo-XML tool openings (`<tool_call`, `<function_calls`, `<functions.`) without touching HTML/SVG/C++.
    //   - When enable_thinking=false: masks stray `<think:opensource>` (120029) and `</think:opensource>` (120030)
    //     so suppressed tool-tag fallbacks never bounce into repeated `</think:opensource>` loops.
    static inline bool is_native_tool_token(int32_t tid) {
        return (tid >= 120033 && tid <= 120038) || (tid >= 120040 && tid <= 120043);
    }

    static inline bool is_suppressed_special_token(int32_t tid,
                                                   bool suppress_tools,
                                                   bool enable_thinking,
                                                   const int32_t* prev_toks,
                                                   size_t n_prev) {
        if (!enable_thinking && (tid == 120029 || tid == 120030)) return true;
        if (!suppress_tools) return false;
        if (is_native_tool_token(tid)) return true;
        if (prev_toks && n_prev >= 1) {
            const int32_t p1 = prev_toks[n_prev - 1];
            // '<' (27) + 'functions' (47807) -> blocks `<functions.pwsh>`
            if (p1 == 27 && tid == 47807) return true;
            // '<|' (113735) + '调用' (5663) -> blocks `<|调用|>`
            if (p1 == 113735 && tid == 5663) return true;
            if (n_prev >= 2) {
                const int32_t p2 = prev_toks[n_prev - 2];
                // '<' (27) + 'tool' (23441) + '_call' (48304) -> blocks `<tool_call>` / `<tool_calls>`
                // '<' (27) + 'function' (6703) + '_call' (48304) -> blocks `<function_calls>`
                if (p2 == 27 && (p1 == 23441 || p1 == 6703) && tid == 48304) return true;
                // '<' (27) + ('|' 91 / ' |' 368 / '｜' 32243) + '调用' (5663) -> blocks `< |调用` / `<｜调用`
                if (p2 == 27 && (p1 == 91 || p1 == 368 || p1 == 32243) && tid == 5663) return true;
            }
        }
        return false;
    }

    // Formats single-turn user/system messages into Hy4.1-flash chat prompt template
    static std::string format_hy41_chat(const std::string& system_prompt,
                                        const std::string& user_message,
                                        bool enable_thinking = false);

    // Formats full multi-turn OpenAI messages[] + optional tool definitions exactly matching
    // official Tencent-Hunyuan/Hy4.1-flash chat_template.jinja.
    static std::string format_hy41_messages(const std::vector<ChatMessage>& messages,
                                            bool enable_thinking = false,
                                            const std::vector<std::string>& tool_defs_json = {});

private:
    std::mt19937_64 rng_;
};

} // namespace huateng
