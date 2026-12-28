#pragma once

#include <algorithm>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>
#include <string>

#include "huateng/loader.hpp"
#include "huateng/memory_tier.hpp"

namespace huateng {
namespace tp4_detail {

// Case-insensitive standalone word/markup check for SVG/HTML vector-artifact prompts.
inline bool has_svg_markup_hint(const std::string& hay) {
    if (hay.find("<svg") != std::string::npos || hay.find("viewBox") != std::string::npos ||
        hay.find("<!DOCTYPE") != std::string::npos || hay.find("<html") != std::string::npos) {
        return true;
    }
    auto is_alnum = [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    };
    const size_t n = hay.size();
    for (size_t i = 0; i + 3 <= n; ++i) {
        unsigned char c0 = static_cast<unsigned char>(hay[i]);
        unsigned char c1 = static_cast<unsigned char>(hay[i + 1]);
        unsigned char c2 = static_cast<unsigned char>(hay[i + 2]);
        if (c0 >= 'A' && c0 <= 'Z') c0 = static_cast<unsigned char>(c0 + 32);
        if (c1 >= 'A' && c1 <= 'Z') c1 = static_cast<unsigned char>(c1 + 32);
        if (c2 >= 'A' && c2 <= 'Z') c2 = static_cast<unsigned char>(c2 + 32);
        if (c0 == 's' && c1 == 'v' && c2 == 'g') {
            const bool lo = (i == 0) || !is_alnum(static_cast<unsigned char>(hay[i - 1]));
            const bool hi = (i + 3 == n) || !is_alnum(static_cast<unsigned char>(hay[i + 3]));
            if (lo && hi) return true;
        }
    }
    return false;
}

// Single source of truth for proportional thinking budget (shared by solo, batch & multimodal).
// Reserves ~30% for the final answer and caps default auto-CoT (`high` / `enable_thinking=true`)
// at 2,048 tokens across ALL `max_new_tokens` (including 32K/200K) to eliminate runaway overthinking
// cliffs unless the caller explicitly requests `reasoning_effort="xhigh"` (8,192) or passes
// `max_thinking_tokens` / `thinking_budget` / `thinking.budget_tokens`.
// Standalone SVG/HTML markup generation under 2K..6K caps reserves 90% (409 CoT at 4096) so
// complex SVGs always close cleanly with </svg> and finish_reason="stop".
inline int32_t compute_think_budget(int32_t max_new_tokens, int32_t max_thinking_tokens,
                                    const std::string* prompt_opt = nullptr) {
    if (max_thinking_tokens > 0) return max_thinking_tokens;
    const int32_t reserve_ans = (max_new_tokens <= 128)
        ? std::max<int32_t>(16, max_new_tokens / 3)
        : (max_new_tokens <= 1024)
            ? std::max<int32_t>(64, (max_new_tokens * 30) / 100)
            : (max_new_tokens <= 16384)
                ? std::max<int32_t>(384, (max_new_tokens * 30) / 100)
                : std::min<int32_t>(6144, max_new_tokens / 3);
    int32_t budget = std::min<int32_t>(2048, std::max<int32_t>(8, max_new_tokens - reserve_ans));
    if (prompt_opt && max_new_tokens >= 2048 && max_new_tokens <= 6144 && has_svg_markup_hint(*prompt_opt)) {
        budget = std::min<int32_t>(budget, max_new_tokens / 10);
    }
    return budget;
}

float* upload_fp32_full(const MappedTensor* mt, int32_t gpu_id, TieredMemoryManager& mem);
float* upload_fp32_slice(const MappedTensor* mt, size_t offset, size_t count,
                         int32_t gpu_id, TieredMemoryManager& mem);
half*  upload_bf16_rows_fp16(const MappedTensor* mt, size_t row0, size_t sub_rows, size_t cols,
                             int32_t gpu_id, TieredMemoryManager& mem);
half*  upload_bf16_cols_fp16(const MappedTensor* mt, size_t col0, size_t sub_cols,
                             size_t rows, size_t total_cols,
                             int32_t gpu_id, TieredMemoryManager& mem);
void   upload_split_kv_b_proj_i8(const MappedTensor* mt, size_t head_off, size_t H_loc,
                                 int32_t gpu_id, TieredMemoryManager& mem,
                                 const int8_t** out_knope_T_i8, const float** out_knope_T_sc,
                                 const int8_t** out_wv_i8, const float** out_wv_sc);

} // namespace tp4_detail
} // namespace huateng
