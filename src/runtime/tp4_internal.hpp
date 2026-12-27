#pragma once

#include <algorithm>
#include <cuda_fp16.h>
#include <cstdint>

#include "huateng/loader.hpp"
#include "huateng/memory_tier.hpp"

namespace huateng {
namespace tp4_detail {

// Single source of truth for proportional thinking budget (shared by solo & continuous batcher).
// Reserves ~30% for the final answer (2,868 CoT at 4096; 5,735 CoT at 8192); long SVG/HTML
// artifacts double-drafted inside <think> are capped early at max_new_tokens/4 via
// `is_drafting_long_artifact_in_think` so neither deep math proofs nor 4K SVGs truncate!
inline int32_t compute_think_budget(int32_t max_new_tokens, int32_t max_thinking_tokens) {
    if (max_thinking_tokens > 0) return max_thinking_tokens;
    const int32_t reserve_ans = (max_new_tokens <= 128)
        ? std::max<int32_t>(16, max_new_tokens / 3)
        : (max_new_tokens <= 1024)
            ? std::max<int32_t>(64, (max_new_tokens * 30) / 100)
            : (max_new_tokens <= 16384)
                ? std::max<int32_t>(384, (max_new_tokens * 30) / 100)
                : std::min<int32_t>(6144, max_new_tokens / 3);
    return std::min<int32_t>(32768, std::max<int32_t>(8, max_new_tokens - reserve_ans));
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
