#pragma once

#include <cuda_fp16.h>
#include <cstdint>

#include "huateng/loader.hpp"
#include "huateng/memory_tier.hpp"

namespace huateng {
namespace tp4_detail {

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
