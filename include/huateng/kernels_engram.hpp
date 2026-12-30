#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace huateng {
namespace cuda_ops {

// Native Zero-VRAM-Table TP=4 Engram Layer Kernels (layers 1, 11, 21, 31 — 63.5B params!)
//   Replicated value_proj[3072,1536] eliminates all 4 cross-socket 3072-float main_sig AllReduces!
//   1. sm75_engram_value_and_key_stats:
//      - Adds bias[0..3071] to full replicated v_full[3072], computes exact local FP32
//        main_sig[3072] = pre_gamma * RMSNorm(v_full) directly in-place (0 extra kernel, 0 main_sig AR!)
//      - Adds bias[3072..6143] to TP=4 k_loc[4*768], computes full-D RMSNorm(streams[s]),
//        and emits 8 floats (2 x float4 = 32B aligned) per token: [k_sq_loc[0..3], kq_dot_loc[0..3]].
void launch_sm75_engram_value_and_key_stats(
    float* vk_out_M6144,
    const float* vk_bias_6144,
    const float* pre_gamma_3072,
    const float* streams_M4D,
    const float* norm_key_w_4x768,
    const float* norm_query_w_4x3072,
    float* main_sig_M3072,
    float* stats_M8,
    int32_t M,
    int32_t rank,
    float rms_eps,
    cudaStream_t stream,
    int32_t key_d_loc = 768);

//   2. sm75_engram_gate_add_ihc4: computes signed-sqrt-sigmoid gates from reduced stats_M8[M, 8]
//      ([k_sq[0..3], kq_dot[0..3]]) and adds (gate[s] + hc_scales[s]) * main_sig into streams_M4D[M, 4, 3072].
void launch_sm75_engram_gate_add_ihc4(
    float* streams_M4D,
    const float* main_sig_M3072,
    const float* stats_M8,
    const float* hc_scales_4x3072,
    const uint8_t* mask_M_opt,
    int32_t M,
    float rms_eps,
    cudaStream_t stream);

} // namespace cuda_ops
} // namespace huateng
