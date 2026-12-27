#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "huateng/mailbox.hpp"
#include "huateng/types.hpp"

namespace huateng {
namespace cuda_ops {

// -----------------------------------------------------------------------------
// 1. SM75 (Turing) Fused Dequantize-GEMV / GEMM Kernels (Strict FP32 Accum)
// -----------------------------------------------------------------------------

// W4A16 Group-128 Symmetric INT4 GEMV (Hy4.1-flash-INT4 LatentMoE experts)
// W_packed: [N, K/8] uint32 (8x signed/shifted 4-bit nibbles), scales: [N, K/128] half
// x: [K] half (or float), y: [N] float (accumulated with optional beta scale)
void launch_sm75_int4_g128_gemv(
    const uint32_t* W_packed,
    const half* scales,
    const half* x,
    float* y,
    int32_t N,
    int32_t K,
    float alpha,
    bool accumulate,
    cudaStream_t stream);

// Fused SwiGLU LatentMoE Expert on GPU (single hot expert in INT4_G128):
//   gate = x @ W_gate^T, up = x @ W_up^T
//   act  = clamp(silu(gate) * up, -swiglu_limit, +swiglu_limit)   [swiglu_limit = 10.0 in Hy4.1-flash!]
//   out += router_weight * (act @ W_down^T)
void launch_sm75_latent_expert_int4(
    const uint32_t* W_gate, const half* S_gate,
    const uint32_t* W_up,   const half* S_up,
    const uint32_t* W_down, const half* S_down,
    const half* x_latent,   // [1536]
    half* scratch_mid,      // [1536]
    float* y_latent_accum,  // [1536] FP32 atomic/sequential accum
    int32_t dim,            // 1536
    int32_t inter_dim,      // 1536
    float router_weight,
    float swiglu_limit,
    cudaStream_t stream);

// Zero-Sync Batched 16-Expert LatentMoE on GPU (2 launches/layer, ZERO host sync!)
void launch_sm75_batched_latent_moe_int4(
    const uint8_t* vram_slab_base, size_t bytes_per_expert,
    const int32_t* d_hot_slot_map, const int32_t* d_topk_ids, const float* d_topk_weights,
    const half* x_latent, half* mid_batched_16xI, float* y_latent_out,
    int32_t dim, int32_t inter_dim, int32_t topk, float swiglu_limit, cudaStream_t stream);

// EP=4 Parallel Active-Expert SM75 Kernel (each GPU runs only its owned [expert_begin, expert_end) slice!)
void launch_sm75_ep4_latent_moe_int4(
    const uint8_t* vram_slab_base, size_t bytes_per_expert,
    const int32_t* d_local_slot_map, const int32_t* d_topk_ids, const float* d_topk_weights,
    int32_t expert_begin, int32_t expert_end,
    const half* x_latent, half* mid_batched_16xI, float* y_latent_partial,
    int32_t dim, int32_t inter_dim, int32_t topk, float swiglu_limit, cudaStream_t stream);

// Intra-Expert TP=4 SM75 LatentMoE Kernel (ZERO router imbalance: every GPU runs 384/1536 of ALL 16 active experts!)
//   slab holds 20,992 shards of 912,384 bytes each: [W_gate(384x1536), S_gate, W_up(384x1536), S_up, W_down(1536x384), S_down]
void launch_sm75_tp4_latent_moe_int4(
    const uint8_t* vram_slab_base, size_t bytes_per_shard,
    int32_t layer_slot_offset, const int32_t* d_topk_ids, const float* d_topk_weights,
    const half* x_latent, half* mid_local_16x384, float* y_latent_partial,
    int32_t dim, int32_t inter_local, int32_t topk, float swiglu_limit, cudaStream_t stream);

// 0-ULP Cert-INT8 Per-Row GEMV (2x faster, 50% VRAM, 0-ULP on BF16/FP8 weights!)
void launch_sm75_cert_int8_gemv(
    const int8_t* W_i8, const float* row_scales, const half* x, float* y,
    int32_t N, int32_t K, cudaStream_t stream);

// Fused Cert-INT8 GEMV writing FP16 directly (for q_b_proj decode!)
void launch_sm75_cert_int8_gemv_fp16(
    const int8_t* W_i8, const float* row_scales, const half* x, half* y_fp16,
    int32_t N, int32_t K, cudaStream_t stream);

// Fused Cert-INT8 GEMV + Sigmoid in-place gate multiply on attn_out (for linear_gate decode!)
void launch_sm75_cert_int8_sigmoid_gate_mul(
    const int8_t* W_i8, const float* row_scales, const half* x, half* attn_inout,
    int32_t N, int32_t K, cudaStream_t stream);

// 0-ULP Cert-INT8 Per-Row GEMV taking FP32 input x (supports accumulate=true for 1-AllReduce fused MLP!)
void launch_sm75_cert_int8_fp32x_gemv(
    const int8_t* W_i8, const float* row_scales, const float* x, float* y,
    int32_t N, int32_t K, float alpha, bool accumulate, cudaStream_t stream);

// Fused FP16 Gate+Up+Clamped-SwiGLU GEMV (eliminates 2 extra global passes for Shared & L0 Dense MLP!)
void launch_sm75_fp16_gate_up_swiglu(
    const half* W_gate, const half* W_up, const half* x, half* mid_out,
    int32_t N, int32_t K, float swiglu_limit, cudaStream_t stream);

// Native FP16/BF16 GEMV (for 100% lossless full-weight Hy4.1-flash BF16->FP16 path)
void launch_sm75_fp16_gemv(
    const half* W,
    const half* x,
    float* y,
    int32_t N,
    int32_t K,
    float alpha,
    bool accumulate,
    cudaStream_t stream);

// Native FP16-weight x FP32-input GEMV (strict FP32 accum, zero FP16 input truncation -> enables 1-AllReduce fused MLP!)
void launch_sm75_fp16w_fp32x_gemv(
    const half* W,
    const float* x,
    float* y,
    int32_t N,
    int32_t K,
    float alpha,
    bool accumulate,
    cudaStream_t stream);

// Block-128x128 FP8 (E4M3) -> FP32 register-dequantized GEMV (128-bit uint4 loads, zero bank conflicts!)
void launch_sm75_fp8_b128_gemv(
    const uint8_t* W_fp8,
    const float* block_scales, // [ceil(N/128), ceil(K/128)]
    const half* x,
    float* y,
    int32_t N,
    int32_t K,
    cudaStream_t stream);

// Fused FP8 B128 GEMV writing FP16 directly (eliminates fp32_to_fp16 launch for q_b_proj!)
void launch_sm75_fp8_b128_gemv_fp16(
    const uint8_t* W_fp8, const float* block_scales, const half* x, half* y_fp16,
    int32_t N, int32_t K, cudaStream_t stream);

// Fused FP8 B128 GEMV + Sigmoid in-place gate multiply on attn_out (eliminates linear_gate temp & sigmoid kernel!)
void launch_sm75_fp8_b128_sigmoid_gate_mul(
    const uint8_t* W_fp8, const float* block_scales, const half* x, half* attn_inout,
    int32_t N, int32_t K, cudaStream_t stream);

// -----------------------------------------------------------------------------
// 2. iHC 4-Stream Residual Mixing, Sandwich RMSNorm, Router Sigmoid Top-K
// -----------------------------------------------------------------------------

// RMSNorm in strict FP32 accumulation (outputs FP16)
void launch_rmsnorm_fp32_to_fp16(
    const float* x,
    const float* weight,
    half* y,
    int32_t dim,
    float eps,
    cudaStream_t stream);

// Single-Pass iHC (4-stream Identity Hyper-Connections) pre-mix & post-update
// streams: [4, D] FP32; H_pre: [4] FP32; produces single mixed input [D] FP32
void launch_ihc_pre_mix(
    const float* streams_4xD,
    const float* h_pre_4,
    float* out_D,
    int32_t D,
    cudaStream_t stream);

// updates streams[s, d] = sum_k(H_res[s,k] * streams[k,d]) + H_post[s] * branch_out[d]
void launch_ihc_post_update(
    float* streams_4xD,
    const float* h_res_4x4,
    const float* h_post_4,
    const float* branch_out_D,
    int32_t D,
    cudaStream_t stream);

// Hy4.1-flash Sigmoid Router with Expert Bias + Top-16 Normalization + Scaling (3.998)
void launch_sigmoid_topk_router(
    const float* logits,          // [512]
    const float* expert_bias,     // [512]
    int32_t* out_expert_ids,      // [16]
    float* out_expert_weights,    // [16]
    int32_t num_experts,          // 512
    int32_t topk,                 // 16
    float scaling_factor,         // 3.998f
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// 3. SM75 Hybrid Attention (MLA + SWA-512 + Interleaved MRoPE + Learnable Sink)
// -----------------------------------------------------------------------------

// Interleaved MRoPE in-place on rope slice [num_heads, 64]
void launch_interleaved_mrope(
    half* q_rope,
    half* k_rope,
    int32_t num_q_heads,
    int32_t num_k_heads,
    int32_t rope_dim,             // 64
    int32_t position,
    float rope_theta,
    cudaStream_t stream);

// SM75 FP32-accumulated Online-Softmax Decode Attention with Learnable Sink
// Supports both SWA (seq_len <= 512) and Sparse MLA (selected_indices[0..num_active-1])
void launch_sm75_decode_attn(
    const half* q,                // [num_heads, qk_dim]
    const half* k_cache,          // [cache_len, qk_dim] (or gathered)
    const half* v_cache,          // [cache_len, v_dim]
    const int32_t* sparse_idx,    // nullptr for dense SWA, else [num_active]
    const float* sink_param,      // [num_heads] learnable attention sink logits
    half* out,                    // [num_heads, v_dim]
    int32_t num_heads,
    int32_t qk_dim,
    int32_t v_dim,
    int32_t num_active,
    float scale,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// 4. Lock-Free Pinned-Memory Mailbox GPU Sync Kernels
// -----------------------------------------------------------------------------

// Writes latent input + cold expert task list to pinned MailboxSlot and rings CPU doorbell
void launch_mailbox_dispatch(
    MailboxSlot* pinned_slot,
    const half* latent_in_gpu,
    const int32_t* cold_ids_gpu,
    const float* cold_weights_gpu,
    int32_t layer_id,
    int32_t num_tokens,
    int32_t num_cold_tasks,
    int32_t latent_dim,
    cudaStream_t stream);

// Spin-waits on done_epoch inside CUDA stream and reduces CPU cold output onto GPU accumulator
void launch_mailbox_wait_reduce(
    MailboxSlot* pinned_slot,
    float* gpu_latent_accum,
    int32_t num_tokens,
    int32_t latent_dim,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// 5. Extra Hy4.1-flash Backbone Ops (Embed->iHC4, Dynamic iHC, Gated MLA, Sampler)
// -----------------------------------------------------------------------------
void launch_embed_lookup_to_ihc4(const half* embed_table, int32_t token_id,
                                 float* streams_4xD, int32_t D, cudaStream_t stream);

void launch_embed_lookup_to_ihc4_indirect(const half* embed_table, const int32_t* d_token_id,
                                          float* streams_4xD, int32_t D, cudaStream_t stream);

void launch_ihc_dynamic_coeff(const float* streams_4xD, const float* hc_fn_8x4D,
                              const float* hc_base_8, const float* hc_scale_2,
                              float* out_h_pre_4, float* out_h_post_4,
                              int32_t D, float hc_eps, cudaStream_t stream);

void launch_ihc_identity_post_add(float* streams_4xD, const float* h_post_4,
                                  const float* branch_out_D, int32_t D, cudaStream_t stream);

// Fused iHC dynamic_coeff (64-CTA multi-SM!) + pre_mix + RMSNorm(FP32->FP16) (~4 us vs 25 us!)
void launch_fused_ihc_pre_rmsnorm(
    const float* streams_4xD, const float* hc_fn_8x4D, const float* hc_base_8, const float* hc_scale_2,
    const float* rms_weight, float* hc_scratch_72, float* out_h_post_4, half* out_normed_fp16,
    int32_t D, float hc_eps, float rms_eps, cudaStream_t stream);

// Fused Sandwich RMSNorm + iHC Identity Post-Add: replaces 2 kernels with 1! (-84 launches/tok)
void launch_fused_rmsnorm_ihc_post_add(
    float* streams_4xD, const float* h_post_4, const float* branch_out_D, const float* rms_weight,
    int32_t D, float rms_eps, cudaStream_t stream);

// Fused KV_a RMSNorm + RoPE(Q_rope, K_rope) + Store Latent KV[576]: replaces 4 kernels with 1! (-126 launches/tok)
void launch_fused_kv_norm_mrope_store(
    const float* kv_a_fp32, const float* kv_a_norm_w,
    half* q_buf, int32_t num_q_heads,
    half* kv_pool_576, const int32_t* d_pos, int32_t max_tokens, bool is_swa,
    float rope_theta, float rms_eps, cudaStream_t stream,
    const int32_t* d_rope_delta = nullptr,
    const int32_t* d_hot_kv_i8 = nullptr);

void launch_fp32_to_fp16(const float* src, half* dst, int32_t n, cudaStream_t stream);

void launch_rmsnorm_fp32_inplace(float* x, const float* weight, int32_t dim, float eps, cudaStream_t stream);

void launch_interleaved_mrope_strided(
    half* q_rope_base, int32_t q_head_stride, int32_t num_q_heads,
    half* k_rope, int32_t rope_dim, int32_t position, float rope_theta, cudaStream_t stream);

void launch_interleaved_mrope_strided_indirect(
    half* q_rope_base, int32_t q_head_stride, int32_t num_q_heads,
    half* k_rope, int32_t rope_dim, const int32_t* d_pos, float rope_theta, cudaStream_t stream);

void launch_silu_mul_clamped(const float* gate, const float* up, half* out,
                             int32_t n, float limit, cudaStream_t stream);

void launch_elementwise_sigmoid_gate(half* attn_out, const float* gate_logits,
                                     int32_t n, cudaStream_t stream);

void launch_vec_add_inplace(float* dst, const float* src, int32_t n, cudaStream_t stream);

void launch_argmax_fp32(const float* logits, int32_t vocab_size, int32_t* out_id, cudaStream_t stream);

// -----------------------------------------------------------------------------
// 6. Absorbed Latent-MLA Decode, hc_head Collapse, and Engram Gated Injection
// -----------------------------------------------------------------------------
void launch_mla_store_latent_kv(const half* c_kv_512, const half* k_rope_64,
                                half* kv_pool_576, int32_t write_pos, cudaStream_t stream);

void launch_mla_store_latent_kv_indirect(const half* c_kv_512, const half* k_rope_64,
                                         half* kv_pool_576, const int32_t* d_pos,
                                         int32_t max_tokens, bool is_swa, cudaStream_t stream);

void launch_sm75_mla_absorbed_decode(
    const half* q_all, const half* kv_b_proj, const half* kv_pool_576,
    const int32_t* sparse_idx, const float* sink_param, half* out_all,
    int32_t num_heads, int32_t num_active, float scale, cudaStream_t stream);

void launch_sm75_mla_absorbed_decode_indirect(
    const half* q_all, const half* kv_b_proj, const half* kv_pool_576,
    const int32_t* sparse_idx, const float* sink_param, half* out_all,
    int32_t num_heads, const int32_t* d_pos, int32_t max_tokens, float scale, cudaStream_t stream);

// 100%-SM-Saturated 3-Step Absorbed MLA Decode (Cert-INT8 w_knope_T & w_v: 2x faster & +141 MiB/GPU!)
//   w_knope_T_i8: [H_loc, 512, 192] Cert-INT8 + w_knope_T_sc: [H_loc, 512] FP32
//   w_v_i8:       [H_loc, 256, 512] Cert-INT8 + w_v_sc:       [H_loc, 256] FP32
//   q_lat_buf: [H_loc, 512] FP32 scratch; c_out_buf: [H_loc, 512] FP32 scratch
void launch_sm75_mla_absorbed_decode_fast(
    const half* q_all,
    const int8_t* w_knope_T_i8,
    const float*  w_knope_T_sc,
    const int8_t* w_v_i8,
    const float*  w_v_sc,
    const half* kv_pool_576,
    const int32_t* sparse_idx,
    const float* sink_param,
    float* q_lat_buf,
    float* c_out_buf,
    half* out_all,
    int32_t num_heads,
    const int32_t* d_pos,
    int32_t max_tokens,
    float scale,
    cudaStream_t stream,
    const int32_t* d_num_sparse_opt = nullptr,
    const int32_t* d_hot_kv_i8 = nullptr,
    const int8_t*  linear_gate_i8_opt = nullptr,
    const float*   linear_gate_sc_opt = nullptr,
    const int8_t*  x_i8_D_opt = nullptr,
    const float*   x_sc_G_opt = nullptr,
    int32_t        gate_K = 0);

void launch_hc_head_collapse(
    const float* streams_4xD, const float* hc_head_fn_4x4D,
    const float* hc_head_base_4, const float* hc_head_scale_1,
    float* out_D, int32_t D, float eps, cudaStream_t stream);

void launch_engram_gated_inject(
    float* streams_4xD, const float* engram_value_D,
    const float* pre_gamma_D, const float* hc_scale_s_D,
    int32_t stream_idx, float gate_scalar, int32_t D, cudaStream_t stream);

} // namespace cuda_ops
} // namespace huateng
