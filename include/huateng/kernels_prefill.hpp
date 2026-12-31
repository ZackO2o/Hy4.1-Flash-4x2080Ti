#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace huateng {
namespace cuda_ops {

// =============================================================================
// SM75 (TURING) TENSOR CORE BATCHED PREFILL & MULTI-TOKEN VERIFY KERNELS
//   - W8A8 INT8 Tensor Core GEMM (wmma 16x16x16 s8*s8->s32, 1,086 TOPS on 4x 2080 Ti!)
//   - W4A8 INT8 Tensor Core Grouped MoE (0-bit INT4->INT8 direct from existing TP4 slab!)
//   - FP8 Block-128 Hybrid-Accum TC GEMM (543 TFLOPS inner FP16 + outer FP32 per 128-blk!)
//   - FP16 TC GEMM & Tiled Flash-Latent-MLA Prefill Attention (Causal + SWA-512 + Sink!)
// =============================================================================

// Batched embed lookup for M tokens: h_embed_pinned[token_ids[m]] -> streams_4xD[m, 4, D]
void launch_batched_embed_to_ihc4(
    const half* embed_table, const int32_t* d_token_ids,
    float* streams_M4D, int32_t M, int32_t D, cudaStream_t stream);

// Multi-Token hc_fn-Shared Fused iHC pre_mix + RMSNorm + Per-Token INT8 Quant!
//   out_normed_MD_opt may be nullptr when FP16 normed activation is not needed.
void launch_batched_ihc_pre_rmsnorm_quant(
    const float* streams_M4D, const float* hc_fn_8x4D, const float* hc_base_8, const float* hc_scale_2,
    const float* rms_weight, float* out_h_post_M4, half* out_normed_MD_opt,
    int8_t* out_x_i8_MD, float* out_x_scales_M,
    int32_t M, int32_t D, float hc_eps, float rms_eps, cudaStream_t stream);

// Fused Post-RMSNorm + iHC Post-Add + Next Sublayer's Multi-Token iHC Pre + RMSNorm + INT8 Quant!
//   Eliminates 100.7 MB/call streams_M4D re-read + 8x hc_fn HBM traffic (~70 ms saved across 42 layers!)
void launch_batched_post_add_and_ihc_pre_quant(
    float* streams_M4D, const float* prev_h_post_M4, const float* branch_out_MD, const float* post_rms_w,
    const float* next_hc_fn_8x4D, const float* next_hc_base_8, const float* next_hc_scale_2,
    const float* next_rms_w, float* out_next_h_post_M4, half* out_normed_MD_opt,
    int8_t* out_x_i8_MD, float* out_x_scales_M,
    int32_t M, int32_t D, float hc_eps, float rms_eps, cudaStream_t stream);

// Pure-FP16 branch_out version with optional fused post-AR Rank-2 Uncensor projection!
void launch_batched_post_add_fp16_and_ihc_pre_quant(
    float* streams_M4D, const float* prev_h_post_M4, const half* branch_out_fp16_MD, const float* post_rms_w,
    const float* next_hc_fn_8x4D, const float* next_hc_base_8, const float* next_hc_scale_2,
    const float* next_rms_w, float* out_next_h_post_M4, half* out_normed_MD_opt,
    int8_t* out_x_i8_MD, float* out_x_scales_M,
    int32_t M, int32_t D, float hc_eps, float rms_eps, cudaStream_t stream,
    const float* unc_u_2D = nullptr, const float* unc_v_2D = nullptr,
    float unc_scale = 0.0f, const int32_t* d_unc_enabled = nullptr);

// Batched fused Sandwich RMSNorm + iHC Identity Post-Add for M tokens
void launch_batched_rmsnorm_ihc_post_add(
    float* streams_M4D, const float* h_post_M4, const float* branch_out_MD, const float* rms_weight,
    int32_t M, int32_t D, float rms_eps, cudaStream_t stream);

void launch_batched_rmsnorm_ihc_post_add_fp16(
    float* streams_M4D, const float* h_post_M4, const half* branch_out_fp16_MD, const float* rms_weight,
    int32_t M, int32_t D, float rms_eps, cudaStream_t stream);

// Batched RMSNorm FP32 -> FP16 [M, dim]
void launch_batched_rmsnorm_fp32_to_fp16(
    const float* x_MD, const float* weight, half* y_MD,
    int32_t M, int32_t dim, float eps, cudaStream_t stream);

// Fused RMSNorm FP32 -> Per-Token INT8 [M, dim] (eliminates q_a FP16 roundtrip + 42 quant launches!)
void launch_batched_rmsnorm_fp32_to_int8(
    const float* x_MD, const float* weight, int8_t* out_i8_MD, float* out_scales_M,
    int32_t M, int32_t dim, float eps, cudaStream_t stream);

// Fused W8A8 PTX m8n8k16 Shared Expert Gate+Up+ClampedSwiGLU+Per-Token INT8 Quant (1 kernel replaces 4!)
void launch_sm75_w8a8_shared_gate_up_swiglu_quant(
    const int8_t* X_i8, const float* x_scales,
    const int8_t* W_gate_i8, const float* S_gate,
    const int8_t* W_up_i8,   const float* S_up,
    int8_t* out_mid_i8, float* out_mid_scales,
    int32_t M, int32_t inter_local, int32_t K, float swiglu_limit, cudaStream_t stream);

struct PackedSeqDesc {
    int32_t B;
    int32_t off[16];
    int32_t len[16];
    int32_t slot[16];
    int32_t stride[16];
    int32_t tile_off[17];
    uint8_t use_uva[16];
};

// Batched KV_a norm + Interleaved RoPE on Q_rope[M, H, 64] & K_rope[M, 64] + Store KV[start_pos..start_pos+M-1]
// When is_swa && swa_linear_kv_opt != nullptr (e.g. M > 528): copies past [k_base, start_pos) from 528-ring into
// swa_linear_kv_opt, writes all M tokens linearly without wrap-overwrite, and updates the 528-ring tail for decode!
void launch_batched_kv_norm_mrope_store(
    const float* kv_a_M576, const float* kv_a_norm_w,
    half* q_buf_MH256, int32_t M, int32_t num_q_heads,
    half* kv_pool_576, int32_t start_pos, int32_t max_tokens, bool is_swa,
    float rope_theta, float rms_eps, cudaStream_t stream,
    half* swa_linear_kv_opt = nullptr, int32_t swa_window = 512);

void launch_batched_kv_norm_mrope_store_packed(
    const float* kv_a_M576, const float* kv_a_norm_w,
    half* q_buf_MH256, int32_t M_tot, int32_t num_q_heads,
    half* kv_vram_base, half* kv_uva_base, const PackedSeqDesc& desc,
    bool is_swa, float rope_theta, float rms_eps, cudaStream_t stream);

// Batched Sigmoid Top-16 Router for M tokens
void launch_batched_sigmoid_topk_router(
    const float* logits_ME, const float* expert_bias,
    int32_t* out_ids_MK, float* out_weights_MK,
    int32_t M, int32_t num_experts, int32_t topk, float scaling_factor, cudaStream_t stream);

// Batched SiLU(gate) * up clamped -> FP16 [M, N]
void launch_batched_silu_mul_clamped(
    const float* gate_MN, const float* up_MN, half* out_MN,
    int32_t M, int32_t N, float limit, cudaStream_t stream);

// Batched dynamic per-token symmetric FP16 -> INT8 quantization: X[M, K] -> X_i8[M, K], scales[M]
void launch_quant_fp16_to_int8_per_token(
    const half* x_fp16, int8_t* x_i8, float* x_scales,
    int32_t M, int32_t K, cudaStream_t stream);

// Batched dynamic per-token per-group-128 FP32 -> INT8 quantization for W4A8 MoE!
// X[M, K] -> X_i8[M, K], scales[M, K/128]
void launch_quant_fp32_to_int8_g128(
    const float* x_fp32, int8_t* x_i8, float* x_scales_g128,
    int32_t M, int32_t K, cudaStream_t stream);

// SM75 INT8 Tensor Core W8A8 GEMM (BM=128, BN=128, BK=64 -> 1,086 TOPS on 4x 2080 Ti!)
// Mode 0: write FP32 to Y_fp32 (with optional accumulate & out_stride/out_col0 for 2-way NVLink sharding!)
void launch_sm75_w8a8_imma_gemm(
    const int8_t* X_i8, const float* x_scales,
    const int8_t* W_i8, const float* w_scales,
    float* Y_fp32, int32_t M, int32_t N, int32_t K,
    bool accumulate, cudaStream_t stream,
    int32_t out_stride = 0, int32_t out_col0 = 0);

// Single-Grid Dual-Linear W8A8 INT8 TC GEMM (fuses Q_a+KV_a & Router+RDN for 2x fewer launches & L2 X reuse!)
void launch_sm75_w8a8_imma_dual_gemm(
    const int8_t* X_i8, const float* x_scales,
    const int8_t* W0_i8, const float* S0, float* Y0_fp32, int32_t N0, int32_t stride0, int32_t col0_0,
    const int8_t* W1_i8, const float* S1, float* Y1_fp32, int32_t N1, int32_t stride1, int32_t col0_1,
    int32_t M, int32_t K, cudaStream_t stream);

void launch_sm75_w8a8_imma_gemm_fp16(
    const int8_t* X_i8, const float* x_scales,
    const int8_t* W_i8, const float* w_scales,
    half* Y_fp16, int32_t M, int32_t N, int32_t K,
    bool sigmoid_mul_inplace, cudaStream_t stream,
    bool accumulate = false, int32_t out_stride = 0, int32_t out_col0 = 0);

// SM75 FP16 Tensor Core GEMM (strict FP32 accum): Y_fp32[M, N] = X_fp16[M, K] @ W_fp16[N, K]^T
//   Optional out_stride/out_col0 supports 2-way NVLink row-sharded FP16 Master Router!
void launch_sm75_fp16_tc_gemm(
    const half* X_fp16, const half* W_fp16, float* Y_fp32,
    int32_t M, int32_t N, int32_t K, bool accumulate, cudaStream_t stream,
    int32_t out_stride = 0, int32_t out_col0 = 0);

// SM75 Batched Absorbed Latent-MLA Prefill Attention (Causal + SWA-512 window + Learnable Sink!)
//   1) Q_lat[M, H, 512]  = (Q_nope[M, H, 192] * scale) @ W_knope_T[H, 512, 192]^T  (TC GEMM!)
//   2) C_out[M, H, 512]  = CausalOnlineSoftmax(Q_lat @ C_kv^T + Q_rope @ K_rope^T, sink) @ C_kv
//   3) Out[M, H, 256]    = C_out[M, H, 512] @ W_v[H, 256, 512]^T                   (TC GEMM!)
void launch_sm75_mla_prefill_attention(
    const half* q_all_MH256,
    const int8_t* w_knope_T_i8_H512x192,
    const float*  w_knope_T_sc_H512,
    const int8_t* w_v_i8_H256x512,
    const float*  w_v_sc_H256,
    const half* kv_pool_576,
    const float* sink_param_H,
    half* q_lat_MH512_scratch,
    half* c_out_MH512_scratch,
    half* out_all_MH256,
    int32_t M,
    int32_t H_loc,
    int32_t start_pos,
    int32_t max_tokens,
    bool is_swa,
    int32_t swa_window,
    float scale,
    cudaStream_t stream,
    int32_t scratch_max_m = 0,
    int32_t kv_linear_base = -1,
    void* c_kv_i8_scratch_opt = nullptr);

void launch_sm75_mla_prefill_attention_packed(
    const half* q_all_MH256,
    const int8_t* w_knope_T_i8_H512x192,
    const float*  w_knope_T_sc_H512,
    const int8_t* w_v_i8_H256x512,
    const float*  w_v_sc_H256,
    const half* kv_vram_base,
    const half* kv_uva_base,
    const PackedSeqDesc& desc,
    const float* sink_param_H,
    half* q_lat_MH512_scratch,
    half* c_out_MH512_scratch,
    half* out_all_MH256,
    int32_t M_tot,
    int32_t H_loc,
    bool is_swa,
    int32_t swa_window,
    float scale,
    cudaStream_t stream);

void launch_gather_packed_tail_states(
    const float* pf_streams_M4D, float* sp_streams_B4D,
    const PackedSeqDesc& desc, int32_t D, cudaStream_t stream);

void launch_scatter_packed_anchor_h(
    const half* normed_BD, half* batch_anchor_h,
    const PackedSeqDesc& desc, int32_t D, cudaStream_t stream);

// SM75 W4A8 INT8 TENSOR CORE GROUPED LATENT-MOE PREFILL (1,086 TOPS on 4x 2080 Ti!)
// Reads DIRECTLY from our existing Intra-Expert TP=4 VRAM slab (0 extra VRAM, 0 router skew!)
struct MoePrefillWorkspace {
    int32_t* counts = nullptr;            // [512]
    int32_t* offsets = nullptr;           // [513]
    int32_t* cursors = nullptr;           // [512]
    int32_t* sorted_tok = nullptr;        // [M_max * 16]
    float*   sorted_wt = nullptr;         // [M_max * 16]
    int32_t* tile_expert = nullptr;       // [M_max * 16 + 512]
    int32_t* tile_start = nullptr;        // [M_max * 16 + 512]
    int32_t* tile_len = nullptr;          // [M_max * 16 + 512]
    int32_t* d_num_tiles = nullptr;       // [1]
    int8_t*  x_lat_i8 = nullptr;          // [M_max * 1536]
    float*   x_lat_scales = nullptr;      // [M_max * 12]
    half*    mid_sorted_fp16 = nullptr;   // [M_max * 16 * 384] FP16 for BM=64 W4A8 MoE!
    int8_t*  mid_sorted_i8 = nullptr;     // [M_max * 16 * 384]
    float*   mid_sorted_scales = nullptr; // [M_max * 16 * 3]
    half*    down_sorted_fp16 = nullptr;  // [M_max * 16 * 1536] Zero-atomic coalesced Down output!
    int32_t* tok_slot_map = nullptr;      // [M_max * 16] maps (tok, k) -> sorted row index!
    void*    det_down_scratch = nullptr;  // Zero-VRAM alias of dead mlp_gate (>=27 MiB @1K, >=54 MiB @>=2K)
    int32_t  det_down_max_m = 0;          // Max M fitting [M*16, 1536] FP16 zero-atomic deterministic gather
};

void launch_sm75_w4a8_grouped_moe_prefill(
    const uint8_t* vram_slab_base, size_t bytes_per_shard, int32_t layer_slot_offset,
    const int32_t* d_topk_ids_M16, const float* d_topk_weights_M16,
    const float* x_latent_fp32_M1536, float* y_latent_partial_M1536,
    MoePrefillWorkspace& ws,
    int32_t M, int32_t num_experts, int32_t topk,
    int32_t dim, int32_t inter_local, float swiglu_limit, cudaStream_t stream,
    const uint8_t* const* expert_ptrs = nullptr,
    uint8_t* touched_layer = nullptr);

} // namespace cuda_ops
} // namespace huateng
