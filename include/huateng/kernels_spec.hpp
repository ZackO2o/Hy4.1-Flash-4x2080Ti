#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace huateng {
namespace cuda_ops {

// =============================================================================
// ULTRA-FAST SMALL-BATCH (M = 1..8) REGISTER-TILED VERIFY & DFLY2.1 KERNELS
//   - Loads every weight ONCE from GDDR6 and multiplies against all M<=8 tokens in registers!
//   - Deduplicated MoE: loads each unique active expert ONCE for all tokens routed to it!
//   - Stateless Counter-Based Gumbel-Max for 100% lossless TVD=0 speculative sampling at T>0!
// =============================================================================

static constexpr int32_t HT_SPEC_MAX_M = 32;

// Fast per-token FP16/FP32 -> INT8 quantization for M <= 8 (< 1.5 us!)
void launch_quant_fp16_to_i8_smallM(
    const half* X_fp16_MK, int8_t* X_i8_MK, float* X_sc_M,
    int32_t M, int32_t K, cudaStream_t stream);

void launch_quant_fp32_to_i8_smallM(
    const float* X_fp32_MK, int8_t* X_i8_MK, float* X_sc_M,
    int32_t M, int32_t K, cudaStream_t stream);

// SM75 Hardware __dp4a Small-Batch (M <= 8) Cert-INT8 GEMM (480-576 GB/s sustained!)
//   Mode 0: FP32 out (with optional accumulate)
//   Mode 1: FP16 out
//   Mode 2: Y_fp16[m, row] *= sigmoid(val) in-place
void launch_sm75_dp4a_gemm_smallM(
    const int8_t* W_i8, const float* W_sc,
    const int8_t* X_i8_MK, const float* X_sc_M,
    float* Y_fp32_MN, half* Y_fp16_MN,
    int32_t M, int32_t N, int32_t K,
    int32_t mode, bool accumulate, cudaStream_t stream);

// SM75 Hardware Group-128 __dp4a Small-Batch (M <= 8) Fused Gate+Up+ClampedSwiGLU (550+ GB/s!)
void launch_sm75_dp4a_gate_up_swiglu_smallM(
    const int8_t* W_gate_i8, const float* S_gate,
    const int8_t* W_up_i8,   const float* S_up,
    const int8_t* X_i8_MK,   const float* X_sc_MG,
    half* mid_MN,
    int32_t M, int32_t N, int32_t K, float swiglu_limit, cudaStream_t stream);

// Register-tiled Small-Batch (M <= 8) Cert-INT8 GEMM (FP16 activation exact fallback)
//   Mode 0: FP32 out (with optional accumulate)
//   Mode 1: FP16 out
//   Mode 2: Y_fp16[m, row] *= sigmoid(acc[m]) in-place
void launch_sm75_cert_int8_gemm_smallM(
    const int8_t* W_i8, const float* row_scales,
    const half* X_fp16_MK, float* Y_fp32_MN, half* Y_fp16_MN,
    int32_t M, int32_t N, int32_t K,
    int32_t mode, bool accumulate, cudaStream_t stream);

// Register-tiled Small-Batch (M <= 8) Cert-INT8 GEMM taking FP32 input X (for fused 1-AllReduce routed_up!)
void launch_sm75_cert_int8_fp32x_gemm_smallM(
    const int8_t* W_i8, const float* row_scales,
    const float* X_fp32_MK, float* Y_fp32_MN,
    int32_t M, int32_t N, int32_t K,
    bool accumulate, cudaStream_t stream);

// Register-tiled Small-Batch (M <= 8) Fused FP16 Gate+Up+ClampedSwiGLU & Down
void launch_sm75_fp16_gate_up_swiglu_smallM(
    const half* W_gate, const half* W_up, const half* X_fp16_MK, half* mid_MN,
    int32_t M, int32_t N, int32_t K, float swiglu_limit, cudaStream_t stream);

void launch_sm75_fp16_gemm_smallM(
    const half* W_fp16, const half* X_fp16_MK, float* Y_fp32_MN,
    int32_t M, int32_t N, int32_t K, bool accumulate, cudaStream_t stream);

// Register-tiled Small-Batch (M <= 8) Cert-INT8 Fused Gate+Up+ClampedSwiGLU (for DFly2.1 5-layer Dense MLP!)
void launch_sm75_cert_int8_gate_up_swiglu_smallM(
    const int8_t* W_gate_i8, const float* S_gate,
    const int8_t* W_up_i8,   const float* S_up,
    const half* X_fp16_MK, half* mid_MN,
    int32_t M, int32_t N, int32_t K, float swiglu_limit, cudaStream_t stream);

// Small-Batch (M <= 8) Causal Absorbed Latent-MLA Verify Attention (100%-SM-saturated 3-step!)
//   Optionally attends to target kv_pool[0..prefix_len-1] + draft_kv_tail[0..M-1] (for DFly2.1!)
void launch_sm75_mla_verify_smallM(
    const half* q_all_MH256,
    const int8_t* w_knope_T_i8_H512x192,
    const float*  w_knope_T_sc_H512,
    const int8_t* w_v_i8_H256x512,
    const float*  w_v_sc_H256,
    const half* kv_pool_576,
    const half* draft_kv_tail_M576, // nullptr for target verify; non-null for DFly2.1!
    const float* sink_param_H,
    float* q_lat_MH512_scratch,
    float* c_out_MH512_scratch,
    half* out_all_MH256,
    int32_t M, int32_t H_loc,
    int32_t start_pos, int32_t max_tokens, bool is_swa, int32_t swa_window,
    float scale, cudaStream_t stream);

// Indirect-pos versions (100% Static CUDA Graph capturable! Optional tree pos/mask + rope_delta + hot_kv_i8!)
void launch_batched_kv_norm_mrope_store_indirect(
    const float* kv_a_M576, const float* kv_a_norm_w, half* q_buf_MH256,
    int32_t M, int32_t num_q_heads, half* kv_pool_576,
    const int32_t* d_start_pos, int32_t max_tokens, bool is_swa,
    float rope_theta, float rms_eps, cudaStream_t stream,
    const int32_t* d_tree_pos_off = nullptr, const uint8_t* d_use_tree = nullptr,
    const int32_t* d_rope_delta = nullptr, const int32_t* d_hot_kv_i8 = nullptr);

void launch_sm75_mla_verify_smallM_indirect(
    const half* q_all_MH256,
    const int8_t* w_knope_T_i8_H512x192, const float* w_knope_T_sc_H512,
    const int8_t* w_v_i8_H256x512, const float* w_v_sc_H256,
    const half* kv_pool_576, const half* draft_kv_tail_M576, const float* sink_param_H,
    float* q_lat_MH512_scratch, float* c_out_MH512_scratch, half* out_all_MH256,
    int32_t M, int32_t H_loc,
    const int32_t* d_start_pos, int32_t max_tokens, bool is_swa, int32_t swa_window,
    float scale, cudaStream_t stream,
    const int32_t* d_tree_pos_off = nullptr, const uint16_t* d_tree_mask = nullptr,
    const uint8_t* d_use_tree = nullptr, const int32_t* d_hot_kv_i8 = nullptr,
    const int8_t* linear_gate_i8_opt = nullptr, const float* linear_gate_sc_opt = nullptr,
    const int8_t* x_i8_MK_opt = nullptr, const float* x_sc_MG_opt = nullptr, int32_t gate_K = 0,
    float* mla_split_co_opt = nullptr, float* mla_split_ml_opt = nullptr);

// Single-launch <6us 42-layer KV path compaction (supports both FP16 & Hybrid-INT8 Hot-VRAM!)
void launch_compact_tree_kv_path(
    half* const* d_kv_ptrs, const int32_t* d_caps, const uint8_t* d_is_swa,
    int32_t num_layers, int32_t start_pos, const int32_t* d_path_slots, int32_t path_len,
    cudaStream_t stream, int32_t hot_kv_i8 = 0);

// Fast single/pair-CTA Top-4 local logit extractor (<12 us) + optional exact local sum_exp!
void launch_local_topk4_single(
    const float* local_logits_V, int32_t local_vocab, int32_t vocab_offset,
    int32_t abs_pos, float temperature, uint64_t seed,
    float* out_val4, int32_t* out_idx4, cudaStream_t stream,
    float* out_sum_exp_opt = nullptr);

void launch_local_topk4_pair(
    const float* local_logits_2V, int32_t local_vocab, int32_t vocab_offset,
    int32_t abs_pos, float temperature, uint64_t seed,
    float* out_val2x4, int32_t* out_idx2x4, cudaStream_t stream,
    float* out_sum_exp2_opt = nullptr);

// Continuous Batching Multi-Seq (B = 1..16 independent sequences with per-seq pos & Dual-Tier Exact FP16 KV!)
//   - When d_slot_in_uva_B != nullptr && d_slot_in_uva_B[b] != 0 && !is_swa: reads/writes NUMA-pinned UVA pool
//     with dynamic stride (*d_uva_stride_opt: 4096 for C<=16, 8192 for C<=8 long-context bursts)!
//   - Otherwise reads/writes GDDR6 VRAM pool with dynamic stride (*d_vram_stride_opt: 1024 for C<=8, 512 for C>8)!
void launch_multiseq_kv_norm_mrope_store(
    const float* kv_a_B576, const float* kv_a_norm_w, half* q_buf_BH256,
    int32_t B, int32_t num_q_heads, half* kv_pool_576,
    const int32_t* d_pos_B, const int32_t* d_slot_B, int32_t slot_stride,
    bool is_swa, float rope_theta, float rms_eps, cudaStream_t stream,
    half* kv_uva_opt = nullptr, const uint8_t* d_slot_in_uva_B = nullptr,
    const int32_t* d_vram_stride_opt = nullptr, int32_t uva_stride = 4096,
    const int32_t* d_uva_stride_opt = nullptr);

void launch_sm75_mla_decode_multiseq(
    const half* q_all_BH256,
    const int8_t* w_knope_T_i8_H512x192, const float* w_knope_T_sc_H512,
    const int8_t* w_v_i8_H256x512, const float* w_v_sc_H256,
    const half* kv_pool_576, const float* sink_param_H,
    float* q_lat_BH512_scratch, float* c_out_BH512_scratch, half* out_all_BH256,
    int32_t B, int32_t H_loc,
    const int32_t* d_pos_B, const int32_t* d_slot_B, int32_t slot_stride,
    bool is_swa, int32_t swa_window, float scale, cudaStream_t stream,
    const half* kv_uva_opt = nullptr, const uint8_t* d_slot_in_uva_B = nullptr,
    const int32_t* d_vram_stride_opt = nullptr, int32_t uva_stride = 4096,
    const int32_t* d_uva_stride_opt = nullptr,
    const half* draft_kv_tail_B576 = nullptr,
    const int8_t* linear_gate_i8_opt = nullptr, const float* linear_gate_sc_opt = nullptr,
    const int8_t* x_i8_MK_opt = nullptr, const float* x_sc_MG_opt = nullptr, int32_t gate_K = 0);

// Multi-Sequence Batched DFly2.1 K=1 Drafter Helpers (C = 2..8 concurrent users!)
void launch_dfly_mtp_fusion_batch_fp16h(
    const half* embed_table, const int32_t* d_tok_ids_B,
    const half* batch_anchor_h_16xD, const int32_t* d_slot_B,
    const float* enorm_w, const float* hnorm_w,
    const int8_t* eh_proj_i8, const float* eh_proj_scales,
    const float* mtp_gate,
    half* concat_B6144_scratch, float* out_h_BD,
    int32_t B, int32_t D, float rms_eps, int32_t fuse_mode, cudaStream_t stream);

void launch_dfly_kv_norm_mrope_tail_multiseq(
    const float* kv_a_B576, const float* kv_a_norm_w, half* q_buf_BH256,
    int32_t B, int32_t num_q_heads, half* draft_kv_tail_B576,
    const int32_t* d_pos_B, float rope_theta, float rms_eps, cudaStream_t stream);

void launch_copy_fp16_rows_indexed(
    const half* src_rows, half* dst_rows,
    const int32_t* d_src_idx, const int32_t* d_dst_idx,
    int32_t count, int32_t D, cudaStream_t stream);

// Small-Batch (M <= 8) Deduplicated Intra-Expert TP=4 LatentMoE (W4A8 __dp4a @ 575 GB/s + SplitU=4!)
struct SpecMoeWorkspace {
    int32_t* unique_eids = nullptr;     // [128]
    int32_t* unique_off = nullptr;      // [128] CSR start in route arrays
    int32_t* unique_cnt = nullptr;      // [128] CSR count
    int32_t* route_tok = nullptr;       // [128] token index m for route r
    float*   route_wt = nullptr;        // [128] router weight for route r
    int32_t* d_num_unique = nullptr;    // [1]
    half*    mid_compact = nullptr;     // [128 * 384] FP16 = 96 KB
    int32_t* x_g128_packed = nullptr;   // [8 * 12 * 32] int32 = 12 KB (lane-strided x_i8 quads!)
    float*   x_g128_sc = nullptr;       // [8 * 12] float
    int32_t* x_g128_sum8 = nullptr;     // [8 * 12] int32 = 8 * sum(x_i8) per group (exact zero-borrow!)
    int32_t* mid_g128_packed = nullptr; // [256 * 3 * 32] int32 = 96 KB
    float*   mid_g128_sc = nullptr;     // [256 * 3] float
    int32_t* mid_g128_sum8 = nullptr;   // [256 * 3] int32
    float*   dn_compact = nullptr;      // [512 * 1536] FP32 = 3.0 MiB (Zero-Atomic Bit-Exact FP32 CSR Down!)
};

// Multi-SM Fast Batched iHC Pre + RMSNorm for M <= 8 (saturates all 68 SMs -> 3.5x faster!)
void launch_batched_ihc_pre_rmsnorm_fast(
    const float* streams_M4D, const float* hc_fn_8x4D, const float* hc_base_8, const float* hc_scale_2,
    const float* rms_w_D, float* out_h_post_M4, half* out_normed_MD, float* scratch_partials,
    int32_t M, int32_t D, float hc_eps, float rms_eps, cudaStream_t stream);

// Fused iHC Pre + RMSNorm + Group-128 INT8 Quant (eliminates 84 quant launches/token!)
void launch_batched_ihc_pre_rmsnorm_quant_fast(
    const float* streams_M4D, const float* hc_fn_8x4D, const float* hc_base_8, const float* hc_scale_2,
    const float* rms_w_D, float* out_h_post_M4, half* out_normed_MD_opt,
    int8_t* out_x_i8_MD, float* out_x_sc_MG, float* scratch_partials,
    int32_t M, int32_t D, float hc_eps, float rms_eps, cudaStream_t stream);

// 1: FP16 hc_fn (halves 33.03 MB -> 16.52 MB!) + 32-CTA SplitK=32 (2x SM occupancy across 84 calls/step!)
void launch_batched_ihc_pre_rmsnorm_quant_fast_f16(
    const float* streams_M4D, const half* hc_fn_f16_8x4D, const float* hc_base_8, const float* hc_scale_2,
    const float* rms_w_D, float* out_h_post_M4, half* out_normed_MD_opt,
    int8_t* out_x_i8_MD, float* out_x_sc_MG, float* scratch_partials,
    int32_t M, int32_t D, float hc_eps, float rms_eps, cudaStream_t stream);

// Fused RMSNorm(FP32) -> Group-128 INT8 Quant (eliminates 42 q_a quant launches/token!)
void launch_batched_rmsnorm_fp32_to_i8_g128(
    const float* x_fp32_MD, const float* rms_w_D, int8_t* out_i8_MD, float* out_sc_MG,
    int32_t M, int32_t D, float rms_eps, cudaStream_t stream);

// Fused Q_a + KV_a Group-128 __dp4a GEMM (supports 2-way NVLink row-offset sharding!)
void launch_sm75_dp4a_qkv_a_smallM(
    const int8_t* W_qa, const float* S_qa,
    const int8_t* W_kva, const float* S_kva,
    const int8_t* X_i8_MD, const float* X_sc_MG,
    float* out_qa, float* out_kva,
    int32_t M, int32_t N_qa, int32_t N_kva, int32_t K, cudaStream_t stream,
    int32_t qa_col0 = 0, int32_t qa_full = 0, int32_t kva_col0 = 0, int32_t kva_full = 0);

// Fused FP16-Master Router + INT8 Routed_Down + Shared_Gate/Up+SwiGLU (2-way NVLink sharded!)
void launch_sm75_dp4a_moe_pre_fused_smallM(
    const half*   W_rtr_f16, const half* X_f16_MD,
    const int8_t* W_rdn, const float* S_rdn,
    const int8_t* W_sg,  const float* S_sg,
    const int8_t* W_su,  const float* S_su,
    const int8_t* X_i8_MD, const float* X_sc_MG,
    float* out_router, half* out_latent, half* out_shared_mid,
    int32_t M, int32_t N_rtr, int32_t N_rdn, int32_t N_sh, int32_t K,
    float swiglu_limit, cudaStream_t stream,
    int32_t rtr_col0 = 0, int32_t rtr_full = 0, int32_t rdn_col0 = 0, int32_t rdn_full = 0);

// Fused Dual Group-128 Quant for mlp_mid (FP16, K1=384) + latent_partial (FP32, K2=1536) (-41 launches!)
void launch_quant_dual_fp16_fp32_to_i8_smallM(
    const half*  A_fp16, int8_t* A_i8, float* A_sc, int32_t K1,
    const float* B_fp32, int8_t* B_i8, float* B_sc, int32_t K2,
    int32_t M, cudaStream_t stream);

// Fused Shared_Down + Half/Full Routed_Up Group-128 __dp4a/TC GEMM -> branch_out_fp32
//   When rup_row_cnt > 0: only rows [rup_row0 .. rup_row0 + rup_row_cnt) accumulate W_rup (2-way NVLink split!)
//   When unc_alpha_M2 != nullptr: fuses exact linear FFN Rank-2 Uncensor (-37 kernels & -37 HBM passes!)
//   When Y_rup_fp32_opt != nullptr: writes shared_down to Y_fp32_MD and routed_up separately to Y_rup_fp32_opt!
void launch_sm75_dp4a_shared_routed_up_fused_smallM(
    const int8_t* W_sdn, const float* S_sdn, const int8_t* A_i8, const float* A_sc, int32_t K1,
    const int8_t* W_rup, const float* S_rup, const int8_t* B_i8, const float* B_sc, int32_t K2,
    float* Y_fp32_MD, int32_t M, int32_t N, cudaStream_t stream,
    int32_t rup_row0 = 0, int32_t rup_row_cnt = 0, float* Y_rup_fp32_opt = nullptr,
    const float* unc_alpha_M2 = nullptr, const float* unc_u_2D = nullptr,
    float unc_scale = 0.0f, const int32_t* d_unc_enabled = nullptr,
    const uint8_t* d_unc_row_mask = nullptr);

// Load-time GPU precomputation of q_ffn[2, K1] = (W_sdn_i8 * S_sdn)^T @ v_ffn[2, N] (~0.05 ms/layer!)
void launch_compute_uncensor_q_ffn(
    const int8_t* W_sdn, const float* S_sdn, const float* V_2N,
    float* Q_2K1, int32_t N, int32_t K1, cudaStream_t stream);

// Static-Graph-Compatible Zero-Overhead Rank-2 Post-Norm Oblique Subspace Projection Toggle!
//   U = D^{-1} Q, V = D Q (V^T U = I_2) => y' = y - s * U (V^T y). Exits in <0.3 us when disabled!
//   Optional `d_row_mask_opt[M]` enables per-row Base + Uncensored mixed C=16 Static CUDA Graph batching!
void launch_sm75_rank2_subspace_project_fp32(
    float* Y_fp32_MD, const float* U_2D, const float* V_2D, float scale,
    int32_t M, int32_t D, const int32_t* d_enabled, cudaStream_t stream,
    const uint8_t* d_row_mask_opt = nullptr);

void launch_sm75_rank2_subspace_project_fp16(
    half* Y_fp16_MD, const float* U_2D, const float* V_2D, float scale,
    int32_t M, int32_t D, const int32_t* d_enabled, cudaStream_t stream,
    const uint8_t* d_row_mask_opt = nullptr);

void launch_sm75_rank2_subspace_dual_merge_fp32(
    float* Y_sdn_fp32_MD, const float* Y_rup_fp32_MD,
    const float* U_2D, const float* V_2D, float s_mlp, float s_rup,
    int32_t rup_row0, int32_t rup_row_cnt,
    int32_t M, int32_t D, const int32_t* d_enabled, cudaStream_t stream,
    const uint8_t* d_row_mask_opt = nullptr);

void launch_sm75_rank2_subspace_rup_merge_fp16(
    half* Y_dst_fp16_MD, const half* Y_rup_fp16_MD,
    const float* U_2D, const float* V_2D, float s_rup,
    int32_t rup_row0, int32_t rup_row_cnt,
    int32_t M, int32_t D, const int32_t* d_enabled, cudaStream_t stream,
    const uint8_t* d_row_mask_opt = nullptr);

// 8-Token-Per-CTA Fused Dual-Merge FP16 Uncensor (8x less U/V HBM + merges s_sdn & s_rup in 1 pass!)
void launch_sm75_rank2_subspace_dual_merge_fp16_mt8(
    half* Y_dst_MD, const half* Y_sdn_MD, const half* Y_rup_MD,
    const float* U_2D, const float* V_2D,
    float s_sdn, float s_rup, int32_t rup_row0, int32_t rup_row_cnt,
    int32_t M, int32_t D, const int32_t* d_enabled, cudaStream_t stream);

// Two-Stage 0-ULP HeadScreen LM Head (INT4-G128 screen -> Exact FP16 Top-64 re-score -> FP32 argmax!)
//   3.1x faster (~0.095 ms vs 0.30 ms) AND 0.000000 ULP exact FP16/FP32 argmax precision!
void launch_sm75_headscreen_0ulp_smallM(
    const uint32_t* W_lm_i4, const half* S_lm_i4,
    const half* W_lm_fp16,
    const half* X_normed_fp16_MD,
    float* local_logits_MV,
    SpecMoeWorkspace& ws,
    int32_t M, int32_t local_vocab, int32_t vocab_offset, int32_t D,
    const int32_t* d_start_pos, const float* d_temperature, const uint64_t* d_seed,
    float* out_max_val_M, int32_t* out_max_idx_M, cudaStream_t stream,
    float* out_top64_val_opt = nullptr, int32_t* out_top64_idx_opt = nullptr);

void launch_sm75_headscreen_stage1_only_smallM(
    const uint32_t* W_lm_i4, const half* S_lm_i4,
    const half* X_normed_fp16_MD,
    float* local_logits_MV,
    SpecMoeWorkspace& ws,
    int32_t M, int32_t local_vocab, int32_t D, cudaStream_t stream);

// Single-CTA Top-32 Cert-INT8 (or FP16) In-Place Logit Rescore for DFly2.1!
//   Loads X[3072] ONCE into 6 KB SMEM -> scans local Top-32 -> 8 warps rescore exact dot products in ~12 us!
void launch_sm75_dfly_rescore_top32(
    float* local_logits_MV,
    const half* X_normed_fp16_MD,
    const int8_t* W_i8_opt, const float* S_i8_opt,
    const half* W_fp16_opt,
    int32_t M, int32_t V_loc, int32_t D, cudaStream_t stream);

// Arbitrary-M (M <= 129) Batched 0-ULP HeadScreen for M=16..128 Tensor Core Verify!
//   Uses scratch buffers (x_packed_M24x32, x_sc_M24, x_sum8_M24) sized for M tokens!
void launch_sm75_headscreen_0ulp_batched(
    const uint32_t* W_lm_i4, const half* S_lm_i4,
    const half* W_lm_fp16,
    const half* X_normed_fp16_MD,
    float* local_logits_MV,
    int32_t* x_g128_packed_M24x32, float* x_g128_sc_M24, int32_t* x_g128_sum8_M24,
    int32_t M, int32_t local_vocab, int32_t vocab_offset, int32_t D,
    const int32_t* d_start_pos, const float* d_temperature, const uint64_t* d_seed,
    float* out_max_val_M, int32_t* out_max_idx_M, cudaStream_t stream);

void launch_sm75_tp4_moe_verify_smallM(
    const uint8_t* vram_slab_base, size_t bytes_per_shard, int32_t layer_slot_offset,
    const int32_t* d_topk_ids_M16, const float* d_topk_weights_M16,
    const half* x_latent_fp16_M1536, float* y_latent_partial_M1536,
    SpecMoeWorkspace& ws,
    int32_t M, int32_t topk, int32_t dim, int32_t inter_local, float swiglu_limit,
    cudaStream_t stream);

// Zero-Borrow W4A8 __dp4a M=1 Intra-Expert TP=4 LatentMoE (575 GB/s sustained, cos_sim=1.000000!)
void launch_sm75_tp4_moe_m1_w4a8(
    const uint8_t* vram_slab_base, size_t bytes_per_shard, int32_t layer_slot_offset,
    const int32_t* d_topk_ids_16, const float* d_topk_weights_16,
    const half* x_latent_fp16_1536, float* y_latent_partial_1536,
    SpecMoeWorkspace& ws,
    int32_t topk, int32_t dim, int32_t inter_local, float swiglu_limit,
    cudaStream_t stream);

// Batched hc_head collapse for M <= 8 tokens -> hidden_M3072 FP32 + normed_M3072 FP16
void launch_batched_hc_head_and_final_norm(
    const float* streams_M4D, const float* hc_head_fn, const float* hc_head_base,
    const float* hc_head_scale, const float* final_norm_w,
    float* out_hidden_MD, half* out_normed_MD,
    int32_t M, int32_t D, float hc_eps, float rms_eps, cudaStream_t stream);

// DFly2.1 MTP Fusion (fuse012) taking post-norm target hidden (FP16) directly!
//   Optional x_i8_scratch/x_sc_scratch upgrades eh_proj (18.9 MB) to 550 GB/s __dp4a!
void launch_dfly_mtp_fusion_fp16h(
    const half* embed_table, const int32_t* d_draft_tok_ids, const half* target_postnorm_D,
    const float* enorm_w, const float* hnorm_w,
    const int8_t* eh_proj_i8, const float* eh_proj_scales,
    const float* mtp_gate, const float* mtp_gate1, const float* mtp_gate2,
    half* concat_M6144_scratch, float* out_h_MD,
    int32_t M, int32_t D, float rms_eps, int32_t fuse_mode, cudaStream_t stream,
    int8_t* x_i8_scratch = nullptr, float* x_sc_scratch = nullptr);

// Native W4A8 __dp4a Lane-Strided INT4-G128 Kernels for DFly2.1 MLP & Official INT4 Logit Correction!
//   - Zero 2x INT8 bloat on logit_correction (uses exact official checkpoint INT4-G128 weights directly!)
//   - Zero extra VRAM for NVLink-only TP=2 DFly2.1 MLP (4608 rows/GPU in INT4-G128 = same bytes as TP=4 INT8!)
void launch_sm75_w4a8_gate_up_swiglu_smallM(
    const uint32_t* W_gate_i4, const half* S_gate_i4,
    const uint32_t* W_up_i4,   const half* S_up_i4,
    const half* X_fp16_MK, half* out_mid_MN,
    SpecMoeWorkspace& ws,
    int32_t M, int32_t N, int32_t K, float swiglu_limit, cudaStream_t stream);

void launch_sm75_w4a8_gemm_smallM(
    const uint32_t* W_i4, const half* S_i4,
    const half* X_fp16_MK, float* out_Y_fp32_MN,
    SpecMoeWorkspace& ws,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream);

void launch_sm75_w4a8_gemv_add_scaled_m1(
    const uint32_t* W_i4, const half* S_i4,
    const half* X_fp16_K, float* Y_fp32, const float* Y_base_opt,
    SpecMoeWorkspace& ws,
    int32_t N, int32_t K, float alpha, cudaStream_t stream);

void launch_sm75_w4a8_gemv_add_scaled_m2(
    const uint32_t* W_i4, const half* S_i4,
    const half* X_fp16_2xK, float* Y0_fp32, float* Y1_fp32, const float* Y_base,
    SpecMoeWorkspace& ws,
    int32_t N, int32_t K, float alpha, cudaStream_t stream);

// DFly2.1 Logit Correction concat: [embed_norm(e), hidden_norm(h)] (or swapped) -> concat[6144] FP16
void launch_dfly_lc_concat(
    const half* embed_table, int32_t prev_tok, const float* dfly_h_D, const half* dfly_normed_D,
    const float* embed_norm_w, const float* hidden_norm_w,
    half* out_concat_6144, int32_t D, float rms_eps, bool swap_eh, bool use_normed_h, cudaStream_t stream);

// Batched M=2 LC concat (shares single dfly_h_D/dfly_normed_D across 2 sibling tokens!)
void launch_dfly_lc_concat_pair(
    const half* embed_table, int32_t prev_tok0, int32_t prev_tok1,
    const float* dfly_h_D, const half* dfly_normed_D,
    const float* embed_norm_w, const float* hidden_norm_w,
    half* out_concat_2x6144, int32_t D, float rms_eps, bool swap_eh, bool use_normed_h, cudaStream_t stream);

// Cert-INT8 GEMV with scaled accumulate:
//   If Y_base_opt == nullptr: Y_fp32[row] += alpha * dot
//   If Y_base_opt != nullptr: Y_fp32[row]  = Y_base_opt[row] + alpha * dot (non-destructive for tree branches!)
void launch_sm75_cert_int8_gemv_add_scaled(
    const int8_t* W_i8, const float* row_scales, const half* X_fp16, float* Y_fp32,
    int32_t N, int32_t K, float alpha, cudaStream_t stream,
    const float* Y_base_opt = nullptr);

// Batched M=2 Cert-INT8 GEMV (reads W_i8 ONCE for 2 sibling LC vectors -> 2x faster LC Out!)
void launch_sm75_cert_int8_gemv_add_scaled_m2(
    const int8_t* W_i8, const float* row_scales, const half* X_fp16_2xK,
    float* Y0_fp32, float* Y1_fp32, const float* Y_base,
    int32_t N, int32_t K, float alpha, cudaStream_t stream);

// Indirect-pos Stateless Counter-Based Gumbel-Max / Greedy Argmax (100% Static CUDA Graph safe!)
void launch_local_gumbel_argmax_batched_indirect(
    const float* local_logits_MV, int32_t M, int32_t local_vocab, int32_t vocab_offset,
    const int32_t* d_start_pos, const float* d_temperature, const uint64_t* d_seed,
    float* out_max_val_M, int32_t* out_max_idx_M, cudaStream_t stream,
    const int32_t* d_hot_id_map_opt = nullptr);

// DFly2.1 KV Norm + Interleaved RoPE (at abs_pos = start_pos + m) -> writes draft_kv_tail_M576[m]
void launch_dfly_kv_norm_mrope_tail(
    const float* kv_a_M576, const float* kv_a_norm_w, half* q_buf_MH256,
    int32_t M, int32_t num_q_heads, half* draft_kv_tail_M576,
    int32_t start_pos, float rope_theta, float rms_eps, cudaStream_t stream);

// Indirect-pos version for Static CUDA Graph capture of DFly2.1 Stage 1!
void launch_dfly_kv_norm_mrope_tail_indirect(
    const float* kv_a_M576, const float* kv_a_norm_w, half* q_buf_MH256,
    int32_t M, int32_t num_q_heads, half* draft_kv_tail_M576,
    const int32_t* d_start_pos, float rope_theta, float rms_eps, cudaStream_t stream,
    const int32_t* d_rope_delta = nullptr);

// Trained DFly2.1 confidence_head ([1, 3200] = [h_3072, lc_down_128] + bias) -> sigmoid prob!
void launch_dfly_confidence_head(
    const float* dfly_h_D, const half* dfly_normed_D, const float* lc_down_128,
    const float* conf_w_3200, float conf_bias, bool use_normed_h,
    float* out_prob, int32_t D, int32_t lc_rank, cudaStream_t stream);

// Simple residual add + RMSNorm FP32->FP16 for DFly2.1 (dfly_enable_ihc = false!)
void launch_batched_residual_add(
    float* h_MD, const float* branch_MD, const float* post_norm_w_opt,
    int32_t M, int32_t D, float rms_eps, cudaStream_t stream);

// Stateless Counter-Based Gumbel-Max / Greedy Argmax per token on local vocab shard!
//   If temperature <= 0.0f: exact greedy argmax!
//   If temperature >  0.0f: exact Gumbel-Max using SplitMix64(seed, abs_pos, global_vocab_id)!
void launch_local_gumbel_argmax_batched(
    const float* local_logits_MV, int32_t M, int32_t local_vocab, int32_t vocab_offset,
    int32_t start_pos, float temperature, uint64_t seed,
    float* out_max_val_M, int32_t* out_max_idx_M, cudaStream_t stream);

// Indirect Device-Arg Static CUDA Graph Launchers for Zero-Host-Overhead DFly2.1 LC & Top-4!
void launch_dfly_lc_concat_indirect(
    const half* embed_table, const int32_t* d_prev_tok, const int32_t* d_lc_slot,
    const float* dfly_h_MD, const half* dfly_normed_MD,
    const float* embed_norm_w, const float* hidden_norm_w,
    half* out_concat_6144, int32_t D, float rms_eps, bool swap_eh, bool use_normed_h, cudaStream_t stream);

void launch_dfly_lc_concat_pair_indirect(
    const half* embed_table, const int32_t* d_prev_tok0, const int32_t* d_prev_tok1, const int32_t* d_lc_slot,
    const float* dfly_h_MD, const half* dfly_normed_MD,
    const float* embed_norm_w, const float* hidden_norm_w,
    half* out_concat_2x6144, int32_t D, float rms_eps, bool swap_eh, bool use_normed_h, cudaStream_t stream);

void launch_dfly_confidence_head_indirect(
    const float* dfly_h_MD, const half* dfly_normed_MD, const int32_t* d_lc_slot,
    const float* lc_down_128, const float* conf_w_3200, float conf_bias, bool use_normed_h,
    float* out_prob, int32_t D, int32_t lc_rank, cudaStream_t stream);

void launch_sm75_w4a8_gemv_add_scaled_m1_indirect(
    const uint32_t* W_i4, const half* S_i4,
    const half* X_fp16_K, float* Y_scratch_V, const float* local_logits_MV,
    const int32_t* d_lc_slot, const float* d_alpha,
    SpecMoeWorkspace& ws,
    int32_t local_vocab, int32_t K, cudaStream_t stream);

void launch_sm75_w4a8_gemv_add_scaled_m2_indirect(
    const uint32_t* W_i4, const half* S_i4,
    const half* X_fp16_2xK, float* Y0_scratch_V, float* Y1_scratch_V, const float* local_logits_MV,
    const int32_t* d_lc_slot, const float* d_alpha,
    SpecMoeWorkspace& ws,
    int32_t local_vocab, int32_t K, cudaStream_t stream);

void launch_local_topk4_single_indirect(
    const float* local_logits_V, int32_t local_vocab, int32_t vocab_offset,
    const int32_t* d_start_pos, const int32_t* d_pos_off_opt,
    const float* d_temperature, const uint64_t* d_seed,
    float* out_val4, int32_t* out_idx4, cudaStream_t stream,
    float* out_sum_exp_opt = nullptr, const int32_t* d_hot_id_map_opt = nullptr);

void launch_local_topk4_pair_indirect(
    const float* local_logits_2V, int32_t local_vocab, int32_t vocab_offset,
    const int32_t* d_start_pos, const int32_t* d_pos_off_opt,
    const float* d_temperature, const uint64_t* d_seed,
    float* out_val2x4, int32_t* out_idx2x4, cudaStream_t stream,
    float* out_sum_exp2_opt = nullptr, const int32_t* d_hot_id_map_opt = nullptr);

// Draft-Only Low-Rank On-Policy Uncensor Alignment on DFly normed_MD (~2.5 us, 0 Target impact!)
//   n[m] += (n[m] @ A^T) @ B^T + bias when (*d_enabled != 0) && (!d_row_mask || d_row_mask[m] != 0)
void launch_sm75_dfly_unc_adapter_fp16(
    half* normed_MD, const half* A_RD, const half* B_DR, const half* bias_D_opt,
    int32_t M, int32_t D, int32_t R, const int32_t* d_enabled, cudaStream_t stream,
    const uint8_t* d_row_mask_opt = nullptr);

} // namespace cuda_ops
} // namespace huateng
