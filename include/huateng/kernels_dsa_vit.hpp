#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace huateng {
namespace cuda_ops {

// =============================================================================
// OFFICIAL 12-LAYER DSA COMPRESSED INDEXER (Top-512 Groups -> Top-2048 Sparse KV!)
//   100% aligned with Tencent-Hunyuan/Hy4.1-flash compressed_indexer weights:
//     - token_key_projection [128, 3072], token_key_norm [128]
//     - intra_group_ape [4, 128], key_gate_projection [128, 128], key_value_projection [128, 128], key_norm [128]
//     - query_projection [2048, 1024] (16 heads * 128), head_weight_projection [16, 3072]
//   Compresses every 4 tokens into 1 group-key (128-dim FP16), scores all groups with 16 heads
//   and selects Top-512 groups (= 2,048 tokens, skip_fine_select=true) for O(1) long-context MLA up to 1M!
// =============================================================================

struct DsaIndexerWeights {
    bool loaded = false;
    const half*  token_key_proj = nullptr;  // [128, 3072] FP16
    const float* token_key_norm = nullptr;  // [128] FP32
    const float* intra_group_ape = nullptr; // [4, 128] FP32
    const float* key_gate_proj = nullptr;   // [128, 128] FP32
    const float* key_value_proj = nullptr;  // [128, 128] FP32
    const float* key_norm = nullptr;        // [128] FP32
    const half*  query_proj = nullptr;      // [2048, 1024] FP16 (16 * 128 x 1024)
    const half*  head_wt_proj = nullptr;    // [16, 3072] FP16
};

// Batched token-key projection + group-4 gated compression into kv.indexer_k_vram[group_id, 128]
//   normed_MD: [M, 3072] FP16, start_pos: first token position in sequence
//   k_tok_scratch: [max(M+4, 8), 128] FP32 (reused from existing scratchpad)
void launch_dsa_indexer_update_groups(
    const DsaIndexerWeights& iw,
    const half* normed_MD,
    half* indexer_k_vram,
    float* k_tok_ring_4x128,    // persistent 4-token partial group buffer [4, 128] FP32 per DSA layer
    float* k_tok_scratch_M128,  // temporary [M, 128] FP32
    int32_t M, int32_t start_pos, int32_t max_groups, float rms_eps,
    cudaStream_t stream);

// Score all active groups [0 .. num_groups-1] using query_proj(q_a_normed) & head_wt_proj(normed_x)
// and select Top-512 groups -> writes 2,048 sorted token indices into topk_indices_2048!
// Only executes sparse selection when seq_len > 2048; sets *d_num_sparse = 0 otherwise (exact dense causal!).
void launch_dsa_indexer_select_topk2048(
    const DsaIndexerWeights& iw,
    const half* normed_D,           // [3072] FP16
    const half* q_a_normed_1024,    // [1024] FP16
    const half* indexer_k_vram,     // [max_groups, 128] FP16
    int32_t* topk_indices_2048,     // [2048] output token indices
    int32_t* d_num_sparse,          // [1] output: 0 if seq_len <= 2048, else 2048
    float* scratch_q_w_scores,      // [2048 + 16 + max_groups] FP32 temp
    int32_t seq_len, int32_t max_groups,
    cudaStream_t stream);

// 1M-Context Chunk-Level Official DSA Prefill Sparse Gather into GDDR6 staging buffer (0 extra VRAM!):
//   - Probes up to 8 representative queries across [0 .. M-1] using official 16-head DSA Compressed Indexer
//   - Max-pools group scores over [0 .. chunk_pos/4) and selects S_hist exact past tokens
//     (64 sinks + top DSA groups + 4096 local tokens, strictly < chunk_pos)
//   - Vector-gathers [S_hist past + M current] exact FP16 latent KV rows into d_stage_vram[0 .. S_hist + M - 1]
//   - Returns deterministic S_hist synchronously on host (ZERO GPU->CPU sync!).
int32_t launch_dsa_prefill_gather_kv(
    const DsaIndexerWeights& iw,
    const half*  normed_MD,             // [M, 3072] FP16
    const float* q_a_fp32_M1024,        // [M, 1024] FP32 (pre-RMSNorm)
    const float* q_a_norm_w_1024,       // [1024] FP32
    const half*  indexer_k_uva,         // [max_groups, 128] FP16
    const half*  kv_latent_uva,         // [max_tokens, 576] FP16
    float*       scratch_q_w_scores,    // [2048 + 16 + max_groups] FP32
    half*        d_stage_vram,          // [max_hist_toks + 4 + M, 576] FP16 (pf.mlp_gate)
    int32_t*     d_sel_toks_scratch,    // [max_hist_toks + 4] int32 (non-overlapping tail of pf.mlp_up)
    half*        d_qa_probe_scratch,    // [1024] FP16 (non-overlapping tail of pf.mlp_up)
    float*       d_tmp_probe_scores,    // [max_groups] FP32 (non-overlapping tail of pf.mlp_up)
    int32_t M, int32_t chunk_pos, int32_t max_groups, int32_t max_hist_toks,
    float rms_eps, cudaStream_t stream,
    float* d_out_capture_ratio = nullptr,
    int32_t* out_dsa_mid_toks = nullptr,
    const float* d_cpu_group_gate_opt = nullptr,
    void* d_hot_vram_i8_dst_opt = nullptr,
    int32_t hot_target_len = 0,
    int32_t* d_out_hot_sel_toks_opt = nullptr,
    int32_t hot_sink_g_opt = 16,
    bool is_final_chunk = true);

// Targeted <0.05 ms GPU Patch of evicted UVA FP16 KV rows -> Hybrid-INT8 Hot-VRAM slots!
void launch_dsa_patch_hot_vram_i8(
    const half*    kv_latent_uva,
    void*          kv_hot_vram_i8,
    const int32_t* d_src_toks,
    const int32_t* d_dst_slots,
    int32_t        num_rows,
    cudaStream_t   stream);

// =============================================================================
// OFFICIAL 27-LAYER ANYRES-ViT + PERCEIVE PROJECTOR + 3D M-RoPE [12, 10, 10]
//   Exact match to Tencent-Hunyuan/Hy4.1-flash vision_config:
//     - Patch Conv2d: 16x16 RGB -> H=1152 (+ bias) + bilinear interpolated 2D pos_emb [16385, 1152]
//     - 27 ViT Layers (TP=4 FP16 lossless = 222.5 MiB/GPU!):
//       LayerNorm(eps=1e-5) -> 16-head Self-Attn (head_dim=72, 2D-RoPE theta=10000) -> GELU MLP (4304)
//     - Perceive Projector: RMSNorm(1152) -> 2x2 Spatial Merge Conv [4608, 1152, 2, 2] -> GELU -> [3072, 4608]
//       + learned image_newline [3072] appended per merged image row!
//     - Full 3D Interleaved M-RoPE (section [12, 10, 10] = 32 pairs = 64 rope dims) for LLM Multimodal Prefill!
// =============================================================================

struct VitLayerShard {
    const float* ln1_w = nullptr;         // [1152] FP32
    const float* ln1_b = nullptr;         // [1152] FP32
    const half*  q_w = nullptr;           // [H_loc*72, 1152] FP16 (H_loc=4 -> 288 rows/GPU!)
    const float* q_b = nullptr;           // [288] FP32
    const half*  k_w = nullptr;           // [288, 1152] FP16
    const float* k_b = nullptr;           // [288] FP32
    const half*  v_w = nullptr;           // [288, 1152] FP16
    const float* v_b = nullptr;           // [288] FP32
    const half*  o_w = nullptr;           // [1152, 288] FP16 (col-sharded TP=4!)
    const float* o_b = nullptr;           // [1152] FP32 (added on rank 0 before AR)
    const float* ln2_w = nullptr;         // [1152] FP32
    const float* ln2_b = nullptr;         // [1152] FP32
    const half*  fc1_w = nullptr;         // [1076, 1152] FP16 (4304 / 4 = 1076 rows/GPU!)
    const float* fc1_b = nullptr;         // [1076] FP32
    const half*  fc2_w = nullptr;         // [1152, 1076] FP16 (col-sharded TP=4!)
    const float* fc2_b = nullptr;         // [1152] FP32 (added on rank 0 before AR)
};

// ViT Patch Embedding (16x16 RGB float32 [H_img, W_img, 3]) + Bilinear 2D Position Embedding -> [N_patches, 1152] FP32
void launch_vit_patch_pos_embed(
    const float* img_rgb_hw3,       // [H_img, W_img, 3] normalized RGB [-1, 1]
    const half*  patch_w,           // [1152, 3, 16, 16] FP16
    const float* patch_b,           // [1152] FP32
    const half*  pos_emb_16385,     // [16385, 1152] FP16 (grid 128x128 + 1 cls)
    float* out_x_N1152,             // [grid_h * grid_w, 1152] FP32
    int32_t grid_h, int32_t grid_w, cudaStream_t stream);

// ViT LayerNorm (with weight & bias) FP32 -> FP16 [N, 1152]
void launch_vit_layernorm(
    const float* x_ND, const float* w, const float* b, half* y_ND,
    int32_t N, int32_t D, float eps, cudaStream_t stream);

// ViT FP16 GEMM + optional bias: Y_fp32[N, Out] = X_fp16[N, In] @ W_fp16[Out, In]^T + bias
void launch_vit_fp16_gemm_bias(
    const half* X_NI, const half* W_OI, const float* bias_opt, float* Y_NO,
    int32_t N, int32_t Out, int32_t In, bool apply_gelu, cudaStream_t stream);

// ViT 2D-RoPE (theta=10000, head_dim=72 -> 18 pairs Y + 18 pairs X) + Multi-Head Full Attention (H_loc=4 heads/GPU)
void launch_vit_2drope_sdpa(
    float* q_NH72, float* k_NH72, const float* v_NH72, half* out_NH72,
    int32_t grid_h, int32_t grid_w, int32_t H_loc, float rope_theta, cudaStream_t stream);

// ViT Residual Add: x[i] += branch[i]
void launch_vit_residual_add(float* x, const float* branch, int32_t n_elems, cudaStream_t stream);

// ViT Perceive Projector: RMSNorm(1152) -> 2x2 spatial merge [grid_h/2, grid_w/2, 4608] -> proj0+GELU -> proj2 -> [N_vis_tokens, 3072] FP16
// Inserts learned image_newline[3072] at the end of every merged row -> total tokens = (grid_h/2) * (grid_w/2 + 1)!
void launch_vit_perceive_project(
    const float* x_N1152,
    const float* norm_w_1152,
    const half*  proj0_w_4608x4608, const float* proj0_b_4608,
    const half*  proj2_w_3072x4608, const float* proj2_b_3072,
    const half*  image_newline_3072,
    half*  merged_scratch_M4608,
    float* hidden_scratch_M4608,
    half*  out_vis_embeds_T3072,
    int32_t grid_h, int32_t grid_w, float rms_eps, cudaStream_t stream);

// Full 3D Interleaved M-RoPE (mrope_section = [12, 10, 10] -> 32 freq pairs = 64 dims!)
// Applies (t, h, w) coordinates per token directly to Q_rope[M, H, 64] & K_rope[M, 64] and stores KV!
void launch_batched_kv_norm_mrope3d_store(
    const float* kv_a_M576, const float* kv_a_norm_w,
    half* q_buf_MH256, const int32_t* d_pos_t_M, const int32_t* d_pos_h_M, const int32_t* d_pos_w_M,
    int32_t M, int32_t num_q_heads,
    half* kv_pool_576, int32_t start_pos, int32_t max_tokens, bool is_swa,
    float rope_theta, float rms_eps, cudaStream_t stream);

// Splice precomputed vision embeddings [N_vis, 3072] into iHC 4-stream [M, 4, 3072] at image_token positions!
void launch_splice_vision_embeds_to_ihc4(
    float* streams_M4D, const half* vis_embeds_V3072,
    const int32_t* d_tok_ids_M, int32_t image_token_id,
    int32_t M, int32_t N_vis, int32_t D, cudaStream_t stream);

} // namespace cuda_ops
} // namespace huateng
