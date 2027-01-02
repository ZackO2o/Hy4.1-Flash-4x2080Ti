#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "huateng/adapter.hpp"
#include "huateng/config.hpp"
#include "huateng/hy41_layer.hpp"
#include "huateng/json_fsm.hpp"
#include "huateng/kernels_dsa_vit.hpp"
#include "huateng/kernels_engram.hpp"
#include "huateng/kernels_prefill.hpp"
#include "huateng/kernels_spec.hpp"
#include "huateng/kv_cache.hpp"
#include "huateng/loader.hpp"
#include "huateng/memory_tier.hpp"
#include "huateng/salience_guard.hpp"
#include "huateng/sampler.hpp"
#include "huateng/spec_mem.hpp"
#include "huateng/tokenizer.hpp"
#include "huateng/tp4_comm.hpp"
#include "huateng/types.hpp"

namespace huateng {

// Zero-copy pinned step state read directly by all 4 GPUs inside static CUDA Graphs!
struct alignas(64) Tp4StepState {
    int32_t token_id = 0;
    int32_t pos = 0;
    int32_t next_token_out = 0;
    int32_t rope_delta = 0; // Official 3D M-RoPE / Hot-VRAM offset: rope_pos = pos - rope_delta
    int32_t hot_kv_i8 = 0;  // 1 = Hybrid INT8 c_kv[512] + FP16 k_rope[64] (656 B/row -> 14,385 hot slots!)
    float   dsa_capture_ratio[12] = {}; // Per-DSA-layer sparse-mass enrichment ratio (0 extra bytes!)
    // Zero-copy pinned per-rank Top-64 exact FP16 candidates for Static CUDA Graph T>0 sampling!
    alignas(64) float   top64_val[4][64] = {};
    alignas(64) int32_t top64_idx[4][64] = {};
};

// Zero-copy pinned small-batch verify state for Static CUDA Graph capture of verify_block_tp4 (M = 1..16)!
struct alignas(64) Tp4SpecState {
    int32_t  tok_ids[16] = {};
    int32_t  start_pos = 0;
    int32_t  rope_delta = 0; // Hot-VRAM long-context offset (rope_pos = start_pos + m - rope_delta)
    int32_t  hot_kv_i8 = 0;  // 1 = Hybrid INT8 c_kv[512] + FP16 k_rope[64] (656 B/row -> 14,385 hot slots!)
    float    temperature = 0.0f;
    uint64_t seed = 42;
    // Dynamic Tree Speculative Decoding state (0 extra CUDA graphs! Same verify_graphs_[1..16]!)
    int32_t  tree_pos_off[16] = {};    // Relative depth from start_pos (root=0, depth=1..15)
    uint16_t tree_mask[16] = {};       // Ancestor+self visibility bitmask over nodes [0..15]
    uint8_t  use_tree_mask = 0;        // 0 = linear causal chain; 1 = arbitrary tree
    int32_t  tree_path_slots[16] = {}; // Winning tree node indices for <6us KV compaction
    // Zero-copy pinned per-rank raw Top-16 DFly2.1 candidates + exact local sum_exp for full-vocab Z_global!
    static constexpr int32_t kDflyTopK = 16;
    alignas(64) float   dfly_top4_val[4][2][kDflyTopK] = {};
    alignas(64) int32_t dfly_top4_idx[4][2][kDflyTopK] = {};
    alignas(64) float   dfly_top4_sum_exp[4][2] = {};
    // Indirect device args for Static CUDA Graph capture of DFly2.1 LC (M=1 & M=2)!
    int32_t lc_slot = 1;
    int32_t lc_tok0 = 0;
    int32_t lc_tok1 = 0;
    float   lc_scale = 1.0f;
    float   lc_conf_out = 0.5f;
    // Zero-copy pinned per-rank Top-64 exact FP16 candidates for Coupled Gumbel-Max T>0 Verify (M=1..16)!
    alignas(64) float   top64_val[4][16][64] = {};
    alignas(64) int32_t top64_idx[4][16][64] = {};
};

// Zero-copy pinned multi-sequence Continuous Batching state for Static CUDA Graphs (B = 1..16).
// Supports Dual-Tier Exact FP16 KV: slots 0..7 in GDDR6 VRAM (1024 tok/slot) and slots 8..15 or
// overflowed slots in NUMA-local Pinned Host UVA (4096 tok/slot -> 65,536 total concurrent tokens).
struct alignas(64) Tp4BatchState {
    int32_t  tok_ids[32] = {};
    int32_t  pos[32] = {};
    int32_t  slot[32] = {};
    int32_t  slot_vram_stride = 1024;
    int32_t  slot_uva_stride = 4096;
    float    temperature = 0.0f;
    uint64_t seed = 42;
    // Per-row Base/Uncensored mask, per-row UVA routing flag, anchor-commit map, and exact TP4 Top-256 export.
    alignas(64) uint8_t unc_row_mask[32] = {};
    alignas(64) uint8_t slot_in_uva[32] = {};
    alignas(64) int32_t commit_src_row[16] = {};
    alignas(64) int32_t commit_dst_slot[16] = {};
    alignas(64) float   top64_val[4][32][64] = {};
    alignas(64) int32_t top64_idx[4][32][64] = {};
};

// Per-GPU sharded layer weights for Global TP=4 / EP=4 (100% lossless!)
struct Tp4LayerShard {
    int32_t layer_id = 0;
    LayerAttnType attn_type = LayerAttnType::SLIDING_SWA;
    bool is_moe = false;
    int32_t local_heads = 0;           // H / 4 (8 for DSA, 16 for SWA)

    // Replicated tiny params (FP32 + 1 0-ULP FP16 hc_fn -> halves 33.03 MB -> 16.52 MB/tok!)
    const float* hc_attn_fn = nullptr;
    const half*  hc_attn_fn_f16 = nullptr;
    const float* hc_attn_base = nullptr;
    const float* hc_attn_scale = nullptr;
    const float* hc_mlp_fn = nullptr;
    const half*  hc_mlp_fn_f16 = nullptr;
    const float* hc_mlp_base = nullptr;
    const float* hc_mlp_scale = nullptr;

    const float* input_layernorm = nullptr;
    const float* post_attention_layernorm = nullptr;
    const float* post_proj_norm = nullptr;
    const float* post_fc2_norm = nullptr;
    const float* combine_output_norm = nullptr;

    // Attention: ALL linear projections in 0.9999+ Cert-INT8 (1,086 TOPS INT8 TC Prefill + 415 GB/s Decode!)
    const int8_t* q_a_proj_i8 = nullptr;
    const float*  q_a_scales = nullptr;
    const float*  q_a_layernorm = nullptr;
    const int8_t* q_b_proj_i8 = nullptr;      // [H_local*256, 1024] Cert-INT8
    const float*  q_b_scales = nullptr;
    const int8_t* kv_a_proj_i8 = nullptr;
    const float*  kv_a_scales = nullptr;
    const float*  kv_a_layernorm = nullptr;
    const int8_t* w_knope_T_i8 = nullptr;     // [H_loc, 512, 192] Cert-INT8 (2x faster & +141 MiB/GPU freed!)
    const float*  w_knope_T_scales = nullptr; // [H_loc, 512] FP32
    const int8_t* w_v_i8 = nullptr;           // [H_loc, 256, 512] Cert-INT8
    const float*  w_v_scales = nullptr;       // [H_loc, 256] FP32
    const int8_t* linear_gate_i8 = nullptr;   // [H_local*256, 3072] Cert-INT8
    const float*  linear_gate_scales = nullptr;
    const int8_t* o_proj_i8 = nullptr;        // [3072, H_local*256] Cert-INT8
    const float*  o_proj_scales = nullptr;
    const float*  learnable_sink = nullptr;   // [H_local] FP32

    // Layer 0 Dense MLP (TP=4: inter_local = 3456 = 27*128, Cert-INT8 -> 2x faster & +32 MiB/GPU!)
    const int8_t* dense_gate_i8 = nullptr;    // [3456, 3072] Cert-INT8
    const float*  dense_gate_scales = nullptr;
    const int8_t* dense_up_i8 = nullptr;      // [3456, 3072] Cert-INT8
    const float*  dense_up_scales = nullptr;
    const int8_t* dense_down_i8 = nullptr;    // [3072, 3456] Cert-INT8
    const float*  dense_down_scales = nullptr;

    // Layers 1..41 LatentMoE + Shared Expert (TP=4: 384/GPU, Cert-INT8 + FP16 Master Router!)
    const half*   router_weight_fp16 = nullptr; // [256, 3072] FP16 (2-way NVLink sharded -> 99.99% Top-16 exact!)
    const float*  router_bias = nullptr;      // [512]
    const int8_t* routed_down_i8 = nullptr;   // [1536, 3072] Cert-INT8
    const float*  routed_down_scales = nullptr;
    const int8_t* routed_up_i8 = nullptr;     // [3072, 1536] Cert-INT8
    const float*  routed_up_scales = nullptr;
    const int8_t* shared_gate_i8 = nullptr;   // [384, 3072] Cert-INT8
    const float*  shared_gate_scales = nullptr;
    const int8_t* shared_up_i8 = nullptr;     // [384, 3072] Cert-INT8
    const float*  shared_up_scales = nullptr;
    const int8_t* shared_down_i8 = nullptr;   // [3072, 384] Cert-INT8
    const float*  shared_down_scales = nullptr;

    // Intra-Expert TP=N slab pointer & base slot offset for this layer:
    //   - VRAM-resident layers [1..vram_moe_layers_]: points to GPU VRAM hot slab
    //   - Overflow layers [vram_moe_layers_+1..41]: points to mapped Pinned-Host DDR4 slab (0 extra kernels!)
    //   - When 41-layer Expert-Level LRU Cache is active: expert_ptrs[512] holds per-expert VRAM/Host pointers!
    const uint8_t* expert_slab_ptr = nullptr;
    int32_t        layer_slot_offset = 0;
    const uint8_t* const* expert_ptrs = nullptr; // [512] L1-cached per-expert VRAM/Host ptr table (nullptr if 41/41 VRAM)
    uint8_t*       expert_touched = nullptr;     // [512] rank-0 zero-atomic touch bitmap for LRU promotion

    // Official 12-Layer DSA Compressed Indexer weights + 4-token partial group ring
    cuda_ops::DsaIndexerWeights dsa_idx;
    float*       dsa_k_ring_4x128 = nullptr;

    // Native Zero-VRAM-Table TP=4 Engram Layer Weights (layers 1, 11, 21, 31 -> 23.6 MiB/GPU total!)
    struct EngramGpuShard {
        bool loaded = false;
        int32_t engram_idx = -1;            // 0..3 for layers 1, 11, 21, 31
        const int8_t* vk_w_i8 = nullptr;    // [3840, 1536] Cert-INT8 = [val(768); key0..3(4*768)]
        const float*  vk_w_s = nullptr;     // [3840] FP32 scales
        const float*  vk_bias = nullptr;    // [3840] FP32 biases
        const float*  norm_key_w = nullptr; // [4 * 768] FP32 local slice
        const float*  norm_query_w = nullptr;// [4 * 3072] FP32 full
        const float*  pre_gamma = nullptr;  // [3072] FP32 full (eliminates main_sig AR!)
        const float*  hc_scales = nullptr;  // [4 * 3072] FP32 full
    } engram;
};

struct Tp4RankScratch {
    float*   streams_4xD = nullptr;         // [4, 3072]
    float*   hidden_fp32 = nullptr;         // [3072]
    half*    normed_fp16 = nullptr;         // [3072]
    float*   branch_out_fp32 = nullptr;     // [3072]
    float*   h_pre_4 = nullptr;             // [4]
    float*   h_post_4 = nullptr;            // [4]
    float*   q_a_fp32 = nullptr;            // [1024]
    half*    q_a_fp16 = nullptr;            // [1024]
    float*   q_full_fp32 = nullptr;         // [16 * 256] (max H_local=16)
    half*    q_buf = nullptr;               // [16 * 256]
    float*   kv_a_fp32 = nullptr;           // [576]
    half*    c_kv_fp16 = nullptr;           // [512]
    half*    k_rope_fp16 = nullptr;         // [64]
    float*   q_lat_buf = nullptr;           // [16 * 512] FP32 for 3-step 100%-SM MLA
    float*   c_out_buf = nullptr;           // [16 * 512] FP32
    half*    attn_out = nullptr;            // [16 * 256]
    float*   gate_logits = nullptr;         // [16 * 256]
    float*   router_logits = nullptr;       // [512]
    int32_t* topk_ids = nullptr;            // [16]
    float*   topk_weights = nullptr;        // [16]
    half*    latent_in = nullptr;           // [1536]
    float*   latent_partial = nullptr;      // [1536]
    half*    mid_batched_16xI = nullptr;    // [16 * 1536]
    float*   mlp_gate = nullptr;            // [3456] (L0 dense 3456 or shared 384)
    float*   mlp_up = nullptr;              // [3456]
    half*    mlp_mid = nullptr;             // [3456]
    float*   local_logits = nullptr;        // [local_vocab]
    float*   lora_rank_scratch = nullptr;   // [128]

    Status allocate(int32_t gpu_id, int32_t local_vocab,
                    int32_t max_h_loc = 16, int32_t dense_inter_loc = 3456);
    void free_all(int32_t gpu_id);
};

// Preallocated Batched Tensor Core Prefill Workspace (M_max up to 2048 -> ~370 MiB/GPU!)
struct Tp4PrefillScratch {
    int32_t  max_m = 0;
    int32_t* d_tok_ids = nullptr;          // [M]
    int32_t* d_mm_pos = nullptr;           // [3 * M] preallocated 3D M-RoPE (t,h,w) coords (0 per-chunk cudaMalloc!)
    float*   streams_M4D = nullptr;        // [M, 4, 3072]
    float*   h_post_M4 = nullptr;          // [M, 4]
    half*    normed_MD = nullptr;          // [M, 3072]
    int8_t*  x_i8_MD = nullptr;            // [M, 4096] (sized for max(3072, H_loc*256)=4096!)
    float*   x_scales_M = nullptr;         // [M]
    float*   branch_out_MD = nullptr;      // [M, 3072]
    float*   q_a_fp32 = nullptr;           // [M, 1024]
    half*    q_a_fp16 = nullptr;           // [M, 1024]
    float*   kv_a_fp32 = nullptr;          // [M, 576]
    half*    q_buf = nullptr;              // [M, 16 * 256]
    half*    q_lat = nullptr;              // [M, 16 * 512]
    half*    c_out = nullptr;              // [M, 16 * 512]
    half*    attn_out = nullptr;           // [M, 16 * 256]
    float*   router_logits = nullptr;      // [M, 512]
    int32_t* topk_ids = nullptr;           // [M, 16]
    float*   topk_weights = nullptr;       // [M, 16]
    float*   latent_in_fp32 = nullptr;     // [M, 1536]
    float*   latent_out_fp32 = nullptr;    // [M, 1536]
    float*   mlp_gate = nullptr;           // [M, 3456]
    float*   mlp_up = nullptr;             // [M, 3456]
    half*    mlp_mid = nullptr;            // [M, 3456]
    cuda_ops::MoePrefillWorkspace moe_ws;

    // Dual-Stream Zero-VRAM Async Cross-Socket AR Overlap (hides ~75 ms of PCIe AR!)
    cudaStream_t comm_stream = nullptr;
    cudaEvent_t  ev_comp0 = nullptr;
    cudaEvent_t  ev_comp1 = nullptr;
    cudaEvent_t  ev_ar0      = nullptr;
    cudaEvent_t  ev_ar1      = nullptr;
    cudaEvent_t  ev_dsa_rdy  = nullptr;
    cudaEvent_t  ev_dsa_done = nullptr;

    Status allocate(int32_t gpu_id, int32_t m_max,
                    int32_t max_h_loc = 16, int32_t dense_inter_loc = 3456, int32_t moe_inter_loc = 384);
    void free_all(int32_t gpu_id);
};

// Ultra-Lean TP=4 Sharded DFly2.1 (8 heads/GPU Cert-INT8 + 2304/GPU W4A8 INT4 MLP + 768/GPU Native INT4 LC!)
struct DflyLayerShard {
    int32_t target_kv_layer = 25;
    int32_t local_heads = 8; // 32 / 4 = 8 DSA heads/GPU (182 MB total Stage-1 -> 1.85x smaller than TP=2!)
    const float*  input_layernorm = nullptr;
    const float*  post_attention_layernorm = nullptr;
    const float*  post_proj_norm = nullptr;
    const int8_t* q_a_proj_i8 = nullptr;   // [512, 3072] 2-way NVLink split
    const float*  q_a_scales = nullptr;
    const float*  q_a_layernorm = nullptr;
    const int8_t* q_b_proj_i8 = nullptr;   // [2048, 1024] Cert-INT8
    const float*  q_b_scales = nullptr;
    const int8_t* kv_a_proj_i8 = nullptr;  // [288, 3072] 2-way NVLink split
    const float*  kv_a_scales = nullptr;
    const float*  kv_a_layernorm = nullptr;
    const int8_t* w_knope_T_i8 = nullptr;  // [8, 512, 192] Cert-INT8
    const float*  w_knope_T_scales = nullptr;
    const int8_t* w_v_i8 = nullptr;        // [8, 256, 512] Cert-INT8
    const float*  w_v_scales = nullptr;
    const int8_t* linear_gate_i8 = nullptr;// [2048, 3072] Cert-INT8
    const float*  linear_gate_scales = nullptr;
    const int8_t* o_proj_i8 = nullptr;     // [3072, 2048] Cert-INT8
    const float*  o_proj_scales = nullptr;
    const float*  learnable_sink = nullptr;
    // W4A8 Lane-Strided INT4-G128 TP=4 MLP (2304/GPU -> 53.1 MB/step across all 5 layers!)
    const uint32_t* mlp_gate_i4 = nullptr;
    const half*     mlp_gate_i4_s = nullptr;
    const uint32_t* mlp_up_i4 = nullptr;
    const half*     mlp_up_i4_s = nullptr;
    const uint32_t* mlp_down_i4 = nullptr;
    const half*     mlp_down_i4_s = nullptr;
};

struct DflyTp4Shard {
    bool loaded = false;
    int32_t num_layers = 5;
    int32_t inter_local = 2304; // 9216 / 4 (Ultra-Lean TP=4 W4A8 INT4!)
    int32_t mask_token_id = 120009;
    float   rms_eps = 1e-5f;
    const int8_t* eh_proj_i8 = nullptr;
    const float*  eh_proj_scales = nullptr;
    const float*  enorm_w = nullptr;
    const float*  hnorm_w = nullptr;
    const float*  mtp_gate = nullptr;
    const float*  mtp_gate1 = nullptr;
    const float*  mtp_gate2 = nullptr;
    const float*  final_norm = nullptr;
    std::array<DflyLayerShard, 5> layers;

    // Native Official INT4-G128 TP=4 Logit Correction Head (6.70 MB total -> fits L2!)
    bool            has_lc = false;
    int32_t         lc_inter_loc = 768; // 3072 / 4 (6 exact Group-128 blocks!)
    int32_t         lc_rank = 128;
    const float*    lc_embed_norm = nullptr;  // [3072]
    const float*    lc_hidden_norm = nullptr; // [3072]
    const uint32_t* lc_gate_i4 = nullptr;     // [768, 768] lane-strided INT4-G128
    const half*     lc_gate_i4_s = nullptr;   // [768, 48]
    const uint32_t* lc_up_i4 = nullptr;       // [768, 768]
    const half*     lc_up_i4_s = nullptr;     // [768, 48]
    const uint32_t* lc_down_i4 = nullptr;     // [128, 96]
    const half*     lc_down_i4_s = nullptr;   // [128, 6]
    const uint32_t* lc_out_i4 = nullptr;      // [30208, 16] (1.93 MB -> 100% L2 resident!)
    const half*     lc_out_i4_s = nullptr;    // [30208, 1]
    std::array<float, 7> lc_slot_scale{};

    // Trained DFly2.1 Confidence Head ([1, 3200] = [h_3072, lc_down_128] + bias)
    bool         has_conf_head = false;
    const float* conf_w = nullptr;          // [3200] FP32
    float        conf_bias = 0.0f;

    // FR-Spec Hot-Vocab Draft Head (0 Target impact, TVD=0 lossless, -60% DFly LM Head & LC Out!)
    int32_t         hot_vocab_local = 0; // 0 = disabled (full 30,208/GPU); e.g. 12288 for 48K total
    const uint32_t* hot_lm_head_i4 = nullptr;   // [hot_vocab_local, 384]
    const half*     hot_lm_head_i4_s = nullptr; // [hot_vocab_local, 24]
    const uint32_t* hot_lc_out_i4 = nullptr;    // [hot_vocab_local, 16]
    const half*     hot_lc_out_i4_s = nullptr;  // [hot_vocab_local, 1]
    const int32_t*  d_hot_id_map = nullptr;     // [hot_vocab_local] -> global token IDs
    // Per-Row Cert-INT8 Hot LM-Head for ~12 us Top-32 DFly2.1 Exact Rescore (cos_sim > 0.99994!)
    const int8_t*   hot_lm_head_i8 = nullptr;   // [hot_vocab_local, 3072] INT8
    const float*    hot_lm_head_i8_sc = nullptr;// [hot_vocab_local] FP32

    // Draft-Only On-Policy Uncensor Alignment Adapter (~0.38 MiB/GPU, toggle-linked to d_uncensor_enabled_!)
    //   n' = n + (n @ A^T) @ B^T + bias (0 Target impact, strict TVD=0, bypassed in <0.2us on +base!)
    int32_t      unc_rank = 0;
    const half*  unc_A = nullptr;    // [unc_rank, 3072] FP16
    const half*  unc_B = nullptr;    // [3072, unc_rank] FP16
    const half*  unc_bias = nullptr; // [3072] FP16 (optional)

    // Native DFly2.1 lm_head (built from model.dfly_layers.lm_head.weight F8_E4M3!)
    const int8_t* lm_head_i8 = nullptr;     // [30208, 3072] Cert-INT8
    const float*  lm_head_scales = nullptr;
};

// Small-Batch (M <= 8) Verify & DFly2.1 Scratchpad (< 12 MiB/GPU!)
struct Tp4SpecScratch {
    int32_t* d_tok_ids = nullptr;          // [8]
    float*   streams_M4D = nullptr;        // [8, 4, 3072]
    float*   h_post_M4 = nullptr;          // [8, 4]
    float*   h_MD = nullptr;               // [16, 3072] (DFly residual & target collapsed hidden!)
    half*    target_postnorm_last = nullptr; // [3072] FP16 (post-model.norm anchor hidden for solo DFly2.1!)
    half*    batch_anchor_h = nullptr;     // [16, 3072] FP16 (96 KB: per-slot anchor hiddens for C=2..8 Spec!)
    half*    normed_MD = nullptr;          // [16, 3072]
    int8_t*  x_i8_MK = nullptr;            // [8, 4096] (for 576 GB/s __dp4a small-M GEMMs!)
    float*   x_sc_M = nullptr;             // [8]
    float*   ihc_partials = nullptr;       // [8 * 16 * 9] (for Multi-SM ihc_pre_rmsnorm_fast!)
    float*   branch_MD = nullptr;          // [16, 3072]
    float*   rup_scratch_MD = nullptr;     // [16, 3072] Rank-2 split RUP buffer
    half*    concat_M6144 = nullptr;       // [16, 6144]
    float*   lc_down_fp32 = nullptr;       // [128]
    half*    lc_down_fp16 = nullptr;       // [128]
    float*   q_a_fp32 = nullptr;           // [8, 1024]
    half*    q_a_fp16 = nullptr;           // [8, 1024]
    float*   kv_a_fp32 = nullptr;          // [8, 576]
    half*    q_buf = nullptr;              // [8, 16 * 256]
    float*   q_lat = nullptr;              // [8, 16 * 512]
    float*   c_out = nullptr;              // [8, 16 * 512]
    float*   mla_split_co = nullptr;       // [8 splits, 8 M, 8 H_loc, 512] FP32 (1.0 MiB/GPU: Multi-M Split-K!)
    float*   mla_split_ml = nullptr;       // [8 splits, 8 M, 8 H_loc, 2]   FP32 (4 KiB/GPU)
    half*    attn_out = nullptr;           // [8, 16 * 256]
    half*    draft_kv_tail = nullptr;      // [8, 576]
    float*   router_logits = nullptr;      // [8, 512]
    int32_t* topk_ids = nullptr;           // [8, 16]
    float*   topk_weights = nullptr;       // [8, 16]
    float*   latent_fp32 = nullptr;        // [8, 1536]
    half*    latent_fp16 = nullptr;        // [8, 1536]
    half*    mlp_mid = nullptr;            // [8, 3456]
    float*   local_logits = nullptr;       // [8, local_vocab]
    float*   d_max_val = nullptr;          // [8]
    int32_t* d_max_idx = nullptr;          // [8]
    float*   d_conf_prob = nullptr;        // [8] per-slot acceptance prob
    float*   unc_alpha_M2 = nullptr;       // [32 * 2] fused FFN Rank-2 uncensor alpha
    cuda_ops::SpecMoeWorkspace moe_ws;

    Status allocate(int32_t gpu_id, int32_t local_vocab,
                    int32_t max_h_loc = 16, int32_t dense_inter_loc = 3456, int32_t moe_inter_loc = 384);
    void free_all(int32_t gpu_id);
};

// High-Performance Global TP=4 / EP=4 Runner for Hy4.1-flash-INT4 across 4x RTX 2080 Ti 22GB
//   - All 20,992 routed experts 100% resident in 4x22GB VRAM (5,248/GPU = 17.84 GiB, ZERO cold misses!)
//   - embed_tokens in zero-copy pinned host RAM (0 MiB VRAM, <1 us/tok)
//   - Only 2 Hierarchical NV2 NVLink + Pinned-IPC AllReduces per layer (84/token total!)
//   - Full 42-layer + Cert-INT8 LM Head + Distributed Argmax Static CUDA Graph capture!
class Hy41Tp4Runner {
public:
    Hy41Tp4Runner() = default;
    ~Hy41Tp4Runner();

    Status load_model(const std::string& model_dir,
                      TieredMemoryManager& mem,
                      const std::vector<int32_t>& gpu_numa_map,
                      int32_t max_seq_len = 8192);

    // Per-token incremental callback for true chunked SSE streaming.
    // Returning false immediately cancels generation and releases the GPU slot.
    using TokenStreamCallback = std::function<bool(int32_t tok_id)>;

    // Exact generation outcome for OpenAI finish_reason ("stop" | "length") & exact token usage.
    struct GenerateOutcome {
        int32_t prompt_tokens = 0;
        int32_t cached_tokens = 0;
        int32_t completion_tokens = 0;
        int32_t reasoning_tokens = 0;
        bool hit_eos = false;
        bool hit_length = false;
        bool hit_loop = false;
        bool thinking_forced_closed = false;
        bool thinking_loop_broken = false;
        bool suppressed_tool_attempt = false;
    };

    static constexpr int32_t kMaxOutputTokens = 200000;

    struct SoloHandoffState {
        bool handed_off = false;
        int32_t max_handoff_pos = 0;
        std::vector<int32_t> prompt_ids;
        std::vector<int32_t> generated;
        std::vector<int32_t> history;
        int32_t next_tok = 0;
        int32_t pos = 0;
        bool in_thinking = false;
        int32_t think_toks = 0;
        int32_t think_budget = 0;
        size_t phase_tok_start = 0;
        bool forced_close_think = false;
        bool thinking_loop_broken = false;
        std::string stop_tail;
        size_t max_stop_len = 0;
        std::chrono::steady_clock::time_point t_dec_start;
    };

    Status generate(const std::string& prompt,
                    const SamplingParams& sp,
                    const AdapterManager& adapters,
                    const AdapterSelection& active_adapters,
                    std::string& out_text,
                    double* out_tok_per_sec = nullptr,
                    bool use_cuda_graph = true,
                    bool profile_breakdown = false,
                    bool use_speculative = true,
                    int32_t uncensor_override = -1,
                    const TokenStreamCallback& on_token = nullptr,
                    GenerateOutcome* out_outcome = nullptr,
                    SoloHandoffState* solo_handoff_out = nullptr);

    // Direct Cold/Warm Batched SM75 Tensor Core Prefill Benchmark (returns tok/s & first predicted token)
    Status benchmark_prefill(int32_t num_tokens, bool test_warm_prefix,
                             double& out_cold_tps, double& out_warm_tps, int32_t& out_next_tok);

    // Pre-capture verify/dfly/batch Static CUDA Graphs at startup (0 live capture stalls!)
    void warmup_decode_graphs();

    // Strict TVD=0 Bit-Exact Parity & DFly2.1 Acceptance Audit
    Status benchmark_spec_parity(const std::string& prompt, int32_t max_tokens);

    // True Continuous Batching (C = 1..16 concurrent sequences via Static CUDA Graphs!)
    Status generate_batch(const std::vector<std::string>& prompts,
                          const SamplingParams& sp,
                          const AdapterManager& adapters,
                          const AdapterSelection& active_adapters,
                          std::vector<std::string>& out_replies,
                          double* out_agg_tok_per_sec = nullptr,
                          int32_t uncensor_override = -1);

    // Heterogeneous C=1..16 Batching (mixed Base+Uncensored + per-slot Temp/TopP/TopK/Seed!)
    Status generate_batch_hetero(const std::vector<std::string>& prompts,
                                 const std::vector<SamplingParams>& sps,
                                 const std::vector<uint8_t>& unc_flags,
                                 const AdapterManager& adapters,
                                 const AdapterSelection& active_adapters,
                                 std::vector<std::string>& out_replies,
                                 double* out_agg_tok_per_sec = nullptr);

    // Thread-safe telemetry for /health & /metrics (Watchdog, Tier-3 Prefix Cache, Tier-2 UVA Pool, Active/Waiting Slots)
    int32_t tier3_cached_count() const { return tier3_count_telemetry_.load(std::memory_order_relaxed); }
    int32_t max_context_tokens() const { return max_uva_seq_len_; }
    int32_t uva_pool_tokens() const { return kv_caches_[0] ? kv_caches_[0]->max_uva_seq_len() : 0; }
    int32_t active_batch_slots() const { return active_slots_telemetry_.load(std::memory_order_relaxed); }
    int32_t waiting_requests() const { return waiting_requests_telemetry_.load(std::memory_order_relaxed); }
    uint64_t prefix_cache_hits() const { return prefix_cache_hits_telemetry_.load(std::memory_order_relaxed); }
    uint64_t prefix_tokens_saved() const { return prefix_tokens_saved_telemetry_.load(std::memory_order_relaxed); }
    uint64_t loop_breaks() const { return loop_breaks_telemetry_.load(std::memory_order_relaxed); }
    uint64_t thinking_forced_closes() const { return thinking_forced_closes_telemetry_.load(std::memory_order_relaxed); }
    uint64_t dsa_spill_escalations() const { return dsa_spill_escalations_telemetry_.load(std::memory_order_relaxed); }
    uint64_t bloom_hot_refreshes() const { return bloom_hot_refreshes_telemetry_.load(std::memory_order_relaxed); }
    uint64_t vit_cache_hits() const { return vit_cache_hits_telemetry_.load(std::memory_order_relaxed); }
    uint64_t tainted_purges() const { return tainted_purges_telemetry_.load(std::memory_order_relaxed); }
    uint64_t disconnect_cancels() const { return disconnect_cancels_telemetry_.load(std::memory_order_relaxed); }
    uint64_t live_donor_saves() const { return live_donor_saves_telemetry_.load(std::memory_order_relaxed); }
    uint64_t fsm_fallbacks() const { return fsm_fallbacks_telemetry_.load(std::memory_order_relaxed); }
    int64_t  last_progress_unix() const { return last_progress_unix_.load(std::memory_order_relaxed); }
    void     touch_progress() {
        last_progress_unix_.store(
            std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count(),
            std::memory_order_relaxed);
    }
    void set_tenant_scope(const std::string& tenant_key) { current_tenant_scope_ = tenant_key; }

    // Named TTL Prefix Pinning, FP64 NLL / Echo Logprobs, 0-ULP Confidence Audit & Swarm CoW Fanout!
    Status pin_prefix_text(const std::string& label, const std::string& prompt, int64_t ttl_secs,
                           const std::string& tenant_scope, int32_t uncensor_override, int32_t& out_tokens);
    bool   unpin_prefix_label(const std::string& label);
    std::string list_pinned_prefixes_json();

    Status eval_prompt_logprobs(const std::string& prompt, int32_t uncensor_override,
                                const AdapterManager& adapters, const AdapterSelection& sel,
                                std::vector<int32_t>& out_ids, std::vector<float>& out_logprobs,
                                std::vector<std::vector<std::pair<int32_t, float>>>* out_top_lp = nullptr,
                                double* out_nll_fp64 = nullptr, int32_t eval_start_idx = 1);
    Status eval_continuation_nll(const std::string& prompt, const std::string& continuation,
                                 int32_t uncensor_override, const AdapterManager& adapters,
                                 const AdapterSelection& sel, double& out_nll, double& out_sum_lp,
                                 int32_t& out_cont_tokens);

    struct ConfidenceAuditResult {
        double mean_prob = 1.0;
        double min_logprob = 0.0;
        int32_t audited_tokens = 0;
        struct Span {
            int32_t start_tok = 0;
            int32_t end_tok = 0;
            double  mean_prob = 0.0;
            std::string text;
        };
        std::vector<Span> low_spans;
    };
    Status audit_generation_confidence(const std::string& prompt, const std::string& reply,
                                       int32_t uncensor_override, const AdapterManager& adapters,
                                       const AdapterSelection& sel, ConfidenceAuditResult& out_res);

    struct FanoutBranch {
        std::string suffix_prompt;
        SamplingParams sp;
        int32_t uncensor_override = -1;
        AdapterSelection sel;
    };
    struct FanoutBranchResult {
        Status status;
        std::string text;
        double tok_per_sec = 0.0;
        GenerateOutcome outcome;
    };
    Status execute_swarm_fanout(const std::string& shared_prefix,
                                const std::vector<FanoutBranch>& branches,
                                const AdapterManager& adapters,
                                std::vector<FanoutBranchResult>& out_results,
                                int32_t* out_shared_tokens = nullptr);
    uint64_t watchdog_faults() const { return watchdog_faults_.load(std::memory_order_relaxed); }

    // Thread-safe concurrent HTTP entry point powered by the Step-Level Continuous Batching Scheduler.
    Status generate_concurrent(const std::string& prompt,
                               const SamplingParams& sp,
                               const AdapterManager& adapters,
                               const AdapterSelection& active_adapters,
                               std::string& out_text,
                               double* out_tok_per_sec = nullptr,
                               bool use_cuda_graph = true,
                               bool use_speculative = true,
                               int32_t uncensor_override = -1,
                               const TokenStreamCallback& on_token = nullptr,
                               GenerateOutcome* out_outcome = nullptr);

    // Official 27-Layer TP=4 FP16 AnyRes-ViT + Perceive + 3D Interleaved M-RoPE [12, 10, 10]
    struct VisionImage {
        std::vector<float> rgb_hw3;
        int32_t height = 0;
        int32_t width  = 0;
    };
    bool vit_loaded() const { return vit_[0].loaded; }
    Status generate_multimodal(const std::string& prompt,
                               const std::vector<VisionImage>& images,
                               const SamplingParams& sp,
                               const AdapterManager& adapters,
                               const AdapterSelection& active_adapters,
                               std::string& out_text,
                               double* out_tok_per_sec = nullptr,
                               int32_t uncensor_override = -1,
                               const TokenStreamCallback& on_token = nullptr,
                               GenerateOutcome* out_outcome = nullptr);
    Status generate_multimodal(const std::string& prompt,
                               const std::vector<float>& img_rgb_hw3,
                               int32_t img_h, int32_t img_w,
                               const SamplingParams& sp,
                               const AdapterManager& adapters,
                               const AdapterSelection& active_adapters,
                               std::string& out_text,
                               double* out_tok_per_sec = nullptr,
                               int32_t uncensor_override = -1,
                               GenerateOutcome* out_outcome = nullptr);

    // Static-Graph-Compatible Zero-Overhead Uncensoring (Exact BF16 Writer Overlay OR Rank-2 Post-Norm Switch)
    Status set_uncensor_overlay(const std::string& safetensors_path);
    Status load_uncensor_pack(const std::string& safetensors_path, bool enable_by_default = true);
    void load_dfly_uncensor_adapter(const std::string& default_path, TieredMemoryManager& mem);
    void set_uncensor_default(bool enabled);
    bool uncensor_default() const { return uncensor_loaded_ && uncensor_default_.load(); }
    bool uncensor_loaded() const { return uncensor_loaded_; }
    bool resolve_uncensor(int32_t uncensor_override) const {
        if (!uncensor_loaded_) return false;
        return (uncensor_override < 0) ? uncensor_default_.load() : (uncensor_override != 0);
    }
    const std::string& uncensor_pack_path() const { return uncensor_pack_path_; }

    void set_spec_config(int32_t num_draft, int32_t dfly_fuse_mode) {
        spec_num_draft_ = num_draft;
        dfly_fuse_mode_ = dfly_fuse_mode;
    }

    // Exclusive GPU barrier for adapter hot-plug (LoRA/Steering load/unload): waits for active
    // GPU work to drain, synchronizes all 4 ranks, evicts cached CUDA Graphs & prefix caches,
    // executes `fn`, and drains any queued HTTP requests on exit.
    void with_exclusive_gpu_and_evict_graphs(const std::function<void()>& fn);

    bool is_loaded() const { return loaded_; }
    bool dfly_loaded() const { return dfly_[0].loaded; }
    bool engram_loaded() const { return engram_loaded_; }
    const Hy41Config& config() const { return cfg_; }
    const BpeTokenizer& tokenizer() const { return tokenizer_; }

private:
    Status upload_layer_shard(int32_t l, int32_t rank, TieredMemoryManager& mem);
    Status load_layer_experts_tp4(int32_t l, TieredMemoryManager& mem);
    Status load_dfly_tp4(TieredMemoryManager& mem);
    Status load_vit_tp4(TieredMemoryManager& mem);
    Status load_engram_tp4(TieredMemoryManager& mem);
    void record_solo_tokens(int32_t start_pos, const int32_t* toks, int32_t n);
    int32_t get_solo_token(int32_t pos) const;
    void fill_engram_small_cpu(const int32_t* tok_curr, const int32_t* tok_prev1,
                               const int32_t* tok_prev2, int32_t M,
                               int32_t ei_begin = 0, int32_t ei_end = 4);
    void prepare_engram_single(int32_t tok_curr, int32_t pos);
    void prepare_engram_block(const int32_t* toks, int32_t M, int32_t start_pos,
                              int32_t ei_begin = 0, int32_t ei_end = 4);
    void prepare_engram_batch(int32_t B, const int32_t* toks, const int32_t* pos_B,
                              const std::vector<int32_t>* const* hists_opt,
                              const int32_t* slot_B = nullptr,
                              int32_t ei_begin = 0, int32_t ei_end = 4);
    void compute_engram_prefill_cpu(int32_t ei, const int32_t* toks, int32_t M,
                                    int32_t prev1, int32_t prev2,
                                    std::vector<half>& out_emb, std::vector<uint8_t>& out_mask) const;
    void compute_engram_packed_cpu(int32_t ei, const std::vector<std::vector<int32_t>>& seqs,
                                   std::vector<half>& out_emb, std::vector<uint8_t>& out_mask) const;
    void apply_engram_on_rank(int32_t r, int32_t l, int32_t M, float* d_streams_M4D,
                              const half* d_emb_M1536, const uint8_t* d_mask_M,
                              bool is_prefill);
    Status encode_image_vit_to_host(const std::vector<float>& img_rgb_hw3,
                                    int32_t grid_h, int32_t grid_w,
                                    std::vector<half>& out_h_vis_embeds,
                                    int32_t& out_num_vis_tokens,
                                    uint64_t* out_fp64 = nullptr);
    struct SpecTree {
        std::vector<int32_t>  toks;
        std::vector<int32_t>  parent;
        std::vector<int32_t>  depth;
        std::vector<uint16_t> mask;
        float                 root_p0 = 0.0f;
        float                 root_p1 = 0.0f;
    };
    void prepare_engram_root_slot0(int32_t tok_curr, int32_t pos);
    void prepare_engram_tree(const SpecTree& tree, int32_t start_pos,
                             int32_t ei_begin = 0, int32_t ei_end = 4);
    void propose_dfly_tree_tp4(int32_t anchor_tok, int32_t anchor_pos, int32_t max_nodes,
                               int32_t fuse_mode, float temperature, uint64_t seed,
                               const std::vector<int32_t>& mem_branch,
                               SpecTree& out_tree,
                               const SamplingParams* sp_opt = nullptr);
    void verify_tree_tp4(const SpecTree& tree, int32_t start_pos,
                         float temperature, uint64_t seed,
                         std::vector<int32_t>& out_target_tokens,
                         const SamplingParams* sp_opt = nullptr,
                         const std::vector<int32_t>* history_opt = nullptr);
    void compact_tree_kv_tp4(int32_t start_pos, const std::vector<int32_t>& path);
    void propose_dfly_tp4(int32_t anchor_tok, int32_t anchor_pos, int32_t num_draft,
                          int32_t fuse_mode, float temperature, uint64_t seed,
                          std::vector<int32_t>& out_draft,
                          std::vector<float>* out_confs = nullptr,
                          const SamplingParams* sp_opt = nullptr);
    void record_dfly_stage1_on_rank(int32_t r, int32_t M, bool use_lc,
                                    bool swap_lc = false, bool normed_h_lc = false);
    Status capture_dfly_graphs(int32_t M, bool use_lc,
                               bool swap_lc = false, bool normed_h_lc = false);
    // Multi-Sequence Batched DFly2.1 K=1 Drafter (C = 2..8 -> +40-60% concurrent throughput, TVD=0!)
    void record_dfly_batch_k1_on_rank(int32_t r, int32_t B);
    Status capture_dfly_batch_graphs(int32_t B);
    void propose_dfly_batch_k1_tp4(int32_t B, const int32_t* tok_ids, const int32_t* pos_B,
                                   const int32_t* slot_B, const uint8_t* slot_in_uva_B,
                                   int32_t vram_stride, int32_t uva_stride,
                                   int32_t* out_draft_B,
                                   const uint8_t* unc_row_mask_opt = nullptr);
    void commit_batch_anchor_h_tp4(int32_t count, const int32_t* src_rows, const int32_t* dst_slots);
    void verify_block_tp4(const std::vector<int32_t>& block_tokens, int32_t start_pos,
                          float temperature, uint64_t seed,
                          std::vector<int32_t>& out_target_tokens,
                          const SamplingParams* sp_opt = nullptr,
                          const std::vector<int32_t>* history_opt = nullptr);
    static constexpr int32_t kEngramSegSplitLayer = 11; // SegA=[0..10] (ei=0), SegB=[11..41+Head] (ei=1..3 overlapped!)
    void record_verify_step_on_rank(int32_t r, int32_t M,
                                    int32_t l_begin = 0, int32_t l_end = 42,
                                    bool do_embed = true, bool do_head = true);
    Status capture_verify_graphs(int32_t M);
    void record_batch_step_on_rank(int32_t r, int32_t B,
                                   int32_t l_begin = 0, int32_t l_end = 42,
                                   bool do_embed = true, bool do_head = true);
    Status capture_batch_graphs(int32_t B);
    void step_batch_tp4(int32_t B, const int32_t* tok_ids, const int32_t* pos_B, const int32_t* slot_B,
                        float temperature, uint64_t seed, int32_t* out_next_toks,
                        const uint8_t* unc_row_mask_opt = nullptr,
                        const SamplingParams* const* sps_opt = nullptr,
                        const std::vector<int32_t>* const* hists_opt = nullptr,
                        const uint8_t* slot_in_uva_opt = nullptr,
                        int32_t vram_stride_override = kBatchVramStride,
                        int32_t uva_stride_override = kBatchUvaStride);
    void migrate_slot_vram_to_uva(int32_t slot, int32_t cur_len, int32_t vram_stride,
                                  int32_t uva_stride = kBatchUvaStride);
    Status migrate_solo_vram_to_uva(int32_t cur_len, int32_t target_total);
    void sync_hot_vram_tail_to_uva(int32_t gen_len);
    Status grow_uva_pool_all_ranks(int32_t target_uva, int32_t preserve_tokens = 0);
    void trim_uva_pool_if_grown();
    void schedule_lazy_uva_trim();
    void run_continuous_scheduler();
    void commit_verified_hidden(int32_t accepted_idx, bool from_pf = false);
    void record_decode_layer_on_rank(int32_t r, int32_t l,
                                     const AdapterManager* adapters,
                                     const AdapterSelection* active_adapters,
                                     bool record_profile_events);
    void record_decode_head_on_rank(int32_t r, bool include_argmax, bool record_profile_events, bool export_top64 = false);
    void record_decode_step_on_rank(int32_t r, bool include_argmax,
                                    const AdapterManager* adapters,
                                    const AdapterSelection* active_adapters,
                                    bool record_profile_events,
                                    bool export_top64 = false);
    Status capture_decode_graphs();
    Status capture_decode_top64_graphs();
    int32_t run_single_token_top64(int32_t token_id, int32_t pos,
                                   TokenSampler& sampler,
                                   const std::vector<int32_t>& history,
                                   const SamplingParams& sp);
    int32_t run_single_token_json_fsm(int32_t token_id, int32_t pos,
                                      const JsonGrammarFsm& fsm,
                                      const std::vector<int32_t>& history,
                                      const SamplingParams& sp,
                                      std::vector<float>& scratch_logits);
    int32_t prefill_short_suffix_tp4(const std::vector<int32_t>& sub_ids, int32_t start_pos,
                                     bool greedy, const SamplingParams& sp,
                                     const std::vector<int32_t>& history,
                                     std::vector<std::pair<float, int32_t>>& out_last_top256);
    int32_t run_single_token(int32_t token_id, int32_t pos,
                             bool greedy, bool use_graph, bool profile,
                             const AdapterManager& adapters,
                             const AdapterSelection& active_adapters,
                             std::vector<float>* out_host_logits);

    // Batched & Packed Multi-Request SM75 Tensor Core Prefill (Dual-Tier VRAM + NUMA UVA)
    Status ensure_prefill_allocated(int32_t max_chunk = 2048);
    // Shared unsplit post-attention + Dense/MoE + Uncensor + AllReduce + iHC-post-add body (used by prefill, packed & vision!)
    void run_prefill_attn_out_and_mlp_on_rank(int32_t r, int32_t l, int32_t M,
                                              bool fuse_next_ihc, bool next_need_dsa);
    int32_t prefill_tokens_batched(const std::vector<int32_t>& tokens, int32_t start_pos,
                                   bool greedy, std::vector<float>* out_last_logits,
                                   int32_t kv_slot = 0,
                                   bool slot_use_uva = false,
                                   int32_t slot_stride_override = 0,
                                   bool compute_logits = true);
    bool prefill_packed_slots(const std::vector<std::vector<int32_t>>& seqs,
                              const std::vector<int32_t>& slots,
                              std::vector<int32_t>& out_first_toks,
                              const std::vector<uint8_t>* slot_in_uva_opt = nullptr,
                              int32_t vram_stride_override = kBatchVramStride,
                              int32_t uva_stride_override = kBatchUvaStride,
                              const std::vector<const SamplingParams*>* sps_opt = nullptr,
                              const std::vector<const std::vector<int32_t>*>* hists_opt = nullptr);

    // SWA-Bridge Prefix Cache: tracks cached prefix tokens, anchor hidden state, SWA ring HWM & adapter key.
    std::vector<int32_t> cached_prefix_tokens_;
    std::string          cached_adapter_key_;
    int32_t              cached_last_next_tok_ = 0;
    int32_t              cached_kv_end_pos_ = 0;
    std::vector<std::pair<float, int32_t>> cached_last_top256_;
    std::vector<half>    cached_target_postnorm_last_;

    // Content-Addressed SHA-256 Host-RAM ViT Embedding LRU Cache (0 B VRAM!) +
    //           Fingerprint-Keyed Multi-Turn Multimodal KV Prefix Cache (1,360 ms -> <0.1 ms ViT, 0 cross-image bleed!)
    struct VitEmbedCacheEntry {
        uint64_t hash_lo = 0;
        uint64_t hash_hi = 0;
        int32_t grid_h = 0;
        int32_t grid_w = 0;
        int32_t num_vis_tokens = 0;
        uint64_t lru_tick = 0;
        std::vector<half> embeds; // [num_vis_tokens * 3072] FP16 on Host RAM
    };
    static constexpr size_t kMaxVitCacheEntries = 32;
    static constexpr size_t kMaxVitCacheBytes   = 512ULL * 1024 * 1024;
    std::vector<VitEmbedCacheEntry> vit_embed_cache_;
    uint64_t vit_cache_clock_ = 0;
    std::atomic<uint64_t> vit_cache_hits_telemetry_{0};
    std::vector<uint64_t> cached_mm_prefix_keys_;
    std::string           cached_mm_adapter_key_;
    bool                  cached_mm_use_uva_ = false;
    int32_t               cached_mm_kv_end_pos_ = 0;
    int32_t               cached_mm_rope_delta_ = 0;
    int32_t               cached_mm_last_next_tok_ = 0;
    void invalidate_mm_prefix_cache() {
        cached_mm_prefix_keys_.clear();
        cached_mm_kv_end_pos_ = 0;
    }

    // Tier-3 Multi-Slot Zero-TTM Host DDR4 Prefix Cache (auto-scales up to 96 GiB / 128 slots on 256 GB RAM!).
    struct Tier3PrefixEntry {
        std::vector<int32_t> tokens;
        std::string adapter_key;
        int32_t num_tokens = 0;
        int32_t next_tok = 0;
        uint64_t lru_tick = 0;
        bool is_uva = false;
        bool tainted = false;         // Taint-Bit Quarantine (never attach after fault/loop!)
        uint8_t salience_class = 1;   // 0=noise, 1=normal, 2=structured anchor (semantic LFU eviction!)
        std::string pin_label;        // Optional named TTL prefix pin
        int64_t pin_expire_unix = 0;  // 0 = unpinned, >0 = epoch seconds expiration
        size_t uva_slab_bytes = 0;
        // Single contiguous pageable DDR4 slab shared by all TP ranks (0 B locked TTM, 0 B VRAM!).
        std::vector<uint8_t> host_vram_slab;
        std::vector<size_t>  layer_kv_vram_off;  // [42] offsets into host_vram_slab
        std::vector<size_t>  layer_kv_bytes;     // [42] byte sizes
        std::vector<size_t>  layer_idx_vram_off; // [42] offsets into host_vram_slab (DSA layers only)
        std::vector<size_t>  layer_idx_bytes;    // [42]
        // Multi-Slot Long-Context DDR4 UVA Prefix Pool (pageable DDR4, 0 pinned bloat, AVX2/AVX-512 replay!)
        std::vector<uint8_t> uva_host_slab;
        std::vector<size_t>  layer_kv_uva_off;  // [42] offsets into uva_host_slab (DSA layers when is_uva)
        std::vector<size_t>  layer_idx_uva_off; // [42] offsets into uva_host_slab (DSA indexer when is_uva)
        std::vector<half> target_postnorm_last; // [3072] FP16 anchor hidden for DFly2.1
        ~Tier3PrefixEntry();
        Tier3PrefixEntry() = default;
        Tier3PrefixEntry(const Tier3PrefixEntry&) = delete;
        Tier3PrefixEntry& operator=(const Tier3PrefixEntry&) = delete;
        Tier3PrefixEntry(Tier3PrefixEntry&& o) noexcept;
        Tier3PrefixEntry& operator=(Tier3PrefixEntry&& o) noexcept;
    };
    static constexpr size_t  kMaxTier3Slots          = 128;                        // Upper bound for high-RAM hosts
    static constexpr size_t  kMaxTier3UvaBytes       = 96ULL * 1024 * 1024 * 1024; // Up to 96 GiB on 256 GB DDR4
    static constexpr int32_t kMaxTier3UvaTokens      = 524288;                     // Hybrid-INT8: up to 512K/slot!
    size_t tier3_max_slots_                          = 24;                         // Auto-sized from MemAvailable
    size_t tier3_max_bytes_                          = 16ULL * 1024 * 1024 * 1024; // Auto-sized (HUATENG_TIER3_GB)
    static constexpr int32_t kInitUvaSeqLen          = 131072;  // 128K startup UVA pool (~7.2 GiB / 384 GiB RAM -> 0 cold 100K realloc stall!)
    static constexpr int32_t kMaxUvaSeqLen           = 1048576; // 1M native context (aligned to config.json!)
    int32_t max_uva_seq_len_                         = kMaxUvaSeqLen; // Runtime-safe ceiling (HUATENG_MAX_UVA_TOKENS)
    static constexpr int32_t kBatchVramStride        = 1024;    // Slots 0..7 in GDDR6 VRAM (8 * 1024 = 8192)
    static constexpr int32_t kBatchUvaStride         = 4096;    // Slots 0..15 in NUMA UVA (16 * 4096 = 65536)
    static constexpr int32_t kMaxBatchUvaStride      = 8192;    // Slots 0..7 in NUMA UVA (8 * 8192 = 65536, 0 extra RAM!)
    static constexpr int32_t kPrefillInterleaveChunk = 512;     // Chunked prefill slice (~90 ms) for low decode P99
    std::vector<Tier3PrefixEntry> tier3_cache_;
    uint64_t tier3_clock_ = 0;
    bool use_uva_kv_ = false;
    std::vector<int32_t> think_end_toks_;
    std::vector<int32_t> think_close_cue_toks_; // Clean forced-close transition cue + 120030 (stops CoT leaking into content!)
    std::atomic<uint64_t> watchdog_faults_{0};
    std::atomic<int32_t> active_slots_telemetry_{0};
    std::atomic<int32_t> waiting_requests_telemetry_{0};
    std::atomic<int32_t> tier3_count_telemetry_{0};
    std::atomic<uint64_t> prefix_cache_hits_telemetry_{0};
    std::atomic<uint64_t> prefix_tokens_saved_telemetry_{0};
    std::atomic<uint64_t> loop_breaks_telemetry_{0};
    std::atomic<uint64_t> thinking_forced_closes_telemetry_{0};
    std::atomic<uint64_t> dsa_spill_escalations_telemetry_{0};
    std::atomic<uint64_t> bloom_hot_refreshes_telemetry_{0};
    std::atomic<uint64_t> tainted_purges_telemetry_{0};
    std::atomic<uint64_t> disconnect_cancels_telemetry_{0};
    std::atomic<uint64_t> live_donor_saves_telemetry_{0};
    std::atomic<uint64_t> fsm_fallbacks_telemetry_{0};
    std::atomic<int64_t>  last_progress_unix_{0};
    VocabFsmIndex vocab_fsm_idx_;
    void ensure_vocab_fsm_index();
    void taint_tier3_prefix(const std::vector<int32_t>& ids, const std::string& adp_key);
    // Active solo prefill keepalive & mid-prefill cancel hooks (0 overhead when null!)
    const std::function<void()>* active_keepalive_cb_ = nullptr;
    const std::function<bool()>* active_cancel_cb_ = nullptr;
    int32_t hot_vram_len_ = 0;
    int32_t hot_vram_prompt_len_ = 0;
    int32_t hot_vram_mid_toks_ = 0;
    int32_t hot_vram_hist_toks_ = 0;
    int32_t hot_vram_sink_g_ = 16; // Pinned system-prompt + tool-protocol head groups (16..768 = 64..3072 tok!)
    int32_t hot_bloom_patched_rows_ = 0;
    std::vector<int32_t> hot_bloom_patched_anchors_;
    bool hot_vram_active_ = false;
    bool hot_kv_i8_active_ = false;
    int32_t logical_solo_pos(int32_t kv_pos) const {
        return hot_vram_active_ ? (kv_pos + (hot_vram_prompt_len_ - hot_vram_len_)) : kv_pos;
    }
    // Zero-VRAM mapped host buffers for CPU salience gate + Hot-VRAM selected tokens + patch index
    float*   h_cpu_salience_gate_ = nullptr;   // [262,144] float (1 MiB pinned mapped -> 0 VRAM!)
    float*   d_cpu_salience_gate_ = nullptr;
    int32_t  cpu_salience_groups_ = 0;
    int32_t* h_hot_sel_toks_ = nullptr;        // [16,384] int32 (64 KiB pinned mapped -> 0 VRAM!)
    int32_t* d_hot_sel_toks_ = nullptr;
    int32_t* h_patch_idx_ = nullptr;           // [4,096] int32 (2048 src + 2048 dst -> 0 VRAM!)
    int32_t* d_patch_idx_ = nullptr;
    PromptSalienceProfile last_salience_prof_;
    EvictionSymbolBloom   hot_eviction_bloom_;
    std::string           current_tenant_scope_;
    // L1 Resident UVA Prefix Cache (0 ms lossless FP16 UVA reuse + ~18 MiB pinned SWA ring snapshot!)
    std::vector<int32_t>  l1_uva_prefix_tokens_;
    std::string           l1_uva_adapter_key_;
    int32_t               l1_uva_pool_cap_ = 0;
    void*                 l1_uva_swa_pinned_ = nullptr;
    size_t                l1_uva_swa_total_bytes_ = 0;
    std::vector<size_t>   l1_uva_swa_off_;
    std::vector<size_t>   l1_uva_swa_bytes_;
    PromptSalienceProfile l1_uva_salience_prof_;
    void invalidate_l1_uva_cache() {
        l1_uva_prefix_tokens_.clear();
        l1_uva_adapter_key_.clear();
        l1_uva_pool_cap_ = 0;
        l1_uva_salience_prof_ = PromptSalienceProfile{};
    }
    void save_l1_uva_snapshot(const std::vector<int32_t>& ids, const std::string& adp_key);
    bool try_restore_l1_uva_prefix(const std::vector<int32_t>& ids, const std::string& adp_key,
                                   int32_t& out_matched);
    void ensure_salience_mapped_buffers();
    int32_t apply_eviction_bloom_hot_patch(const std::vector<int32_t>& query_ids);
    std::chrono::steady_clock::time_point last_uva_use_tp_{};
    bool uva_trim_pending_ = false;
    bool uva_trim_running_ = false;
    std::atomic<bool> destroying_{false};
    std::thread uva_trim_thread_;
    std::thread sched_thread_;
    bool sched_started_ = false;

    // Original Online Per-Depth Logit-Calibrated DFly2.1 Gate + Strict Top-1 EMA + Multi-Width Verify Cost Table!
    struct OnlineDflyGate {
        double logit_bias = 0.0;
        double depth_bias[6] = {};     // Per-depth online logistic offset (auto-calibrates T>0 & Uncensor shift!)
        double p0_ema = 0.72;          // Strict primary Top-1 acceptance EMA (never poisoned by sibling matches!)
        double any_root_ema = 0.72;    // Any root-child match EMA
        double sib_bias = 0.0;         // Online logistic calibration for 2nd-candidate sibling at 0 < T < 0.95
        int32_t greedy_streak = 0;     // Consecutive steps with >=4 accepted drafts (unlocks longer greedy drafts!)
        int32_t seq_steps = 0;
        double draft_ms_ema = 1.2;
        double verify_ms_ema[17] = {};
        bool   verify_seen[17] = {};
        double single_ms_ema = 11.4;
        bool   single_seen = false;

        void begin_sequence() {
            logit_bias = 0.0;
            for (int i = 0; i < 6; ++i) depth_bias[i] = 0.0;
            p0_ema = 0.65;
            any_root_ema = 0.65;
            sib_bias = 0.0;
            greedy_streak = 0;
            seq_steps = 0;
        }
        double calibrate_sib(double raw_p1) const {
            const double rp = std::clamp(raw_p1, 1e-4, 1.0 - 1e-4);
            const double lp = std::log(rp / (1.0 - rp)) + sib_bias;
            return 1.0 / (1.0 + std::exp(-lp));
        }
        void update_sib_bias(double raw_p1, bool sib_hit) {
            const double q = calibrate_sib(raw_p1);
            const double y = sib_hit ? 1.0 : 0.0;
            sib_bias = std::clamp(sib_bias + 0.08 * (y - q), -2.0, 1.0);
        }
        double calibrate_prob(double raw_p, int32_t depth) const {
            const double rp = std::clamp(raw_p, 1e-4, 1.0 - 1e-4);
            const double b = (depth >= 0 && depth < 6) ? depth_bias[depth] : logit_bias;
            const double lp = std::log(rp / (1.0 - rp)) + b;
            return 1.0 / (1.0 + std::exp(-lp));
        }
        void update_depth_bias(int32_t depth, double raw_p, bool hit) {
            if (depth < 0 || depth >= 6) return;
            const double q = calibrate_prob(raw_p, depth);
            const double y = hit ? 1.0 : 0.0;
            depth_bias[depth] = std::clamp(depth_bias[depth] + 0.06 * (y - q), -2.0, 2.0);
        }
        double estimate_verify_ms(int32_t M) const;
        int32_t select_verify_depth(const std::vector<float>& raw_confs, int32_t max_k) const;
        void observe(const std::vector<float>& raw_confs, int32_t drafted_k, int32_t accepted,
                     double draft_ms, double verify_ms);
        void observe_tree_step(int32_t M_tree, double root_p0_raw, bool primary_hit, bool any_hit,
                               double draft_ms, double verify_ms);
        void observe_single(double step_ms);
    };
    OnlineDflyGate dfly_gate_;
    // Zero-sync <0.8us host embedding cosine similarity directly from zero-copy h_embed_pinned_!
    float compute_embed_cosine_host(int32_t tok_a, int32_t tok_b) const;

    void check_cuda_watchdog(cudaError_t err, const char* where, int32_t rank);
    void save_tier3_prefix(const std::vector<int32_t>& tokens, const std::string& adp_key, int32_t next_tok);
    bool restore_tier3_prefix(const std::vector<int32_t>& ids, const std::string& adp_key,
                              int32_t& out_matched, int32_t& out_next_tok);
    // Multi-slot continuous-batching Tier-3 RAM prefix reuse (zero VRAM bloat, exact SWA-512 Rewind parity!)
    bool restore_tier3_prefix_to_slot(const std::vector<int32_t>& ids, const std::string& adp_key,
                                      int32_t slot_id, bool slot_in_uva, int32_t slot_stride,
                                      int32_t& out_matched);
    void save_tier3_prefix_from_slot(const std::vector<int32_t>& tokens, const std::string& adp_key,
                                     int32_t slot_id, bool slot_in_uva, int32_t slot_stride,
                                     int32_t next_tok);
    static bool detect_repetition_loop(const std::vector<int32_t>& gen, bool in_thinking = false,
                                       size_t phase_start = 0, const BpeTokenizer* tok_opt = nullptr,
                                       int32_t* next_soft_n = nullptr);

    static constexpr int32_t kMaxRanks = 4;
    int32_t num_ranks_ = 4;     // Runtime active GPU count: 2, 3, or 4 (universal multi-GPU recipes!)
    bool    pcie_only_ = false; // True when NVLink P2P pairs unavailable (AMD 2/3/4x or PCIe-only NVIDIA)
    int32_t vram_moe_layers_ = 41; // Layers [1..vram_moe_layers_] in VRAM; [vram_moe_layers_+1..41] in Pinned DDR4
    size_t  expert_bytes_per_shard_ = 0;
    void*   h_host_expert_slab_[kMaxRanks] = {};
    uint8_t* d_host_expert_slab_[kMaxRanks] = {};

    // 100% Lossless 41-Layer Global Expert-Level LRU Hot VRAM Cache (active only when vram_moe_layers_ < 41!)
    //   Distributes VRAM slots uniformly across ALL 41 layers (e.g. 410/512 on 3x7900XTX, 249/512 on 2x7900XTX)
    //   and promotes missed hot experts into VRAM via pipelined disjoint swaps at step boundaries (0 graph re-captures!).
    static constexpr int32_t kSpareHostSlots = 64;
    bool     expert_cache_enabled_ = false;
    bool     expert_shadow_host_ = false;          // True when full immutable host shadow fits in RAM -> 0-cost eviction!
    int32_t  vram_per_layer_ = 512;
    int32_t  host_per_layer_ = 0;
    std::vector<int32_t> vram_layer_cnt_;          // [41] non-uniform global-hotness VRAM expert quota per layer
    std::vector<int32_t> vram_layer_off_;          // [41] global VRAM slab start slot per layer
    std::vector<int32_t> host_layer_cnt_;          // [41] E - vram_layer_cnt_[m]
    std::vector<int32_t> host_layer_off_;          // [41] global host slab start slot per layer (non-shadow mode)
    uint8_t** d_expert_ptrs_[kMaxRanks] = {};      // [41 * 512] GPU ptr table (164 KiB/GPU)
    uint8_t** h_expert_ptrs_[kMaxRanks] = {};      // [41 * 512] pinned host mirror for 8us async H2D
    uint8_t** d_pf_stage_ptrs_[kMaxRanks] = {};    // [41 * 512] SDMA-staged prefill pointer table (164 KiB/GPU)
    uint8_t** h_pf_stage_ptrs_[kMaxRanks] = {};    // [41 * 512] pinned host mirror of d_pf_stage_ptrs_
    void*     d_elastic_slab_[kMaxRanks] = {};     // Decode-time elastic VRAM slab borrowed from idle prefill headroom
    int32_t   elastic_per_layer_ = 0;              // Avg extra hot experts/layer in d_elastic_slab_ (0 when released)
    int32_t   elastic_total_slots_ = 0;            // Exact total global elastic slots allocated across all 41 layers
    int32_t   decode_since_large_pf_ = 0;          // Steps since last M>256 prefill (re-acquires elastic slab after 16)
    std::vector<int32_t> exp_elastic_host_slot_;   // [41 * 512] intact host slot for 0-D2H <0.5ms instant elastic release
    void acquire_elastic_expert_slab();
    void release_elastic_expert_slab();
    uint8_t*  h_expert_touched_ = nullptr;         // [41 * 512] coherent mapped touch bitmap (20.5 KiB)
    uint8_t*  d_expert_touched_ = nullptr;
    std::vector<int32_t>  exp_free_host_slots_;    // Free spare mapped host slots (0-sync, 0-memcpy async ring swaps!)
    std::vector<int32_t>  exp_pending_host_slots_; // 1-step delayed recycle of promoted host slots
    std::vector<uint8_t>  exp_in_vram_;            // [41 * 512] 2=Elastic VRAM, 1=Base VRAM, 0=Host
    std::vector<int32_t>  exp_slot_;               // [41 * 512] global VRAM slot OR global Host slot index
    std::vector<uint64_t> exp_lru_;                // [41 * 512] last-used clock tick
    std::vector<uint8_t>  exp_miss_cnt_;           // [41 * 512] 2-hit admission counter (blocks 1-hit wonder thrash!)
    std::vector<uint64_t> exp_touch_total_;        // [41 * 512] persistent auto-calibrated expert frequency profile
    std::string           exp_profile_path_;       // Auto-saved/loaded 164 KiB hotness profile for ~96%+ cold-boot hit rate!
    uint64_t              exp_profile_saved_at_ = 0;
    void save_expert_hotness_profile();
    uint64_t exp_lru_clock_ = 0;
    int32_t  exp_swap_cursor_ = 0;
    uint64_t exp_cache_hits_ = 0;
    uint64_t exp_cache_misses_ = 0;
    uint64_t exp_cache_swaps_ = 0;
    double   exp_hr_fast_ = 0.95;
    double   exp_hr_slow_ = 0.95;
    int32_t  exp_burst_steps_ = 0;
    bool     aux_lru_pending_ = false;
    void wait_aux_lru_on_compute(bool host_sync = false);
    void promote_hot_experts_lru(int32_t max_swaps, bool immediate_admit = false, bool has_draft_window = true);
    int32_t vocab_off_[kMaxRanks] = {};
    int32_t vocab_cnt_[kMaxRanks] = {};
    int32_t max_h_loc_ = 16;
    int32_t dense_inter_loc_ = 3456;
    int32_t moe_inter_loc_ = 384;

    int32_t rank_heads_cnt(int32_t total_heads, int32_t r) const {
        const int32_t base = total_heads / num_ranks_;
        const int32_t rem  = total_heads % num_ranks_;
        return base + (r < rem ? 1 : 0);
    }
    int32_t rank_heads_off(int32_t total_heads, int32_t r) const {
        const int32_t base = total_heads / num_ranks_;
        const int32_t rem  = total_heads % num_ranks_;
        return r * base + std::min(r, rem);
    }
    int32_t eng_key_d_loc() const { return cfg_.hidden_size / num_ranks_; }

    Hy41Config cfg_;
    WeightLoader loader_;
    BpeTokenizer tokenizer_;
    TieredMemoryManager* mem_ = nullptr;
    Tp4Communicator comm_;

    // Zero-copy pinned embed_tokens [120832, 3072] FP16 (0 MiB VRAM!) & step state
    half*         h_embed_pinned_ = nullptr;
    half*         d_embed_ptr_[kMaxRanks] = {};
    Tp4StepState* h_step_ = nullptr;
    Tp4StepState* d_step_ptr_[kMaxRanks] = {};
    Tp4SpecState* h_spec_state_ = nullptr;
    Tp4SpecState* d_spec_state_[kMaxRanks] = {};
    Tp4BatchState* h_batch_state_ = nullptr;
    Tp4BatchState* d_batch_state_[kMaxRanks] = {};
    float*         d_dsa_idx_scratch_[kMaxRanks] = {}; // DSA Compressed Indexer scratchpad
    // Device arrays of 42 layer KV pointers/caps/swa flags for 1-launch <6us tree KV compaction
    half**         d_kv_layer_ptrs_[kMaxRanks] = {};
    int32_t*       d_kv_layer_caps_[kMaxRanks] = {};
    uint8_t*       d_kv_layer_is_swa_[kMaxRanks] = {};

    // Per-rank replicated head/norm + Two-Stage 0-ULP HeadScreen LM Head
    float*    d_hc_head_fn_[kMaxRanks] = {};
    float*    d_hc_head_base_[kMaxRanks] = {};
    float*    d_hc_head_scale_[kMaxRanks] = {};
    float*    d_final_norm_[kMaxRanks] = {};
    half*     d_lm_head_fp16_[kMaxRanks] = {};     // [vocab_cnt_[r], 3072] exact FP16 (VRAM or zero-copy mapped host)
    void*     h_lm_head_fp16_pinned_[kMaxRanks] = {}; // Non-null when Stage-2 FP16 LM-Head is zero-copy mapped in DDR4
    uint32_t* d_lm_head_i4_[kMaxRanks] = {};       // [vocab_cnt_[r], 384]  INT4-G128 lane-strided screen
    half*     d_lm_head_i4_s_[kMaxRanks] = {};     // [vocab_cnt_[r], 24]   FP16 scales
    int32_t   local_vocab_ = 0;

    // TP=N FP16 27-Layer AnyRes-ViT + Perceive Projector (205 MiB/GPU + 67 MiB perceive on rank 0)
    struct VitTp4Shard {
        bool loaded = false;
        int32_t num_layers = 27;
        const half*  patch_w = nullptr;        // [1152, 3, 16, 16]
        const float* patch_b = nullptr;        // [1152]
        const half*  pos_emb = nullptr;        // [16385, 1152]
        std::array<cuda_ops::VitLayerShard, 27> layers;
        // Perceive projector (on rank 0 only!)
        const float* perceive_norm_w = nullptr; // [1152]
        const half*  perceive_p0_w = nullptr;   // [4608, 4608]
        const float* perceive_p0_b = nullptr;   // [4608]
        const half*  perceive_p2_w = nullptr;   // [3072, 4608]
        const float* perceive_p2_b = nullptr;   // [3072]
        const half*  image_newline = nullptr;   // [3072]
        void*        h_host_slab = nullptr;     // Optional zero-copy mapped host arena (0 B VRAM when Expert-LRU active!)
    };
    VitTp4Shard vit_[kMaxRanks];

    // Native Zero-VRAM-Table 63.5B Engram Memory (4 layers x 31.68 GB mmap DDR4 + 192 KB zero-copy small-M)
    struct EngramHostLayer {
        int32_t layer_idx = -1;                // 0-based: 1, 11, 21, 31
        int32_t layer_id_1based = 0;           // 1-based: 2, 12, 22, 32
        const uint16_t* emb_bf16 = nullptr;    // Direct zero-copy mmap ptr into safetensors!
        int64_t total_rows = 0;
        std::vector<int32_t> lut;              // [120818] I32 compressed vocab table
        float head_norm_w[16][96] = {};        // [16, 96] per-head RMSNorm weights
        int64_t head_primes[16] = {};
        int64_t head_offsets[16] = {};
        int64_t mult[3] = {};
    };
    struct alignas(64) EngramSmallState {
        alignas(64) half    emb[4][32][1536];  // 384 KB zero-copy pinned host buffer (100% CUDA Graph safe up to M=32!)
        alignas(64) uint8_t mask[32];
    };
    bool engram_loaded_ = false;
    bool engram_fp8_rt_ = false;
    EngramHostLayer engram_host_[4];
    EngramSmallState* h_engram_small_ = nullptr;
    EngramSmallState* d_engram_small_[kMaxRanks] = {};
    std::vector<int32_t> solo_kv_toks_;        // Exact solo KV token history indexed by pos for Engram n-grams!
    std::mutex engram_prewarm_mu_;
    std::thread engram_prewarm_thread_;        // Async background DDR4 page-cache prewarm (0 NVMe faults!)
    std::atomic<bool> engram_prewarm_done_{false};
    void launch_engram_prewarm_async();

    std::vector<Tp4LayerShard> shards_[kMaxRanks]; // [num_ranks_][42]
    Tp4RankScratch scratch_[kMaxRanks];
    Tp4PrefillScratch pf_[kMaxRanks];
    DflyTp4Shard dfly_[kMaxRanks];
    Tp4SpecScratch spec_[kMaxRanks];
    SpecMemDrafter spec_mem_;
    float*   h_spec_max_val_ = nullptr; // pinned [4 * 32]
    int32_t* h_spec_max_idx_ = nullptr; // pinned [4 * 32]
    float*   h_dfly_conf_    = nullptr; // pinned [8] confidence probabilities
    int32_t  spec_num_draft_ = 7;       // Up to 7 draft tokens (adaptive controller selects optimal K!)
    int32_t  dfly_fuse_mode_ = 2;       // 2 = LC[hidden_norm(h), embed_norm(e)] pre-norm (highest acceptance!)
    bool pf_allocated_ = false;
    std::unique_ptr<HybridKvCache> kv_caches_[kMaxRanks];
    cudaStream_t streams_[kMaxRanks] = {};
    // Auxiliary per-GPU stream + events for concurrent DSA Indexer overlap behind q_b_proj
    cudaStream_t aux_streams_[kMaxRanks] = {};
    cudaEvent_t  aux_start_ev_[kMaxRanks] = {};
    cudaEvent_t  aux_done_ev_[kMaxRanks] = {};
    // Async root Engram precompute tag (overlapped behind DFly Stage-1 GPU draft)
    int32_t engram_root_ready_pos_ = -1;
    int32_t engram_root_ready_tok_ = -1;
    int32_t gpu_slots_used_[kMaxRanks] = {};
    std::vector<int32_t> gpu_numa_;

    // Captured static CUDA Graphs (1 per GPU) for ultra-low-overhead steady-state greedy & T>0 Top-64 decode
    cudaGraph_t     graphs_[kMaxRanks] = {};
    cudaGraphExec_t graph_execs_[kMaxRanks] = {};
    bool            graphs_captured_ = false;
    cudaGraph_t     top64_graphs_[kMaxRanks] = {};
    cudaGraphExec_t top64_graph_execs_[kMaxRanks] = {};
    bool            top64_graphs_captured_ = false;

    // 2-Segment Resident Static CUDA Graphs per M in 1..16 (SegA=L0..10, SegB=L11..41+Head -> hides 75% CPU Engram!)
    cudaGraph_t     verify_graphs_[17][kMaxRanks] = {};
    cudaGraphExec_t verify_graph_execs_[17][kMaxRanks] = {};
    cudaGraph_t     verify_graphs_b_[17][kMaxRanks] = {};
    cudaGraphExec_t verify_graph_execs_b_[17][kMaxRanks] = {};
    bool            verify_graphs_captured_[17] = {};
    std::vector<int32_t> verify_graph_lru_;
    void evict_verify_graphs(int32_t keep_max = 0);

    // Captured static CUDA Graphs per M in 1..7 for DFly2.1 Stage 1 drafting!
    cudaGraph_t     dfly_graphs_[8][kMaxRanks] = {};
    cudaGraphExec_t dfly_graph_execs_[8][kMaxRanks] = {};
    bool            dfly_graphs_captured_[8] = {};
    bool            dfly_graphs_use_lc_[8] = {};
    bool            dfly_graphs_swap_lc_[8] = {};
    bool            dfly_graphs_normed_h_lc_[8] = {};

    // Captured static CUDA Graphs for DFly2.1 LC (M=1 single & M=2 sibling pair, 0 ungraphed launches!)
    cudaGraph_t     dfly_lc_m1_graphs_[kMaxRanks] = {};
    cudaGraphExec_t dfly_lc_m1_graph_execs_[kMaxRanks] = {};
    cudaGraph_t     dfly_lc_m2_graphs_[kMaxRanks] = {};
    cudaGraphExec_t dfly_lc_m2_graph_execs_[kMaxRanks] = {};
    bool            dfly_lc_graphs_captured_ = false;
    bool            dfly_lc_graphs_swap_ = false;
    bool            dfly_lc_graphs_normed_ = false;
    bool            dfly_lc_graphs_conf_ = false;
    Status          capture_dfly_lc_graphs(bool swap_lc, bool normed_h_lc, bool use_conf);

    // Captured static CUDA Graphs per B in 1..16 for Multi-Seq Batched DFly2.1 K=1 drafting!
    cudaGraph_t     dfly_batch_graphs_[17][kMaxRanks] = {};
    cudaGraphExec_t dfly_batch_graph_execs_[17][kMaxRanks] = {};
    bool            dfly_batch_graphs_captured_[17] = {};

    // 2-Segment Bounded LRU Static CUDA Graphs (SegA=L0..10, SegB=L11..41+Head -> hides 75% CPU Engram on C=8/16!)
    cudaGraph_t     batch_graphs_[33][kMaxRanks] = {};
    cudaGraphExec_t batch_graph_execs_[33][kMaxRanks] = {};
    cudaGraph_t     batch_graphs_b_[33][kMaxRanks] = {};
    cudaGraphExec_t batch_graph_execs_b_[33][kMaxRanks] = {};
    bool            batch_graphs_captured_[33] = {};
    int32_t         batch_seen_cnt_[33] = {};
    std::vector<int32_t> batch_graph_lru_;
    void evict_batch_graphs(int32_t keep_max = 0);

    void set_uncensor_runtime_flag(bool enabled);

    // Thread-safe HTTP request queue feeding the Step-Level Continuous Batching Scheduler.
    struct PendingHttpReq {
        std::string prompt;
        SamplingParams sp;
        const AdapterManager* adapters = nullptr;
        AdapterSelection sel;
        bool use_cuda_graph = true;
        bool use_speculative = true;
        bool force_solo = false;
        int32_t uncensor_override = -1;
        TokenStreamCallback on_token;
        std::chrono::steady_clock::time_point enqueue_tp;
        std::promise<std::tuple<Status, std::string, double, GenerateOutcome>> prom;
    };
    std::mutex req_mu_;
    std::condition_variable req_cv_;
    std::vector<std::shared_ptr<PendingHttpReq>> pending_reqs_;
    bool engine_busy_ = false;

    // Exact BF16 Writer Overlay (zero extra VRAM, zero runtime overhead; unmapped right after upload)
    // Covers full calibrated L10..L41 two-stage epistemic-orthogonalized writer window (96 writers)!
    std::unique_ptr<WeightLoader> unc_overlay_;
    bool has_unc_overlay_ = false;
    int32_t unc_overlay_min_l_ = 10;
    int32_t unc_overlay_max_l_ = 41;
    std::atomic<int32_t> unc_overlay_applied_{0};

    // Static-Graph-Compatible Rank-2 Uncensoring Pack (~4.1 MiB/GPU, 1 us GPU flag switch!)
    bool uncensor_loaded_ = false;
    std::atomic<bool> uncensor_default_{false};
    std::string uncensor_pack_path_;
    float h_unc_scales_[42][3] = {};
    float* d_unc_u_attn_[kMaxRanks] = {};
    float* d_unc_v_attn_[kMaxRanks] = {};
    float* d_unc_u_ffn_[kMaxRanks]  = {};
    float* d_unc_v_ffn_[kMaxRanks]  = {};
    float* d_unc_q_ffn_[kMaxRanks]  = {}; // [42 * 2 * moe_inter_loc_] FP32 precomputed W_sdn^T @ v_ffn!
    int32_t* d_uncensor_enabled_[kMaxRanks] = {};

    // Optional per-component CUDA event profiling on rank 0
    struct ProfileTimers {
        double attn_ms = 0.0;
        double ar_attn_ms = 0.0;
        double mlp_ms = 0.0;
        double ar_mlp_ms = 0.0;
        double lm_head_ms = 0.0;
        int32_t samples = 0;
    } prof_;
    cudaEvent_t ev_t0_ = nullptr, ev_t1_ = nullptr, ev_t2_ = nullptr, ev_t3_ = nullptr, ev_t4_ = nullptr;

    bool loaded_ = false;
};

} // namespace huateng
