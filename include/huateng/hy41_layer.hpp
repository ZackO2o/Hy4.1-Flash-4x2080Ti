#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#include "huateng/adapter.hpp"
#include "huateng/config.hpp"
#include "huateng/engram.hpp"
#include "huateng/kv_cache.hpp"
#include "huateng/mailbox.hpp"
#include "huateng/memory_tier.hpp"
#include "huateng/types.hpp"

namespace huateng {

// Per-layer GPU/RAM weight pointers for Hy4.1-flash (layers 0..41)
struct Hy41LayerWeights {
    int32_t layer_id = 0;
    LayerAttnType attn_type = LayerAttnType::SLIDING_SWA;
    bool is_moe = false;
    bool has_engram = false;

    // iHC 4-stream parameters (FP32 on GPU)
    const float* hc_attn_fn = nullptr;     // [8, 12288]
    const float* hc_attn_base = nullptr;   // [8]
    const float* hc_attn_scale = nullptr;  // [2]
    const float* hc_mlp_fn = nullptr;      // [8, 12288]
    const float* hc_mlp_base = nullptr;    // [8]
    const float* hc_mlp_scale = nullptr;   // [2]

    // Sandwich RMSNorm weights (FP32 on GPU)
    const float* input_layernorm = nullptr;          // [3072]
    const float* post_attention_layernorm = nullptr; // [3072]
    const float* post_proj_norm = nullptr;           // [3072]
    const float* post_fc2_norm = nullptr;            // [3072]
    const float* combine_output_norm = nullptr;      // [3072]

    // MLA / SWA attention weights on GPU
    const half*  q_a_proj = nullptr;                 // [1024, 3072]
    const float* q_a_layernorm = nullptr;            // [1024]
    const void*  q_b_proj = nullptr;                 // FP8 [H*256, 1024] or FP16
    const float* q_b_scale = nullptr;
    const half*  kv_a_proj = nullptr;                // [576, 3072]
    const float* kv_a_layernorm = nullptr;           // [512]
    const half*  kv_b_proj = nullptr;                // [H*(192+256), 512]
    const void*  o_proj = nullptr;                   // FP8 [3072, H*256] or FP16
    const float* o_proj_scale = nullptr;
    const void*  linear_gate = nullptr;              // Gated MLA output gate
    const float* linear_gate_scale = nullptr;
    const float* learnable_sink = nullptr;           // [32] or [64] FP32

    // LatentMoE projections (layers 1..41)
    const half*  router_weight = nullptr;            // [512, 3072]
    const float* router_bias = nullptr;              // [512] FP32
    const half*  routed_down_proj = nullptr;         // [1536, 3072] (compress to latent 1536)
    const half*  routed_up_proj = nullptr;           // [3072, 1536] (expand back to 3072)

    // Shared expert (layers 1..41, resident on GPU)
    const half*  shared_gate_proj = nullptr;         // [1536, 3072]
    const half*  shared_up_proj = nullptr;           // [1536, 3072]
    const half*  shared_down_proj = nullptr;         // [3072, 1536]

    // Dense MLP (layer 0 only, intermediate=13824)
    const half*  dense_gate_proj = nullptr;          // [13824, 3072]
    const half*  dense_up_proj = nullptr;            // [13824, 3072]
    const half*  dense_down_proj = nullptr;          // [3072, 13824]
};

// Preallocated per-GPU activation scratchpad (zero malloc during decode!)
struct LayerScratchpad {
    float* streams_4xD = nullptr;          // [4, 3072] FP32 (iHC 4-stream state)
    float* hidden_fp32 = nullptr;          // [3072] FP32
    half*  normed_fp16 = nullptr;          // [3072] FP16
    float* branch_out_fp32 = nullptr;      // [3072] FP32

    // LatentMoE buffers
    float* router_logits = nullptr;        // [512] FP32
    int32_t* topk_ids = nullptr;           // [16] int32
    float* topk_weights = nullptr;         // [16] FP32
    half*  latent_in = nullptr;            // [1536] FP16
    half*  expert_mid = nullptr;           // [1536] FP16
    float* latent_accum = nullptr;         // [1536] FP32

    // Attention scratch
    half*  q_buf = nullptr;                // [64 * 256] FP16
    half*  attn_out = nullptr;             // [64 * 256] FP16

    // LoRA low-rank scratch buffer (up to rank=128)
    float* lora_rank_scratch = nullptr;    // [128] FP32

    // Host pinned copy of topk_ids/weights for hot/cold routing split
    int32_t* h_topk_ids = nullptr;         // [16] pinned
    float*   h_topk_weights = nullptr;     // [16] pinned
    int32_t* d_cold_ids = nullptr;         // [16] device
    float*   d_cold_weights = nullptr;     // [16] device

    Status allocate(int32_t gpu_id);
    void free_all(int32_t gpu_id);
};

// Executes one full Hy4.1-flash LatentMoE layer with GPU hot-expert + CPU Mailbox cold-expert overlap
// and optional live Hot-Plug LoRA + Steering Sidecar hooks!
Status run_hy41_moe_sublayer(
    const Hy41Config& cfg,
    const Hy41LayerWeights& w,
    LayerScratchpad& buf,
    TieredMemoryManager& mem,
    MailboxSlot* mailbox,
    const AdapterManager* adapters,
    const AdapterSelection* active_adapters,
    int32_t gpu_id,
    uint64_t step_idx,
    cudaStream_t stream,
    int32_t* out_hot_hits = nullptr,
    int32_t* out_cold_misses = nullptr);

} // namespace huateng
