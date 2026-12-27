#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#include "huateng/config.hpp"
#include "huateng/kv_cache.hpp"
#include "huateng/loader.hpp"
#include "huateng/memory_tier.hpp"
#include "huateng/types.hpp"

namespace huateng {

// Native DFly2.1 5-Layer Speculative Decoding Drafter for Hy4.1-flash
// Verified exact ModelScope weights:
//   - model.dfly_layers.mtp_fusion.{eh_proj [3072,6144], enorm, hnorm, gate, gate1, gate2}
//   - model.dfly_layers.{0..4}.{self_attn.*, mlp.* (FP8_E4M3 block-128, inter=9216)}
//   - Reuses target model KV cache & IndexPool from layers {25, 29, 33, 37, 41} -> ZERO extra KV VRAM!
//   - model.dfly_layers.logit_correction.{gate,up,down,out}_proj (INT4_G128, rank=128, 7 slots)
//   - model.dfly_layers.confidence_head.proj [1, 3200] + final_norm + lm_head (FP8_E4M3)
struct DflyLayerWeights {
    const float* input_layernorm = nullptr;
    const float* post_attention_layernorm = nullptr;
    const float* post_proj_norm = nullptr;

    const half*  q_a_proj = nullptr;
    const float* q_a_layernorm = nullptr;
    const void*  q_b_proj_fp8 = nullptr;
    const float* q_b_scale = nullptr;
    const half*  kv_a_proj = nullptr;
    const float* kv_a_layernorm = nullptr;
    const half*  kv_b_proj = nullptr;
    const void*  linear_gate_fp8 = nullptr;
    const float* linear_gate_scale = nullptr;
    const void*  o_proj_fp8 = nullptr;
    const float* o_proj_scale = nullptr;
    const float* learnable_sink = nullptr;

    const void*  mlp_gate_fp8 = nullptr;
    const float* mlp_gate_scale = nullptr;
    const void*  mlp_up_fp8 = nullptr;
    const float* mlp_up_scale = nullptr;
    const void*  mlp_down_fp8 = nullptr;
    const float* mlp_down_scale = nullptr;
};

class Dfly2Drafter {
public:
    Dfly2Drafter() = default;

    // Loads all 5 DFly2.1 layers + mtp_fusion + confidence_head + private FP8 lm_head onto `gpu_id`
    Status load(const Hy41Config& cfg, const WeightLoader& loader,
                TieredMemoryManager& mem, int32_t gpu_id);

    // Proposes up to `num_draft` (<= 7) candidate tokens reusing target KV layers {25,29,33,37,41}
    Status propose_block(const float* target_hidden_fp32,
                         int32_t anchor_token_id,
                         int32_t position,
                         int32_t num_draft,
                         std::vector<int32_t>& out_draft_tokens,
                         cudaStream_t stream);

    // Strictly lossless TVD=0 rejection sampling verification against target model logits
    static int32_t verify_tvd0(const std::vector<int32_t>& draft_tokens,
                               const std::vector<int32_t>& target_greedy_tokens,
                               std::vector<int32_t>& out_accepted);

    bool is_loaded() const { return loaded_; }

private:
    Hy41Config cfg_;
    int32_t gpu_id_ = 0;
    bool loaded_ = false;

    // MTP fusion + output head
    const half*  eh_proj_ = nullptr;         // [3072, 6144]
    const float* enorm_ = nullptr;           // [3072]
    const float* hnorm_ = nullptr;           // [3072]
    const float* final_norm_ = nullptr;      // [3072]
    const void*  lm_head_fp8_ = nullptr;     // [120832, 3072]
    const float* lm_head_scale_ = nullptr;   // [944, 24]
    const float* conf_weight_ = nullptr;     // [1, 3200]
    const float* conf_bias_ = nullptr;       // [1]

    std::vector<DflyLayerWeights> layers_;
    float* d_logits_ = nullptr;
    int32_t* d_argmax_ = nullptr;
    half* d_normed_ = nullptr;
};

} // namespace huateng
