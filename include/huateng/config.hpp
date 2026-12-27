#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "huateng/types.hpp"

namespace huateng {

enum class LayerAttnType : uint8_t {
    DSA_MLA = 0,       // DeepSeek Sparse Attention + MLA + Compressed Indexer Top-2048
    SLIDING_SWA = 1,   // 512-token Sliding Window Attention
};

// Exact configuration for Tencent-Hunyuan/Hy4.1-flash (verified against ModelScope config.json)
struct Hy41Config {
    // Backbone dimensions
    int32_t vocab_size = 120832;
    int32_t hidden_size = 3072;
    int32_t num_hidden_layers = 42;
    int32_t first_k_dense_replace = 1;
    int32_t dense_intermediate_size = 13824;

    // Special tokens
    int32_t bos_token_id = 120000;
    int32_t eos_token_id = 120025;
    int32_t pad_token_id = 120002;
    int32_t dfly_mask_token_id = 120009;

    // iHC (Identity Hyper-Connections: 4-stream residual mixing)
    bool    enable_ihc = true;
    int32_t hc_mult = 4;
    float   hc_eps = 1e-6f;
    float   hc_magnitude = 2.0f;
    float   rms_norm_eps = 1e-5f;
    bool    sandwich_norm = true;

    // Hybrid Attention: MLA (12 layers) + SWA (30 layers)
    int32_t num_attention_heads = 32;        // DSA MLA layers
    int32_t q_lora_rank = 1024;
    int32_t kv_lora_rank = 512;
    int32_t qk_nope_head_dim = 192;
    int32_t qk_rope_head_dim = 64;
    int32_t v_head_dim = 256;
    bool    gated_mla = true;
    bool    qk_norm = true;
    bool    learnable_sink = true;

    int32_t swa_num_attention_heads = 64;    // SWA layers
    int32_t sliding_window = 512;
    float   rope_theta_swa = 10000.0f;
    float   rope_theta_dsa = 10000000.0f;
    std::array<int32_t, 3> mrope_section = {12, 10, 10};

    // Compressed Sparse Indexer (IndexPool)
    int32_t index_n_heads = 16;
    int32_t index_head_dim = 128;
    int32_t index_compress_ratio = 4;
    int32_t index_group_topk = 512;
    int32_t index_candidate_topk = 2048;

    // LatentMoE (layers 1..41)
    int32_t n_routed_experts = 512;
    int32_t num_experts_per_tok = 16;
    int32_t n_shared_experts = 1;
    int32_t routed_expert_hidden_size = 1536;
    int32_t moe_intermediate_size = 1536;
    float   routed_scaling_factor = 3.998f;
    float   swiglu_limit = 10.0f;
    bool    moe_router_use_sigmoid = true;
    bool    moe_router_enable_expert_bias = true;
    bool    norm_topk_prob = true;

    // Engram conditional memory (0-indexed model.layers.{1, 11, 21, 31}; 1-indexed [2,12,22,32] in config.json)
    std::vector<int32_t> engram_layer_ids = {1, 11, 21, 31};
    int32_t engram_max_ngram_size = 3;       // 2-gram and 3-gram
    int32_t engram_n_head_per_ngram = 8;
    int32_t engram_n_embed_per_ngram = 768;  // 8 heads * 96 dim = 768 per ngram order -> 1536 total
    int32_t engram_pad_id = 120002;
    // layer_id -> [ngram_idx (0=bigram, 1=trigram)][head_idx (0..7)] = prime vocab size
    std::map<int32_t, std::array<std::array<int64_t, 8>, 2>> engram_vocab_primes;

    // DFly2.1 native speculative drafter
    int32_t dfly_num_layers = 5;
    int32_t dfly_intermediate_size = 9216;
    int32_t dfly_block_size = 8;
    int32_t dfly_logit_correction_rank = 128;
    int32_t dfly_logit_correction_slots = 7;
    std::array<int32_t, 5> dfly_target_kv_layers = {25, 29, 33, 37, 41};

    // Per-layer attention type schedule (42 entries)
    std::vector<LayerAttnType> layer_attn_types;

    // Runtime quantization format
    bool is_int4_checkpoint = false;
    DType expert_dtype = DType::BF16;

    // Default initializer populates exact ModelScope Tencent-Hunyuan/Hy4.1-flash parameters
    static Hy41Config DefaultOfficial();
    static Status LoadFromJsonFile(const std::string& path, Hy41Config& out);

    bool is_engram_layer(int32_t layer_id) const;
    bool is_moe_layer(int32_t layer_id) const { return layer_id >= first_k_dense_replace; }
};

} // namespace huateng
