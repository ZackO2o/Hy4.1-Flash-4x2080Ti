#pragma once

#include <cstdint>
#include <vector>

#include "huateng/config.hpp"
#include "huateng/types.hpp"

namespace huateng {

// Hybrid KV Cache Manager tailored for Hy4.1-flash:
//   - 30 SWA layers: fixed 512-token circular RingBuffer (constant VRAM regardless of 1M context!)
//   - 12 DSA MLA layers: compact latent KV pool (kv_lora_rank=512 + qk_rope_head_dim=64 = 576 elems/token)
//                        plus Compressed Indexer K-pool (compress_ratio=4, 16 heads * 128 dim)
//   - DFly2.1 reuses layers {25, 29, 33, 37, 41} directly with ZERO extra KV VRAM!

struct LayerKvState {
    LayerAttnType type = LayerAttnType::SLIDING_SWA;
    int32_t gpu_id = 0;
    int32_t max_tokens = 0;         // 528 for SWA, max_seq_len for MLA
    int32_t max_slots = 1;          // up to 8 concurrent continuous-batching slots!
    int32_t slot_stride = 0;        // Tokens per slot in multi-seq mode (528 for SWA, max_seq_len/max_slots for MLA)
    int32_t cur_len = 0;
    int32_t ring_head = 0;          // Only used for SWA ring buffer

    // SWA / MLA latent compressed KV storage in GPU VRAM (FP16: 576 elems per token!)
    void* kv_latent_vram = nullptr; // [max_slots * slot_stride (SWA) or max_tokens (MLA), 576] FP16

    // Tier-2 NUMA-local Pinned Host UVA Pool for Long Context (8K -> 64K+, 0 B extra VRAM!)
    int32_t uva_max_tokens = 0;
    void* kv_latent_uva_host = nullptr; // Host pinned pointer (cudaFreeHost)
    void* kv_latent_uva_dev  = nullptr; // Device UVA pointer for SM75 kernels
    void* indexer_k_uva_host = nullptr;
    void* indexer_k_uva_dev  = nullptr;

    // Only allocated for 12 DSA MLA layers: compressed indexer keys (stride = compress_ratio = 4)
    void* indexer_k_vram = nullptr; // [max_tokens / 4, index_head_dim] FP16
    void* topk_indices_vram = nullptr; // [index_candidate_topk] int32
    int32_t* d_num_sparse = nullptr;   // [1] active sparse token count (0 = full causal, >0 = Top-2048 DSA!)
};

class HybridKvCache {
public:
    HybridKvCache() = default;
    ~HybridKvCache();

    HybridKvCache(const HybridKvCache&) = delete;
    HybridKvCache& operator=(const HybridKvCache&) = delete;

    // Allocates KV buffers for the given layer range [layer_begin, layer_end) on gpu_id
    Status init_layers(const Hy41Config& cfg, int32_t layer_begin, int32_t layer_end,
                       int32_t gpu_id, int32_t max_mla_seq_len, int32_t max_batch_slots = 8);

    // Lazily allocates or grows Tier-2 Pinned Host UVA KV + Indexer K pool (e.g. 64K -> 1M, 0 B VRAM!).
    // When `preserve_tokens > 0`, copies [0 .. preserve_tokens) from the previous pool before freeing it.
    Status ensure_uva_pool(const Hy41Config& cfg, int32_t gpu_id, int32_t uva_max_seq_len, int32_t preserve_tokens = 0);

    // Reclaims grown >64K Tier-2 Pinned Host UVA pool back to target_seq_len (64K)
    // immediately after a 128K-1M solo request completes, freeing 25-53 GiB pinned DDR4 + GPU MMU page tables!
    Status trim_uva_pool(const Hy41Config& cfg, int32_t gpu_id, int32_t target_seq_len);

    void reset_sequence();
    LayerKvState& layer(int32_t layer_id);
    const LayerKvState& layer(int32_t layer_id) const;

    int32_t max_vram_seq_len() const { return max_mla_vram_len_; }
    int32_t max_uva_seq_len() const { return max_mla_uva_len_; }
    size_t total_vram_bytes() const { return total_bytes_; }

private:
    std::vector<LayerKvState> layers_;
    int32_t max_mla_vram_len_ = 8192;
    int32_t max_mla_uva_len_ = 0;
    size_t total_bytes_ = 0;
};

} // namespace huateng
