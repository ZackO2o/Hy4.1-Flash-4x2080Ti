#include "huateng/kv_cache.hpp"

#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace huateng {

HybridKvCache::~HybridKvCache() {
    for (auto& l : layers_) {
        if (l.kv_latent_vram || l.indexer_k_vram || l.topk_indices_vram || l.d_num_sparse) {
            cudaSetDevice(l.gpu_id);
            if (l.kv_latent_vram)    cudaFree(l.kv_latent_vram);
            if (l.indexer_k_vram)    cudaFree(l.indexer_k_vram);
            if (l.topk_indices_vram) cudaFree(l.topk_indices_vram);
            if (l.d_num_sparse)      cudaFree(l.d_num_sparse);
        }
        if (l.kv_latent_uva_host) cudaFreeHost(l.kv_latent_uva_host);
        if (l.indexer_k_uva_host) cudaFreeHost(l.indexer_k_uva_host);
    }
    layers_.clear();
}

Status HybridKvCache::init_layers(const Hy41Config& cfg, int32_t layer_begin, int32_t layer_end,
                                  int32_t gpu_id, int32_t max_mla_seq_len, int32_t max_batch_slots) {
    if (cudaSetDevice(gpu_id) != cudaSuccess) {
        return Status::Error("Failed to select GPU " + std::to_string(gpu_id));
    }
    if (layers_.size() < static_cast<size_t>(cfg.num_hidden_layers)) {
        layers_.resize(cfg.num_hidden_layers);
    }
    if (max_batch_slots < 1) max_batch_slots = 1;
    max_mla_vram_len_ = max_mla_seq_len;

    const size_t latent_width = static_cast<size_t>(cfg.kv_lora_rank + cfg.qk_rope_head_dim); // 576
    for (int32_t l = layer_begin; l < layer_end; ++l) {
        auto& st = layers_[l];
        st.type = cfg.layer_attn_types[l];
        st.gpu_id = gpu_id;
        st.cur_len = 0;
        st.ring_head = 0;
        st.max_slots = max_batch_slots;

        if (st.type == LayerAttnType::SLIDING_SWA) {
            // Fixed 512-token SWA window + 16-slot speculative rollback guard = 528 slots x max_batch_slots!
            st.max_tokens = cfg.sliding_window + 16;
            st.slot_stride = st.max_tokens;
            size_t kv_bytes = static_cast<size_t>(st.max_slots) * static_cast<size_t>(st.slot_stride)
                            * latent_width * sizeof(uint16_t);
            if (cudaMalloc(&st.kv_latent_vram, kv_bytes) != cudaSuccess) {
                return Status::Error("cudaMalloc SWA KV failed at layer " + std::to_string(l));
            }
            cudaMemsetAsync(st.kv_latent_vram, 0, kv_bytes, 0);
            total_bytes_ += kv_bytes;
        } else {
            // DSA MLA compressed latent pool (shared: full max_tokens at B=1, partitioned at B>1!)
            st.max_tokens = max_mla_seq_len;
            st.slot_stride = std::max(256, max_mla_seq_len / max_batch_slots);
            size_t kv_bytes = static_cast<size_t>(st.max_tokens) * latent_width * sizeof(uint16_t);
            size_t idx_groups = (static_cast<size_t>(st.max_tokens) + cfg.index_compress_ratio - 1) /
                                static_cast<size_t>(cfg.index_compress_ratio);
            size_t idx_bytes = idx_groups * static_cast<size_t>(cfg.index_head_dim) * sizeof(uint16_t);
            size_t topk_bytes = static_cast<size_t>(cfg.index_candidate_topk) * sizeof(int32_t);

            if (cudaMalloc(&st.kv_latent_vram, kv_bytes) != cudaSuccess ||
                cudaMalloc(&st.indexer_k_vram, idx_bytes) != cudaSuccess ||
                cudaMalloc(&st.topk_indices_vram, topk_bytes) != cudaSuccess ||
                cudaMalloc(&st.d_num_sparse, sizeof(int32_t)) != cudaSuccess) {
                return Status::Error("cudaMalloc MLA KV failed at layer " + std::to_string(l));
            }
            cudaMemsetAsync(st.kv_latent_vram, 0, kv_bytes, 0);
            cudaMemsetAsync(st.indexer_k_vram, 0, idx_bytes, 0);
            cudaMemsetAsync(st.d_num_sparse, 0, sizeof(int32_t), 0);
            total_bytes_ += kv_bytes + idx_bytes + topk_bytes + sizeof(int32_t);
        }
    }
    cudaStreamSynchronize(0);
    return Status::OK();
}

void HybridKvCache::reset_sequence() {
    for (auto& l : layers_) {
        l.cur_len = 0;
        l.ring_head = 0;
    }
}

Status HybridKvCache::ensure_uva_pool(const Hy41Config& cfg, int32_t gpu_id, int32_t uva_max_seq_len, int32_t preserve_tokens) {
    if (max_mla_uva_len_ >= uva_max_seq_len) return Status::OK();
    if (cudaSetDevice(gpu_id) != cudaSuccess) {
        return Status::Error("Failed to select GPU " + std::to_string(gpu_id));
    }
    const size_t latent_width = static_cast<size_t>(cfg.kv_lora_rank + cfg.qk_rope_head_dim); // 576
    const size_t kv_bytes = static_cast<size_t>(uva_max_seq_len) * latent_width * sizeof(uint16_t);
    const size_t idx_groups = (static_cast<size_t>(uva_max_seq_len) + cfg.index_compress_ratio - 1) /
                              static_cast<size_t>(cfg.index_compress_ratio);
    const size_t idx_bytes = idx_groups * static_cast<size_t>(cfg.index_head_dim) * sizeof(uint16_t);

    // Atomic allocation phase: allocate ALL MLA layers into `pending` BEFORE freeing any existing slab!
    // If any layer fails (host RAM / TTM / GPU MMU page-table OOM), every newly allocated slab is freed
    // cleanly and the previous valid UVA pool remains 100% intact (no nullptr layers, no leaked slabs).
    struct PendingUvaSlab {
        size_t layer_idx = 0;
        void* kv_host = nullptr;
        void* kv_dev = nullptr;
        void* idx_host = nullptr;
        void* idx_dev = nullptr;
    };
    std::vector<PendingUvaSlab> pending;
    pending.reserve(16);

    auto rollback_pending = [&]() {
        for (auto& p : pending) {
            if (p.kv_host)  cudaFreeHost(p.kv_host);
            if (p.idx_host) cudaFreeHost(p.idx_host);
        }
        pending.clear();
        (void)cudaGetLastError(); // Clear sticky allocation error state cleanly
    };

    for (size_t l = 0; l < layers_.size(); ++l) {
        auto& st = layers_[l];
        if (st.type == LayerAttnType::SLIDING_SWA) continue;

        // Use cudaHostAllocMapped (without Portable) so each GPU only maps its own UVA pages into its MMU
        // page tables -> cuts GPU page-table VRAM overhead by 4x at 512K-1M context!
        PendingUvaSlab p;
        p.layer_idx = l;
        if (cudaHostAlloc(&p.kv_host, kv_bytes, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&p.kv_dev, p.kv_host, 0) != cudaSuccess ||
            cudaHostAlloc(&p.idx_host, idx_bytes, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&p.idx_dev, p.idx_host, 0) != cudaSuccess) {
            if (p.kv_host)  cudaFreeHost(p.kv_host);
            if (p.idx_host) cudaFreeHost(p.idx_host);
            rollback_pending();
            return Status::Error("Tier-2 UVA cudaHostAlloc failed at layer " + std::to_string(l));
        }
#if defined(__linux__)
        // Prevent kcompactd/fork COW stalls on multi-GB pinned Tier-2 UVA slabs
        madvise(p.kv_host, kv_bytes, MADV_DONTFORK);
        madvise(p.idx_host, idx_bytes, MADV_DONTFORK);
#endif
        pending.push_back(p);
    }

    // Commit phase: all layers succeeded -> copy preserved tokens, swap pointers, then free old slabs.
    for (const auto& p : pending) {
        auto& st = layers_[p.layer_idx];
        void* old_kv_host  = st.kv_latent_uva_host;
        void* old_idx_host = st.indexer_k_uva_host;
        const int32_t old_max = st.uva_max_tokens;
        const int32_t keep_n = (preserve_tokens > 0 && old_kv_host && old_max > 0)
            ? std::min(preserve_tokens, std::min(old_max, uva_max_seq_len)) : 0;

        if (keep_n > 0) {
            const size_t copy_kv = static_cast<size_t>(keep_n) * latent_width * sizeof(uint16_t);
            std::memcpy(p.kv_host, old_kv_host, copy_kv);
            if (old_idx_host) {
                const size_t keep_g = (static_cast<size_t>(keep_n) + cfg.index_compress_ratio - 1) /
                                      static_cast<size_t>(cfg.index_compress_ratio);
                const size_t copy_idx = keep_g * static_cast<size_t>(cfg.index_head_dim) * sizeof(uint16_t);
                std::memcpy(p.idx_host, old_idx_host, copy_idx);
            }
        }
        st.kv_latent_uva_host = p.kv_host;
        st.kv_latent_uva_dev  = p.kv_dev;
        st.indexer_k_uva_host = p.idx_host;
        st.indexer_k_uva_dev  = p.idx_dev;
        st.uva_max_tokens     = uva_max_seq_len;
        if (old_kv_host)  cudaFreeHost(old_kv_host);
        if (old_idx_host) cudaFreeHost(old_idx_host);
    }
    max_mla_uva_len_ = uva_max_seq_len;
    return Status::OK();
}

Status HybridKvCache::trim_uva_pool(const Hy41Config& cfg, int32_t gpu_id, int32_t target_seq_len) {
    if (max_mla_uva_len_ <= target_seq_len) return Status::OK();
    if (cudaSetDevice(gpu_id) != cudaSuccess) {
        return Status::Error("Failed to select GPU " + std::to_string(gpu_id));
    }
    const size_t latent_width = static_cast<size_t>(cfg.kv_lora_rank + cfg.qk_rope_head_dim); // 576
    const size_t kv_bytes = static_cast<size_t>(target_seq_len) * latent_width * sizeof(uint16_t);
    const size_t idx_groups = (static_cast<size_t>(target_seq_len) + cfg.index_compress_ratio - 1) /
                              static_cast<size_t>(cfg.index_compress_ratio);
    const size_t idx_bytes = idx_groups * static_cast<size_t>(cfg.index_head_dim) * sizeof(uint16_t);

    // Step 1: free ALL oversized slabs first to reclaim host pinned RAM & GPU MMU page tables before re-alloc.
    for (size_t l = 0; l < layers_.size(); ++l) {
        auto& st = layers_[l];
        if (st.type == LayerAttnType::SLIDING_SWA) continue;
        if (st.kv_latent_uva_host) { cudaFreeHost(st.kv_latent_uva_host); st.kv_latent_uva_host = nullptr; st.kv_latent_uva_dev = nullptr; }
        if (st.indexer_k_uva_host) { cudaFreeHost(st.indexer_k_uva_host); st.indexer_k_uva_host = nullptr; st.indexer_k_uva_dev = nullptr; }
        st.uva_max_tokens = 0;
    }
    max_mla_uva_len_ = 0;

    if (target_seq_len <= 0) return Status::OK();

    // Step 2: allocate trimmed slabs cleanly; roll back all if any layer fails so no half-allocated state remains.
    for (size_t l = 0; l < layers_.size(); ++l) {
        auto& st = layers_[l];
        if (st.type == LayerAttnType::SLIDING_SWA) continue;
        if (cudaHostAlloc(&st.kv_latent_uva_host, kv_bytes, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&st.kv_latent_uva_dev, st.kv_latent_uva_host, 0) != cudaSuccess ||
            cudaHostAlloc(&st.indexer_k_uva_host, idx_bytes, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&st.indexer_k_uva_dev, st.indexer_k_uva_host, 0) != cudaSuccess) {
            for (size_t k = 0; k <= l; ++k) {
                auto& s2 = layers_[k];
                if (s2.kv_latent_uva_host) { cudaFreeHost(s2.kv_latent_uva_host); s2.kv_latent_uva_host = nullptr; s2.kv_latent_uva_dev = nullptr; }
                if (s2.indexer_k_uva_host) { cudaFreeHost(s2.indexer_k_uva_host); s2.indexer_k_uva_host = nullptr; s2.indexer_k_uva_dev = nullptr; }
                s2.uva_max_tokens = 0;
            }
            (void)cudaGetLastError();
            return Status::Error("Tier-2 UVA trim re-alloc failed at layer " + std::to_string(l));
        }
#if defined(__linux__)
        madvise(st.kv_latent_uva_host, kv_bytes, MADV_DONTFORK);
        madvise(st.indexer_k_uva_host, idx_bytes, MADV_DONTFORK);
#endif
        st.uva_max_tokens = target_seq_len;
    }
    max_mla_uva_len_ = target_seq_len;
    return Status::OK();
}

LayerKvState& HybridKvCache::layer(int32_t layer_id) { return layers_[layer_id]; }
const LayerKvState& HybridKvCache::layer(int32_t layer_id) const { return layers_[layer_id]; }

} // namespace huateng
