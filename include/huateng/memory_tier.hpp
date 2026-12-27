#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "huateng/types.hpp"

namespace huateng {

// Tracks a single routed expert's storage location across L0 (VRAM) and L1 (NUMA RAM)
struct ExpertLocation {
    void*    ram_gate_up_ptr = nullptr;     // Always resident in local NUMA RAM (or backed)
    void*    ram_down_ptr = nullptr;
    void*    ram_gate_up_scales = nullptr;
    void*    ram_down_scales = nullptr;

    int32_t  vram_slot_idx = -1;            // >= 0 if currently cached in GPU hot-expert slab
    float    ewma_heat = 0.0f;              // Exponentially weighted moving average access frequency
    uint64_t last_step = 0;
};

// Fixed-capacity GPU slab holding hot routed experts for one GPU
struct HotExpertSlab {
    int32_t gpu_id = 0;
    int32_t numa_node = 0;
    int32_t max_slots = 0;                  // Number of experts that fit in this GPU's hot budget
    size_t  bytes_per_expert = 0;           // Packed weight + scale bytes per single LatentMoE expert
    void*   vram_base = nullptr;            // Single contiguous cudaMalloc slab

    // slot_idx -> packed (layer_id << 16 | expert_id), or -1 if free
    std::vector<int32_t> slot_owner;
    std::vector<float>   slot_heat;
};

// NUMA-aware memory allocator + GPU hot-expert manager
class TieredMemoryManager {
public:
    TieredMemoryManager() = default;
    ~TieredMemoryManager();

    TieredMemoryManager(const TieredMemoryManager&) = delete;
    TieredMemoryManager& operator=(const TieredMemoryManager&) = delete;

    // Allocates 64-byte aligned host memory strictly bound to a specific NUMA node via mbind()
    void* alloc_numa_ram(size_t bytes, int32_t numa_node);

    // Allocates pinned zero-copy host memory mapped into GPU address space (for Mailbox)
    void* alloc_pinned_zero_copy(size_t bytes, int32_t numa_node);

    // Allocates GPU VRAM on a specific device
    void* alloc_vram(size_t bytes, int32_t gpu_id);

    // Initializes the per-GPU hot-expert slab given remaining VRAM budget
    Status init_hot_slab(int32_t gpu_id, int32_t numa_node, size_t vram_budget_bytes,
                         size_t bytes_per_expert);

    // Lookup / update heat; returns slot_idx >= 0 if hot in VRAM, -1 if cold (compute on CPU)
    int32_t query_hot_slot(int32_t gpu_id, int32_t layer_id, int32_t expert_id, uint64_t step);

    // Pins an expert into a GPU hot slot (used at startup warm-up or async promotion)
    Status promote_expert_to_vram(int32_t gpu_id, int32_t layer_id, int32_t expert_id,
                                  const void* host_src, size_t bytes, int32_t* out_slot = nullptr);

    void* get_slot_ptr(int32_t gpu_id, int32_t slot_idx) const;
    void* get_slab_base(int32_t gpu_id) const;
    size_t get_bytes_per_expert(int32_t gpu_id) const;
    int32_t get_max_slots(int32_t gpu_id) const;

    // Auto-detects GPU -> NUMA node mapping via /sys/bus/pci/devices/.../numa_node
    static int32_t detect_gpu_numa_node(int32_t gpu_id);

private:
    struct Allocation {
        void* ptr;
        size_t bytes;
        int32_t kind; // 0=numa_mmap, 1=cuda_pinned, 2=cuda_vram
        int32_t device_id;
    };

    struct VramArena {
        uint8_t* base = nullptr;
        size_t   cap = 0;
        size_t   off = 0;
    };

    std::vector<Allocation> allocs_;
    std::unordered_map<int32_t, VramArena> vram_arenas_;
    std::unordered_map<int32_t, HotExpertSlab> slabs_;
    // (gpu_id) -> map<(layer<<16|expert), slot_idx>
    std::unordered_map<int32_t, std::unordered_map<int32_t, int32_t>> hot_index_;
    std::mutex mu_;
};

} // namespace huateng
