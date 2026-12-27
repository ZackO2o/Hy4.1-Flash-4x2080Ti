#include "huateng/memory_tier.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sys/mman.h>

#ifdef HUATENG_HAS_NUMA
#include <numa.h>
#include <numaif.h>
#endif

namespace huateng {

TieredMemoryManager::~TieredMemoryManager() {
    for (auto it = allocs_.rbegin(); it != allocs_.rend(); ++it) {
        if (!it->ptr) continue;
        if (it->kind == 0) {
            munmap(it->ptr, it->bytes);
        } else if (it->kind == 1) {
            cudaFreeHost(it->ptr);
        } else if (it->kind == 2) {
            cudaSetDevice(it->device_id);
            cudaFree(it->ptr);
        }
    }
    allocs_.clear();
}

void* TieredMemoryManager::alloc_numa_ram(size_t bytes, int32_t numa_node) {
    if (bytes == 0) return nullptr;
    // Align to 2MB boundary for THP friendliness
    constexpr size_t kAlign = 2ULL * 1024ULL * 1024ULL;
    size_t aligned = ((bytes + kAlign - 1) / kAlign) * kAlign;

    void* ptr = mmap(nullptr, aligned, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) return nullptr;

    madvise(ptr, aligned, MADV_HUGEPAGE);

#ifdef HUATENG_HAS_NUMA
    if (numa_available() >= 0 && numa_node >= 0) {
        unsigned long nodemask = 1UL << static_cast<unsigned long>(numa_node);
        mbind(ptr, aligned, MPOL_BIND, &nodemask, sizeof(nodemask) * 8, MPOL_MF_MOVE);
    }
#endif

    // Fault pages on the bound NUMA node
    std::memset(ptr, 0, aligned);

    std::lock_guard<std::mutex> lk(mu_);
    allocs_.push_back({ptr, aligned, 0, numa_node});
    return ptr;
}

void* TieredMemoryManager::alloc_pinned_zero_copy(size_t bytes, int32_t numa_node) {
    if (bytes == 0) return nullptr;
#ifdef HUATENG_HAS_NUMA
    if (numa_available() >= 0 && numa_node >= 0) {
        numa_run_on_node(numa_node);
    }
#endif
    void* ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&ptr, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) {
        return nullptr;
    }
    std::memset(ptr, 0, bytes);

    std::lock_guard<std::mutex> lk(mu_);
    allocs_.push_back({ptr, bytes, 1, numa_node});
    return ptr;
}

void* TieredMemoryManager::alloc_vram(size_t bytes, int32_t gpu_id) {
    if (bytes == 0) return nullptr;
    if (cudaSetDevice(gpu_id) != cudaSuccess) return nullptr;

    // 256-byte aligned sub-allocation from 64 MiB chunks eliminates 2 MiB cudaMalloc page fragmentation!
    constexpr size_t kAlign = 256;
    constexpr size_t kChunkBytes = 64ULL * 1024ULL * 1024ULL;
    size_t aligned = (bytes + kAlign - 1) & ~(kAlign - 1);

    if (aligned <= (kChunkBytes / 2)) {
        std::lock_guard<std::mutex> lk(mu_);
        auto& arena = vram_arenas_[gpu_id];
        if (!arena.base || arena.off + aligned > arena.cap) {
            void* chunk = nullptr;
            if (cudaMalloc(&chunk, kChunkBytes) != cudaSuccess) return nullptr;
            allocs_.push_back({chunk, kChunkBytes, 2, gpu_id});
            arena.base = static_cast<uint8_t*>(chunk);
            arena.cap = kChunkBytes;
            arena.off = 0;
        }
        void* out = arena.base + arena.off;
        arena.off += aligned;
        return out;
    }

    void* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    allocs_.push_back({ptr, bytes, 2, gpu_id});
    return ptr;
}

Status TieredMemoryManager::init_hot_slab(int32_t gpu_id, int32_t numa_node,
                                          size_t vram_budget_bytes,
                                          size_t bytes_per_expert) {
    if (bytes_per_expert == 0) {
        return Status::Error("bytes_per_expert must be > 0");
    }
    int32_t max_slots = static_cast<int32_t>(vram_budget_bytes / bytes_per_expert);
    if (max_slots <= 0) {
        return Status::Error("Insufficient VRAM budget for even 1 hot expert");
    }
    size_t slab_bytes = static_cast<size_t>(max_slots) * bytes_per_expert;
    void* base = alloc_vram(slab_bytes, gpu_id);
    if (!base) {
        return Status::Error("cudaMalloc failed for hot expert slab on GPU " + std::to_string(gpu_id));
    }

    std::lock_guard<std::mutex> lk(mu_);
    HotExpertSlab slab;
    slab.gpu_id = gpu_id;
    slab.numa_node = numa_node;
    slab.max_slots = max_slots;
    slab.bytes_per_expert = bytes_per_expert;
    slab.vram_base = base;
    slab.slot_owner.assign(max_slots, -1);
    slab.slot_heat.assign(max_slots, 0.0f);
    slabs_[gpu_id] = std::move(slab);
    hot_index_[gpu_id].clear();
    return Status::OK();
}

int32_t TieredMemoryManager::query_hot_slot(int32_t gpu_id, int32_t layer_id,
                                            int32_t expert_id, uint64_t /*step*/) {
    int32_t key = (layer_id << 16) | (expert_id & 0xFFFF);
    auto it_gpu = hot_index_.find(gpu_id);
    if (it_gpu == hot_index_.end()) return -1;
    auto it = it_gpu->second.find(key);
    if (it == it_gpu->second.end()) return -1;

    int32_t slot = it->second;
    auto& slab = slabs_[gpu_id];
    slab.slot_heat[slot] = slab.slot_heat[slot] * 0.95f + 1.0f;
    return slot;
}

Status TieredMemoryManager::promote_expert_to_vram(int32_t gpu_id, int32_t layer_id,
                                                   int32_t expert_id, const void* host_src,
                                                   size_t bytes, int32_t* out_slot) {
    auto it_slab = slabs_.find(gpu_id);
    if (it_slab == slabs_.end()) {
        return Status::Error("Hot slab not initialized for GPU " + std::to_string(gpu_id));
    }
    auto& slab = it_slab->second;
    if (bytes > slab.bytes_per_expert) {
        return Status::Error("Expert size exceeds slab slot size");
    }

    int32_t key = (layer_id << 16) | (expert_id & 0xFFFF);
    auto& idx = hot_index_[gpu_id];
    auto existing = idx.find(key);
    int32_t target_slot = -1;

    if (existing != idx.end()) {
        target_slot = existing->second;
    } else {
        // Find free slot or evict lowest-heat victim
        float min_heat = std::numeric_limits<float>::max();
        for (int32_t s = 0; s < slab.max_slots; ++s) {
            if (slab.slot_owner[s] < 0) {
                target_slot = s;
                break;
            }
            if (slab.slot_heat[s] < min_heat) {
                min_heat = slab.slot_heat[s];
                target_slot = s;
            }
        }
        if (slab.slot_owner[target_slot] >= 0) {
            idx.erase(slab.slot_owner[target_slot]);
        }
        slab.slot_owner[target_slot] = key;
        slab.slot_heat[target_slot] = 1.0f;
        idx[key] = target_slot;
    }

    if (host_src && bytes > 0) {
        cudaSetDevice(gpu_id);
        void* dst = static_cast<uint8_t*>(slab.vram_base) +
                    static_cast<size_t>(target_slot) * slab.bytes_per_expert;
        cudaError_t err = cudaMemcpy(dst, host_src, bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            return Status::Error(std::string("cudaMemcpy failed: ") + cudaGetErrorString(err));
        }
    }
    if (out_slot) *out_slot = target_slot;
    return Status::OK();
}

void* TieredMemoryManager::get_slot_ptr(int32_t gpu_id, int32_t slot_idx) const {
    auto it = slabs_.find(gpu_id);
    if (it == slabs_.end() || slot_idx < 0 || slot_idx >= it->second.max_slots) return nullptr;
    return static_cast<uint8_t*>(it->second.vram_base) +
           static_cast<size_t>(slot_idx) * it->second.bytes_per_expert;
}

void* TieredMemoryManager::get_slab_base(int32_t gpu_id) const {
    auto it = slabs_.find(gpu_id);
    return (it == slabs_.end()) ? nullptr : it->second.vram_base;
}

size_t TieredMemoryManager::get_bytes_per_expert(int32_t gpu_id) const {
    auto it = slabs_.find(gpu_id);
    return (it == slabs_.end()) ? 0 : it->second.bytes_per_expert;
}

int32_t TieredMemoryManager::get_max_slots(int32_t gpu_id) const {
    auto it = slabs_.find(gpu_id);
    return (it == slabs_.end()) ? 0 : it->second.max_slots;
}

int32_t TieredMemoryManager::detect_gpu_numa_node(int32_t gpu_id) {
    char bus_id[64] = {0};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), gpu_id) != cudaSuccess) {
        return 0;
    }
    for (char* p = bus_id; *p; ++p) {
        if (*p >= 'A' && *p <= 'Z') *p = static_cast<char>(*p - 'A' + 'a');
    }
    std::string path = std::string("/sys/bus/pci/devices/") + bus_id + "/numa_node";
    std::ifstream ifs(path);
    int32_t node = 0;
    if (ifs >> node && node >= 0) {
        return node;
    }
    return 0;
}

} // namespace huateng
