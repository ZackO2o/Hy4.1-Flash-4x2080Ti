#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "huateng/config.hpp"
#include "huateng/types.hpp"

namespace huateng {

// Engram Conditional Memory Engine for Hy4.1-flash:
//   - Triggered ONLY on layers {2, 12, 22, 32}
//   - N-gram orders: bigram (2) and trigram (3)
//   - 8 hash heads per N-gram order, 96 dims per head -> 1536 dims total per token per Engram layer
//   - Supports TWO backends transparently:
//       1) RAM_RESIDENT (default for INT4/INT8 on 256GB RAM server: 0 disk I/O, ~1.5 us lookup!)
//       2) NVME_URING   (for 100% Native BF16 full-weight: O_DIRECT liburing async prefetch + RAM LRU row cache)

enum class EngramBackend : uint8_t {
    RAM_RESIDENT = 0,
    NVME_URING = 1,
};

struct EngramLookupRequest {
    int32_t layer_id = 1;
    int32_t token_prev2 = 120002;   // t - 2
    int32_t token_prev1 = 120002;   // t - 1
    int32_t token_curr  = 120002;   // t
};

class EngramStore {
public:
    EngramStore() = default;
    ~EngramStore();

    EngramStore(const EngramStore&) = delete;
    EngramStore& operator=(const EngramStore&) = delete;

    // Initialize either RAM-resident tables or io_uring O_DIRECT backing file + LRU row cache
    Status init_ram(const Hy41Config& cfg, DType table_dtype);
    Status init_nvme_uring(const Hy41Config& cfg, const std::string& direct_file_path,
                           DType table_dtype, size_t ram_cache_bytes, uint32_t ring_depth = 64);

    // Deterministic multi-head prime-modulo hash matching Hy4.1-flash config
    static uint64_t hash_ngram(int32_t t0, int32_t t1, int32_t t2,
                               int32_t ngram_order, int32_t head_idx,
                               int64_t prime_vocab, uint64_t seed = 0);

    // Submits asynchronous prefetch for upcoming layer (non-blocking on NVME_URING, instant no-op on RAM)
    Status prefetch_async(const EngramLookupRequest& req);

    // Fetches 1536-dim FP32 Engram vector (2 orders * 8 heads * 96 dims) into out_1536
    Status fetch_embedding(const EngramLookupRequest& req, float* out_1536);

    // Attaches a preloaded RAM pointer for a specific (layer_id, ngram_order, head_idx) table
    Status bind_ram_table(int32_t layer_id, int32_t ngram_order_idx, int32_t head_idx,
                          const void* ptr, int64_t rows);

    // Benchmarking helper: runs N random 16-head lookups via io_uring O_DIRECT and reports avg latency (us)
    Status benchmark_uring_random_reads(size_t num_tokens, double& out_avg_us, double& out_p99_us);

private:
    EngramBackend backend_ = EngramBackend::RAM_RESIDENT;
    DType dtype_ = DType::BF16;
    Hy41Config cfg_;

    // RAM backend tables: layer_id -> [2 orders][8 heads] -> pointer
    struct HeadTable {
        const void* ram_ptr = nullptr;
        uint64_t    file_offset = 0;   // 4KB aligned offset in direct file
        int64_t     num_rows = 0;
    };
    std::map<int32_t, std::array<std::array<HeadTable, 8>, 2>> tables_;

    // NVMe O_DIRECT + io_uring state
    int fd_ = -1;
    void* ring_ptr_ = nullptr;         // Opaque struct io_uring*
    void* bounce_buf_ = nullptr;       // 4KB-aligned DMA buffer for O_DIRECT reads
    size_t bounce_slots_ = 0;

    // Simple fixed-size direct-mapped RAM row cache for hot N-grams
    struct CacheLine {
        uint64_t tag = 0;
        float    vec[96];
    };
    std::vector<CacheLine> row_cache_;
    uint64_t cache_mask_ = 0;
    uint64_t cache_hits_ = 0;
    uint64_t cache_misses_ = 0;
};

} // namespace huateng
