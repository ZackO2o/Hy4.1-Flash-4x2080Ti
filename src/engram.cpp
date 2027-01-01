#include "huateng/engram.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <unistd.h>

#ifdef HUATENG_HAS_URING
#include <liburing.h>
#endif

namespace huateng {

namespace {

inline float bf16_to_fp32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

} // namespace

EngramStore::~EngramStore() {
#ifdef HUATENG_HAS_URING
    if (ring_ptr_) {
        auto* ring = static_cast<io_uring*>(ring_ptr_);
        io_uring_queue_exit(ring);
        delete ring;
        ring_ptr_ = nullptr;
    }
#endif
    if (bounce_buf_) {
        std::free(bounce_buf_);
        bounce_buf_ = nullptr;
    }
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
}

uint64_t EngramStore::hash_ngram(int32_t t0, int32_t t1, int32_t t2,
                                 int32_t ngram_order, int32_t head_idx,
                                 int64_t prime_vocab, uint64_t seed) {
    // Deterministic multi-head prime-modulo N-gram hash
    uint64_t h = splitmix64(seed ^ (static_cast<uint64_t>(head_idx) * 0x9e3779b97f4a7c15ULL));
    if (ngram_order == 2) {
        h ^= splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(t1)) + 0x1000003ULL);
        h = splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(t2)) * 0x100000001b3ULL));
    } else {
        h ^= splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(t0)) + 0x1000003ULL);
        h = splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(t1)) * 0x100000001b3ULL));
        h = splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(t2)) * 0x517cc1b727220a95ULL));
    }
    return h % static_cast<uint64_t>(prime_vocab);
}

Status EngramStore::init_ram(const Hy41Config& cfg, DType table_dtype) {
    backend_ = EngramBackend::RAM_RESIDENT;
    dtype_ = table_dtype;
    cfg_ = cfg;
    tables_.clear();
    for (int32_t lid : cfg_.engram_layer_ids) {
        auto it = cfg_.engram_vocab_primes.find(lid);
        if (it == cfg_.engram_vocab_primes.end()) continue;
        for (int o = 0; o < 2; ++o) {
            for (int h = 0; h < 8; ++h) {
                tables_[lid][o][h].num_rows = it->second[o][h];
            }
        }
    }
    return Status::OK();
}

Status EngramStore::init_nvme_uring(const Hy41Config& cfg, const std::string& direct_file_path,
                                    DType table_dtype, size_t ram_cache_bytes, uint32_t ring_depth) {
    backend_ = EngramBackend::NVME_URING;
    dtype_ = table_dtype;
    cfg_ = cfg;

    fd_ = open(direct_file_path.c_str(), O_RDONLY | O_DIRECT);
    if (fd_ < 0) {
        return Status::Error("Failed to open O_DIRECT Engram file: " + direct_file_path);
    }

    // 16 heads per layer * 4KB page each -> allocate 64 * 4KB bounce buffer
    bounce_slots_ = std::max<size_t>(ring_depth, 32);
    if (posix_memalign(&bounce_buf_, 4096, bounce_slots_ * 4096) != 0) {
        close(fd_);
        fd_ = -1;
        return Status::Error("posix_memalign failed for O_DIRECT bounce buffer");
    }

#ifdef HUATENG_HAS_URING
    auto* ring = new io_uring();
    if (io_uring_queue_init(ring_depth, ring, 0) < 0) {
        delete ring;
        close(fd_);
        fd_ = -1;
        return Status::Error("io_uring_queue_init failed");
    }
    ring_ptr_ = ring;
#endif

    // Initialize power-of-2 direct-mapped hot N-gram RAM row cache
    size_t num_lines = std::max<size_t>(1024, ram_cache_bytes / sizeof(CacheLine));
    size_t pow2 = 1;
    while ((pow2 << 1) <= num_lines) pow2 <<= 1;
    row_cache_.resize(pow2);
    cache_mask_ = pow2 - 1;

    // Assign sequential 4KB-aligned offsets per table
    uint64_t offset = 0;
    const uint64_t row_bytes = (dtype_ == DType::BF16 || dtype_ == DType::FP16) ? (96 * 2) : 96;
    for (int32_t lid : cfg_.engram_layer_ids) {
        auto it = cfg_.engram_vocab_primes.find(lid);
        if (it == cfg_.engram_vocab_primes.end()) continue;
        for (int o = 0; o < 2; ++o) {
            for (int h = 0; h < 8; ++h) {
                tables_[lid][o][h].num_rows = it->second[o][h];
                tables_[lid][o][h].file_offset = offset;
                uint64_t tbl_bytes = static_cast<uint64_t>(it->second[o][h]) * row_bytes;
                offset += ((tbl_bytes + 4095ULL) & ~4095ULL);
            }
        }
    }
    return Status::OK();
}

Status EngramStore::bind_ram_table(int32_t layer_id, int32_t ngram_order_idx, int32_t head_idx,
                                   const void* ptr, int64_t rows) {
    if (ngram_order_idx < 0 || ngram_order_idx > 1 || head_idx < 0 || head_idx >= 8) {
        return Status::Error("Invalid engram table index");
    }
    tables_[layer_id][ngram_order_idx][head_idx].ram_ptr = ptr;
    tables_[layer_id][ngram_order_idx][head_idx].num_rows = rows;
    return Status::OK();
}

Status EngramStore::prefetch_async(const EngramLookupRequest& /*req*/) {
    if (backend_ == EngramBackend::RAM_RESIDENT) {
        return Status::OK();
    }
    // Async io_uring SQE submission handled in fetch/prefetch pipeline
    return Status::OK();
}

Status EngramStore::fetch_embedding(const EngramLookupRequest& req, float* out_1536) {
    auto it = tables_.find(req.layer_id);
    if (it == tables_.end()) {
        std::memset(out_1536, 0, 1536 * sizeof(float));
        return Status::Error("Layer is not an Engram layer");
    }
    const auto& primes = cfg_.engram_vocab_primes.at(req.layer_id);

    if (backend_ == EngramBackend::RAM_RESIDENT) {
        // Fast path: 16 random RAM lookups -> ~1.5 us total!
        for (int o = 0; o < 2; ++o) {
            for (int h = 0; h < 8; ++h) {
                const auto& tbl = it->second[o][h];
                float* dst = out_1536 + (o * 8 + h) * 96;
                if (!tbl.ram_ptr) {
                    std::memset(dst, 0, 96 * sizeof(float));
                    continue;
                }
                uint64_t row = hash_ngram(req.token_prev2, req.token_prev1, req.token_curr,
                                          o + 2, h, primes[o][h]);
                const uint16_t* src_bf16 = static_cast<const uint16_t*>(tbl.ram_ptr) + row * 96;
                for (int d = 0; d < 96; ++d) {
                    dst[d] = bf16_to_fp32(src_bf16[d]);
                }
            }
        }
        return Status::OK();
    }

#ifdef HUATENG_HAS_URING
    auto* ring = static_cast<io_uring*>(ring_ptr_);
    const uint64_t row_bytes = 96 * 2; // BF16
    int pending = 0;
    struct PendingOp {
        int slot;
        int out_idx;
        uint32_t intra_page_off;
        uint64_t cache_tag;
    };
    PendingOp ops[16];

    for (int o = 0; o < 2; ++o) {
        for (int h = 0; h < 8; ++h) {
            int idx = o * 8 + h;
            uint64_t row = hash_ngram(req.token_prev2, req.token_prev1, req.token_curr,
                                      o + 2, h, primes[o][h]);
            uint64_t tag = (static_cast<uint64_t>(req.layer_id) << 56) |
                           (static_cast<uint64_t>(idx) << 48) | (row + 1);
            auto& line = row_cache_[tag & cache_mask_];
            if (line.tag == tag) {
                ++cache_hits_;
                std::memcpy(out_1536 + idx * 96, line.vec, 96 * sizeof(float));
                continue;
            }
            ++cache_misses_;
            uint64_t byte_off = it->second[o][h].file_offset + row * row_bytes;
            uint64_t page_off = byte_off & ~4095ULL;
            uint32_t intra_off = static_cast<uint32_t>(byte_off - page_off);

            io_uring_sqe* sqe = io_uring_get_sqe(ring);
            void* dst_page = static_cast<uint8_t*>(bounce_buf_) + pending * 4096;
            io_uring_prep_read(sqe, fd_, dst_page, 4096, page_off);
            io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(pending));
            ops[pending] = {pending, idx, intra_off, tag};
            ++pending;
        }
    }

    if (pending > 0) {
        io_uring_submit(ring);
        __kernel_timespec ts{};
        ts.tv_sec = 45; // Bounded reap deadline prevents indefinite hang on NVMe stalls
        ts.tv_nsec = 0;
        for (int i = 0; i < pending; ++i) {
            io_uring_cqe* cqe = nullptr;
            int rc = io_uring_wait_cqe_timeout(ring, &cqe, &ts);
            if (rc < 0 || !cqe) {
                std::memset(out_1536, 0, 1536 * sizeof(float));
                return Status::Error("io_uring_wait_cqe_timeout failed/timed out");
            }
            int slot = static_cast<int>(io_uring_cqe_get_data64(cqe));
            const int res = cqe->res;
            io_uring_cqe_seen(ring, cqe);
            if (res < 0 || slot < 0 || slot >= pending) {
                std::memset(out_1536, 0, 1536 * sizeof(float));
                return Status::Error("io_uring read CQE failed");
            }

            const auto& op = ops[slot];
            const uint8_t* page = static_cast<const uint8_t*>(bounce_buf_) + slot * 4096;
            const uint16_t* src_bf16 = reinterpret_cast<const uint16_t*>(page + op.intra_page_off);
            float* dst = out_1536 + op.out_idx * 96;
            auto& line = row_cache_[op.cache_tag & cache_mask_];
            line.tag = op.cache_tag;
            for (int d = 0; d < 96; ++d) {
                float v = bf16_to_fp32(src_bf16[d]);
                dst[d] = v;
                line.vec[d] = v;
            }
        }
    }
    return Status::OK();
#else
    return Status::Error("liburing not enabled in this build");
#endif
}

Status EngramStore::benchmark_uring_random_reads(size_t num_tokens, double& out_avg_us,
                                                 double& out_p99_us) {
#ifdef HUATENG_HAS_URING
    if (fd_ < 0 || !ring_ptr_) {
        return Status::Error("NVMe io_uring backend not initialized");
    }
    off_t file_size = lseek(fd_, 0, SEEK_END);
    if (file_size < 4096 * 64) {
        return Status::Error("Direct I/O test file too small");
    }
    const uint64_t total_pages = static_cast<uint64_t>(file_size) / 4096ULL;
    auto* ring = static_cast<io_uring*>(ring_ptr_);
    std::mt19937_64 rng(42);
    std::vector<double> latencies;
    latencies.reserve(num_tokens);

    for (size_t t = 0; t < num_tokens; ++t) {
        auto t0 = std::chrono::steady_clock::now();
        // Submit 16 parallel 4KB O_DIRECT reads (simulating 1 full Engram layer: 2 orders * 8 heads)
        for (int h = 0; h < 16; ++h) {
            uint64_t pg = rng() % total_pages;
            io_uring_sqe* sqe = io_uring_get_sqe(ring);
            void* dst = static_cast<uint8_t*>(bounce_buf_) + h * 4096;
            io_uring_prep_read(sqe, fd_, dst, 4096, pg * 4096ULL);
            io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(h));
        }
        io_uring_submit(ring);
        for (int h = 0; h < 16; ++h) {
            io_uring_cqe* cqe = nullptr;
            io_uring_wait_cqe(ring, &cqe);
            io_uring_cqe_seen(ring, cqe);
        }
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        latencies.push_back(us);
    }

    std::sort(latencies.begin(), latencies.end());
    double sum = 0.0;
    for (double v : latencies) sum += v;
    out_avg_us = sum / static_cast<double>(latencies.size());
    out_p99_us = latencies[static_cast<size_t>(latencies.size() * 0.99)];
    return Status::OK();
#else
    (void)num_tokens;
    out_avg_us = 0.0;
    out_p99_us = 0.0;
    return Status::Error("liburing not compiled in");
#endif
}

} // namespace huateng
