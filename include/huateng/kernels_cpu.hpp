#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

#include "huateng/mailbox.hpp"
#include "huateng/types.hpp"

namespace huateng {
namespace cpu_ops {

// -----------------------------------------------------------------------------
// AVX-512 Cold LatentMoE Expert Kernels (for Dual-Xeon 8222L, 36C/72T)
// -----------------------------------------------------------------------------

// Single-expert SwiGLU (dim=1536, inter=1536, swiglu_limit=10.0) in INT4_G128:
// Computes y_out[0..1535] += router_weight * (clamp(silu(x@W_gate^T)*(x@W_up^T), -lim, lim) @ W_down^T)
void avx512_latent_expert_int4_g128(
    const uint32_t* W_gate, const uint16_t* S_gate_fp16,
    const uint32_t* W_up,   const uint16_t* S_up_fp16,
    const uint32_t* W_down, const uint16_t* S_down_fp16,
    const float* x_latent,
    float* y_accum,
    int32_t dim,
    int32_t inter_dim,
    float router_weight,
    float swiglu_limit,
    int32_t row_begin,
    int32_t row_end);

// Single-expert SwiGLU in 100% lossless Native BF16 (direct ModelScope full-weight!)
void avx512_latent_expert_bf16(
    const uint16_t* W_gate_bf16,
    const uint16_t* W_up_bf16,
    const uint16_t* W_down_bf16,
    const float* x_latent,
    float* y_accum,
    int32_t dim,
    int32_t inter_dim,
    float router_weight,
    float swiglu_limit);

// Standalone GEMV helper for micro-benchmarking AVX-512 NUMA bandwidth
void avx512_gemv_int4_g128_rows(
    const uint32_t* W_packed,
    const uint16_t* scales_fp16,
    const float* x,
    float* y,
    int32_t K,
    int32_t row_begin,
    int32_t row_end);

void avx512_gemv_bf16_rows(
    const uint16_t* W_bf16,
    const float* x,
    float* y,
    int32_t K,
    int32_t row_begin,
    int32_t row_end);

// Callback invoked by NumaWorkerPool when GPU rings the Mailbox doorbell
using ColdExpertResolver = std::function<void(
    int32_t layer_id,
    int32_t expert_id,
    const float* x_in,
    float* y_accum,
    float router_weight,
    int32_t worker_id,
    int32_t num_workers)>;

// Strictly NUMA-pinned thread pool that monitors one or more GPU MailboxSlots
class NumaWorkerPool {
public:
    NumaWorkerPool() = default;
    ~NumaWorkerPool();

    NumaWorkerPool(const NumaWorkerPool&) = delete;
    NumaWorkerPool& operator=(const NumaWorkerPool&) = delete;

    // Starts `num_threads` threads strictly pinned to CPU cores of `numa_node`
    Status start(int32_t numa_node, int32_t num_threads,
                 MailboxSlot* slot, ColdExpertResolver resolver);
    void stop();

    uint64_t tasks_completed() const { return completed_.load(std::memory_order_relaxed); }

private:
    void worker_loop(int32_t tid, int32_t cpu_core);

    int32_t numa_node_ = 0;
    int32_t num_threads_ = 0;
    MailboxSlot* slot_ = nullptr;
    ColdExpertResolver resolver_;
    std::vector<std::thread> threads_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<uint64_t> active_epoch_{0};
    std::atomic<int32_t> workers_done_{0};
    std::atomic<uint64_t> completed_{0};
};

} // namespace cpu_ops
} // namespace huateng
