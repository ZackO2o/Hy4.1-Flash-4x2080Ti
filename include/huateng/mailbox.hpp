#pragma once

#include <atomic>
#include <cstdint>

namespace huateng {

// Lock-free GPU <-> CPU zero-copy pinned-memory Mailbox.
// Enables GPU to offload cold LatentMoE experts (dim=1536 -> only 3 KB/token!)
// to local NUMA Xeon AVX-512 threads WITHOUT breaking CUDA Graph or calling cudaDeviceSynchronize().

static constexpr int32_t HT_MAX_DRAFT_TOKENS = 8;      // DFly2.1 block_size = 8
static constexpr int32_t HT_MAX_COLD_EXPERTS = 16;     // Top-16 per token in Hy4.1-flash
static constexpr int32_t HT_LATENT_DIM = 1536;         // LatentMoE compressed hidden dim

enum class MailboxCmd : uint32_t {
    NOP = 0,
    COMPUTE_COLD_EXPERTS = 1,
    SHUTDOWN = 2,
};

struct alignas(64) ColdExpertTask {
    int32_t  token_idx;       // 0 .. num_tokens - 1
    int32_t  expert_id;       // 0 .. 511
    float    router_weight;   // Normalized sigmoid weight * routed_scaling_factor
    uint32_t pad;
};

struct alignas(64) MailboxSlot {
    // --- Cache line 0: GPU -> CPU doorbell ---
    volatile uint64_t req_epoch;       // Incremented by GPU after writing inputs + __threadfence_system()
    volatile uint32_t cmd;             // MailboxCmd
    int32_t           layer_id;        // Which MoE layer (1..41)
    int32_t           num_tokens;      // 1 (decode) .. 8 (DFly2.1 verify batch)
    int32_t           num_tasks;       // Total cold (token, expert) pairs <= HT_MAX_DRAFT_TOKENS * HT_MAX_COLD_EXPERTS
    uint32_t          pad0[9];

    // --- Cache line 1: CPU -> GPU doorbell ---
    volatile uint64_t done_epoch;      // Incremented by CPU NUMA pool after writing output_acc + release fence
    volatile uint64_t cpu_cycles;      // Profiling: TSC / ns elapsed on CPU
    uint64_t          pad1[6];

    // --- Task list ---
    ColdExpertTask tasks[HT_MAX_DRAFT_TOKENS * HT_MAX_COLD_EXPERTS];

    // --- Input activations in LatentMoE space (FP32 for zero conversion cost on AVX-512; 8*1536*4B = 48 KB) ---
    alignas(64) float latent_in[HT_MAX_DRAFT_TOKENS * HT_LATENT_DIM];

    // --- Output weighted sum per token in LatentMoE space (accumulated by CPU, reduced onto GPU) ---
    alignas(64) float latent_out[HT_MAX_DRAFT_TOKENS * HT_LATENT_DIM];
};

static_assert(sizeof(MailboxSlot) % 64 == 0, "MailboxSlot must be 64-byte cacheline aligned");

} // namespace huateng
