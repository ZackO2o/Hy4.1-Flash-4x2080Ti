#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "huateng/adapter.hpp"
#include "huateng/config.hpp"
#include "huateng/engram.hpp"
#include "huateng/kernels_cpu.hpp"
#include "huateng/kv_cache.hpp"
#include "huateng/mailbox.hpp"
#include "huateng/memory_tier.hpp"
#include "huateng/tokenizer.hpp"
#include "huateng/types.hpp"

namespace huateng {

struct EngineOptions {
    std::string model_dir;                         // Path to ModelScope Hy4.1-flash or packed .htw
    ParallelMode parallel_mode = ParallelMode::CED_PP2_EP2;
    DType expert_dtype = DType::INT4_G128;         // INT4_G128 or BF16 (100% lossless full-weight)
    EngramBackend engram_backend = EngramBackend::RAM_RESIDENT;
    int32_t max_seq_len = 8192;                    // Tier-1 VRAM KV (Tier-2 UVA auto-scales 8K -> 1M!)
    bool enable_dfly2_spec = true;
    int32_t num_gpus = 4;
    size_t reserve_vram_per_gpu_mb = 2048;         // Headroom for activations/KV/CUDA context
};

struct StepMetrics {
    double total_ms = 0.0;
    double gpu_ms = 0.0;
    double cpu_cold_ms = 0.0;
    double engram_ms = 0.0;
    int32_t hot_expert_hits = 0;
    int32_t cold_expert_misses = 0;
    int32_t tokens_accepted = 1;
};

class HuaTengEngine {
public:
    HuaTengEngine() = default;
    ~HuaTengEngine();

    Status init(const EngineOptions& opts);
    void shutdown();

    // Runs one decode step (or DFly2.1 speculative block) and returns next token(s)
    Status decode_step(int32_t token_id, int32_t position,
                       std::vector<int32_t>& out_tokens, StepMetrics* metrics = nullptr);

    // Prints detected multi-GPU + dual-socket NUMA plan and memory budget
    void print_topology_report() const;

    const Hy41Config& config() const { return cfg_; }
    AdapterManager& adapters() { return adapters_; }
    BpeTokenizer& tokenizer() { return tokenizer_; }
    std::vector<int32_t> build_layer_to_gpu_map() const;

private:
    EngineOptions opts_;
    Hy41Config cfg_;
    TieredMemoryManager mem_;
    EngramStore engram_;
    AdapterManager adapters_;
    BpeTokenizer tokenizer_;
    std::vector<std::unique_ptr<HybridKvCache>> kv_caches_;
    std::vector<MailboxSlot*> mailboxes_;          // 1 per GPU
    std::vector<std::unique_ptr<cpu_ops::NumaWorkerPool>> cpu_pools_;
    std::vector<int32_t> gpu_numa_map_;
    bool initialized_ = false;
};

} // namespace huateng
