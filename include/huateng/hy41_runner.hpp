#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "huateng/adapter.hpp"
#include "huateng/config.hpp"
#include "huateng/dfly_drafter.hpp"
#include "huateng/engram.hpp"
#include "huateng/hy41_layer.hpp"
#include "huateng/kernels_cpu.hpp"
#include "huateng/kv_cache.hpp"
#include "huateng/loader.hpp"
#include "huateng/mailbox.hpp"
#include "huateng/memory_tier.hpp"
#include "huateng/sampler.hpp"
#include "huateng/tokenizer.hpp"
#include "huateng/types.hpp"

namespace huateng {

// Per-GPU extended scratch buffers for complete Attention + Dense/Shared/LatentMoE forward pass
struct FullRunScratch {
    float* h_pre_4 = nullptr;              // [4] FP32
    float* h_post_4 = nullptr;             // [4] FP32
    float* q_a_fp32 = nullptr;             // [1024] FP32
    half*  q_a_fp16 = nullptr;             // [1024] FP16
    float* q_full_fp32 = nullptr;          // [64 * 256] FP32
    float* kv_a_fp32 = nullptr;            // [576] FP32
    half*  c_kv_fp16 = nullptr;            // [512] FP16
    half*  k_rope_fp16 = nullptr;          // [64] FP16
    float* gate_logits = nullptr;          // [64 * 256] FP32 (Gated MLA)
    float* dense_gate = nullptr;           // [13824] FP32 (Layer 0 Dense + Shared)
    float* dense_up = nullptr;             // [13824] FP32
    half*  dense_mid = nullptr;            // [13824] FP16
    float* shared_out = nullptr;           // [3072] FP32
    float* routed_out = nullptr;           // [3072] FP32
    half*  mid_batched_16xI = nullptr;     // [16 * 1536] FP16 for zero-sync batched 16-expert MoE!

    Status allocate(int32_t gpu_id);
    void free_all(int32_t gpu_id);
};

// Complete 42-layer Hy4.1-flash-INT4 runtime runner across 4x RTX 2080 Ti 22GB (2+2 NVLink)
// + Dual-Xeon 8222L AVX-512 NUMA cold-expert pools + 118 GiB RAM-resident BF16 Engram
// + Native DFly2.1 Drafter + Live Hot-Plug PEFT LoRA & Steering Sidecars!
class Hy41Runner {
public:
    Hy41Runner() = default;
    ~Hy41Runner();

    Status load_model(const std::string& model_dir,
                      TieredMemoryManager& mem,
                      const std::vector<int32_t>& gpu_numa_map,
                      int32_t num_gpus,
                      int32_t max_seq_len = 8192);

    Status generate(const std::string& prompt,
                    const SamplingParams& sp,
                    const AdapterManager& adapters,
                    const AdapterSelection& active_adapters,
                    std::string& out_text,
                    double* out_tok_per_sec = nullptr);

    bool is_loaded() const { return loaded_; }
    const Hy41Config& config() const { return cfg_; }
    const BpeTokenizer& tokenizer() const { return tokenizer_; }
    const std::vector<int32_t>& layer_gpu_map() const { return layer_gpu_; }

private:
    Status enable_nvlink_p2p(int32_t num_gpus);
    Status upload_layer_weights(int32_t layer_id, int32_t gpu_id, TieredMemoryManager& mem);
    Status load_layer_experts_int4(int32_t layer_id, int32_t gpu_id, TieredMemoryManager& mem);
    void run_attention_sublayer(int32_t l, int32_t g, int32_t pos,
                                const AdapterManager& adapters,
                                const AdapterSelection& active_adapters);
    void run_mlp_sublayer(int32_t l, int32_t g, uint64_t step_idx,
                          const AdapterManager& adapters,
                          const AdapterSelection& active_adapters);
    int32_t forward_token(int32_t token_id, int32_t pos, uint64_t step_idx,
                          const AdapterManager& adapters,
                          const AdapterSelection& active_adapters,
                          std::vector<float>* out_host_logits = nullptr);

    Hy41Config cfg_;
    WeightLoader loader_;
    BpeTokenizer tokenizer_;
    EngramStore engram_;
    Dfly2Drafter dfly_;
    TieredMemoryManager* mem_ = nullptr;

    // Cold expert pointers in NUMA RAM (Exclusive VRAM ∩ RAM = ∅: only overflow experts live in RAM!)
    std::vector<std::vector<void*>> cold_experts_ram_;
    std::vector<int32_t*> d_hot_slot_maps_; // [42] GPU-resident [512] slot_idx table per layer!
    std::vector<bool> layer_has_cold_;      // true ONLY if any expert in layer overflowed to RAM
    std::vector<MailboxSlot*> mailboxes_;
    std::vector<std::unique_ptr<cpu_ops::NumaWorkerPool>> cpu_pools_;
    std::vector<std::unique_ptr<HybridKvCache>> kv_caches_;

    // Global tensors (GPU 0 for embed, last GPU for hc_head + final_norm + 0-ULP Cert-INT8 lm_head)
    half*  d_embed_tokens_ = nullptr;      // [120832, 3072] FP16 on GPU 0
    float* d_hc_head_fn_ = nullptr;        // [4, 12288] FP32
    float* d_hc_head_base_ = nullptr;      // [4] FP32
    float* d_hc_head_scale_ = nullptr;     // [1] FP32
    float* d_final_norm_ = nullptr;        // [3072] FP32
    int8_t* d_lm_head_i8_ = nullptr;       // [120832, 3072] Cert-INT8 (371 MB -> 2x faster, 0-ULP!)
    float* d_lm_head_scales_ = nullptr;    // [120832] FP32 per-row scales
    float* d_logits_ = nullptr;            // [120832] FP32
    int32_t* d_next_token_ = nullptr;      // [1] int32

    std::vector<Hy41LayerWeights> layers_;
    std::vector<int32_t> layer_gpu_;
    std::vector<LayerScratchpad> scratch_;
    std::vector<FullRunScratch> ext_;
    std::vector<cudaStream_t> streams_;
    std::vector<int32_t> gpu_numa_;
    std::vector<int32_t> gpu_slots_used_;
    int32_t num_gpus_ = 0;
    bool loaded_ = false;
};

} // namespace huateng
