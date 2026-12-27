#include "huateng/engine.hpp"

#include <cuda_runtime.h>
#include <cstdio>

namespace huateng {

HuaTengEngine::~HuaTengEngine() {
    shutdown();
}

Status HuaTengEngine::init(const EngineOptions& opts) {
    opts_ = opts;
    if (!opts_.model_dir.empty()) {
        std::string cfg_path = opts_.model_dir + "/config.json";
        Status st = Hy41Config::LoadFromJsonFile(cfg_path, cfg_);
        if (!st) {
            cfg_ = Hy41Config::DefaultOfficial();
        }
    } else {
        cfg_ = Hy41Config::DefaultOfficial();
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return Status::Error("No CUDA GPUs detected");
    }
    opts_.num_gpus = std::min(opts_.num_gpus, dev_count);

    gpu_numa_map_.resize(opts_.num_gpus);
    mailboxes_.resize(opts_.num_gpus, nullptr);
    kv_caches_.resize(opts_.num_gpus);

    // Bytes per single LatentMoE routed expert (3 * 1536 * 1536 = 7,077,888 params)
    const size_t expert_params = 3ULL * cfg_.routed_expert_hidden_size * cfg_.moe_intermediate_size;
    size_t bytes_per_expert = 0;
    if (opts_.expert_dtype == DType::INT4_G128) {
        // 0.5 bytes/param + 1 FP16 scale per 128 params
        bytes_per_expert = (expert_params / 2) + (expert_params / 128) * 2;
    } else {
        // Full 16-bit lossless BF16/FP16
        bytes_per_expert = expert_params * 2;
    }

    for (int g = 0; g < opts_.num_gpus; ++g) {
        cudaSetDevice(g);
        gpu_numa_map_[g] = TieredMemoryManager::detect_gpu_numa_node(g);

        // Allocate zero-copy pinned Mailbox on this GPU's local NUMA node
        mailboxes_[g] = static_cast<MailboxSlot*>(
            mem_.alloc_pinned_zero_copy(sizeof(MailboxSlot), gpu_numa_map_[g]));
        if (!mailboxes_[g]) {
            return Status::Error("Failed to allocate pinned MailboxSlot for GPU " + std::to_string(g));
        }

        // Allocate hybrid KV cache for this GPU's assigned layers
        kv_caches_[g] = std::make_unique<HybridKvCache>();
        int l_begin = 0, l_end = cfg_.num_hidden_layers;
        if (opts_.parallel_mode == ParallelMode::CED_PP2_EP2 && opts_.num_gpus >= 2) {
            int half_layers = cfg_.num_hidden_layers / 2; // 21 + 21
            if (gpu_numa_map_[g] == 0) {
                l_begin = 0;
                l_end = half_layers;
            } else {
                l_begin = half_layers;
                l_end = cfg_.num_hidden_layers;
            }
        }
        Status kv_st = kv_caches_[g]->init_layers(cfg_, l_begin, l_end, g, opts_.max_seq_len);
        if (!kv_st) return kv_st;

        // Calculate remaining VRAM for hot expert cache slab
        size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        size_t reserve = opts_.reserve_vram_per_gpu_mb * 1024ULL * 1024ULL;
        size_t hot_budget = (free_vram > reserve) ? (free_vram - reserve) : 0;
        if (hot_budget >= bytes_per_expert) {
            Status slab_st = mem_.init_hot_slab(g, gpu_numa_map_[g], hot_budget, bytes_per_expert);
            if (!slab_st) return slab_st;
        }
    }

    if (opts_.engram_backend == EngramBackend::RAM_RESIDENT) {
        Status est = engram_.init_ram(cfg_, DType::BF16);
        if (!est) return est;
    }

    if (!opts_.model_dir.empty()) {
        std::string tok_path = opts_.model_dir + "/tokenizer.json";
        auto tst = tokenizer_.load_from_json(tok_path);
        if (tst) {
            std::printf("[HuaTeng] Loaded native BPE tokenizer (%zu tokens)\n", tokenizer_.vocab_size());
        }
    }

    initialized_ = true;
    return Status::OK();
}

std::vector<int32_t> HuaTengEngine::build_layer_to_gpu_map() const {
    std::vector<int32_t> map(cfg_.num_hidden_layers, 0);
    if (opts_.num_gpus <= 1) return map;
    int half = cfg_.num_hidden_layers / 2;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        if (opts_.parallel_mode == ParallelMode::CED_PP2_EP2 && opts_.num_gpus >= 4) {
            map[l] = (l < half) ? (l % 2) : (2 + (l % 2));
        } else {
            map[l] = l % opts_.num_gpus;
        }
    }
    return map;
}

void HuaTengEngine::shutdown() {
    for (auto& pool : cpu_pools_) {
        if (pool) pool->stop();
    }
    cpu_pools_.clear();
    initialized_ = false;
}

Status HuaTengEngine::decode_step(int32_t /*token_id*/, int32_t /*position*/,
                                  std::vector<int32_t>& out_tokens, StepMetrics* metrics) {
    if (!initialized_) return Status::Error("HuaTengEngine not initialized");
    out_tokens.clear();
    if (metrics) *metrics = StepMetrics{};
    return Status::Error("Weights not loaded yet: run tools/pack_hy41.py to pack ModelScope Hy4.1-flash");
}

void HuaTengEngine::print_topology_report() const {
    std::printf("================ HuaTeng Engine Topology Report ================\n");
    std::printf("Model: Tencent-Hunyuan/Hy4.1-flash (%d layers: 1 Dense + %d LatentMoE)\n",
                cfg_.num_hidden_layers, cfg_.num_hidden_layers - cfg_.first_k_dense_replace);
    std::printf("Hidden: %d | LatentMoE: %d (512 experts, Top-%d, SwiGLU limit=%.1f)\n",
                cfg_.hidden_size, cfg_.routed_expert_hidden_size,
                cfg_.num_experts_per_tok, cfg_.swiglu_limit);
    std::printf("Engram Layers: [1, 11, 21, 31] (0-idx) | DFly2.1 Drafter: %d layers (block=%d)\n",
                cfg_.dfly_num_layers, cfg_.dfly_block_size);
    std::printf("Expert Precision: %s | Parallel Mode: %s\n",
                (opts_.expert_dtype == DType::INT4_G128) ? "INT4_G128" : "BF16 (Full-Weight)",
                (opts_.parallel_mode == ParallelMode::CED_PP2_EP2) ? "PP=2 (Dual-Socket) + EP=2" : "Global EP=4");

    int64_t total_slots = 0;
    for (int g = 0; g < opts_.num_gpus; ++g) {
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, g);
        int slots = mem_.get_max_slots(g);
        total_slots += slots;
        std::printf("  GPU %d: %-28s | SM%d%d | %.2f GiB | NUMA %d | KV %.1f MiB | HotSlots: %d\n",
                    g, prop.name, prop.major, prop.minor,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                    gpu_numa_map_[g],
                    kv_caches_[g] ? (static_cast<double>(kv_caches_[g]->total_vram_bytes()) / (1024.0 * 1024.0)) : 0.0,
                    slots);
    }
    const int64_t total_experts = static_cast<int64_t>(cfg_.num_hidden_layers - 1) * cfg_.n_routed_experts;
    std::printf("Total Hot Expert Capacity in VRAM: %lld / %lld (%.1f%% resident in L0 VRAM)\n",
                static_cast<long long>(total_slots), static_cast<long long>(total_experts),
                100.0 * static_cast<double>(total_slots) / static_cast<double>(total_experts));
    std::printf("================================================================\n");
}

} // namespace huateng
