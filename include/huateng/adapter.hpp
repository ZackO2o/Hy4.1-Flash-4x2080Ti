#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "huateng/types.hpp"

namespace huateng {

// Supported LoRA target projection hooks inside Hy4.1-flash & DeepSeek-V4.1-Flash
enum class LoraTarget : uint8_t {
    Q_A_PROJ = 0,
    Q_B_PROJ = 1,
    KV_A_PROJ = 2,
    KV_B_PROJ = 3,
    O_PROJ = 4,
    ROUTED_DOWN_PROJ = 5,     // LatentMoE 3072 -> 1536
    ROUTED_UP_PROJ = 6,       // LatentMoE 1536 -> 3072
    SHARED_GATE_PROJ = 7,
    SHARED_UP_PROJ = 8,
    SHARED_DOWN_PROJ = 9,
    DENSE_GATE_PROJ = 10,
    DENSE_UP_PROJ = 11,
    DENSE_DOWN_PROJ = 12,
    UNKNOWN = 255,
};

enum class SteeringMode : uint8_t {
    ADDITIVE = 0,             // h <- h + alpha * v
    ORTHOGONAL_PROJECT = 1,   // h <- h - alpha * dot(h, v_hat) * v_hat
    CAPPED_SUBTRACT = 2,      // h <- h - alpha * max(dot(h, v_hat) - limit, 0) * v_hat (0-hallucination!)
};

// Single (layer, target) low-rank matrix pair resident on GPU VRAM (FP16/FP32, replicated across TP GPUs)
struct LoraLayerHook {
    int32_t    layer_id = -1;
    LoraTarget target = LoraTarget::UNKNOWN;
    int32_t    rank = 0;
    int32_t    in_features = 0;
    int32_t    out_features = 0;
    int32_t    gpu_id = 0;
    int32_t    num_gpus = 0;
    half*      d_lora_A[8] = {};     // [rank, in_features] FP16 per GPU
    half*      d_lora_B[8] = {};     // [out_features, rank] FP16 per GPU
};

struct LoadedLoraAdapter {
    std::string name;
    std::string path;
    int32_t     rank = 0;
    float       lora_alpha = 1.0f;
    bool        use_rslora = false;
    float       user_scale = 1.0f;   // Multiplier on top of native alpha/r (or alpha/sqrt(r))
    int32_t     min_layer = 999;     // Earliest modified layer -> layers [0..min_layer-1] share KV zero-copy!
    int32_t     max_layer = -1;
    size_t      vram_bytes = 0;
    uint64_t    signature_hash = 0;  // Used for KV cache prefix isolation

    // key = (layer_id << 8) | static_cast<int>(target)
    std::unordered_map<uint32_t, LoraLayerHook> hooks;

    float effective_scale() const;
};

struct SteeringLayerHook {
    int32_t layer_id = -1;
    int32_t dim = 0;
    int32_t gpu_id = 0;
    int32_t num_gpus = 0;
    float   layer_alpha = 1.0f;
    float*  d_vec[8] = {};           // [dim] FP32 per GPU (unit-normalized for ORTHOGONAL_PROJECT)
};

struct LoadedSteeringSidecar {
    std::string  name;
    std::string  path;
    SteeringMode mode = SteeringMode::ORTHOGONAL_PROJECT;
    float        global_alpha = 1.0f;
    float        cap_limit = 0.0f;   // Threshold for CAPPED_SUBTRACT mode
    int32_t      min_layer = 999;
    int32_t      max_layer = -1;
    size_t       vram_bytes = 0;
    uint64_t     signature_hash = 0;

    std::unordered_map<int32_t, SteeringLayerHook> layer_hooks;
};

// Parsed active adapter stack from OpenAI "model" field, e.g.:
//   "Hy4.1-flash+lora:coder+steer:direct"
struct AdapterSelection {
    std::string base_model;
    std::vector<std::string> lora_names;
    std::vector<std::string> steering_names;
    bool empty() const { return lora_names.empty() && steering_names.empty(); }
};

// Thread-safe runtime registry for millisecond hot-load / hot-unload of LoRA & Steering adapters
class AdapterManager {
public:
    AdapterManager() = default;
    ~AdapterManager();

    AdapterManager(const AdapterManager&) = delete;
    AdapterManager& operator=(const AdapterManager&) = delete;

    // Hot-loads a standard HF PEFT LoRA directory (adapter_config.json + adapter_model.safetensors)
    // `layer_to_gpu` maps layer_id -> target GPU device (respecting PP=2 / EP=4 topology)
    Status load_lora(const std::string& name, const std::string& dir_path,
                     float user_scale, const std::vector<int32_t>& layer_to_gpu);

    // Unloads LoRA and reclaims 100% of GPU VRAM immediately
    Status unload_lora(const std::string& name);

    // Hot-loads a per-layer steering vector .safetensors file
    Status load_steering(const std::string& name, const std::string& safetensors_path,
                         SteeringMode mode, float global_alpha,
                         const std::vector<int32_t>& layer_to_gpu,
                         float cap_limit = 0.0f);

    Status unload_steering(const std::string& name);

    // Creates a synthetic in-memory LoRA / Steering adapter for unit & parity testing
    Status load_synthetic_lora_for_test(const std::string& name, int32_t layer_id,
                                        LoraTarget target, int32_t in_dim, int32_t out_dim,
                                        int32_t rank, float alpha, int32_t gpu_id,
                                        const float* h_A, const float* h_B);

    Status load_synthetic_steering_for_test(const std::string& name, int32_t layer_id,
                                            int32_t dim, SteeringMode mode, float alpha,
                                            int32_t gpu_id, const float* h_vec);

    // Applies all active LoRAs targeting (layer_id, target) onto GPU output buffer y_out[out_dim]
    void apply_lora_hooks(const AdapterSelection& sel, int32_t layer_id, LoraTarget target,
                          const half* x_in, float* y_out, float* d_rank_scratch,
                          cudaStream_t stream) const;

    // Applies all active Steering sidecars targeting layer_id onto residual hidden_fp32[dim]
    void apply_steering_hooks(const AdapterSelection& sel, int32_t layer_id,
                              float* hidden_fp32, int32_t dim, cudaStream_t stream) const;

    // Computes combined KV-isolation signature & earliest modified layer for zero-copy prefix sharing
    uint64_t compute_kv_signature(const AdapterSelection& sel, int32_t* out_min_modified_layer) const;

    // Parses "base+lora:a+steer:b" syntax
    static AdapterSelection parse_model_spec(const std::string& model_field);

    std::vector<std::string> list_lora_names() const;
    std::vector<std::string> list_steering_names() const;

private:
    void free_lora(LoadedLoraAdapter& ad);
    void free_steering(LoadedSteeringSidecar& st);

    mutable std::mutex mu_;
    std::unordered_map<std::string, LoadedLoraAdapter> loras_;
    std::unordered_map<std::string, LoadedSteeringSidecar> steerings_;
};

namespace cuda_ops {

// Fused SM75 LoRA low-rank bypass:
//   tmp[r] = A[r, K] @ x[K]
//   y[N]  += scale * (B[N, r] @ tmp[r])
// Strict FP32 accumulation; works seamlessly on top of INT4 / FP8 / FP16 / BF16 base GEMV!
void launch_sm75_lora_add(
    const half* d_lora_A,       // [rank, K]
    const half* d_lora_B,       // [N, rank]
    const half* x_in,           // [K]
    float* d_rank_scratch,      // [rank] FP32
    float* y_out,               // [N] FP32 (accumulated in-place)
    int32_t N,
    int32_t K,
    int32_t rank,
    float scale,
    cudaStream_t stream);

// Fused SM75 Residual Steering kernel (FP32):
//   ADDITIVE           : h[d] += alpha * v[d]
//   ORTHOGONAL_PROJECT : h[d] -= alpha * dot(h, v_hat) * v_hat[d]
//   CAPPED_SUBTRACT    : h[d] -= alpha * max(dot(h, v_hat) - cap_limit, 0) * v_hat[d]
void launch_sm75_steering_apply(
    float* hidden_fp32,
    const float* d_vec,
    int32_t dim,
    float alpha,
    SteeringMode mode,
    cudaStream_t stream,
    float cap_limit = 0.0f);

} // namespace cuda_ops
} // namespace huateng
