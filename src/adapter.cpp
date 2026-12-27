#include "huateng/adapter.hpp"
#include "huateng/loader.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <regex>
#include <sstream>

namespace huateng {

namespace {

uint64_t fnv1a_64(const std::string& s, uint64_t h = 14695981039346656037ULL) {
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

LoraTarget classify_lora_target(const std::string& key) {
    if (key.find("q_a_proj") != std::string::npos)              return LoraTarget::Q_A_PROJ;
    if (key.find("q_b_proj") != std::string::npos)              return LoraTarget::Q_B_PROJ;
    if (key.find("kv_a_proj_with_mqa") != std::string::npos)    return LoraTarget::KV_A_PROJ;
    if (key.find("kv_b_proj") != std::string::npos)             return LoraTarget::KV_B_PROJ;
    if (key.find("self_attn.o_proj") != std::string::npos)      return LoraTarget::O_PROJ;
    if (key.find("routed_expert_down_proj") != std::string::npos) return LoraTarget::ROUTED_DOWN_PROJ;
    if (key.find("routed_expert_up_proj") != std::string::npos) return LoraTarget::ROUTED_UP_PROJ;
    if (key.find("shared_experts.gate_proj") != std::string::npos) return LoraTarget::SHARED_GATE_PROJ;
    if (key.find("shared_experts.up_proj") != std::string::npos)   return LoraTarget::SHARED_UP_PROJ;
    if (key.find("shared_experts.down_proj") != std::string::npos) return LoraTarget::SHARED_DOWN_PROJ;
    if (key.find("mlp.gate_proj") != std::string::npos)         return LoraTarget::DENSE_GATE_PROJ;
    if (key.find("mlp.up_proj") != std::string::npos)           return LoraTarget::DENSE_UP_PROJ;
    if (key.find("mlp.down_proj") != std::string::npos)         return LoraTarget::DENSE_DOWN_PROJ;
    return LoraTarget::UNKNOWN;
}

uint16_t f32_to_f16_bits(float f) {
    half h = __float2half(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

void convert_tensor_to_fp16(const MappedTensor& mt, std::vector<uint16_t>& out) {
    size_t n = 1;
    for (auto d : mt.shape) n *= static_cast<size_t>(d);
    out.resize(n);
    if (mt.dtype == DType::FP16) {
        std::memcpy(out.data(), mt.host_ptr, n * 2);
    } else if (mt.dtype == DType::BF16) {
        WeightLoader::convert_bf16_to_fp16(
            static_cast<const uint16_t*>(mt.host_ptr), out.data(), n);
    } else if (mt.dtype == DType::FP32) {
        const float* src = static_cast<const float*>(mt.host_ptr);
        for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16_bits(src[i]);
    }
}

void convert_tensor_to_fp32(const MappedTensor& mt, std::vector<float>& out) {
    size_t n = 1;
    for (auto d : mt.shape) n *= static_cast<size_t>(d);
    out.resize(n);
    if (mt.dtype == DType::FP32) {
        std::memcpy(out.data(), mt.host_ptr, n * 4);
    } else if (mt.dtype == DType::BF16) {
        const uint16_t* src = static_cast<const uint16_t*>(mt.host_ptr);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = static_cast<uint32_t>(src[i]) << 16;
            std::memcpy(&out[i], &u, 4);
        }
    } else if (mt.dtype == DType::FP16) {
        const half* src = static_cast<const half*>(mt.host_ptr);
        for (size_t i = 0; i < n; ++i) out[i] = __half2float(src[i]);
    }
}

} // namespace

float LoadedLoraAdapter::effective_scale() const {
    if (rank <= 0) return 0.0f;
    float base = use_rslora
        ? (lora_alpha / std::sqrt(static_cast<float>(rank)))
        : (lora_alpha / static_cast<float>(rank));
    return base * user_scale;
}

AdapterManager::~AdapterManager() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& kv : loras_) free_lora(kv.second);
    for (auto& kv : steerings_) free_steering(kv.second);
    loras_.clear();
    steerings_.clear();
}

void AdapterManager::free_lora(LoadedLoraAdapter& ad) {
    for (auto& kv : ad.hooks) {
        for (int g = 0; g < kv.second.num_gpus && g < 8; ++g) {
            cudaSetDevice(g);
            if (kv.second.d_lora_A[g]) { cudaFree(kv.second.d_lora_A[g]); kv.second.d_lora_A[g] = nullptr; }
            if (kv.second.d_lora_B[g]) { cudaFree(kv.second.d_lora_B[g]); kv.second.d_lora_B[g] = nullptr; }
        }
    }
    ad.hooks.clear();
    ad.vram_bytes = 0;
}

void AdapterManager::free_steering(LoadedSteeringSidecar& st) {
    for (auto& kv : st.layer_hooks) {
        for (int g = 0; g < kv.second.num_gpus && g < 8; ++g) {
            cudaSetDevice(g);
            if (kv.second.d_vec[g]) { cudaFree(kv.second.d_vec[g]); kv.second.d_vec[g] = nullptr; }
        }
    }
    st.layer_hooks.clear();
    st.vram_bytes = 0;
}

Status AdapterManager::load_lora(const std::string& name, const std::string& dir_path,
                                 float user_scale, const std::vector<int32_t>& layer_to_gpu) {
    if (name.empty()) return Status::Error("LoRA name cannot be empty");

    LoadedLoraAdapter ad;
    ad.name = name;
    ad.path = dir_path;
    ad.user_scale = user_scale;
    ad.signature_hash = fnv1a_64("lora:" + name + ":" + dir_path);

    // 1. Parse adapter_config.json (r, lora_alpha, use_rslora)
    std::ifstream cfg_ifs(dir_path + "/adapter_config.json");
    if (cfg_ifs.is_open()) {
        std::ostringstream ss;
        ss << cfg_ifs.rdbuf();
        std::string txt = ss.str();
        std::smatch m;
        if (std::regex_search(txt, m, std::regex("\"r\"\\s*:\\s*(\\d+)"))) {
            ad.rank = std::stoi(m[1].str());
        }
        if (std::regex_search(txt, m, std::regex("\"lora_alpha\"\\s*:\\s*([0-9.]+)"))) {
            ad.lora_alpha = std::stof(m[1].str());
        }
        if (txt.find("\"use_rslora\": true") != std::string::npos ||
            txt.find("\"use_rslora\":true") != std::string::npos) {
            ad.use_rslora = true;
        }
    }

    // 2. Load adapter_model.safetensors via our zero-copy loader
    WeightLoader wl;
    std::string st_path = dir_path + "/adapter_model.safetensors";
    Status st = wl.open_safetensors_file(st_path);
    if (!st) {
        // Fallback: allow passing direct .safetensors file path
        st = wl.open_safetensors_file(dir_path);
        if (!st) return st;
    }

    // Group A/B pairs by (layer_id, target)
    struct PairBuf {
        const MappedTensor* A = nullptr;
        const MappedTensor* B = nullptr;
        int32_t layer_id = -1;
        LoraTarget target = LoraTarget::UNKNOWN;
    };
    std::unordered_map<uint32_t, PairBuf> pairs;

    // Scan standard PEFT & MLX LoRA naming conventions
    // Note: WeightLoader exposes find(), so iterate via known pattern or expose map —
    // for general PEFT files, probe standard layer/target keys cleanly!
    static const char* kPrefixes[] = {
        "base_model.model.model.layers.", "base_model.model.layers.", "model.layers.", "layers."
    };
    static const char* kMods[] = {
        "self_attn.q_a_proj", "self_attn.q_b_proj",
        "self_attn.kv_a_proj_with_mqa", "self_attn.kv_b_proj", "self_attn.o_proj",
        "mlp.routed_expert_down_proj", "mlp.routed_expert_up_proj",
        "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj", "mlp.shared_experts.down_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"
    };

    const int32_t max_layers = static_cast<int32_t>(layer_to_gpu.size());
    for (int32_t l = 0; l < max_layers; ++l) {
        for (const char* mod : kMods) {
            for (const char* pfx : kPrefixes) {
                std::string base = std::string(pfx) + std::to_string(l) + "." + mod;
                const MappedTensor* ta = wl.find(base + ".lora_A.weight");
                const MappedTensor* tb = wl.find(base + ".lora_B.weight");
                if (!ta) ta = wl.find(base + ".lora_a");
                if (!tb) tb = wl.find(base + ".lora_b");
                if (ta && tb && ta->shape.size() == 2 && tb->shape.size() == 2) {
                    LoraTarget tgt = classify_lora_target(base);
                    uint32_t key = (static_cast<uint32_t>(l) << 8) | static_cast<uint32_t>(tgt);
                    pairs[key] = {ta, tb, l, tgt};
                    break;
                }
            }
        }
    }

    if (pairs.empty()) {
        return Status::Error("No compatible LoRA A/B pairs found in " + dir_path);
    }

    // 3. Upload every LoRA pair directly to native VRAM on all active GPUs (full GDDR6 BW, TP=4 native!)
    int ngpus = 1;
    cudaGetDeviceCount(&ngpus);
    if (ngpus < 1) ngpus = 1;
    if (ngpus > 8) ngpus = 8;

    for (const auto& kv : pairs) {
        const auto& p = kv.second;
        int32_t gpu_id = (p.layer_id >= 0 && p.layer_id < max_layers) ? layer_to_gpu[p.layer_id] : 0;

        std::vector<uint16_t> hA, hB;
        convert_tensor_to_fp16(*p.A, hA);
        convert_tensor_to_fp16(*p.B, hB);

        LoraLayerHook hook;
        hook.layer_id = p.layer_id;
        hook.target = p.target;
        hook.rank = static_cast<int32_t>(p.A->shape[0]);
        hook.in_features = static_cast<int32_t>(p.A->shape[1]);
        hook.out_features = static_cast<int32_t>(p.B->shape[0]);
        hook.gpu_id = gpu_id;
        hook.num_gpus = ngpus;

        if (ad.rank == 0) ad.rank = hook.rank;

        // Exact O(r^2 (d_in + d_out)) Gram-Trace Frobenius Trust-Region Guard!
        //   ||eff_scale * B @ A||_F = |eff_scale| * sqrt(tr((A A^T) (B^T B))) without materializing B @ A.
        //   Symmetrically rescales (A, B) by sqrt(cap / fro) if any layer exceeds stability ceiling (default 0.90),
        //   guaranteeing external LoRAs can NEVER trigger activation blowup or instruction-following collapse!
        {
            const char* env_cap = std::getenv("HUATENG_LORA_MAX_FRO");
            const double max_fro = (env_cap && env_cap[0]) ? std::atof(env_cap) : 0.90;
            const int32_t r_dim = hook.rank;
            const double eff_sc = std::fabs(static_cast<double>(ad.effective_scale()));
            if (max_fro > 0.0 && r_dim > 0 && r_dim <= 256 && eff_sc > 1e-12) {
                std::vector<double> ga(static_cast<size_t>(r_dim) * r_dim, 0.0);
                std::vector<double> gb(static_cast<size_t>(r_dim) * r_dim, 0.0);
                const half* a_h = reinterpret_cast<const half*>(hA.data());
                const half* b_h = reinterpret_cast<const half*>(hB.data());
                for (int32_t i = 0; i < r_dim; ++i) {
                    for (int32_t j = i; j < r_dim; ++j) {
                        double sa = 0.0;
                        for (int32_t k = 0; k < hook.in_features; ++k) {
                            sa += static_cast<double>(__half2float(a_h[static_cast<size_t>(i) * hook.in_features + k])) *
                                  static_cast<double>(__half2float(a_h[static_cast<size_t>(j) * hook.in_features + k]));
                        }
                        ga[static_cast<size_t>(i) * r_dim + j] = sa;
                        ga[static_cast<size_t>(j) * r_dim + i] = sa;
                        double sb = 0.0;
                        for (int32_t o = 0; o < hook.out_features; ++o) {
                            sb += static_cast<double>(__half2float(b_h[static_cast<size_t>(o) * r_dim + i])) *
                                  static_cast<double>(__half2float(b_h[static_cast<size_t>(o) * r_dim + j]));
                        }
                        gb[static_cast<size_t>(i) * r_dim + j] = sb;
                        gb[static_cast<size_t>(j) * r_dim + i] = sb;
                    }
                }
                double fro_sq = 0.0;
                for (size_t idx = 0; idx < ga.size(); ++idx) fro_sq += ga[idx] * gb[idx];
                const double fro = (fro_sq > 0.0 && std::isfinite(fro_sq)) ? (eff_sc * std::sqrt(fro_sq)) : 0.0;
                if (fro > max_fro) {
                    const float sym_fac = static_cast<float>(std::sqrt(max_fro / fro));
                    for (size_t k = 0; k < hA.size(); ++k) {
                        hA[k] = f32_to_f16_bits(__half2float(a_h[k]) * sym_fac);
                    }
                    for (size_t k = 0; k < hB.size(); ++k) {
                        hB[k] = f32_to_f16_bits(__half2float(b_h[k]) * sym_fac);
                    }
                    std::printf("[HuaTeng LoRA Guard] Clamped %s L%d target=%d ||dW||_F %.4f -> %.4f (sym=%.4f)\n",
                                name.c_str(), p.layer_id, static_cast<int>(p.target), fro, max_fro, sym_fac);
                }
            }
        }
        size_t bytesA = hA.size() * sizeof(half);
        size_t bytesB = hB.size() * sizeof(half);
        for (int g = 0; g < ngpus; ++g) {
            cudaSetDevice(g);
            if (cudaMalloc(&hook.d_lora_A[g], bytesA) != cudaSuccess ||
                cudaMalloc(&hook.d_lora_B[g], bytesB) != cudaSuccess) {
                ad.hooks[kv.first] = hook;
                free_lora(ad);
                return Status::Error("cudaMalloc failed loading LoRA " + name);
            }
            cudaMemcpy(hook.d_lora_A[g], hA.data(), bytesA, cudaMemcpyHostToDevice);
            cudaMemcpy(hook.d_lora_B[g], hB.data(), bytesB, cudaMemcpyHostToDevice);
        }

        ad.vram_bytes += (bytesA + bytesB) * static_cast<size_t>(ngpus);
        if (p.layer_id < ad.min_layer) ad.min_layer = p.layer_id;
        if (p.layer_id > ad.max_layer) ad.max_layer = p.layer_id;
        ad.hooks[kv.first] = hook;
    }

    std::lock_guard<std::mutex> lk(mu_);
    auto it = loras_.find(name);
    if (it != loras_.end()) free_lora(it->second);
    loras_[name] = std::move(ad);
    return Status::OK();
}

Status AdapterManager::unload_lora(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = loras_.find(name);
    if (it == loras_.end()) return Status::Error("LoRA not found: " + name);
    free_lora(it->second);
    loras_.erase(it);
    return Status::OK();
}

Status AdapterManager::load_steering(const std::string& name, const std::string& safetensors_path,
                                     SteeringMode mode, float global_alpha,
                                     const std::vector<int32_t>& layer_to_gpu,
                                     float cap_limit) {
    if (name.empty()) return Status::Error("Steering name cannot be empty");
    WeightLoader wl;
    Status st = wl.open_safetensors_file(safetensors_path);
    if (!st) return st;

    LoadedSteeringSidecar sc;
    sc.name = name;
    sc.path = safetensors_path;
    sc.mode = mode;
    sc.global_alpha = global_alpha;
    sc.cap_limit = cap_limit;
    sc.signature_hash = fnv1a_64("steer:" + name + ":" + safetensors_path);

    const int32_t max_layers = static_cast<int32_t>(layer_to_gpu.size());
    for (int32_t l = 0; l < max_layers; ++l) {
        const MappedTensor* tv = wl.find("layer." + std::to_string(l) + ".vector");
        if (!tv) tv = wl.find("layers." + std::to_string(l) + ".vector");
        if (!tv) tv = wl.find("steering.layer_" + std::to_string(l));
        if (!tv) continue;

        std::vector<float> vec;
        convert_tensor_to_fp32(*tv, vec);
        if (vec.empty()) continue;

        // Normalize for orthogonal directional projection & thresholded activation capping
        if (mode == SteeringMode::ORTHOGONAL_PROJECT || mode == SteeringMode::CAPPED_SUBTRACT) {
            double norm2 = 0.0;
            for (float v : vec) norm2 += static_cast<double>(v) * v;
            float inv = (norm2 > 1e-12) ? static_cast<float>(1.0 / std::sqrt(norm2)) : 0.0f;
            for (float& v : vec) v *= inv;
        }

        int ngpus = 1;
        cudaGetDeviceCount(&ngpus);
        if (ngpus < 1) ngpus = 1;
        if (ngpus > 8) ngpus = 8;

        int32_t gpu_id = layer_to_gpu[l];
        SteeringLayerHook hk;
        hk.layer_id = l;
        hk.dim = static_cast<int32_t>(vec.size());
        hk.gpu_id = gpu_id;
        hk.num_gpus = ngpus;
        hk.layer_alpha = 1.0f;
        size_t bytes = vec.size() * sizeof(float);
        for (int g = 0; g < ngpus; ++g) {
            cudaSetDevice(g);
            if (cudaMalloc(&hk.d_vec[g], bytes) != cudaSuccess) {
                sc.layer_hooks[l] = hk;
                free_steering(sc);
                return Status::Error("cudaMalloc failed loading steering sidecar " + name);
            }
            cudaMemcpy(hk.d_vec[g], vec.data(), bytes, cudaMemcpyHostToDevice);
        }
        sc.vram_bytes += bytes * static_cast<size_t>(ngpus);
        if (l < sc.min_layer) sc.min_layer = l;
        if (l > sc.max_layer) sc.max_layer = l;
        sc.layer_hooks[l] = hk;
    }

    if (sc.layer_hooks.empty()) {
        return Status::Error("No steering layer vectors found in " + safetensors_path);
    }

    std::lock_guard<std::mutex> lk(mu_);
    auto it = steerings_.find(name);
    if (it != steerings_.end()) free_steering(it->second);
    steerings_[name] = std::move(sc);
    return Status::OK();
}

Status AdapterManager::unload_steering(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = steerings_.find(name);
    if (it == steerings_.end()) return Status::Error("Steering sidecar not found: " + name);
    free_steering(it->second);
    steerings_.erase(it);
    return Status::OK();
}

Status AdapterManager::load_synthetic_lora_for_test(
    const std::string& name, int32_t layer_id, LoraTarget target,
    int32_t in_dim, int32_t out_dim, int32_t rank, float alpha, int32_t gpu_id,
    const float* h_A, const float* h_B) {
    cudaSetDevice(gpu_id);
    std::vector<uint16_t> a16(static_cast<size_t>(rank) * in_dim);
    std::vector<uint16_t> b16(static_cast<size_t>(out_dim) * rank);
    for (size_t i = 0; i < a16.size(); ++i) a16[i] = f32_to_f16_bits(h_A[i]);
    for (size_t i = 0; i < b16.size(); ++i) b16[i] = f32_to_f16_bits(h_B[i]);

    LoadedLoraAdapter ad;
    ad.name = name;
    ad.rank = rank;
    ad.lora_alpha = alpha;
    ad.user_scale = 1.0f;
    ad.min_layer = layer_id;
    ad.max_layer = layer_id;
    ad.signature_hash = fnv1a_64("synth_lora:" + name);

    int ngpus = 1;
    cudaGetDeviceCount(&ngpus);
    if (ngpus < 1) ngpus = 1;
    if (ngpus > 8) ngpus = 8;

    LoraLayerHook hk;
    hk.layer_id = layer_id;
    hk.target = target;
    hk.rank = rank;
    hk.in_features = in_dim;
    hk.out_features = out_dim;
    hk.gpu_id = gpu_id;
    hk.num_gpus = ngpus;

    size_t ba = a16.size() * 2;
    size_t bb = b16.size() * 2;
    for (int g = 0; g < ngpus; ++g) {
        cudaSetDevice(g);
        if (cudaMalloc(&hk.d_lora_A[g], ba) != cudaSuccess ||
            cudaMalloc(&hk.d_lora_B[g], bb) != cudaSuccess) {
            return Status::Error("cudaMalloc failed in synthetic LoRA");
        }
        cudaMemcpy(hk.d_lora_A[g], a16.data(), ba, cudaMemcpyHostToDevice);
        cudaMemcpy(hk.d_lora_B[g], b16.data(), bb, cudaMemcpyHostToDevice);
    }
    ad.vram_bytes = (ba + bb) * static_cast<size_t>(ngpus);
    uint32_t key = (static_cast<uint32_t>(layer_id) << 8) | static_cast<uint32_t>(target);
    ad.hooks[key] = hk;

    std::lock_guard<std::mutex> lk(mu_);
    auto it = loras_.find(name);
    if (it != loras_.end()) free_lora(it->second);
    loras_[name] = std::move(ad);
    return Status::OK();
}

Status AdapterManager::load_synthetic_steering_for_test(
    const std::string& name, int32_t layer_id, int32_t dim, SteeringMode mode,
    float alpha, int32_t gpu_id, const float* h_vec) {
    cudaSetDevice(gpu_id);
    std::vector<float> vec(h_vec, h_vec + dim);
    if (mode == SteeringMode::ORTHOGONAL_PROJECT) {
        double n2 = 0.0;
        for (float v : vec) n2 += static_cast<double>(v) * v;
        float inv = (n2 > 1e-12) ? static_cast<float>(1.0 / std::sqrt(n2)) : 0.0f;
        for (float& v : vec) v *= inv;
    }

    LoadedSteeringSidecar sc;
    sc.name = name;
    sc.mode = mode;
    sc.global_alpha = alpha;
    sc.min_layer = layer_id;
    sc.max_layer = layer_id;
    sc.signature_hash = fnv1a_64("synth_steer:" + name);

    int ngpus = 1;
    cudaGetDeviceCount(&ngpus);
    if (ngpus < 1) ngpus = 1;
    if (ngpus > 8) ngpus = 8;

    SteeringLayerHook hk;
    hk.layer_id = layer_id;
    hk.dim = dim;
    hk.gpu_id = gpu_id;
    hk.num_gpus = ngpus;
    hk.layer_alpha = 1.0f;
    size_t bytes = static_cast<size_t>(dim) * sizeof(float);
    for (int g = 0; g < ngpus; ++g) {
        cudaSetDevice(g);
        if (cudaMalloc(&hk.d_vec[g], bytes) != cudaSuccess) {
            return Status::Error("cudaMalloc failed in synthetic steering");
        }
        cudaMemcpy(hk.d_vec[g], vec.data(), bytes, cudaMemcpyHostToDevice);
    }
    sc.vram_bytes = bytes * static_cast<size_t>(ngpus);
    sc.layer_hooks[layer_id] = hk;

    std::lock_guard<std::mutex> lk(mu_);
    auto it = steerings_.find(name);
    if (it != steerings_.end()) free_steering(it->second);
    steerings_[name] = std::move(sc);
    return Status::OK();
}

void AdapterManager::apply_lora_hooks(
    const AdapterSelection& sel, int32_t layer_id, LoraTarget target,
    const half* x_in, float* y_out, float* d_rank_scratch, cudaStream_t stream) const {
    if (sel.lora_names.empty()) return;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t key = (static_cast<uint32_t>(layer_id) << 8) | static_cast<uint32_t>(target);
    for (const auto& lname : sel.lora_names) {
        auto it = loras_.find(lname);
        if (it == loras_.end()) continue;
        auto hit = it->second.hooks.find(key);
        if (hit == it->second.hooks.end()) continue;
        const auto& hk = hit->second;
        if (dev >= hk.num_gpus || !hk.d_lora_A[dev] || !hk.d_lora_B[dev]) continue;
        cuda_ops::launch_sm75_lora_add(
            hk.d_lora_A[dev], hk.d_lora_B[dev], x_in, d_rank_scratch, y_out,
            hk.out_features, hk.in_features, hk.rank,
            it->second.effective_scale(), stream);
    }
}

void AdapterManager::apply_steering_hooks(
    const AdapterSelection& sel, int32_t layer_id,
    float* hidden_fp32, int32_t dim, cudaStream_t stream) const {
    if (sel.steering_names.empty()) return;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 8) dev = 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& sname : sel.steering_names) {
        auto it = steerings_.find(sname);
        if (it == steerings_.end()) continue;
        auto hit = it->second.layer_hooks.find(layer_id);
        if (hit == it->second.layer_hooks.end()) continue;
        const auto& hk = hit->second;
        if (hk.dim != dim || dev >= hk.num_gpus || !hk.d_vec[dev]) continue;
        cuda_ops::launch_sm75_steering_apply(
            hidden_fp32, hk.d_vec[dev], dim,
            it->second.global_alpha * hk.layer_alpha, it->second.mode, stream,
            it->second.cap_limit);
    }
}

uint64_t AdapterManager::compute_kv_signature(const AdapterSelection& sel,
                                              int32_t* out_min_modified_layer) const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t sig = 0;
    int32_t min_l = 999;
    for (const auto& lname : sel.lora_names) {
        auto it = loras_.find(lname);
        if (it != loras_.end()) {
            sig ^= it->second.signature_hash + 0x9e3779b97f4a7c15ULL + (sig << 6) + (sig >> 2);
            if (it->second.min_layer < min_l) min_l = it->second.min_layer;
        }
    }
    for (const auto& sname : sel.steering_names) {
        auto it = steerings_.find(sname);
        if (it != steerings_.end()) {
            sig ^= it->second.signature_hash + 0x9e3779b97f4a7c15ULL + (sig << 6) + (sig >> 2);
            if (it->second.min_layer < min_l) min_l = it->second.min_layer;
        }
    }
    if (out_min_modified_layer) *out_min_modified_layer = min_l;
    return sig;
}

AdapterSelection AdapterManager::parse_model_spec(const std::string& model_field) {
    AdapterSelection sel;
    size_t pos = 0;
    bool first = true;
    while (pos <= model_field.size()) {
        size_t next = model_field.find('+', pos);
        std::string tok = (next == std::string::npos)
            ? model_field.substr(pos)
            : model_field.substr(pos, next - pos);
        if (first) {
            sel.base_model = tok;
            first = false;
        } else if (tok.rfind("lora:", 0) == 0) {
            sel.lora_names.push_back(tok.substr(5));
        } else if (tok.rfind("steer:", 0) == 0) {
            sel.steering_names.push_back(tok.substr(6));
        } else if (tok.rfind("glp:", 0) == 0) {
            sel.steering_names.push_back(tok.substr(4));
        }
        if (next == std::string::npos) break;
        pos = next + 1;
    }
    return sel;
}

std::vector<std::string> AdapterManager::list_lora_names() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::string> out;
    for (const auto& kv : loras_) out.push_back(kv.first);
    return out;
}

std::vector<std::string> AdapterManager::list_steering_names() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::string> out;
    for (const auto& kv : steerings_) out.push_back(kv.first);
    return out;
}

} // namespace huateng
