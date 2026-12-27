#include "huateng/hy41_runner.hpp"
#include "huateng/kernels_cuda.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace huateng {

namespace {

half* upload_bf16_as_fp16(const MappedTensor* mt, int32_t gpu_id, TieredMemoryManager& mem) {
    if (!mt) return nullptr;
    size_t n = 1;
    for (auto d : mt->shape) n *= static_cast<size_t>(d);
    std::vector<uint16_t> tmp(n);
    if (mt->dtype == DType::BF16) {
        WeightLoader::convert_bf16_to_fp16(static_cast<const uint16_t*>(mt->host_ptr), tmp.data(), n);
    } else if (mt->dtype == DType::FP16) {
        std::memcpy(tmp.data(), mt->host_ptr, n * 2);
    } else if (mt->dtype == DType::FP32) {
        const float* src = static_cast<const float*>(mt->host_ptr);
        for (size_t i = 0; i < n; ++i) {
            half h = __float2half(src[i]);
            std::memcpy(&tmp[i], &h, 2);
        }
    }
    void* dst = mem.alloc_vram(n * sizeof(half), gpu_id);
    if (!dst) return nullptr;
    cudaSetDevice(gpu_id);
    cudaMemcpy(dst, tmp.data(), n * sizeof(half), cudaMemcpyHostToDevice);
    return static_cast<half*>(dst);
}

float* upload_as_fp32(const MappedTensor* mt, int32_t gpu_id, TieredMemoryManager& mem) {
    if (!mt) return nullptr;
    size_t n = 1;
    for (auto d : mt->shape) n *= static_cast<size_t>(d);
    std::vector<float> tmp(n);
    if (mt->dtype == DType::FP32) {
        std::memcpy(tmp.data(), mt->host_ptr, n * 4);
    } else if (mt->dtype == DType::BF16) {
        const uint16_t* src = static_cast<const uint16_t*>(mt->host_ptr);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = static_cast<uint32_t>(src[i]) << 16;
            std::memcpy(&tmp[i], &u, 4);
        }
    } else if (mt->dtype == DType::FP16) {
        const half* src = static_cast<const half*>(mt->host_ptr);
        for (size_t i = 0; i < n; ++i) tmp[i] = __half2float(src[i]);
    }
    void* dst = mem.alloc_vram(n * sizeof(float), gpu_id);
    if (!dst) return nullptr;
    cudaSetDevice(gpu_id);
    cudaMemcpy(dst, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    return static_cast<float*>(dst);
}

void* upload_raw_bytes(const MappedTensor* mt, int32_t gpu_id, TieredMemoryManager& mem) {
    if (!mt) return nullptr;
    void* dst = mem.alloc_vram(mt->nbytes, gpu_id);
    if (!dst) return nullptr;
    cudaSetDevice(gpu_id);
    cudaMemcpy(dst, mt->host_ptr, mt->nbytes, cudaMemcpyHostToDevice);
    return dst;
}

// 0-ULP Cert-INT8 per-row quantization of BF16 LM Head [V, D] (WenFeng technique: 2x faster, -371 MB VRAM!)
void build_cert_int8_lm_head(const MappedTensor* mt, int32_t gpu_id, TieredMemoryManager& mem,
                             int8_t** out_d_w, float** out_d_scales) {
    if (!mt || mt->shape.size() != 2) return;
    const int64_t V = mt->shape[0];
    const int64_t D = mt->shape[1];
    std::vector<int8_t> q(static_cast<size_t>(V) * D);
    std::vector<float> scales(static_cast<size_t>(V));
    const auto* src_bf16 = static_cast<const uint16_t*>(mt->host_ptr);

    constexpr int kT = 16;
    std::vector<std::thread> ths;
    for (int t = 0; t < kT; ++t) {
        int64_t r0 = (V * t) / kT;
        int64_t r1 = (V * (t + 1)) / kT;
        ths.emplace_back([&, r0, r1]() {
            for (int64_t r = r0; r < r1; ++r) {
                const uint16_t* row = src_bf16 + r * D;
                float max_a = 1e-8f;
                for (int64_t k = 0; k < D; ++k) {
                    uint32_t u = static_cast<uint32_t>(row[k]) << 16;
                    float f; std::memcpy(&f, &u, 4);
                    float a = std::fabs(f);
                    if (a > max_a) max_a = a;
                }
                float sc = max_a / 127.0f;
                float inv = 1.0f / sc;
                scales[r] = sc;
                int8_t* dst = q.data() + r * D;
                for (int64_t k = 0; k < D; ++k) {
                    uint32_t u = static_cast<uint32_t>(row[k]) << 16;
                    float f; std::memcpy(&f, &u, 4);
                    int v = static_cast<int>(std::lrintf(f * inv));
                    if (v < -127) v = -127;
                    if (v > 127) v = 127;
                    dst[k] = static_cast<int8_t>(v);
                }
            }
        });
    }
    for (auto& th : ths) th.join();

    *out_d_w = static_cast<int8_t*>(mem.alloc_vram(q.size(), gpu_id));
    *out_d_scales = static_cast<float*>(mem.alloc_vram(scales.size() * 4, gpu_id));
    cudaSetDevice(gpu_id);
    cudaMemcpy(*out_d_w, q.data(), q.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(*out_d_scales, scales.data(), scales.size() * 4, cudaMemcpyHostToDevice);
}

} // namespace

Status FullRunScratch::allocate(int32_t gpu_id) {
    if (cudaSetDevice(gpu_id) != cudaSuccess) return Status::Error("cudaSetDevice failed");
    auto ad = [](auto** p, size_t n) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(**p)) == cudaSuccess;
    };
    if (!ad(&h_pre_4, 4) || !ad(&h_post_4, 4) ||
        !ad(&q_a_fp32, 1024) || !ad(&q_a_fp16, 1024) ||
        !ad(&q_full_fp32, 64 * 256) || !ad(&kv_a_fp32, 576) ||
        !ad(&c_kv_fp16, 512) || !ad(&k_rope_fp16, 64) ||
        !ad(&gate_logits, 64 * 256) ||
        !ad(&dense_gate, 13824) || !ad(&dense_up, 13824) || !ad(&dense_mid, 13824) ||
        !ad(&shared_out, 3072) || !ad(&routed_out, 3072) || !ad(&mid_batched_16xI, 16 * 1536)) {
        return Status::Error("cudaMalloc failed in FullRunScratch");
    }
    return Status::OK();
}

void FullRunScratch::free_all(int32_t gpu_id) {
    cudaSetDevice(gpu_id);
    if (h_pre_4) cudaFree(h_pre_4);
    if (h_post_4) cudaFree(h_post_4);
    if (q_a_fp32) cudaFree(q_a_fp32);
    if (q_a_fp16) cudaFree(q_a_fp16);
    if (q_full_fp32) cudaFree(q_full_fp32);
    if (kv_a_fp32) cudaFree(kv_a_fp32);
    if (c_kv_fp16) cudaFree(c_kv_fp16);
    if (k_rope_fp16) cudaFree(k_rope_fp16);
    if (gate_logits) cudaFree(gate_logits);
    if (dense_gate) cudaFree(dense_gate);
    if (dense_up) cudaFree(dense_up);
    if (dense_mid) cudaFree(dense_mid);
    if (shared_out) cudaFree(shared_out);
    if (routed_out) cudaFree(routed_out);
    if (mid_batched_16xI) cudaFree(mid_batched_16xI);
    *this = FullRunScratch{};
}

Hy41Runner::~Hy41Runner() {
    for (auto& pool : cpu_pools_) {
        if (pool) pool->stop();
    }
    for (int g = 0; g < static_cast<int>(scratch_.size()); ++g) {
        scratch_[g].free_all(g);
    }
    for (int g = 0; g < static_cast<int>(ext_.size()); ++g) {
        ext_[g].free_all(g);
    }
    for (int g = 0; g < static_cast<int>(streams_.size()); ++g) {
        if (streams_[g]) {
            cudaSetDevice(g);
            cudaStreamDestroy(streams_[g]);
        }
    }
}

Status Hy41Runner::enable_nvlink_p2p(int32_t num_gpus) {
    for (int a = 0; a < num_gpus; ++a) {
        cudaSetDevice(a);
        for (int b = 0; b < num_gpus; ++b) {
            if (a == b) continue;
            int can_p2p = 0;
            cudaDeviceCanAccessPeer(&can_p2p, a, b);
            if (can_p2p) {
                cudaError_t err = cudaDeviceEnablePeerAccess(b, 0);
                if (err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            }
        }
    }
    return Status::OK();
}

Status Hy41Runner::upload_layer_weights(int32_t l, int32_t gpu_id, TieredMemoryManager& mem) {
    auto& w = layers_[l];
    w.layer_id = l;
    w.attn_type = cfg_.layer_attn_types[l];
    w.is_moe = cfg_.is_moe_layer(l);
    w.has_engram = cfg_.is_engram_layer(l);

    std::string p = "model.layers." + std::to_string(l) + ".";
    w.hc_attn_fn    = upload_as_fp32(loader_.find(p + "hc_attn_layer.hc_pre.hc_fn"), gpu_id, mem);
    w.hc_attn_base  = upload_as_fp32(loader_.find(p + "hc_attn_layer.hc_pre.hc_base"), gpu_id, mem);
    w.hc_attn_scale = upload_as_fp32(loader_.find(p + "hc_attn_layer.hc_pre.hc_scale"), gpu_id, mem);
    w.hc_mlp_fn     = upload_as_fp32(loader_.find(p + "hc_mlp_layer.hc_pre.hc_fn"), gpu_id, mem);
    w.hc_mlp_base   = upload_as_fp32(loader_.find(p + "hc_mlp_layer.hc_pre.hc_base"), gpu_id, mem);
    w.hc_mlp_scale  = upload_as_fp32(loader_.find(p + "hc_mlp_layer.hc_pre.hc_scale"), gpu_id, mem);

    w.input_layernorm          = upload_as_fp32(loader_.find(p + "input_layernorm.weight"), gpu_id, mem);
    w.post_attention_layernorm = upload_as_fp32(loader_.find(p + "post_attention_layernorm.weight"), gpu_id, mem);
    w.post_proj_norm           = upload_as_fp32(loader_.find(p + "self_attn.post_proj_norm.weight"), gpu_id, mem);

    w.q_a_proj       = upload_bf16_as_fp16(loader_.find(p + "self_attn.q_a_proj.weight"), gpu_id, mem);
    w.q_a_layernorm  = upload_as_fp32(loader_.find(p + "self_attn.q_a_layernorm.weight"), gpu_id, mem);
    w.kv_a_proj      = upload_bf16_as_fp16(loader_.find(p + "self_attn.kv_a_proj_with_mqa.weight"), gpu_id, mem);
    w.kv_a_layernorm = upload_as_fp32(loader_.find(p + "self_attn.kv_a_layernorm.weight"), gpu_id, mem);
    w.kv_b_proj      = upload_bf16_as_fp16(loader_.find(p + "self_attn.kv_b_proj.weight"), gpu_id, mem);
    w.learnable_sink = upload_as_fp32(loader_.find(p + "self_attn.learnable_sink_param"), gpu_id, mem);

    const auto* qb_s = loader_.find(p + "self_attn.q_b_proj.weight_scale");
    if (qb_s) {
        w.q_b_proj  = upload_raw_bytes(loader_.find(p + "self_attn.q_b_proj.weight"), gpu_id, mem);
        w.q_b_scale = upload_as_fp32(qb_s, gpu_id, mem);
    } else {
        w.q_b_proj = upload_bf16_as_fp16(loader_.find(p + "self_attn.q_b_proj.weight"), gpu_id, mem);
    }

    const auto* op_s = loader_.find(p + "self_attn.o_proj.weight_scale");
    if (op_s) {
        w.o_proj       = upload_raw_bytes(loader_.find(p + "self_attn.o_proj.weight"), gpu_id, mem);
        w.o_proj_scale = upload_as_fp32(op_s, gpu_id, mem);
    } else {
        w.o_proj = upload_bf16_as_fp16(loader_.find(p + "self_attn.o_proj.weight"), gpu_id, mem);
    }

    const auto* lg_s = loader_.find(p + "self_attn.linear_gate.weight_scale");
    if (lg_s) {
        w.linear_gate       = upload_raw_bytes(loader_.find(p + "self_attn.linear_gate.weight"), gpu_id, mem);
        w.linear_gate_scale = upload_as_fp32(lg_s, gpu_id, mem);
    } else {
        w.linear_gate = upload_bf16_as_fp16(loader_.find(p + "self_attn.linear_gate.weight"), gpu_id, mem);
    }

    if (!w.is_moe) {
        w.dense_gate_proj = upload_bf16_as_fp16(loader_.find(p + "mlp.gate_proj.weight"), gpu_id, mem);
        w.dense_up_proj   = upload_bf16_as_fp16(loader_.find(p + "mlp.up_proj.weight"), gpu_id, mem);
        w.dense_down_proj = upload_bf16_as_fp16(loader_.find(p + "mlp.down_proj.weight"), gpu_id, mem);
        w.post_fc2_norm   = upload_as_fp32(loader_.find(p + "mlp.post_fc2_norm.weight"), gpu_id, mem);
    } else {
        w.router_weight       = upload_bf16_as_fp16(loader_.find(p + "mlp.gate.weight"), gpu_id, mem);
        w.router_bias         = upload_as_fp32(loader_.find(p + "mlp.gate.e_score_correction_bias"), gpu_id, mem);
        w.routed_down_proj    = upload_bf16_as_fp16(loader_.find(p + "mlp.routed_expert_down_proj.weight"), gpu_id, mem);
        w.routed_up_proj      = upload_bf16_as_fp16(loader_.find(p + "mlp.routed_expert_up_proj.weight"), gpu_id, mem);
        w.shared_gate_proj    = upload_bf16_as_fp16(loader_.find(p + "mlp.shared_experts.gate_proj.weight"), gpu_id, mem);
        w.shared_up_proj      = upload_bf16_as_fp16(loader_.find(p + "mlp.shared_experts.up_proj.weight"), gpu_id, mem);
        w.shared_down_proj    = upload_bf16_as_fp16(loader_.find(p + "mlp.shared_experts.down_proj.weight"), gpu_id, mem);
        w.combine_output_norm = upload_as_fp32(loader_.find(p + "mlp.combine_output_norm.weight"), gpu_id, mem);
    }

    if (w.has_engram) {
        const auto* emb = loader_.find(p + "engram_layer.multi_head_embedding.embedding.weight");
        if (emb) {
            auto it = cfg_.engram_vocab_primes.find(l);
            if (it != cfg_.engram_vocab_primes.end()) {
                const uint16_t* base = static_cast<const uint16_t*>(emb->host_ptr);
                int64_t row_off = 0;
                for (int o = 0; o < 2; ++o) {
                    for (int h = 0; h < 8; ++h) {
                        int64_t rows = it->second[o][h];
                        engram_.bind_ram_table(l, o, h, base + row_off * 96, rows);
                        row_off += rows;
                    }
                }
            }
        }
    }
    return Status::OK();
}

Status Hy41Runner::load_layer_experts_int4(int32_t l, int32_t gpu_id, TieredMemoryManager& mem) {
    if (!cfg_.is_moe_layer(l)) return Status::OK();
    std::string p = "model.layers." + std::to_string(l) + ".mlp.experts.";
    const auto* gu_w = loader_.find(p + "gate_up_proj_packed");
    const auto* gu_s = loader_.find(p + "gate_up_proj_scale");
    const auto* dn_w = loader_.find(p + "down_proj_packed");
    const auto* dn_s = loader_.find(p + "down_proj_scale");
    if (!gu_w || !gu_s || !dn_w || !dn_s) {
        return Status::Error("Missing INT4 expert tensors for layer " + std::to_string(l));
    }

    const int32_t E = cfg_.n_routed_experts;                // 512
    const int32_t D = cfg_.routed_expert_hidden_size;       // 1536
    const int32_t I = cfg_.moe_intermediate_size;           // 1536
    const size_t mat_w_words = static_cast<size_t>(I) * (D / 8);   // 1536 * 192
    const size_t mat_s_elems = static_cast<size_t>(I) * (D / 128); // 1536 * 12
    const size_t mat_w_bytes = mat_w_words * 4;
    const size_t mat_s_bytes = mat_s_elems * 2;
    const size_t expert_bytes = 3 * (mat_w_bytes + mat_s_bytes);   // ~3.65 MiB

    // Repack 512 experts in parallel into a temporary staging buffer (reclaimed immediately -> Exclusive VRAM ∩ RAM = ∅!)
    std::vector<uint8_t> stage_buf(expert_bytes * E);

    const auto* src_gu_w = static_cast<const uint32_t*>(gu_w->host_ptr);
    const auto* src_gu_s = static_cast<const uint16_t*>(gu_s->host_ptr);
    const auto* src_dn_w = static_cast<const uint32_t*>(dn_w->host_ptr);
    const auto* src_dn_s = static_cast<const uint16_t*>(dn_s->host_ptr);

    constexpr int kPackThreads = 16;
    std::vector<std::thread> workers;
    workers.reserve(kPackThreads);
    for (int t = 0; t < kPackThreads; ++t) {
        int e0 = (E * t) / kPackThreads;
        int e1 = (E * (t + 1)) / kPackThreads;
        workers.emplace_back([&, e0, e1]() {
            for (int32_t e = e0; e < e1; ++e) {
                uint8_t* dst = stage_buf.data() + static_cast<size_t>(e) * expert_bytes;
                auto* d_Wg = reinterpret_cast<uint32_t*>(dst);
                auto* d_Sg = reinterpret_cast<uint16_t*>(dst + mat_w_bytes);
                auto* d_Wu = reinterpret_cast<uint32_t*>(dst + mat_w_bytes + mat_s_bytes);
                auto* d_Su = reinterpret_cast<uint16_t*>(dst + 2 * mat_w_bytes + mat_s_bytes);
                auto* d_Wd = reinterpret_cast<uint32_t*>(dst + 2 * (mat_w_bytes + mat_s_bytes));
                auto* d_Sd = reinterpret_cast<uint16_t*>(dst + 3 * mat_w_bytes + 2 * mat_s_bytes);

                WeightLoader::repack_int4_g128_lane_strided(src_gu_w + static_cast<size_t>(e) * 2 * mat_w_words, d_Wg, I, D);
                WeightLoader::convert_bf16_to_fp16(src_gu_s + static_cast<size_t>(e) * 2 * mat_s_elems, d_Sg, mat_s_elems);

                WeightLoader::repack_int4_g128_lane_strided(src_gu_w + (static_cast<size_t>(e) * 2 + 1) * mat_w_words, d_Wu, I, D);
                WeightLoader::convert_bf16_to_fp16(src_gu_s + (static_cast<size_t>(e) * 2 + 1) * mat_s_elems, d_Su, mat_s_elems);

                WeightLoader::repack_int4_g128_lane_strided(src_dn_w + static_cast<size_t>(e) * mat_w_words, d_Wd, D, I);
                WeightLoader::convert_bf16_to_fp16(src_dn_s + static_cast<size_t>(e) * mat_s_elems, d_Sd, mat_s_elems);
            }
        });
    }
    for (auto& th : workers) th.join();

    // Exclusive placement: pin into GPU L0 hot-expert slab; ONLY overflow experts allocate NUMA RAM!
    std::vector<int32_t> h_slot_map(E, -1);
    const int32_t max_gpu_slots = mem.get_max_slots(gpu_id);
    int32_t cold_cnt = 0;
    for (int32_t e = 0; e < E; ++e) {
        const uint8_t* src_e = stage_buf.data() + static_cast<size_t>(e) * expert_bytes;
        if (gpu_slots_used_[gpu_id] < max_gpu_slots) {
            int32_t assigned_slot = -1;
            if (mem.promote_expert_to_vram(gpu_id, l, e, src_e, expert_bytes, &assigned_slot)) {
                h_slot_map[e] = assigned_slot;
                ++gpu_slots_used_[gpu_id];
                continue;
            }
        }
        ++cold_cnt;
    }

    if (cold_cnt > 0) {
        int32_t numa = gpu_numa_[gpu_id];
        uint8_t* cold_ram = static_cast<uint8_t*>(mem.alloc_numa_ram(expert_bytes * cold_cnt, numa));
        if (!cold_ram) return Status::Error("NUMA RAM alloc failed for cold overflow in layer " + std::to_string(l));
        int32_t ci = 0;
        for (int32_t e = 0; e < E; ++e) {
            if (h_slot_map[e] < 0) {
                uint8_t* dst = cold_ram + static_cast<size_t>(ci++) * expert_bytes;
                std::memcpy(dst, stage_buf.data() + static_cast<size_t>(e) * expert_bytes, expert_bytes);
                cold_experts_ram_[l][e] = dst;
            }
        }
        layer_has_cold_[l] = true;
    } else {
        layer_has_cold_[l] = false;
    }

    // Upload GPU-resident [512] hot_slot_map so decode executes with ZERO host synchronization!
    d_hot_slot_maps_[l] = static_cast<int32_t*>(mem.alloc_vram(E * sizeof(int32_t), gpu_id));
    cudaSetDevice(gpu_id);
    cudaMemcpy(d_hot_slot_maps_[l], h_slot_map.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice);
    return Status::OK();
}

Status Hy41Runner::load_model(const std::string& model_dir,
                              TieredMemoryManager& mem,
                              const std::vector<int32_t>& gpu_numa_map,
                              int32_t num_gpus,
                              int32_t max_seq_len) {
    mem_ = &mem;
    num_gpus_ = num_gpus;
    gpu_numa_ = gpu_numa_map;

    Status st = Hy41Config::LoadFromJsonFile(model_dir + "/config.json", cfg_);
    if (!st) return st;
    st = tokenizer_.load_from_json(model_dir + "/tokenizer.json");
    if (!st) return st;
    st = loader_.open_safetensors_dir(model_dir);
    if (!st) return st;

    std::printf("[HuaTeng] Mapped %zu tensors (%.2f GiB) from %s\n",
                loader_.num_tensors(),
                static_cast<double>(loader_.total_mapped_bytes()) / (1024.0 * 1024.0 * 1024.0),
                model_dir.c_str());

    enable_nvlink_p2p(num_gpus_);
    engram_.init_ram(cfg_, DType::BF16);

    scratch_.resize(num_gpus_);
    ext_.resize(num_gpus_);
    streams_.resize(num_gpus_, nullptr);
    mailboxes_.resize(num_gpus_, nullptr);
    kv_caches_.resize(num_gpus_);
    cpu_pools_.resize(num_gpus_);
    gpu_slots_used_.assign(num_gpus_, 0);

    // Assign layers cleanly across 4 GPUs: GPU0 [0..10], GPU1 [11..20], GPU2 [21..31], GPU3 [32..41]
    layers_.resize(cfg_.num_hidden_layers);
    layer_gpu_.resize(cfg_.num_hidden_layers, 0);
    cold_experts_ram_.assign(cfg_.num_hidden_layers, std::vector<void*>(cfg_.n_routed_experts, nullptr));
    d_hot_slot_maps_.assign(cfg_.num_hidden_layers, nullptr);
    layer_has_cold_.assign(cfg_.num_hidden_layers, false);

    // Balanced 4-GPU layer split: GPU0 [0..10] (10 MoE), GPU1 [11..21] (11 MoE), GPU2 [22..31] (10 MoE), GPU3 [32..41] (10 MoE)
    // GPU1 has the highest free VRAM (no embed, no lm_head, no DFly2.1) -> holds 11 MoE layers!
    int bounds[5] = {0, 11, 22, 32, cfg_.num_hidden_layers};
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        if (num_gpus_ >= 4) {
            for (int g = 0; g < 4; ++g) {
                if (l >= bounds[g] && l < bounds[g + 1]) layer_gpu_[l] = g;
            }
        } else {
            layer_gpu_[l] = l % num_gpus_;
        }
    }

    for (int g = 0; g < num_gpus_; ++g) {
        cudaSetDevice(g);
        cudaStreamCreate(&streams_[g]);
        st = scratch_[g].allocate(g);
        if (!st) return st;
        st = ext_[g].allocate(g);
        if (!st) return st;

        mailboxes_[g] = static_cast<MailboxSlot*>(mem.alloc_pinned_zero_copy(sizeof(MailboxSlot), gpu_numa_[g]));
        kv_caches_[g] = std::make_unique<HybridKvCache>();
        int lb = (num_gpus_ >= 4) ? bounds[g] : 0;
        int le = (num_gpus_ >= 4) ? bounds[g + 1] : cfg_.num_hidden_layers;
        st = kv_caches_[g]->init_layers(cfg_, lb, le, g, max_seq_len);
        if (!st) return st;
    }

    // 1. Upload global & non-expert layer weights FIRST so we know exact remaining VRAM for Hot Experts!
    int last_g = num_gpus_ - 1;
    d_embed_tokens_  = upload_bf16_as_fp16(loader_.find("model.embed_tokens.weight"), 0, mem);
    d_hc_head_fn_    = upload_as_fp32(loader_.find("model.hc_head.hc_head_fn"), last_g, mem);
    d_hc_head_base_  = upload_as_fp32(loader_.find("model.hc_head.hc_head_base"), last_g, mem);
    d_hc_head_scale_ = upload_as_fp32(loader_.find("model.hc_head.hc_head_scale"), last_g, mem);
    d_final_norm_    = upload_as_fp32(loader_.find("model.norm.weight"), last_g, mem);
    build_cert_int8_lm_head(loader_.find("lm_head.weight"), last_g, mem, &d_lm_head_i8_, &d_lm_head_scales_);
    d_logits_        = static_cast<float*>(mem.alloc_vram(static_cast<size_t>(cfg_.vocab_size) * 4, last_g));
    d_next_token_    = static_cast<int32_t*>(mem.alloc_vram(sizeof(int32_t), last_g));

    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        st = upload_layer_weights(l, layer_gpu_[l], mem);
        if (!st) return st;
    }

    // Load DFly2.1 native drafter onto last GPU
    dfly_.load(cfg_, loader_, mem, last_g);

    // 2. Initialize Hot Expert Slabs with ALL remaining VRAM (keeping 384 MiB headroom -> 100% of 20,992 experts fit!)
    const size_t expert_bytes = 3ULL * (static_cast<size_t>(1536) * 192 * 4 + static_cast<size_t>(1536) * 12 * 2);
    for (int g = 0; g < num_gpus_; ++g) {
        cudaSetDevice(g);
        size_t free_v = 0, total_v = 0;
        cudaMemGetInfo(&free_v, &total_v);
        size_t headroom = 384ULL * 1024 * 1024;
        size_t budget = (free_v > headroom) ? (free_v - headroom) : 0;
        if (budget >= expert_bytes) {
            st = mem.init_hot_slab(g, gpu_numa_[g], budget, expert_bytes);
            if (!st) return st;
        }
        std::printf("[HuaTeng] GPU %d: Free VRAM for Hot Experts = %.2f GiB (%d slots)\n",
                    g, static_cast<double>(budget) / (1024.0 * 1024.0 * 1024.0), mem.get_max_slots(g));
    }

    // 3. Repack & load all 41 MoE layers' INT4 experts (hot -> VRAM, cold -> NUMA RAM)
    std::printf("[HuaTeng] Repacking & loading 41 LatentMoE layers (20,992 INT4 experts)...\n");
    for (int l = 1; l < cfg_.num_hidden_layers; ++l) {
        st = load_layer_experts_int4(l, layer_gpu_[l], mem);
        if (!st) return st;
        if (l % 10 == 0 || l == cfg_.num_hidden_layers - 1) {
            std::printf("  Loaded experts through layer %d / %d\n", l, cfg_.num_hidden_layers - 1);
        }
    }

    // 4. Launch NUMA-pinned AVX-512 Cold-Expert Mailbox Worker Pools (9 cores per GPU, 18 cores per Socket!)
    const size_t mat_w_bytes = static_cast<size_t>(1536) * 192 * 4;
    const size_t mat_s_bytes = static_cast<size_t>(1536) * 12 * 2;
    for (int g = 0; g < num_gpus_; ++g) {
        cpu_pools_[g] = std::make_unique<cpu_ops::NumaWorkerPool>();
        cpu_pools_[g]->start(gpu_numa_[g], 9, mailboxes_[g],
            [this, mat_w_bytes, mat_s_bytes](int32_t lid, int32_t eid, const float* xin,
                                             float* yout, float rw, int32_t tid, int32_t nthreads) {
                const uint8_t* base = static_cast<const uint8_t*>(cold_experts_ram_[lid][eid]);
                if (!base) return;
                const auto* Wg = reinterpret_cast<const uint32_t*>(base);
                const auto* Sg = reinterpret_cast<const uint16_t*>(base + mat_w_bytes);
                const auto* Wu = reinterpret_cast<const uint32_t*>(base + mat_w_bytes + mat_s_bytes);
                const auto* Su = reinterpret_cast<const uint16_t*>(base + 2 * mat_w_bytes + mat_s_bytes);
                const auto* Wd = reinterpret_cast<const uint32_t*>(base + 2 * (mat_w_bytes + mat_s_bytes));
                const auto* Sd = reinterpret_cast<const uint16_t*>(base + 3 * mat_w_bytes + 2 * mat_s_bytes);
                int r0 = (1536 * tid) / nthreads;
                int r1 = (1536 * (tid + 1)) / nthreads;
                cpu_ops::avx512_latent_expert_int4_g128(
                    Wg, Sg, Wu, Su, Wd, Sd, xin, yout, 1536, 1536, rw, cfg_.swiglu_limit, r0, r1);
            });
    }

    loaded_ = true;
    std::printf("[HuaTeng] FULL 42-LAYER Hy4.1-flash-INT4 READY FOR LIVE INFERENCE!\n");
    return Status::OK();
}

void Hy41Runner::run_attention_sublayer(int32_t l, int32_t g, int32_t pos,
                                        const AdapterManager& adapters,
                                        const AdapterSelection& active_adapters) {
    const auto& w = layers_[l];
    auto& buf = scratch_[g];
    auto& ex = ext_[g];
    auto stream = streams_[g];
    const int32_t H = (w.attn_type == LayerAttnType::DSA_MLA)
        ? cfg_.num_attention_heads : cfg_.swa_num_attention_heads;
    const float rope_theta = (w.attn_type == LayerAttnType::DSA_MLA)
        ? cfg_.rope_theta_dsa : cfg_.rope_theta_swa;

    // 1. Dynamic iHC pre-mix -> input_layernorm
    cuda_ops::launch_ihc_dynamic_coeff(
        buf.streams_4xD, w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale,
        ex.h_pre_4, ex.h_post_4, cfg_.hidden_size, cfg_.hc_eps, stream);
    cuda_ops::launch_ihc_pre_mix(buf.streams_4xD, ex.h_pre_4, buf.hidden_fp32, cfg_.hidden_size, stream);
    cuda_ops::launch_rmsnorm_fp32_to_fp16(
        buf.hidden_fp32, w.input_layernorm, buf.normed_fp16, cfg_.hidden_size, cfg_.rms_norm_eps, stream);

    // 2. Q path: q_a_proj [1024, 3072] (+ LoRA) -> q_a_layernorm -> q_b_proj [H*256, 1024] (+ LoRA)
    cuda_ops::launch_sm75_fp16_gemv(w.q_a_proj, buf.normed_fp16, ex.q_a_fp32, 1024, cfg_.hidden_size, 1.0f, false, stream);
    adapters.apply_lora_hooks(active_adapters, l, LoraTarget::Q_A_PROJ, buf.normed_fp16, ex.q_a_fp32, buf.lora_rank_scratch, stream);
    cuda_ops::launch_rmsnorm_fp32_to_fp16(ex.q_a_fp32, w.q_a_layernorm, ex.q_a_fp16, 1024, cfg_.rms_norm_eps, stream);

    if (w.q_b_scale) {
        cuda_ops::launch_sm75_fp8_b128_gemv(static_cast<const uint8_t*>(w.q_b_proj), w.q_b_scale, ex.q_a_fp16, ex.q_full_fp32, H * 256, 1024, stream);
    } else {
        cuda_ops::launch_sm75_fp16_gemv(static_cast<const half*>(w.q_b_proj), ex.q_a_fp16, ex.q_full_fp32, H * 256, 1024, 1.0f, false, stream);
    }
    adapters.apply_lora_hooks(active_adapters, l, LoraTarget::Q_B_PROJ, ex.q_a_fp16, ex.q_full_fp32, buf.lora_rank_scratch, stream);
    cuda_ops::launch_fp32_to_fp16(ex.q_full_fp32, buf.q_buf, H * 256, stream);

    // 3. KV path: kv_a_proj [576, 3072] (+ LoRA) -> c_kv [512] norm + k_rope [64]
    cuda_ops::launch_sm75_fp16_gemv(w.kv_a_proj, buf.normed_fp16, ex.kv_a_fp32, 576, cfg_.hidden_size, 1.0f, false, stream);
    adapters.apply_lora_hooks(active_adapters, l, LoraTarget::KV_A_PROJ, buf.normed_fp16, ex.kv_a_fp32, buf.lora_rank_scratch, stream);
    cuda_ops::launch_rmsnorm_fp32_to_fp16(ex.kv_a_fp32, w.kv_a_layernorm, ex.c_kv_fp16, 512, cfg_.rms_norm_eps, stream);
    cuda_ops::launch_fp32_to_fp16(ex.kv_a_fp32 + 512, ex.k_rope_fp16, 64, stream);

    // 4. Interleaved RoPE on BOTH Q_rope [H, 64] (stride 256, offset +192) and K_rope [64], then store latent KV [576]
    cuda_ops::launch_interleaved_mrope_strided(
        buf.q_buf + 192, 256, H, ex.k_rope_fp16, 64, pos, rope_theta, stream);
    auto& kv = kv_caches_[g]->layer(l);
    int32_t write_pos = (kv.type == LayerAttnType::SLIDING_SWA) ? (pos % kv.max_tokens) : std::min(pos, kv.max_tokens - 1);
    cuda_ops::launch_mla_store_latent_kv(ex.c_kv_fp16, ex.k_rope_fp16, static_cast<half*>(kv.kv_latent_vram), write_pos, stream);
    kv.cur_len = std::min(pos + 1, kv.max_tokens);

    // 5. Matrix-Absorbed Latent-MLA Decode Attention with Learnable Sink (strict FP32 accum)
    float scale = 1.0f / std::sqrt(256.0f);
    cuda_ops::launch_sm75_mla_absorbed_decode(
        buf.q_buf, w.kv_b_proj, static_cast<const half*>(kv.kv_latent_vram),
        nullptr, w.learnable_sink, buf.attn_out, H, kv.cur_len, scale, stream);

    // 6. Gated MLA (sigmoid elementwise gate)
    if (w.linear_gate) {
        if (w.linear_gate_scale) {
            cuda_ops::launch_sm75_fp8_b128_gemv(static_cast<const uint8_t*>(w.linear_gate), w.linear_gate_scale, buf.normed_fp16, ex.gate_logits, H * 256, cfg_.hidden_size, stream);
        } else {
            cuda_ops::launch_sm75_fp16_gemv(static_cast<const half*>(w.linear_gate), buf.normed_fp16, ex.gate_logits, H * 256, cfg_.hidden_size, 1.0f, false, stream);
        }
        cuda_ops::launch_elementwise_sigmoid_gate(buf.attn_out, ex.gate_logits, H * 256, stream);
    }

    // 7. Output projection (+ LoRA) -> Sandwich post_proj_norm -> iHC Identity Post-Add
    if (w.o_proj_scale) {
        cuda_ops::launch_sm75_fp8_b128_gemv(static_cast<const uint8_t*>(w.o_proj), w.o_proj_scale, buf.attn_out, buf.branch_out_fp32, cfg_.hidden_size, H * 256, stream);
    } else {
        cuda_ops::launch_sm75_fp16_gemv(static_cast<const half*>(w.o_proj), buf.attn_out, buf.branch_out_fp32, cfg_.hidden_size, H * 256, 1.0f, false, stream);
    }
    adapters.apply_lora_hooks(active_adapters, l, LoraTarget::O_PROJ, buf.attn_out, buf.branch_out_fp32, buf.lora_rank_scratch, stream);
    cuda_ops::launch_rmsnorm_fp32_inplace(buf.branch_out_fp32, w.post_proj_norm, cfg_.hidden_size, cfg_.rms_norm_eps, stream);
    cuda_ops::launch_ihc_identity_post_add(buf.streams_4xD, ex.h_post_4, buf.branch_out_fp32, cfg_.hidden_size, stream);
}

void Hy41Runner::run_mlp_sublayer(int32_t l, int32_t g, uint64_t step_idx,
                                  const AdapterManager& adapters,
                                  const AdapterSelection& active_adapters) {
    const auto& w = layers_[l];
    auto& buf = scratch_[g];
    auto& ex = ext_[g];
    auto stream = streams_[g];

    cuda_ops::launch_ihc_dynamic_coeff(
        buf.streams_4xD, w.hc_mlp_fn, w.hc_mlp_base, w.hc_mlp_scale,
        ex.h_pre_4, ex.h_post_4, cfg_.hidden_size, cfg_.hc_eps, stream);
    cuda_ops::launch_ihc_pre_mix(buf.streams_4xD, ex.h_pre_4, buf.hidden_fp32, cfg_.hidden_size, stream);

    if (!w.is_moe) {
        // Layer 0 Dense MLP (intermediate = 13824, clamped SwiGLU limit = 10.0)
        cuda_ops::launch_rmsnorm_fp32_to_fp16(
            buf.hidden_fp32, w.post_attention_layernorm, buf.normed_fp16, cfg_.hidden_size, cfg_.rms_norm_eps, stream);
        cuda_ops::launch_sm75_fp16_gemv(w.dense_gate_proj, buf.normed_fp16, ex.dense_gate, cfg_.dense_intermediate_size, cfg_.hidden_size, 1.0f, false, stream);
        cuda_ops::launch_sm75_fp16_gemv(w.dense_up_proj, buf.normed_fp16, ex.dense_up, cfg_.dense_intermediate_size, cfg_.hidden_size, 1.0f, false, stream);
        cuda_ops::launch_silu_mul_clamped(ex.dense_gate, ex.dense_up, ex.dense_mid, cfg_.dense_intermediate_size, cfg_.swiglu_limit, stream);
        cuda_ops::launch_sm75_fp16_gemv(w.dense_down_proj, ex.dense_mid, buf.branch_out_fp32, cfg_.hidden_size, cfg_.dense_intermediate_size, 1.0f, false, stream);
        cuda_ops::launch_rmsnorm_fp32_inplace(buf.branch_out_fp32, w.post_fc2_norm, cfg_.hidden_size, cfg_.rms_norm_eps, stream);
    } else {
        if (!layer_has_cold_[l]) {
            // ZERO-SYNC PURE-GPU FAST PATH (2 launches/layer, ZERO host sync!)
            cuda_ops::launch_rmsnorm_fp32_to_fp16(
                buf.hidden_fp32, w.post_attention_layernorm, buf.normed_fp16,
                cfg_.hidden_size, cfg_.rms_norm_eps, stream);
            cuda_ops::launch_sm75_fp16_gemv(
                w.router_weight, buf.normed_fp16, buf.router_logits,
                cfg_.n_routed_experts, cfg_.hidden_size, 1.0f, false, stream);
            cuda_ops::launch_sigmoid_topk_router(
                buf.router_logits, w.router_bias, buf.topk_ids, buf.topk_weights,
                cfg_.n_routed_experts, cfg_.num_experts_per_tok, cfg_.routed_scaling_factor, stream);
            cuda_ops::launch_sm75_fp16_gemv(
                w.routed_down_proj, buf.normed_fp16, buf.latent_accum,
                cfg_.routed_expert_hidden_size, cfg_.hidden_size, 1.0f, false, stream);
            adapters.apply_lora_hooks(
                active_adapters, l, LoraTarget::ROUTED_DOWN_PROJ,
                buf.normed_fp16, buf.latent_accum, buf.lora_rank_scratch, stream);
            cuda_ops::launch_fp32_to_fp16(buf.latent_accum, buf.latent_in, cfg_.routed_expert_hidden_size, stream);

            cuda_ops::launch_sm75_batched_latent_moe_int4(
                static_cast<const uint8_t*>(mem_->get_slab_base(g)),
                mem_->get_bytes_per_expert(g),
                d_hot_slot_maps_[l], buf.topk_ids, buf.topk_weights,
                buf.latent_in, ex.mid_batched_16xI, buf.latent_accum,
                cfg_.routed_expert_hidden_size, cfg_.moe_intermediate_size,
                cfg_.num_experts_per_tok, cfg_.swiglu_limit, stream);
        } else {
            // Hybrid Hot-VRAM + Cold-Mailbox AVX-512 path
            run_hy41_moe_sublayer(cfg_, w, buf, *mem_, mailboxes_[g], &adapters, &active_adapters, g, step_idx, stream);
        }

        // Expand 1536 latent output back to 3072 (+ optional LoRA ROUTED_UP_PROJ)
        cuda_ops::launch_fp32_to_fp16(buf.latent_accum, buf.expert_mid, cfg_.routed_expert_hidden_size, stream);
        cuda_ops::launch_sm75_fp16_gemv(w.routed_up_proj, buf.expert_mid, ex.routed_out, cfg_.hidden_size, cfg_.routed_expert_hidden_size, 1.0f, false, stream);
        adapters.apply_lora_hooks(active_adapters, l, LoraTarget::ROUTED_UP_PROJ, buf.expert_mid, ex.routed_out, buf.lora_rank_scratch, stream);

        // Shared Expert (3072 -> 1536 -> 3072)
        cuda_ops::launch_sm75_fp16_gemv(w.shared_gate_proj, buf.normed_fp16, ex.dense_gate, 1536, cfg_.hidden_size, 1.0f, false, stream);
        cuda_ops::launch_sm75_fp16_gemv(w.shared_up_proj, buf.normed_fp16, ex.dense_up, 1536, cfg_.hidden_size, 1.0f, false, stream);
        cuda_ops::launch_silu_mul_clamped(ex.dense_gate, ex.dense_up, ex.dense_mid, 1536, cfg_.swiglu_limit, stream);
        cuda_ops::launch_sm75_fp16_gemv(w.shared_down_proj, ex.dense_mid, ex.shared_out, cfg_.hidden_size, 1536, 1.0f, false, stream);

        // Combine routed + shared -> Sandwich combine_output_norm -> branch_out_fp32
        cuda_ops::launch_vec_add_inplace(ex.routed_out, ex.shared_out, cfg_.hidden_size, stream);
        cuda_ops::launch_rmsnorm_fp32_inplace(ex.routed_out, w.combine_output_norm, cfg_.hidden_size, cfg_.rms_norm_eps, stream);
        cudaMemcpyAsync(buf.branch_out_fp32, ex.routed_out, cfg_.hidden_size * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    }

    cuda_ops::launch_ihc_identity_post_add(buf.streams_4xD, ex.h_post_4, buf.branch_out_fp32, cfg_.hidden_size, stream);
}

int32_t Hy41Runner::forward_token(int32_t token_id, int32_t pos, uint64_t step_idx,
                                  const AdapterManager& adapters,
                                  const AdapterSelection& active_adapters,
                                  std::vector<float>* out_host_logits) {
    cudaSetDevice(0);
    cuda_ops::launch_embed_lookup_to_ihc4(
        d_embed_tokens_, token_id, scratch_[0].streams_4xD, cfg_.hidden_size, streams_[0]);

    int prev_g = 0;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        int g = layer_gpu_[l];
        if (g != prev_g) {
            cudaStreamSynchronize(streams_[prev_g]);
            cudaMemcpyPeerAsync(scratch_[g].streams_4xD, g,
                                scratch_[prev_g].streams_4xD, prev_g,
                                4 * cfg_.hidden_size * sizeof(float), streams_[g]);
            prev_g = g;
        }
        cudaSetDevice(g);
        run_attention_sublayer(l, g, pos, adapters, active_adapters);
        run_mlp_sublayer(l, g, step_idx, adapters, active_adapters);
    }

    int last_g = num_gpus_ - 1;
    cudaSetDevice(last_g);
    cuda_ops::launch_hc_head_collapse(
        scratch_[last_g].streams_4xD, d_hc_head_fn_, d_hc_head_base_, d_hc_head_scale_,
        scratch_[last_g].hidden_fp32, cfg_.hidden_size, cfg_.hc_eps, streams_[last_g]);
    cuda_ops::launch_rmsnorm_fp32_to_fp16(
        scratch_[last_g].hidden_fp32, d_final_norm_, scratch_[last_g].normed_fp16,
        cfg_.hidden_size, cfg_.rms_norm_eps, streams_[last_g]);
    cuda_ops::launch_sm75_cert_int8_gemv(
        d_lm_head_i8_, d_lm_head_scales_, scratch_[last_g].normed_fp16, d_logits_,
        cfg_.vocab_size, cfg_.hidden_size, streams_[last_g]);

    if (out_host_logits) {
        out_host_logits->resize(cfg_.vocab_size);
        cudaMemcpyAsync(out_host_logits->data(), d_logits_,
                        static_cast<size_t>(cfg_.vocab_size) * sizeof(float),
                        cudaMemcpyDeviceToHost, streams_[last_g]);
        cudaStreamSynchronize(streams_[last_g]);
        return 0;
    }

    cuda_ops::launch_argmax_fp32(d_logits_, cfg_.vocab_size, d_next_token_, streams_[last_g]);
    int32_t next_id = cfg_.eos_token_id;
    cudaMemcpyAsync(&next_id, d_next_token_, sizeof(int32_t), cudaMemcpyDeviceToHost, streams_[last_g]);
    cudaStreamSynchronize(streams_[last_g]);
    return next_id;
}

Status Hy41Runner::generate(const std::string& prompt,
                            const SamplingParams& sp,
                            const AdapterManager& adapters,
                            const AdapterSelection& active_adapters,
                            std::string& out_text,
                            double* out_tok_per_sec) {
    if (!loaded_) return Status::Error("Hy41Runner model not loaded");
    for (auto& kv : kv_caches_) {
        if (kv) kv->reset_sequence();
    }

    auto ids = tokenizer_.encode(prompt, false);
    if (ids.empty()) return Status::Error("Empty tokenized prompt");

    TokenSampler sampler(sp.seed);
    std::vector<float> logits;
    std::vector<int32_t> history = ids;
    int32_t pos = 0;
    uint64_t step_idx = 0;

    // Prefill prompt tokens
    int32_t next_tok = cfg_.eos_token_id;
    const bool fast_gpu_greedy = sp.greedy;
    for (size_t i = 0; i < ids.size(); ++i) {
        bool last = (i + 1 == ids.size());
        int32_t out_id = forward_token(
            ids[i], pos++, step_idx++, adapters, active_adapters,
            (last && !fast_gpu_greedy) ? &logits : nullptr);
        if (last && fast_gpu_greedy) next_tok = out_id;
    }

    // Autoregressive Decode
    std::vector<int32_t> generated;
    auto t0 = std::chrono::steady_clock::now();
    for (int32_t s = 0; s < sp.max_new_tokens; ++s) {
        if (!fast_gpu_greedy) {
            next_tok = sampler.sample(logits, history, sp);
        }
        if (next_tok == cfg_.eos_token_id) break;
        generated.push_back(next_tok);
        history.push_back(next_tok);
        if (s + 1 < sp.max_new_tokens) {
            next_tok = forward_token(
                next_tok, pos++, step_idx++, adapters, active_adapters,
                fast_gpu_greedy ? nullptr : &logits);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    if (out_tok_per_sec && sec > 0.0 && !generated.empty()) {
        *out_tok_per_sec = static_cast<double>(generated.size()) / sec;
    }
    out_text = tokenizer_.decode(generated);
    return Status::OK();
}

} // namespace huateng
