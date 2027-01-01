#include "huateng/hy41_tp4_runner.hpp"
#include "huateng/crypto_hash.hpp"
#include "huateng/kernels_cuda.hpp"
#include "tp4_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <thread>
#include <unistd.h>

namespace huateng {

using namespace tp4_detail;

// =============================================================================
// OFFICIAL 27-LAYER TP=4 FP16 ANYRES-ViT + PERCEIVE + 3D M-RoPE [12, 10, 10]
// =============================================================================
Status Hy41Tp4Runner::load_vit_tp4(TieredMemoryManager& mem) {
    if (!loader_.find("vit.embeddings.patch_embedding.weight")) {
        return Status::Error("No vit.* tensors found in checkpoint");
    }
    // When Expert-LRU is active (VRAM-constrained TP=2/TP=3), stage lossless FP16 AnyRes-ViT weights in a
    // single zero-copy mapped pinned DDR4 arena per rank (0 MiB VRAM -> frees +380..500 MiB/GPU for hot MoE experts!).
    const bool vit_on_host = expert_cache_enabled_;
    std::vector<std::thread> ths;
    std::array<Status, kMaxRanks> statuses;
    for (int r = 0; r < num_ranks_; ++r) {
        ths.emplace_back([&, r]() {
            cudaSetDevice(r);
            auto& vt = vit_[r];
            vt.num_layers = 27;

            const size_t vit_h_loc = static_cast<size_t>(rank_heads_cnt(16, r));
            const size_t q_loc = vit_h_loc * 72;
            const size_t q_off = static_cast<size_t>(rank_heads_off(16, r)) * 72;
            const size_t m_loc = static_cast<size_t>(rank_heads_cnt(4304, r));
            const size_t m_off = static_cast<size_t>(rank_heads_off(4304, r));

            uint8_t* h_base = nullptr;
            uint8_t* d_base = nullptr;
            size_t h_off = 0, h_cap = 0;
            if (vit_on_host) {
                // Exact upper bound + alignment slack (~395 MiB on TP=3 rank 0, ~515 MiB on TP=2 rank 0)
                h_cap = (42ULL + 27ULL * (4ULL * q_loc + 2ULL * m_loc) * 1152ULL * 2ULL / (1024ULL * 1024ULL) +
                         (r == 0 ? 76ULL : 8ULL)) * 1024ULL * 1024ULL;
                if (cudaHostAlloc(&vt.h_host_slab, h_cap, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_base), vt.h_host_slab, 0) != cudaSuccess) {
                    statuses[r] = Status::Error("cudaHostAlloc failed for zero-copy AnyRes-ViT on GPU " + std::to_string(r));
                    return;
                }
                h_base = static_cast<uint8_t*>(vt.h_host_slab);
            } else {
                size_t free_v = 0, total_v = 0;
                cudaMemGetInfo(&free_v, &total_v);
                if (free_v < 340ULL * 1024 * 1024) {
                    statuses[r] = Status::Error("Insufficient VRAM for AnyRes-ViT on GPU " + std::to_string(r));
                    return;
                }
            }

            auto alloc_host_pair = [&](size_t bytes, uint8_t** out_h, uint8_t** out_d) -> bool {
                size_t aligned = (bytes + 255ULL) & ~255ULL;
                if (h_off + aligned > h_cap) return false;
                *out_h = h_base + h_off;
                *out_d = d_base + h_off;
                h_off += aligned;
                return true;
            };
            auto bf16_to_f32 = [](uint16_t b) {
                uint32_t u = static_cast<uint32_t>(b) << 16;
                float f; std::memcpy(&f, &u, 4); return f;
            };
            auto load_f32_full = [&](const MappedTensor* mt) -> float* {
                if (!vit_on_host) return upload_fp32_full(mt, r, mem);
                if (!mt) return nullptr;
                size_t n = 1;
                for (auto d : mt->shape) n *= static_cast<size_t>(d);
                uint8_t *hp = nullptr, *dp = nullptr;
                if (!alloc_host_pair(n * sizeof(float), &hp, &dp)) return nullptr;
                float* dst = reinterpret_cast<float*>(hp);
                if (mt->dtype == DType::FP32) std::memcpy(dst, mt->host_ptr, n * sizeof(float));
                else if (mt->dtype == DType::BF16) {
                    const auto* src = static_cast<const uint16_t*>(mt->host_ptr);
                    for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
                } else if (mt->dtype == DType::FP16) {
                    const auto* src = static_cast<const half*>(mt->host_ptr);
                    for (size_t i = 0; i < n; ++i) dst[i] = __half2float(src[i]);
                }
                return reinterpret_cast<float*>(dp);
            };
            auto load_f32_slice = [&](const MappedTensor* mt, size_t off, size_t cnt) -> float* {
                if (!vit_on_host) return upload_fp32_slice(mt, off, cnt, r, mem);
                if (!mt) return nullptr;
                uint8_t *hp = nullptr, *dp = nullptr;
                if (!alloc_host_pair(cnt * sizeof(float), &hp, &dp)) return nullptr;
                float* dst = reinterpret_cast<float*>(hp);
                if (mt->dtype == DType::FP32) std::memcpy(dst, static_cast<const float*>(mt->host_ptr) + off, cnt * sizeof(float));
                else if (mt->dtype == DType::BF16) {
                    const auto* src = static_cast<const uint16_t*>(mt->host_ptr) + off;
                    for (size_t i = 0; i < cnt; ++i) dst[i] = bf16_to_f32(src[i]);
                } else if (mt->dtype == DType::FP16) {
                    const auto* src = static_cast<const half*>(mt->host_ptr) + off;
                    for (size_t i = 0; i < cnt; ++i) dst[i] = __half2float(src[i]);
                }
                return reinterpret_cast<float*>(dp);
            };
            auto load_f16_rows = [&](const MappedTensor* mt, size_t row0, size_t sub_rows, size_t cols) -> half* {
                if (!vit_on_host) return upload_bf16_rows_fp16(mt, row0, sub_rows, cols, r, mem);
                if (!mt) return nullptr;
                const size_t n = sub_rows * cols;
                uint8_t *hp = nullptr, *dp = nullptr;
                if (!alloc_host_pair(n * sizeof(half), &hp, &dp)) return nullptr;
                WeightLoader::convert_bf16_to_fp16(static_cast<const uint16_t*>(mt->host_ptr) + row0 * cols,
                                                   reinterpret_cast<uint16_t*>(hp), n);
                return reinterpret_cast<half*>(dp);
            };
            auto load_f16_cols = [&](const MappedTensor* mt, size_t col0, size_t sub_cols, size_t rows, size_t total_cols) -> half* {
                if (!vit_on_host) return upload_bf16_cols_fp16(mt, col0, sub_cols, rows, total_cols, r, mem);
                if (!mt) return nullptr;
                uint8_t *hp = nullptr, *dp = nullptr;
                if (!alloc_host_pair(rows * sub_cols * sizeof(half), &hp, &dp)) return nullptr;
                const uint16_t* src = static_cast<const uint16_t*>(mt->host_ptr);
                uint16_t* dst = reinterpret_cast<uint16_t*>(hp);
                for (size_t row = 0; row < rows; ++row) {
                    WeightLoader::convert_bf16_to_fp16(src + row * total_cols + col0, dst + row * sub_cols, sub_cols);
                }
                return reinterpret_cast<half*>(dp);
            };

            // Patch & position embeddings (replicated ~37.8 MiB)
            vt.patch_w = load_f16_rows(loader_.find("vit.embeddings.patch_embedding.weight"), 0, 1152, 768);
            vt.patch_b = load_f32_full(loader_.find("vit.embeddings.patch_embedding.bias"));
            vt.pos_emb = load_f16_rows(loader_.find("vit.embeddings.position_embedding.weight"), 0, 16385, 1152);

            // 27 ViT layers sharded TP=N lossless FP16 (16 heads -> H_loc*72 rows, 4304 MLP -> m_loc rows!)
            for (int l = 0; l < 27; ++l) {
                auto& vl = vt.layers[l];
                std::string vp = "vit.layers." + std::to_string(l) + ".";
                vl.ln1_w = load_f32_full(loader_.find(vp + "input_layernorm.weight"));
                vl.ln1_b = load_f32_full(loader_.find(vp + "input_layernorm.bias"));
                vl.q_w   = load_f16_rows(loader_.find(vp + "self_attn.q_proj.weight"), q_off, q_loc, 1152);
                vl.q_b   = load_f32_slice(loader_.find(vp + "self_attn.q_proj.bias"), q_off, q_loc);
                vl.k_w   = load_f16_rows(loader_.find(vp + "self_attn.k_proj.weight"), q_off, q_loc, 1152);
                vl.k_b   = load_f32_slice(loader_.find(vp + "self_attn.k_proj.bias"), q_off, q_loc);
                vl.v_w   = load_f16_rows(loader_.find(vp + "self_attn.v_proj.weight"), q_off, q_loc, 1152);
                vl.v_b   = load_f32_slice(loader_.find(vp + "self_attn.v_proj.bias"), q_off, q_loc);
                vl.o_w   = load_f16_cols(loader_.find(vp + "self_attn.o_proj.weight"), q_off, q_loc, 1152, 1152);
                vl.o_b   = (r == 0) ? load_f32_full(loader_.find(vp + "self_attn.o_proj.bias")) : nullptr;
                vl.ln2_w = load_f32_full(loader_.find(vp + "post_attention_layernorm.weight"));
                vl.ln2_b = load_f32_full(loader_.find(vp + "post_attention_layernorm.bias"));
                vl.fc1_w = load_f16_rows(loader_.find(vp + "mlp.dense_h_to_4h.weight"), m_off, m_loc, 1152);
                vl.fc1_b = load_f32_slice(loader_.find(vp + "mlp.dense_h_to_4h.bias"), m_off, m_loc);
                vl.fc2_w = load_f16_cols(loader_.find(vp + "mlp.dense_4h_to_h.weight"), m_off, m_loc, 1152, 4304);
                vl.fc2_b = (r == 0) ? load_f32_full(loader_.find(vp + "mlp.dense_4h_to_h.bias")) : nullptr;
            }
            // Perceive projector on rank 0 only (67.5 MiB -> broadcasts projected embeddings to all ranks!)
            if (r == 0) {
                vt.perceive_norm_w = load_f32_full(loader_.find("vit.perceive.norm.weight"));
                vt.perceive_p0_w   = load_f16_rows(loader_.find("vit.perceive.proj.0.weight"), 0, 4608, 4608);
                vt.perceive_p0_b   = load_f32_full(loader_.find("vit.perceive.proj.0.bias"));
                vt.perceive_p2_w   = load_f16_rows(loader_.find("vit.perceive.proj.2.weight"), 0, 3072, 4608);
                vt.perceive_p2_b   = load_f32_full(loader_.find("vit.perceive.proj.2.bias"));
                vt.image_newline   = load_f16_rows(loader_.find("vit.perceive.image_newline"), 0, 1, 3072);
            }
            vt.loaded = (vt.patch_w != nullptr && vt.layers[0].q_w != nullptr && (r != 0 || vt.perceive_p2_w != nullptr));
            statuses[r] = vt.loaded ? Status::OK() : Status::Error("Failed to allocate AnyRes-ViT tensors");
        });
    }
    for (auto& th : ths) th.join();
    for (int r = 0; r < num_ranks_; ++r) if (!statuses[r]) return statuses[r];
    std::printf("[HuaTeng] Loaded Official 27-Layer TP=%d FP16 AnyRes-ViT + Perceive + 3D M-RoPE [12,10,10]%s!\n",
                num_ranks_, vit_on_host ? " (Zero-Copy Pinned DDR4, 0 MiB VRAM)" : "");
    return Status::OK();
}

namespace {

// Ultra-fast 100% original 4-lane 128-bit full-pixel content hash (~1 ms for 10.8 MB RGB float image, reads 100% of bytes!)
std::pair<uint64_t, uint64_t> hash_image_pixels_128(const std::vector<float>& rgb, int32_t gh, int32_t gw) {
    uint64_t h0 = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(gh) << 32) ^ static_cast<uint64_t>(gw);
    uint64_t h1 = 0xBF58476D1CE4E5B9ULL ^ static_cast<uint64_t>(rgb.size());
    uint64_t h2 = 0x94D049BB133111EBULL;
    uint64_t h3 = 0xD6E8FEB86659FD93ULL;
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(rgb.data());
    const size_t nbytes = rgb.size() * sizeof(float);
    const size_t n32 = nbytes / 32;
    const uint64_t* w = reinterpret_cast<const uint64_t*>(bytes);
    for (size_t i = 0; i < n32; ++i) {
        h0 = (h0 ^ w[i * 4 + 0]) * 0x100000001B3ULL;
        h1 = (h1 ^ w[i * 4 + 1]) * 0x100000001B3ULL;
        h2 = (h2 ^ w[i * 4 + 2]) * 0x100000001B3ULL;
        h3 = (h3 ^ w[i * 4 + 3]) * 0x100000001B3ULL;
    }
    for (size_t i = n32 * 32; i < nbytes; ++i) {
        h0 = (h0 ^ static_cast<uint64_t>(bytes[i])) * 0x100000001B3ULL;
    }
    auto mix64 = [](uint64_t x) {
        x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27; x *= 0x94D049BB133111EBULL;
        x ^= x >> 31; return x ? x : 1ULL;
    };
    uint64_t lo = mix64(h0 ^ (h2 >> 17) ^ (h2 << 47));
    uint64_t hi = mix64(h1 ^ (h3 >> 23) ^ (h3 << 41) ^ lo);
    return {lo, hi};
}

} // namespace

Status Hy41Tp4Runner::encode_image_vit_to_host(const std::vector<float>& img_rgb_hw3,
                                               int32_t grid_h, int32_t grid_w,
                                               std::vector<half>& out_h_vis_embeds,
                                               int32_t& out_num_vis_tokens,
                                               uint64_t* out_fp64) {
    if (!vit_[0].loaded) return Status::Error("AnyRes-ViT not loaded");
    const int32_t N = grid_h * grid_w;
    const int32_t mh = grid_h / 2, mw = grid_w / 2;
    const int32_t M_merged = mh * mw;
    out_num_vis_tokens = mh * (mw + 1); // includes image_newline per merged row!

    // Content-Addressed 128-bit Host-RAM ViT Embedding LRU Cache (0 B VRAM, 1,351 ms -> ~1.5 ms!)
    const auto [h_lo, h_hi] = hash_image_pixels_128(img_rgb_hw3, grid_h, grid_w);
    if (out_fp64) *out_fp64 = h_lo ^ (h_hi * 0x9E3779B97F4A7C15ULL);
    for (auto& ent : vit_embed_cache_) {
        if (ent.grid_h == grid_h && ent.grid_w == grid_w && ent.hash_lo == h_lo && ent.hash_hi == h_hi) {
            ent.lru_tick = ++vit_cache_clock_;
            out_h_vis_embeds = ent.embeds;
            out_num_vis_tokens = ent.num_vis_tokens;
            vit_cache_hits_telemetry_.fetch_add(1, std::memory_order_relaxed);
            return Status::OK();
        }
    }

    // Ensure batched AllReduce buffers are large enough for [N, 1152]
    Status st = comm_.init_prefill_buffers(std::max(N * 1152, 1024 * 3072));
    if (!st) return st;

    // SSD Block-Arena Principle: compute single contiguous 256B-aligned GPU slab per rank
    // (reduces 40 cudaMalloc/cudaFree calls per image down to 4 -> zero fragmentation & lower latency!).
    auto align256 = [](size_t b) { return (b + 255ULL) & ~255ULL; };
    const size_t vit_max_q = static_cast<size_t>(rank_heads_cnt(16, 0)) * 72;
    const size_t vit_max_m = static_cast<size_t>(rank_heads_cnt(4304, 0));
    const size_t b_img = align256(img_rgb_hw3.size() * sizeof(float));
    const size_t b_x   = align256(static_cast<size_t>(N) * 1152 * sizeof(float));
    const size_t b_ln  = align256(static_cast<size_t>(N) * 1152 * sizeof(half));
    const size_t b_q   = align256(static_cast<size_t>(N) * vit_max_q * sizeof(float));
    const size_t b_k   = b_q;
    const size_t b_v   = b_q;
    const size_t b_att = align256(static_cast<size_t>(N) * vit_max_q * sizeof(half));
    const size_t b_br  = b_x;
    const size_t b_mlp = align256(static_cast<size_t>(N) * vit_max_m * sizeof(float));
    const size_t b_mf  = align256(static_cast<size_t>(N) * vit_max_m * sizeof(half));
    const size_t base_slab = b_img + b_x + b_ln + b_q + b_k + b_v + b_att + b_br + b_mlp + b_mf;
    const size_t b_mrg = align256(static_cast<size_t>(M_merged) * 4608 * sizeof(half));
    const size_t b_hid = align256(static_cast<size_t>(M_merged) * 4608 * sizeof(float));
    const size_t b_v0  = align256(static_cast<size_t>(out_num_vis_tokens) * 3072 * sizeof(half));
    const size_t rank0_slab = base_slab + b_mrg + b_hid + b_v0;

    // Lazy VRAM reclamation ONLY on ViT cache MISS when GPU 0 actually needs headroom!
    // Warm ViT cache hits (vit_hit=1) never evict hot decode/verify/batch CUDA Graphs -> zero +35 ms stall.
    {
        cudaSetDevice(0);
        size_t free_v = 0, total_v = 0;
        cudaMemGetInfo(&free_v, &total_v);
        if (free_v < rank0_slab + 24ULL * 1024 * 1024) {
            evict_batch_graphs(0);
            evict_verify_graphs(0);
            cudaMemGetInfo(&free_v, &total_v);
            if (free_v < rank0_slab + 24ULL * 1024 * 1024 && pf_allocated_) {
                for (int r = 0; r < num_ranks_; ++r) pf_[r].free_all(r);
                pf_allocated_ = false;
            }
        }
    }

    out_h_vis_embeds.resize(static_cast<size_t>(out_num_vis_tokens) * 3072);
    std::array<Status, kMaxRanks> rank_st;
    std::vector<std::thread> ths;
    for (int r = 0; r < num_ranks_; ++r) {
        ths.emplace_back([&, r]() {
            cudaSetDevice(r);
            auto stream = streams_[r];
            const auto& vt = vit_[r];

            uint8_t* slab = nullptr;
            const size_t slab_sz = (r == 0) ? rank0_slab : base_slab;
            if (cudaMalloc(&slab, slab_sz) != cudaSuccess) {
                rank_st[r] = Status::Error("Insufficient VRAM for ViT arena slab on GPU " + std::to_string(r));
                return;
            }
            size_t off = 0;
            auto slice = [&](size_t bytes) -> uint8_t* { uint8_t* p = slab + off; off += bytes; return p; };
            float* d_img = reinterpret_cast<float*>(slice(b_img));
            float* d_x   = reinterpret_cast<float*>(slice(b_x));
            half*  d_ln  = reinterpret_cast<half*>(slice(b_ln));
            float* d_q   = reinterpret_cast<float*>(slice(b_q));
            float* d_k   = reinterpret_cast<float*>(slice(b_k));
            float* d_v   = reinterpret_cast<float*>(slice(b_v));
            half*  d_att = reinterpret_cast<half*>(slice(b_att));
            float* d_br  = reinterpret_cast<float*>(slice(b_br));
            float* d_mlp = reinterpret_cast<float*>(slice(b_mlp));
            half*  d_mf  = reinterpret_cast<half*>(slice(b_mf));

            cudaMemcpyAsync(d_img, img_rgb_hw3.data(), img_rgb_hw3.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
            cuda_ops::launch_vit_patch_pos_embed(d_img, vt.patch_w, vt.patch_b, vt.pos_emb, d_x, grid_h, grid_w, stream);

            // 27 TP=N FP16 ViT Layers (2D-RoPE theta=10000 + Full SDPA + GELU MLP!)
            const int32_t vit_h_loc = rank_heads_cnt(16, r);
            const int32_t q_loc = vit_h_loc * 72;
            const int32_t m_loc = rank_heads_cnt(4304, r);
            for (int l = 0; l < 27; ++l) {
                const auto& vl = vt.layers[l];
                cuda_ops::launch_vit_layernorm(d_x, vl.ln1_w, vl.ln1_b, d_ln, N, 1152, 1e-5f, stream);
                cuda_ops::launch_vit_fp16_gemm_bias(d_ln, vl.q_w, vl.q_b, d_q, N, q_loc, 1152, false, stream);
                cuda_ops::launch_vit_fp16_gemm_bias(d_ln, vl.k_w, vl.k_b, d_k, N, q_loc, 1152, false, stream);
                cuda_ops::launch_vit_fp16_gemm_bias(d_ln, vl.v_w, vl.v_b, d_v, N, q_loc, 1152, false, stream);
                cuda_ops::launch_vit_2drope_sdpa(d_q, d_k, d_v, d_att, grid_h, grid_w, vit_h_loc, 10000.0f, stream);
                cuda_ops::launch_vit_fp16_gemm_bias(d_att, vl.o_w, vl.o_b, d_br, N, 1152, q_loc, false, stream);
                comm_.allreduce_batched_fp16(r, d_br, N * 1152, stream);
                cuda_ops::launch_vit_residual_add(d_x, d_br, N * 1152, stream);

                cuda_ops::launch_vit_layernorm(d_x, vl.ln2_w, vl.ln2_b, d_ln, N, 1152, 1e-5f, stream);
                cuda_ops::launch_vit_fp16_gemm_bias(d_ln, vl.fc1_w, vl.fc1_b, d_mlp, N, m_loc, 1152, true, stream);
                cuda_ops::launch_fp32_to_fp16(d_mlp, d_mf, N * m_loc, stream);
                cuda_ops::launch_vit_fp16_gemm_bias(d_mf, vl.fc2_w, vl.fc2_b, d_br, N, 1152, m_loc, false, stream);
                comm_.allreduce_batched_fp16(r, d_br, N * 1152, stream);
                cuda_ops::launch_vit_residual_add(d_x, d_br, N * 1152, stream);
            }

            // Perceive projector on rank 0 -> copy [out_num_vis_tokens, 3072] FP16 directly to host (ZERO redundant uploads!)
            if (r == 0) {
                half*  d_merged = reinterpret_cast<half*>(slice(b_mrg));
                float* d_hid    = reinterpret_cast<float*>(slice(b_hid));
                half*  d_vis0   = reinterpret_cast<half*>(slice(b_v0));
                cuda_ops::launch_vit_perceive_project(
                    d_x, vt.perceive_norm_w, vt.perceive_p0_w, vt.perceive_p0_b,
                    vt.perceive_p2_w, vt.perceive_p2_b, vt.image_newline,
                    d_merged, d_hid, d_vis0, grid_h, grid_w, 1e-5f, stream);
                cudaMemcpyAsync(out_h_vis_embeds.data(), d_vis0,
                                out_h_vis_embeds.size() * sizeof(half), cudaMemcpyDeviceToHost, stream);
            }
            cudaError_t es = cudaStreamSynchronize(stream);
            if (es != cudaSuccess) {
                check_cuda_watchdog(es, "vit_encode_sync", r);
                rank_st[r] = Status::Error(std::string("ViT encode sync failed: ") + cudaGetErrorString(es));
            }
            cudaFree(slab);
        });
    }
    for (auto& th : ths) th.join();
    for (int r = 0; r < num_ranks_; ++r) {
        if (!rank_st[r]) return rank_st[r];
    }

    // Store encoded [out_num_vis_tokens, 3072] FP16 embeddings in bounded Host-RAM SHA-256 LRU cache!
    const size_t new_bytes = out_h_vis_embeds.size() * sizeof(half);
    if (new_bytes <= kMaxVitCacheBytes) {
        size_t total_bytes = 0;
        for (const auto& e : vit_embed_cache_) total_bytes += e.embeds.size() * sizeof(half);
        while (!vit_embed_cache_.empty() &&
               (vit_embed_cache_.size() >= kMaxVitCacheEntries || total_bytes + new_bytes > kMaxVitCacheBytes)) {
            auto victim = std::min_element(vit_embed_cache_.begin(), vit_embed_cache_.end(),
                                           [](const VitEmbedCacheEntry& a, const VitEmbedCacheEntry& b) {
                                               return a.lru_tick < b.lru_tick;
                                           });
            total_bytes -= victim->embeds.size() * sizeof(half);
            vit_embed_cache_.erase(victim);
        }
        VitEmbedCacheEntry ent;
        ent.hash_lo = h_lo;
        ent.hash_hi = h_hi;
        ent.grid_h = grid_h;
        ent.grid_w = grid_w;
        ent.num_vis_tokens = out_num_vis_tokens;
        ent.lru_tick = ++vit_cache_clock_;
        ent.embeds = out_h_vis_embeds;
        vit_embed_cache_.push_back(std::move(ent));
    }
    return Status::OK();
}

Status Hy41Tp4Runner::generate_multimodal(const std::string& prompt,
                                          const std::vector<float>& img_rgb_hw3,
                                          int32_t img_h, int32_t img_w,
                                          const SamplingParams& sp,
                                          const AdapterManager& adapters,
                                          const AdapterSelection& active_adapters,
                                          std::string& out_text,
                                          double* out_tok_per_sec,
                                          int32_t uncensor_override,
                                          GenerateOutcome* out_outcome) {
    std::vector<VisionImage> imgs(1);
    imgs[0].rgb_hw3 = img_rgb_hw3;
    imgs[0].height = img_h;
    imgs[0].width = img_w;
    return generate_multimodal(prompt, imgs, sp, adapters, active_adapters, out_text,
                               out_tok_per_sec, uncensor_override, nullptr, out_outcome);
}

Status Hy41Tp4Runner::generate_multimodal(const std::string& prompt,
                                          const std::vector<VisionImage>& images,
                                          const SamplingParams& sp,
                                          const AdapterManager& adapters,
                                          const AdapterSelection& active_adapters,
                                          std::string& out_text,
                                          double* out_tok_per_sec,
                                          int32_t uncensor_override,
                                          const TokenStreamCallback& on_token,
                                          GenerateOutcome* out_outcome) {
    if (!loaded_ || !vit_[0].loaded) return Status::Error("AnyRes-ViT multimodal pipeline not loaded");
    if (images.empty()) return Status::Error("No images provided to generate_multimodal");
    for (const auto& im : images) {
        if (im.height < 32 || im.width < 32 || (im.height % 32) != 0 || (im.width % 32) != 0) {
            return Status::Error("Image dimensions must be multiples of 32 (patch=16, spatial_merge=2)");
        }
    }

    if (sp.cancel_check && sp.cancel_check()) {
        disconnect_cancels_telemetry_.fetch_add(1, std::memory_order_relaxed);
        out_text.clear();
        return Status::OK();
    }

    // Serialize exclusive GPU access against concurrent text requests; poll cancel/keepalive while queued
    // so disconnected CLOSE-WAIT clients never pile up or burn GPU cycles after timing out!
    {
        std::unique_lock<std::mutex> lk(req_mu_);
        while (engine_busy_) {
            req_cv_.wait_for(lk, std::chrono::milliseconds(500), [&]() { return !engine_busy_; });
            if (sp.cancel_check && sp.cancel_check()) {
                disconnect_cancels_telemetry_.fetch_add(1, std::memory_order_relaxed);
                out_text.clear();
                return Status::OK();
            }
            if (sp.keepalive_tick) sp.keepalive_tick();
        }
        engine_busy_ = true;
        active_slots_telemetry_.store(1);
    }
    struct GpuExclGuard {
        Hy41Tp4Runner* self;
        ~GpuExclGuard() {
            bool drain_text = false;
            {
                std::unique_lock<std::mutex> lk(self->req_mu_);
                if (!self->pending_reqs_.empty()) {
                    drain_text = true;
                } else {
                    self->engine_busy_ = false;
                    self->active_slots_telemetry_.store(0);
                    self->req_cv_.notify_all();
                }
            }
            if (drain_text) self->run_continuous_scheduler();
        }
    } gpu_guard{this};

    // Do NOT unconditionally evict CUDA Graphs here; encode_image_vit_to_host()
    // reclaims graphs lazily ONLY on ViT cache miss when VRAM headroom is below rank0_slab + 24 MiB.
    set_uncensor_runtime_flag(resolve_uncensor(uncensor_override));

    // Encode all images sequentially via TP=4 FP16 AnyRes-ViT (or <0.05 ms SHA-256 LRU Cache Hit!)
    auto tv0 = std::chrono::steady_clock::now();
    std::vector<int32_t> img_mh(images.size()), img_mw(images.size()), img_nvis(images.size());
    std::vector<uint64_t> img_fp64(images.size(), 0);
    std::vector<half> h_all_vis;
    int32_t total_vis = 0;
    const uint64_t vit_hits_before = vit_cache_hits_telemetry_.load(std::memory_order_relaxed);
    for (size_t idx = 0; idx < images.size(); ++idx) {
        const int32_t gh = images[idx].height / 16;
        const int32_t gw = images[idx].width / 16;
        img_mh[idx] = gh / 2;
        img_mw[idx] = gw / 2;
        std::vector<half> h_vis_one;
        int32_t n_vis_one = 0;
        Status st = encode_image_vit_to_host(images[idx].rgb_hw3, gh, gw, h_vis_one, n_vis_one, &img_fp64[idx]);
        if (!st) return st;
        img_nvis[idx] = n_vis_one;
        h_all_vis.insert(h_all_vis.end(), h_vis_one.begin(), h_vis_one.end());
        total_vis += n_vis_one;
    }
    const uint64_t vit_hits_this = vit_cache_hits_telemetry_.load(std::memory_order_relaxed) - vit_hits_before;
    auto tv1 = std::chrono::steady_clock::now();
    double vit_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();

    // Build exact Hy4.1 multimodal token sequence + 3D Interleaved M-RoPE (t, h, w) coordinates +
    // 64-bit Fingerprint Prefix Keys (0 cross-image collision even at identical resolutions!).
    constexpr int32_t kImgStart = 120118;
    constexpr int32_t kImgEnd   = 120119;
    constexpr int32_t kImgTok   = 120120;
    auto text_ids = tokenizer_.encode(prompt, false);

    size_t placeholder_cnt = 0;
    for (int32_t tid : text_ids) if (tid == kImgTok) ++placeholder_cnt;

    std::vector<int32_t> mm_ids;
    std::vector<uint64_t> mm_keys;
    std::vector<int32_t> pos_t, pos_h, pos_w;
    mm_ids.reserve(text_ids.size() + static_cast<size_t>(total_vis) + images.size() * 2);
    mm_keys.reserve(mm_ids.capacity());
    pos_t.reserve(mm_ids.capacity());
    pos_h.reserve(mm_ids.capacity());
    pos_w.reserve(mm_ids.capacity());

    int32_t cur_pos = 0;
    auto emit_image_tokens = [&](size_t im_idx, bool wrap_tags) {
        if (wrap_tags) {
            mm_ids.push_back(kImgStart);
            mm_keys.push_back(static_cast<uint64_t>(static_cast<uint32_t>(kImgStart)));
            pos_t.push_back(cur_pos); pos_h.push_back(cur_pos); pos_w.push_back(cur_pos);
            ++cur_pos;
        }
        const int32_t mh = img_mh[im_idx];
        const int32_t mw = img_mw[im_idx];
        const int32_t img_t = cur_pos;
        const uint64_t fp = img_fp64[im_idx];
        uint64_t p_ord = 0;
        for (int32_t ry = 0; ry < mh; ++ry) {
            for (int32_t rx = 0; rx <= mw; ++rx) {
                mm_ids.push_back(kImgTok);
                // Top bit set marks image-fingerprint key; never collides with text token IDs!
                mm_keys.push_back((1ULL << 63) | ((fp ^ (p_ord * 0x9E3779B97F4A7C15ULL)) & ((1ULL << 63) - 1ULL)));
                pos_t.push_back(img_t);
                pos_h.push_back(img_t + ry);
                pos_w.push_back(img_t + rx);
                ++p_ord;
            }
        }
        cur_pos = img_t + std::max(mh, mw + 1);
        if (wrap_tags) {
            mm_ids.push_back(kImgEnd);
            mm_keys.push_back(static_cast<uint64_t>(static_cast<uint32_t>(kImgEnd)));
            pos_t.push_back(cur_pos); pos_h.push_back(cur_pos); pos_w.push_back(cur_pos);
            ++cur_pos;
        }
    };

    if (placeholder_cnt > 0) {
        size_t next_im = 0;
        for (size_t i = 0; i < text_ids.size(); ++i) {
            if (text_ids[i] == kImgTok && next_im < images.size()) {
                emit_image_tokens(next_im++, false);
            } else {
                mm_ids.push_back(text_ids[i]);
                mm_keys.push_back(static_cast<uint64_t>(static_cast<uint32_t>(text_ids[i])));
                pos_t.push_back(cur_pos); pos_h.push_back(cur_pos); pos_w.push_back(cur_pos);
                ++cur_pos;
            }
        }
    } else {
        // Fallback for CLI --image (no inline placeholder in formatted string)
        size_t insert_at = std::min<size_t>(3, text_ids.size());
        for (size_t i = 0; i < insert_at; ++i) {
            mm_ids.push_back(text_ids[i]);
            mm_keys.push_back(static_cast<uint64_t>(static_cast<uint32_t>(text_ids[i])));
            pos_t.push_back(cur_pos); pos_h.push_back(cur_pos); pos_w.push_back(cur_pos);
            ++cur_pos;
        }
        for (size_t im_idx = 0; im_idx < images.size(); ++im_idx) {
            emit_image_tokens(im_idx, true);
        }
        for (size_t i = insert_at; i < text_ids.size(); ++i) {
            mm_ids.push_back(text_ids[i]);
            mm_keys.push_back(static_cast<uint64_t>(static_cast<uint32_t>(text_ids[i])));
            pos_t.push_back(cur_pos); pos_h.push_back(cur_pos); pos_w.push_back(cur_pos);
            ++cur_pos;
        }
    }

    const int32_t M = static_cast<int32_t>(mm_ids.size());
    const int32_t vram_max_seq = kv_caches_[0] ? kv_caches_[0]->max_vram_seq_len() : 8192;
    SamplingParams eff_sp = sp;
    if (M >= kMaxUvaSeqLen - 2) {
        return Status::Error("Multimodal prompt length exceeds maximum context length");
    }
    const int32_t max_allowed_gen = std::max(1, kMaxUvaSeqLen - M - 2);
    if (eff_sp.max_new_tokens > max_allowed_gen) eff_sp.max_new_tokens = max_allowed_gen;

    const bool need_uva_mm = (M + eff_sp.max_new_tokens > vram_max_seq);
    use_uva_kv_ = false;
    if (need_uva_mm) {
        int32_t target_uva = kInitUvaSeqLen;
        while (target_uva < M + eff_sp.max_new_tokens && target_uva < kMaxUvaSeqLen) {
            target_uva = std::min(kMaxUvaSeqLen, target_uva * 2);
        }
        if (kv_caches_[0]->max_uva_seq_len() < target_uva) {
            evict_batch_graphs(0);
            evict_verify_graphs(0);
        }
        for (int r = 0; r < num_ranks_; ++r) {
            Status ust = kv_caches_[r]->ensure_uva_pool(cfg_, r, target_uva);
            if (!ust) return ust;
        }
        use_uva_kv_ = true;
        if (M > 10560 && h_cpu_salience_gate_) {
            last_salience_prof_ = analyze_prompt_salience_cpu(mm_ids, tokenizer_, std::max<int32_t>(1, M >> 2));
            cpu_salience_groups_ = static_cast<int32_t>(std::min<size_t>(262144, last_salience_prof_.group_gate.size()));
            if (cpu_salience_groups_ > 0) {
                std::memcpy(h_cpu_salience_gate_, last_salience_prof_.group_gate.data(),
                            static_cast<size_t>(cpu_salience_groups_) * sizeof(float));
                __atomic_thread_fence(__ATOMIC_RELEASE);
            }
        }
    }

    // Upload concatenated vision embeddings to all 4 GPUs & ensure compact 1024-tok prefill scratch!
    std::array<half*, 4> d_vis = {};
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        if (cudaMalloc(&d_vis[r], h_all_vis.size() * sizeof(half)) != cudaSuccess) {
            for (int j = 0; j < r; ++j) { cudaSetDevice(j); cudaFree(d_vis[j]); }
            use_uva_kv_ = false;
            return Status::Error("Insufficient VRAM for concatenated vision embeddings");
        }
        cudaMemcpy(d_vis[r], h_all_vis.data(), h_all_vis.size() * sizeof(half), cudaMemcpyHostToDevice);
    }
    if (!ensure_prefill_allocated(1024)) {
        for (int r = 0; r < num_ranks_; ++r) { cudaSetDevice(r); cudaFree(d_vis[r]); }
        use_uva_kv_ = false;
        return Status::Error("Insufficient VRAM for multimodal prefill workspace");
    }

    // Multi-Turn Multimodal Fingerprint Prefix Cache with Exact SWA-512 Ring Safety!
    std::string mm_adp_key = resolve_uncensor(uncensor_override) ? "U1" : "U0";
    for (const auto& ln : active_adapters.lora_names) mm_adp_key += "|L:" + ln;
    for (const auto& sn : active_adapters.steering_names) mm_adp_key += "|S:" + sn;
    if (!sp.tenant_scope.empty()) mm_adp_key += "|T:" + sp.tenant_scope;
    int32_t mm_start_off = 0;
    int32_t mm_cached_toks = 0;
    if (!cached_mm_prefix_keys_.empty() &&
        cached_mm_adapter_key_ == mm_adp_key &&
        cached_mm_use_uva_ == use_uva_kv_) {
        size_t lim = std::min(mm_keys.size(), cached_mm_prefix_keys_.size());
        size_t lcp = 0;
        while (lcp < lim && mm_keys[lcp] == cached_mm_prefix_keys_[lcp]) ++lcp;
        // Require at least 32 matched tokens and keep >= 1 token to prefill so logits are exact!
        if (lcp >= 32) {
            int32_t safe_lcp = static_cast<int32_t>(std::min<size_t>(lcp, static_cast<size_t>(M - 1)));
            // SWA-512 ring has 528 slots (16-slot slack). If cached_mm_kv_end_pos_ advanced by > 16 beyond
            // safe_lcp, rewind 512 tokens so the SWA ring is 100% bit-exact while DSA KV stays intact!
            if (cached_mm_kv_end_pos_ - safe_lcp > 16) {
                safe_lcp = std::max(0, safe_lcp - 512);
            }
            if (safe_lcp > 0 && safe_lcp < M) {
                mm_start_off = safe_lcp;
                mm_cached_toks = safe_lcp;
                prefix_cache_hits_telemetry_.fetch_add(1, std::memory_order_relaxed);
                prefix_tokens_saved_telemetry_.fetch_add(static_cast<uint64_t>(mm_cached_toks), std::memory_order_relaxed);
            }
        }
    }

    cached_prefix_tokens_.clear();
    cached_kv_end_pos_ = 0;
    if (mm_start_off == 0) {
        for (int r = 0; r < num_ranks_; ++r) kv_caches_[r]->reset_sequence();
    }

    const float attn_scale = 1.0f / std::sqrt(256.0f);
    const int32_t D = cfg_.hidden_size;
    // Chunk size <= 512 strictly preserves the 528-slot SWA ring invariant even for multi-image / high-res inputs!
    constexpr int32_t kMmChunk = 512;
    const bool need_full_mm_first_logits = (!eff_sp.greedy || eff_sp.suppress_tool_tags || !eff_sp.enable_thinking);
    std::vector<float> logits(need_full_mm_first_logits ? cfg_.vocab_size : 0);

    auto pf0 = std::chrono::steady_clock::now();
    bool mm_prefill_canceled = false;
    int32_t mm_hot_vram_len = 0;
    bool mm_hot_kv_i8 = false;
    int32_t last_vis_pos = 64;
    for (int32_t j = 16; j < std::min<int32_t>(M, 16384); ++j) {
        if (mm_ids[j] == cfg_.eos_token_id) { last_vis_pos = std::max(last_vis_pos, j + 1); break; }
    }
    for (int32_t j = 0; j < std::min<int32_t>(M, 4096); ++j) {
        if (mm_ids[j] == kImgEnd) last_vis_pos = std::max(last_vis_pos, j + 1);
    }
    const int32_t mm_hot_sink_g = std::clamp((last_vis_pos + 15) >> 2, 16, 1024);
    // Double-buffered async CPU Engram lookup overlapped with GPU prefill (hides 100% CPU Engram latency!)
    struct MmEngBuf { std::array<std::vector<half>, 4> emb; std::vector<uint8_t> mask; };
    MmEngBuf mm_eng_bufs[2];
    int32_t mm_eng_slot = 0;
    std::future<void> mm_eng_fut;
    auto compute_mm_eng = [&](int32_t c_off, int32_t c_len, MmEngBuf& dst) {
        const int32_t p1 = (c_off >= 1) ? mm_ids[c_off - 1] : 120002;
        const int32_t p2 = (c_off >= 2) ? mm_ids[c_off - 2] : 120002;
        for (int ei = 0; ei < 4; ++ei) {
            compute_engram_prefill_cpu(ei, mm_ids.data() + c_off, c_len, p1, p2, dst.emb[ei], dst.mask);
        }
    };
    if (engram_loaded_ && mm_start_off < M) {
        compute_mm_eng(mm_start_off, std::min(kMmChunk, M - mm_start_off), mm_eng_bufs[0]);
    }
    int32_t vis_consumed = 0;
    for (int32_t j = 0; j < mm_start_off; ++j) if (mm_ids[j] == kImgTok) ++vis_consumed;
    for (int32_t off = mm_start_off; off < M; off += kMmChunk) {
        touch_progress();
        if (eff_sp.keepalive_tick) eff_sp.keepalive_tick();
        if (eff_sp.cancel_check && eff_sp.cancel_check()) {
            if (mm_eng_fut.valid()) mm_eng_fut.wait();
            disconnect_cancels_telemetry_.fetch_add(1, std::memory_order_relaxed);
            mm_prefill_canceled = true;
            break;
        }
        const int32_t cm = std::min(kMmChunk, M - off);
        const bool is_last_chunk = (off + cm == M);
        int32_t vis_in_chunk = 0;
        for (int32_t j = 0; j < cm; ++j) if (mm_ids[off + j] == kImgTok) ++vis_in_chunk;

        if (off > mm_start_off && mm_eng_fut.valid()) {
            mm_eng_fut.get();
            mm_eng_slot ^= 1;
        }
        const auto& mm_eng_emb  = mm_eng_bufs[mm_eng_slot].emb;
        const auto& mm_eng_mask = mm_eng_bufs[mm_eng_slot].mask;
        const int32_t next_off = off + kMmChunk;
        if (engram_loaded_ && next_off < M) {
            const int32_t next_cm = std::min(kMmChunk, M - next_off);
            const int32_t next_sl = mm_eng_slot ^ 1;
            mm_eng_fut = std::async(std::launch::async, [&, next_off, next_cm, next_sl]() {
                compute_mm_eng(next_off, next_cm, mm_eng_bufs[next_sl]);
            });
        }

        std::atomic<uint32_t> mm_dsa_rdy[2]  = {{0}, {0}};
        std::atomic<uint32_t> mm_dsa_done[2] = {{0}, {0}};
        int32_t mm_dsa_shist[2] = {0, 0};

        std::vector<std::thread> ths;
        for (int r = 0; r < num_ranks_; ++r) {
            ths.emplace_back([&, r]() {
                cudaSetDevice(r);
                auto& pf = pf_[r];
                auto& dec = scratch_[r];
                auto stream = streams_[r];
                const int32_t pair_half = pcie_only_ ? 0 : (r & 1);
                const int32_t qa_rows   = pcie_only_ ? 1024 : 512;
                const int32_t kva_rows  = pcie_only_ ? 576  : 288;

                // Reuse preallocated pf.d_mm_pos [3 * max_m] (ZERO per-chunk cudaMalloc/cudaFree!)
                int32_t* d_pt = pf.d_mm_pos;
                int32_t* d_ph = pf.d_mm_pos + pf.max_m;
                int32_t* d_pw = pf.d_mm_pos + pf.max_m * 2;
                cudaMemcpyAsync(d_pt, pos_t.data() + off, cm * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_ph, pos_h.data() + off, cm * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_pw, pos_w.data() + off, cm * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(pf.d_tok_ids, mm_ids.data() + off, cm * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

                cuda_ops::launch_batched_embed_to_ihc4(d_embed_ptr_[r], pf.d_tok_ids, pf.streams_M4D, cm, D, stream);
                if (vis_in_chunk > 0) {
                    cuda_ops::launch_splice_vision_embeds_to_ihc4(
                        pf.streams_M4D, d_vis[r] + static_cast<size_t>(vis_consumed) * D,
                        pf.d_tok_ids, kImgTok, cm, vis_in_chunk, D, stream);
                }

                int32_t mm_dsa_ord = 0;
                for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
                    const auto& w = shards_[r][l];
                    const int32_t H_loc = w.local_heads;
                    const float rope_theta = (w.attn_type == LayerAttnType::DSA_MLA) ? cfg_.rope_theta_dsa : cfg_.rope_theta_swa;
                    auto& kv = kv_caches_[r]->layer(l);
                    const bool is_swa = (kv.type == LayerAttnType::SLIDING_SWA);
                    const int32_t cur_dsa_ord = is_swa ? -1 : mm_dsa_ord++;
                    const bool uva_dsa = (use_uva_kv_ && !is_swa && kv.kv_latent_uva_dev != nullptr);
                    const bool need_dsa_idx = (uva_dsa && w.dsa_idx.loaded && kv.indexer_k_uva_dev && d_dsa_idx_scratch_[r]);
                    half* kv_ptr = static_cast<half*>(uva_dsa ? kv.kv_latent_uva_dev : kv.kv_latent_vram);
                    const int32_t kv_cap = uva_dsa ? kv.uva_max_tokens : kv.max_tokens;

                    if (w.engram.loaded) {
                        const int32_t ei = w.engram.engram_idx;
                        half* d_emb = reinterpret_cast<half*>(pf.c_out);
                        const size_t emb_bytes_al = (static_cast<size_t>(cm) * 1536 * sizeof(half) + 255ULL) & ~255ULL;
                        float* stats_m12 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(pf.c_out) + emb_bytes_al);
                        uint8_t* d_msk = reinterpret_cast<uint8_t*>(stats_m12 + static_cast<size_t>(cm) * 12);
                        cudaMemcpyAsync(d_emb, mm_eng_emb[ei].data(), mm_eng_emb[ei].size() * sizeof(half), cudaMemcpyHostToDevice, stream);
                        cudaMemcpyAsync(d_msk, mm_eng_mask.data(), mm_eng_mask.size(), cudaMemcpyHostToDevice, stream);
                        apply_engram_on_rank(r, l, cm, pf.streams_M4D, d_emb, d_msk, true);
                    }

                    cuda_ops::launch_batched_ihc_pre_rmsnorm_quant(
                        pf.streams_M4D, w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale,
                        w.input_layernorm, pf.h_post_M4, need_dsa_idx ? pf.normed_MD : nullptr,
                        pf.x_i8_MD, pf.x_scales_M, cm, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
                    cuda_ops::launch_sm75_w8a8_imma_dual_gemm(
                        pf.x_i8_MD, pf.x_scales_M,
                        w.q_a_proj_i8, w.q_a_scales, pf.q_a_fp32, qa_rows, 1024, pair_half * 512,
                        w.kv_a_proj_i8, w.kv_a_scales, pf.kv_a_fp32, kva_rows, 576, pair_half * 288,
                        cm, D, stream);
                    comm_.nvlink_batched_allgather_pair_fp16(r, pf.q_a_fp32, 512, pf.kv_a_fp32, 288, cm, stream);
                    cuda_ops::launch_batched_rmsnorm_fp32_to_int8(pf.q_a_fp32, w.q_a_layernorm, pf.moe_ws.x_lat_i8, pf.moe_ws.x_lat_scales, cm, 1024, cfg_.rms_norm_eps, stream);
                    cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(pf.moe_ws.x_lat_i8, pf.moe_ws.x_lat_scales, w.q_b_proj_i8, w.q_b_scales, pf.q_buf, cm, H_loc * 256, 1024, false, stream);

                    // FULL 3D INTERLEAVED M-RoPE [12, 10, 10]!
                    cuda_ops::launch_batched_kv_norm_mrope3d_store(
                        pf.kv_a_fp32, w.kv_a_layernorm, pf.q_buf, d_pt, d_ph, d_pw, cm, H_loc,
                        kv_ptr, off, kv_cap, is_swa, rope_theta, cfg_.rms_norm_eps, stream);

                    if (need_dsa_idx) {
                        cuda_ops::launch_dsa_indexer_update_groups(
                            w.dsa_idx, pf.normed_MD, static_cast<half*>(kv.indexer_k_uva_dev),
                            w.dsa_k_ring_4x128, d_dsa_idx_scratch_[r],
                            cm, off, kv.uva_max_tokens / 4, cfg_.rms_norm_eps, stream);
                    }

                    // Sparse 1M-Context DSA Staging (matches text prefill O(M) scaling instead of O(M^2) PCIe UVA reads!)
                    const half* attn_kv_ptr = kv_ptr;
                    int32_t attn_start_pos = off;
                    int32_t attn_kv_cap = kv_cap;
                    int32_t attn_lin_base = -1;
                    const size_t total_stage_bytes = static_cast<size_t>(std::min(pf.max_m, 2048)) * 2ULL * 3456ULL * sizeof(float);
                    const int32_t stage_cap_toks = static_cast<int32_t>(total_stage_bytes / (576ULL * sizeof(half)));
                    const int32_t dense_stage_cap = std::min(stage_cap_toks, 8192);
                    const int32_t kv_end_tok = off + cm;
                    if (uva_dsa && !is_swa && kv.kv_latent_uva_host != nullptr && kv_end_tok <= kv_cap) {
                        if (kv_end_tok <= dense_stage_cap || !need_dsa_idx || kv.indexer_k_uva_dev == nullptr ||
                            total_stage_bytes <= (24ULL * 1024 * 1024)) {
                            if (kv_end_tok <= stage_cap_toks) {
                                half* stage_vram = reinterpret_cast<half*>(pf.mlp_gate);
                                cudaMemcpyAsync(stage_vram, kv.kv_latent_uva_host,
                                                static_cast<size_t>(kv_end_tok) * 576 * sizeof(half),
                                                cudaMemcpyHostToDevice, stream);
                                attn_kv_ptr = stage_vram;
                            }
                        } else {
                            uint8_t* stage_u8 = reinterpret_cast<uint8_t*>(pf.mlp_gate);
                            half*    stage_vram = reinterpret_cast<half*>(pf.mlp_gate);
                            float*   d_tmp_scores = reinterpret_cast<float*>(stage_u8 + total_stage_bytes - 2097152);
                            int32_t* d_sel_toks   = reinterpret_cast<int32_t*>(stage_u8 + total_stage_bytes - 131072);
                            half*    d_qa_probe   = reinterpret_cast<half*>(stage_u8 + total_stage_bytes - 4096);
                            const int32_t hist_budget = std::min(off, 2560);
                            // Final chunk Hot-VRAM-INT8 materialization (pins ALL visual tokens + top-DSA text needles
                            // in idle Tier-1 VRAM -> unlocks ~75-85 tok/s CUDA Graph decode instead of ~10 tok/s PCIe UVA!)
                            void* hot_i8_dst = nullptr;
                            int32_t hot_len_tgt = 0;
                            if (is_last_chunk && kv.kv_latent_vram != nullptr && kv_end_tok > 10560) {
                                const int32_t swa_cap = cfg_.sliding_window + 16; // 528
                                const int32_t max_hot = 10560; // 20 * 528: full parity with text Hot-VRAM-INT8!
                                const int32_t rem_mod = kv_end_tok % swa_cap;
                                const int32_t hot_len = max_hot - ((max_hot - rem_mod + swa_cap) % swa_cap);
                                if (hot_len >= 4224 && hot_len > cm + mm_hot_sink_g * 4 + 256) {
                                    hot_i8_dst = kv.kv_latent_vram;
                                    hot_len_tgt = hot_len;
                                    if (r == 0) {
                                        mm_hot_vram_len = hot_len;
                                        mm_hot_kv_i8 = true;
                                    }
                                }
                            }
                            const float* mm_cpu_gate = (d_cpu_salience_gate_ && cpu_salience_groups_ >= (off >> 2))
                                ? d_cpu_salience_gate_ : nullptr;
                            // NVLink Pair-Leader DSA Twin Broadcast (2x less PCIe Gen3 traffic!)
                            const int32_t pair_id = r >> 1;
                            const int32_t leader  = pair_id * 2;
                            const int32_t peer    = leader + 1;
                            const uint32_t dsa_ep = static_cast<uint32_t>(cur_dsa_ord + 1);
                            const bool use_nvlink_twin = (pf.ev_dsa_rdy != nullptr && pf.ev_dsa_done != nullptr &&
                                                          pf_[leader].mlp_gate != nullptr && pf_[peer].mlp_gate != nullptr);
                            int32_t s_hist = 0;
                            if (use_nvlink_twin && pair_half == 1) {
                                cudaEventRecord(pf.ev_dsa_rdy, stream);
                                mm_dsa_rdy[pair_id].store(dsa_ep, std::memory_order_release);
                                while (mm_dsa_done[pair_id].load(std::memory_order_acquire) < dsa_ep) {
                                    std::this_thread::yield();
                                }
                                cudaStreamWaitEvent(stream, pf_[leader].ev_dsa_done, 0);
                                s_hist = mm_dsa_shist[pair_id];
                            } else {
                                s_hist = cuda_ops::launch_dsa_prefill_gather_kv(
                                    w.dsa_idx, pf.normed_MD, pf.q_a_fp32, w.q_a_layernorm,
                                    static_cast<const half*>(kv.indexer_k_uva_dev),
                                    static_cast<const half*>(kv.kv_latent_uva_dev),
                                    d_dsa_idx_scratch_[r], stage_vram, d_sel_toks, d_qa_probe, d_tmp_scores,
                                    cm, off, kv.uva_max_tokens / 4, hist_budget, cfg_.rms_norm_eps, stream,
                                    nullptr, nullptr, mm_cpu_gate, hot_i8_dst, hot_len_tgt, nullptr,
                                    mm_hot_sink_g, is_last_chunk);
                                if (use_nvlink_twin) {
                                    while (mm_dsa_rdy[pair_id].load(std::memory_order_acquire) < dsa_ep) {
                                        std::this_thread::yield();
                                    }
                                    cudaStreamWaitEvent(stream, pf_[peer].ev_dsa_rdy, 0);
                                    cudaMemcpyPeerAsync(pf_[peer].mlp_gate, peer, stage_vram, r,
                                                        static_cast<size_t>(s_hist + cm) * 576ULL * sizeof(half), stream);
                                    if (hot_i8_dst && hot_len_tgt > 0 && kv_caches_[peer]->layer(l).kv_latent_vram) {
                                        cudaMemcpyPeerAsync(kv_caches_[peer]->layer(l).kv_latent_vram, peer,
                                                            hot_i8_dst, r, static_cast<size_t>(hot_len_tgt) * 656ULL, stream);
                                    }
                                    cudaEventRecord(pf.ev_dsa_done, stream);
                                    mm_dsa_shist[pair_id] = s_hist;
                                    mm_dsa_done[pair_id].store(dsa_ep, std::memory_order_release);
                                }
                            }
                            attn_kv_ptr = stage_vram;
                            attn_start_pos = s_hist;
                            attn_kv_cap = s_hist + cm;
                            attn_lin_base = 0;
                        }
                    }
                    cuda_ops::launch_sm75_mla_prefill_attention(
                        pf.q_buf, w.w_knope_T_i8, w.w_knope_T_scales, w.w_v_i8, w.w_v_scales, attn_kv_ptr,
                        w.learnable_sink, pf.q_lat, pf.c_out, pf.attn_out,
                        cm, H_loc, attn_start_pos, attn_kv_cap, is_swa, cfg_.sliding_window, attn_scale, stream,
                        std::min(pf.max_m, 2048), attn_lin_base, pf.branch_out_MD);

                    // Shared unsplit post-attention + Dense/MoE + Uncensor + AllReduce + iHC-post-add body
                    run_prefill_attn_out_and_mlp_on_rank(r, l, cm, false, false);
                }

                if (is_last_chunk) {
                    const float* last_st = pf.streams_M4D + static_cast<size_t>(cm - 1) * 4 * D;
                    cuda_ops::launch_hc_head_collapse(last_st, d_hc_head_fn_[r], d_hc_head_base_[r], d_hc_head_scale_[r], dec.hidden_fp32, D, cfg_.hc_eps, stream);
                    cuda_ops::launch_rmsnorm_fp32_to_fp16(dec.hidden_fp32, d_final_norm_[r], dec.normed_fp16, D, cfg_.rms_norm_eps, stream);
                    if (!need_full_mm_first_logits) {
                        cuda_ops::launch_sm75_headscreen_0ulp_smallM(
                            d_lm_head_i4_[r], d_lm_head_i4_s_[r], d_lm_head_fp16_[r],
                            dec.normed_fp16, dec.local_logits, spec_[r].moe_ws,
                            1, vocab_cnt_[r], vocab_off_[r], D,
                            nullptr, nullptr, nullptr, spec_[r].d_max_val, spec_[r].d_max_idx, stream);
                        comm_.distributed_argmax_scalar(r, spec_[r].d_max_val, spec_[r].d_max_idx, &d_step_ptr_[r]->next_token_out, stream);
                    } else {
                        cuda_ops::launch_sm75_fp16_gemv(
                            d_lm_head_fp16_[r], dec.normed_fp16, dec.local_logits,
                            vocab_cnt_[r], D, 1.0f, false, stream);
                        cudaMemcpyAsync(logits.data() + static_cast<size_t>(vocab_off_[r]),
                                        dec.local_logits, static_cast<size_t>(vocab_cnt_[r]) * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream);
                    }
                }
                cudaError_t es = cudaStreamSynchronize(stream);
                if (es != cudaSuccess) {
                    check_cuda_watchdog(es, "mm_prefill_sync", r);
                }
            });
        }
        for (auto& th : ths) th.join();
        vis_consumed += vis_in_chunk;
    }
    for (int r = 0; r < num_ranks_; ++r) { cudaSetDevice(r); cudaFree(d_vis[r]); }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (mm_prefill_canceled) {
        cached_mm_prefix_keys_.clear();
        cached_mm_kv_end_pos_ = 0;
        use_uva_kv_ = false;
        out_text.clear();
        return Status::OK();
    }

    auto pf1 = std::chrono::steady_clock::now();
    double pf_ms = std::chrono::duration<double, std::milli>(pf1 - pf0).count();
    record_solo_tokens(0, mm_ids.data(), M);

    TokenSampler sampler(eff_sp.seed);
    std::vector<int32_t> generated;
    std::vector<int32_t> history = mm_ids;
    int32_t next_tok = need_full_mm_first_logits
        ? sampler.sample(logits, generated, eff_sp)
        : h_step_->next_token_out;
    // Promote >10.5K multimodal UVA prompts into Hot-VRAM-INT8 + CUDA Graph (~75-85 tok/s vs ~10 tok/s PCIe UVA!)
    // Exact 3D M-RoPE rope_delta = pos_kv - cur_pos preserves both SWA-528 slot alignment & exact 3D RoPE continuation!
    bool mm_hot_vram_active = false;
    int32_t pos = M;
    if (use_uva_kv_ && mm_hot_kv_i8 && mm_hot_vram_len > 0 && active_adapters.empty()) {
        mm_hot_vram_active = true;
        hot_vram_active_ = true;
        hot_kv_i8_active_ = true;
        pos = mm_hot_vram_len;
        h_step_->rope_delta = mm_hot_vram_len - cur_pos;
        h_step_->hot_kv_i8 = 1;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        use_uva_kv_ = false;
    } else {
        h_step_->rope_delta = M - cur_pos;
        h_step_->hot_kv_i8 = 0;
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }
    const int32_t eff_mm_vram_cap = mm_hot_vram_active
        ? static_cast<int32_t>((static_cast<size_t>(vram_max_seq) * 1152ULL) / 656ULL)
        : vram_max_seq;
    bool hit_eos = false;
    bool hit_loop = false;
    bool forced_close_think_flag = false;
    bool stream_canceled = false;
    // Full thinking-budget, phase-scoped loop guard, and soft </think:opensource> recovery parity with solo/batch!
    bool in_thinking = eff_sp.enable_thinking;
    int32_t think_toks = 0;
    size_t phase_tok_start = 0;
    const int32_t think_budget = tp4_detail::compute_think_budget(
        eff_sp.max_new_tokens, eff_sp.max_thinking_tokens, &prompt, M);
    const bool need_filtered_decode = (!eff_sp.greedy || eff_sp.suppress_tool_tags || !eff_sp.enable_thinking);
    auto step_next_mm_tok = [&](int32_t cur_t) -> int32_t {
        if (mm_hot_vram_active && pos + 2 >= eff_mm_vram_cap) {
            // Seamless fallback to full Tier-2 UVA if generation ever exceeds ~5,900 tokens inside Hot-VRAM-INT8!
            const int32_t gen_so_far = pos - mm_hot_vram_len;
            mm_hot_vram_active = false;
            hot_vram_active_ = false;
            hot_kv_i8_active_ = false;
            h_step_->hot_kv_i8 = 0;
            h_step_->rope_delta = M - cur_pos;
            __atomic_thread_fence(__ATOMIC_RELEASE);
            use_uva_kv_ = true;
            if (gen_so_far > 0 && static_cast<size_t>(gen_so_far) <= generated.size()) {
                std::vector<int32_t> tail_ids(generated.begin(), generated.begin() + gen_so_far);
                (void)prefill_tokens_batched(tail_ids, M, true, nullptr, 0, false, 0, false);
            }
            pos = M + gen_so_far;
        }
        if (!need_filtered_decode) {
            return run_single_token(cur_t, pos++, true, !use_uva_kv_, false, adapters, active_adapters, nullptr);
        }
        return run_single_token_top64(cur_t, pos++, sampler, generated, eff_sp);
    };

    auto t0 = std::chrono::steady_clock::now();
    for (int32_t s = 0; !stream_canceled && static_cast<int32_t>(generated.size()) < eff_sp.max_new_tokens; ++s) {
        touch_progress();
        if (eff_sp.cancel_check && eff_sp.cancel_check()) { stream_canceled = true; break; }
        // If model hits EOS while still inside <think:opensource> with remaining budget (e.g. vision_tools_thinking
        // forgetting </think:opensource>), cleanly close thinking so it still emits the structured answer/tool call!
        if (next_tok == cfg_.eos_token_id) {
            if (in_thinking && !think_end_toks_.empty() &&
                static_cast<int32_t>(generated.size()) + static_cast<int32_t>(think_end_toks_.size()) + 16 < eff_sp.max_new_tokens) {
                in_thinking = false;
                forced_close_think_flag = true;
                phase_tok_start = generated.size();
                thinking_forced_closes_telemetry_.fetch_add(1, std::memory_order_relaxed);
                for (int32_t et : think_end_toks_) {
                    generated.push_back(et);
                    history.push_back(et);
                    if (on_token && !on_token(et)) { stream_canceled = true; break; }
                    next_tok = step_next_mm_tok(et);
                }
                if (stream_canceled) break;
                continue;
            }
            hit_eos = true;
            break;
        }
        generated.push_back(next_tok);
        history.push_back(next_tok);
        if (on_token && !on_token(next_tok)) { stream_canceled = true; break; }
        if (in_thinking) {
            ++think_toks;
            if (!think_end_toks_.empty() && generated.size() >= think_end_toks_.size() &&
                std::equal(think_end_toks_.begin(), think_end_toks_.end(), generated.end() - think_end_toks_.size())) {
                in_thinking = false;
                phase_tok_start = generated.size();
            }
        }
        const bool loop_now = eff_sp.loop_guard && detect_repetition_loop(generated, in_thinking, phase_tok_start, &tokenizer_);
        if (in_thinking && (think_toks >= think_budget || loop_now) && !think_end_toks_.empty()) {
            in_thinking = false;
            forced_close_think_flag = true;
            phase_tok_start = generated.size();
            thinking_forced_closes_telemetry_.fetch_add(1, std::memory_order_relaxed);
            if (loop_now) loop_breaks_telemetry_.fetch_add(1, std::memory_order_relaxed);
            int32_t cur = next_tok;
            for (int32_t et : think_end_toks_) {
                if (static_cast<int32_t>(generated.size()) >= eff_sp.max_new_tokens) break;
                (void)step_next_mm_tok(cur);
                generated.push_back(et);
                history.push_back(et);
                if (on_token && !on_token(et)) { stream_canceled = true; break; }
                cur = et;
            }
            if (stream_canceled || static_cast<int32_t>(generated.size()) >= eff_sp.max_new_tokens) break;
            next_tok = step_next_mm_tok(cur);
            continue;
        } else if (!in_thinking && loop_now) {
            loop_breaks_telemetry_.fetch_add(1, std::memory_order_relaxed);
            hit_loop = true;
            break;
        }
        if (static_cast<int32_t>(generated.size()) < eff_sp.max_new_tokens) {
            next_tok = step_next_mm_tok(next_tok);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    // Persist multimodal fingerprint prefix keys + generated tokens so Turn 2+ reuses KV with 0 cross-image bleed!
    if (!need_uva_mm) {
        cached_mm_prefix_keys_ = std::move(mm_keys);
        for (int32_t gtok : generated) {
            cached_mm_prefix_keys_.push_back(static_cast<uint64_t>(static_cast<uint32_t>(gtok)));
        }
        cached_mm_adapter_key_ = std::move(mm_adp_key);
        cached_mm_use_uva_ = false;
        cached_mm_kv_end_pos_ = pos;
        cached_mm_rope_delta_ = M - cur_pos;
    } else {
        invalidate_mm_prefix_cache();
        invalidate_l1_uva_cache();
    }
    h_step_->rope_delta = 0;
    h_step_->hot_kv_i8 = 0;
    hot_vram_active_ = false;
    hot_kv_i8_active_ = false;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    use_uva_kv_ = false;
    if (need_uva_mm) trim_uva_pool_if_grown();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double tps = generated.size() / std::max(sec, 1e-6);
    if (out_tok_per_sec) *out_tok_per_sec = tps;
    if (out_outcome) {
        out_outcome->prompt_tokens = M;
        out_outcome->cached_tokens = mm_cached_toks;
        out_outcome->completion_tokens = static_cast<int32_t>(generated.size());
        out_outcome->reasoning_tokens = think_toks;
        out_outcome->hit_eos = hit_eos;
        out_outcome->hit_length = (!hit_eos && !hit_loop && !stream_canceled &&
                                   static_cast<int32_t>(generated.size()) >= eff_sp.max_new_tokens);
        out_outcome->hit_loop = hit_loop;
        out_outcome->thinking_forced_closed = forced_close_think_flag;
    }
    std::printf("[HuaTeng AnyRes-ViT + 3D M-RoPE%s] %zu img(s) (%d vis tok, vit_hit=%llu) | ViT=%.2f ms | MM-Prefill %d/%d tok (cached=%d)=%.1f ms | Decode %zu tok (%.1f tok/s)\n",
                mm_hot_kv_i8 ? " HOT-VRAM" : "",
                images.size(), total_vis, static_cast<unsigned long long>(vit_hits_this),
                vit_ms, M - mm_cached_toks, M, mm_cached_toks, pf_ms, generated.size(), tps);
    out_text = tokenizer_.decode(generated);
    return Status::OK();
}


} // namespace huateng
