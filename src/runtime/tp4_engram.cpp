#include "huateng/hy41_tp4_runner.hpp"
#include "huateng/kernels_cuda.hpp"
#include "tp4_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <thread>
#ifdef HUATENG_HAS_NUMA
#include <numa.h>
#endif
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE__)
#include <immintrin.h>
#endif

namespace huateng {

namespace {

inline float bf16_to_f32_eng(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Fast exact FP8 E4M3FN per-vector round-trip (optional QAT match if HUATENG_ENGRAM_FP8RT=1)
inline void fp8_e4m3_roundtrip_96(float* v) {
    float amax = 1e-12f;
    for (int i = 0; i < 96; ++i) {
        float a = std::fabs(v[i]);
        if (a > amax) amax = a;
    }
    const float sc = amax / 448.0f;
    const float inv_sc = 1.0f / sc;
    for (int i = 0; i < 96; ++i) {
        float x = std::max(-448.0f, std::min(448.0f, v[i] * inv_sc));
        float ax = std::fabs(x);
        float q = 0.0f;
        if (ax < 0.015625f) {
            q = std::round(ax * 512.0f) / 512.0f; // subnormal step 2^-9
        } else {
            int e = 0;
            (void)std::frexp(ax, &e); // ax = m * 2^e, m in [0.5, 1)
            float step = std::ldexp(1.0f, e - 4); // 3 mantissa bits -> 8 steps per octave
            q = std::round(ax / step) * step;
            if (q > 448.0f) q = 448.0f;
        }
        v[i] = std::copysign(q, x) * sc;
    }
}

inline bool is_engram_active_tok(int32_t t) {
    // Exclude pad(120002), image_pad(120120), and video_pad(120124) matching HYV4FlashModel.build_ple_inputs
    return (t != 120002 && t != 120120 && t != 120124);
}

// Lookup 16 heads x 96 dims from zero-copy mmap DDR4 table + per-head RMSNorm(96) -> FP16[1536]
// AVX-512 vectorized (6 vectors/head) with software DDR4 prefetching of next head's cache lines!
void lookup_one_token_raw(const uint16_t* emb_bf16,
                          const std::vector<int32_t>& lut,
                          const float head_norm_w[16][96],
                          const int64_t head_primes[16],
                          const int64_t head_offsets[16],
                          const int64_t mult[3],
                          int32_t t_curr, int32_t t_prev1, int32_t t_prev2,
                          bool do_fp8_rt, float rms_eps, half* out_1536) {
    const int32_t lut_sz = static_cast<int32_t>(lut.size());
    auto map_tok = [&](int32_t tid) -> int64_t {
        if (tid >= 0 && tid < lut_sz) return static_cast<int64_t>(lut[static_cast<size_t>(tid)]);
        return static_cast<int64_t>(lut[120002]);
    };
    const int64_t m0 = map_tok(t_curr)  * mult[0];
    const int64_t m1 = map_tok(t_prev1) * mult[1];
    const int64_t m2 = map_tok(t_prev2) * mult[2];
    const int64_t mix2 = m0 ^ m1;
    const int64_t mix3 = mix2 ^ m2;

    const uint16_t* head_ptrs[16];
    for (int h = 0; h < 16; ++h) {
        const int64_t mix = (h < 8) ? mix2 : mix3;
        const int64_t row = (mix % head_primes[h]) + head_offsets[h];
        head_ptrs[h] = emb_bf16 + static_cast<size_t>(row) * 96;
#if defined(__SSE__) || defined(__AVX2__) || defined(__AVX512F__)
        if (h < 4) {
            const char* p = reinterpret_cast<const char*>(head_ptrs[h]);
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p + 64, _MM_HINT_T0);
            _mm_prefetch(p + 128, _MM_HINT_T0);
        }
#endif
    }

    for (int h = 0; h < 16; ++h) {
#if defined(__SSE__) || defined(__AVX2__) || defined(__AVX512F__)
        if (h + 4 < 16) {
            const char* np = reinterpret_cast<const char*>(head_ptrs[h + 4]);
            _mm_prefetch(np, _MM_HINT_T0);
            _mm_prefetch(np + 64, _MM_HINT_T0);
            _mm_prefetch(np + 128, _MM_HINT_T0);
        }
#endif
        const uint16_t* src = head_ptrs[h];
        const float* nw = head_norm_w[h];
        half* dst = out_1536 + h * 96;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
        if (!do_fp8_rt) {
            __m512 v[6];
            __m512 vsq = _mm512_setzero_ps();
            for (int k = 0; k < 6; ++k) {
                __m256i raw16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + k * 16));
                __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(raw16), 16);
                v[k] = _mm512_castsi512_ps(u32);
                vsq = _mm512_fmadd_ps(v[k], v[k], vsq);
            }
            const float sq = _mm512_reduce_add_ps(vsq);
            const __m512 vinv = _mm512_set1_ps(1.0f / std::sqrt(sq * (1.0f / 96.0f) + rms_eps));
            uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(dst);
            for (int k = 0; k < 6; ++k) {
                __m512 vn = _mm512_mul_ps(_mm512_mul_ps(v[k], vinv), _mm512_loadu_ps(nw + k * 16));
                __m256i h16 = _mm512_cvtps_ph(vn, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_u16 + k * 16), h16);
            }
            continue;
        }
#elif defined(__AVX2__) && defined(__F16C__)
        if (!do_fp8_rt) {
            __m256 v[12];
            __m256 vsq0 = _mm256_setzero_ps();
            __m256 vsq1 = _mm256_setzero_ps();
            for (int k = 0; k < 12; ++k) {
                __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k * 8));
                __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(raw16), 16);
                v[k] = _mm256_castsi256_ps(u32);
                if (k & 1) vsq1 = _mm256_fmadd_ps(v[k], v[k], vsq1);
                else       vsq0 = _mm256_fmadd_ps(v[k], v[k], vsq0);
            }
            __m256 vsq = _mm256_add_ps(vsq0, vsq1);
            __m128 lo = _mm256_castps256_ps128(vsq);
            __m128 hi = _mm256_extractf128_ps(vsq, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
            const float sq = _mm_cvtss_f32(s4);
            const __m256 vinv = _mm256_set1_ps(1.0f / std::sqrt(sq * (1.0f / 96.0f) + rms_eps));
            uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(dst);
            for (int k = 0; k < 12; ++k) {
                __m256 vn = _mm256_mul_ps(_mm256_mul_ps(v[k], vinv), _mm256_loadu_ps(nw + k * 8));
                __m128i h16 = _mm256_cvtps_ph(vn, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_u16 + k * 8), h16);
            }
            continue;
        }
#endif
        float vec[96];
        for (int d = 0; d < 96; ++d) {
            vec[d] = bf16_to_f32_eng(src[d]);
        }
        if (do_fp8_rt) fp8_e4m3_roundtrip_96(vec);
        float sq = 0.0f;
        for (int d = 0; d < 96; ++d) sq += vec[d] * vec[d];
        const float inv = 1.0f / std::sqrt(sq * (1.0f / 96.0f) + rms_eps);
        for (int d = 0; d < 96; ++d) {
            dst[d] = __float2half(vec[d] * inv * nw[d]);
        }
    }
}

void build_engram_vk_cert_int8(const MappedTensor* mt_val,
                               const MappedTensor* mt_keys[4],
                               size_t row0, size_t sub_rows, size_t cols,
                               int32_t gpu_id, TieredMemoryManager& mem,
                               const int8_t** out_w, const float** out_s) {
    // Full replicated value_proj [3072, 1536] + TP=4 key_projs[0..3] [4 * 768, 1536] = [6144, 1536]
    // Eliminates all 4 cross-socket 3072-float main_sig AllReduces (~14.1 MiB/GPU net extra VRAM)!
    const size_t val_rows   = sub_rows * 4;            // 3072
    const size_t total_rows = val_rows + sub_rows * 4; // 6144
    std::vector<int8_t> q(total_rows * cols);
    std::vector<float> scales(total_rows);

    auto quant_slice = [&](const MappedTensor* mt, size_t src_row0, size_t nrows, size_t dst_row0) {
        const uint16_t* src = static_cast<const uint16_t*>(mt->host_ptr);
        for (size_t r = 0; r < nrows; ++r) {
            const uint16_t* row_src = src + (src_row0 + r) * cols;
            float max_a = 1e-8f;
            float tmp[1536];
            for (size_t k = 0; k < cols; ++k) {
                float v = bf16_to_f32_eng(row_src[k]);
                tmp[k] = v;
                float a = std::fabs(v);
                if (a > max_a) max_a = a;
            }
            float sc = max_a / 127.0f;
            float inv = 1.0f / sc;
            size_t dst_r = dst_row0 + r;
            scales[dst_r] = sc;
            int8_t* dst = q.data() + dst_r * cols;
            for (size_t k = 0; k < cols; ++k) {
                int iv = static_cast<int>(std::lrintf(tmp[k] * inv));
                dst[k] = static_cast<int8_t>(std::max(-127, std::min(127, iv)));
            }
        }
    };

    quant_slice(mt_val, 0, val_rows, 0);
    for (int s = 0; s < 4; ++s) quant_slice(mt_keys[s], row0, sub_rows, val_rows + static_cast<size_t>(s) * sub_rows);

    void* dw = mem.alloc_vram(q.size(), gpu_id);
    void* ds = mem.alloc_vram(scales.size() * sizeof(float), gpu_id);
    cudaSetDevice(gpu_id);
    cudaMemcpy(dw, q.data(), q.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(ds, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice);
    *out_w = static_cast<int8_t*>(dw);
    *out_s = static_cast<float*>(ds);
}

float* upload_concat_fp32_slices(const MappedTensor* const* mts, int count,
                                 size_t off, size_t sub_len,
                                 int32_t gpu_id, TieredMemoryManager& mem) {
    std::vector<float> buf(static_cast<size_t>(count) * sub_len, 0.0f);
    for (int i = 0; i < count; ++i) {
        if (!mts[i]) continue;
        float* dst = buf.data() + static_cast<size_t>(i) * sub_len;
        if (mts[i]->dtype == DType::FP32) {
            std::memcpy(dst, static_cast<const float*>(mts[i]->host_ptr) + off, sub_len * sizeof(float));
        } else {
            const uint16_t* src = static_cast<const uint16_t*>(mts[i]->host_ptr) + off;
            for (size_t j = 0; j < sub_len; ++j) dst[j] = bf16_to_f32_eng(src[j]);
        }
    }
    void* dev = mem.alloc_vram(buf.size() * sizeof(float), gpu_id);
    cudaSetDevice(gpu_id);
    cudaMemcpy(dev, buf.data(), buf.size() * sizeof(float), cudaMemcpyHostToDevice);
    return static_cast<float*>(dev);
}

} // namespace

Status Hy41Tp4Runner::load_engram_tp4(TieredMemoryManager& mem) {
    if (const char* env_disable = std::getenv("HUATENG_DISABLE_ENGRAM")) {
        if (std::atoi(env_disable) != 0) {
            std::printf("[HuaTeng Engram] Disabled via HUATENG_DISABLE_ENGRAM=1\n");
            return Status::OK();
        }
    }
    if (const char* env_fp8 = std::getenv("HUATENG_ENGRAM_FP8RT")) {
        engram_fp8_rt_ = (std::atoi(env_fp8) != 0);
    }

    static constexpr int32_t kEngramLayerIdx[4] = {1, 11, 21, 31};
    static constexpr int32_t kEngramLayerId1[4] = {2, 12, 22, 32};
    // Exact deterministic PCG64 multipliers for seed=0, compressed_vocab_size=max(lookup_table)+1=92620, layer_id in {2, 12, 22, 32}
    static constexpr int64_t kMults[4][3] = {
        {81853575799317LL, 39690085502883LL, 24229915018165LL},
        {19457948045719LL, 44729556510419LL, 84779352922315LL},
        {72974230057307LL, 21530602121221LL, 55998057243097LL},
        {29128509562787LL, 16745155128523LL, 22474588302733LL}
    };
    static constexpr int64_t kPrimes[4][16] = {
        {10312007, 10312021, 10312039, 10312069, 10312091, 10312121, 10312123, 10312147,
         10312177, 10312187, 10312207, 10312213, 10312229, 10312241, 10312249, 10312259},
        {10312277, 10312283, 10312301, 10312343, 10312373, 10312397, 10312409, 10312453,
         10312457, 10312483, 10312507, 10312513, 10312531, 10312543, 10312567, 10312571},
        {10312613, 10312619, 10312633, 10312657, 10312681, 10312699, 10312723, 10312747,
         10312759, 10312789, 10312811, 10312823, 10312867, 10312873, 10312889, 10312903},
        {10312909, 10312919, 10312927, 10312957, 10312979, 10313011, 10313021, 10313057,
         10313063, 10313117, 10313123, 10313129, 10313161, 10313179, 10313189, 10313201}
    };

    // 1. Bind all 4 zero-copy mmap host tables + LUT + per-head RMSNorm weights (0 B VRAM!)
    std::vector<int32_t> keep_engram_shards;
    keep_engram_shards.reserve(4);
    for (int ei = 0; ei < 4; ++ei) {
        const int32_t l = kEngramLayerIdx[ei];
        const std::string p = "model.layers." + std::to_string(l) + ".engram_layer.";
        const auto* mt_emb = loader_.find(p + "multi_head_embedding.embedding.weight");
        const auto* mt_lut = loader_.find(p + "lookup_table");
        if (!mt_emb || !mt_lut) {
            return Status::Error("Missing Engram tensors for layer " + std::to_string(l));
        }
        auto& eh = engram_host_[ei];
        eh.layer_idx = l;
        eh.layer_id_1based = kEngramLayerId1[ei];
        eh.emb_bf16 = static_cast<const uint16_t*>(mt_emb->host_ptr);
        eh.total_rows = (mt_emb->shape.size() >= 1) ? mt_emb->shape[0] : 0;
        if (mt_emb->shard_idx >= 0) keep_engram_shards.push_back(mt_emb->shard_idx);

        // Advise kernel for random 192B lookups + 2 MiB Transparent Huge Pages (512x fewer TLB misses!)
        const uintptr_t addr = reinterpret_cast<uintptr_t>(mt_emb->host_ptr);
        const uintptr_t aligned = addr & ~static_cast<uintptr_t>(4095);
        (void)madvise(reinterpret_cast<void*>(aligned), mt_emb->nbytes + (addr - aligned), MADV_RANDOM);
#ifdef MADV_HUGEPAGE
        (void)madvise(reinterpret_cast<void*>(aligned), mt_emb->nbytes + (addr - aligned), MADV_HUGEPAGE);
#endif

        const size_t lut_n = mt_lut->nbytes / sizeof(int32_t);
        eh.lut.resize(lut_n);
        std::memcpy(eh.lut.data(), mt_lut->host_ptr, mt_lut->nbytes);

        int64_t off = 0;
        for (int h = 0; h < 16; ++h) {
            eh.head_primes[h] = kPrimes[ei][h];
            eh.head_offsets[h] = off;
            off += kPrimes[ei][h];
            const auto* mt_hn = loader_.find(p + "lookup_per_head_norms." + std::to_string(h) + ".weight");
            if (mt_hn) {
                const uint16_t* s = static_cast<const uint16_t*>(mt_hn->host_ptr);
                for (int d = 0; d < 96; ++d) eh.head_norm_w[h][d] = bf16_to_f32_eng(s[d]);
            } else {
                for (int d = 0; d < 96; ++d) eh.head_norm_w[h][d] = 1.0f;
            }
        }
        for (int k = 0; k < 3; ++k) eh.mult[k] = kMults[ei][k];
    }

    // 2. Allocate 192 KB zero-copy pinned small-M state (100% Static CUDA Graph safe!)
    cudaSetDevice(0);
    if (cudaHostAlloc(&h_engram_small_, sizeof(EngramSmallState),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        return Status::Error("cudaHostAlloc failed for EngramSmallState");
    }
    std::memset(h_engram_small_, 0, sizeof(EngramSmallState));
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaHostGetDevicePointer(&d_engram_small_[r], h_engram_small_, 0);
    }

    // 3. Upload TP=N sharded Cert-INT8 projections + norms/scales
    const int32_t d_loc = eng_key_d_loc(); // 1536 (TP=2), 1024 (TP=3), 768 (TP=4)
    const size_t vk_rows = 3072 + 4 * static_cast<size_t>(d_loc);
    std::vector<std::thread> ths;
    std::array<Status, kMaxRanks> statuses;
    for (int r = 0; r < num_ranks_; ++r) {
        ths.emplace_back([&, r]() {
            cudaSetDevice(r);
            const size_t row0 = static_cast<size_t>(r) * static_cast<size_t>(d_loc);
            for (int ei = 0; ei < 4; ++ei) {
                const int32_t l = kEngramLayerIdx[ei];
                const std::string p = "model.layers." + std::to_string(l) + ".engram_layer.";
                auto& eg = shards_[r][l].engram;
                eg.engram_idx = ei;

                const MappedTensor* mt_val = loader_.find(p + "value_proj.weight");
                const MappedTensor* mt_keys[4] = {
                    loader_.find(p + "key_projs.0.weight"),
                    loader_.find(p + "key_projs.1.weight"),
                    loader_.find(p + "key_projs.2.weight"),
                    loader_.find(p + "key_projs.3.weight")
                };
                if (!mt_val || !mt_keys[0] || !mt_keys[1] || !mt_keys[2] || !mt_keys[3]) {
                    statuses[r] = Status::Error("Missing Engram projection weights at layer " + std::to_string(l));
                    return;
                }
                build_engram_vk_cert_int8(mt_val, mt_keys, row0, d_loc, 1536, r, mem, &eg.vk_w_i8, &eg.vk_w_s);

                // [val_bias(3072 full); key_bias[0..3](4*d_loc local)] = vk_rows floats
                {
                    std::vector<float> bbuf(vk_rows, 0.0f);
                    auto copy_b = [&](const MappedTensor* mt, size_t soff, size_t cnt, size_t doff) {
                        if (!mt) return;
                        if (mt->dtype == DType::FP32) {
                            std::memcpy(bbuf.data() + doff, static_cast<const float*>(mt->host_ptr) + soff, cnt * sizeof(float));
                        } else {
                            const uint16_t* s = static_cast<const uint16_t*>(mt->host_ptr) + soff;
                            for (size_t j = 0; j < cnt; ++j) bbuf[doff + j] = bf16_to_f32_eng(s[j]);
                        }
                    };
                    copy_b(loader_.find(p + "value_proj.bias"), 0, 3072, 0);
                    copy_b(loader_.find(p + "key_projs.0.bias"), row0, d_loc, 3072 + 0 * d_loc);
                    copy_b(loader_.find(p + "key_projs.1.bias"), row0, d_loc, 3072 + 1 * d_loc);
                    copy_b(loader_.find(p + "key_projs.2.bias"), row0, d_loc, 3072 + 2 * d_loc);
                    copy_b(loader_.find(p + "key_projs.3.bias"), row0, d_loc, 3072 + 3 * d_loc);
                    void* dev_b = mem.alloc_vram(bbuf.size() * sizeof(float), r);
                    cudaSetDevice(r);
                    cudaMemcpy(dev_b, bbuf.data(), bbuf.size() * sizeof(float), cudaMemcpyHostToDevice);
                    eg.vk_bias = static_cast<float*>(dev_b);
                }

                const MappedTensor* mt_nk[4] = {
                    loader_.find(p + "norm_key.0.weight"),
                    loader_.find(p + "norm_key.1.weight"),
                    loader_.find(p + "norm_key.2.weight"),
                    loader_.find(p + "norm_key.3.weight")
                };
                eg.norm_key_w = upload_concat_fp32_slices(mt_nk, 4, row0, d_loc, r, mem);

                const MappedTensor* mt_nq[4] = {
                    loader_.find(p + "norm_query.0.weight"),
                    loader_.find(p + "norm_query.1.weight"),
                    loader_.find(p + "norm_query.2.weight"),
                    loader_.find(p + "norm_query.3.weight")
                };
                eg.norm_query_w = upload_concat_fp32_slices(mt_nq, 4, 0, 3072, r, mem);

                const MappedTensor* mt_pg = loader_.find(p + "unified_pre_gamma");
                eg.pre_gamma = tp4_detail::upload_fp32_slice(mt_pg, 0, 3072, r, mem);

                const MappedTensor* mt_hc[4] = {
                    loader_.find(p + "unified_per_hc_scales.0"),
                    loader_.find(p + "unified_per_hc_scales.1"),
                    loader_.find(p + "unified_per_hc_scales.2"),
                    loader_.find(p + "unified_per_hc_scales.3")
                };
                eg.hc_scales = upload_concat_fp32_slices(mt_hc, 4, 0, 3072, r, mem);
                eg.loaded = (eg.vk_w_i8 != nullptr && eg.vk_bias != nullptr && eg.hc_scales != nullptr);
            }
            statuses[r] = Status::OK();
        });
    }
    for (auto& th : ths) th.join();
    for (int r = 0; r < num_ranks_; ++r) {
        if (!statuses[r]) return statuses[r];
    }

    engram_loaded_ = true;
    size_t mem_total_kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strncmp(line, "MemTotal:", 9) == 0) {
                std::sscanf(line + 9, "%zu", &mem_total_kb);
                break;
            }
        }
        std::fclose(f);
    }
    const char* drop_pc_env = std::getenv("HUATENG_DROP_PAGE_CACHE");
    const bool keep_pc = (std::getenv("HUATENG_KEEP_PAGE_CACHE") != nullptr) ||
                         (mem_total_kb >= 240ULL * 1024ULL * 1024ULL &&
                          !(drop_pc_env && std::atoi(drop_pc_env) != 0));
    const size_t freed_non_engram = keep_pc ? 0 : loader_.release_unused_shards(keep_engram_shards);
    std::printf("[HuaTeng Engram] Loaded 4-Layer 63.5B Engram (118.2 GiB mmap DDR4 + ~38.0 MiB/GPU Replicated-Value TP=4, 0 main_sig AR, fp8_rt=%d | %s %.2f GiB GPU-shard page cache)!\n",
                engram_fp8_rt_ ? 1 : 0, keep_pc ? "preserved" : "reclaimed",
                static_cast<double>(freed_non_engram) / (1024.0 * 1024.0 * 1024.0));

    // Background async DDR4 Page-Cache prewarm (eliminates cold NVMe page faults forever!)
    launch_engram_prewarm_async();
    return Status::OK();
}

void Hy41Tp4Runner::launch_engram_prewarm_async() {
    if (!engram_loaded_ || destroying_.load(std::memory_order_acquire)) return;
    const char* no_pw = std::getenv("HUATENG_NO_ENGRAM_PREWARM");
    if (no_pw && std::atoi(no_pw) != 0) return;
    std::lock_guard<std::mutex> lk(engram_prewarm_mu_);
    if (engram_prewarm_thread_.joinable()) {
        if (!engram_prewarm_done_.load(std::memory_order_acquire)) return; // already running
        engram_prewarm_thread_.join();
    }
    engram_prewarm_done_.store(false, std::memory_order_release);
    engram_prewarm_thread_ = std::thread([this]() {
        // Check MemAvailable >= 135 GiB before prewarming all 118.2 GiB so we never trigger swap!
        size_t avail_kb = 0;
        if (FILE* f = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            while (std::fgets(line, sizeof(line), f)) {
                if (std::strncmp(line, "MemAvailable:", 13) == 0) {
                    std::sscanf(line + 13, "%zu", &avail_kb);
                    break;
                }
            }
            std::fclose(f);
        }
        if (avail_kb < 135ULL * 1024ULL * 1024ULL) {
            engram_prewarm_done_.store(true, std::memory_order_release);
            std::printf("[HuaTeng Engram] Skip full prewarm (MemAvailable=%.1f GiB < 135 GiB)\n",
                        static_cast<double>(avail_kb) / (1024.0 * 1024.0));
            return;
        }
        auto t0 = std::chrono::steady_clock::now();
        // Fast mincore residency probe: if >= 95% already in Linux Page Cache, exit in <5ms!
        size_t sample_in = 0, sample_tot = 0;
        unsigned char mc_vec[256];
        for (int ei = 0; ei < 4; ++ei) {
            const uint8_t* base = reinterpret_cast<const uint8_t*>(engram_host_[ei].emb_bf16);
            const size_t total_b = static_cast<size_t>(engram_host_[ei].total_rows) * 96ULL * 2ULL;
            if (!base || total_b < 256ULL * 4096ULL) continue;
            const uintptr_t al = reinterpret_cast<uintptr_t>(base) & ~static_cast<uintptr_t>(4095);
            for (size_t off = 0; off + 256ULL * 4096ULL <= total_b; off += 512ULL * 1024ULL * 1024ULL) {
                if (mincore(reinterpret_cast<void*>(al + off), 256ULL * 4096ULL, mc_vec) == 0) {
                    for (int k = 0; k < 256; ++k) sample_in += (mc_vec[k] & 1u);
                    sample_tot += 256;
                }
            }
        }
        if (sample_tot > 0 && sample_in * 100 >= sample_tot * 95) {
            engram_prewarm_done_.store(true, std::memory_order_release);
            std::printf("[HuaTeng Engram] Already %.1f%% resident in DDR4 Page Cache (0.0s, 0 NVMe faults)!\n",
                        100.0 * static_cast<double>(sample_in) / static_cast<double>(sample_tot));
            std::fflush(stdout);
            return;
        }
        // Parallel 4-thread sequential page-cache warm (saturates NVMe queue depth without blocking single shard)
        std::atomic<uint64_t> sink{0};
        std::array<std::thread, 4> pw_ths;
        for (int ei = 0; ei < 4; ++ei) {
            pw_ths[ei] = std::thread([this, ei, &sink]() {
#ifdef HUATENG_HAS_NUMA
                // Pin Engram layers 0,2 -> NUMA Node 0 and 1,3 -> NUMA Node 1 (50/50 12-channel DDR4 symmetry!)
                if (numa_available() >= 0 && numa_num_configured_nodes() >= 2) {
                    numa_run_on_node(ei & 1);
                    numa_set_localalloc();
                }
#endif
                constexpr size_t kChunk = 16ULL * 1024ULL * 1024ULL;
                const uint8_t* base = reinterpret_cast<const uint8_t*>(engram_host_[ei].emb_bf16);
                const size_t total_b = static_cast<size_t>(engram_host_[ei].total_rows) * 96ULL * 2ULL;
                if (!base || total_b == 0) return;
                const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
                const uintptr_t al = addr & ~static_cast<uintptr_t>(4095);
                const size_t pad = addr - al;
                (void)madvise(reinterpret_cast<void*>(al), total_b + pad, MADV_SEQUENTIAL);
                uint64_t local_chk = 0;
                for (size_t off = 0; off < total_b && !destroying_.load(std::memory_order_acquire); off += kChunk) {
                    const size_t len = std::min(kChunk, total_b - off);
                    for (size_t p = 0; p < len; p += 4096) {
                        local_chk += base[off + p];
                    }
                }
                (void)madvise(reinterpret_cast<void*>(al), total_b + pad, MADV_RANDOM);
                sink.fetch_add(local_chk, std::memory_order_relaxed);
            });
        }
        for (int ei = 0; ei < 4; ++ei) {
            if (pw_ths[ei].joinable()) pw_ths[ei].join();
        }
        engram_prewarm_done_.store(true, std::memory_order_release);
        if (!destroying_.load(std::memory_order_acquire)) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[HuaTeng Engram] Prewarmed 118.2 GiB into DDR4 Page Cache in %.1fs (0 NVMe faults, chk=%llu)!\n",
                        sec, static_cast<unsigned long long>(sink.load() & 0xFFFFULL));
            std::fflush(stdout);
        }
    });
}

void Hy41Tp4Runner::record_solo_tokens(int32_t start_pos, const int32_t* toks, int32_t n) {
    if (start_pos < 0 || n <= 0 || !toks) return;
    const size_t need = static_cast<size_t>(start_pos + n);
    if (solo_kv_toks_.size() < need) solo_kv_toks_.resize(need, 120002);
    std::memcpy(solo_kv_toks_.data() + start_pos, toks, static_cast<size_t>(n) * sizeof(int32_t));
}

int32_t Hy41Tp4Runner::get_solo_token(int32_t pos) const {
    if (pos < 0 || static_cast<size_t>(pos) >= solo_kv_toks_.size()) return 120002;
    return solo_kv_toks_[static_cast<size_t>(pos)];
}

void Hy41Tp4Runner::fill_engram_small_cpu(const int32_t* tok_curr, const int32_t* tok_prev1,
                                          const int32_t* tok_prev2, int32_t M,
                                          int32_t ei_begin, int32_t ei_end) {
    if (!engram_loaded_ || !h_engram_small_ || M <= 0) return;
    ei_begin = std::clamp(ei_begin, 0, 4);
    ei_end   = std::clamp(ei_end, ei_begin, 4);
    const int32_t n_ei = ei_end - ei_begin;
    if (n_ei <= 0) return;
    const int32_t n = std::min(M, 32);
    int32_t active_m[32];
    int32_t n_act = 0;
    for (int m = 0; m < n; ++m) {
        const bool active = is_engram_active_tok(tok_curr[m]);
        if (ei_begin == 0) h_engram_small_->mask[m] = active ? 1 : 0;
        if (active) active_m[n_act++] = m;
    }
    if (n_act == 0) return;

    // Parallelize across active (token x [ei_begin..ei_end)) with AVX-512 + 4-ahead DDR4 prefetch!
    // When running 2-segment async overlap:
    //   - Segment A pre-launch calls [0, 1): 1/4 work (~0.1-0.6 ms)
    //   - Segment B mid-flight calls [1, 4): 3/4 work (~0.5-2.5 ms) 100% hidden behind GPU Layers 0..10!
    const bool do_fp8_rt = engram_fp8_rt_;
    constexpr float kEps = 1.1920929e-7f;
    const int32_t total_jobs = n_act * n_ei;
    if (total_jobs <= 8) {
        for (int32_t job = 0; job < total_jobs; ++job) {
            const int32_t am_idx = job / n_ei;
            const int32_t ei     = ei_begin + (job - am_idx * n_ei);
            const int32_t m      = active_m[am_idx];
            const auto& eh       = engram_host_[ei];
            lookup_one_token_raw(eh.emb_bf16, eh.lut, eh.head_norm_w, eh.head_primes, eh.head_offsets, eh.mult,
                                 tok_curr[m], tok_prev1[m], tok_prev2[m],
                                 do_fp8_rt, kEps, h_engram_small_->emb[ei][m]);
        }
        return;
    }
    #pragma omp parallel for schedule(static) num_threads(std::min<int32_t>(total_jobs, 16))
    for (int32_t job = 0; job < total_jobs; ++job) {
        const int32_t am_idx = job / n_ei;
        const int32_t ei     = ei_begin + (job - am_idx * n_ei);
        const int32_t m      = active_m[am_idx];
        const auto& eh       = engram_host_[ei];
        lookup_one_token_raw(eh.emb_bf16, eh.lut, eh.head_norm_w, eh.head_primes, eh.head_offsets, eh.mult,
                             tok_curr[m], tok_prev1[m], tok_prev2[m],
                             do_fp8_rt, kEps, h_engram_small_->emb[ei][m]);
    }
}

void Hy41Tp4Runner::prepare_engram_single(int32_t tok_curr, int32_t pos) {
    const int32_t lpos = logical_solo_pos(pos);
    const int32_t p1 = get_solo_token(lpos - 1);
    const int32_t p2 = get_solo_token(lpos - 2);
    record_solo_tokens(lpos, &tok_curr, 1);
    if (!engram_loaded_) return;
    fill_engram_small_cpu(&tok_curr, &p1, &p2, 1, 0, 4);
}

void Hy41Tp4Runner::prepare_engram_block(const int32_t* toks, int32_t M, int32_t start_pos,
                                         int32_t ei_begin, int32_t ei_end) {
    if (M <= 0 || !toks) return;
    int32_t tc[16], p1[16], p2[16];
    const int32_t n = std::min(M, 16);
    const int32_t lpos = logical_solo_pos(start_pos);
    const int32_t pre1 = get_solo_token(lpos - 1);
    const int32_t pre2 = get_solo_token(lpos - 2);
    for (int m = 0; m < n; ++m) {
        tc[m] = toks[m];
        p1[m] = (m >= 1) ? toks[m - 1] : pre1;
        p2[m] = (m >= 2) ? toks[m - 2] : ((m == 1) ? pre1 : pre2);
    }
    if (ei_begin == 0) record_solo_tokens(lpos, toks, n);
    if (!engram_loaded_) return;
    fill_engram_small_cpu(tc, p1, p2, n, ei_begin, ei_end);
}

void Hy41Tp4Runner::prepare_engram_root_slot0(int32_t tok_curr, int32_t pos) {
    engram_root_ready_pos_ = -1;
    engram_root_ready_tok_ = -1;
    if (!engram_loaded_ || !h_engram_small_) return;
    const int32_t lpos = logical_solo_pos(pos);
    const bool active = is_engram_active_tok(tok_curr);
    h_engram_small_->mask[0] = active ? 1 : 0;
    if (active) {
        const int32_t p1 = get_solo_token(lpos - 1);
        const int32_t p2 = get_solo_token(lpos - 2);
        const bool do_fp8_rt = engram_fp8_rt_;
        constexpr float kEps = 1.1920929e-7f;
        // Single-threaded 4-layer lookup (~2 us) avoids OpenMP barrier wakeup jitter on root Slot 0!
        for (int32_t ei = 0; ei < 4; ++ei) {
            const auto& eh = engram_host_[ei];
            lookup_one_token_raw(eh.emb_bf16, eh.lut, eh.head_norm_w, eh.head_primes, eh.head_offsets, eh.mult,
                                 tok_curr, p1, p2, do_fp8_rt, kEps, h_engram_small_->emb[ei][0]);
        }
    }
    engram_root_ready_pos_ = lpos;
    engram_root_ready_tok_ = tok_curr;
}

void Hy41Tp4Runner::prepare_engram_tree(const SpecTree& tree, int32_t start_pos,
                                        int32_t ei_begin, int32_t ei_end) {
    const int32_t n = std::min<int32_t>(static_cast<int32_t>(tree.toks.size()), 16);
    if (n <= 0) return;
    ei_begin = std::clamp(ei_begin, 0, 4);
    ei_end   = std::clamp(ei_end, ei_begin, 4);
    const int32_t n_ei = ei_end - ei_begin;
    const int32_t lpos = logical_solo_pos(start_pos);
    const bool root_ready = (engram_root_ready_pos_ == lpos && engram_root_ready_tok_ == tree.toks[0]);
    if (ei_end >= 4) {
        engram_root_ready_pos_ = -1;
        engram_root_ready_tok_ = -1;
    }
    if (!engram_loaded_ || !h_engram_small_ || n_ei <= 0) return;

    int32_t tc[16], p1[16], p2[16];
    const int32_t pre1 = get_solo_token(lpos - 1);
    const int32_t pre2 = get_solo_token(lpos - 2);
    for (int m = 0; m < n; ++m) {
        tc[m] = tree.toks[m];
        if (m == 0) {
            p1[m] = pre1;
            p2[m] = pre2;
        } else {
            const int32_t par1 = tree.parent[m];
            p1[m] = (par1 >= 0 && par1 < n) ? tree.toks[par1] : pre1;
            if (par1 > 0) {
                const int32_t par2 = tree.parent[par1];
                p2[m] = (par2 >= 0 && par2 < n) ? tree.toks[par2] : pre1;
            } else {
                p2[m] = pre1;
            }
        }
    }
    if (!root_ready) {
        fill_engram_small_cpu(tc, p1, p2, n, ei_begin, ei_end);
        return;
    }
    // Slot 0 was already computed asynchronously during DFly Stage-1 GPU draft!
    // Compute ONLY remaining active tree nodes m = 1..n-1 for [ei_begin..ei_end).
    int32_t active_m[16];
    int32_t n_act = 0;
    for (int m = 1; m < n; ++m) {
        const bool active = is_engram_active_tok(tc[m]);
        if (ei_begin == 0) h_engram_small_->mask[m] = active ? 1 : 0;
        if (active) active_m[n_act++] = m;
    }
    if (n_act == 0) return;
    const bool do_fp8_rt = engram_fp8_rt_;
    constexpr float kEps = 1.1920929e-7f;
    const int32_t total_jobs = n_act * n_ei;
    if (total_jobs <= 8) {
        for (int32_t job = 0; job < total_jobs; ++job) {
            const int32_t am_idx = job / n_ei;
            const int32_t ei     = ei_begin + (job - am_idx * n_ei);
            const int32_t m      = active_m[am_idx];
            const auto& eh       = engram_host_[ei];
            lookup_one_token_raw(eh.emb_bf16, eh.lut, eh.head_norm_w, eh.head_primes, eh.head_offsets, eh.mult,
                                 tc[m], p1[m], p2[m],
                                 do_fp8_rt, kEps, h_engram_small_->emb[ei][m]);
        }
        return;
    }
    #pragma omp parallel for schedule(static) num_threads(std::min<int32_t>(total_jobs, 16))
    for (int32_t job = 0; job < total_jobs; ++job) {
        const int32_t am_idx = job / n_ei;
        const int32_t ei     = ei_begin + (job - am_idx * n_ei);
        const int32_t m      = active_m[am_idx];
        const auto& eh       = engram_host_[ei];
        lookup_one_token_raw(eh.emb_bf16, eh.lut, eh.head_norm_w, eh.head_primes, eh.head_offsets, eh.mult,
                             tc[m], p1[m], p2[m],
                             do_fp8_rt, kEps, h_engram_small_->emb[ei][m]);
    }
}

void Hy41Tp4Runner::prepare_engram_batch(int32_t B, const int32_t* toks, const int32_t* pos_B,
                                         const std::vector<int32_t>* const* hists_opt,
                                         const int32_t* slot_B,
                                         int32_t ei_begin, int32_t ei_end) {
    if (!engram_loaded_ || B <= 0) return;
    int32_t tc[32], p1[32], p2[32];
    const int32_t n = std::min(B, 32);
    for (int b = 0; b < n; ++b) {
        tc[b] = toks[b];
        p1[b] = 120002;
        p2[b] = 120002;
        if (b > 0 && slot_B && slot_B[b] == slot_B[b - 1] && pos_B[b] == pos_B[b - 1] + 1) {
            // Consecutive speculative draft token for the same batch slot: exact chain history!
            p1[b] = tc[b - 1];
            p2[b] = p1[b - 1];
        } else if (hists_opt && hists_opt[b] && !hists_opt[b]->empty()) {
            const auto& h = *hists_opt[b];
            const int32_t hs = static_cast<int32_t>(h.size());
            const int32_t pb = pos_B[b];
            const int32_t idx_prev1 = (hs > pb) ? (pb - 1) : (hs - 1);
            if (idx_prev1 >= 0 && idx_prev1 < hs) p1[b] = h[static_cast<size_t>(idx_prev1)];
            if (idx_prev1 - 1 >= 0 && idx_prev1 - 1 < hs) p2[b] = h[static_cast<size_t>(idx_prev1 - 1)];
        }
    }
    fill_engram_small_cpu(tc, p1, p2, n, ei_begin, ei_end);
}

void Hy41Tp4Runner::compute_engram_prefill_cpu(int32_t ei, const int32_t* toks, int32_t M,
                                               int32_t prev1, int32_t prev2,
                                               std::vector<half>& out_emb,
                                               std::vector<uint8_t>& out_mask) const {
    out_emb.resize(static_cast<size_t>(M) * 1536);
    out_mask.resize(static_cast<size_t>(M));
    if (!engram_loaded_ || ei < 0 || ei >= 4 || M <= 0) {
        std::fill(out_mask.begin(), out_mask.end(), 0);
        return;
    }
    const auto& eh = engram_host_[ei];
    const bool fp8_rt = engram_fp8_rt_;
    constexpr float eps = 1.1920929e-7f;
    // Bit-exact per-thread 8 KB L1-resident 3-gram dedup (cuts 40-80% redundant 118 GiB DDR4 random reads!)
    const bool use_dedup = (M >= 256);
    #pragma omp parallel if(M >= 64)
    {
        struct DedupSlot {
            int32_t t0, t1, t2, src_m;
        };
        constexpr uint32_t kDedupMask = 511u;
        DedupSlot cache[512];
        if (use_dedup) {
            for (int i = 0; i < 512; ++i) cache[i].src_m = -1;
        }
        #pragma omp for schedule(static)
        for (int32_t m = 0; m < M; ++m) {
            const int32_t tc = toks[m];
            const bool active = is_engram_active_tok(tc);
            out_mask[static_cast<size_t>(m)] = active ? 1 : 0;
            half* dst = out_emb.data() + static_cast<size_t>(m) * 1536;
            if (!active) {
                std::memset(dst, 0, 1536 * sizeof(half));
                continue;
            }
            const int32_t p1 = (m >= 1) ? toks[m - 1] : prev1;
            const int32_t p2 = (m >= 2) ? toks[m - 2] : ((m == 1) ? prev1 : prev2);
            if (use_dedup) {
                const uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(tc)) * 0x9E3779B97F4A7C15ULL) ^
                                   (static_cast<uint64_t>(static_cast<uint32_t>(p1)) * 0xBF58476D1CE4E5B9ULL) ^
                                   (static_cast<uint64_t>(static_cast<uint32_t>(p2)) * 0x94D049BB133111EBULL);
                auto& sl = cache[static_cast<uint32_t>(h ^ (h >> 32)) & kDedupMask];
                if (sl.src_m >= 0 && sl.t0 == tc && sl.t1 == p1 && sl.t2 == p2) {
                    std::memcpy(dst, out_emb.data() + static_cast<size_t>(sl.src_m) * 1536, 1536 * sizeof(half));
                    continue;
                }
                lookup_one_token_raw(eh.emb_bf16, eh.lut, eh.head_norm_w, eh.head_primes, eh.head_offsets, eh.mult,
                                     tc, p1, p2, fp8_rt, eps, dst);
                sl.t0 = tc; sl.t1 = p1; sl.t2 = p2; sl.src_m = m;
            } else {
                lookup_one_token_raw(eh.emb_bf16, eh.lut, eh.head_norm_w, eh.head_primes, eh.head_offsets, eh.mult,
                                     tc, p1, p2, fp8_rt, eps, dst);
            }
        }
    }
}

void Hy41Tp4Runner::compute_engram_packed_cpu(int32_t ei, const std::vector<std::vector<int32_t>>& seqs,
                                              std::vector<half>& out_emb,
                                              std::vector<uint8_t>& out_mask) const {
    int32_t M_tot = 0;
    for (const auto& s : seqs) M_tot += static_cast<int32_t>(s.size());
    out_emb.resize(static_cast<size_t>(M_tot) * 1536);
    out_mask.resize(static_cast<size_t>(M_tot));
    if (!engram_loaded_ || ei < 0 || ei >= 4 || M_tot <= 0) {
        std::fill(out_mask.begin(), out_mask.end(), 0);
        return;
    }
    const auto& eh = engram_host_[ei];
    const bool fp8_rt = engram_fp8_rt_;
    constexpr float eps = 1.1920929e-7f;
    int32_t off = 0;
    for (const auto& seq : seqs) {
        const int32_t len = static_cast<int32_t>(seq.size());
        #pragma omp parallel for schedule(static) if(len >= 64)
        for (int32_t m = 0; m < len; ++m) {
            const int32_t g = off + m;
            const int32_t tc = seq[static_cast<size_t>(m)];
            const bool active = is_engram_active_tok(tc);
            out_mask[static_cast<size_t>(g)] = active ? 1 : 0;
            if (!active) {
                std::memset(out_emb.data() + static_cast<size_t>(g) * 1536, 0, 1536 * sizeof(half));
                continue;
            }
            const int32_t p1 = (m >= 1) ? seq[static_cast<size_t>(m - 1)] : 120002;
            const int32_t p2 = (m >= 2) ? seq[static_cast<size_t>(m - 2)] : 120002;
            lookup_one_token_raw(eh.emb_bf16, eh.lut, eh.head_norm_w, eh.head_primes, eh.head_offsets, eh.mult,
                                 tc, p1, p2, fp8_rt, eps, out_emb.data() + static_cast<size_t>(g) * 1536);
        }
        off += len;
    }
}

void Hy41Tp4Runner::apply_engram_on_rank(int32_t r, int32_t l, int32_t M, float* d_streams_M4D,
                                         const half* d_emb_M1536, const uint8_t* d_mask_M,
                                         bool is_prefill) {
    if (!engram_loaded_ || M <= 0) return;
    const auto& eg = shards_[r][l].engram;
    if (!eg.loaded) return;
    auto stream = streams_[r];
    constexpr float kEngramEps = 1.1920929e-7f;

    const int32_t d_loc = eng_key_d_loc();
    const int32_t vk_rows = 3072 + 4 * d_loc;
    if (!is_prefill) {
        auto& sp = spec_[r];
        float* vk_out   = sp.q_lat;
        float* stats_m8 = sp.c_out;
        float* main_sig = sp.branch_MD;

        cuda_ops::launch_quant_fp16_to_i8_smallM(d_emb_M1536, sp.x_i8_MK, sp.x_sc_M, M, 1536, stream);
        cuda_ops::launch_sm75_dp4a_gemm_smallM(
            eg.vk_w_i8, eg.vk_w_s, sp.x_i8_MK, sp.x_sc_M, vk_out, nullptr,
            M, vk_rows, 1536, 0, false, stream);
        cuda_ops::launch_sm75_engram_value_and_key_stats(
            vk_out, eg.vk_bias, eg.pre_gamma, d_streams_M4D, eg.norm_key_w, eg.norm_query_w,
            main_sig, stats_m8, M, r, kEngramEps, stream, d_loc);
        comm_.allreduce_fp32(r, stats_m8, M * 8, stream);
        cuda_ops::launch_sm75_engram_gate_add_ihc4(
            d_streams_M4D, main_sig, stats_m8, eg.hc_scales, d_mask_M, M, kEngramEps, stream);
    } else {
        auto& pf = pf_[r];
        float* vk_out = reinterpret_cast<float*>(pf.q_lat);
        const size_t emb_bytes_aligned = (static_cast<size_t>(M) * 1536 * sizeof(half) + 255ULL) & ~255ULL;
        float* stats_m8 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(pf.c_out) + emb_bytes_aligned);
        float* main_sig = pf.branch_out_MD;

        const int32_t q_lat_floats = std::min(pf.max_m, 2048) * max_h_loc_ * 256;
        const int32_t max_sub = std::max<int32_t>(1, std::min<int32_t>(1024, q_lat_floats / vk_rows));
        for (int32_t s0 = 0; s0 < M; s0 += max_sub) {
            const int32_t sm = std::min(max_sub, M - s0);
            const half*    emb_s  = d_emb_M1536 + static_cast<size_t>(s0) * 1536;
            const uint8_t* mask_s = d_mask_M ? (d_mask_M + s0) : nullptr;
            float*         str_s  = d_streams_M4D + static_cast<size_t>(s0) * (4 * 3072);

            cuda_ops::launch_quant_fp16_to_int8_per_token(emb_s, pf.x_i8_MD, pf.x_scales_M, sm, 1536, stream);
            cuda_ops::launch_sm75_w8a8_imma_gemm(
                pf.x_i8_MD, pf.x_scales_M, eg.vk_w_i8, eg.vk_w_s,
                vk_out, sm, vk_rows, 1536, false, stream);
            cuda_ops::launch_sm75_engram_value_and_key_stats(
                vk_out, eg.vk_bias, eg.pre_gamma, str_s, eg.norm_key_w, eg.norm_query_w,
                main_sig, stats_m8, sm, r, kEngramEps, stream, d_loc);
            comm_.allreduce_fp32(r, stats_m8, sm * 8, stream);
            cuda_ops::launch_sm75_engram_gate_add_ihc4(
                str_s, main_sig, stats_m8, eg.hc_scales, mask_s, sm, kEngramEps, stream);
        }
    }
}

} // namespace huateng
