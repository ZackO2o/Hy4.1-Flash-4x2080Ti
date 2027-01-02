#include "huateng/hy41_tp4_runner.hpp"
#include "huateng/kernels_cuda.hpp"
#include "tp4_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <unistd.h>
#if defined(HUATENG_HAS_AVX512) || (defined(__AVX2__) && defined(__F16C__))
#include <immintrin.h>
#endif

namespace huateng {

namespace {

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Hardware AVX-512 + F16C Hybrid-INT8 KV Row Pack/Unpack (16 elems/iter -> ~12x faster than scalar!)
inline void pack_fp16_row_to_hybrid_i8(const uint16_t* row_f16, uint8_t* out_656) {
#if defined(HUATENG_HAS_AVX512)
    __m512 vmax = _mm512_set1_ps(1e-8f);
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    float vals[512];
    for (int i = 0; i < 512; i += 16) {
        __m256i h16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_f16 + i));
        __m512 f16  = _mm512_cvtph_ps(h16);
        _mm512_storeu_ps(vals + i, f16);
        vmax = _mm512_max_ps(vmax, _mm512_and_ps(f16, abs_mask));
    }
    const float mx = _mm512_reduce_max_ps(vmax);
    const float sc = mx * (1.0f / 127.0f);
    const __m512 vinv = _mm512_set1_ps(1.0f / sc);
    const __m512 vhi  = _mm512_set1_ps(127.0f);
    const __m512 vlo  = _mm512_set1_ps(-127.0f);
    for (int i = 0; i < 512; i += 16) {
        __m512 f = _mm512_min_ps(vhi, _mm512_max_ps(vlo, _mm512_mul_ps(_mm512_loadu_ps(vals + i), vinv)));
        __m512i qi = _mm512_cvtps_epi32(f);
        __m128i q8 = _mm512_cvtsepi32_epi8(qi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_656 + i), q8);
    }
    std::memcpy(out_656 + 512, row_f16 + 512, 64 * sizeof(uint16_t));
    std::memcpy(out_656 + 640, &sc, sizeof(float));
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 vmax = _mm256_set1_ps(1e-8f);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    float vals[512];
    for (int i = 0; i < 512; i += 8) {
        __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_f16 + i));
        __m256 f8  = _mm256_cvtph_ps(h8);
        _mm256_storeu_ps(vals + i, f8);
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(f8, abs_mask));
    }
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float mx = _mm_cvtss_f32(m4);
    const float sc = mx * (1.0f / 127.0f);
    const __m256 vinv = _mm256_set1_ps(1.0f / sc);
    const __m256 vhi  = _mm256_set1_ps(127.0f);
    const __m256 vlo  = _mm256_set1_ps(-127.0f);
    for (int i = 0; i < 512; i += 16) {
        __m256 f0  = _mm256_min_ps(vhi, _mm256_max_ps(vlo, _mm256_mul_ps(_mm256_loadu_ps(vals + i),     vinv)));
        __m256 f1  = _mm256_min_ps(vhi, _mm256_max_ps(vlo, _mm256_mul_ps(_mm256_loadu_ps(vals + i + 8), vinv)));
        __m256i q0 = _mm256_cvtps_epi32(f0);
        __m256i q1 = _mm256_cvtps_epi32(f1);
        __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
        __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_656 + i), _mm_packs_epi16(p0, p1));
    }
    std::memcpy(out_656 + 512, row_f16 + 512, 64 * sizeof(uint16_t));
    std::memcpy(out_656 + 640, &sc, sizeof(float));
#else
    float vals[512];
    float mx = 1e-8f;
    const half* row = reinterpret_cast<const half*>(row_f16);
    for (int i = 0; i < 512; ++i) {
        float v = __half2float(row[i]);
        vals[i] = v;
        float a = std::fabs(v);
        if (a > mx) mx = a;
    }
    const float sc = mx * (1.0f / 127.0f);
    const float inv_sc = 1.0f / sc;
    int8_t* c_dst = reinterpret_cast<int8_t*>(out_656);
    for (int i = 0; i < 512; ++i) {
        int q = static_cast<int>(std::lrintf(vals[i] * inv_sc));
        c_dst[i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
    }
    std::memcpy(out_656 + 512, row_f16 + 512, 64 * sizeof(uint16_t));
    std::memcpy(out_656 + 640, &sc, sizeof(float));
#endif
}

inline void unpack_hybrid_i8_row_to_fp16(const uint8_t* in_656, uint16_t* out_f16) {
    float sc = 0.0f;
    std::memcpy(&sc, in_656 + 640, sizeof(float));
#if defined(HUATENG_HAS_AVX512)
    const __m512 vsc = _mm512_set1_ps(sc);
    for (int i = 0; i < 512; i += 16) {
        __m128i q8  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in_656 + i));
        __m512i q32 = _mm512_cvtepi8_epi32(q8);
        __m512  f   = _mm512_mul_ps(_mm512_cvtepi32_ps(q32), vsc);
        __m256i h16 = _mm512_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_f16 + i), h16);
    }
    std::memcpy(out_f16 + 512, in_656 + 512, 64 * sizeof(uint16_t));
#elif defined(__AVX2__) && defined(__F16C__)
    const __m256 vsc = _mm256_set1_ps(sc);
    for (int i = 0; i < 512; i += 8) {
        __m128i q8  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(in_656 + i));
        __m256i q32 = _mm256_cvtepi8_epi32(q8);
        __m256  f   = _mm256_mul_ps(_mm256_cvtepi32_ps(q32), vsc);
        __m128i h8  = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_f16 + i), h8);
    }
    std::memcpy(out_f16 + 512, in_656 + 512, 64 * sizeof(uint16_t));
#else
    const int8_t* c_src = reinterpret_cast<const int8_t*>(in_656);
    half* out = reinterpret_cast<half*>(out_f16);
    for (int i = 0; i < 512; ++i) out[i] = __float2half(static_cast<float>(c_src[i]) * sc);
    std::memcpy(out_f16 + 512, in_656 + 512, 64 * sizeof(uint16_t));
#endif
}

} // namespace

namespace tp4_detail {

float* upload_fp32_full(const MappedTensor* mt, int32_t gpu_id, TieredMemoryManager& mem) {
    if (!mt) return nullptr;
    size_t n = 1;
    for (auto d : mt->shape) n *= static_cast<size_t>(d);
    std::vector<float> tmp(n);
    if (mt->dtype == DType::FP32) {
        std::memcpy(tmp.data(), mt->host_ptr, n * 4);
    } else if (mt->dtype == DType::BF16) {
        const auto* src = static_cast<const uint16_t*>(mt->host_ptr);
        for (size_t i = 0; i < n; ++i) tmp[i] = bf16_bits_to_f32(src[i]);
    } else if (mt->dtype == DType::FP16) {
        const auto* src = static_cast<const half*>(mt->host_ptr);
        for (size_t i = 0; i < n; ++i) tmp[i] = __half2float(src[i]);
    }
    void* dst = mem.alloc_vram(n * sizeof(float), gpu_id);
    if (!dst) return nullptr;
    cudaSetDevice(gpu_id);
    cudaMemcpy(dst, tmp.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    return static_cast<float*>(dst);
}

float* upload_fp32_slice(const MappedTensor* mt, size_t offset, size_t count,
                         int32_t gpu_id, TieredMemoryManager& mem) {
    if (!mt) return nullptr;
    std::vector<float> tmp(count);
    if (mt->dtype == DType::FP32) {
        const auto* src = static_cast<const float*>(mt->host_ptr) + offset;
        std::memcpy(tmp.data(), src, count * 4);
    } else if (mt->dtype == DType::BF16) {
        const auto* src = static_cast<const uint16_t*>(mt->host_ptr) + offset;
        for (size_t i = 0; i < count; ++i) tmp[i] = bf16_bits_to_f32(src[i]);
    } else if (mt->dtype == DType::FP16) {
        const auto* src = static_cast<const half*>(mt->host_ptr) + offset;
        for (size_t i = 0; i < count; ++i) tmp[i] = __half2float(src[i]);
    }
    void* dst = mem.alloc_vram(count * sizeof(float), gpu_id);
    if (!dst) return nullptr;
    cudaSetDevice(gpu_id);
    cudaMemcpy(dst, tmp.data(), count * sizeof(float), cudaMemcpyHostToDevice);
    return static_cast<float*>(dst);
}

half* upload_bf16_rows_fp16(const MappedTensor* mt, size_t row0, size_t sub_rows, size_t cols,
                            int32_t gpu_id, TieredMemoryManager& mem) {
    if (!mt) return nullptr;
    size_t n = sub_rows * cols;
    std::vector<uint16_t> tmp(n);
    if (mt->dtype == DType::BF16) {
        const auto* src = static_cast<const uint16_t*>(mt->host_ptr) + row0 * cols;
        WeightLoader::convert_bf16_to_fp16(src, tmp.data(), n);
    } else if (mt->dtype == DType::FP16) {
        const auto* src = static_cast<const uint16_t*>(mt->host_ptr) + row0 * cols;
        std::memcpy(tmp.data(), src, n * 2);
    } else if (mt->dtype == DType::FP32) {
        const auto* src = static_cast<const float*>(mt->host_ptr) + row0 * cols;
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

half* upload_bf16_cols_fp16(const MappedTensor* mt, size_t col0, size_t sub_cols,
                            size_t rows, size_t total_cols,
                            int32_t gpu_id, TieredMemoryManager& mem) {
    if (!mt) return nullptr;
    size_t n = rows * sub_cols;
    std::vector<uint16_t> tmp(n);
    if (mt->dtype == DType::BF16) {
        const auto* src = static_cast<const uint16_t*>(mt->host_ptr);
        for (size_t r = 0; r < rows; ++r) {
            WeightLoader::convert_bf16_to_fp16(src + r * total_cols + col0,
                                               tmp.data() + r * sub_cols, sub_cols);
        }
    } else if (mt->dtype == DType::FP16) {
        const auto* src = static_cast<const uint16_t*>(mt->host_ptr);
        for (size_t r = 0; r < rows; ++r) {
            std::memcpy(tmp.data() + r * sub_cols, src + r * total_cols + col0, sub_cols * 2);
        }
    }
    void* dst = mem.alloc_vram(n * sizeof(half), gpu_id);
    if (!dst) return nullptr;
    cudaSetDevice(gpu_id);
    cudaMemcpy(dst, tmp.data(), n * sizeof(half), cudaMemcpyHostToDevice);
    return static_cast<half*>(dst);
}

// Split & pre-transpose kv_b_proj [H_loc * 448, 512] into Per-Row Cert-INT8 (cos_sim >= 0.99994!):
//   w_knope_T_i8: [H_loc, 512, 192] INT8 + w_knope_T_sc: [H_loc, 512] FP32
//   w_v_i8:       [H_loc, 256, 512] INT8 + w_v_sc:       [H_loc, 256] FP32
//   Frees +141 MiB/GPU VRAM (unlocking M=4096 Prefill Chunks!) & cuts Decode MLA Step-1/3 bandwidth by 2x!
void upload_split_kv_b_proj_i8(const MappedTensor* mt, size_t head_off, size_t H_loc,
                               int32_t gpu_id, TieredMemoryManager& mem,
                               const int8_t** out_knope_T_i8, const float** out_knope_T_sc,
                               const int8_t** out_wv_i8, const float** out_wv_sc) {
    if (!mt) return;
    std::vector<int8_t> knope_t(H_loc * 512 * 192);
    std::vector<float>  knope_s(H_loc * 512);
    std::vector<int8_t> wv_i8(H_loc * 256 * 512);
    std::vector<float>  wv_s(H_loc * 256);
    const auto* src_bf16 = static_cast<const uint16_t*>(mt->host_ptr);

    #pragma omp parallel for schedule(static)
    for (size_t h = 0; h < H_loc; ++h) {
        size_t gh = head_off + h;
        const uint16_t* h_knope = src_bf16 + (gh * 448) * 512;       // [192, 512] BF16
        const uint16_t* h_wv    = src_bf16 + (gh * 448 + 192) * 512; // [256, 512] BF16

        // 1. Transpose knope [192, 512] -> [512, 192] and quantize per-row (row len 192)
        float row_buf[512];
        for (size_t c = 0; c < 512; ++c) {
            float mx = 1e-8f;
            for (size_t r = 0; r < 192; ++r) {
                float v = bf16_bits_to_f32(h_knope[r * 512 + c]);
                row_buf[r] = v;
                float a = std::fabs(v);
                if (a > mx) mx = a;
            }
            float sc = mx / 127.0f;
            float inv = 1.0f / sc;
            knope_s[h * 512 + c] = sc;
            int8_t* dst = knope_t.data() + (h * 512 + c) * 192;
            for (size_t r = 0; r < 192; ++r) {
                int q = static_cast<int>(std::lrintf(row_buf[r] * inv));
                dst[r] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        }

        // 2. Quantize w_v [256, 512] per-row (row len 512)
        for (size_t r = 0; r < 256; ++r) {
            const uint16_t* src_r = h_wv + r * 512;
            float mx = 1e-8f;
            for (size_t c = 0; c < 512; ++c) {
                float v = bf16_bits_to_f32(src_r[c]);
                row_buf[c] = v;
                float a = std::fabs(v);
                if (a > mx) mx = a;
            }
            float sc = mx / 127.0f;
            float inv = 1.0f / sc;
            wv_s[h * 256 + r] = sc;
            int8_t* dst = wv_i8.data() + (h * 256 + r) * 512;
            for (size_t c = 0; c < 512; ++c) {
                int q = static_cast<int>(std::lrintf(row_buf[c] * inv));
                dst[c] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        }
    }

    void* d_kn  = mem.alloc_vram(knope_t.size(), gpu_id);
    void* d_kns = mem.alloc_vram(knope_s.size() * 4, gpu_id);
    void* d_wv  = mem.alloc_vram(wv_i8.size(), gpu_id);
    void* d_wvs = mem.alloc_vram(wv_s.size() * 4, gpu_id);
    cudaSetDevice(gpu_id);
    cudaMemcpy(d_kn,  knope_t.data(), knope_t.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kns, knope_s.data(), knope_s.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wv,  wv_i8.data(),   wv_i8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wvs, wv_s.data(),    wv_s.size() * 4, cudaMemcpyHostToDevice);
    *out_knope_T_i8 = static_cast<int8_t*>(d_kn);
    *out_knope_T_sc = static_cast<float*>(d_kns);
    *out_wv_i8      = static_cast<int8_t*>(d_wv);
    *out_wv_sc      = static_cast<float*>(d_wvs);
}


} // namespace tp4_detail

namespace {
using namespace tp4_detail;
void build_cert_int8_rows(const MappedTensor* mt, size_t row0, size_t sub_rows,
                          int32_t gpu_id, TieredMemoryManager& mem,
                          const int8_t** out_w, const float** out_s) {
    if (!mt || mt->shape.size() != 2) return;
    const size_t D = static_cast<size_t>(mt->shape[1]);
    std::vector<int8_t> q(sub_rows * D);
    std::vector<float> scales(sub_rows);
    const auto* src_bf16 = static_cast<const uint16_t*>(mt->host_ptr) + row0 * D;

    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < sub_rows; ++r) {
        const uint16_t* row = src_bf16 + r * D;
        float max_a = 1e-8f;
        for (size_t k = 0; k < D; ++k) {
            float a = std::fabs(bf16_bits_to_f32(row[k]));
            if (a > max_a) max_a = a;
        }
        float sc = max_a / 127.0f;
        float inv = 1.0f / sc;
        scales[r] = sc;
        int8_t* dst = q.data() + r * D;
        for (size_t k = 0; k < D; ++k) {
            int v = static_cast<int>(std::lrintf(bf16_bits_to_f32(row[k]) * inv));
            if (v < -127) v = -127;
            if (v > 127) v = 127;
            dst[k] = static_cast<int8_t>(v);
        }
    }
    void* dw = mem.alloc_vram(q.size(), gpu_id);
    void* ds = mem.alloc_vram(scales.size() * 4, gpu_id);
    cudaSetDevice(gpu_id);
    cudaMemcpy(dw, q.data(), q.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(ds, scales.data(), scales.size() * 4, cudaMemcpyHostToDevice);
    *out_w = static_cast<int8_t*>(dw);
    *out_s = static_cast<float*>(ds);
}

// Build indexed Per-Row Cert-INT8 LM-Head for FR-Spec Hot-Vocab DFly2.1 Top-32 Rescore (cos_sim > 0.99994!)
void build_cert_int8_indexed(const MappedTensor* mt, const std::vector<int32_t>& row_ids,
                             int32_t gpu_id, TieredMemoryManager& mem,
                             const int8_t** out_w, const float** out_s) {
    if (!mt || mt->shape.size() != 2 || row_ids.empty()) return;
    const size_t sub_rows = row_ids.size();
    const size_t D = static_cast<size_t>(mt->shape[1]);
    std::vector<int8_t> q(sub_rows * D);
    std::vector<float> scales(sub_rows);
    const auto* src_bf16 = static_cast<const uint16_t*>(mt->host_ptr);

    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < sub_rows; ++r) {
        const uint16_t* row = src_bf16 + static_cast<size_t>(row_ids[r]) * D;
        float max_a = 1e-8f;
        for (size_t k = 0; k < D; ++k) {
            float a = std::fabs(bf16_bits_to_f32(row[k]));
            if (a > max_a) max_a = a;
        }
        float sc = max_a / 127.0f;
        float inv = 1.0f / sc;
        scales[r] = sc;
        int8_t* dst = q.data() + r * D;
        for (size_t k = 0; k < D; ++k) {
            int v = static_cast<int>(std::lrintf(bf16_bits_to_f32(row[k]) * inv));
            dst[k] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
    }
    void* dw = mem.alloc_vram(q.size(), gpu_id);
    void* ds = mem.alloc_vram(scales.size() * 4, gpu_id);
    cudaSetDevice(gpu_id);
    cudaMemcpy(dw, q.data(), q.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(ds, scales.data(), scales.size() * 4, cudaMemcpyHostToDevice);
    *out_w = static_cast<int8_t*>(dw);
    *out_s = static_cast<float*>(ds);
}

inline float fp8_e4m3_host_to_f32(uint8_t bits) {
    float sign = (bits & 0x80u) ? -1.0f : 1.0f;
    uint32_t exp = (bits >> 3) & 0xFu;
    uint32_t mant = bits & 0x7u;
    if (exp == 0u) return sign * (static_cast<float>(mant) / 512.0f);
    return sign * std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
}

inline float read_scale_val(const MappedTensor* mt_s, size_t idx) {
    if (mt_s->dtype == DType::FP32) return static_cast<const float*>(mt_s->host_ptr)[idx];
    if (mt_s->dtype == DType::BF16) return bf16_bits_to_f32(static_cast<const uint16_t*>(mt_s->host_ptr)[idx]);
    return __half2float(static_cast<const half*>(mt_s->host_ptr)[idx]);
}

// Convert FP8 Block-128 row slice [row0..+sub_rows, cols] -> Per-Row Cert-INT8 (cos_sim > 0.99993!)
void build_cert_int8_from_fp8_rows(const MappedTensor* mt_w, const MappedTensor* mt_s,
                                   size_t row0, size_t sub_rows, size_t cols,
                                   int32_t gpu_id, TieredMemoryManager& mem,
                                   const int8_t** out_w, const float** out_s) {
    if (!mt_w || !mt_s) return;
    std::vector<int8_t> q(sub_rows * cols);
    std::vector<float> scales(sub_rows);
    const auto* src_w = static_cast<const uint8_t*>(mt_w->host_ptr);
    const size_t k_blks = cols / 128;
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < sub_rows; ++r) {
        std::vector<float> row_f(cols);
        size_t gr = row0 + r;
        size_t nb = gr / 128;
        const uint8_t* wr = src_w + gr * cols;
        float max_a = 1e-8f;
        for (size_t kb = 0; kb < k_blks; ++kb) {
            float bsc = read_scale_val(mt_s, nb * k_blks + kb);
            for (size_t k = 0; k < 128; ++k) {
                float v = fp8_e4m3_host_to_f32(wr[kb * 128 + k]) * bsc;
                row_f[kb * 128 + k] = v;
                float a = std::fabs(v);
                if (a > max_a) max_a = a;
            }
        }
        float sc = max_a / 127.0f;
        float inv = 1.0f / sc;
        scales[r] = sc;
        int8_t* dst = q.data() + r * cols;
        for (size_t k = 0; k < cols; ++k) {
            int v = static_cast<int>(std::lrintf(row_f[k] * inv));
            dst[k] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
    }
    void* dw = mem.alloc_vram(q.size(), gpu_id);
    void* ds = mem.alloc_vram(scales.size() * 4, gpu_id);
    cudaSetDevice(gpu_id);
    cudaMemcpy(dw, q.data(), q.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(ds, scales.data(), scales.size() * 4, cudaMemcpyHostToDevice);
    *out_w = static_cast<int8_t*>(dw);
    *out_s = static_cast<float*>(ds);
}

// Convert FP8 Block-128 col slice [rows, col0..+sub_cols] -> Per-Row Cert-INT8 (cos_sim > 0.99989!)
void build_cert_int8_from_fp8_cols(const MappedTensor* mt_w, const MappedTensor* mt_s,
                                   size_t col0, size_t sub_cols, size_t rows, size_t total_cols,
                                   int32_t gpu_id, TieredMemoryManager& mem,
                                   const int8_t** out_w, const float** out_s) {
    if (!mt_w || !mt_s) return;
    std::vector<int8_t> q(rows * sub_cols);
    std::vector<float> scales(rows);
    const auto* src_w = static_cast<const uint8_t*>(mt_w->host_ptr);
    const size_t kb_tot = total_cols / 128;
    const size_t kb_sub = sub_cols / 128;
    const size_t kb_off = col0 / 128;
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < rows; ++r) {
        std::vector<float> row_f(sub_cols);
        size_t nb = r / 128;
        const uint8_t* wr = src_w + r * total_cols + col0;
        float max_a = 1e-8f;
        for (size_t kb = 0; kb < kb_sub; ++kb) {
            float bsc = read_scale_val(mt_s, nb * kb_tot + kb_off + kb);
            for (size_t k = 0; k < 128; ++k) {
                float v = fp8_e4m3_host_to_f32(wr[kb * 128 + k]) * bsc;
                row_f[kb * 128 + k] = v;
                float a = std::fabs(v);
                if (a > max_a) max_a = a;
            }
        }
        float sc = max_a / 127.0f;
        float inv = 1.0f / sc;
        scales[r] = sc;
        int8_t* dst = q.data() + r * sub_cols;
        for (size_t k = 0; k < sub_cols; ++k) {
            int v = static_cast<int>(std::lrintf(row_f[k] * inv));
            dst[k] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
    }
    void* dw = mem.alloc_vram(q.size(), gpu_id);
    void* ds = mem.alloc_vram(scales.size() * 4, gpu_id);
    cudaSetDevice(gpu_id);
    cudaMemcpy(dw, q.data(), q.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(ds, scales.data(), scales.size() * 4, cudaMemcpyHostToDevice);
    *out_w = static_cast<int8_t*>(dw);
    *out_s = static_cast<float*>(ds);
}

// Convert BF16 col slice [rows, col0..+sub_cols] -> Per-Row Cert-INT8 (for Layer 0 BF16 o_proj!)
void build_cert_int8_cols(const MappedTensor* mt, size_t col0, size_t sub_cols,
                          size_t rows, size_t total_cols, int32_t gpu_id, TieredMemoryManager& mem,
                          const int8_t** out_w, const float** out_s) {
    if (!mt) return;
    std::vector<int8_t> q(rows * sub_cols);
    std::vector<float> scales(rows);
    const auto* src_bf16 = static_cast<const uint16_t*>(mt->host_ptr);
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < rows; ++r) {
        const uint16_t* row = src_bf16 + r * total_cols + col0;
        float max_a = 1e-8f;
        for (size_t k = 0; k < sub_cols; ++k) {
            float a = std::fabs(bf16_bits_to_f32(row[k]));
            if (a > max_a) max_a = a;
        }
        float sc = max_a / 127.0f;
        float inv = 1.0f / sc;
        scales[r] = sc;
        int8_t* dst = q.data() + r * sub_cols;
        for (size_t k = 0; k < sub_cols; ++k) {
            int v = static_cast<int>(std::lrintf(bf16_bits_to_f32(row[k]) * inv));
            dst[k] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
    }
    void* dw = mem.alloc_vram(q.size(), gpu_id);
    void* ds = mem.alloc_vram(scales.size() * 4, gpu_id);
    cudaSetDevice(gpu_id);
    cudaMemcpy(dw, q.data(), q.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(ds, scales.data(), scales.size() * 4, cudaMemcpyHostToDevice);
    *out_w = static_cast<int8_t*>(dw);
    *out_s = static_cast<float*>(ds);
}

// Build Two-Stage 0-ULP HeadScreen LM Head shard:
//   1) Exact FP16 weights [sub_rows, D] (177 MiB/GPU -> 0-ULP exact Top-64 re-score!)
//   2) Lane-strided INT4-G128 screen [sub_rows, D/8] + FP16 scales [sub_rows, D/128] (45.6 MiB/GPU -> 0.082 ms!)
void build_headscreen_lm_head_shard(const MappedTensor* mt, size_t row0, size_t sub_rows,
                                    int32_t gpu_id, TieredMemoryManager& mem,
                                    half** out_fp16, uint32_t** out_i4, half** out_i4_s,
                                    void** out_fp16_host_pinned = nullptr) {
    if (!mt || mt->shape.size() != 2) return;
    const size_t D = static_cast<size_t>(mt->shape[1]); // 3072
    const size_t num_g = D / 128;                       // 24
    const size_t words_row = D / 8;                     // 384
    const auto* src_bf16 = static_cast<const uint16_t*>(mt->host_ptr) + row0 * D;

    std::vector<uint32_t> i4_packed(sub_rows * words_row, 0);
    std::vector<uint16_t> i4_scales(sub_rows * num_g, 0);

    // Build lane-strided INT4-G128 directly (matches unpack_u4_to_i8x4_noborrow: nibble n at index (n*16 + j)!)
    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < sub_rows; ++r) {
        const uint16_t* row = src_bf16 + r * D;
        uint32_t* wdst = i4_packed.data() + r * words_row;
        uint16_t* sdst = i4_scales.data() + r * num_g;
        for (size_t g = 0; g < num_g; ++g) {
            const uint16_t* gr = row + g * 128;
            float mx = 1e-8f;
            float vals[128];
            for (int k = 0; k < 128; ++k) {
                float v = bf16_bits_to_f32(gr[k]);
                vals[k] = v;
                float a = std::fabs(v);
                if (a > mx) mx = a;
            }
            float sc = mx / 7.0f;
            float inv = 1.0f / sc;
            half hsc = __float2half(sc);
            std::memcpy(&sdst[g], &hsc, 2);
            for (int j = 0; j < 16; ++j) {
                uint32_t pk = 0;
                for (int n = 0; n < 8; ++n) {
                    int q = static_cast<int>(std::lrintf(vals[n * 16 + j] * inv)) + 8;
                    q = std::max(1, std::min(15, q));
                    pk |= (static_cast<uint32_t>(q) << (n * 4));
                }
                wdst[g * 16 + j] = pk;
            }
        }
    }

    cudaSetDevice(gpu_id);
    void* dfp16 = nullptr;
    if (out_fp16_host_pinned != nullptr) {
        // Stage-2 Top-64 exact FP16 rescore reads only 64 rows (384 KiB = ~13us over PCIe 4.0) -> 0 MiB VRAM!
        void* hfp16 = nullptr;
        if (cudaHostAlloc(&hfp16, sub_rows * D * 2, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            cudaHostGetDevicePointer(&dfp16, hfp16, 0) == cudaSuccess) {
            WeightLoader::convert_bf16_to_fp16(src_bf16, static_cast<uint16_t*>(hfp16), sub_rows * D);
            *out_fp16_host_pinned = hfp16;
        } else if (hfp16) {
            cudaFreeHost(hfp16);
        }
    }
    if (!dfp16) {
        std::vector<uint16_t> fp16_buf(sub_rows * D);
        WeightLoader::convert_bf16_to_fp16(src_bf16, fp16_buf.data(), sub_rows * D);
        dfp16 = mem.alloc_vram(fp16_buf.size() * 2, gpu_id);
        cudaMemcpy(dfp16, fp16_buf.data(), fp16_buf.size() * 2, cudaMemcpyHostToDevice);
    }
    void* di4   = mem.alloc_vram(i4_packed.size() * 4, gpu_id);
    void* di4s  = mem.alloc_vram(i4_scales.size() * 2, gpu_id);
    cudaMemcpy(di4,   i4_packed.data(), i4_packed.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(di4s,  i4_scales.data(), i4_scales.size() * 2, cudaMemcpyHostToDevice);
    *out_fp16 = static_cast<half*>(dfp16);
    *out_i4   = static_cast<uint32_t*>(di4);
    *out_i4_s = static_cast<half*>(di4s);
}

// FR-Spec Hot-Vocab Indexed INT4-G128 LM Head & LC Out Repackers (0 Target impact, TVD=0!)
void build_headscreen_lm_head_indexed(const MappedTensor* mt, const std::vector<int32_t>& row_ids,
                                      int32_t gpu_id, TieredMemoryManager& mem,
                                      const uint32_t** out_i4, const half** out_i4_s) {
    if (!mt || mt->shape.size() != 2 || row_ids.empty()) return;
    const size_t D = static_cast<size_t>(mt->shape[1]);
    const size_t sub_rows = row_ids.size();
    const size_t num_g = D / 128;
    const size_t words_row = D / 8;
    const auto* src_bf16 = static_cast<const uint16_t*>(mt->host_ptr);

    std::vector<uint32_t> i4_packed(sub_rows * words_row, 0);
    std::vector<uint16_t> i4_scales(sub_rows * num_g, 0);

    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < sub_rows; ++r) {
        const size_t gr = static_cast<size_t>(row_ids[r]);
        const uint16_t* row = src_bf16 + gr * D;
        uint32_t* wdst = i4_packed.data() + r * words_row;
        uint16_t* sdst = i4_scales.data() + r * num_g;
        for (size_t g = 0; g < num_g; ++g) {
            const uint16_t* gr_ptr = row + g * 128;
            float mx = 1e-8f;
            float vals[128];
            for (int k = 0; k < 128; ++k) {
                float v = bf16_bits_to_f32(gr_ptr[k]);
                vals[k] = v;
                float a = std::fabs(v);
                if (a > mx) mx = a;
            }
            float sc = mx / 7.0f;
            float inv = 1.0f / sc;
            half hsc = __float2half(sc);
            std::memcpy(&sdst[g], &hsc, 2);
            for (int j = 0; j < 16; ++j) {
                uint32_t pk = 0;
                for (int n = 0; n < 8; ++n) {
                    int q = static_cast<int>(std::lrintf(vals[n * 16 + j] * inv)) + 8;
                    q = std::max(1, std::min(15, q));
                    pk |= (static_cast<uint32_t>(q) << (n * 4));
                }
                wdst[g * 16 + j] = pk;
            }
        }
    }
    void* di4  = mem.alloc_vram(i4_packed.size() * 4, gpu_id);
    void* di4s = mem.alloc_vram(i4_scales.size() * 2, gpu_id);
    cudaSetDevice(gpu_id);
    cudaMemcpy(di4,  i4_packed.data(), i4_packed.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(di4s, i4_scales.data(), i4_scales.size() * 2, cudaMemcpyHostToDevice);
    *out_i4   = static_cast<uint32_t*>(di4);
    *out_i4_s = static_cast<half*>(di4s);
}

void build_w4a8_lane_strided_from_int4_indexed(const MappedTensor* mt_w, const MappedTensor* mt_s,
                                               const std::vector<int32_t>& row_ids, size_t cols,
                                               int32_t gpu_id, TieredMemoryManager& mem,
                                               const uint32_t** out_w, const half** out_s) {
    if (!mt_w || !mt_s || row_ids.empty()) return;
    const size_t sub_rows = row_ids.size();
    const size_t words_per_row  = cols / 8;
    const size_t groups_per_row = cols / 128;
    const auto* src_w = static_cast<const uint32_t*>(mt_w->host_ptr);
    std::vector<uint32_t> i4_packed(sub_rows * words_per_row);
    std::vector<uint16_t> i4_scales(sub_rows * groups_per_row);

    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < sub_rows; ++r) {
        const size_t gr = static_cast<size_t>(row_ids[r]);
        const uint32_t* wr = src_w + gr * words_per_row;
        uint32_t* wdst = i4_packed.data() + r * words_per_row;
        uint16_t* sdst = i4_scales.data() + r * groups_per_row;
        for (size_t g = 0; g < groups_per_row; ++g) {
            float gsc = read_scale_val(mt_s, gr * groups_per_row + g);
            half hsc = __float2half(gsc);
            std::memcpy(&sdst[g], &hsc, 2);
            uint8_t nib[128];
            for (size_t w = 0; w < 16; ++w) {
                uint32_t pk = wr[g * 16 + w];
                for (int n = 0; n < 8; ++n) nib[w * 8 + n] = static_cast<uint8_t>((pk >> (n * 4)) & 0xFu);
            }
            for (int j = 0; j < 16; ++j) {
                uint32_t pk = 0;
                for (int n = 0; n < 8; ++n) pk |= (static_cast<uint32_t>(nib[n * 16 + j]) << (n * 4));
                wdst[g * 16 + j] = pk;
            }
        }
    }
    void* dw = mem.alloc_vram(i4_packed.size() * 4, gpu_id);
    void* ds = mem.alloc_vram(i4_scales.size() * 2, gpu_id);
    cudaSetDevice(gpu_id);
    cudaMemcpy(dw, i4_packed.data(), i4_packed.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, i4_scales.data(), i4_scales.size() * 2, cudaMemcpyHostToDevice);
    *out_w = static_cast<uint32_t*>(dw);
    *out_s = static_cast<half*>(ds);
}

// Direct 1-to-1 Official INT4-G128 -> Lane-Strided W4A8 Repack (0 re-quant loss, 2x smaller than INT8!)
void build_w4a8_lane_strided_from_int4_rows(const MappedTensor* mt_w, const MappedTensor* mt_s,
                                            size_t row0, size_t sub_rows, size_t cols,
                                            int32_t gpu_id, TieredMemoryManager& mem,
                                            const uint32_t** out_w, const half** out_s) {
    if (!mt_w || !mt_s) return;
    const size_t words_per_row  = cols / 8;
    const size_t groups_per_row = cols / 128;
    const auto* src_w = static_cast<const uint32_t*>(mt_w->host_ptr);
    std::vector<uint32_t> i4_packed(sub_rows * words_per_row);
    std::vector<uint16_t> i4_scales(sub_rows * groups_per_row);

    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < sub_rows; ++r) {
        const size_t gr = row0 + r;
        const uint32_t* wr = src_w + gr * words_per_row;
        uint32_t* wdst = i4_packed.data() + r * words_per_row;
        uint16_t* sdst = i4_scales.data() + r * groups_per_row;
        for (size_t g = 0; g < groups_per_row; ++g) {
            float gsc = read_scale_val(mt_s, gr * groups_per_row + g);
            half hsc = __float2half(gsc);
            std::memcpy(&sdst[g], &hsc, 2);
            uint8_t nib[128];
            for (size_t w = 0; w < 16; ++w) {
                uint32_t pk = wr[g * 16 + w];
                for (int n = 0; n < 8; ++n) nib[w * 8 + n] = static_cast<uint8_t>((pk >> (n * 4)) & 0xFu);
            }
            for (int j = 0; j < 16; ++j) {
                uint32_t pk = 0;
                for (int n = 0; n < 8; ++n) pk |= (static_cast<uint32_t>(nib[n * 16 + j]) << (n * 4));
                wdst[g * 16 + j] = pk;
            }
        }
    }
    void* dw = mem.alloc_vram(i4_packed.size() * 4, gpu_id);
    void* ds = mem.alloc_vram(i4_scales.size() * 2, gpu_id);
    cudaSetDevice(gpu_id);
    cudaMemcpy(dw, i4_packed.data(), i4_packed.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, i4_scales.data(), i4_scales.size() * 2, cudaMemcpyHostToDevice);
    *out_w = static_cast<uint32_t*>(dw);
    *out_s = static_cast<half*>(ds);
}

void build_w4a8_lane_strided_from_int4_cols(const MappedTensor* mt_w, const MappedTensor* mt_s,
                                            size_t col0, size_t sub_cols, size_t rows, size_t total_cols,
                                            int32_t gpu_id, TieredMemoryManager& mem,
                                            const uint32_t** out_w, const half** out_s) {
    if (!mt_w || !mt_s) return;
    const size_t w_tot = total_cols / 8;
    const size_t w_sub = sub_cols / 8;
    const size_t g_tot = total_cols / 128;
    const size_t g_sub = sub_cols / 128;
    const size_t g_off = col0 / 128;
    const auto* src_w = static_cast<const uint32_t*>(mt_w->host_ptr);
    std::vector<uint32_t> i4_packed(rows * w_sub);
    std::vector<uint16_t> i4_scales(rows * g_sub);

    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < rows; ++r) {
        const uint32_t* wr = src_w + r * w_tot + col0 / 8;
        uint32_t* wdst = i4_packed.data() + r * w_sub;
        uint16_t* sdst = i4_scales.data() + r * g_sub;
        for (size_t g = 0; g < g_sub; ++g) {
            float gsc = read_scale_val(mt_s, r * g_tot + g_off + g);
            half hsc = __float2half(gsc);
            std::memcpy(&sdst[g], &hsc, 2);
            uint8_t nib[128];
            for (size_t w = 0; w < 16; ++w) {
                uint32_t pk = wr[g * 16 + w];
                for (int n = 0; n < 8; ++n) nib[w * 8 + n] = static_cast<uint8_t>((pk >> (n * 4)) & 0xFu);
            }
            for (int j = 0; j < 16; ++j) {
                uint32_t pk = 0;
                for (int n = 0; n < 8; ++n) pk |= (static_cast<uint32_t>(nib[n * 16 + j]) << (n * 4));
                wdst[g * 16 + j] = pk;
            }
        }
    }
    void* dw = mem.alloc_vram(i4_packed.size() * 4, gpu_id);
    void* ds = mem.alloc_vram(i4_scales.size() * 2, gpu_id);
    cudaSetDevice(gpu_id);
    cudaMemcpy(dw, i4_packed.data(), i4_packed.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, i4_scales.data(), i4_scales.size() * 2, cudaMemcpyHostToDevice);
    *out_w = static_cast<uint32_t*>(dw);
    *out_s = static_cast<half*>(ds);
}

// FP8 Block-128 -> Lane-Strided W4A8 INT4-G128 (for Draft-Only DFly2.1 TP=2 MLP, 0 Target impact!)
void build_w4a8_lane_strided_from_fp8_rows(const MappedTensor* mt_w, const MappedTensor* mt_s,
                                           size_t row0, size_t sub_rows, size_t cols,
                                           int32_t gpu_id, TieredMemoryManager& mem,
                                           const uint32_t** out_w, const half** out_s) {
    if (!mt_w || !mt_s) return;
    const size_t words_per_row  = cols / 8;
    const size_t groups_per_row = cols / 128;
    const auto* src_w = static_cast<const uint8_t*>(mt_w->host_ptr);
    std::vector<uint32_t> i4_packed(sub_rows * words_per_row);
    std::vector<uint16_t> i4_scales(sub_rows * groups_per_row);

    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < sub_rows; ++r) {
        const size_t gr = row0 + r;
        const size_t nb = gr / 128;
        const uint8_t* wr = src_w + gr * cols;
        uint32_t* wdst = i4_packed.data() + r * words_per_row;
        uint16_t* sdst = i4_scales.data() + r * groups_per_row;
        for (size_t g = 0; g < groups_per_row; ++g) {
            const float bsc = read_scale_val(mt_s, nb * groups_per_row + g);
            float vals[128];
            float mx = 1e-8f;
            for (int k = 0; k < 128; ++k) {
                float v = fp8_e4m3_host_to_f32(wr[g * 128 + k]) * bsc;
                vals[k] = v;
                float a = std::fabs(v);
                if (a > mx) mx = a;
            }
            float sc = mx / 7.0f;
            float inv = 1.0f / sc;
            half hsc = __float2half(sc);
            std::memcpy(&sdst[g], &hsc, 2);
            for (int j = 0; j < 16; ++j) {
                uint32_t pk = 0;
                for (int n = 0; n < 8; ++n) {
                    int q = static_cast<int>(std::lrintf(vals[n * 16 + j] * inv)) + 8;
                    q = std::max(1, std::min(15, q));
                    pk |= (static_cast<uint32_t>(q) << (n * 4));
                }
                wdst[g * 16 + j] = pk;
            }
        }
    }
    void* dw = mem.alloc_vram(i4_packed.size() * 4, gpu_id);
    void* ds = mem.alloc_vram(i4_scales.size() * 2, gpu_id);
    cudaSetDevice(gpu_id);
    cudaMemcpy(dw, i4_packed.data(), i4_packed.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, i4_scales.data(), i4_scales.size() * 2, cudaMemcpyHostToDevice);
    *out_w = static_cast<uint32_t*>(dw);
    *out_s = static_cast<half*>(ds);
}

void build_w4a8_lane_strided_from_fp8_cols(const MappedTensor* mt_w, const MappedTensor* mt_s,
                                           size_t col0, size_t sub_cols, size_t rows, size_t total_cols,
                                           int32_t gpu_id, TieredMemoryManager& mem,
                                           const uint32_t** out_w, const half** out_s) {
    if (!mt_w || !mt_s) return;
    const size_t w_sub = sub_cols / 8;
    const size_t g_tot = total_cols / 128;
    const size_t g_sub = sub_cols / 128;
    const size_t g_off = col0 / 128;
    const auto* src_w = static_cast<const uint8_t*>(mt_w->host_ptr);
    std::vector<uint32_t> i4_packed(rows * w_sub);
    std::vector<uint16_t> i4_scales(rows * g_sub);

    #pragma omp parallel for schedule(static)
    for (size_t r = 0; r < rows; ++r) {
        const size_t nb = r / 128;
        const uint8_t* wr = src_w + r * total_cols + col0;
        uint32_t* wdst = i4_packed.data() + r * w_sub;
        uint16_t* sdst = i4_scales.data() + r * g_sub;
        for (size_t g = 0; g < g_sub; ++g) {
            const float bsc = read_scale_val(mt_s, nb * g_tot + g_off + g);
            float vals[128];
            float mx = 1e-8f;
            for (int k = 0; k < 128; ++k) {
                float v = fp8_e4m3_host_to_f32(wr[g * 128 + k]) * bsc;
                vals[k] = v;
                float a = std::fabs(v);
                if (a > mx) mx = a;
            }
            float sc = mx / 7.0f;
            float inv = 1.0f / sc;
            half hsc = __float2half(sc);
            std::memcpy(&sdst[g], &hsc, 2);
            for (int j = 0; j < 16; ++j) {
                uint32_t pk = 0;
                for (int n = 0; n < 8; ++n) {
                    int q = static_cast<int>(std::lrintf(vals[n * 16 + j] * inv)) + 8;
                    q = std::max(1, std::min(15, q));
                    pk |= (static_cast<uint32_t>(q) << (n * 4));
                }
                wdst[g * 16 + j] = pk;
            }
        }
    }
    void* dw = mem.alloc_vram(i4_packed.size() * 4, gpu_id);
    void* ds = mem.alloc_vram(i4_scales.size() * 2, gpu_id);
    cudaSetDevice(gpu_id);
    cudaMemcpy(dw, i4_packed.data(), i4_packed.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, i4_scales.data(), i4_scales.size() * 2, cudaMemcpyHostToDevice);
    *out_w = static_cast<uint32_t*>(dw);
    *out_s = static_cast<half*>(ds);
}

} // namespace

using namespace tp4_detail;

Status Tp4RankScratch::allocate(int32_t gpu_id, int32_t local_vocab,
                                int32_t max_h_loc, int32_t dense_inter_loc) {
    if (cudaSetDevice(gpu_id) != cudaSuccess) return Status::Error("cudaSetDevice failed");
    const size_t HL = static_cast<size_t>(std::max(16, max_h_loc));
    const size_t DI = static_cast<size_t>(std::max(3456, dense_inter_loc));
    auto ad = [](auto** p, size_t n) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(**p)) == cudaSuccess;
    };
    if (!ad(&streams_4xD, 4 * 3072) || !ad(&hidden_fp32, 3072) ||
        !ad(&normed_fp16, 3072) || !ad(&branch_out_fp32, 3072) ||
        !ad(&h_pre_4, 4) || !ad(&h_post_4, 4) ||
        !ad(&q_a_fp32, 1024) || !ad(&q_a_fp16, 1024) ||
        !ad(&q_full_fp32, HL * 256) || !ad(&q_buf, HL * 256) ||
        !ad(&kv_a_fp32, 576) || !ad(&c_kv_fp16, 512) || !ad(&k_rope_fp16, 64) ||
        !ad(&q_lat_buf, HL * 512) || !ad(&c_out_buf, HL * 512) ||
        !ad(&attn_out, HL * 256) || !ad(&gate_logits, HL * 256) ||
        !ad(&router_logits, 512) || !ad(&topk_ids, 16) || !ad(&topk_weights, 16) ||
        !ad(&latent_in, 1536) || !ad(&latent_partial, 1536) || !ad(&mid_batched_16xI, 16 * 1536) ||
        !ad(&mlp_gate, DI) || !ad(&mlp_up, DI) || !ad(&mlp_mid, DI) ||
        !ad(&local_logits, local_vocab) || !ad(&lora_rank_scratch, 128)) {
        return Status::Error("cudaMalloc failed in Tp4RankScratch");
    }
    return Status::OK();
}

void Tp4RankScratch::free_all(int32_t gpu_id) {
    cudaSetDevice(gpu_id);
    auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    fr(streams_4xD); fr(hidden_fp32); fr(normed_fp16); fr(branch_out_fp32);
    fr(h_pre_4); fr(h_post_4); fr(q_a_fp32); fr(q_a_fp16);
    fr(q_full_fp32); fr(q_buf); fr(kv_a_fp32); fr(c_kv_fp16); fr(k_rope_fp16);
    fr(q_lat_buf); fr(c_out_buf);
    fr(attn_out); fr(gate_logits); fr(router_logits); fr(topk_ids); fr(topk_weights);
    fr(latent_in); fr(latent_partial); fr(mid_batched_16xI);
    fr(mlp_gate); fr(mlp_up); fr(mlp_mid); fr(local_logits); fr(lora_rank_scratch);
}

Status Tp4PrefillScratch::allocate(int32_t gpu_id, int32_t m_max,
                                   int32_t max_h_loc, int32_t dense_inter_loc, int32_t moe_inter_loc) {
    if (cudaSetDevice(gpu_id) != cudaSuccess) return Status::Error("cudaSetDevice failed");
    max_m = m_max;
    const size_t M = static_cast<size_t>(m_max);
    const size_t HL = static_cast<size_t>(std::max(16, max_h_loc));
    const size_t DI = static_cast<size_t>(std::max(3456, dense_inter_loc));
    const size_t MI = static_cast<size_t>(std::max(384, moe_inter_loc));
    const size_t MG = MI >> 7; // 3 (TP=4), 4 (TP=3), 6 (TP=2)
    const size_t x_i8_cols = std::max<size_t>({4096ULL, HL * 256ULL, DI});
    auto ad = [](auto** p, size_t n) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(**p)) == cudaSuccess;
    };
    const size_t max_tiles = (M * 16 + 31) / 32 + 512;
    const size_t m_cap_2k    = std::min<size_t>(M, 2048);
    const size_t br_floats   = std::max<size_t>((M * 3072 + 1) / 2, m_cap_2k * 3072);
    const size_t q_lat_halfs = m_cap_2k * HL * 512;
    const size_t c_out_halfs = std::max<size_t>(m_cap_2k * HL * 512, M * (1536 + 1536 + 512) * 2);
    const size_t q_buf_halfs = std::max<size_t>(M * HL * 256, std::max<size_t>(m_cap_2k * DI, (M * 16 * MI + 1) / 2));
    if (!ad(&d_tok_ids, M) || !ad(&d_mm_pos, M * 3) || !ad(&streams_M4D, M * 4 * 3072) || !ad(&h_post_M4, M * 4) ||
        !ad(&normed_MD, M * 3072) || !ad(&x_i8_MD, M * x_i8_cols) || !ad(&x_scales_M, M) ||
        !ad(&branch_out_MD, br_floats) || !ad(&q_a_fp32, M * 1024) ||
        !ad(&kv_a_fp32, M * 576) || !ad(&q_buf, q_buf_halfs) || !ad(&q_lat, q_lat_halfs) ||
        !ad(&c_out, c_out_halfs) || !ad(&attn_out, M * HL * 256) ||
        !ad(&topk_ids, M * 16) || !ad(&topk_weights, M * 16) ||
        !ad(&mlp_gate, m_cap_2k * DI * 2) ||
        !ad(&moe_ws.counts, 512) || !ad(&moe_ws.offsets, 513) || !ad(&moe_ws.cursors, 512) ||
        !ad(&moe_ws.sorted_tok, M * 16) || !ad(&moe_ws.sorted_wt, M * 16) ||
        !ad(&moe_ws.tile_expert, max_tiles) || !ad(&moe_ws.tile_start, max_tiles) ||
        !ad(&moe_ws.tile_len, max_tiles) || !ad(&moe_ws.d_num_tiles, 1) ||
        !ad(&moe_ws.x_lat_i8, M * 1536) || !ad(&moe_ws.x_lat_scales, M * 12) ||
        !ad(&moe_ws.mid_sorted_scales, M * 16 * MG) ||
        !ad(&moe_ws.tok_slot_map, M * 16)) {
        return Status::Error("cudaMalloc failed in Tp4PrefillScratch on GPU " + std::to_string(gpu_id));
    }
    q_a_fp16 = nullptr;
    mlp_up = mlp_gate + m_cap_2k * DI; // Contiguous 2*min(M,2048)*DI floats: stages up to 48K UVA KV!
    // Non-overlapping aliases inside dead Attention buffers (0-byte extra VRAM, 256B+ aligned):
    latent_in_fp32       = reinterpret_cast<float*>(c_out);
    latent_out_fp32      = latent_in_fp32 + M * 1536;
    router_logits        = latent_out_fp32 + M * 1536;
    moe_ws.mid_sorted_i8 = reinterpret_cast<int8_t*>(q_buf);
    mlp_mid              = q_buf; // Layer 0 Dense only (mutually exclusive with MoE mid_sorted_i8 & Attention q_buf!)
    {
        // Zero-VRAM deterministic MoE Down gather / FP32 accumulation alias inside 100%-dead q_lat!
        // (Unlike mlp_gate/mlp_up which hold sh_m1_i8 & sh_m0_out during M>=1024 split-AR, q_lat is ALWAYS dead
        // during launch_sm75_w4a8_grouped_moe_prefill across ALL call sites: 16 MiB @1K / 32 MiB @>=2K!)
        const size_t q_lat_bytes = q_lat_halfs * sizeof(half);
        moe_ws.det_down_scratch = q_lat;
        moe_ws.det_down_max_m = static_cast<int32_t>(q_lat_bytes / (16ULL * 1536ULL * sizeof(half)));
    }
    if (!comm_stream) {
        cudaStreamCreateWithFlags(&comm_stream, cudaStreamNonBlocking);
    }
    if (!ev_comp0)    cudaEventCreateWithFlags(&ev_comp0, cudaEventDisableTiming);
    if (!ev_comp1)    cudaEventCreateWithFlags(&ev_comp1, cudaEventDisableTiming);
    if (!ev_ar0)      cudaEventCreateWithFlags(&ev_ar0, cudaEventDisableTiming);
    if (!ev_ar1)      cudaEventCreateWithFlags(&ev_ar1, cudaEventDisableTiming);
    if (!ev_dsa_rdy)  cudaEventCreateWithFlags(&ev_dsa_rdy, cudaEventDisableTiming);
    if (!ev_dsa_done) cudaEventCreateWithFlags(&ev_dsa_done, cudaEventDisableTiming);
    return Status::OK();
}

void Tp4PrefillScratch::free_all(int32_t gpu_id) {
    cudaSetDevice(gpu_id);
    if (comm_stream) { cudaStreamDestroy(comm_stream); comm_stream = nullptr; }
    if (ev_comp0)    { cudaEventDestroy(ev_comp0);     ev_comp0 = nullptr; }
    if (ev_comp1)    { cudaEventDestroy(ev_comp1);     ev_comp1 = nullptr; }
    if (ev_ar0)      { cudaEventDestroy(ev_ar0);       ev_ar0 = nullptr; }
    if (ev_ar1)      { cudaEventDestroy(ev_ar1);       ev_ar1 = nullptr; }
    if (ev_dsa_rdy)  { cudaEventDestroy(ev_dsa_rdy);   ev_dsa_rdy = nullptr; }
    if (ev_dsa_done) { cudaEventDestroy(ev_dsa_done);  ev_dsa_done = nullptr; }
    auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    fr(d_tok_ids); fr(d_mm_pos); fr(streams_M4D); fr(h_post_M4); fr(normed_MD); fr(x_i8_MD); fr(x_scales_M);
    fr(branch_out_MD); fr(q_a_fp32); q_a_fp16 = nullptr; fr(kv_a_fp32); fr(q_buf); fr(q_lat);
    fr(c_out); fr(attn_out); router_logits = nullptr; fr(topk_ids); fr(topk_weights);
    latent_in_fp32 = nullptr; latent_out_fp32 = nullptr; fr(mlp_gate); mlp_up = nullptr; mlp_mid = nullptr;
    fr(moe_ws.counts); fr(moe_ws.offsets); fr(moe_ws.cursors); fr(moe_ws.sorted_tok);
    fr(moe_ws.sorted_wt); fr(moe_ws.tile_expert); fr(moe_ws.tile_start); fr(moe_ws.tile_len);
    fr(moe_ws.d_num_tiles); fr(moe_ws.x_lat_i8); fr(moe_ws.x_lat_scales);
    fr(moe_ws.mid_sorted_fp16); moe_ws.mid_sorted_i8 = nullptr; fr(moe_ws.mid_sorted_scales);
    fr(moe_ws.down_sorted_fp16); fr(moe_ws.tok_slot_map);
    moe_ws.det_down_scratch = nullptr;
    moe_ws.det_down_max_m = 0;
    max_m = 0;
}

Status Tp4SpecScratch::allocate(int32_t gpu_id, int32_t local_vocab,
                                int32_t max_h_loc, int32_t dense_inter_loc, int32_t moe_inter_loc) {
    if (cudaSetDevice(gpu_id) != cudaSuccess) return Status::Error("cudaSetDevice failed");
    constexpr size_t M = cuda_ops::HT_SPEC_MAX_M; // 32
    const size_t HL = static_cast<size_t>(std::max(16, max_h_loc));
    const size_t DI = static_cast<size_t>(std::max(4608, dense_inter_loc));
    const size_t MI = static_cast<size_t>(std::max(384, moe_inter_loc));
    const size_t MG = MI >> 7;
    const size_t x_i8_cols = std::max<size_t>({6144ULL, HL * 256ULL, DI, MI + 2048ULL});
    const size_t split_h   = std::max<size_t>(8ULL, (HL + 1) / 2); // DSA heads <= ceil(32/N) <= ceil(max_h_loc/2)
    auto ad = [](auto** p, size_t n) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(**p)) == cudaSuccess;
    };
    if (!ad(&d_tok_ids, M) || !ad(&streams_M4D, M * 4 * 3072) || !ad(&h_post_M4, M * 4) ||
        !ad(&h_MD, M * 3072) || !ad(&target_postnorm_last, 3072) || !ad(&batch_anchor_h, 16 * 3072) ||
        !ad(&normed_MD, M * 3072) || !ad(&x_i8_MK, M * x_i8_cols) || !ad(&x_sc_M, M * 64) ||
        !ad(&ihc_partials, M * 32 * 9) ||
        !ad(&branch_MD, M * 3072) || !ad(&rup_scratch_MD, M * 3072) || !ad(&concat_M6144, M * 6144) ||
        !ad(&lc_down_fp32, std::max<size_t>(256, M * 8)) || !ad(&lc_down_fp16, 256) ||
        !ad(&q_a_fp32, M * 1024) || !ad(&q_a_fp16, M * 1024) || !ad(&kv_a_fp32, M * 576) ||
        !ad(&q_buf, M * HL * 256) || !ad(&q_lat, M * HL * 512) || !ad(&c_out, M * HL * 512) ||
        !ad(&mla_split_co, 8ULL * M * split_h * 512) || !ad(&mla_split_ml, 8ULL * M * split_h * 2) ||
        !ad(&attn_out, M * HL * 256) || !ad(&draft_kv_tail, M * 576) ||
        !ad(&router_logits, M * 512) || !ad(&topk_ids, M * 16) || !ad(&topk_weights, M * 16) ||
        !ad(&latent_fp32, M * 1536) || !ad(&latent_fp16, M * 1536) || !ad(&mlp_mid, M * DI) ||
        !ad(&local_logits, M * static_cast<size_t>(local_vocab)) ||
        !ad(&d_max_val, M) || !ad(&d_max_idx, M) || !ad(&d_conf_prob, M) || !ad(&unc_alpha_M2, M * 2) ||
        !ad(&moe_ws.unique_eids, 512) || !ad(&moe_ws.unique_off, 512) ||
        !ad(&moe_ws.unique_cnt, 512) || !ad(&moe_ws.route_tok, 512) ||
        !ad(&moe_ws.route_wt, 512) || !ad(&moe_ws.d_num_unique, 1) ||
        !ad(&moe_ws.mid_compact, 512 * MI) ||
        !ad(&moe_ws.x_g128_packed, M * 48 * 32) || !ad(&moe_ws.x_g128_sc, M * 48) ||
        !ad(&moe_ws.x_g128_sum8, M * 48) ||
        !ad(&moe_ws.mid_g128_packed, 512 * MG * 32) || !ad(&moe_ws.mid_g128_sc, 512 * MG) ||
        !ad(&moe_ws.mid_g128_sum8, 512 * MG) || !ad(&moe_ws.dn_compact, 512 * 1536)) {
        return Status::Error("cudaMalloc failed in Tp4SpecScratch on GPU " + std::to_string(gpu_id));
    }
    return Status::OK();
}

void Tp4SpecScratch::free_all(int32_t gpu_id) {
    cudaSetDevice(gpu_id);
    auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    fr(d_tok_ids); fr(streams_M4D); fr(h_post_M4); fr(h_MD); fr(target_postnorm_last); fr(batch_anchor_h);
    fr(normed_MD); fr(x_i8_MK); fr(x_sc_M); fr(ihc_partials);
    fr(branch_MD); fr(rup_scratch_MD); fr(concat_M6144); fr(lc_down_fp32); fr(lc_down_fp16);
    fr(q_a_fp32); fr(q_a_fp16); fr(kv_a_fp32); fr(q_buf); fr(q_lat); fr(c_out);
    fr(mla_split_co); fr(mla_split_ml);
    fr(attn_out); fr(draft_kv_tail); fr(router_logits); fr(topk_ids); fr(topk_weights);
    fr(latent_fp32); fr(latent_fp16); fr(mlp_mid); fr(local_logits);
    fr(d_max_val); fr(d_max_idx); fr(d_conf_prob); fr(unc_alpha_M2);
    fr(moe_ws.unique_eids); fr(moe_ws.unique_off); fr(moe_ws.unique_cnt);
    fr(moe_ws.route_tok); fr(moe_ws.route_wt); fr(moe_ws.d_num_unique);
    fr(moe_ws.mid_compact);
    fr(moe_ws.x_g128_packed); fr(moe_ws.x_g128_sc); fr(moe_ws.x_g128_sum8);
    fr(moe_ws.mid_g128_packed); fr(moe_ws.mid_g128_sc); fr(moe_ws.mid_g128_sum8);
    fr(moe_ws.dn_compact);
}

Hy41Tp4Runner::~Hy41Tp4Runner() {
    save_expert_hotness_profile();
    release_elastic_expert_slab();
    destroying_.store(true, std::memory_order_release);
    req_cv_.notify_all();
    if (sched_thread_.joinable()) sched_thread_.join();
    if (uva_trim_thread_.joinable()) uva_trim_thread_.join();
    if (engram_prewarm_thread_.joinable()) engram_prewarm_thread_.join();
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        if (graph_execs_[r])       { cudaGraphExecDestroy(graph_execs_[r]);       graph_execs_[r] = nullptr; }
        if (graphs_[r])            { cudaGraphDestroy(graphs_[r]);                graphs_[r] = nullptr; }
        if (top64_graph_execs_[r]) { cudaGraphExecDestroy(top64_graph_execs_[r]); top64_graph_execs_[r] = nullptr; }
        if (top64_graphs_[r])      { cudaGraphDestroy(top64_graphs_[r]);          top64_graphs_[r] = nullptr; }
        for (int m = 1; m <= 16; ++m) {
            if (verify_graph_execs_[m][r])   { cudaGraphExecDestroy(verify_graph_execs_[m][r]);   verify_graph_execs_[m][r] = nullptr; }
            if (verify_graphs_[m][r])        { cudaGraphDestroy(verify_graphs_[m][r]);            verify_graphs_[m][r] = nullptr; }
            if (verify_graph_execs_b_[m][r]) { cudaGraphExecDestroy(verify_graph_execs_b_[m][r]); verify_graph_execs_b_[m][r] = nullptr; }
            if (verify_graphs_b_[m][r])      { cudaGraphDestroy(verify_graphs_b_[m][r]);          verify_graphs_b_[m][r] = nullptr; }
        }
        for (int m = 1; m <= 7; ++m) {
            if (dfly_graph_execs_[m][r]) { cudaGraphExecDestroy(dfly_graph_execs_[m][r]); dfly_graph_execs_[m][r] = nullptr; }
            if (dfly_graphs_[m][r])      { cudaGraphDestroy(dfly_graphs_[m][r]);          dfly_graphs_[m][r] = nullptr; }
        }
        if (dfly_lc_m1_graph_execs_[r]) { cudaGraphExecDestroy(dfly_lc_m1_graph_execs_[r]); dfly_lc_m1_graph_execs_[r] = nullptr; }
        if (dfly_lc_m1_graphs_[r])      { cudaGraphDestroy(dfly_lc_m1_graphs_[r]);          dfly_lc_m1_graphs_[r] = nullptr; }
        if (dfly_lc_m2_graph_execs_[r]) { cudaGraphExecDestroy(dfly_lc_m2_graph_execs_[r]); dfly_lc_m2_graph_execs_[r] = nullptr; }
        if (dfly_lc_m2_graphs_[r])      { cudaGraphDestroy(dfly_lc_m2_graphs_[r]);          dfly_lc_m2_graphs_[r] = nullptr; }
        for (int b = 1; b <= 16; ++b) {
            if (dfly_batch_graph_execs_[b][r]) { cudaGraphExecDestroy(dfly_batch_graph_execs_[b][r]); dfly_batch_graph_execs_[b][r] = nullptr; }
            if (dfly_batch_graphs_[b][r])      { cudaGraphDestroy(dfly_batch_graphs_[b][r]);          dfly_batch_graphs_[b][r] = nullptr; }
        }
        for (int b = 1; b <= 32; ++b) {
            if (batch_graph_execs_[b][r])   { cudaGraphExecDestroy(batch_graph_execs_[b][r]);   batch_graph_execs_[b][r] = nullptr; }
            if (batch_graphs_[b][r])        { cudaGraphDestroy(batch_graphs_[b][r]);            batch_graphs_[b][r] = nullptr; }
            if (batch_graph_execs_b_[b][r]) { cudaGraphExecDestroy(batch_graph_execs_b_[b][r]); batch_graph_execs_b_[b][r] = nullptr; }
            if (batch_graphs_b_[b][r])      { cudaGraphDestroy(batch_graphs_b_[b][r]);          batch_graphs_b_[b][r] = nullptr; }
        }
        if (d_dsa_idx_scratch_[r])   { cudaFree(d_dsa_idx_scratch_[r]);   d_dsa_idx_scratch_[r] = nullptr; }
        if (d_kv_layer_ptrs_[r])     { cudaFree(d_kv_layer_ptrs_[r]);     d_kv_layer_ptrs_[r] = nullptr; }
        if (d_kv_layer_caps_[r])     { cudaFree(d_kv_layer_caps_[r]);     d_kv_layer_caps_[r] = nullptr; }
        if (d_kv_layer_is_swa_[r])   { cudaFree(d_kv_layer_is_swa_[r]);   d_kv_layer_is_swa_[r] = nullptr; }
        if (d_unc_u_attn_[r])        { cudaFree(d_unc_u_attn_[r]);        d_unc_u_attn_[r] = nullptr; }
        if (d_unc_v_attn_[r])        { cudaFree(d_unc_v_attn_[r]);        d_unc_v_attn_[r] = nullptr; }
        if (d_unc_u_ffn_[r])         { cudaFree(d_unc_u_ffn_[r]);         d_unc_u_ffn_[r] = nullptr; }
        if (d_unc_v_ffn_[r])         { cudaFree(d_unc_v_ffn_[r]);         d_unc_v_ffn_[r] = nullptr; }
        if (d_unc_q_ffn_[r])         { cudaFree(d_unc_q_ffn_[r]);         d_unc_q_ffn_[r] = nullptr; }
        if (d_uncensor_enabled_[r])  { cudaFree(d_uncensor_enabled_[r]);  d_uncensor_enabled_[r] = nullptr; }
        pf_[r].free_all(r);
        spec_[r].free_all(r);
        scratch_[r].free_all(r);
        if (streams_[r])     { cudaStreamDestroy(streams_[r]);        streams_[r] = nullptr; }
        if (aux_streams_[r]) { cudaStreamDestroy(aux_streams_[r]);    aux_streams_[r] = nullptr; }
        if (aux_start_ev_[r]){ cudaEventDestroy(aux_start_ev_[r]);    aux_start_ev_[r] = nullptr; }
        if (aux_done_ev_[r]) { cudaEventDestroy(aux_done_ev_[r]);     aux_done_ev_[r] = nullptr; }
        if (h_host_expert_slab_[r]) { cudaFreeHost(h_host_expert_slab_[r]); h_host_expert_slab_[r] = nullptr; d_host_expert_slab_[r] = nullptr; }
        if (d_expert_ptrs_[r])      { cudaFree(d_expert_ptrs_[r]);          d_expert_ptrs_[r] = nullptr; }
        if (h_expert_ptrs_[r])      { cudaFreeHost(h_expert_ptrs_[r]);      h_expert_ptrs_[r] = nullptr; }
        if (d_pf_stage_ptrs_[r])    { cudaFree(d_pf_stage_ptrs_[r]);        d_pf_stage_ptrs_[r] = nullptr; }
        if (h_pf_stage_ptrs_[r])    { cudaFreeHost(h_pf_stage_ptrs_[r]);    h_pf_stage_ptrs_[r] = nullptr; }
        if (d_elastic_slab_[r])     { cudaFree(d_elastic_slab_[r]);         d_elastic_slab_[r] = nullptr; }
        if (vit_[r].h_host_slab)       { cudaFreeHost(vit_[r].h_host_slab);       vit_[r].h_host_slab = nullptr; }
        if (h_lm_head_fp16_pinned_[r]) { cudaFreeHost(h_lm_head_fp16_pinned_[r]); h_lm_head_fp16_pinned_[r] = nullptr; }
    }
    cudaSetDevice(0);
    if (h_expert_touched_) { cudaFreeHost(h_expert_touched_); h_expert_touched_ = nullptr; d_expert_touched_ = nullptr; }
    if (ev_t0_) cudaEventDestroy(ev_t0_);
    if (ev_t1_) cudaEventDestroy(ev_t1_);
    if (ev_t2_) cudaEventDestroy(ev_t2_);
    if (ev_t3_) cudaEventDestroy(ev_t3_);
    if (ev_t4_) cudaEventDestroy(ev_t4_);
    if (h_embed_pinned_) { cudaFreeHost(h_embed_pinned_); h_embed_pinned_ = nullptr; }
    if (h_step_)         { cudaFreeHost(h_step_);         h_step_ = nullptr; }
    if (h_spec_state_)   { cudaFreeHost(h_spec_state_);   h_spec_state_ = nullptr; }
    if (h_batch_state_)  { cudaFreeHost(h_batch_state_);  h_batch_state_ = nullptr; }
    if (h_engram_small_) { cudaFreeHost(h_engram_small_); h_engram_small_ = nullptr; }
    if (h_spec_max_val_) { cudaFreeHost(h_spec_max_val_); h_spec_max_val_ = nullptr; }
    if (h_spec_max_idx_) { cudaFreeHost(h_spec_max_idx_); h_spec_max_idx_ = nullptr; }
    if (h_cpu_salience_gate_) { cudaFreeHost(h_cpu_salience_gate_); h_cpu_salience_gate_ = nullptr; d_cpu_salience_gate_ = nullptr; }
    if (h_hot_sel_toks_)      { cudaFreeHost(h_hot_sel_toks_);      h_hot_sel_toks_ = nullptr;      d_hot_sel_toks_ = nullptr; }
    if (h_patch_idx_)         { cudaFreeHost(h_patch_idx_);         h_patch_idx_ = nullptr;         d_patch_idx_ = nullptr; }
    if (h_dfly_conf_)       { cudaFreeHost(h_dfly_conf_);       h_dfly_conf_    = nullptr; }
    if (l1_uva_swa_pinned_) { cudaFreeHost(l1_uva_swa_pinned_); l1_uva_swa_pinned_ = nullptr; }
}

Status Hy41Tp4Runner::upload_layer_shard(int32_t l, int32_t rank, TieredMemoryManager& mem) {
    auto& w = shards_[rank][l];
    w.layer_id = l;
    w.attn_type = cfg_.layer_attn_types[l];
    w.is_moe = cfg_.is_moe_layer(l);
    const int32_t H = (w.attn_type == LayerAttnType::DSA_MLA)
        ? cfg_.num_attention_heads : cfg_.swa_num_attention_heads;
    const int32_t H_loc = rank_heads_cnt(H, rank);
    w.local_heads = H_loc;

    std::string p = "model.layers." + std::to_string(l) + ".";
    // Replicated tiny norms & iHC params (+ 1 0-ULP FP16 hc_fn)
    w.hc_attn_fn     = upload_fp32_full(loader_.find(p + "hc_attn_layer.hc_pre.hc_fn"), rank, mem);
    w.hc_attn_fn_f16 = upload_bf16_rows_fp16(loader_.find(p + "hc_attn_layer.hc_pre.hc_fn"), 0, 8, 4 * cfg_.hidden_size, rank, mem);
    w.hc_attn_base   = upload_fp32_full(loader_.find(p + "hc_attn_layer.hc_pre.hc_base"), rank, mem);
    w.hc_attn_scale  = upload_fp32_full(loader_.find(p + "hc_attn_layer.hc_pre.hc_scale"), rank, mem);
    w.hc_mlp_fn      = upload_fp32_full(loader_.find(p + "hc_mlp_layer.hc_pre.hc_fn"), rank, mem);
    w.hc_mlp_fn_f16  = upload_bf16_rows_fp16(loader_.find(p + "hc_mlp_layer.hc_pre.hc_fn"), 0, 8, 4 * cfg_.hidden_size, rank, mem);
    w.hc_mlp_base    = upload_fp32_full(loader_.find(p + "hc_mlp_layer.hc_pre.hc_base"), rank, mem);
    w.hc_mlp_scale   = upload_fp32_full(loader_.find(p + "hc_mlp_layer.hc_pre.hc_scale"), rank, mem);

    w.input_layernorm          = upload_fp32_full(loader_.find(p + "input_layernorm.weight"), rank, mem);
    w.post_attention_layernorm = upload_fp32_full(loader_.find(p + "post_attention_layernorm.weight"), rank, mem);
    w.post_proj_norm           = upload_fp32_full(loader_.find(p + "self_attn.post_proj_norm.weight"), rank, mem);

    // NVLink mode: 2-Way Row-Sharded q_a (512/GPU) & kv_a (288/GPU).
    // PCIe-only mode (AMD 2/3/4x): Full replicated q_a (1024) & kv_a (576) -> 0 AllGather barriers!
    const size_t pair_half = pcie_only_ ? 0 : static_cast<size_t>(rank & 1);
    const size_t qa_rows   = pcie_only_ ? 1024 : 512;
    const size_t kva_rows  = pcie_only_ ? 576  : 288;
    build_cert_int8_rows(loader_.find(p + "self_attn.q_a_proj.weight"), pair_half * 512, qa_rows, rank, mem, &w.q_a_proj_i8, &w.q_a_scales);
    w.q_a_layernorm  = upload_fp32_full(loader_.find(p + "self_attn.q_a_layernorm.weight"), rank, mem);
    build_cert_int8_rows(loader_.find(p + "self_attn.kv_a_proj_with_mqa.weight"), pair_half * 288, kva_rows, rank, mem, &w.kv_a_proj_i8, &w.kv_a_scales);
    w.kv_a_layernorm = upload_fp32_full(loader_.find(p + "self_attn.kv_a_layernorm.weight"), rank, mem);

    // Head-sharded Attention projections (asymmetric-safe for N=2/3/4!)
    const size_t h_off = static_cast<size_t>(rank_heads_off(H, rank));
    upload_split_kv_b_proj_i8(loader_.find(p + "self_attn.kv_b_proj.weight"),
                              h_off, H_loc, rank, mem,
                              &w.w_knope_T_i8, &w.w_knope_T_scales, &w.w_v_i8, &w.w_v_scales);
    w.learnable_sink = upload_fp32_slice(loader_.find(p + "self_attn.learnable_sink_param"), h_off, H_loc, rank, mem);

    // Load Official 12-Layer DSA Compressed Indexer (~4.97 MiB/layer = 59.66 MiB total!)
    if (w.attn_type == LayerAttnType::DSA_MLA) {
        std::string ip = p + "self_attn.compressed_indexer.";
        const auto* tkp = loader_.find(ip + "token_key_projection.weight");
        if (tkp) {
            w.dsa_idx.token_key_proj  = upload_bf16_rows_fp16(tkp, 0, 128, cfg_.hidden_size, rank, mem);
            w.dsa_idx.token_key_norm  = upload_fp32_full(loader_.find(ip + "token_key_norm.weight"), rank, mem);
            w.dsa_idx.intra_group_ape = upload_fp32_full(loader_.find(ip + "intra_group_ape"), rank, mem);
            w.dsa_idx.key_gate_proj   = upload_fp32_full(loader_.find(ip + "key_gate_projection.weight"), rank, mem);
            w.dsa_idx.key_value_proj  = upload_fp32_full(loader_.find(ip + "key_value_projection.weight"), rank, mem);
            w.dsa_idx.key_norm        = upload_fp32_full(loader_.find(ip + "key_norm.weight"), rank, mem);
            w.dsa_idx.query_proj      = upload_bf16_rows_fp16(loader_.find(ip + "query_projection.weight"), 0, 2048, 1024, rank, mem);
            w.dsa_idx.head_wt_proj    = upload_bf16_rows_fp16(loader_.find(ip + "head_weight_projection.weight"), 0, 16, cfg_.hidden_size, rank, mem);
            w.dsa_k_ring_4x128        = static_cast<float*>(mem.alloc_vram(4 * 128 * sizeof(float), rank));
            cudaSetDevice(rank);
            if (w.dsa_k_ring_4x128) cudaMemset(w.dsa_k_ring_4x128, 0, 4 * 128 * sizeof(float));
            w.dsa_idx.loaded = (w.dsa_idx.token_key_proj && w.dsa_idx.query_proj && w.dsa_idx.head_wt_proj && w.dsa_k_ring_4x128);
        }
    }

    const auto* qb_s = loader_.find(p + "self_attn.q_b_proj.weight_scale");
    if (qb_s) {
        build_cert_int8_from_fp8_rows(loader_.find(p + "self_attn.q_b_proj.weight"), qb_s,
                                      h_off * 256, static_cast<size_t>(H_loc) * 256, 1024, rank, mem,
                                      &w.q_b_proj_i8, &w.q_b_scales);
    } else {
        build_cert_int8_rows(loader_.find(p + "self_attn.q_b_proj.weight"),
                             h_off * 256, static_cast<size_t>(H_loc) * 256, rank, mem,
                             &w.q_b_proj_i8, &w.q_b_scales);
    }

    const auto* lg_s = loader_.find(p + "self_attn.linear_gate.weight_scale");
    if (lg_s) {
        build_cert_int8_from_fp8_rows(loader_.find(p + "self_attn.linear_gate.weight"), lg_s,
                                      h_off * 256, static_cast<size_t>(H_loc) * 256, cfg_.hidden_size, rank, mem,
                                      &w.linear_gate_i8, &w.linear_gate_scales);
    } else if (loader_.find(p + "self_attn.linear_gate.weight")) {
        build_cert_int8_rows(loader_.find(p + "self_attn.linear_gate.weight"),
                             h_off * 256, static_cast<size_t>(H_loc) * 256, rank, mem,
                             &w.linear_gate_i8, &w.linear_gate_scales);
    }

    const bool use_ov_l = has_unc_overlay_ && unc_overlay_ && (l >= unc_overlay_min_l_ && l <= unc_overlay_max_l_);
    const auto* ov_o = use_ov_l ? unc_overlay_->find(p + "self_attn.o_proj.weight") : nullptr;
    if (ov_o) {
        if (rank == 0) unc_overlay_applied_.fetch_add(1, std::memory_order_relaxed);
        build_cert_int8_cols(ov_o,
                             h_off * 256, static_cast<size_t>(H_loc) * 256,
                             cfg_.hidden_size, static_cast<size_t>(H) * 256, rank, mem,
                             &w.o_proj_i8, &w.o_proj_scales);
    } else if (const auto* op_s = loader_.find(p + "self_attn.o_proj.weight_scale")) {
        build_cert_int8_from_fp8_cols(loader_.find(p + "self_attn.o_proj.weight"), op_s,
                                      h_off * 256, static_cast<size_t>(H_loc) * 256,
                                      cfg_.hidden_size, static_cast<size_t>(H) * 256, rank, mem,
                                      &w.o_proj_i8, &w.o_proj_scales);
    } else {
        build_cert_int8_cols(loader_.find(p + "self_attn.o_proj.weight"),
                             h_off * 256, static_cast<size_t>(H_loc) * 256,
                             cfg_.hidden_size, static_cast<size_t>(H) * 256, rank, mem,
                             &w.o_proj_i8, &w.o_proj_scales);
    }

    if (!w.is_moe) {
        // Layer 0 Dense MLP: inter=13824 -> 6912/4608/3456 per GPU (all exact multiples of 128!)
        const size_t inter_loc = static_cast<size_t>(cfg_.dense_intermediate_size) / num_ranks_;
        const size_t i_off = static_cast<size_t>(rank) * inter_loc;
        build_cert_int8_rows(loader_.find(p + "mlp.gate_proj.weight"), i_off, inter_loc, rank, mem, &w.dense_gate_i8, &w.dense_gate_scales);
        build_cert_int8_rows(loader_.find(p + "mlp.up_proj.weight"),   i_off, inter_loc, rank, mem, &w.dense_up_i8,   &w.dense_up_scales);
        build_cert_int8_cols(loader_.find(p + "mlp.down_proj.weight"), i_off, inter_loc, cfg_.hidden_size, cfg_.dense_intermediate_size, rank, mem, &w.dense_down_i8, &w.dense_down_scales);
        w.post_fc2_norm = upload_fp32_full(loader_.find(p + "mlp.post_fc2_norm.weight"), rank, mem);
    } else {
        // NVLink mode: 2-Way Row-Sharded Router/RoutedDown/RoutedUp;
        // PCIe-only mode: Full replicated Router/RoutedDown/RoutedUp -> 0 extra PCIe barriers!
        const size_t rtr_rows = pcie_only_ ? static_cast<size_t>(cfg_.n_routed_experts)          : static_cast<size_t>(cfg_.n_routed_experts / 2);
        const size_t rdn_rows = pcie_only_ ? static_cast<size_t>(cfg_.routed_expert_hidden_size) : static_cast<size_t>(cfg_.routed_expert_hidden_size / 2);
        const size_t rup_rows = pcie_only_ ? static_cast<size_t>(cfg_.hidden_size)               : static_cast<size_t>(cfg_.hidden_size / 2);
        w.router_weight_fp16 = upload_bf16_rows_fp16(
            loader_.find(p + "mlp.gate.weight"),
            pair_half * (cfg_.n_routed_experts / 2), rtr_rows, cfg_.hidden_size, rank, mem);
        w.router_bias         = upload_fp32_full(loader_.find(p + "mlp.gate.e_score_correction_bias"), rank, mem);
        build_cert_int8_rows(loader_.find(p + "mlp.routed_expert_down_proj.weight"), pair_half * (cfg_.routed_expert_hidden_size / 2), rdn_rows, rank, mem, &w.routed_down_i8, &w.routed_down_scales);
        const auto* ov_rup = use_ov_l ? unc_overlay_->find(p + "mlp.routed_expert_up_proj.weight") : nullptr;
        if (ov_rup && rank == 0) unc_overlay_applied_.fetch_add(1, std::memory_order_relaxed);
        build_cert_int8_rows(ov_rup ? ov_rup : loader_.find(p + "mlp.routed_expert_up_proj.weight"),
                             pair_half * (cfg_.hidden_size / 2), rup_rows, rank, mem, &w.routed_up_i8, &w.routed_up_scales);

        const size_t sh_loc = static_cast<size_t>(1536 / num_ranks_); // 768 (TP=2), 512 (TP=3), 384 (TP=4)
        const size_t sh_off = static_cast<size_t>(rank) * sh_loc;
        build_cert_int8_rows(loader_.find(p + "mlp.shared_experts.gate_proj.weight"), sh_off, sh_loc, rank, mem, &w.shared_gate_i8, &w.shared_gate_scales);
        build_cert_int8_rows(loader_.find(p + "mlp.shared_experts.up_proj.weight"),   sh_off, sh_loc, rank, mem, &w.shared_up_i8,   &w.shared_up_scales);
        const auto* ov_sdn = use_ov_l ? unc_overlay_->find(p + "mlp.shared_experts.down_proj.weight") : nullptr;
        if (ov_sdn && rank == 0) unc_overlay_applied_.fetch_add(1, std::memory_order_relaxed);
        build_cert_int8_cols(ov_sdn ? ov_sdn : loader_.find(p + "mlp.shared_experts.down_proj.weight"),
                             sh_off, sh_loc, cfg_.hidden_size, 1536, rank, mem, &w.shared_down_i8, &w.shared_down_scales);
        w.combine_output_norm = upload_fp32_full(loader_.find(p + "mlp.combine_output_norm.weight"), rank, mem);
    }
    return Status::OK();
}

Status Hy41Tp4Runner::load_layer_experts_tp4(int32_t l, TieredMemoryManager& mem) {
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
    const int32_t I_loc = I / num_ranks_;                   // 768 (TP=2), 512 (TP=3), 384 (TP=4)
    const size_t dn_w_row = static_cast<size_t>(I_loc / 8);   // 96 / 64 / 48
    const size_t dn_s_row = static_cast<size_t>(I_loc / 128); //  6 /  4 /  3

    const size_t full_w_words = static_cast<size_t>(I) * (D / 8);
    const size_t full_s_elems = static_cast<size_t>(I) * (D / 128);
    const size_t gu_loc_w_words = static_cast<size_t>(I_loc) * (D / 8);
    const size_t gu_loc_s_elems = static_cast<size_t>(I_loc) * (D / 128);
    const size_t dn_loc_w_words = static_cast<size_t>(D) * dn_w_row;
    const size_t dn_loc_s_elems = static_cast<size_t>(D) * dn_s_row;

    const size_t gu_w_bytes = gu_loc_w_words * 4;
    const size_t gu_s_bytes = gu_loc_s_elems * 2;
    const size_t dn_w_bytes = dn_loc_w_words * 4;
    const size_t dn_s_bytes = dn_loc_s_elems * 2;
    const size_t shard_bytes = 2 * (gu_w_bytes + gu_s_bytes) + (dn_w_bytes + dn_s_bytes);

    // Per-rank staging buffers [num_ranks_][512 * shard_bytes]
    std::array<std::vector<uint8_t>, kMaxRanks> rank_bufs;
    for (int r = 0; r < num_ranks_; ++r) rank_bufs[r].resize(static_cast<size_t>(E) * shard_bytes);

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
            std::vector<uint32_t> tmp_dn_w(dn_loc_w_words);
            std::vector<uint16_t> tmp_dn_s(dn_loc_s_elems);
            for (int32_t e = e0; e < e1; ++e) {
                const uint32_t* eg_w = src_gu_w + static_cast<size_t>(e) * 2 * full_w_words;
                const uint16_t* eg_s = src_gu_s + static_cast<size_t>(e) * 2 * full_s_elems;
                const uint32_t* eu_w = src_gu_w + (static_cast<size_t>(e) * 2 + 1) * full_w_words;
                const uint16_t* eu_s = src_gu_s + (static_cast<size_t>(e) * 2 + 1) * full_s_elems;
                const uint32_t* ed_w = src_dn_w + static_cast<size_t>(e) * full_w_words;
                const uint16_t* ed_s = src_dn_s + static_cast<size_t>(e) * full_s_elems;

                for (int r = 0; r < num_ranks_; ++r) {
                    uint8_t* dst = rank_bufs[r].data() + static_cast<size_t>(e) * shard_bytes;
                    auto* d_Wg = reinterpret_cast<uint32_t*>(dst);
                    auto* d_Sg = reinterpret_cast<uint16_t*>(dst + gu_w_bytes);
                    auto* d_Wu = reinterpret_cast<uint32_t*>(dst + gu_w_bytes + gu_s_bytes);
                    auto* d_Su = reinterpret_cast<uint16_t*>(dst + 2 * gu_w_bytes + gu_s_bytes);
                    auto* d_Wd = reinterpret_cast<uint32_t*>(dst + 2 * (gu_w_bytes + gu_s_bytes));
                    auto* d_Sd = reinterpret_cast<uint16_t*>(dst + 2 * (gu_w_bytes + gu_s_bytes) + dn_w_bytes);

                    // Gate & Up: row-sharded [r*I_loc .. +I_loc, 1536]
                    WeightLoader::repack_int4_g128_lane_strided(eg_w + static_cast<size_t>(r) * gu_loc_w_words, d_Wg, I_loc, D);
                    WeightLoader::convert_bf16_to_fp16(eg_s + static_cast<size_t>(r) * gu_loc_s_elems, d_Sg, gu_loc_s_elems);
                    WeightLoader::repack_int4_g128_lane_strided(eu_w + static_cast<size_t>(r) * gu_loc_w_words, d_Wu, I_loc, D);
                    WeightLoader::convert_bf16_to_fp16(eu_s + static_cast<size_t>(r) * gu_loc_s_elems, d_Su, gu_loc_s_elems);

                    // Down: col-sharded [1536, r*I_loc .. +I_loc] (dn_w_row words & dn_s_row scales per row!)
                    for (int32_t row = 0; row < D; ++row) {
                        std::memcpy(tmp_dn_w.data() + static_cast<size_t>(row) * dn_w_row,
                                    ed_w + static_cast<size_t>(row) * (I / 8) + static_cast<size_t>(r) * dn_w_row, dn_w_row * 4);
                        std::memcpy(tmp_dn_s.data() + static_cast<size_t>(row) * dn_s_row,
                                    ed_s + static_cast<size_t>(row) * (I / 128) + static_cast<size_t>(r) * dn_s_row, dn_s_row * 2);
                    }
                    WeightLoader::repack_int4_g128_lane_strided(tmp_dn_w.data(), d_Wd, D, I_loc);
                    WeightLoader::convert_bf16_to_fp16(tmp_dn_s.data(), d_Sd, dn_loc_s_elems);
                }
            }
        });
    }
    for (auto& th : workers) th.join();

    // Direct 1-shot bulk upload into VRAM slab & Mapped Pinned-Host DDR4 slab!
    const int32_t moe_idx = l - cfg_.first_k_dense_replace;
    if (expert_cache_enabled_) {
        // 41-Layer Global Expert-Level LRU Hot VRAM Cache:
        //   Aux-loss-free load balancing assigns NEGATIVE e_score_correction_bias to naturally popular/hot
        //   experts (down to -0.46) and POSITIVE bias to rare/cold experts -> sort ASCENDING so the hottest
        //   vram_per_layer_ experts start resident in VRAM from token 1!
        const auto* bias_mt = loader_.find("model.layers." + std::to_string(l) + ".mlp.gate.e_score_correction_bias");
        std::vector<float> bias(static_cast<size_t>(E), 0.0f);
        if (bias_mt) {
            for (int32_t e = 0; e < E; ++e) bias[static_cast<size_t>(e)] = read_scale_val(bias_mt, static_cast<size_t>(e));
        }
        const size_t base_e = static_cast<size_t>(moe_idx) * static_cast<size_t>(E);
        bool has_freq = false;
        if (exp_touch_total_.size() >= base_e + static_cast<size_t>(E)) {
            for (int32_t e = 0; e < E; ++e) {
                if (exp_touch_total_[base_e + static_cast<size_t>(e)] > 0) { has_freq = true; break; }
            }
        }
        std::vector<int32_t> order(static_cast<size_t>(E));
        for (int32_t e = 0; e < E; ++e) order[static_cast<size_t>(e)] = e;
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            if (has_freq) {
                uint64_t fa = exp_touch_total_[base_e + static_cast<size_t>(a)];
                uint64_t fb = exp_touch_total_[base_e + static_cast<size_t>(b)];
                if (fa != fb) return fa > fb;
            }
            return bias[static_cast<size_t>(a)] > bias[static_cast<size_t>(b)];
        });

        const int32_t l_vram_cnt = (moe_idx < static_cast<int32_t>(vram_layer_cnt_.size())) ? vram_layer_cnt_[moe_idx] : vram_per_layer_;
        const int32_t l_vram_off = (moe_idx < static_cast<int32_t>(vram_layer_off_.size())) ? vram_layer_off_[moe_idx] : (moe_idx * vram_per_layer_);
        const int32_t l_host_cnt = E - l_vram_cnt;
        const int32_t l_host_off = (moe_idx < static_cast<int32_t>(host_layer_off_.size())) ? host_layer_off_[moe_idx] : (moe_idx * host_per_layer_);

        for (int32_t pos = 0; pos < l_vram_cnt; ++pos) {
            const int32_t e = order[static_cast<size_t>(pos)];
            exp_in_vram_[base_e + static_cast<size_t>(e)] = 1;
            exp_slot_[base_e + static_cast<size_t>(e)]    = l_vram_off + pos;
            exp_lru_[base_e + static_cast<size_t>(e)]     = static_cast<uint64_t>(l_vram_cnt - pos);
        }
        for (int32_t pos = 0; pos < l_host_cnt; ++pos) {
            const int32_t e = order[static_cast<size_t>(l_vram_cnt + pos)];
            exp_in_vram_[base_e + static_cast<size_t>(e)] = 0;
            exp_slot_[base_e + static_cast<size_t>(e)]    = expert_shadow_host_ ? e : (l_host_off + pos);
            exp_lru_[base_e + static_cast<size_t>(e)]     = 0;
        }

        std::vector<std::thread> up_ths;
        up_ths.reserve(static_cast<size_t>(num_ranks_));
        for (int r = 0; r < num_ranks_; ++r) {
            up_ths.emplace_back([&, r]() {
                cudaSetDevice(r);
                const size_t v_layer_off = static_cast<size_t>(l_vram_off) * shard_bytes;
                uint8_t* v_base = static_cast<uint8_t*>(mem.get_slab_base(r)) + v_layer_off;

                std::vector<uint8_t> v_stage(static_cast<size_t>(l_vram_cnt) * shard_bytes);
                for (int32_t pos = 0; pos < l_vram_cnt; ++pos) {
                    const int32_t e = order[static_cast<size_t>(pos)];
                    std::memcpy(v_stage.data() + static_cast<size_t>(pos) * shard_bytes,
                                rank_bufs[r].data() + static_cast<size_t>(e) * shard_bytes, shard_bytes);
                    h_expert_ptrs_[r][base_e + static_cast<size_t>(e)] = v_base + static_cast<size_t>(pos) * shard_bytes;
                }
                if (!v_stage.empty()) {
                    cudaMemcpy(v_base, v_stage.data(), v_stage.size(), cudaMemcpyHostToDevice);
                }
                if (expert_shadow_host_) {
                    // Immutable full host shadow: ALL 512 experts stay permanently in h_host_expert_slab_[r][base_e + e]
                    // -> eviction is a 0-byte pointer flip & promotion is a single 58us 1-way async H2D!
                    const size_t h_layer_off = base_e * shard_bytes;
                    std::memcpy(static_cast<uint8_t*>(h_host_expert_slab_[r]) + h_layer_off,
                                rank_bufs[r].data(), rank_bufs[r].size());
                    uint8_t* h_dev_base = d_host_expert_slab_[r] + h_layer_off;
                    for (int32_t pos = 0; pos < l_host_cnt; ++pos) {
                        const int32_t e = order[static_cast<size_t>(l_vram_cnt + pos)];
                        h_expert_ptrs_[r][base_e + static_cast<size_t>(e)] = h_dev_base + static_cast<size_t>(e) * shard_bytes;
                    }
                } else {
                    const size_t h_layer_off = static_cast<size_t>(l_host_off) * shard_bytes;
                    uint8_t* h_host_base = static_cast<uint8_t*>(h_host_expert_slab_[r]) + h_layer_off;
                    uint8_t* h_dev_base  = d_host_expert_slab_[r] + h_layer_off;
                    for (int32_t pos = 0; pos < l_host_cnt; ++pos) {
                        const int32_t e = order[static_cast<size_t>(l_vram_cnt + pos)];
                        std::memcpy(h_host_base + static_cast<size_t>(pos) * shard_bytes,
                                    rank_bufs[r].data() + static_cast<size_t>(e) * shard_bytes, shard_bytes);
                        h_expert_ptrs_[r][base_e + static_cast<size_t>(e)] = h_dev_base + static_cast<size_t>(pos) * shard_bytes;
                    }
                }
                cudaMemcpy(d_expert_ptrs_[r] + base_e, h_expert_ptrs_[r] + base_e,
                           static_cast<size_t>(E) * sizeof(uint8_t*), cudaMemcpyHostToDevice);

                shards_[r][l].expert_slab_ptr   = static_cast<const uint8_t*>(mem.get_slab_base(r));
                shards_[r][l].layer_slot_offset = 0;
                shards_[r][l].expert_ptrs       = d_expert_ptrs_[r] + base_e;
                shards_[r][l].expert_touched    = (r == 0) ? (d_expert_touched_ + base_e) : nullptr;
                gpu_slots_used_[r] += l_vram_cnt;
            });
        }
        for (auto& th : up_ths) th.join();
        return Status::OK();
    }

    const bool in_vram = (moe_idx < vram_moe_layers_);
    const int32_t slot_off = (in_vram ? moe_idx : (moe_idx - vram_moe_layers_)) * E;
    std::vector<std::thread> up_ths;
    for (int r = 0; r < num_ranks_; ++r) {
        up_ths.emplace_back([&, r]() {
            if (in_vram) {
                cudaSetDevice(r);
                uint8_t* dst_base = static_cast<uint8_t*>(mem.get_slab_base(r))
                                    + static_cast<size_t>(slot_off) * shard_bytes;
                cudaMemcpy(dst_base, rank_bufs[r].data(), rank_bufs[r].size(), cudaMemcpyHostToDevice);
                shards_[r][l].expert_slab_ptr = static_cast<const uint8_t*>(mem.get_slab_base(r));
                gpu_slots_used_[r] += E;
            } else {
                uint8_t* dst_base = static_cast<uint8_t*>(h_host_expert_slab_[r])
                                    + static_cast<size_t>(slot_off) * shard_bytes;
                std::memcpy(dst_base, rank_bufs[r].data(), rank_bufs[r].size());
                shards_[r][l].expert_slab_ptr = d_host_expert_slab_[r];
            }
            shards_[r][l].layer_slot_offset = slot_off;
        });
    }
    for (auto& th : up_ths) th.join();
    return Status::OK();
}

Status Hy41Tp4Runner::load_model(const std::string& model_dir,
                                 TieredMemoryManager& mem,
                                 const std::vector<int32_t>& gpu_numa_map,
                                 int32_t max_seq_len) {
    mem_ = &mem;
    gpu_numa_ = gpu_numa_map;
    num_ranks_ = static_cast<int32_t>(gpu_numa_map.size());
    if (num_ranks_ < 2 || num_ranks_ > kMaxRanks) {
        return Status::Error("Hy41Tp4Runner supports 2, 3, or 4 GPUs (got " + std::to_string(num_ranks_) + ")");
    }

    Status st = Hy41Config::LoadFromJsonFile(model_dir + "/config.json", cfg_);
    if (!st) return st;
    st = tokenizer_.load_from_json(model_dir + "/tokenizer.json");
    if (!st) return st;
    {
        const size_t vsz = tokenizer_.vocab_size();
        std::vector<std::string> pieces(vsz);
        for (size_t id = 0; id < vsz; ++id) {
            pieces[id] = tokenizer_.decode_token(static_cast<int32_t>(id));
        }
        SpecMemDrafter::init_vocab_syntax(pieces);
    }
    st = loader_.open_safetensors_dir(model_dir);
    if (!st) return st;

    // Enable zero-jitter spin-wait synchronization on all active GPUs (eliminates futex sleep wakeup latency!)
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaSetDeviceFlags(cudaDeviceScheduleSpin);
        cudaGetLastError(); // Ignore cudaErrorSetOnActiveProcess if context was already initialized
    }
    st = comm_.init(num_ranks_);
    if (!st) return st;
    pcie_only_ = comm_.pcie_only();

    // Compute exact per-rank vocab slices (aligned to 32 for warp-clean HeadScreen kernels!)
    //   N=2: 60416/60416 | N=3: 40288/40288/40256 | N=4: 30208x4
    {
        const int32_t base_v = ((cfg_.vocab_size + num_ranks_ - 1) / num_ranks_ + 31) & ~31;
        int32_t rem_v = cfg_.vocab_size;
        int32_t cur_off = 0;
        local_vocab_ = 0;
        for (int r = 0; r < num_ranks_; ++r) {
            int32_t cnt = (r + 1 < num_ranks_) ? std::min(base_v, rem_v) : rem_v;
            vocab_off_[r] = cur_off;
            vocab_cnt_[r] = cnt;
            cur_off += cnt;
            rem_v   -= cnt;
            local_vocab_ = std::max(local_vocab_, cnt);
        }
    }
    max_h_loc_       = rank_heads_cnt(cfg_.swa_num_attention_heads, 0);
    dense_inter_loc_ = cfg_.dense_intermediate_size / num_ranks_;
    moe_inter_loc_   = cfg_.moe_intermediate_size / num_ranks_;
    std::printf("[HuaTeng TP=%d] Mapped %zu tensors (%.2f GiB). Mode=%s | Heads=%d/%d | Dense=%d | MoE=%d | Vocab0=%d\n",
                num_ranks_, loader_.num_tensors(),
                static_cast<double>(loader_.total_mapped_bytes()) / (1024.0 * 1024.0 * 1024.0),
                pcie_only_ ? "Coherent-PCIe-AllReduce" : "NVLink2+UPI",
                rank_heads_cnt(cfg_.num_attention_heads, 0), max_h_loc_,
                dense_inter_loc_, moe_inter_loc_, vocab_cnt_[0]);

    // 1. Allocate zero-copy pinned embed_tokens [120832, 3072] FP16 (0 MiB VRAM!) & Tp4StepState
    const auto* emb_mt = loader_.find("model.embed_tokens.weight");
    if (!emb_mt) return Status::Error("Missing model.embed_tokens.weight");
    size_t emb_elems = static_cast<size_t>(cfg_.vocab_size) * cfg_.hidden_size;
    cudaSetDevice(0);
    if (cudaHostAlloc(&h_embed_pinned_, emb_elems * sizeof(half),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        return Status::Error("cudaHostAlloc failed for embed_tokens");
    }
    WeightLoader::convert_bf16_to_fp16(static_cast<const uint16_t*>(emb_mt->host_ptr),
                                       reinterpret_cast<uint16_t*>(h_embed_pinned_), emb_elems);

    if (cudaHostAlloc(&h_step_, sizeof(Tp4StepState),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&h_spec_state_, sizeof(Tp4SpecState),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&h_batch_state_, sizeof(Tp4BatchState),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        return Status::Error("cudaHostAlloc failed for Tp4StepState/Tp4SpecState/Tp4BatchState");
    }
    *h_step_ = Tp4StepState{};
    *h_spec_state_ = Tp4SpecState{};
    *h_batch_state_ = Tp4BatchState{};

    // 2. Streams, scratchpads, KV caches, and global head/norm/sharded Cert-INT8 LM Head
    const auto* lm_mt = loader_.find("lm_head.weight");
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaStreamCreateWithFlags(&streams_[r], cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&aux_streams_[r], cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&aux_start_ev_[r], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&aux_done_ev_[r], cudaEventDisableTiming);
        cudaHostGetDevicePointer(&d_embed_ptr_[r], h_embed_pinned_, 0);
        cudaHostGetDevicePointer(&d_step_ptr_[r], h_step_, 0);
        cudaHostGetDevicePointer(&d_spec_state_[r], h_spec_state_, 0);
        cudaHostGetDevicePointer(&d_batch_state_[r], h_batch_state_, 0);
        // DSA Compressed Indexer scratchpad sized for M=4096 prefill & full 1M native context (2 MiB/GPU!)
        size_t idx_scr_elems = std::max<size_t>(4096ULL * 128, 2064ULL + static_cast<size_t>(std::max(max_seq_len, kMaxUvaSeqLen)) / 4);
        cudaMalloc(&d_dsa_idx_scratch_[r], idx_scr_elems * sizeof(float));

        st = scratch_[r].allocate(r, local_vocab_, max_h_loc_, dense_inter_loc_);
        if (!st) return st;

        kv_caches_[r] = std::make_unique<HybridKvCache>();
        // On host-overflow tiers (TP < 4), default SWA KV slots to 8 (saves 146 MiB/GPU = +126 hot VRAM experts,
        // 0-ULP zero quality impact; overridable via HUATENG_MAX_BATCH_SLOTS=4..16, TP>=4 keeps full 16 slots!).
        const int32_t env_bslots = []() -> int32_t {
            const char* e = std::getenv("HUATENG_MAX_BATCH_SLOTS");
            return e ? std::clamp(std::atoi(e), 4, 16) : 0;
        }();
        const int32_t kv_batch_slots = (env_bslots > 0) ? env_bslots : ((num_ranks_ < 4) ? 8 : 16);
        st = kv_caches_[r]->init_layers(cfg_, 0, cfg_.num_hidden_layers, r, max_seq_len, kv_batch_slots);
        if (!st) return st;
        // Upload 42 layer KV metadata arrays once for 1-launch <6us tree KV compaction!
        {
            const int32_t NL = cfg_.num_hidden_layers;
            std::vector<half*>   h_ptrs(NL);
            std::vector<int32_t> h_caps(NL);
            std::vector<uint8_t> h_swa(NL);
            for (int l = 0; l < NL; ++l) {
                auto& kv = kv_caches_[r]->layer(l);
                h_ptrs[l] = static_cast<half*>(kv.kv_latent_vram);
                h_caps[l] = kv.max_tokens;
                h_swa[l]  = (kv.type == LayerAttnType::SLIDING_SWA) ? 1 : 0;
            }
            cudaMalloc(&d_kv_layer_ptrs_[r],   static_cast<size_t>(NL) * sizeof(half*));
            cudaMalloc(&d_kv_layer_caps_[r],   static_cast<size_t>(NL) * sizeof(int32_t));
            cudaMalloc(&d_kv_layer_is_swa_[r], static_cast<size_t>(NL) * sizeof(uint8_t));
            cudaMemcpy(d_kv_layer_ptrs_[r],   h_ptrs.data(), static_cast<size_t>(NL) * sizeof(half*),   cudaMemcpyHostToDevice);
            cudaMemcpy(d_kv_layer_caps_[r],   h_caps.data(), static_cast<size_t>(NL) * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_kv_layer_is_swa_[r], h_swa.data(),  static_cast<size_t>(NL) * sizeof(uint8_t), cudaMemcpyHostToDevice);
        }
        // Pre-allocate 64K Tier-2 NUMA-local Pinned Host UVA KV pool at startup (0 B VRAM, ~0.9 GiB/rank DDR4);
        // grows lazily on demand up to 1,048,576 (1M native context) when ultra-long prompts arrive.
        Status ust = kv_caches_[r]->ensure_uva_pool(cfg_, r, kInitUvaSeqLen);
        if (!ust) {
            std::fprintf(stderr, "[HuaTeng TP4] Warn: Tier-2 UVA pool alloc on GPU %d failed: %s\n",
                         r, ust.message.c_str());
        }

        d_hc_head_fn_[r]    = upload_fp32_full(loader_.find("model.hc_head.hc_head_fn"), r, mem);
        d_hc_head_base_[r]  = upload_fp32_full(loader_.find("model.hc_head.hc_head_base"), r, mem);
        d_hc_head_scale_[r] = upload_fp32_full(loader_.find("model.hc_head.hc_head_scale"), r, mem);
        d_final_norm_[r]    = upload_fp32_full(loader_.find("model.norm.weight"), r, mem);
        build_headscreen_lm_head_shard(lm_mt, static_cast<size_t>(vocab_off_[r]), vocab_cnt_[r],
                                       r, mem, &d_lm_head_fp16_[r], &d_lm_head_i4_[r], &d_lm_head_i4_s_[r],
                                       (num_ranks_ < 4) ? &h_lm_head_fp16_pinned_[r] : nullptr);

        shards_[r].resize(cfg_.num_hidden_layers);
    }

    cudaSetDevice(0);
    cudaEventCreate(&ev_t0_);
    cudaEventCreate(&ev_t1_);
    cudaEventCreate(&ev_t2_);
    cudaEventCreate(&ev_t3_);
    cudaEventCreate(&ev_t4_);

    // 3. Upload all 42 sharded non-expert layers across all active GPUs in parallel!
    std::vector<std::thread> sh_ths;
    std::array<Status, kMaxRanks> sh_st;
    for (int r = 0; r < num_ranks_; ++r) {
        sh_ths.emplace_back([&, r]() {
            for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
                auto s = upload_layer_shard(l, r, mem);
                if (!s) { sh_st[r] = s; return; }
            }
        });
    }
    for (auto& th : sh_ths) th.join();
    for (int r = 0; r < num_ranks_; ++r) if (!sh_st[r]) return sh_st[r];
    if (has_unc_overlay_) {
        const int32_t n_ov = unc_overlay_applied_.load(std::memory_order_relaxed);
        unc_overlay_.reset(); // Immediately unmap overlay file after Cert-INT8 GPU upload!
        has_unc_overlay_ = false;
        if (n_ov > 0) {
            uncensor_loaded_ = true;
            uncensor_default_.store(true);
            std::printf("[HuaTeng Uncensor] Exact BF16 Writer Overlay applied (%s | L%d..L%d | %d writers | 0 extra VRAM | 0 runtime overhead | default=ON)\n",
                        uncensor_pack_path_.c_str(), unc_overlay_min_l_, unc_overlay_max_l_, n_ov);
        }
    }

    // 4. Dynamic Layered Intra-Expert TP=N Allocation:
    //    - 4 GPUs (96/88 GB): 41/41 MoE layers 100% resident in VRAM (0 host overflow!)
    //    - 3 GPUs (72 GB):    ~32-33/41 MoE layers in VRAM + 8-9 layers in Mapped Pinned DDR4 Zero-Copy!
    //    - 2 GPUs (48 GB):    ~19-20/41 MoE layers in VRAM + 21-22 layers in Mapped Pinned DDR4 Zero-Copy!
    const int32_t num_moe_layers = cfg_.num_hidden_layers - cfg_.first_k_dense_replace; // 41
    const size_t shard_bytes = 3ULL * (static_cast<size_t>(moe_inter_loc_) * (cfg_.routed_expert_hidden_size / 8) * 4 +
                                       static_cast<size_t>(moe_inter_loc_) * (cfg_.routed_expert_hidden_size / 128) * 2);
    expert_bytes_per_shard_ = shard_bytes;
    const size_t layer_bytes = static_cast<size_t>(cfg_.n_routed_experts) * shard_bytes;
    const int32_t need_slots = num_moe_layers * cfg_.n_routed_experts; // 20,992
    const size_t total_expert_bytes = static_cast<size_t>(need_slots) * shard_bytes;

    size_t min_free_v = ~size_t(0);
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        size_t free_v = 0, total_v = 0;
        cudaMemGetInfo(&free_v, &total_v);
        min_free_v = std::min(min_free_v, free_v);
        std::printf("[HuaTeng TP=%d] GPU %d: Free VRAM before expert slab = %.2f GiB (all-41 need %.2f GiB, %.1f MiB/layer)\n",
                    num_ranks_, r, static_cast<double>(free_v) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(total_expert_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(layer_bytes) / (1024.0 * 1024.0));
    }
    if (min_free_v >= total_expert_bytes + 64ULL * 1024 * 1024) {
        vram_moe_layers_ = num_moe_layers;
    } else {
        // Reserve headroom for DFly2.1 + ViT + Engram + Spec/Prefill workspaces + HIP Graphs:
        //   N=3 (3x 7900 XTX): 1200 MiB reserve -> 33/41 VRAM + 8/41 Host (~600-900 MiB free post-load!)
        //   N=2 (2x 7900 XTX): 1300 MiB reserve -> 20/41 VRAM + 21/41 Host (~950-1050 MiB free post-load!)
        const size_t reserve_bytes = (num_ranks_ == 2) ? (1300ULL * 1024 * 1024) : (1200ULL * 1024 * 1024);
        const size_t avail = (min_free_v > reserve_bytes) ? (min_free_v - reserve_bytes) : 0;
        vram_moe_layers_ = std::clamp<int32_t>(static_cast<int32_t>(avail / layer_bytes), 0, num_moe_layers);
    }
    if (const char* env_vl = std::getenv("HUATENG_VRAM_MOE_LAYERS"); env_vl && env_vl[0] != '\0') {
        vram_moe_layers_ = std::clamp<int32_t>(std::atoi(env_vl), 0, num_moe_layers);
    }
    const int32_t host_moe_layers = num_moe_layers - vram_moe_layers_;
    const char* env_ec = std::getenv("HUATENG_EXPERT_CACHE");
    const bool want_expert_cache = (host_moe_layers > 0) && (!env_ec || std::atoi(env_ec) != 0);
    size_t vram_bytes = static_cast<size_t>(vram_moe_layers_) * layer_bytes;
    size_t host_bytes = static_cast<size_t>(host_moe_layers) * layer_bytes;

    if (want_expert_cache) {
        const int32_t E = cfg_.n_routed_experts; // 512
        // When Expert-LRU is active, AnyRes-ViT stages in zero-copy pinned DDR4 (0 MiB VRAM), freeing
        // +380..500 MiB/GPU for hot VRAM experts while preserving >= 660 MiB (TP=3) / >= 780 MiB (TP=2)
        // free on GPU 0 so M=4096 prefill scratch allocates in a single chunk with 0 HSA OOM fallbacks!
        const size_t ec_reserve = (num_ranks_ == 2) ? (1180ULL * 1024 * 1024) : (980ULL * 1024 * 1024);
        const size_t ec_avail   = (min_free_v > ec_reserve) ? (min_free_v - ec_reserve) : 0;
        int32_t vpl = static_cast<int32_t>(ec_avail / (static_cast<size_t>(num_moe_layers) * shard_bytes));
        if (num_ranks_ == 3 && vpl > 450) vpl = 450;
        if (const char* env_vpl = std::getenv("HUATENG_VRAM_EXPERTS_PER_LAYER"); env_vpl && env_vpl[0] != '\0') {
            vpl = std::clamp<int32_t>(std::atoi(env_vpl), 0, E);
        }
        if (vpl > 0 && vpl < E) {
            expert_cache_enabled_ = true;
            vram_per_layer_ = vpl;
            host_per_layer_ = E - vpl;
            vram_bytes = static_cast<size_t>(num_moe_layers) * static_cast<size_t>(vram_per_layer_) * shard_bytes;
            // Only enable full immutable host shadow (71.3 GiB pinned) on >= 384 GiB servers so 118 GiB
            // Engram mmap never gets evicted from Linux DDR4 page cache onto NVMe!
            uint64_t total_ram_gib = 0;
            if (FILE* mf = std::fopen("/proc/meminfo", "r")) {
                char buf[256];
                while (std::fgets(buf, sizeof(buf), mf)) {
                    unsigned long long kb = 0;
                    if (std::sscanf(buf, "MemTotal: %llu kB", &kb) == 1) {
                        total_ram_gib = static_cast<uint64_t>(kb / (1024ULL * 1024ULL));
                        break;
                    }
                }
                std::fclose(mf);
            }
            const char* env_sh = std::getenv("HUATENG_EXPERT_SHADOW_HOST");
            expert_shadow_host_ = env_sh ? (std::atoi(env_sh) != 0) : (total_ram_gib >= 384ULL);
            host_bytes = expert_shadow_host_
                ? total_expert_bytes
                : ((static_cast<size_t>(num_moe_layers) * static_cast<size_t>(host_per_layer_) + static_cast<size_t>(kSpareHostSlots)) * shard_bytes);
            exp_in_vram_.assign(static_cast<size_t>(need_slots), 0);
            exp_slot_.assign(static_cast<size_t>(need_slots), 0);
            exp_lru_.assign(static_cast<size_t>(need_slots), 0);
            exp_miss_cnt_.assign(static_cast<size_t>(need_slots), 0);
            exp_touch_total_.assign(static_cast<size_t>(need_slots), 0);
            exp_profile_path_ = model_dir + "/.huateng_expert_hotness_v1.bin";
            auto try_load_prof = [&](const std::string& path) -> bool {
                FILE* fp = std::fopen(path.c_str(), "rb");
                if (!fp) return false;
                uint64_t hdr[3] = {};
                bool ok = (std::fread(hdr, sizeof(uint64_t), 3, fp) == 3 &&
                           hdr[0] == 0x4854455850463031ULL &&
                           hdr[1] == static_cast<uint64_t>(num_moe_layers) &&
                           hdr[2] == static_cast<uint64_t>(E) &&
                           std::fread(exp_touch_total_.data(), sizeof(uint64_t), static_cast<size_t>(need_slots), fp) == static_cast<size_t>(need_slots));
                std::fclose(fp);
                if (!ok) exp_touch_total_.assign(static_cast<size_t>(need_slots), 0);
                return ok;
            };
            bool prof_loaded = try_load_prof(exp_profile_path_) || try_load_prof("/tmp/huateng_expert_hotness_v1.bin");
            if (prof_loaded) {
                uint64_t tot_t = 0;
                for (uint64_t v : exp_touch_total_) tot_t += v;
                exp_profile_saved_at_ = tot_t;
                std::printf("[HuaTeng Expert-LRU] Loaded calibrated hotness profile (%llu historical routes -> instant ~97%%+ cold-boot hit rate!)\n",
                            static_cast<unsigned long long>(tot_t));
            }
            // Keep uniform base VRAM across all 41 layers (prevents OOD middle-layer starvation on Prose/C=4!),
            // while acquire_elastic_expert_slab() allocates the extra +325..401 elastic slots GLOBALLY by hotness!
            vram_layer_cnt_.assign(static_cast<size_t>(num_moe_layers), vram_per_layer_);
            vram_layer_off_.assign(static_cast<size_t>(num_moe_layers), 0);
            host_layer_cnt_.assign(static_cast<size_t>(num_moe_layers), host_per_layer_);
            host_layer_off_.assign(static_cast<size_t>(num_moe_layers), 0);
            int32_t v_cur = 0, h_cur = 0;
            for (int32_t m = 0; m < num_moe_layers; ++m) {
                vram_layer_off_[static_cast<size_t>(m)] = v_cur;
                v_cur += vram_layer_cnt_[static_cast<size_t>(m)];
                host_layer_cnt_[static_cast<size_t>(m)] = E - vram_layer_cnt_[static_cast<size_t>(m)];
                host_layer_off_[static_cast<size_t>(m)] = h_cur;
                h_cur += host_layer_cnt_[static_cast<size_t>(m)];
            }
            exp_free_host_slots_.clear();
            exp_pending_host_slots_.clear();
            if (!expert_shadow_host_) {
                const int32_t spare_base = num_moe_layers * host_per_layer_;
                exp_free_host_slots_.reserve(kSpareHostSlots);
                for (int32_t s = 0; s < kSpareHostSlots; ++s) exp_free_host_slots_.push_back(spare_base + s);
            }
            exp_lru_clock_ = static_cast<uint64_t>(vram_per_layer_) + 1;
            exp_swap_cursor_ = 0;
            exp_cache_hits_ = 0;
            exp_cache_misses_ = 0;
            exp_cache_swaps_ = 0;
        }
    }

    if (expert_cache_enabled_) {
        std::printf("[HuaTeng TP=%d Expert-LRU%s] 41/41 MoE layers cached: %d/%d experts/layer in VRAM (%.1f%%, %.2f GiB/GPU) + %s in Pinned DDR4 (%.2f GiB/GPU)\n",
                    num_ranks_, expert_shadow_host_ ? "-ZeroEvict" : "",
                    vram_per_layer_, cfg_.n_routed_experts,
                    100.0 * static_cast<double>(vram_per_layer_) / static_cast<double>(cfg_.n_routed_experts),
                    static_cast<double>(vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                    expert_shadow_host_ ? "512/layer immutable shadow" : (std::to_string(host_per_layer_) + "/layer overflow").c_str(),
                    static_cast<double>(host_bytes) / (1024.0 * 1024.0 * 1024.0));
    } else {
        std::printf("[HuaTeng TP=%d Tiering] %d/%d MoE layers in VRAM (%.2f GiB/GPU) + %d/%d in Mapped Pinned DDR4 (%.2f GiB/GPU)\n",
                    num_ranks_, vram_moe_layers_, num_moe_layers,
                    static_cast<double>(vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                    host_moe_layers, num_moe_layers,
                    static_cast<double>(host_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    if (expert_cache_enabled_) {
        cudaSetDevice(0);
        if (cudaHostAlloc(&h_expert_touched_, static_cast<size_t>(need_slots),
                          cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            return Status::Error("cudaHostAlloc failed for h_expert_touched_");
        }
        std::memset(h_expert_touched_, 0, static_cast<size_t>(need_slots));
        cudaHostGetDevicePointer(&d_expert_touched_, h_expert_touched_, 0);
    }

    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        if (vram_bytes > 0) {
            st = mem.init_hot_slab(r, gpu_numa_[r], vram_bytes, shard_bytes);
            if (!st) return st;
        }
        if (host_bytes > 0) {
            cudaError_t herr = cudaHostAlloc(&h_host_expert_slab_[r], host_bytes,
                                             cudaHostAllocMapped | cudaHostAllocPortable);
            if (herr != cudaSuccess) {
                return Status::Error("cudaHostAlloc failed for pinned MoE overflow slab on GPU " + std::to_string(r));
            }
            cudaHostGetDevicePointer(&d_host_expert_slab_[r], h_host_expert_slab_[r], 0);
        }
        if (expert_cache_enabled_) {
            if (cudaMalloc(&d_expert_ptrs_[r], static_cast<size_t>(need_slots) * sizeof(uint8_t*)) != cudaSuccess ||
                cudaHostAlloc(&h_expert_ptrs_[r], static_cast<size_t>(need_slots) * sizeof(uint8_t*),
                              cudaHostAllocPortable) != cudaSuccess ||
                cudaMalloc(&d_pf_stage_ptrs_[r], static_cast<size_t>(need_slots) * sizeof(uint8_t*)) != cudaSuccess ||
                cudaHostAlloc(&h_pf_stage_ptrs_[r], static_cast<size_t>(need_slots) * sizeof(uint8_t*),
                              cudaHostAllocPortable) != cudaSuccess) {
                return Status::Error("Expert-LRU buffer alloc failed on GPU " + std::to_string(r));
            }
        }
    }

    // 5. Repack & upload all 20,992 Intra-Expert TP=N shards (ZERO router skew!)
    std::printf("[HuaTeng TP=%d] Repacking & sharding all 20,992 INT4 experts (I_loc=%d, 0%% skew!)...\n",
                num_ranks_, moe_inter_loc_);
    for (int l = 1; l < cfg_.num_hidden_layers; ++l) {
        st = load_layer_experts_tp4(l, mem);
        if (!st) return st;
        if (l % 10 == 0 || l == cfg_.num_hidden_layers - 1) {
            std::printf("  Sharded experts through layer %d / %d\n", l, cfg_.num_hidden_layers - 1);
        }
    }

    // 6. Load TP=N DFly2.1 5-Layer Parallel Drafter (~230-350 MiB/GPU; reuses target lm_head!)
    cudaSetDevice(0);
    cudaHostAlloc(&h_spec_max_val_, kMaxRanks * cuda_ops::HT_SPEC_MAX_M * sizeof(float), cudaHostAllocPortable);
    cudaHostAlloc(&h_spec_max_idx_, kMaxRanks * cuda_ops::HT_SPEC_MAX_M * sizeof(int32_t), cudaHostAllocPortable);
    cudaHostAlloc(&h_dfly_conf_, cuda_ops::HT_SPEC_MAX_M * sizeof(float), cudaHostAllocPortable);
    for (int r = 0; r < num_ranks_; ++r) {
        st = spec_[r].allocate(r, local_vocab_, max_h_loc_, dense_inter_loc_, moe_inter_loc_);
        if (!st) return st;
    }
    auto dfly_st = load_dfly_tp4(mem);
    if (!dfly_st) {
        std::fprintf(stderr, "[HuaTeng] DFly2.1 load skipped: %s (SpecMem + baseline still active)\n",
                     dfly_st.message.c_str());
    }

    // 7. Load TP=4 FP16 27-Layer AnyRes-ViT + Perceive Projector (~245 MiB/GPU!)
    auto vit_st = load_vit_tp4(mem);
    if (!vit_st) {
        std::fprintf(stderr, "[HuaTeng] AnyRes-ViT load skipped: %s\n", vit_st.message.c_str());
    }

    // 8. Load Native Zero-VRAM-Table 4-Layer 63.5B Engram (118.2 GiB mmap DDR4 + ~23.8 MiB/GPU!)
    auto eng_st = load_engram_tp4(mem);
    if (!eng_st) {
        std::fprintf(stderr, "[HuaTeng] Engram load skipped: %s\n", eng_st.message.c_str());
    }

    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        size_t free_v = 0, total_v = 0;
        cudaMemGetInfo(&free_v, &total_v);
        int32_t idx_cnt = 0;
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) if (shards_[r][l].dsa_idx.loaded) ++idx_cnt;
        std::printf("[HuaTeng TP=%d] GPU %d READY: %d/%d VRAM experts (+%d host) + DFly2.1=%s + DSAIdx=%d/12 + ViT=%s + Engram=%s, %.0f MiB free\n",
                    num_ranks_, r, gpu_slots_used_[r], need_slots, need_slots - gpu_slots_used_[r],
                    dfly_[r].loaded ? "ON" : "OFF",
                    idx_cnt, vit_[r].loaded ? "ON" : "OFF", engram_loaded_ ? "ON" : "OFF",
                    static_cast<double>(free_v) / (1024.0 * 1024.0));
    }

    think_end_toks_.clear();
    think_end_toks_.push_back(120030); // Exact Hy4.1 special token ID for '</think:opensource>'
    think_close_cue_toks_ = tokenizer_.encode("\nFinal answer:\n", false);
    if (think_close_cue_toks_.size() > 5) think_close_cue_toks_.resize(5);
    think_close_cue_toks_.push_back(120030);
    if (expert_cache_enabled_) {
        exp_elastic_host_slot_.assign(static_cast<size_t>(num_moe_layers) * static_cast<size_t>(cfg_.n_routed_experts), -1);
        acquire_elastic_expert_slab();
    }
    // Runtime Tier-2 UVA context ceiling: full 1M on 4-GPU VRAM-resident configs (CUDA 4x2080Ti & 4x7900XTX),
    // safe 512K default on tight-VRAM HIP expert-cache configs (2/3x 7900XTX) to avoid KFD page-table OOM.
    // Overridable via HUATENG_MAX_UVA_TOKENS (clamped to [kInitUvaSeqLen, kMaxUvaSeqLen]).
    max_uva_seq_len_ = kMaxUvaSeqLen;
#if defined(HUATENG_USE_HIP)
    if (expert_cache_enabled_) {
        max_uva_seq_len_ = 524288; // 512K default on tight-VRAM 2/3-GPU ROCm (21.4 GiB pinned on TP=3)
    }
#endif
    if (const char* env_max_uva = std::getenv("HUATENG_MAX_UVA_TOKENS"); env_max_uva && env_max_uva[0]) {
        const int32_t req_cap = std::atoi(env_max_uva);
        if (req_cap >= kInitUvaSeqLen) {
            max_uva_seq_len_ = std::min(kMaxUvaSeqLen, req_cap);
        }
    }
    std::printf("[HuaTeng Tier-2 UVA] Context ceiling: %dK tokens (init=%dK, env HUATENG_MAX_UVA_TOKENS)\n",
                max_uva_seq_len_ / 1024, kInitUvaSeqLen / 1024);

    // Auto-size Tier-3 Zero-TTM Host DDR4 Prefix Cache from live MemAvailable (up to 96 GiB / 128 slots on 256 GB RAM!)
    tier3_max_bytes_ = 16ULL * 1024 * 1024 * 1024;
    tier3_max_slots_ = 32;
#if defined(__linux__)
    {
        size_t mem_avail_b = 0;
        if (FILE* fp = std::fopen("/proc/meminfo", "r")) {
            char line[256];
            while (std::fgets(line, sizeof(line), fp)) {
                unsigned long long kb = 0;
                if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                    mem_avail_b = static_cast<size_t>(kb) * 1024ULL;
                    break;
                }
            }
            std::fclose(fp);
        }
        // Keep >= 32 GiB headroom for OS + dynamic Tier-2 UVA growth; use up to 60% of remaining spare DDR4.
        constexpr size_t kReserveBytes = 32ULL * 1024 * 1024 * 1024;
        if (mem_avail_b > kReserveBytes + 16ULL * 1024 * 1024 * 1024) {
            const size_t auto_b = ((mem_avail_b - kReserveBytes) * 6ULL) / 10ULL;
            tier3_max_bytes_ = std::clamp<size_t>(auto_b, 16ULL * 1024 * 1024 * 1024, kMaxTier3UvaBytes);
        }
    }
#endif
    if (const char* env_t3 = std::getenv("HUATENG_TIER3_GB"); env_t3 && env_t3[0]) {
        const long long gb = std::atoll(env_t3);
        if (gb >= 4) {
            tier3_max_bytes_ = std::min<size_t>(static_cast<size_t>(gb) * 1024ULL * 1024ULL * 1024ULL, kMaxTier3UvaBytes);
        }
    }
    tier3_max_slots_ = std::clamp<size_t>(tier3_max_bytes_ / (512ULL * 1024ULL * 1024ULL), 24, kMaxTier3Slots);
    std::printf("[HuaTeng Tier-3 RAM] Auto-sized Zero-TTM Prefix Cache: %.1f GiB / %zu slots (0 B VRAM, 0 B pinned TTM, env HUATENG_TIER3_GB)\n",
                static_cast<double>(tier3_max_bytes_) / (1024.0 * 1024.0 * 1024.0), tier3_max_slots_);
    loaded_ = true;
    return Status::OK();
}

Status Hy41Tp4Runner::load_dfly_tp4(TieredMemoryManager& mem) {
    if (!loader_.find("model.dfly_layers.0.input_layernorm.weight")) {
        return Status::Error("No model.dfly_layers.* tensors found in checkpoint");
    }
    static constexpr int32_t kTargetKvLayers[5] = {25, 29, 33, 37, 41};
    std::vector<std::thread> ths;
    std::array<Status, kMaxRanks> statuses;
    for (int r = 0; r < num_ranks_; ++r) {
        ths.emplace_back([&, r]() {
            cudaSetDevice(r);
            size_t free_v = 0, total_v = 0;
            cudaMemGetInfo(&free_v, &total_v);
            if (free_v < 300ULL * 1024 * 1024) {
                statuses[r] = Status::Error("Insufficient VRAM for DFly2.1 on GPU " + std::to_string(r));
                return;
            }
            auto& df = dfly_[r];
            df.num_layers = 5;
            df.inter_local  = 9216 / num_ranks_; // 4608 (TP=2), 3072 (TP=3), 2304 (TP=4)
            // On PCIe-only GPUs (e.g. 4x 7900 XTX with 2.5 GiB free/GPU), replicate tiny 14.4 MB LC MLP
            // (lc_inter_loc = 3072) to eliminate 100% of cross-GPU PCIe AllReduces in DFly2.1 Stage-2!
            df.lc_inter_loc = pcie_only_ ? 3072 : (3072 / num_ranks_);
            df.mask_token_id = 120009;
            df.rms_eps = 1e-5f;

            // MTP Fusion (eh_proj [3072, 6144] -> 18 MiB Cert-INT8 + enorm/hnorm/gate/gate1/gate2)
            build_cert_int8_rows(loader_.find("model.dfly_layers.mtp_fusion.eh_proj.weight"),
                                 0, cfg_.hidden_size, r, mem, &df.eh_proj_i8, &df.eh_proj_scales);
            df.enorm_w    = upload_fp32_full(loader_.find("model.dfly_layers.mtp_fusion.enorm.weight"), r, mem);
            df.hnorm_w    = upload_fp32_full(loader_.find("model.dfly_layers.mtp_fusion.hnorm.weight"), r, mem);
            df.mtp_gate   = upload_fp32_full(loader_.find("model.dfly_layers.mtp_fusion.gate"), r, mem);
            df.mtp_gate1  = upload_fp32_full(loader_.find("model.dfly_layers.mtp_fusion.gate1"), r, mem);
            df.mtp_gate2  = upload_fp32_full(loader_.find("model.dfly_layers.mtp_fusion.gate2"), r, mem);
            df.final_norm = upload_fp32_full(loader_.find("model.dfly_layers.final_norm.weight"), r, mem);

            const size_t pair_half = pcie_only_ ? 0 : static_cast<size_t>(r & 1);
            const size_t qa_rows   = pcie_only_ ? 1024 : 512;
            const size_t kva_rows  = pcie_only_ ? 576  : 288;
            const int32_t df_h_loc = rank_heads_cnt(32, r);
            const size_t  df_h_off = static_cast<size_t>(rank_heads_off(32, r));
            for (int l = 0; l < 5; ++l) {
                auto& dl = df.layers[l];
                dl.target_kv_layer = kTargetKvLayers[l];
                dl.local_heads = df_h_loc;
                std::string p = "model.dfly_layers." + std::to_string(l) + ".";

                dl.input_layernorm          = upload_fp32_full(loader_.find(p + "input_layernorm.weight"), r, mem);
                dl.post_attention_layernorm = upload_fp32_full(loader_.find(p + "post_attention_layernorm.weight"), r, mem);
                dl.post_proj_norm           = upload_fp32_full(loader_.find(p + "self_attn.post_proj_norm.weight"), r, mem);

                build_cert_int8_rows(loader_.find(p + "self_attn.q_a_proj.weight"), pair_half * 512, qa_rows, r, mem, &dl.q_a_proj_i8, &dl.q_a_scales);
                dl.q_a_layernorm = upload_fp32_full(loader_.find(p + "self_attn.q_a_layernorm.weight"), r, mem);
                build_cert_int8_rows(loader_.find(p + "self_attn.kv_a_proj_with_mqa.weight"), pair_half * 288, kva_rows, r, mem, &dl.kv_a_proj_i8, &dl.kv_a_scales);
                dl.kv_a_layernorm = upload_fp32_full(loader_.find(p + "self_attn.kv_a_layernorm.weight"), r, mem);

                upload_split_kv_b_proj_i8(loader_.find(p + "self_attn.kv_b_proj.weight"),
                                          df_h_off, df_h_loc, r, mem,
                                          &dl.w_knope_T_i8, &dl.w_knope_T_scales, &dl.w_v_i8, &dl.w_v_scales);
                dl.learnable_sink = upload_fp32_slice(loader_.find(p + "self_attn.learnable_sink_param"), df_h_off, df_h_loc, r, mem);

                build_cert_int8_from_fp8_rows(
                    loader_.find(p + "self_attn.q_b_proj.weight"),
                    loader_.find(p + "self_attn.q_b_proj.weight_scale"),
                    df_h_off * 256, static_cast<size_t>(df_h_loc) * 256, 1024, r, mem, &dl.q_b_proj_i8, &dl.q_b_scales);
                build_cert_int8_from_fp8_rows(
                    loader_.find(p + "self_attn.linear_gate.weight"),
                    loader_.find(p + "self_attn.linear_gate.weight_scale"),
                    df_h_off * 256, static_cast<size_t>(df_h_loc) * 256, cfg_.hidden_size, r, mem, &dl.linear_gate_i8, &dl.linear_gate_scales);
                build_cert_int8_from_fp8_cols(
                    loader_.find(p + "self_attn.o_proj.weight"),
                    loader_.find(p + "self_attn.o_proj.weight_scale"),
                    df_h_off * 256, static_cast<size_t>(df_h_loc) * 256, cfg_.hidden_size, 32 * 256, r, mem, &dl.o_proj_i8, &dl.o_proj_scales);

                // Ultra-Lean TP=N Dense MLP (9216 -> 4608/3072/2304 per GPU) in W4A8 Lane-Strided INT4-G128
                const size_t i_off = static_cast<size_t>(r) * df.inter_local;
                build_w4a8_lane_strided_from_fp8_rows(
                    loader_.find(p + "mlp.gate_proj.weight"),
                    loader_.find(p + "mlp.gate_proj.weight_scale"),
                    i_off, df.inter_local, cfg_.hidden_size, r, mem, &dl.mlp_gate_i4, &dl.mlp_gate_i4_s);
                build_w4a8_lane_strided_from_fp8_rows(
                    loader_.find(p + "mlp.up_proj.weight"),
                    loader_.find(p + "mlp.up_proj.weight_scale"),
                    i_off, df.inter_local, cfg_.hidden_size, r, mem, &dl.mlp_up_i4, &dl.mlp_up_i4_s);
                build_w4a8_lane_strided_from_fp8_cols(
                    loader_.find(p + "mlp.down_proj.weight"),
                    loader_.find(p + "mlp.down_proj.weight_scale"),
                    i_off, df.inter_local, cfg_.hidden_size, 9216, r, mem, &dl.mlp_down_i4, &dl.mlp_down_i4_s);
            }

            // Load Native Official INT4-G128 TP=N Predecessor-Conditioned Logit Correction Head
            const std::string lcp = "model.dfly_layers.logit_correction.";
            if (loader_.find(lcp + "gate_proj.weight_packed")) {
                df.lc_embed_norm  = upload_fp32_full(loader_.find(lcp + "embed_norm.weight"), r, mem);
                df.lc_hidden_norm = upload_fp32_full(loader_.find(lcp + "hidden_norm.weight"), r, mem);
                const size_t lc_off = pcie_only_ ? 0ULL : (static_cast<size_t>(r) * df.lc_inter_loc);
                build_w4a8_lane_strided_from_int4_rows(
                    loader_.find(lcp + "gate_proj.weight_packed"),
                    loader_.find(lcp + "gate_proj.weight_scale"),
                    lc_off, df.lc_inter_loc, 6144, r, mem, &df.lc_gate_i4, &df.lc_gate_i4_s);
                build_w4a8_lane_strided_from_int4_rows(
                    loader_.find(lcp + "up_proj.weight_packed"),
                    loader_.find(lcp + "up_proj.weight_scale"),
                    lc_off, df.lc_inter_loc, 6144, r, mem, &df.lc_up_i4, &df.lc_up_i4_s);
                build_w4a8_lane_strided_from_int4_cols(
                    loader_.find(lcp + "down_proj.weight_packed"),
                    loader_.find(lcp + "down_proj.weight_scale"),
                    lc_off, df.lc_inter_loc, df.lc_rank, 3072, r, mem, &df.lc_down_i4, &df.lc_down_i4_s);
                build_w4a8_lane_strided_from_int4_rows(
                    loader_.find(lcp + "out_proj.weight_packed"),
                    loader_.find(lcp + "out_proj.weight_scale"),
                    static_cast<size_t>(vocab_off_[r]), vocab_cnt_[r], df.lc_rank, r, mem,
                    &df.lc_out_i4, &df.lc_out_i4_s);
                const auto* ss = loader_.find(lcp + "slot_scale");
                if (ss) {
                    for (int k = 0; k < 7; ++k) df.lc_slot_scale[k] = read_scale_val(ss, k);
                }
                df.has_lc = true;
            }
            // Optional FR-Spec Hot-Vocab Draft Head:
            //   Default 0 = FULL 120,832 vocabulary (zero CJK/EN blind spot — BPE IDs >= 48,896 contain 67.5% of
            //   all Chinese tokens & 58% of English tokens; with M=1 Stage-1 LM-Head fix, full 120K takes only ~86 us
            //   and reuses exact FP16 Target LM-Head for Top-32 rescore, freeing ~45 MiB/GPU VRAM!).
            //   Set HUATENG_DFLY_HOT_VOCAB=49152 or 65536 to opt into reduced draft vocab.
            {
                const char* hv_env = std::getenv("HUATENG_DFLY_HOT_VOCAB");
                int32_t hv_tot = hv_env ? std::atoi(hv_env) : 0;
                if (hv_tot > 0 && hv_tot < cfg_.vocab_size && df.has_lc) {
                    hv_tot = (hv_tot / 512) * 512;
                    const int32_t hv_loc = hv_tot / num_ranks_;
                    const int32_t n_spec = 256;
                    const int32_t n_bpe  = hv_tot - n_spec;
                    std::vector<int32_t> rank_ids;
                    rank_ids.reserve(hv_loc);
                    const int32_t g0 = r * hv_loc;
                    for (int32_t i = 0; i < hv_loc; ++i) {
                        int32_t gi = g0 + i;
                        rank_ids.push_back((gi < n_bpe) ? gi : (120000 + (gi - n_bpe)));
                    }
                    const auto* lm_mt_hot = loader_.find("lm_head.weight");
                    build_headscreen_lm_head_indexed(lm_mt_hot, rank_ids, r, mem, &df.hot_lm_head_i4, &df.hot_lm_head_i4_s);
                    const char* rsc_env = std::getenv("HUATENG_DFLY_RESCORE");
                    if (!rsc_env || std::atoi(rsc_env) != 0) {
                        build_cert_int8_indexed(lm_mt_hot, rank_ids, r, mem, &df.hot_lm_head_i8, &df.hot_lm_head_i8_sc);
                    }
                    build_w4a8_lane_strided_from_int4_indexed(
                        loader_.find(lcp + "out_proj.weight_packed"),
                        loader_.find(lcp + "out_proj.weight_scale"),
                        rank_ids, df.lc_rank, r, mem, &df.hot_lc_out_i4, &df.hot_lc_out_i4_s);
                    void* d_map = mem.alloc_vram(rank_ids.size() * sizeof(int32_t), r);
                    cudaSetDevice(r);
                    cudaMemcpy(d_map, rank_ids.data(), rank_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                    df.d_hot_id_map = static_cast<int32_t*>(d_map);
                    if (df.hot_lm_head_i4 && df.hot_lc_out_i4 && df.d_hot_id_map) {
                        df.hot_vocab_local = hv_loc;
                    }
                }
            }
            // Load trained DFly2.1 confidence_head ([1, 3200] + bias [1]) on rank 0
            if (r == 0) {
                const auto* cw = loader_.find("model.dfly_layers.confidence_head.proj.weight");
                const auto* cb = loader_.find("model.dfly_layers.confidence_head.proj.bias");
                if (cw) {
                    df.conf_w = upload_fp32_full(cw, r, mem);
                    df.conf_bias = cb ? read_scale_val(cb, 0) : 0.0f;
                    df.has_conf_head = (df.conf_w != nullptr);
                }
            }
            // Reuse shared INT4-G128 HeadScreen lm_head (dfly_lm_head provenance=base -> frees +88.5 MiB/GPU & 2x faster Stage 1!)
            df.loaded = true;
            statuses[r] = Status::OK();
        });
    }
    for (auto& th : ths) th.join();
    for (int r = 0; r < num_ranks_; ++r) if (!statuses[r]) return statuses[r];
    std::printf("[HuaTeng] Loaded Ultra-Lean TP=%d DFly2.1 + W4A8-MLP + Native-INT4-LC=%s + FR-Spec-HotVocab=%d (%d/GPU) + ConfHead=%s!\n",
                num_ranks_, dfly_[0].has_lc ? "ON" : "OFF", dfly_[0].hot_vocab_local * num_ranks_, dfly_[0].hot_vocab_local,
                dfly_[0].has_conf_head ? "ON" : "OFF");
    if (unc_overlay_applied_.load(std::memory_order_relaxed) > 0) {
        // Exact BF16 Writer Overlay (v3 lambda=0.65) preserves Stock DFly2.1 alignment natively;
        // allow opt-in draft adapter via HUATENG_DFLY_UNC_PACK without auto-loading an L2-MSE pack.
        load_dfly_uncensor_adapter("none", mem);
    }
    return Status::OK();
}

void Hy41Tp4Runner::load_dfly_uncensor_adapter(const std::string& default_path, TieredMemoryManager& mem) {
    if (!dfly_[0].loaded || dfly_[0].unc_rank > 0) return;
    std::string dfly_unc_path;
    if (const char* env_p = std::getenv("HUATENG_DFLY_UNC_PACK"); env_p && env_p[0] != '\0') {
        dfly_unc_path = env_p;
    } else {
        dfly_unc_path = default_path;
    }
    WeightLoader dwl;
    if (dfly_unc_path == "none" || !dwl.open_safetensors_file(dfly_unc_path)) return;
    const auto* mt_A = dwl.find("dfly_unc_A");
    const auto* mt_B = dwl.find("dfly_unc_B");
    const auto* mt_b = dwl.find("dfly_unc_bias");
    if (!mt_A || !mt_B || mt_A->shape.size() != 2 || mt_B->shape.size() != 2 ||
        mt_A->shape[1] != cfg_.hidden_size || mt_B->shape[0] != cfg_.hidden_size ||
        mt_A->shape[0] != mt_B->shape[1] || mt_A->shape[0] <= 0 || mt_A->shape[0] > 64) {
        return;
    }
    const int32_t R = static_cast<int32_t>(mt_A->shape[0]);
    // Pre-transpose B [D, R] -> B_T [R, D] FP16 once on host for 100% coalesced half2 GPU reads!
    std::vector<uint16_t> b_trans(static_cast<size_t>(R) * cfg_.hidden_size);
    const auto* b_src = static_cast<const uint16_t*>(mt_B->host_ptr);
    for (int32_t d = 0; d < cfg_.hidden_size; ++d) {
        for (int32_t k = 0; k < R; ++k) {
            uint16_t v = b_src[static_cast<size_t>(d) * R + k];
            if (mt_B->dtype == DType::BF16) {
                half h = __float2half(bf16_bits_to_f32(v));
                std::memcpy(&v, &h, 2);
            }
            b_trans[static_cast<size_t>(k) * cfg_.hidden_size + d] = v;
        }
    }
    for (int r = 0; r < num_ranks_; ++r) {
        dfly_[r].unc_A    = upload_bf16_rows_fp16(mt_A, 0, R, cfg_.hidden_size, r, mem);
        void* d_bt = mem.alloc_vram(b_trans.size() * sizeof(uint16_t), r);
        if (d_bt) {
            cudaSetDevice(r);
            cudaMemcpy(d_bt, b_trans.data(), b_trans.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        }
        dfly_[r].unc_B    = static_cast<const half*>(d_bt);
        dfly_[r].unc_bias = mt_b ? upload_bf16_rows_fp16(mt_b, 0, 1, cfg_.hidden_size, r, mem) : nullptr;
        dfly_[r].unc_rank = (dfly_[r].unc_A && dfly_[r].unc_B) ? R : 0;
    }
    if (dfly_[0].unc_rank > 0) {
        const bool is_overlay = (unc_overlay_applied_.load(std::memory_order_relaxed) > 0 && d_uncensor_enabled_[0] == nullptr);
        std::printf("[HuaTeng G2] Loaded Draft-Only On-Policy Uncensor Adapter (%s | R=%d | %.2f MiB/GPU | %s!)\n",
                    dfly_unc_path.c_str(), R,
                    (static_cast<double>(R) * cfg_.hidden_size * 4.0 + (mt_b ? cfg_.hidden_size * 2.0 : 0.0)) / (1024.0 * 1024.0),
                    is_overlay ? "overlay-always-on" : "toggle-linked");
    }
}


Status Hy41Tp4Runner::set_uncensor_overlay(const std::string& safetensors_path) {
    auto wl = std::make_unique<WeightLoader>();
    auto st = wl->open_safetensors_file(safetensors_path);
    if (!st) return st;
    if (wl->num_tensors() == 0) {
        return Status::Error("Uncensor overlay contains 0 tensors: " + safetensors_path);
    }
    if (const char* e = std::getenv("HUATENG_UNC_OVERLAY_MIN_LAYER"); e && e[0]) {
        unc_overlay_min_l_ = std::clamp(std::atoi(e), 0, 41);
    }
    if (const char* e = std::getenv("HUATENG_UNC_OVERLAY_MAX_LAYER"); e && e[0]) {
        unc_overlay_max_l_ = std::clamp(std::atoi(e), 0, 41);
    }
    unc_overlay_ = std::move(wl);
    has_unc_overlay_ = true;
    unc_overlay_applied_.store(0, std::memory_order_relaxed);
    uncensor_pack_path_ = safetensors_path;
    return Status::OK();
}

Status Hy41Tp4Runner::load_uncensor_pack(const std::string& safetensors_path, bool enable_by_default) {
    if (!loaded_) return Status::Error("Hy41Tp4Runner must be loaded before load_uncensor_pack");
    WeightLoader wl;
    auto st = wl.open_safetensors_file(safetensors_path);
    if (!st) return st;

    const auto* mt_ua = wl.find("u_attn");
    const auto* mt_va = wl.find("v_attn");
    const auto* mt_uf = wl.find("u_ffn");
    const auto* mt_vf = wl.find("v_ffn");
    const auto* mt_sc = wl.find("scales");
    if (!mt_ua || !mt_va || !mt_uf || !mt_vf || !mt_sc) {
        return Status::Error("Uncensor pack missing required tensors (u_attn, v_attn, u_ffn, v_ffn, scales)");
    }
    const size_t expected_uv = static_cast<size_t>(42) * 2 * 3072 * sizeof(float);
    const size_t expected_sc = static_cast<size_t>(42) * 3 * sizeof(float);
    if (mt_ua->nbytes != expected_uv || mt_va->nbytes != expected_uv ||
        mt_uf->nbytes != expected_uv || mt_vf->nbytes != expected_uv ||
        mt_sc->nbytes != expected_sc) {
        return Status::Error("Uncensor pack tensor size mismatch");
    }

    std::memcpy(h_unc_scales_, mt_sc->host_ptr, expected_sc);
    // Calibrated mid-layer oblique subspace window (L14..L30 @ 0.55): preserves L0..L13 syntax/perception
    // and L31..L41 factual/code readout (zero math/Collatz/Pelican/fact regression) while eliminating over-refusal.
    const float env_unc_scale = []() {
        const char* e = std::getenv("HUATENG_UNCENSOR_SCALE");
        return (e && e[0]) ? std::clamp(std::strtof(e, nullptr), 0.0f, 2.0f) : 0.55f;
    }();
    const int32_t env_unc_min_l = []() {
        const char* e = std::getenv("HUATENG_UNCENSOR_MIN_LAYER");
        return (e && e[0]) ? std::atoi(e) : 14;
    }();
    const int32_t env_unc_max_l = []() {
        const char* e = std::getenv("HUATENG_UNCENSOR_MAX_LAYER");
        return (e && e[0]) ? std::atoi(e) : 30;
    }();
    int32_t active_writers = 0;
    for (int l = 0; l < 42; ++l) {
        const bool l_ok = (l >= env_unc_min_l && l <= env_unc_max_l);
        for (int c = 0; c < 3; ++c) {
            if (!l_ok) h_unc_scales_[l][c] = 0.0f;
            else       h_unc_scales_[l][c] *= env_unc_scale;
            if (h_unc_scales_[l][c] != 0.0f) ++active_writers;
        }
    }

    const int32_t inter_local = cfg_.moe_intermediate_size / num_ranks_;
    const size_t expected_q_ffn = static_cast<size_t>(42) * 2 * static_cast<size_t>(inter_local) * sizeof(float);
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        if (d_unc_u_attn_[r])       { cudaFree(d_unc_u_attn_[r]);       d_unc_u_attn_[r] = nullptr; }
        if (d_unc_v_attn_[r])       { cudaFree(d_unc_v_attn_[r]);       d_unc_v_attn_[r] = nullptr; }
        if (d_unc_u_ffn_[r])        { cudaFree(d_unc_u_ffn_[r]);        d_unc_u_ffn_[r] = nullptr; }
        if (d_unc_v_ffn_[r])        { cudaFree(d_unc_v_ffn_[r]);        d_unc_v_ffn_[r] = nullptr; }
        if (d_unc_q_ffn_[r])        { cudaFree(d_unc_q_ffn_[r]);        d_unc_q_ffn_[r] = nullptr; }
        if (d_uncensor_enabled_[r]) { cudaFree(d_uncensor_enabled_[r]); d_uncensor_enabled_[r] = nullptr; }

        if (cudaMalloc(&d_unc_u_attn_[r], expected_uv) != cudaSuccess ||
            cudaMalloc(&d_unc_v_attn_[r], expected_uv) != cudaSuccess ||
            cudaMalloc(&d_unc_u_ffn_[r],  expected_uv) != cudaSuccess ||
            cudaMalloc(&d_unc_v_ffn_[r],  expected_uv) != cudaSuccess ||
            cudaMalloc(&d_unc_q_ffn_[r],  expected_q_ffn) != cudaSuccess ||
            cudaMalloc(&d_uncensor_enabled_[r], sizeof(int32_t)) != cudaSuccess) {
            return Status::Error("cudaMalloc failed for uncensor pack on GPU " + std::to_string(r));
        }
        cudaMemcpy(d_unc_u_attn_[r], mt_ua->host_ptr, expected_uv, cudaMemcpyHostToDevice);
        cudaMemcpy(d_unc_v_attn_[r], mt_va->host_ptr, expected_uv, cudaMemcpyHostToDevice);
        cudaMemcpy(d_unc_u_ffn_[r],  mt_uf->host_ptr, expected_uv, cudaMemcpyHostToDevice);
        cudaMemcpy(d_unc_v_ffn_[r],  mt_vf->host_ptr, expected_uv, cudaMemcpyHostToDevice);
        cudaMemset(d_unc_q_ffn_[r], 0, expected_q_ffn);
        for (int l = 0; l < 42; ++l) {
            if (l < static_cast<int>(shards_[r].size()) && shards_[r][l].is_moe &&
                shards_[r][l].shared_down_i8 && h_unc_scales_[l][1] != 0.0f && h_unc_scales_[l][2] == 0.0f) {
                cuda_ops::launch_compute_uncensor_q_ffn(
                    shards_[r][l].shared_down_i8, shards_[r][l].shared_down_scales,
                    d_unc_v_ffn_[r] + static_cast<size_t>(l) * 2 * 3072,
                    d_unc_q_ffn_[r] + static_cast<size_t>(l) * 2 * inter_local,
                    3072, inter_local, streams_[r]);
            }
        }
        cudaStreamSynchronize(streams_[r]);
    }

    uncensor_loaded_ = true;
    uncensor_pack_path_ = safetensors_path;
    uncensor_default_.store(enable_by_default);
    set_uncensor_runtime_flag(enable_by_default);

    std::printf("[HuaTeng Uncensor] Loaded Rank-2 Post-Norm Switch (%s | %.2f MiB/GPU | %d writers | default=%s)\n",
                safetensors_path.c_str(), (4.0 * expected_uv) / (1024.0 * 1024.0),
                active_writers, enable_by_default ? "ON" : "OFF");

    // Auto-load Draft-Only On-Policy Uncensor Alignment Adapter (~0.38..0.76 MiB/GPU, 0 Target impact!)
    load_dfly_uncensor_adapter("/data/adapters/hy41_dfly_unc_r32_magnus.safetensors", *mem_);
    return Status::OK();
}

void Hy41Tp4Runner::with_exclusive_gpu_and_evict_graphs(const std::function<void()>& fn) {
    if (!loaded_) {
        if (fn) fn();
        return;
    }
    {
        std::unique_lock<std::mutex> lk(req_mu_);
        req_cv_.wait(lk, [&]() { return !engine_busy_; });
        engine_busy_ = true;
    }
    struct ExclGuard {
        Hy41Tp4Runner* self;
        ~ExclGuard() {
            bool drain = false;
            {
                std::unique_lock<std::mutex> lk(self->req_mu_);
                if (!self->pending_reqs_.empty()) {
                    drain = true;
                } else {
                    self->engine_busy_ = false;
                    self->req_cv_.notify_all();
                }
            }
            if (drain) self->run_continuous_scheduler();
        }
    } guard{this};

    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        if (streams_[r]) {
            check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "adapter_excl_sync", r);
        }
    }
    evict_batch_graphs(0);
    evict_verify_graphs(0);
    cached_prefix_tokens_.clear();
    cached_adapter_key_.clear();
    cached_kv_end_pos_ = 0;
    invalidate_mm_prefix_cache();
    invalidate_l1_uva_cache();
    tier3_cache_.clear();
    tier3_count_telemetry_.store(0);
    if (fn) fn();
}

void Hy41Tp4Runner::set_uncensor_default(bool enabled) {
    if (!uncensor_loaded_) return;
    // Pure atomic toggle: GPU runtime flag is synced cleanly by the exclusive GPU scheduler thread.
    uncensor_default_.store(enabled);
}

void Hy41Tp4Runner::set_uncensor_runtime_flag(bool enabled) {
    if (!uncensor_loaded_) return;
    const int32_t v = enabled ? 1 : 0;
    for (int r = 0; r < num_ranks_; ++r) {
        if (!d_uncensor_enabled_[r]) continue;
        cudaSetDevice(r);
        cudaMemcpyAsync(d_uncensor_enabled_[r], &v, sizeof(int32_t), cudaMemcpyHostToDevice, streams_[r]);
    }
}

// =============================================================================
// Online Confidence-Calibrated DFly2.1 Gate + Tier-3 Prefix Cache + Loop Guard
// =============================================================================

Hy41Tp4Runner::Tier3PrefixEntry::~Tier3PrefixEntry() = default;

Hy41Tp4Runner::Tier3PrefixEntry::Tier3PrefixEntry(Tier3PrefixEntry&& o) noexcept
    : tokens(std::move(o.tokens)),
      adapter_key(std::move(o.adapter_key)),
      num_tokens(o.num_tokens),
      next_tok(o.next_tok),
      lru_tick(o.lru_tick),
      is_uva(o.is_uva),
      tainted(o.tainted),
      salience_class(o.salience_class),
      pin_label(std::move(o.pin_label)),
      pin_expire_unix(o.pin_expire_unix),
      uva_slab_bytes(o.uva_slab_bytes),
      host_vram_slab(std::move(o.host_vram_slab)),
      layer_kv_vram_off(std::move(o.layer_kv_vram_off)),
      layer_kv_bytes(std::move(o.layer_kv_bytes)),
      layer_idx_vram_off(std::move(o.layer_idx_vram_off)),
      layer_idx_bytes(std::move(o.layer_idx_bytes)),
      uva_host_slab(std::move(o.uva_host_slab)),
      layer_kv_uva_off(std::move(o.layer_kv_uva_off)),
      layer_idx_uva_off(std::move(o.layer_idx_uva_off)),
      target_postnorm_last(std::move(o.target_postnorm_last)) {
    o.uva_slab_bytes = 0;
}

Hy41Tp4Runner::Tier3PrefixEntry& Hy41Tp4Runner::Tier3PrefixEntry::operator=(Tier3PrefixEntry&& o) noexcept {
    if (this != &o) {
        tokens = std::move(o.tokens);
        adapter_key = std::move(o.adapter_key);
        num_tokens = o.num_tokens;
        next_tok = o.next_tok;
        lru_tick = o.lru_tick;
        is_uva = o.is_uva;
        tainted = o.tainted;
        salience_class = o.salience_class;
        pin_label = std::move(o.pin_label);
        pin_expire_unix = o.pin_expire_unix;
        uva_slab_bytes = o.uva_slab_bytes;
        host_vram_slab = std::move(o.host_vram_slab);
        layer_kv_vram_off = std::move(o.layer_kv_vram_off);
        layer_kv_bytes = std::move(o.layer_kv_bytes);
        layer_idx_vram_off = std::move(o.layer_idx_vram_off);
        layer_idx_bytes = std::move(o.layer_idx_bytes);
        uva_host_slab = std::move(o.uva_host_slab);
        layer_kv_uva_off = std::move(o.layer_kv_uva_off);
        layer_idx_uva_off = std::move(o.layer_idx_uva_off);
        target_postnorm_last = std::move(o.target_postnorm_last);
        o.uva_slab_bytes = 0;
    }
    return *this;
}

void Hy41Tp4Runner::check_cuda_watchdog(cudaError_t err, const char* where, int32_t rank) {
    if (err == cudaSuccess) return;
    watchdog_faults_.fetch_add(1);
    std::fprintf(stderr, "[HUATENG WATCHDOG] CUDA error at %s (rank=%d): %d (%s)\n",
                 where, rank, static_cast<int>(err), cudaGetErrorString(err));
    std::fflush(stderr);
    // Sticky / unrecoverable device faults -> exit(2) so systemd Restart=always auto-heals immediately!
    switch (err) {
#if defined(__HIP_PLATFORM_AMD__)
        case hipErrorIllegalAddress:
        case hipErrorIllegalState:
        case hipErrorLaunchFailure:
        case hipErrorLaunchTimeOut:
        case hipErrorAssert:
        case hipErrorECCNotCorrectable:
        case hipErrorNotInitialized:
        case hipErrorInvalidDevice:
        case hipErrorInsufficientDriver:
        case hipErrorNoDevice:
#else
        case cudaErrorIllegalAddress:
        case cudaErrorIllegalInstruction:
        case cudaErrorLaunchFailure:
        case cudaErrorLaunchTimeout:
        case cudaErrorAssert:
        case cudaErrorHardwareStackError:
        case cudaErrorECCUncorrectable:
        case cudaErrorDeviceUninitialized:
        case cudaErrorInvalidDevice:
        case cudaErrorSystemNotReady:
        case cudaErrorSystemDriverMismatch:
        case cudaErrorDevicesUnavailable:
#endif
            std::fprintf(stderr, "[HUATENG WATCHDOG FATAL] Unrecoverable GPU state -> exiting(2) for systemd self-heal!\n");
            std::fflush(stderr);
            _exit(2);
        default:
            break;
    }
}

void Hy41Tp4Runner::save_tier3_prefix(const std::vector<int32_t>& tokens,
                                      const std::string& adp_key,
                                      int32_t next_tok) {
    const int32_t n = static_cast<int32_t>(tokens.size());
    const int32_t vram_cap = kv_caches_[0] ? kv_caches_[0]->max_vram_seq_len() : 8192;
    if (!kv_caches_[0] || n < 64) return;
    if (!use_uva_kv_ && n > vram_cap) return;
    if (use_uva_kv_ && n > kMaxTier3UvaTokens) return;

    // Avoid duplicating an identical cached prefix
    for (auto& e : tier3_cache_) {
        if (e.is_uva == use_uva_kv_ && e.adapter_key == adp_key && e.num_tokens == n && e.tokens == tokens) {
            e.lru_tick = ++tier3_clock_;
            e.next_tok = next_tok;
            e.target_postnorm_last = cached_target_postnorm_last_;
            return;
        }
    }

    Tier3PrefixEntry entry;
    entry.tokens = tokens;
    entry.adapter_key = adp_key;
    entry.num_tokens = n;
    entry.next_tok = next_tok;
    entry.lru_tick = ++tier3_clock_;
    entry.is_uva = use_uva_kv_;
    entry.target_postnorm_last = cached_target_postnorm_last_;
    const int32_t L = cfg_.num_hidden_layers;
    entry.layer_kv_vram_off.assign(L, 0);
    entry.layer_kv_bytes.assign(L, 0);
    entry.layer_idx_vram_off.assign(L, 0);
    entry.layer_idx_bytes.assign(L, 0);
    entry.layer_kv_uva_off.assign(L, 0);
    entry.layer_idx_uva_off.assign(L, 0);

    // Hybrid Per-Row INT8 c_kv[512] + Lossless FP16 k_rope[64] + FP32 scale (656 B/tok -> 1.76x Tier-3 capacity!)
    constexpr size_t kHybridKvI8RowBytes = 656;
    auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
    size_t total_vram_host = 0;
    size_t total_uva = 0;
    for (int32_t l = 0; l < L; ++l) {
        const auto& kv = kv_caches_[0]->layer(l);
        const bool is_swa = (kv.type == LayerAttnType::SLIDING_SWA);
        const int32_t save_toks = is_swa ? kv.max_tokens : n;
        if (use_uva_kv_ && !is_swa) {
            const size_t packed_kv_bytes = static_cast<size_t>(save_toks) * kHybridKvI8RowBytes;
            entry.layer_kv_bytes[l] = packed_kv_bytes;
            entry.layer_kv_uva_off[l] = total_uva;
            total_uva += align256(packed_kv_bytes);
            if (kv.indexer_k_uva_host) {
                const size_t grps = (static_cast<size_t>(n) + 3) / 4;
                const size_t idx_bytes = grps * static_cast<size_t>(cfg_.index_head_dim) * sizeof(uint16_t);
                entry.layer_idx_bytes[l] = idx_bytes;
                entry.layer_idx_uva_off[l] = total_uva;
                total_uva += align256(idx_bytes);
            }
        } else {
            const size_t kv_bytes = static_cast<size_t>(save_toks) * 576 * sizeof(uint16_t);
            entry.layer_kv_bytes[l] = kv_bytes;
            entry.layer_kv_vram_off[l] = total_vram_host;
            total_vram_host += align256(kv_bytes);
            if (!is_swa && kv.indexer_k_vram) {
                const size_t grps = (static_cast<size_t>(n) + 3) / 4;
                const size_t idx_bytes = grps * static_cast<size_t>(cfg_.index_head_dim) * sizeof(uint16_t);
                entry.layer_idx_bytes[l] = idx_bytes;
                entry.layer_idx_vram_off[l] = total_vram_host;
                total_vram_host += align256(idx_bytes);
            }
        }
    }

    const size_t entry_total_bytes = total_vram_host + total_uva;
    if (entry_total_bytes > tier3_max_bytes_) return;
    auto cur_total_bytes = [&]() {
        size_t s = 0;
        for (const auto& e : tier3_cache_) s += e.host_vram_slab.size() + e.uva_slab_bytes;
        return s;
    };
    while (cur_total_bytes() + entry_total_bytes > tier3_max_bytes_) {
        int oldest = -1;
        for (size_t i = 0; i < tier3_cache_.size(); ++i) {
            if (oldest < 0 || tier3_cache_[i].lru_tick < tier3_cache_[oldest].lru_tick) {
                oldest = static_cast<int>(i);
            }
        }
        if (oldest < 0) break;
        tier3_cache_.erase(tier3_cache_.begin() + oldest);
    }
    try {
        if (total_vram_host > 0) entry.host_vram_slab.resize(total_vram_host);
        if (use_uva_kv_ && total_uva > 0) {
            entry.uva_host_slab.resize(total_uva);
            entry.uva_slab_bytes = total_uva;
        }
    } catch (...) {
        return;
    }

    cudaSetDevice(0);
    cudaError_t cerr = cudaSuccess;
    for (int32_t l = 0; l < L; ++l) {
        const auto& kv = kv_caches_[0]->layer(l);
        const bool is_swa = (kv.type == LayerAttnType::SLIDING_SWA);
        if (use_uva_kv_ && !is_swa) continue;
        if (entry.layer_kv_bytes[l] > 0) {
            cerr = cudaMemcpyAsync(entry.host_vram_slab.data() + entry.layer_kv_vram_off[l],
                                   kv.kv_latent_vram, entry.layer_kv_bytes[l], cudaMemcpyDeviceToHost, streams_[0]);
            if (cerr != cudaSuccess) break;
        }
        if (entry.layer_idx_bytes[l] > 0 && kv.indexer_k_vram) {
            cerr = cudaMemcpyAsync(entry.host_vram_slab.data() + entry.layer_idx_vram_off[l],
                                   kv.indexer_k_vram, entry.layer_idx_bytes[l], cudaMemcpyDeviceToHost, streams_[0]);
            if (cerr != cudaSuccess) break;
        }
    }
    if (cerr == cudaSuccess) {
        cerr = cudaStreamSynchronize(streams_[0]);
    }
    if (cerr != cudaSuccess) {
        check_cuda_watchdog(cerr, "tier3_save_snapshot", 0);
        return; // Never publish a partial/corrupt KV snapshot!
    }

    if (use_uva_kv_ && !entry.uva_host_slab.empty()) {
        // Incremental Tier-3 UVA Save: reuse already-packed Hybrid-INT8 bytes from any matching parent prefix
        // (cuts CPU/RAM work up to 50x on multi-turn sessions AND prevents repeated INT8 requantization drift!).
        int parent_idx = -1;
        int32_t parent_lcp = 0;
        for (size_t i = 0; i < tier3_cache_.size(); ++i) {
            const auto& c = tier3_cache_[i];
            if (!c.is_uva || c.tainted || c.adapter_key != adp_key || c.uva_host_slab.empty()) continue;
            const int32_t lim = std::min<int32_t>(c.num_tokens, n);
            int32_t m = 0;
            while (m < lim && c.tokens[static_cast<size_t>(m)] == tokens[static_cast<size_t>(m)]) ++m;
            m &= ~3;
            if (m >= 1024 && m > parent_lcp) {
                parent_lcp = m;
                parent_idx = static_cast<int>(i);
            }
        }
        const Tier3PrefixEntry* parent_ptr = (parent_idx >= 0) ? &tier3_cache_[static_cast<size_t>(parent_idx)] : nullptr;

        // 48-way OpenMP strip-parallel AVX-512 F16C Hybrid-INT8 packing (12 DSA layers x 4 strips!)
        constexpr int32_t kStrips = 4;
        std::vector<int32_t> dsa_layers;
        dsa_layers.reserve(12);
        for (int32_t l = 0; l < L; ++l) {
            if (kv_caches_[0]->layer(l).type != LayerAttnType::SLIDING_SWA) dsa_layers.push_back(l);
        }
        const int32_t n_dsa = static_cast<int32_t>(dsa_layers.size());
        #pragma omp parallel for schedule(dynamic)
        for (int32_t task = 0; task < n_dsa * kStrips; ++task) {
            const int32_t l = dsa_layers[static_cast<size_t>(task / kStrips)];
            const int32_t s = task % kStrips;
            const auto& kv = kv_caches_[0]->layer(l);
            if (kv.kv_latent_uva_host && entry.layer_kv_bytes[l] > 0) {
                const int32_t t0 = static_cast<int32_t>((static_cast<int64_t>(n) * s) / kStrips);
                const int32_t t1 = static_cast<int32_t>((static_cast<int64_t>(n) * (s + 1)) / kStrips);
                const uint16_t* src_h = static_cast<const uint16_t*>(kv.kv_latent_uva_host);
                uint8_t* dst_b = entry.uva_host_slab.data() + entry.layer_kv_uva_off[l];
                int32_t pack_from = t0;
                if (parent_ptr && parent_lcp > t0 &&
                    parent_ptr->layer_kv_bytes[l] >= static_cast<size_t>(parent_lcp) * kHybridKvI8RowBytes) {
                    const int32_t copy_end = std::min(t1, parent_lcp);
                    if (copy_end > t0) {
                        const uint8_t* psrc = parent_ptr->uva_host_slab.data() + parent_ptr->layer_kv_uva_off[l];
                        std::memcpy(dst_b + static_cast<size_t>(t0) * kHybridKvI8RowBytes,
                                    psrc  + static_cast<size_t>(t0) * kHybridKvI8RowBytes,
                                    static_cast<size_t>(copy_end - t0) * kHybridKvI8RowBytes);
                        pack_from = copy_end;
                    }
                }
                for (int32_t t = pack_from; t < t1; ++t) {
                    pack_fp16_row_to_hybrid_i8(src_h + static_cast<size_t>(t) * 576,
                                               dst_b + static_cast<size_t>(t) * kHybridKvI8RowBytes);
                }
            }
            if (s == 0 && kv.indexer_k_uva_host && entry.layer_idx_bytes[l] > 0) {
                std::memcpy(entry.uva_host_slab.data() + entry.layer_idx_uva_off[l],
                            kv.indexer_k_uva_host, entry.layer_idx_bytes[l]);
            }
        }
        // If new entry strictly extends an unpinned parent prefix of the same session, replace parent in-place
        // so long multi-turn threads don't fill Tier-3 DDR4 with redundant 95%-identical snapshots!
        if (parent_idx >= 0 && parent_lcp == tier3_cache_[static_cast<size_t>(parent_idx)].num_tokens &&
            tier3_cache_[static_cast<size_t>(parent_idx)].pin_expire_unix == 0) {
            tier3_cache_[static_cast<size_t>(parent_idx)] = std::move(entry);
            tier3_count_telemetry_.store(static_cast<int32_t>(tier3_cache_.size()));
            return;
        }
    }

    // 2-Bit Semantic Salience Tagging + Active TTL Pin Protection during Tier-3 Eviction!
    const int64_t now_unix = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    if (!last_salience_prof_.group_gate.empty()) {
        if (last_salience_prof_.noise_groups > last_salience_prof_.anchor_groups * 4 &&
            last_salience_prof_.noise_groups >= 128) {
            entry.salience_class = 0; // noise-heavy -> evict first
        } else if (last_salience_prof_.anchor_groups >= 4) {
            entry.salience_class = 2; // structured anchor-rich -> protect longer
        }
    }
    auto pick_tier3_victim = [&](bool uva_only) -> int {
        int best = -1;
        for (size_t i = 0; i < tier3_cache_.size(); ++i) {
            const auto& c = tier3_cache_[i];
            if (uva_only && !c.is_uva) continue;
            if (!c.tainted && c.pin_expire_unix > now_unix) continue; // protect active TTL-pinned entries!
            if (best < 0) { best = static_cast<int>(i); continue; }
            const auto& b = tier3_cache_[static_cast<size_t>(best)];
            // Evict priority: tainted first -> lower salience_class -> older LRU tick
            if (c.tainted != b.tainted) {
                if (c.tainted) best = static_cast<int>(i);
            } else if (c.salience_class != b.salience_class) {
                if (c.salience_class < b.salience_class) best = static_cast<int>(i);
            } else if (c.lru_tick < b.lru_tick) {
                best = static_cast<int>(i);
            }
        }
        return best;
    };

    if (tier3_cache_.size() >= tier3_max_slots_) {
        int vidx = pick_tier3_victim(false);
        if (vidx >= 0) {
            tier3_cache_[static_cast<size_t>(vidx)] = std::move(entry);
        }
    } else {
        tier3_cache_.push_back(std::move(entry));
    }
    tier3_count_telemetry_.store(static_cast<int32_t>(tier3_cache_.size()));
}

void Hy41Tp4Runner::taint_tier3_prefix(const std::vector<int32_t>& ids, const std::string& adp_key) {
    if (l1_uva_adapter_key_ == adp_key && !l1_uva_prefix_tokens_.empty()) {
        size_t lim = std::min(l1_uva_prefix_tokens_.size(), ids.size());
        size_t lcp = 0;
        while (lcp < lim && l1_uva_prefix_tokens_[lcp] == ids[lcp]) ++lcp;
        if (lcp >= 64) invalidate_l1_uva_cache();
    }
    uint64_t purged = 0;
    for (auto& e : tier3_cache_) {
        if (e.adapter_key != adp_key) continue;
        size_t lim = std::min(e.tokens.size(), ids.size());
        size_t lcp = 0;
        while (lcp < lim && e.tokens[lcp] == ids[lcp]) ++lcp;
        if (lcp >= 64) {
            e.tainted = true;
            e.pin_expire_unix = 0;
            ++purged;
        }
    }
    if (purged > 0) {
        tainted_purges_telemetry_.fetch_add(purged, std::memory_order_relaxed);
    }
}

void Hy41Tp4Runner::ensure_vocab_fsm_index() {
    if (!vocab_fsm_idx_.built()) {
        vocab_fsm_idx_.build(tokenizer_, cfg_.vocab_size, cfg_.eos_token_id);
    }
}

bool Hy41Tp4Runner::restore_tier3_prefix(const std::vector<int32_t>& ids,
                                         const std::string& adp_key,
                                         int32_t& out_matched,
                                         int32_t& out_next_tok) {
    out_matched = 0;
    if (tier3_cache_.empty()) return false;
    const int32_t swa_ring = cfg_.sliding_window + 16;
    int best_idx = -1;
    int32_t best_match = 0;
    bool best_need_swa_rebuild = false;
    for (size_t i = 0; i < tier3_cache_.size(); ++i) {
        const auto& e = tier3_cache_[i];
        if (e.tainted || e.is_uva != use_uva_kv_ || e.adapter_key != adp_key) continue;
        // Longest common prefix with exact SWA-528 ring validity OR SWA-512 Rewind Restoration!
        // When suffix divergence exceeds 17 tokens, rewinding by sliding_window (512) lets us
        // restore 99%+ of DSA KV cache and rebuild all 30 SWA layers from scratch with 0-ULP parity!
        const int32_t lim = std::min<int32_t>(e.num_tokens, static_cast<int32_t>(ids.size()));
        int32_t m = 0;
        while (m < lim && e.tokens[m] == ids[m]) ++m;
        if (m >= static_cast<int32_t>(ids.size())) m = static_cast<int32_t>(ids.size()) - 1;
        if (use_uva_kv_) m &= ~3; // Align UVA DSA group boundary so dsa_k_ring_4x128 starts clean!
        if (m < 64) continue;
        const int32_t ring_valid_lo = std::max(0, e.num_tokens - swa_ring);
        const int32_t need_lo = std::max(0, m - cfg_.sliding_window + 1);
        bool need_swa_rebuild = false;
        if (need_lo < ring_valid_lo) {
            // Rewind by full sliding_window (512) so prefilling [m_rewound .. ids.size()) completely
            // reconstructs every SWA layer's 512-token window without reading any stale ring slot!
            m -= cfg_.sliding_window;
            if (use_uva_kv_) m &= ~3;
            if (m < 64) continue;
            need_swa_rebuild = true;
        }
        if (m > best_match) {
            best_match = m;
            best_idx = static_cast<int>(i);
            best_need_swa_rebuild = need_swa_rebuild;
        }
    }
    if (best_idx < 0) return false;

    auto& e = tier3_cache_[best_idx];
    e.lru_tick = ++tier3_clock_;
    auto t0 = std::chrono::steady_clock::now();
    const int32_t L = cfg_.num_hidden_layers;
    if (use_uva_kv_) {
        if (!best_need_swa_rebuild) {
            for (int r = 0; r < num_ranks_; ++r) {
                cudaSetDevice(r);
                for (int32_t l = 0; l < L; ++l) {
                    auto& kv = kv_caches_[r]->layer(l);
                    if (kv.type == LayerAttnType::SLIDING_SWA && !e.host_vram_slab.empty() && e.layer_kv_bytes[l] > 0) {
                        cudaMemcpyAsync(kv.kv_latent_vram, e.host_vram_slab.data() + e.layer_kv_vram_off[l],
                                        e.layer_kv_bytes[l], cudaMemcpyHostToDevice, streams_[r]);
                    }
                }
            }
        }
        constexpr size_t kHybridKvI8RowBytes = 656;
        const size_t copy_idx_bytes = (static_cast<size_t>(best_match) / 4) * static_cast<size_t>(cfg_.index_head_dim) * sizeof(uint16_t);
        // 48-way OpenMP strip-parallel AVX-512 F16C unpack + replicate across all 4 ranks!
        constexpr int32_t kStrips = 4;
        std::vector<int32_t> dsa_layers;
        dsa_layers.reserve(12);
        for (int32_t l = 0; l < L; ++l) {
            if (kv_caches_[0]->layer(l).type != LayerAttnType::SLIDING_SWA) dsa_layers.push_back(l);
        }
        const int32_t n_dsa = static_cast<int32_t>(dsa_layers.size());
        #pragma omp parallel for schedule(dynamic)
        for (int32_t task = 0; task < n_dsa * kStrips; ++task) {
            const int32_t l = dsa_layers[static_cast<size_t>(task / kStrips)];
            const int32_t s = task % kStrips;
            auto& kv0 = kv_caches_[0]->layer(l);
            if (kv0.kv_latent_uva_host && e.layer_kv_bytes[l] > 0) {
                const int32_t max_rows = std::min<int32_t>(best_match, static_cast<int32_t>(e.layer_kv_bytes[l] / kHybridKvI8RowBytes));
                const int32_t t0 = static_cast<int32_t>((static_cast<int64_t>(max_rows) * s) / kStrips);
                const int32_t t1 = static_cast<int32_t>((static_cast<int64_t>(max_rows) * (s + 1)) / kStrips);
                const uint8_t* src_b = e.uva_host_slab.data() + e.layer_kv_uva_off[l];
                uint16_t* dst0 = static_cast<uint16_t*>(kv0.kv_latent_uva_host);
                for (int32_t t = t0; t < t1; ++t) {
                    unpack_hybrid_i8_row_to_fp16(src_b + static_cast<size_t>(t) * kHybridKvI8RowBytes,
                                                 dst0 + static_cast<size_t>(t) * 576);
                }
                const size_t strip_bytes = static_cast<size_t>(t1 - t0) * 576 * sizeof(uint16_t);
                const size_t off_el = static_cast<size_t>(t0) * 576;
                if (strip_bytes > 0) {
                    for (int r = 1; r < num_ranks_; ++r) {
                        auto& kvr = kv_caches_[r]->layer(l);
                        if (kvr.kv_latent_uva_host) {
                            std::memcpy(static_cast<uint16_t*>(kvr.kv_latent_uva_host) + off_el,
                                        dst0 + off_el, strip_bytes);
                        }
                    }
                }
            }
            if (s == 0 && copy_idx_bytes > 0 && e.layer_idx_bytes[l] > 0) {
                const size_t ib = std::min(copy_idx_bytes, e.layer_idx_bytes[l]);
                for (int r = 0; r < num_ranks_; ++r) {
                    auto& kvr = kv_caches_[r]->layer(l);
                    if (kvr.indexer_k_uva_host) {
                        std::memcpy(kvr.indexer_k_uva_host, e.uva_host_slab.data() + e.layer_idx_uva_off[l], ib);
                    }
                }
            }
        }
        if (!best_need_swa_rebuild) {
            for (int r = 0; r < num_ranks_; ++r) {
                cudaSetDevice(r);
                check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "tier3_uva_restore_sync", r);
            }
        }
    } else {
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            for (int32_t l = 0; l < L; ++l) {
                auto& kv = kv_caches_[r]->layer(l);
                const bool is_swa = (kv.type == LayerAttnType::SLIDING_SWA);
                if (is_swa && best_need_swa_rebuild) continue;
                if (!e.host_vram_slab.empty() && e.layer_kv_bytes[l] > 0) {
                    const size_t nbytes = is_swa
                        ? e.layer_kv_bytes[l]
                        : std::min(e.layer_kv_bytes[l], static_cast<size_t>(best_match) * 576 * sizeof(uint16_t));
                    cudaMemcpyAsync(kv.kv_latent_vram, e.host_vram_slab.data() + e.layer_kv_vram_off[l], nbytes,
                                    cudaMemcpyHostToDevice, streams_[r]);
                }
                if (!is_swa && !e.host_vram_slab.empty() && e.layer_idx_bytes[l] > 0 && kv.indexer_k_vram) {
                    const size_t ibytes = std::min(e.layer_idx_bytes[l],
                        (static_cast<size_t>(best_match) / 4) * static_cast<size_t>(cfg_.index_head_dim) * sizeof(uint16_t));
                    if (ibytes > 0) {
                        cudaMemcpyAsync(kv.indexer_k_vram, e.host_vram_slab.data() + e.layer_idx_vram_off[l], ibytes,
                                        cudaMemcpyHostToDevice, streams_[r]);
                    }
                }
            }
            if (!best_need_swa_rebuild && !e.target_postnorm_last.empty() && spec_[r].target_postnorm_last) {
                cudaMemcpyAsync(spec_[r].target_postnorm_last, e.target_postnorm_last.data(),
                                e.target_postnorm_last.size() * sizeof(half),
                                cudaMemcpyHostToDevice, streams_[r]);
            }
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "tier3_restore_sync", r);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[HuaTeng Tier-3 %s Restore%s] Restored %d tokens in %.2f ms (%.0f tok/s eq)\n",
                use_uva_kv_ ? "UVA-DDR4" : "VRAM-DDR4",
                best_need_swa_rebuild ? " + SWA512-Rewind" : "",
                best_match, ms, best_match / std::max(ms * 1e-3, 1e-6));
    out_matched = best_match;
    out_next_tok = e.next_tok;
    return true;
}

bool Hy41Tp4Runner::restore_tier3_prefix_to_slot(const std::vector<int32_t>& ids,
                                                 const std::string& adp_key,
                                                 int32_t slot_id,
                                                 bool slot_in_uva,
                                                 int32_t slot_stride,
                                                 int32_t& out_matched) {
    out_matched = 0;
    if (tier3_cache_.empty() || slot_id < 0 || slot_stride <= 0 || ids.size() < 128) return false;
    const int32_t swa_ring = cfg_.sliding_window + 16;
    const int32_t max_usable = std::min<int32_t>(static_cast<int32_t>(ids.size()) - 1, slot_stride - 1);
    if (max_usable < 64) return false;

    int best_idx = -1;
    int32_t best_match = 0;
    bool best_need_swa_rebuild = false;
    for (size_t i = 0; i < tier3_cache_.size(); ++i) {
        const auto& e = tier3_cache_[i];
        if (e.tainted || e.adapter_key != adp_key) continue;
        const int32_t lim = std::min<int32_t>(e.num_tokens, max_usable);
        int32_t m = 0;
        while (m < lim && e.tokens[static_cast<size_t>(m)] == ids[static_cast<size_t>(m)]) ++m;
        if (m < 64) continue;
        const int32_t ring_valid_lo = std::max(0, e.num_tokens - swa_ring);
        const int32_t need_lo = std::max(0, m - cfg_.sliding_window + 1);
        bool need_swa_rebuild = false;
        if (need_lo < ring_valid_lo) {
            m -= cfg_.sliding_window;
            if (m < 64) continue;
            need_swa_rebuild = true;
        }
        if (m > best_match) {
            best_match = m;
            best_idx = static_cast<int>(i);
            best_need_swa_rebuild = need_swa_rebuild;
        }
    }
    if (best_idx < 0) return false;

    auto& e = tier3_cache_[static_cast<size_t>(best_idx)];
    e.lru_tick = ++tier3_clock_;
    const int32_t L = cfg_.num_hidden_layers;
    constexpr size_t kRowElems = 576;
    constexpr size_t kRowBytesFp16 = kRowElems * sizeof(uint16_t);
    constexpr size_t kHybridKvI8RowBytes = 656;

    // Temporary FP16 buffer only if restoring a Hybrid-INT8 UVA entry into a VRAM batch slot
    std::vector<uint16_t> tmp_fp16;
    if (e.is_uva && !slot_in_uva) {
        tmp_fp16.resize(static_cast<size_t>(best_match) * kRowElems);
    }

    for (int32_t l = 0; l < L; ++l) {
        const auto& kv0 = kv_caches_[0]->layer(l);
        const bool is_swa = (kv0.type == LayerAttnType::SLIDING_SWA);
        if (is_swa) {
            if (best_need_swa_rebuild || e.host_vram_slab.empty() || e.layer_kv_bytes[l] == 0) continue;
            const size_t swa_slot_off = static_cast<size_t>(slot_id) * static_cast<size_t>(kv0.slot_stride) * kRowBytesFp16;
            const size_t nbytes = std::min(e.layer_kv_bytes[l], static_cast<size_t>(kv0.slot_stride) * kRowBytesFp16);
            for (int r = 0; r < num_ranks_; ++r) {
                cudaSetDevice(r);
                auto& kv = kv_caches_[r]->layer(l);
                cudaMemcpyAsync(static_cast<uint8_t*>(kv.kv_latent_vram) + swa_slot_off,
                                e.host_vram_slab.data() + e.layer_kv_vram_off[l],
                                nbytes, cudaMemcpyHostToDevice, streams_[r]);
            }
            continue;
        }
        // MLA layer: copy [0..best_match) into slot_id's VRAM or UVA partition on all ranks!
        const size_t dst_tok_off = static_cast<size_t>(slot_id) * static_cast<size_t>(slot_stride);
        const size_t dst_bytes   = static_cast<size_t>(best_match) * kRowBytesFp16;
        if (!e.is_uva) {
            if (e.host_vram_slab.empty() || e.layer_kv_bytes[l] < dst_bytes) continue;
            const uint8_t* src_p = e.host_vram_slab.data() + e.layer_kv_vram_off[l];
            for (int r = 0; r < num_ranks_; ++r) {
                auto& kv = kv_caches_[r]->layer(l);
                if (slot_in_uva) {
                    if (kv.kv_latent_uva_host) {
                        std::memcpy(static_cast<uint8_t*>(kv.kv_latent_uva_host) + dst_tok_off * kRowBytesFp16,
                                    src_p, dst_bytes);
                    }
                } else {
                    cudaSetDevice(r);
                    cudaMemcpyAsync(static_cast<uint8_t*>(kv.kv_latent_vram) + dst_tok_off * kRowBytesFp16,
                                    src_p, dst_bytes, cudaMemcpyHostToDevice, streams_[r]);
                }
            }
        } else {
            if (e.uva_host_slab.empty() || e.layer_kv_bytes[l] < static_cast<size_t>(best_match) * kHybridKvI8RowBytes) continue;
            const uint8_t* src_b = e.uva_host_slab.data() + e.layer_kv_uva_off[l];
            if (slot_in_uva) {
                if (kv0.kv_latent_uva_host) {
                    uint16_t* dst0 = static_cast<uint16_t*>(kv0.kv_latent_uva_host) + dst_tok_off * kRowElems;
                    #pragma omp parallel for schedule(static) if(best_match >= 256)
                    for (int32_t t = 0; t < best_match; ++t) {
                        unpack_hybrid_i8_row_to_fp16(src_b + static_cast<size_t>(t) * kHybridKvI8RowBytes,
                                                     dst0 + static_cast<size_t>(t) * kRowElems);
                    }
                    for (int r = 1; r < num_ranks_; ++r) {
                        auto& kvr = kv_caches_[r]->layer(l);
                        if (kvr.kv_latent_uva_host) {
                            std::memcpy(static_cast<uint16_t*>(kvr.kv_latent_uva_host) + dst_tok_off * kRowElems,
                                        dst0, dst_bytes);
                        }
                    }
                }
            } else {
                #pragma omp parallel for schedule(static) if(best_match >= 256)
                for (int32_t t = 0; t < best_match; ++t) {
                    unpack_hybrid_i8_row_to_fp16(src_b + static_cast<size_t>(t) * kHybridKvI8RowBytes,
                                                 tmp_fp16.data() + static_cast<size_t>(t) * kRowElems);
                }
                for (int r = 0; r < num_ranks_; ++r) {
                    cudaSetDevice(r);
                    auto& kv = kv_caches_[r]->layer(l);
                    cudaMemcpyAsync(static_cast<uint8_t*>(kv.kv_latent_vram) + dst_tok_off * kRowBytesFp16,
                                    tmp_fp16.data(), dst_bytes, cudaMemcpyHostToDevice, streams_[r]);
                }
                // Sync before next layer reuses tmp_fp16!
                for (int r = 0; r < num_ranks_; ++r) {
                    cudaSetDevice(r);
                    check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "tier3_batch_unpack_sync", r);
                }
            }
        }
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "tier3_batch_restore_sync", r);
    }
    out_matched = best_match;
    prefix_cache_hits_telemetry_.fetch_add(1, std::memory_order_relaxed);
    prefix_tokens_saved_telemetry_.fetch_add(static_cast<uint64_t>(best_match), std::memory_order_relaxed);
    return true;
}

void Hy41Tp4Runner::save_tier3_prefix_from_slot(const std::vector<int32_t>& tokens,
                                                const std::string& adp_key,
                                                int32_t slot_id,
                                                bool slot_in_uva,
                                                int32_t slot_stride,
                                                int32_t next_tok) {
    const int32_t n = static_cast<int32_t>(tokens.size());
    if (!kv_caches_[0] || slot_id < 0 || n < 512 || n > slot_stride) return;
    for (auto& e : tier3_cache_) {
        if (!e.is_uva && e.adapter_key == adp_key && e.num_tokens == n && e.tokens == tokens) {
            e.lru_tick = ++tier3_clock_;
            return;
        }
    }

    Tier3PrefixEntry entry;
    entry.tokens = tokens;
    entry.adapter_key = adp_key;
    entry.num_tokens = n;
    entry.next_tok = next_tok;
    entry.lru_tick = ++tier3_clock_;
    entry.is_uva = false;
    const int32_t L = cfg_.num_hidden_layers;
    entry.layer_kv_vram_off.assign(L, 0);
    entry.layer_kv_bytes.assign(L, 0);
    entry.layer_idx_vram_off.assign(L, 0);
    entry.layer_idx_bytes.assign(L, 0);
    entry.layer_kv_uva_off.assign(L, 0);
    entry.layer_idx_uva_off.assign(L, 0);

    constexpr size_t kRowBytesFp16 = 576 * sizeof(uint16_t);
    auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
    size_t total_bytes = 0;
    for (int32_t l = 0; l < L; ++l) {
        const auto& kv = kv_caches_[0]->layer(l);
        const bool is_swa = (kv.type == LayerAttnType::SLIDING_SWA);
        const int32_t save_toks = is_swa ? kv.slot_stride : n;
        const size_t kv_bytes = static_cast<size_t>(save_toks) * kRowBytesFp16;
        entry.layer_kv_bytes[l] = kv_bytes;
        entry.layer_kv_vram_off[l] = total_bytes;
        total_bytes += align256(kv_bytes);
    }
    if (total_bytes > tier3_max_bytes_) return;
    auto cur_total_bytes = [&]() {
        size_t s = 0;
        for (const auto& e : tier3_cache_) s += e.host_vram_slab.size() + e.uva_slab_bytes;
        return s;
    };
    while (cur_total_bytes() + total_bytes > tier3_max_bytes_) {
        int oldest = -1;
        for (size_t i = 0; i < tier3_cache_.size(); ++i) {
            if (oldest < 0 || tier3_cache_[i].lru_tick < tier3_cache_[oldest].lru_tick) oldest = static_cast<int>(i);
        }
        if (oldest < 0) break;
        tier3_cache_.erase(tier3_cache_.begin() + oldest);
    }
    try {
        entry.host_vram_slab.resize(total_bytes);
    } catch (...) {
        return;
    }

    cudaSetDevice(0);
    cudaError_t cerr = cudaSuccess;
    for (int32_t l = 0; l < L; ++l) {
        const auto& kv = kv_caches_[0]->layer(l);
        const bool is_swa = (kv.type == LayerAttnType::SLIDING_SWA);
        uint8_t* dst = entry.host_vram_slab.data() + entry.layer_kv_vram_off[l];
        if (is_swa) {
            const size_t off = static_cast<size_t>(slot_id) * static_cast<size_t>(kv.slot_stride) * kRowBytesFp16;
            cerr = cudaMemcpyAsync(dst, static_cast<const uint8_t*>(kv.kv_latent_vram) + off,
                                   entry.layer_kv_bytes[l], cudaMemcpyDeviceToHost, streams_[0]);
            if (cerr != cudaSuccess) break;
        } else if (slot_in_uva) {
            if (!kv.kv_latent_uva_host) return;
            const size_t off = static_cast<size_t>(slot_id) * static_cast<size_t>(slot_stride) * kRowBytesFp16;
            std::memcpy(dst, static_cast<const uint8_t*>(kv.kv_latent_uva_host) + off, entry.layer_kv_bytes[l]);
        } else {
            const size_t off = static_cast<size_t>(slot_id) * static_cast<size_t>(slot_stride) * kRowBytesFp16;
            cerr = cudaMemcpyAsync(dst, static_cast<const uint8_t*>(kv.kv_latent_vram) + off,
                                   entry.layer_kv_bytes[l], cudaMemcpyDeviceToHost, streams_[0]);
            if (cerr != cudaSuccess) break;
        }
    }
    if (cerr == cudaSuccess) cerr = cudaStreamSynchronize(streams_[0]);
    if (cerr != cudaSuccess) {
        check_cuda_watchdog(cerr, "tier3_batch_save_sync", 0);
        return;
    }
    if (tier3_cache_.size() >= tier3_max_slots_) {
        int oldest = 0;
        for (size_t i = 1; i < tier3_cache_.size(); ++i) {
            if (tier3_cache_[i].lru_tick < tier3_cache_[static_cast<size_t>(oldest)].lru_tick) oldest = static_cast<int>(i);
        }
        tier3_cache_[static_cast<size_t>(oldest)] = std::move(entry);
    } else {
        tier3_cache_.push_back(std::move(entry));
    }
    tier3_count_telemetry_.store(static_cast<int32_t>(tier3_cache_.size()));
}


void Hy41Tp4Runner::save_l1_uva_snapshot(const std::vector<int32_t>& ids, const std::string& adp_key) {
    if (!use_uva_kv_ || !kv_caches_[0] || ids.size() < 64) return;
    const int32_t L = cfg_.num_hidden_layers;
    auto align256 = [](size_t x) { return (x + 255ULL) & ~255ULL; };
    if (!l1_uva_swa_pinned_) {
        l1_uva_swa_off_.assign(L, 0);
        l1_uva_swa_bytes_.assign(L, 0);
        size_t tot = 0;
        for (int32_t l = 0; l < L; ++l) {
            const auto& kv = kv_caches_[0]->layer(l);
            if (kv.type != LayerAttnType::SLIDING_SWA) continue;
            const size_t nb = static_cast<size_t>(kv.max_tokens) * 576 * sizeof(uint16_t);
            l1_uva_swa_off_[l] = tot;
            l1_uva_swa_bytes_[l] = nb;
            tot += align256(nb);
        }
        if (tot == 0) return;
        cudaSetDevice(0);
        if (cudaHostAlloc(&l1_uva_swa_pinned_, tot, cudaHostAllocDefault) != cudaSuccess) {
            l1_uva_swa_pinned_ = nullptr;
            return;
        }
        l1_uva_swa_total_bytes_ = tot;
    }
    cudaSetDevice(0);
    cudaError_t cerr = cudaSuccess;
    uint8_t* base = static_cast<uint8_t*>(l1_uva_swa_pinned_);
    for (int32_t l = 0; l < L; ++l) {
        if (l1_uva_swa_bytes_[l] == 0) continue;
        const auto& kv = kv_caches_[0]->layer(l);
        cerr = cudaMemcpyAsync(base + l1_uva_swa_off_[l], kv.kv_latent_vram,
                               l1_uva_swa_bytes_[l], cudaMemcpyDeviceToHost, streams_[0]);
        if (cerr != cudaSuccess) break;
    }
    if (cerr == cudaSuccess) cerr = cudaStreamSynchronize(streams_[0]);
    if (cerr != cudaSuccess) {
        check_cuda_watchdog(cerr, "l1_uva_swa_snapshot", 0);
        invalidate_l1_uva_cache();
        return;
    }
    l1_uva_prefix_tokens_ = ids;
    l1_uva_adapter_key_   = adp_key;
    l1_uva_pool_cap_      = kv_caches_[0]->max_uva_seq_len();
    l1_uva_salience_prof_ = last_salience_prof_;
}

bool Hy41Tp4Runner::try_restore_l1_uva_prefix(const std::vector<int32_t>& ids,
                                              const std::string& adp_key,
                                              int32_t& out_matched) {
    out_matched = 0;
    if (!use_uva_kv_ || !kv_caches_[0] || !l1_uva_swa_pinned_ ||
        l1_uva_prefix_tokens_.empty() || l1_uva_adapter_key_ != adp_key ||
        kv_caches_[0]->max_uva_seq_len() != l1_uva_pool_cap_) {
        return false;
    }
    const int32_t prev_n = static_cast<int32_t>(l1_uva_prefix_tokens_.size());
    const int32_t lim = std::min<int32_t>(prev_n, static_cast<int32_t>(ids.size()));
    int32_t m = 0;
    while (m < lim && l1_uva_prefix_tokens_[static_cast<size_t>(m)] == ids[static_cast<size_t>(m)]) ++m;
    if (m >= static_cast<int32_t>(ids.size())) m = static_cast<int32_t>(ids.size()) - 1;
    m &= ~3; // Align UVA DSA group boundary
    if (m < 64) return false;

    const int32_t swa_ring = cfg_.sliding_window + 16;
    const int32_t ring_valid_lo = std::max(0, prev_n - swa_ring);
    const int32_t need_lo = std::max(0, m - cfg_.sliding_window + 1);
    bool need_swa_rebuild = false;
    if (need_lo < ring_valid_lo) {
        m = (m - cfg_.sliding_window) & ~3;
        if (m < 64) return false;
        need_swa_rebuild = true;
    }

    auto t0 = std::chrono::steady_clock::now();
    if (!need_swa_rebuild) {
        const int32_t L = cfg_.num_hidden_layers;
        const uint8_t* base = static_cast<const uint8_t*>(l1_uva_swa_pinned_);
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            for (int32_t l = 0; l < L; ++l) {
                if (l1_uva_swa_bytes_[l] == 0) continue;
                auto& kv = kv_caches_[r]->layer(l);
                cudaMemcpyAsync(kv.kv_latent_vram, base + l1_uva_swa_off_[l],
                                l1_uva_swa_bytes_[l], cudaMemcpyHostToDevice, streams_[r]);
            }
        }
        for (int r = 0; r < num_ranks_; ++r) {
            cudaSetDevice(r);
            check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "l1_uva_swa_restore_sync", r);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[HuaTeng L1-UVA Zero-Copy%s] Reused %d exact FP16 tokens in %.2f ms (0 DDR4 unpack!)\n",
                need_swa_rebuild ? " + SWA512-Rewind" : "", m, ms);
    out_matched = m;
    return true;
}

Status Hy41Tp4Runner::grow_uva_pool_all_ranks(int32_t target_uva, int32_t preserve_tokens) {
    if (!kv_caches_[0]) return Status::Error("KV cache not initialized");
    const int32_t prev_cap = kv_caches_[0]->max_uva_seq_len();
    if (prev_cap >= target_uva) return Status::OK();
    if (target_uva > max_uva_seq_len_) {
        return Status::Error("Requested Tier-2 UVA context (" + std::to_string(target_uva / 1024) +
                             "K tokens) exceeds configured hardware-safe ceiling (" +
                             std::to_string(max_uva_seq_len_ / 1024) + "K; set HUATENG_MAX_UVA_TOKENS to override)");
    }

    // Step 1: Reclaim graphs & decode-time Elastic-VRAM (+484 MiB/GPU on 3x 7900 XTX, 0-D2H <0.5ms)
    // BEFORE asking the GPU driver to map multi-GB Tier-2 UVA page tables!
    evict_batch_graphs(0);
    evict_verify_graphs(0);
    if (d_elastic_slab_[0]) release_elastic_expert_slab();
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaStreamSynchronize(streams_[r]);
    }

    // Step 2: Pre-flight VRAM + Host RAM + HIP TTM headroom guard BEFORE calling a single host pinned alloc!
    // Prevents exhausting GPU MMU page-table VRAM (amdgpu_vm_ptes_update BUG) or OOM-killing the host.
    size_t num_mla_layers = 0;
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
        if (cfg_.layer_attn_types[l] != LayerAttnType::SLIDING_SWA) ++num_mla_layers;
    }
    const size_t latent_width = static_cast<size_t>(cfg_.kv_lora_rank + cfg_.qk_rope_head_dim); // 576
    const size_t kv_bytes = static_cast<size_t>(target_uva) * latent_width * sizeof(uint16_t);
    const size_t idx_groups = (static_cast<size_t>(target_uva) + cfg_.index_compress_ratio - 1) /
                              static_cast<size_t>(cfg_.index_compress_ratio);
    const size_t idx_bytes = idx_groups * static_cast<size_t>(cfg_.index_head_dim) * sizeof(uint16_t);
    const size_t per_rank_bytes = num_mla_layers * (kv_bytes + idx_bytes);
    const size_t total_new_bytes = static_cast<size_t>(num_ranks_) * per_rank_bytes;

    // 2a. Per-GPU free VRAM check on AMD ROCm/HIP: amdgpu KFD allocates GPU VM page-table blocks (PTB)
    // directly out of visible VRAM; letting free VRAM hit 0 during multi-GB hipHostMalloc can trigger
    // kernel `amdgpu_vm_ptes_update` BUG. (On NVIDIA CUDA, GPU MMU PTEs live in driver-reserved memory,
    // so 4x2080Ti safely runs 1M UVA even with <100 MiB visible cudaMemGetInfo free VRAM.)
#if defined(HUATENG_USE_HIP)
    constexpr size_t kMinFreeVramBytes = 384ULL * 1024 * 1024;
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        size_t free_v = 0, tot_v = 0;
        if (cudaMemGetInfo(&free_v, &tot_v) == cudaSuccess && free_v < kMinFreeVramBytes) {
            return Status::Error("Tier-2 UVA growth to " + std::to_string(target_uva / 1024) +
                                 "K rejected: GPU " + std::to_string(r) + " free VRAM (" +
                                 std::to_string(free_v / (1024 * 1024)) + " MiB) below safe " +
                                 std::to_string(kMinFreeVramBytes / (1024 * 1024)) + " MiB MMU page-table floor");
        }
    }
#endif

    // 2b. Host MemAvailable (+ Linux amdgpu TTM pages_limit on HIP) check
#if defined(__linux__)
    size_t mem_total_b = 0, mem_avail_b = 0;
    if (FILE* fp = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), fp)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) mem_total_b = static_cast<size_t>(kb) * 1024ULL;
            else if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) mem_avail_b = static_cast<size_t>(kb) * 1024ULL;
        }
        std::fclose(fp);
    }
    (void)mem_total_b;
    constexpr size_t kHostHeadroomBytes = 8ULL * 1024 * 1024 * 1024; // Keep >= 8 GiB for OS + KFD/CUDA
    if (mem_avail_b > 0 && mem_avail_b < total_new_bytes + kHostHeadroomBytes) {
        return Status::Error("Tier-2 UVA growth to " + std::to_string(target_uva / 1024) +
                             "K rejected: need " + std::to_string(total_new_bytes / (1024 * 1024 * 1024)) +
                             " GiB (+8 GiB headroom) but MemAvailable is " +
                             std::to_string(mem_avail_b / (1024 * 1024 * 1024)) + " GiB");
    }
#if defined(HUATENG_USE_HIP)
    size_t ttm_limit_b = mem_total_b / 2; // Linux amdgpu TTM default = 50% of MemTotal
    if (FILE* tf = std::fopen("/sys/module/ttm/parameters/pages_limit", "r")) {
        unsigned long long pages = 0;
        if (std::fscanf(tf, "%llu", &pages) == 1 && pages > 0) {
            ttm_limit_b = static_cast<size_t>(pages) * 4096ULL;
        }
        std::fclose(tf);
    }
    const size_t old_uva_bytes = (prev_cap > 0 && preserve_tokens > 0)
        ? (total_new_bytes * static_cast<size_t>(prev_cap)) / static_cast<size_t>(target_uva)
        : 0;
    // When preserve_tokens == 0 (cold long prompt!), we free old slabs BEFORE allocating target_uva,
    // eliminating the old+new double-peak GTT spike (e.g. 85.5 GiB -> 57.0 GiB at 1M!).
    if (ttm_limit_b > 0 && (total_new_bytes + old_uva_bytes) > (ttm_limit_b * 3) / 4) {
        return Status::Error("Tier-2 UVA growth to " + std::to_string(target_uva / 1024) +
                             "K rejected: peak GTT (" +
                             std::to_string((total_new_bytes + old_uva_bytes) / (1024 * 1024 * 1024)) +
                             " GiB) exceeds 75% of amdgpu TTM limit (" +
                             std::to_string(ttm_limit_b / (1024 * 1024 * 1024)) + " GiB)");
    }
#endif
#endif

    // Step 3: When preserve_tokens == 0, drop old slabs first so peak pinned RAM/TTM is strictly 1x target_uva!
    if (preserve_tokens <= 0 && prev_cap > 0) {
        for (int r = 0; r < num_ranks_; ++r) {
            (void)kv_caches_[r]->trim_uva_pool(cfg_, r, 0);
        }
    }

    // Step 4: Allocate across ranks (serial on HIP to avoid KFD amdgpu_vm_ptes_update races; parallel on CUDA).
    std::array<Status, kMaxRanks> usts;
    for (int r = 0; r < num_ranks_; ++r) usts[r] = Status::OK();
#if defined(HUATENG_USE_HIP)
    int failed_rank = -1;
    for (int r = 0; r < num_ranks_; ++r) {
        usts[r] = kv_caches_[r]->ensure_uva_pool(cfg_, r, target_uva, preserve_tokens);
        if (!usts[r]) { failed_rank = r; break; }
    }
    if (failed_rank >= 0) {
        const int32_t recover_cap = (preserve_tokens > 0) ? prev_cap : std::min(prev_cap, kInitUvaSeqLen);
        for (int r = 0; r < num_ranks_; ++r) {
            (void)kv_caches_[r]->trim_uva_pool(cfg_, r, 0);
        }
        if (recover_cap > 0) {
            for (int r = 0; r < num_ranks_; ++r) {
                (void)kv_caches_[r]->ensure_uva_pool(cfg_, r, recover_cap, 0);
            }
        }
        return usts[failed_rank];
    }
#else
    {
        std::vector<std::thread> u_ths;
        u_ths.reserve(num_ranks_);
        for (int r = 0; r < num_ranks_; ++r) {
            u_ths.emplace_back([&, r]() {
                usts[r] = kv_caches_[r]->ensure_uva_pool(cfg_, r, target_uva, preserve_tokens);
            });
        }
        for (auto& th : u_ths) th.join();
    }
    int failed_rank = -1;
    for (int r = 0; r < num_ranks_; ++r) {
        if (!usts[r]) { failed_rank = r; break; }
    }
    if (failed_rank >= 0) {
        for (int r = 0; r < num_ranks_; ++r) {
            if (kv_caches_[r]->max_uva_seq_len() > prev_cap) {
                (void)kv_caches_[r]->trim_uva_pool(cfg_, r, prev_cap);
            }
        }
        return usts[failed_rank];
    }
#endif
    return Status::OK();
}

void Hy41Tp4Runner::trim_uva_pool_if_grown() {
    if (!kv_caches_[0] || kv_caches_[0]->max_uva_seq_len() <= kInitUvaSeqLen) return;
    invalidate_l1_uva_cache();
    touch_progress();
    const int32_t prev_k = kv_caches_[0]->max_uva_seq_len() / 1024;
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        cudaStreamSynchronize(streams_[r]);
    }
    evict_batch_graphs(0);
    evict_verify_graphs(0);
    std::array<Status, kMaxRanks> tsts;
#if defined(HUATENG_USE_HIP)
    for (int r = 0; r < num_ranks_; ++r) {
        tsts[r] = kv_caches_[r]->trim_uva_pool(cfg_, r, kInitUvaSeqLen);
    }
#else
    std::vector<std::thread> t_ths;
    t_ths.reserve(num_ranks_);
    for (int r = 0; r < num_ranks_; ++r) {
        t_ths.emplace_back([&, r]() {
            tsts[r] = kv_caches_[r]->trim_uva_pool(cfg_, r, kInitUvaSeqLen);
        });
    }
    for (auto& th : t_ths) th.join();
#endif
    touch_progress();
    for (int r = 0; r < num_ranks_; ++r) {
        if (!tsts[r]) {
            std::fprintf(stderr, "[HuaTeng SSD-TRIM] Rank %d trim warn: %s\n", r, tsts[r].message.c_str());
        }
    }
    std::printf("[HuaTeng SSD-TRIM] Reclaimed Tier-2 UVA pool: %dK -> %dK tokens (pinned DDR4 + GPU MMU freed)\n",
                prev_k, kInitUvaSeqLen / 1024);
    std::fflush(stdout);
    // Re-capture Verify{2,3,4,6,7,10} + Top64 decode graphs during idle trim (~470 ms) so the very next
    // interactive user never pays synchronous multi-second graph re-capture (previously 3.2 tok/s cold stall!).
    cached_prefix_tokens_.clear();
    cached_kv_end_pos_ = 0;
    warmup_decode_graphs();
    // After freeing a large >=512K pinned UVA pool (e.g. ~48 GiB on 1M), asynchronously re-warm any
    // Linux page-cache Engram pages evicted during the 1M run so subsequent short turns stay 0-NVMe-fault!
    if (prev_k >= 512) {
        launch_engram_prewarm_async();
    }
}

Status Hy41Tp4Runner::migrate_solo_vram_to_uva(int32_t cur_len, int32_t target_total) {
    if (use_uva_kv_) return Status::OK();
    if (!kv_caches_[0] || cur_len < 0) return Status::Error("KV cache not initialized for VRAM->UVA migration");
    int32_t target_uva = kInitUvaSeqLen;
    while (target_uva < target_total && target_uva < max_uva_seq_len_) {
        target_uva = std::min(max_uva_seq_len_, target_uva * 2);
    }
    Status ust = grow_uva_pool_all_ranks(target_uva, 0);
    if (!ust) return ust;
    const size_t kv_bytes = static_cast<size_t>(cur_len) * 576 * sizeof(uint16_t);
    const size_t idx_grps = (static_cast<size_t>(cur_len) + 3) / 4;
    const size_t idx_bytes = idx_grps * static_cast<size_t>(cfg_.index_head_dim) * sizeof(uint16_t);
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto& kv = kv_caches_[r]->layer(l);
            if (kv.type == LayerAttnType::SLIDING_SWA) continue;
            if (kv_bytes > 0 && kv.kv_latent_vram && kv.kv_latent_uva_host) {
                check_cuda_watchdog(
                    cudaMemcpyAsync(kv.kv_latent_uva_host, kv.kv_latent_vram, kv_bytes,
                                    cudaMemcpyDeviceToHost, streams_[r]),
                    "solo_vram_to_uva_kv", r);
            }
            if (idx_bytes > 0 && kv.indexer_k_vram && kv.indexer_k_uva_host) {
                check_cuda_watchdog(
                    cudaMemcpyAsync(kv.indexer_k_uva_host, kv.indexer_k_vram, idx_bytes,
                                    cudaMemcpyDeviceToHost, streams_[r]),
                    "solo_vram_to_uva_idx", r);
            }
        }
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "solo_vram_to_uva_sync", r);
    }
    use_uva_kv_ = true;
    std::printf("[HuaTeng Tier-2 UVA] Live VRAM->UVA migration at pos=%d -> %dK Pinned Host UVA\n",
                cur_len, target_uva / 1024);
    std::fflush(stdout);
    return Status::OK();
}

void Hy41Tp4Runner::sync_hot_vram_tail_to_uva(int32_t gen_len) {
    if (!hot_vram_active_ || gen_len <= 0 || hot_vram_len_ <= 0) return;
    if (hot_kv_i8_active_) {
        constexpr size_t kHybridKvI8RowBytes = 656;
        const size_t packed_bytes = static_cast<size_t>(gen_len) * kHybridKvI8RowBytes;
        std::vector<uint8_t> tmp(packed_bytes);
        cudaSetDevice(0);
        for (int32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto& kv0 = kv_caches_[0]->layer(l);
            if (kv0.type == LayerAttnType::SLIDING_SWA || !kv0.kv_latent_vram || !kv0.kv_latent_uva_host) continue;
            const uint8_t* src = static_cast<const uint8_t*>(kv0.kv_latent_vram)
                               + static_cast<size_t>(hot_vram_len_) * kHybridKvI8RowBytes;
            check_cuda_watchdog(
                cudaMemcpyAsync(tmp.data(), src, packed_bytes, cudaMemcpyDeviceToHost, streams_[0]),
                "hot_vram_i8_tail_to_host", 0);
            check_cuda_watchdog(cudaStreamSynchronize(streams_[0]), "hot_vram_i8_tail_sync", 0);
            uint16_t* dst0 = static_cast<uint16_t*>(kv0.kv_latent_uva_host)
                           + static_cast<size_t>(hot_vram_prompt_len_) * 576;
            for (int32_t t = 0; t < gen_len; ++t) {
                unpack_hybrid_i8_row_to_fp16(tmp.data() + static_cast<size_t>(t) * kHybridKvI8RowBytes,
                                             dst0 + static_cast<size_t>(t) * 576);
            }
            const size_t fp16_bytes = static_cast<size_t>(gen_len) * 576 * sizeof(uint16_t);
            for (int r = 1; r < num_ranks_; ++r) {
                auto& kvr = kv_caches_[r]->layer(l);
                if (kvr.kv_latent_uva_host) {
                    std::memcpy(static_cast<uint16_t*>(kvr.kv_latent_uva_host)
                                + static_cast<size_t>(hot_vram_prompt_len_) * 576, dst0, fp16_bytes);
                }
            }
        }
        return;
    }
    const size_t copy_bytes = static_cast<size_t>(gen_len) * 576 * sizeof(uint16_t);
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto& kv = kv_caches_[r]->layer(l);
            if (kv.type == LayerAttnType::SLIDING_SWA || !kv.kv_latent_vram || !kv.kv_latent_uva_host) continue;
            const half* src = static_cast<const half*>(kv.kv_latent_vram)
                            + static_cast<size_t>(hot_vram_len_) * 576;
            half* dst = static_cast<half*>(kv.kv_latent_uva_host)
                      + static_cast<size_t>(hot_vram_prompt_len_) * 576;
            check_cuda_watchdog(
                cudaMemcpyAsync(dst, src, copy_bytes, cudaMemcpyDeviceToHost, streams_[r]),
                "hot_vram_tail_to_uva", r);
        }
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "hot_vram_tail_to_uva_sync", r);
    }
}

void Hy41Tp4Runner::ensure_salience_mapped_buffers() {
    if (h_cpu_salience_gate_) return;
    cudaSetDevice(0);
    constexpr unsigned int kMappedFlags = cudaHostAllocMapped | cudaHostAllocPortable;
    if (cudaHostAlloc(&h_cpu_salience_gate_, 262144ULL * sizeof(float), kMappedFlags) == cudaSuccess) {
        cudaHostGetDevicePointer(&d_cpu_salience_gate_, h_cpu_salience_gate_, 0);
    }
    if (cudaHostAlloc(&h_hot_sel_toks_, 16384ULL * sizeof(int32_t), kMappedFlags) == cudaSuccess) {
        cudaHostGetDevicePointer(&d_hot_sel_toks_, h_hot_sel_toks_, 0);
    }
    if (cudaHostAlloc(&h_patch_idx_, 4096ULL * sizeof(int32_t), kMappedFlags) == cudaSuccess) {
        cudaHostGetDevicePointer(&d_patch_idx_, h_patch_idx_, 0);
    }
}

int32_t Hy41Tp4Runner::apply_eviction_bloom_hot_patch(const std::vector<int32_t>& query_ids) {
    if (!hot_vram_active_ || !hot_kv_i8_active_ || hot_vram_len_ < 4096 || hot_vram_mid_toks_ < 128 ||
        !h_patch_idx_ || !d_patch_idx_) return 0;
    const int32_t max_patch = std::min<int32_t>(1024, hot_vram_mid_toks_ / 3);
    const int32_t rem_patch = max_patch - hot_bloom_patched_rows_;
    if (rem_patch < 16) return 0;

    std::vector<int32_t> hit_positions;
    (void)hot_eviction_bloom_.probe_query_anchors(query_ids, tokenizer_, hit_positions, 24);
    if (hit_positions.empty()) return 0;

    // Filter out anchor positions already patched into Hot-VRAM during prefill or earlier decode turns
    std::vector<int32_t> fresh_hits;
    fresh_hits.reserve(hit_positions.size());
    for (int32_t p : hit_positions) {
        if (std::find(hot_bloom_patched_anchors_.begin(), hot_bloom_patched_anchors_.end(), p) ==
            hot_bloom_patched_anchors_.end()) {
            fresh_hits.push_back(p);
        }
    }
    if (fresh_hits.empty()) return 0;

    // Gather deduplicated +-24-token contiguous window around each fresh evicted anchor hit,
    // strictly bounded within the cumulative tail budget of the middle DSA zone so we NEVER touch
    // pinned system/sink rows [0..sink_toks), earlier patched rows, or the local+chunk tail!
    const int32_t sink_toks = std::max<int32_t>(64, hot_vram_sink_g_ * 4);
    std::vector<int32_t> src_toks;
    src_toks.reserve(fresh_hits.size() * 48);
    const int32_t max_src = std::max<int32_t>(0, hot_vram_prompt_len_);
    for (int32_t p : fresh_hits) {
        const int32_t lo = std::max<int32_t>(sink_toks, p - 24);
        const int32_t hi = std::min<int32_t>(max_src, p + 24);
        for (int32_t t = lo; t < hi; ++t) {
            src_toks.push_back(t);
        }
    }
    std::sort(src_toks.begin(), src_toks.end());
    src_toks.erase(std::unique(src_toks.begin(), src_toks.end()), src_toks.end());
    if (static_cast<int32_t>(src_toks.size()) > rem_patch) src_toks.resize(static_cast<size_t>(rem_patch));
    if (src_toks.empty()) return 0;

    const int32_t num_rows = static_cast<int32_t>(src_toks.size());
    // Allocate cumulative non-overlapping slots downward from the lowest-priority tail of the middle DSA zone
    const int32_t dst_base = sink_toks + hot_vram_mid_toks_ - hot_bloom_patched_rows_ - num_rows;
    if (dst_base < sink_toks) return 0;
    for (int32_t i = 0; i < num_rows; ++i) {
        h_patch_idx_[i]        = src_toks[static_cast<size_t>(i)];
        h_patch_idx_[2048 + i] = dst_base + i;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);

    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        for (int32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
            auto& kv = kv_caches_[r]->layer(l);
            if (kv.type == LayerAttnType::SLIDING_SWA || !kv.kv_latent_uva_dev || !kv.kv_latent_vram) continue;
            cuda_ops::launch_dsa_patch_hot_vram_i8(
                static_cast<const half*>(kv.kv_latent_uva_dev),
                kv.kv_latent_vram,
                d_patch_idx_, d_patch_idx_ + 2048, num_rows, streams_[r]);
        }
    }
    for (int r = 0; r < num_ranks_; ++r) {
        cudaSetDevice(r);
        check_cuda_watchdog(cudaStreamSynchronize(streams_[r]), "bloom_hot_patch_sync", r);
    }
    hot_bloom_patched_rows_ += num_rows;
    for (int32_t p : fresh_hits) hot_bloom_patched_anchors_.push_back(p);
    bloom_hot_refreshes_telemetry_.fetch_add(1, std::memory_order_relaxed);
    std::printf("[HuaTeng Eviction-Bloom Patch] Hit %zu evicted anchor(s) -> patched %d KV rows into Hot-VRAM slots [%d..%d) in <0.5ms!\n",
                fresh_hits.size(), num_rows, dst_base, dst_base + num_rows);
    return num_rows;
}

void Hy41Tp4Runner::schedule_lazy_uva_trim() {
    if (!kv_caches_[0] || kv_caches_[0]->max_uva_seq_len() <= kInitUvaSeqLen) return;
    std::thread old_thread;
    {
        std::lock_guard<std::mutex> lk(req_mu_);
        last_uva_use_tp_ = std::chrono::steady_clock::now();
        uva_trim_pending_ = true;
        if (uva_trim_running_) return;
        if (uva_trim_thread_.joinable()) old_thread = std::move(uva_trim_thread_);
        uva_trim_running_ = true;
    }
    if (old_thread.joinable()) old_thread.join();
    uva_trim_thread_ = std::thread([this]() {
        while (!destroying_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            if (destroying_.load(std::memory_order_acquire)) break;
            std::unique_lock<std::mutex> lk(req_mu_);
            if (!uva_trim_pending_) break;
            if (engine_busy_ || !pending_reqs_.empty()) continue;
            // Healthy-RAM Prefix Cache Preservation: read Linux /proc/meminfo MemAvailable before
            // evicting 256K-512K hot L1-UVA prefix caches! Only reclaim <=512K pools under real RAM
            // pressure (< HUATENG_UVA_IDLE_EVICT_MIB, default 16 GiB) so reading pauses never trigger
            // 100s cold re-prefills. Still reclaim 1M (>512K) pools after 180s to keep RAM headroom.
            const int32_t cur_uva = kv_caches_[0] ? kv_caches_[0]->max_uva_seq_len() : kInitUvaSeqLen;
            const int idle_trim_sec = (cur_uva <= 262144) ? 300 : ((cur_uva <= 524288) ? 180 : 120);
            auto idle_s = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - last_uva_use_tp_).count();
            if (idle_s < idle_trim_sec) continue;
            if (cur_uva <= 524288) {
                int64_t evict_mib = 16384;
                if (const char* env_e = std::getenv("HUATENG_UVA_IDLE_EVICT_MIB")) {
                    int64_t v = std::atoll(env_e);
                    if (v >= 2048 && v <= 65536) evict_mib = v;
                }
                int64_t avail_mib = -1;
                if (FILE* mf = std::fopen("/proc/meminfo", "r")) {
                    char buf[256];
                    while (std::fgets(buf, sizeof(buf), mf)) {
                        unsigned long long kb = 0;
                        if (std::sscanf(buf, "MemAvailable: %llu kB", &kb) == 1) {
                            avail_mib = static_cast<int64_t>(kb / 1024ULL);
                            break;
                        }
                    }
                    std::fclose(mf);
                }
                if (avail_mib >= evict_mib) {
                    uva_trim_pending_ = false;
                    std::printf("[HuaTeng SSD-TRIM] Preserved %dK hot L1-UVA cache (MemAvailable=%lld MiB >= %lld MiB)\n",
                                cur_uva / 1024, static_cast<long long>(avail_mib), static_cast<long long>(evict_mib));
                    std::fflush(stdout);
                    break;
                }
            }
            engine_busy_ = true;
            uva_trim_pending_ = false;
            lk.unlock();
            trim_uva_pool_if_grown();
            bool need_drain = false;
            lk.lock();
            if (!pending_reqs_.empty()) {
                need_drain = true;
            } else {
                engine_busy_ = false;
                req_cv_.notify_all();
            }
            lk.unlock();
            if (need_drain) run_continuous_scheduler();
            break;
        }
        std::lock_guard<std::mutex> lk(req_mu_);
        uva_trim_running_ = false;
    });
}


} // namespace huateng
