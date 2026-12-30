#include "huateng/kernels_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace huateng {
namespace cpu_ops {

namespace {

inline float fp16_to_fp32_scalar(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = (h >> 15) & 0x1;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        f = sign << 31;
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000U | (mant << 13);
    } else {
        f = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
#endif
}

inline float bf16_to_fp32_scalar(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &u, sizeof(float));
    return out;
}

inline float silu_clamped(float g, float u, float limit) {
    float s = g / (1.0f + std::exp(-g));
    float prod = s * u;
    if (prod > limit) prod = limit;
    if (prod < -limit) prod = -limit;
    return prod;
}

} // namespace

// -----------------------------------------------------------------------------
// 100% Original AVX-512 Group-128 Symmetric INT4 GEMV
// Weight layout: W_packed[row, k/8] uint32 (8x 4-bit nibbles, shifted by +8 -> signed [-8..+7])
//                scales_fp16[row, k/128] uint16 FP16
// Optimized for Dual-Xeon Platinum 8222L (Cascade Lake AVX-512F/BW/VL/DQ)
// -----------------------------------------------------------------------------
void avx512_gemv_int4_g128_rows(
    const uint32_t* W_packed,
    const uint16_t* scales_fp16,
    const float* x,
    float* y,
    int32_t K,
    int32_t row_begin,
    int32_t row_end) {
    const int32_t words_per_row = K / 8;
    const int32_t groups_per_row = K / 128;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i v_mask4 = _mm512_set1_epi32(0x0F);
    const __m512i v_zero8 = _mm512_set1_epi32(8);

    for (int32_t r = row_begin; r < row_end; ++r) {
        const uint32_t* w_row = W_packed + static_cast<size_t>(r) * words_per_row;
        const uint16_t* s_row = scales_fp16 + static_cast<size_t>(r) * groups_per_row;
        __m512 total_acc = _mm512_setzero_ps();

        for (int32_t g = 0; g < groups_per_row; ++g) {
            const float scale = fp16_to_fp32_scalar(s_row[g]);
            const __m512 v_scale = _mm512_set1_ps(scale);
            const uint32_t* wg = w_row + g * 16;   // 16 uint32 = 128 int4 weights
            const float* xg = x + g * 128;

            // Load 16 uint32 words = 128 packed 4-bit weights in one ZMM register!
            __m512i packed = _mm512_loadu_si512(reinterpret_cast<const void*>(wg));
            __m512 grp_acc = _mm512_setzero_ps();

            // Unroll 8 nibbles -> 8 x 16 = 128 FMAs
            // Note: nibbles live in lane-strided layout matching our offline packer:
            //   word j nibble n holds weight for k = g*128 + n*16 + j
            for (int n = 0; n < 8; ++n) {
                __m512i shifted = (n == 0) ? packed : _mm512_srli_epi32(packed, n * 4);
                __m512i nib = _mm512_sub_epi32(_mm512_and_si512(shifted, v_mask4), v_zero8);
                __m512 wf = _mm512_cvtepi32_ps(nib);
                __m512 xv = _mm512_loadu_ps(xg + n * 16);
                grp_acc = _mm512_fmadd_ps(wf, xv, grp_acc);
            }
            total_acc = _mm512_fmadd_ps(grp_acc, v_scale, total_acc);
        }
        y[r] = _mm512_reduce_add_ps(total_acc);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256i v_mask4 = _mm256_set1_epi32(0x0F);
    const __m256i v_zero8 = _mm256_set1_epi32(8);

    for (int32_t r = row_begin; r < row_end; ++r) {
        const uint32_t* w_row = W_packed + static_cast<size_t>(r) * words_per_row;
        const uint16_t* s_row = scales_fp16 + static_cast<size_t>(r) * groups_per_row;
        __m256 total_acc0 = _mm256_setzero_ps();
        __m256 total_acc1 = _mm256_setzero_ps();

        for (int32_t g = 0; g < groups_per_row; ++g) {
            const __m256 v_scale = _mm256_set1_ps(fp16_to_fp32_scalar(s_row[g]));
            const uint32_t* wg = w_row + g * 16;
            const float* xg = x + g * 128;
            __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wg));
            __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wg + 8));
            __m256 ga0 = _mm256_setzero_ps();
            __m256 ga1 = _mm256_setzero_ps();

            for (int n = 0; n < 8; ++n) {
                __m256i sh0 = (n == 0) ? p0 : _mm256_srli_epi32(p0, n * 4);
                __m256i sh1 = (n == 0) ? p1 : _mm256_srli_epi32(p1, n * 4);
                __m256 wf0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(sh0, v_mask4), v_zero8));
                __m256 wf1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(sh1, v_mask4), v_zero8));
                ga0 = _mm256_fmadd_ps(wf0, _mm256_loadu_ps(xg + n * 16), ga0);
                ga1 = _mm256_fmadd_ps(wf1, _mm256_loadu_ps(xg + n * 16 + 8), ga1);
            }
            total_acc0 = _mm256_fmadd_ps(ga0, v_scale, total_acc0);
            total_acc1 = _mm256_fmadd_ps(ga1, v_scale, total_acc1);
        }
        __m256 s8 = _mm256_add_ps(total_acc0, total_acc1);
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
        y[r] = _mm_cvtss_f32(s4);
    }
#else
    for (int32_t r = row_begin; r < row_end; ++r) {
        const uint32_t* w_row = W_packed + static_cast<size_t>(r) * words_per_row;
        const uint16_t* s_row = scales_fp16 + static_cast<size_t>(r) * groups_per_row;
        float acc = 0.0f;
        for (int32_t g = 0; g < groups_per_row; ++g) {
            float scale = fp16_to_fp32_scalar(s_row[g]);
            float gsum = 0.0f;
            for (int n = 0; n < 8; ++n) {
                for (int j = 0; j < 16; ++j) {
                    int32_t q = static_cast<int32_t>((w_row[g * 16 + j] >> (n * 4)) & 0x0F) - 8;
                    gsum += static_cast<float>(q) * x[g * 128 + n * 16 + j];
                }
            }
            acc += gsum * scale;
        }
        y[r] = acc;
    }
#endif
}

// -----------------------------------------------------------------------------
// 100% Original AVX-512 Lossless Native BF16 GEMV (for Hy4.1-flash full BF16)
// -----------------------------------------------------------------------------
void avx512_gemv_bf16_rows(
    const uint16_t* W_bf16,
    const float* x,
    float* y,
    int32_t K,
    int32_t row_begin,
    int32_t row_end) {
#if defined(__AVX512F__)
    for (int32_t r = row_begin; r < row_end; ++r) {
        const uint16_t* w_row = W_bf16 + static_cast<size_t>(r) * K;
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        int32_t k = 0;
        for (; k + 32 <= K; k += 32) {
            // Load 16 BF16 -> zero-extend to 16 uint32 -> shift left 16 -> 16 FP32!
            __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_row + k));
            __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_row + k + 16));
            __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b0), 16));
            __m512 w1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b1), 16));
            acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + k), acc0);
            acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + k + 16), acc1);
        }
        float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        for (; k < K; ++k) {
            sum += bf16_to_fp32_scalar(w_row[k]) * x[k];
        }
        y[r] = sum;
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (int32_t r = row_begin; r < row_end; ++r) {
        const uint16_t* w_row = W_bf16 + static_cast<size_t>(r) * K;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int32_t k = 0;
        for (; k + 16 <= K; k += 16) {
            __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row + k));
            __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row + k + 8));
            __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
            __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + k), acc0);
            acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + k + 8), acc1);
        }
        __m256 s8 = _mm256_add_ps(acc0, acc1);
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
        float sum = _mm_cvtss_f32(s4);
        for (; k < K; ++k) {
            sum += bf16_to_fp32_scalar(w_row[k]) * x[k];
        }
        y[r] = sum;
    }
#else
    for (int32_t r = row_begin; r < row_end; ++r) {
        const uint16_t* w_row = W_bf16 + static_cast<size_t>(r) * K;
        float sum = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            sum += bf16_to_fp32_scalar(w_row[k]) * x[k];
        }
        y[r] = sum;
    }
#endif
}

void avx512_latent_expert_int4_g128(
    const uint32_t* W_gate, const uint16_t* S_gate_fp16,
    const uint32_t* W_up,   const uint16_t* S_up_fp16,
    const uint32_t* W_down, const uint16_t* S_down_fp16,
    const float* x_latent,
    float* y_accum,
    int32_t dim,
    int32_t inter_dim,
    float router_weight,
    float swiglu_limit,
    int32_t row_begin,
    int32_t row_end) {
    // Full single-expert SwiGLU pass (dim=1536, inter_dim=1536)
    alignas(64) float gate_buf[2048];
    alignas(64) float up_buf[2048];
    alignas(64) float act_buf[2048];
    alignas(64) float out_buf[2048];

    avx512_gemv_int4_g128_rows(W_gate, S_gate_fp16, x_latent, gate_buf, dim, 0, inter_dim);
    avx512_gemv_int4_g128_rows(W_up, S_up_fp16, x_latent, up_buf, dim, 0, inter_dim);

    for (int32_t i = 0; i < inter_dim; ++i) {
        act_buf[i] = silu_clamped(gate_buf[i], up_buf[i], swiglu_limit);
    }

    avx512_gemv_int4_g128_rows(W_down, S_down_fp16, act_buf, out_buf, inter_dim, row_begin, row_end);

    for (int32_t r = row_begin; r < row_end; ++r) {
        y_accum[r] += router_weight * out_buf[r];
    }
}

void avx512_latent_expert_bf16(
    const uint16_t* W_gate_bf16,
    const uint16_t* W_up_bf16,
    const uint16_t* W_down_bf16,
    const float* x_latent,
    float* y_accum,
    int32_t dim,
    int32_t inter_dim,
    float router_weight,
    float swiglu_limit) {
    alignas(64) float gate_buf[2048];
    alignas(64) float up_buf[2048];
    alignas(64) float act_buf[2048];
    alignas(64) float out_buf[2048];

    avx512_gemv_bf16_rows(W_gate_bf16, x_latent, gate_buf, dim, 0, inter_dim);
    avx512_gemv_bf16_rows(W_up_bf16, x_latent, up_buf, dim, 0, inter_dim);

    for (int32_t i = 0; i < inter_dim; ++i) {
        act_buf[i] = silu_clamped(gate_buf[i], up_buf[i], swiglu_limit);
    }

    avx512_gemv_bf16_rows(W_down_bf16, act_buf, out_buf, inter_dim, 0, dim);

    for (int32_t r = 0; r < dim; ++r) {
        y_accum[r] += router_weight * out_buf[r];
    }
}

} // namespace cpu_ops
} // namespace huateng
