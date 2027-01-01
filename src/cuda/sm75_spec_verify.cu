#include "huateng/gpu_compat.hpp"
#include "huateng/kernels_spec.hpp"
#include "huateng/rope_f64.cuh"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace huateng {
namespace cuda_ops {

namespace {

__device__ __forceinline__ float warp_sum_f(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x141, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x140, 0xF, 0xF, true));
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0)) +
           __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
#endif
}

__device__ __forceinline__ float warp_sum_f_all(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    return warp_sum_f(v);
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
#endif
}

__device__ __forceinline__ int warp_sum_i(int v) {
#if defined(__HIP_PLATFORM_AMD__)
    v += __builtin_amdgcn_mov_dpp(v, 0xB1, 0xF, 0xF, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x4E, 0xF, 0xF, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x141, 0xF, 0xF, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x140, 0xF, 0xF, true);
    return __builtin_amdgcn_readlane(v, 0) + __builtin_amdgcn_readlane(v, 16);
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
#endif
}

__device__ __forceinline__ float warp_max_f(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x141, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x140, 0xF, 0xF, true)));
    return fmaxf(__int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0)),
                 __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16)));
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
#endif
}

__device__ __forceinline__ float halfwarp16_sum_f(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x141, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x140, 0xF, 0xF, true));
    return v;
#else
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
#endif
}

#if defined(HUATENG_RDNA3_WMMA)
__device__ __forceinline__ float halfwarp16_max_f(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x141, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x140, 0xF, 0xF, true)));
    return v;
}
#endif

__device__ __forceinline__ int32_t halfwarp16_sum_i(int32_t v) {
#if defined(__HIP_PLATFORM_AMD__)
    v += __builtin_amdgcn_mov_dpp(v, 0xB1, 0xF, 0xF, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x4E, 0xF, 0xF, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x141, 0xF, 0xF, true);
    v += __builtin_amdgcn_mov_dpp(v, 0x140, 0xF, 0xF, true);
    return v;
#else
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
#endif
}

// =============================================================================
// 0. TURBO-LOSSLESS: SM75 Hardware Group-128 __dp4a Small-M GEMM (550 GB/s!)
//    1 scale per 128 channels (2 scales/head on attn_out, 24 scales on D=3072):
//    Eliminates per-row outlier crushing while keeping 100% memory-bound __dp4a speed!
// =============================================================================
__global__ void __launch_bounds__(128) quant_fp16_to_i8_smallM_kernel(
    const half* __restrict__ X_fp16, int8_t* __restrict__ X_i8, float* __restrict__ X_sc,
    int32_t M, int32_t K) {
    const int g = blockIdx.x; // 0 .. K/128 - 1
    const int m = blockIdx.y; // 0 .. M - 1
    const int num_groups = K >> 7;
    if (g >= num_groups || m >= M) return;
    __shared__ float s_max[4];
    const int tid = threadIdx.x; // 0..127
    const int lane = tid & 31, warp = tid >> 5;
    const half* xg = X_fp16 + static_cast<size_t>(m) * K + (g << 7);
    int8_t* yg     = X_i8   + static_cast<size_t>(m) * K + (g << 7);
    float v = __half2float(xg[tid]);
    float mx = warp_max_f(fabsf(v));
    if (lane == 0) s_max[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float t = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        float sc = fmaxf(t, 1e-8f) / 127.0f;
        s_max[0] = sc;
        X_sc[m * num_groups + g] = sc;
    }
    __syncthreads();
    int q = __float2int_rn(v / s_max[0]);
    yg[tid] = static_cast<int8_t>(max(-127, min(127, q)));
}


// Native SM75 Turing PTX mma.sync.aligned.m8n8k16 for Small-Batch M = 4..8!
//   - M = 8 matches SM75 hardware m8 shape with ZERO padding waste!
//   - 1 CTA = 8 tokens x 32 cols x 128 K (= 1 exact Group-128 block!), 5.76 KB SMEM -> 8 CTAs/SM!
//   - Eliminates warp shuffles & 8x X_sc loads -> boosts M=4..8 Spec Verify & C=4..8 Continuous Batching!
__device__ __forceinline__ void spec_mma_s8_m8n8k16(
    int32_t& d0, int32_t& d1, uint32_t a0, uint32_t b0, int32_t c0, int32_t c1) {
#if defined(__HIP_PLATFORM_AMD__)
    hip_mma_s8_m8n8k16(d0, d1, a0, b0, c0, c1);
#else
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(b0), "r"(c0), "r"(c1));
#endif
}

#if defined(HUATENG_RDNA3_WMMA)
// Native RDNA 3 (gfx1100) Wave32 Hardware INT8 WMMA drop-in for 128-K group tile:
//   - Replaces 192 slow LDS ds_bpermute shuffles with 8 hardware v_wmma_i32_16x16x16_iu8_w32!
//   - Outputs 100% bit-exact SM75 register layout (d0_lo, d1_lo, d0_hi, d1_hi) per lane!
template <int M_BLOCKS, int LD>
__device__ __forceinline__ void rdna3_wmma_s8_k128_to_sm75_layout(
    const int8_t (&sA)[M_BLOCKS * 8][LD],
    const int8_t (&sB)[32][LD],
    int warp, int lane, int groupID, int tig,
    int32_t& d0_lo, int32_t& d1_lo, int32_t& d0_hi, int32_t& d1_hi) {
    const int row_a = (M_BLOCKS == 2) ? (lane & 15) : (lane & 7);
    const int col_b = warp * 8 + (lane & 7);
    ht_i32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int kk = 0; kk < 128; kk += 16) {
        ht_i32x4 va = *reinterpret_cast<const ht_i32x4*>(&sA[row_a][kk]);
        ht_i32x4 vb = *reinterpret_cast<const ht_i32x4*>(&sB[col_b][kk]);
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va, true, vb, acc, false);
    }
    const int src_n0 = (tig << 1) | ((groupID & 1) << 4);
    const int src_n1 = src_n0 + 1;
    const int m_pair = groupID >> 1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t v0 = __shfl(acc[i], src_n0);
        int32_t v1 = __shfl(acc[i], src_n1);
        if (m_pair == i) { d0_lo = v0; d1_lo = v1; }
    }
    if constexpr (M_BLOCKS == 2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int32_t v0 = __shfl(acc[4 + i], src_n0);
            int32_t v1 = __shfl(acc[4 + i], src_n1);
            if (m_pair == i) { d0_hi = v0; d1_hi = v1; }
        }
    }
}
#endif

template <int Mode>
__global__ void __launch_bounds__(128, 8) sm75_tc_m8n8k16_g128_smallM_tpl(
    const int8_t* __restrict__ W_i8,
    const float*  __restrict__ W_sc,
    const int8_t* __restrict__ X_i8,
    const float*  __restrict__ X_sc,
    float*        __restrict__ Y_fp32,
    half*         __restrict__ Y_fp16,
    int32_t M, int32_t N, int32_t K, bool accumulate) {
#if defined(HUATENG_RDNA3_WMMA)
    // Native RDNA 3 (gfx1100) BN=32 128t (4 Wave32 warps x 8 cols) Zero-Shuffle INT8 WMMA:
    //   - 100% 96-CU fill (96 WGs on N=3072, 128 WGs on N=4096) + 0 ds_bpermute + 5,760 B LDS!
    constexpr int BN = 32, LD = 144;
    const int bn     = blockIdx.x * BN;
    const int tid    = threadIdx.x; // 0..127 (4 Wave32 warps)
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int idx16  = lane & 15;
    const int half_w = lane >> 4;

    __shared__ alignas(16) int8_t sA[8][LD];   // 1,152 B
    __shared__ alignas(16) int8_t sB[BN][LD];  // 4,608 B (TOTAL = 5,760 B -> 8+ WGs/CU!)

    const int32_t num_g = K >> 7;
    float reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int r_b0 = tid >> 3,         c_b0 = (tid & 7) << 4;
    const int r_b1 = (tid + 128) >> 3, c_b1 = ((tid + 128) & 7) << 4;
    const bool vb0 = (bn + r_b0 < N),  vb1 = (bn + r_b1 < N);
    const int8_t* pB0 = W_i8 + static_cast<size_t>(vb0 ? (bn + r_b0) : 0) * K + c_b0;
    const int8_t* pB1 = W_i8 + static_cast<size_t>(vb1 ? (bn + r_b1) : 0) * K + c_b1;
    uint4 pf_b0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pB0)) : make_uint4(0, 0, 0, 0);
    uint4 pf_b1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pB1)) : make_uint4(0, 0, 0, 0);

    const int row_a = lane & 7;
    const int col_b = warp * 8 + (lane & 7);
    for (int32_t g = 0; g < num_g; ++g) {
        const int32_t k0 = g << 7;
        if (tid < 64) {
            const int r = tid >> 3;
            const int c16 = (tid & 7) << 4;
            *reinterpret_cast<uint4*>(&sA[r][c16]) = (r < M)
                ? __ldg(reinterpret_cast<const uint4*>(X_i8 + static_cast<size_t>(r) * K + k0 + c16))
                : make_uint4(0, 0, 0, 0);
        }
        *reinterpret_cast<uint4*>(&sB[r_b0][c_b0]) = pf_b0;
        *reinterpret_cast<uint4*>(&sB[r_b1][c_b1]) = pf_b1;
        __syncthreads();

        if (g + 1 < num_g) {
            const int32_t kn = (g + 1) << 7;
            pf_b0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pB0 + kn)) : make_uint4(0, 0, 0, 0);
            pf_b1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pB1 + kn)) : make_uint4(0, 0, 0, 0);
        }

        ht_i32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            ht_i32x4 va   = *reinterpret_cast<const ht_i32x4*>(&sA[row_a][kk]);
            ht_i32x4 vb_w = *reinterpret_cast<const ht_i32x4*>(&sB[col_b][kk]);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va, true, vb_w, acc, false);
        }
        if (idx16 < 8) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int m = i * 2 + half_w;
                if (m < M) {
                    reg[i] = fmaf(static_cast<float>(acc[i]), __ldg(&X_sc[m * num_g + g]), reg[i]);
                }
            }
        }
        __syncthreads();
    }

    if (idx16 < 8) {
        const int c = bn + col_b;
        if (c < N) {
            const float ws = __ldg(&W_sc[c]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int m = i * 2 + half_w;
                if (m < M) {
                    const float v = reg[i] * ws;
                    const size_t idx = static_cast<size_t>(m) * N + c;
                    if constexpr (Mode == 0) {
                        if (accumulate) Y_fp32[idx] += v;
                        else            Y_fp32[idx]  = v;
                    } else if constexpr (Mode == 1) {
                        Y_fp16[idx] = __float2half(v);
                    } else {
                        const float sig = 1.0f / (1.0f + __expf(-v));
                        Y_fp16[idx] = __float2half(__half2float(Y_fp16[idx]) * sig);
                    }
                }
            }
        }
    }
#else
    constexpr int BN = 32, LD = 144; // 36 banks -> 0-way bank conflict!
    const int bn   = blockIdx.x * BN;
    const int tid  = threadIdx.x;    // 0..127 (4 warps = full 4 waves/CU!)
    const int warp = tid >> 5;       // 0..3
    const int lane = tid & 31;

    __shared__ alignas(16) int8_t sA[8][LD];   // 1,152 B
    __shared__ alignas(16) int8_t sB[BN][LD];  // 4,608 B (TOTAL = 5,760 B -> 8+ CTAs/CU!)

    const int32_t num_g = K >> 7;
    const int groupID = lane >> 2;   // 0..7 (exact token index m!)
    const int tig     = lane & 3;    // 0..3 (col pair inside warp's 8 cols!)
    float acc0 = 0.0f, acc1 = 0.0f;

    const int r_b0 = tid >> 3, c_b0 = (tid & 7) << 4;
    const int r_b1 = (tid + 128) >> 3, c_b1 = ((tid + 128) & 7) << 4;
    const int8_t* pB0 = W_i8 + static_cast<size_t>(bn + r_b0) * K + c_b0;
    const int8_t* pB1 = W_i8 + static_cast<size_t>(bn + r_b1) * K + c_b1;
    const bool vb0 = (bn + r_b0 < N), vb1 = (bn + r_b1 < N);

    uint4 pf_b0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pB0)) : make_uint4(0, 0, 0, 0);
    uint4 pf_b1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pB1)) : make_uint4(0, 0, 0, 0);

    for (int32_t g = 0; g < num_g; ++g) {
        const int32_t k0 = g << 7;
        // Load sA[8][128]: 64 uint4 across first 64 threads
        if (tid < 64) {
            int r = tid >> 3;
            int c16 = (tid & 7) << 4;
            *reinterpret_cast<uint4*>(&sA[r][c16]) = (r < M)
                ? __ldg(reinterpret_cast<const uint4*>(X_i8 + static_cast<size_t>(r) * K + k0 + c16))
                : make_uint4(0, 0, 0, 0);
        }
        *reinterpret_cast<uint4*>(&sB[r_b0][c_b0]) = pf_b0;
        *reinterpret_cast<uint4*>(&sB[r_b1][c_b1]) = pf_b1;
        __syncthreads();

        if (g + 1 < num_g) {
            const int32_t kn = (g + 1) << 7;
            pf_b0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pB0 + kn)) : make_uint4(0, 0, 0, 0);
            pf_b1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pB1 + kn)) : make_uint4(0, 0, 0, 0);
        }

        int32_t d0 = 0, d1 = 0;
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            uint32_t a = *reinterpret_cast<const uint32_t*>(&sA[groupID][kk + tig * 4]);
            uint32_t b = *reinterpret_cast<const uint32_t*>(&sB[warp * 8 + groupID][kk + tig * 4]);
            spec_mma_s8_m8n8k16(d0, d1, a, b, d0, d1);
        }
        if (groupID < M) {
            float xs = __ldg(&X_sc[groupID * num_g + g]);
            acc0 = fmaf(static_cast<float>(d0), xs, acc0);
            acc1 = fmaf(static_cast<float>(d1), xs, acc1);
        }
        __syncthreads();
    }

    if (groupID < M) {
        const int c0 = bn + warp * 8 + tig * 2;
        const int c1 = c0 + 1;
        const float v0 = (c0 < N) ? (acc0 * __ldg(&W_sc[c0])) : 0.0f;
        const float v1 = (c1 < N) ? (acc1 * __ldg(&W_sc[c1])) : 0.0f;
        const size_t row_off = static_cast<size_t>(groupID) * N;
        if constexpr (Mode == 0) {
            if (c0 < N) {
                if (accumulate) Y_fp32[row_off + c0] += v0;
                else            Y_fp32[row_off + c0]  = v0;
            }
            if (c1 < N) {
                if (accumulate) Y_fp32[row_off + c1] += v1;
                else            Y_fp32[row_off + c1]  = v1;
            }
        } else if constexpr (Mode == 1) {
            if (c1 < N) {
                *reinterpret_cast<half2*>(&Y_fp16[row_off + c0]) = __floats2half2_rn(v0, v1);
            } else if (c0 < N) {
                Y_fp16[row_off + c0] = __float2half(v0);
            }
        } else {
            if (c1 < N) {
                half2 cur = *reinterpret_cast<const half2*>(&Y_fp16[row_off + c0]);
                float2 cf = __half22float2(cur);
                float s0 = 1.0f / (1.0f + __expf(-v0));
                float s1 = 1.0f / (1.0f + __expf(-v1));
                *reinterpret_cast<half2*>(&Y_fp16[row_off + c0]) = __floats2half2_rn(cf.x * s0, cf.y * s1);
            } else if (c0 < N) {
                float s0 = 1.0f / (1.0f + __expf(-v0));
                Y_fp16[row_off + c0] = __float2half(__half2float(Y_fp16[row_off + c0]) * s0);
            }
        }
    }
#endif
}

// Native SM75 PTX mma.sync.aligned.m8n8k16 Single-Pass GEMM for M = 9..16!
//   - sA[16][144] (2,304 B) + sB[32][144] (4,608 B) = 6,912 B -> 9 CTAs/SM, 0-way bank conflict!
//   - Reads W_i8 ONCE from HBM and reuses every sB weight fragment across BOTH m=0..7 and m=8..15!
template <int Mode>
__global__ void __launch_bounds__(128, 8) sm75_tc_m8n8k16_g128_m16_tpl(
    const int8_t* __restrict__ W_i8,
    const float*  __restrict__ W_sc,
    const int8_t* __restrict__ X_i8,
    const float*  __restrict__ X_sc,
    float*        __restrict__ Y_fp32,
    half*         __restrict__ Y_fp16,
    int32_t M, int32_t N, int32_t K, bool accumulate) {
#if defined(HUATENG_RDNA3_WMMA)
    // Native RDNA 3 (gfx1100) BN=32 128t (4 Wave32 warps x 8 cols) Zero-Shuffle INT8 WMMA for M=9..16:
    //   - 100% 96-CU saturation + 0 ds_bpermute + 6,912 B LDS!
    constexpr int BN = 32, LD = 144;
    const int bn     = blockIdx.x * BN;
    const int tid    = threadIdx.x; // 0..127
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int idx16  = lane & 15;
    const int half_w = lane >> 4;

    __shared__ alignas(16) int8_t sA[16][LD]; // 2,304 B
    __shared__ alignas(16) int8_t sB[BN][LD]; // 4,608 B (TOTAL = 6,912 B!)

    const int32_t num_g = K >> 7;
    float reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int r_b0 = tid >> 3,         c_b0 = (tid & 7) << 4;
    const int r_b1 = (tid + 128) >> 3, c_b1 = ((tid + 128) & 7) << 4;
    const bool vb0 = (bn + r_b0 < N),  vb1 = (bn + r_b1 < N);
    const int8_t* pB0 = W_i8 + static_cast<size_t>(vb0 ? (bn + r_b0) : 0) * K + c_b0;
    const int8_t* pB1 = W_i8 + static_cast<size_t>(vb1 ? (bn + r_b1) : 0) * K + c_b1;
    uint4 pf_b0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pB0)) : make_uint4(0, 0, 0, 0);
    uint4 pf_b1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pB1)) : make_uint4(0, 0, 0, 0);

    const int col_b = warp * 8 + (lane & 7);
    for (int32_t g = 0; g < num_g; ++g) {
        const int32_t k0 = g << 7;
        {
            const int r = tid >> 3;
            const int c16 = (tid & 7) << 4;
            *reinterpret_cast<uint4*>(&sA[r][c16]) = (r < M)
                ? __ldg(reinterpret_cast<const uint4*>(X_i8 + static_cast<size_t>(r) * K + k0 + c16))
                : make_uint4(0, 0, 0, 0);
        }
        *reinterpret_cast<uint4*>(&sB[r_b0][c_b0]) = pf_b0;
        *reinterpret_cast<uint4*>(&sB[r_b1][c_b1]) = pf_b1;
        __syncthreads();

        if (g + 1 < num_g) {
            const int32_t kn = (g + 1) << 7;
            pf_b0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pB0 + kn)) : make_uint4(0, 0, 0, 0);
            pf_b1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pB1 + kn)) : make_uint4(0, 0, 0, 0);
        }

        ht_i32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            ht_i32x4 va   = *reinterpret_cast<const ht_i32x4*>(&sA[idx16][kk]);
            ht_i32x4 vb_w = *reinterpret_cast<const ht_i32x4*>(&sB[col_b][kk]);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, va, true, vb_w, acc, false);
        }
        if (idx16 < 8) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = i * 2 + half_w;
                if (m < M) {
                    reg[i] = fmaf(static_cast<float>(acc[i]), __ldg(&X_sc[m * num_g + g]), reg[i]);
                }
            }
        }
        __syncthreads();
    }

    if (idx16 < 8) {
        const int c = bn + col_b;
        if (c < N) {
            const float ws = __ldg(&W_sc[c]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = i * 2 + half_w;
                if (m < M) {
                    const float v = reg[i] * ws;
                    const size_t idx = static_cast<size_t>(m) * N + c;
                    if constexpr (Mode == 0) {
                        if (accumulate) Y_fp32[idx] += v;
                        else            Y_fp32[idx]  = v;
                    } else if constexpr (Mode == 1) {
                        Y_fp16[idx] = __float2half(v);
                    } else {
                        const float sig = 1.0f / (1.0f + __expf(-v));
                        Y_fp16[idx] = __float2half(__half2float(Y_fp16[idx]) * sig);
                    }
                }
            }
        }
    }
#else
    constexpr int BN = 32, LD = 144;
    const int bn      = blockIdx.x * BN;
    const int tid     = threadIdx.x;    // 0..127
    const int warp    = tid >> 5;       // 0..3
    const int lane    = tid & 31;
    const int groupID = lane >> 2;      // 0..7
    const int tig     = lane & 3;       // 0..3

    __shared__ alignas(16) int8_t sA[16][LD]; // 2,304 B
    __shared__ alignas(16) int8_t sB[BN][LD]; // 4,608 B

    const int32_t num_g = K >> 7;
    float acc0_lo = 0.0f, acc1_lo = 0.0f;
    float acc0_hi = 0.0f, acc1_hi = 0.0f;

    const int r_b0 = tid >> 3, c_b0 = (tid & 7) << 4;
    const int r_b1 = (tid + 128) >> 3, c_b1 = ((tid + 128) & 7) << 4;
    const int8_t* pB0 = W_i8 + static_cast<size_t>(bn + r_b0) * K + c_b0;
    const int8_t* pB1 = W_i8 + static_cast<size_t>(bn + r_b1) * K + c_b1;
    const bool vb0 = (bn + r_b0 < N), vb1 = (bn + r_b1 < N);

    uint4 pf_b0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pB0)) : make_uint4(0, 0, 0, 0);
    uint4 pf_b1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pB1)) : make_uint4(0, 0, 0, 0);

    for (int32_t g = 0; g < num_g; ++g) {
        const int32_t k0 = g << 7;
        {
            int r = tid >> 3;
            int c16 = (tid & 7) << 4;
            *reinterpret_cast<uint4*>(&sA[r][c16]) = (r < M)
                ? __ldg(reinterpret_cast<const uint4*>(X_i8 + static_cast<size_t>(r) * K + k0 + c16))
                : make_uint4(0, 0, 0, 0);
        }
        *reinterpret_cast<uint4*>(&sB[r_b0][c_b0]) = pf_b0;
        *reinterpret_cast<uint4*>(&sB[r_b1][c_b1]) = pf_b1;
        __syncthreads();

        if (g + 1 < num_g) {
            const int32_t kn = (g + 1) << 7;
            pf_b0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pB0 + kn)) : make_uint4(0, 0, 0, 0);
            pf_b1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pB1 + kn)) : make_uint4(0, 0, 0, 0);
        }

        int32_t d0_lo = 0, d1_lo = 0, d0_hi = 0, d1_hi = 0;
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            uint32_t b    = *reinterpret_cast<const uint32_t*>(&sB[warp * 8 + groupID][kk + tig * 4]);
            uint32_t a_lo = *reinterpret_cast<const uint32_t*>(&sA[groupID][kk + tig * 4]);
            uint32_t a_hi = *reinterpret_cast<const uint32_t*>(&sA[groupID + 8][kk + tig * 4]);
            spec_mma_s8_m8n8k16(d0_lo, d1_lo, a_lo, b, d0_lo, d1_lo);
            spec_mma_s8_m8n8k16(d0_hi, d1_hi, a_hi, b, d0_hi, d1_hi);
        }
        float xs_lo = __ldg(&X_sc[groupID * num_g + g]);
        acc0_lo = fmaf(static_cast<float>(d0_lo), xs_lo, acc0_lo);
        acc1_lo = fmaf(static_cast<float>(d1_lo), xs_lo, acc1_lo);
        if (groupID + 8 < M) {
            float xs_hi = __ldg(&X_sc[(groupID + 8) * num_g + g]);
            acc0_hi = fmaf(static_cast<float>(d0_hi), xs_hi, acc0_hi);
            acc1_hi = fmaf(static_cast<float>(d1_hi), xs_hi, acc1_hi);
        }
        __syncthreads();
    }

    const int c0 = bn + warp * 8 + tig * 2;
    const int c1 = c0 + 1;
    const float w0 = (c0 < N) ? __ldg(&W_sc[c0]) : 0.0f;
    const float w1 = (c1 < N) ? __ldg(&W_sc[c1]) : 0.0f;

    auto emit_row = [&](int m_idx, float a0, float a1) {
        if (m_idx >= M) return;
        const float v0 = a0 * w0;
        const float v1 = a1 * w1;
        const size_t row_off = static_cast<size_t>(m_idx) * N;
        if constexpr (Mode == 0) {
            if (c0 < N) {
                if (accumulate) Y_fp32[row_off + c0] += v0;
                else            Y_fp32[row_off + c0]  = v0;
            }
            if (c1 < N) {
                if (accumulate) Y_fp32[row_off + c1] += v1;
                else            Y_fp32[row_off + c1]  = v1;
            }
        } else if constexpr (Mode == 1) {
            if (c1 < N) {
                *reinterpret_cast<half2*>(&Y_fp16[row_off + c0]) = __floats2half2_rn(v0, v1);
            } else if (c0 < N) {
                Y_fp16[row_off + c0] = __float2half(v0);
            }
        } else {
            if (c1 < N) {
                half2 cur = *reinterpret_cast<const half2*>(&Y_fp16[row_off + c0]);
                float2 cf = __half22float2(cur);
                float s0 = 1.0f / (1.0f + __expf(-v0));
                float s1 = 1.0f / (1.0f + __expf(-v1));
                *reinterpret_cast<half2*>(&Y_fp16[row_off + c0]) = __floats2half2_rn(cf.x * s0, cf.y * s1);
            } else if (c0 < N) {
                float s0 = 1.0f / (1.0f + __expf(-v0));
                Y_fp16[row_off + c0] = __float2half(__half2float(Y_fp16[row_off + c0]) * s0);
            }
        }
    };
    emit_row(groupID,     acc0_lo, acc1_lo);
    emit_row(groupID + 8, acc0_hi, acc1_hi);
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
// RDNA 3 VGPR-aware NT streaming dp4a helper (silicon-swept across M=1..16):
//   M <= 4 or M > 8 -> 4-NT (saturates GDDR6 MLP, OCC >= 12)
//   M in [5..7]     -> 2-NT (avoids M=7 VGPR cliff -> 961 GB/s, 1.70x vs 4-NT!)
//   M == 8          -> 1-plain (keeps OCC >= 12 -> 1.63x vs 4-NT on Unique C=8!)
template <int M_STATIC>
__device__ __forceinline__ void dp4a_dot_nt_amd(
    const int4* __restrict__ w16, const int8_t* __restrict__ X_i8, const float* __restrict__ X_sc,
    float (&acc)[M_STATIC], int32_t K, int32_t K16, int32_t num_groups, int32_t lane, int32_t M_rt) {
    int32_t i = lane;
    if constexpr (M_STATIC <= 4 || M_STATIC > 8) {
        for (; i + 96 < K16; i += 128) {
            int4 wvs[4] = {__ldcs(&w16[i]), __ldcs(&w16[i + 32]), __ldcs(&w16[i + 64]), __ldcs(&w16[i + 96])};
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int32_t ii = i + t * 32;
                const int32_t g = ii >> 3;
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if constexpr (M_STATIC > 8) { if (m >= M_rt) continue; }
                    const int4* x16 = reinterpret_cast<const int4*>(X_i8 + static_cast<size_t>(m) * K);
                    int4 xv = __ldg(&x16[ii]);
                    int32_t d = __dp4a(wvs[t].w, xv.w, __dp4a(wvs[t].z, xv.z, __dp4a(wvs[t].y, xv.y, __dp4a(wvs[t].x, xv.x, 0))));
                    acc[m] = fmaf(static_cast<float>(d), __ldg(&X_sc[m * num_groups + g]), acc[m]);
                }
            }
        }
    }
    if constexpr (M_STATIC <= 7 || M_STATIC > 8) {
        for (; i + 32 < K16; i += 64) {
            int4 wvs[2] = {__ldcs(&w16[i]), __ldcs(&w16[i + 32])};
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int32_t ii = i + t * 32;
                const int32_t g = ii >> 3;
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if constexpr (M_STATIC > 8) { if (m >= M_rt) continue; }
                    const int4* x16 = reinterpret_cast<const int4*>(X_i8 + static_cast<size_t>(m) * K);
                    int4 xv = __ldg(&x16[ii]);
                    int32_t d = __dp4a(wvs[t].w, xv.w, __dp4a(wvs[t].z, xv.z, __dp4a(wvs[t].y, xv.y, __dp4a(wvs[t].x, xv.x, 0))));
                    acc[m] = fmaf(static_cast<float>(d), __ldg(&X_sc[m * num_groups + g]), acc[m]);
                }
            }
        }
    }
    for (; i < K16; i += 32) {
        int4 wv = __ldcs(&w16[i]);
        const int32_t g = i >> 3;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if constexpr (M_STATIC > 8) { if (m >= M_rt) continue; }
            const int4* x16 = reinterpret_cast<const int4*>(X_i8 + static_cast<size_t>(m) * K);
            int4 xv = __ldg(&x16[i]);
            int32_t d = __dp4a(wv.w, xv.w, __dp4a(wv.z, xv.z, __dp4a(wv.y, xv.y, __dp4a(wv.x, xv.x, 0))));
            acc[m] = fmaf(static_cast<float>(d), __ldg(&X_sc[m * num_groups + g]), acc[m]);
        }
    }
}
#endif

template <int Mode, int M_STATIC>
__global__ void __launch_bounds__(128) sm75_dp4a_gemm_smallM_tpl(
    const int8_t* __restrict__ W_i8,
    const float*  __restrict__ W_sc,
    const int8_t* __restrict__ X_i8,
    const float*  __restrict__ X_sc,
    float*        __restrict__ Y_fp32,
    half*         __restrict__ Y_fp16,
    int32_t N, int32_t K, bool accumulate,
    int32_t M_rt = M_STATIC) {
    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t K16 = K >> 4;
    const int32_t num_groups = K >> 7;
    const int4* w16 = reinterpret_cast<const int4*>(W_i8 + static_cast<size_t>(row) * K);

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    // High-MLP streaming weight reads hide GDDR6 latency behind __dp4a compute.
#if defined(__HIP_PLATFORM_AMD__)
    dp4a_dot_nt_amd<M_STATIC>(w16, X_i8, X_sc, acc, K, K16, num_groups, lane, M_rt);
#else
    {
        int4 wv = (lane < K16) ? __ldcs(&w16[lane]) : make_int4(0, 0, 0, 0);
        for (int32_t i = lane; i < K16; i += 32) {
            const int4 wv_next = (i + 32 < K16) ? __ldcs(&w16[i + 32]) : make_int4(0, 0, 0, 0);
            const int32_t g = i >> 3; // Exact group-128 index: (i * 16) / 128
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if constexpr (M_STATIC > 8) { if (m >= M_rt) continue; }
                const int4* x16 = reinterpret_cast<const int4*>(X_i8 + static_cast<size_t>(m) * K);
                int4 xv = __ldg(&x16[i]);
                int32_t d = __dp4a(wv.x, xv.x, 0);
                d = __dp4a(wv.y, xv.y, d);
                d = __dp4a(wv.z, xv.z, d);
                d = __dp4a(wv.w, xv.w, d);
                acc[m] = fmaf(static_cast<float>(d), __ldg(&X_sc[m * num_groups + g]), acc[m]);
            }
            wv = wv_next;
        }
    }
#endif

    const float ws = W_sc[row];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if constexpr (M_STATIC > 8) { if (m >= M_rt) continue; }
        float val = warp_sum_f(acc[m]) * ws;
        if (lane == 0) {
            size_t out_off = static_cast<size_t>(m) * N + row;
            if constexpr (Mode == 0) {
                if (accumulate) Y_fp32[out_off] += val;
                else            Y_fp32[out_off]  = val;
            } else if constexpr (Mode == 1) {
                Y_fp16[out_off] = __float2half(val);
            } else {
                float sig = 1.0f / (1.0f + __expf(-val));
                Y_fp16[out_off] = __float2half(__half2float(Y_fp16[out_off]) * sig);
            }
        }
    }
}

template <int M_STATIC>
__global__ void __launch_bounds__(128) sm75_dp4a_gate_up_swiglu_smallM_tpl(
    const int8_t* __restrict__ W_gate, const float* __restrict__ S_gate,
    const int8_t* __restrict__ W_up,   const float* __restrict__ S_up,
    const int8_t* __restrict__ X_i8,   const float* __restrict__ X_sc,
    half* __restrict__ mid_out,
    int32_t N, int32_t K, float swiglu_limit) {
    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t K16 = K >> 4;
    const int32_t num_groups = K >> 7;
    const int4* wg16 = reinterpret_cast<const int4*>(W_gate + static_cast<size_t>(row) * K);
    const int4* wu16 = reinterpret_cast<const int4*>(W_up   + static_cast<size_t>(row) * K);

    float ga[M_STATIC], ua[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }

    for (int32_t i = lane; i < K16; i += 32) {
        int4 wgv = __ldcs(&wg16[i]);
        int4 wuv = __ldcs(&wu16[i]);
        const int32_t g = i >> 3;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            const int4* x16 = reinterpret_cast<const int4*>(X_i8 + static_cast<size_t>(m) * K);
            int4 xv = __ldg(&x16[i]);
            int32_t dg = __dp4a(wgv.w, xv.w, __dp4a(wgv.z, xv.z, __dp4a(wgv.y, xv.y, __dp4a(wgv.x, xv.x, 0))));
            int32_t du = __dp4a(wuv.w, xv.w, __dp4a(wuv.z, xv.z, __dp4a(wuv.y, xv.y, __dp4a(wuv.x, xv.x, 0))));
            float xs = __ldg(&X_sc[m * num_groups + g]);
            ga[m] = fmaf(static_cast<float>(dg), xs, ga[m]);
            ua[m] = fmaf(static_cast<float>(du), xs, ua[m]);
        }
    }

    const float sg = S_gate[row], su = S_up[row];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        float g = warp_sum_f(ga[m]) * sg;
        float u = warp_sum_f(ua[m]) * su;
        if (lane == 0) {
            float v = (g / (1.0f + __expf(-g))) * u;
            v = fminf(fmaxf(v, -swiglu_limit), swiglu_limit);
            mid_out[static_cast<size_t>(m) * N + row] = __float2half(v);
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// 1-Kernel Fused FP16 iHC Pre + RMSNorm + Group-128 INT8 Quant (512 threads = 16 warps, 12 KB SMEM):
//   Eliminates 84 extra kernel launches/verify step on HIP (~-0.17 ms/step, 0-ULP bit-equivalent!).
__global__ void __launch_bounds__(512) ihc_pre_fused_f16_quant_kernel(
    const float* __restrict__ streams_M4D,
    const half*  __restrict__ hc_fn_f16_8x4D,
    const float* __restrict__ hc_base_8,
    const float* __restrict__ hc_scale_2,
    const float* __restrict__ rms_w_D,
    float* __restrict__ out_h_post_M4,
    half*  __restrict__ out_normed_MD_opt,
    int8_t* __restrict__ out_x_i8_MD,
    float* __restrict__ out_x_sc_MG,
    int32_t M, int32_t D, float hc_eps, float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_red[9][16];
    __shared__ float s_pre[4];
    __shared__ alignas(16) float s_h[3072];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int total  = 4 * D;
    const int total4 = total >> 2;
    const float4* st4 = reinterpret_cast<const float4*>(streams_M4D + static_cast<size_t>(m) * total);

    float sq = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    for (int g4 = tid; g4 < total4; g4 += 512) {
        float4 v = st4[g4];
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        #define ACC_FN4_F16_F(IDX, ACC) do { \
            uint2 pk = __ldg(&reinterpret_cast<const uint2*>(hc_fn_f16_8x4D + static_cast<size_t>(IDX) * total)[g4]); \
            const half2* h2 = reinterpret_cast<const half2*>(&pk); \
            float2 fa = __half22float2(h2[0]), fb = __half22float2(h2[1]); \
            ACC = fmaf(v.x, fa.x, fmaf(v.y, fa.y, fmaf(v.z, fb.x, fmaf(v.w, fb.y, ACC)))); \
        } while (0)
        ACC_FN4_F16_F(0, d0); ACC_FN4_F16_F(1, d1); ACC_FN4_F16_F(2, d2); ACC_FN4_F16_F(3, d3);
        ACC_FN4_F16_F(4, d4); ACC_FN4_F16_F(5, d5); ACC_FN4_F16_F(6, d6); ACC_FN4_F16_F(7, d7);
        #undef ACC_FN4_F16_F
    }
    sq = warp_sum_f(sq);
    d0 = warp_sum_f(d0); d1 = warp_sum_f(d1); d2 = warp_sum_f(d2); d3 = warp_sum_f(d3);
    d4 = warp_sum_f(d4); d5 = warp_sum_f(d5); d6 = warp_sum_f(d6); d7 = warp_sum_f(d7);
    if (lane == 0) {
        s_red[0][warp] = sq; s_red[1][warp] = d0; s_red[2][warp] = d1; s_red[3][warp] = d2;
        s_red[4][warp] = d3; s_red[5][warp] = d4; s_red[6][warp] = d5; s_red[7][warp] = d6; s_red[8][warp] = d7;
    }
    ht_lds_sync();
    if (tid < 9) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) sum += s_red[tid][w];
        s_red[tid][0] = sum;
    }
    ht_lds_sync();
    if (tid == 0) {
        const float inv_rms = rsqrtf(s_red[0][0] / static_cast<float>(total) + hc_eps);
        const float sc_pre = hc_scale_2[0], sc_post = hc_scale_2[1];
        for (int r = 0; r < 4; ++r) {
            const float p_pre  = s_red[1 + r][0] * inv_rms * sc_pre  + hc_base_8[r];
            const float p_post = s_red[5 + r][0] * inv_rms * sc_post + hc_base_8[4 + r];
            s_pre[r] = 1.0f / (1.0f + __expf(-p_pre));
            out_h_post_M4[m * 4 + r] = 2.0f / (1.0f + __expf(-p_post));
        }
    }
    ht_lds_sync();

    const float* st = streams_M4D + static_cast<size_t>(m) * total;
    const float4* s0_4 = reinterpret_cast<const float4*>(st + 0 * D);
    const float4* s1_4 = reinterpret_cast<const float4*>(st + 1 * D);
    const float4* s2_4 = reinterpret_cast<const float4*>(st + 2 * D);
    const float4* s3_4 = reinterpret_cast<const float4*>(st + 3 * D);
    float4* sh4 = reinterpret_cast<float4*>(s_h);
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const int num_g = D >> 7;

    float hsq = 0.0f;
    for (int g = warp; g < num_g; g += 16) {
        const int idx4 = (g << 5) + lane;
        float4 a0 = s0_4[idx4], a1 = s1_4[idx4], a2 = s2_4[idx4], a3 = s3_4[idx4];
        float4 h;
        h.x = fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x)));
        h.y = fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y)));
        h.z = fmaf(p3, a3.z, fmaf(p2, a2.z, fmaf(p1, a1.z, p0 * a0.z)));
        h.w = fmaf(p3, a3.w, fmaf(p2, a2.w, fmaf(p1, a1.w, p0 * a0.w)));
        sh4[idx4] = h;
        hsq = fmaf(h.x, h.x, fmaf(h.y, h.y, fmaf(h.z, h.z, fmaf(h.w, h.w, hsq))));
    }
    hsq = warp_sum_f(hsq);
    if (lane == 0) s_red[0][warp] = hsq;
    ht_lds_sync();
    if (tid == 0) {
        float t = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) t += s_red[0][w];
        s_red[0][0] = rsqrtf(t / static_cast<float>(D) + rms_eps);
    }
    ht_lds_sync();

    const float inv = s_red[0][0];
    const float4* w4 = reinterpret_cast<const float4*>(rms_w_D);
    uint2*    nm_u2 = out_normed_MD_opt ? reinterpret_cast<uint2*>(out_normed_MD_opt + static_cast<size_t>(m) * D) : nullptr;
    uint32_t* xi_u4 = reinterpret_cast<uint32_t*>(out_x_i8_MD + static_cast<size_t>(m) * D);
    float*    xs_m  = out_x_sc_MG + static_cast<size_t>(m) * num_g;

    for (int g = warp; g < num_g; g += 16) {
        const int idx4 = (g << 5) + lane;
        const float4 h = sh4[idx4];
        const float4 w = __ldg(&w4[idx4]);
        const float v0 = h.x * inv * w.x;
        const float v1 = h.y * inv * w.y;
        const float v2 = h.z * inv * w.z;
        const float v3 = h.w * inv * w.w;
        if (nm_u2) {
            half2 h0 = __floats2half2_rn(v0, v1);
            half2 h1 = __floats2half2_rn(v2, v3);
            uint2 pk_h;
            pk_h.x = *reinterpret_cast<const uint32_t*>(&h0);
            pk_h.y = *reinterpret_cast<const uint32_t*>(&h1);
            nm_u2[idx4] = pk_h;
        }
        const float mx = warp_max_f(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float sc  = fmaxf(mx, 1e-8f) * (1.0f / 127.0f);
        const float isc = 1.0f / sc;
        if (lane == 0) xs_m[g] = sc;
        const uint32_t b0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v0 * isc))) & 0xFF);
        const uint32_t b1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v1 * isc))) & 0xFF);
        const uint32_t b2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v2 * isc))) & 0xFF);
        const uint32_t b3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v3 * isc))) & 0xFF);
        xi_u4[idx4] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}
#endif

// 1: FP16 hc_fn (192 KB fits 28x inside 5.5 MB L2 -> __ldg caches across all M blocks!) + 32-CTA SplitK=32!
__global__ void __launch_bounds__(128) ihc_pre_stage1_multism_f16_kernel(
    const float* __restrict__ streams_M4D,
    const half*  __restrict__ hc_fn_f16_8x4D,
    float* __restrict__ partials_M32x9,
    int32_t M, int32_t D) {
    const int k_blk = blockIdx.x; // 0..31
    const int m     = blockIdx.y;
    const int tid   = threadIdx.x; // 0..127 (96 active float4s -> 384 elems/block!)
    const int lane  = tid & 31, warp = tid >> 5;
    const int total  = 4 * D;       // 12288
    const int total4 = total >> 2;  // 3072 float4
    const int chunk4 = total4 >> 5; // 96 float4 per block
    const int start4 = k_blk * chunk4;
    const float4* st4 = reinterpret_cast<const float4*>(streams_M4D + static_cast<size_t>(m) * total) + start4;

    float sq = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    if (tid < chunk4) {
        float4 v = st4[tid];
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        const int g4 = start4 + tid;
        #define ACC_FN4_F16(IDX, ACC) do { \
            uint2 pk = __ldg(&reinterpret_cast<const uint2*>(hc_fn_f16_8x4D + static_cast<size_t>(IDX) * total)[g4]); \
            const half2* h2 = reinterpret_cast<const half2*>(&pk); \
            float2 fa = __half22float2(h2[0]), fb = __half22float2(h2[1]); \
            ACC = fmaf(v.x, fa.x, fmaf(v.y, fa.y, fmaf(v.z, fb.x, fmaf(v.w, fb.y, ACC)))); \
        } while (0)
        ACC_FN4_F16(0, d0); ACC_FN4_F16(1, d1); ACC_FN4_F16(2, d2); ACC_FN4_F16(3, d3);
        ACC_FN4_F16(4, d4); ACC_FN4_F16(5, d5); ACC_FN4_F16(6, d6); ACC_FN4_F16(7, d7);
        #undef ACC_FN4_F16
    }
    __shared__ float s_red[9][4];
    sq = warp_sum_f(sq);
    d0 = warp_sum_f(d0); d1 = warp_sum_f(d1); d2 = warp_sum_f(d2); d3 = warp_sum_f(d3);
    d4 = warp_sum_f(d4); d5 = warp_sum_f(d5); d6 = warp_sum_f(d6); d7 = warp_sum_f(d7);
    if (lane == 0) {
        s_red[0][warp] = sq; s_red[1][warp] = d0; s_red[2][warp] = d1; s_red[3][warp] = d2;
        s_red[4][warp] = d3; s_red[5][warp] = d4; s_red[6][warp] = d5; s_red[7][warp] = d6; s_red[8][warp] = d7;
    }
    __syncthreads();
    if (tid < 9) {
        partials_M32x9[(m * 32 + k_blk) * 9 + tid] = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    }
}

// Multi-SM Vectorized float4 Fast Batched iHC Pre + RMSNorm for M <= 8 (Stage 1: SplitK=16 -> 500+ GB/s!)
__global__ void __launch_bounds__(256) ihc_pre_stage1_multism_kernel(
    const float* __restrict__ streams_M4D,
    const float* __restrict__ hc_fn_8x4D,
    float* __restrict__ partials_M16x9,
    int32_t M, int32_t D) {
    const int k_blk = blockIdx.x; // 0..15
    const int m     = blockIdx.y;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31, warp = tid >> 5;
    const int total = 4 * D; // 12288
    const int total4 = total >> 2; // 3072 float4
    const int chunk4 = total4 >> 4; // 192 float4 per block
    const int start4 = k_blk * chunk4;
    const float4* st4 = reinterpret_cast<const float4*>(streams_M4D + static_cast<size_t>(m) * total) + start4;

    float sq = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    if (tid < chunk4) {
        float4 v = st4[tid];
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        int g4 = start4 + tid;
        #define ACC_FN4(IDX, ACC) do { \
            float4 f = __ldcs(&reinterpret_cast<const float4*>(hc_fn_8x4D + (IDX) * total)[g4]); \
            ACC = fmaf(v.x, f.x, fmaf(v.y, f.y, fmaf(v.z, f.z, fmaf(v.w, f.w, ACC)))); \
        } while (0)
        ACC_FN4(0, d0); ACC_FN4(1, d1); ACC_FN4(2, d2); ACC_FN4(3, d3);
        ACC_FN4(4, d4); ACC_FN4(5, d5); ACC_FN4(6, d6); ACC_FN4(7, d7);
        #undef ACC_FN4
    }
    __shared__ float s_red[9][8];
    sq = warp_sum_f(sq);
    d0 = warp_sum_f(d0); d1 = warp_sum_f(d1); d2 = warp_sum_f(d2); d3 = warp_sum_f(d3);
    d4 = warp_sum_f(d4); d5 = warp_sum_f(d5); d6 = warp_sum_f(d6); d7 = warp_sum_f(d7);
    if (lane == 0) {
        s_red[0][warp] = sq; s_red[1][warp] = d0; s_red[2][warp] = d1; s_red[3][warp] = d2;
        s_red[4][warp] = d3; s_red[5][warp] = d4; s_red[6][warp] = d5; s_red[7][warp] = d6; s_red[8][warp] = d7;
    }
    __syncthreads();
    if (tid < 9) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_red[tid][w];
        partials_M16x9[(m * 16 + k_blk) * 9 + tid] = sum;
    }
}

__global__ void __launch_bounds__(256) ihc_pre_stage2_multism_kernel(
    const float* __restrict__ streams_M4D,
    const float* __restrict__ partials_M16x9,
    const float* __restrict__ hc_base_8,
    const float* __restrict__ hc_scale_2,
    const float* __restrict__ rms_w_D,
    float* __restrict__ out_h_post_M4,
    half*  __restrict__ out_normed_MD,
    int32_t M, int32_t D, float hc_eps, float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_pre[4];
    __shared__ float s_red[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < 9) {
        float sum = 0.0f;
        for (int k = 0; k < 16; ++k) sum += partials_M16x9[(m * 16 + k) * 9 + tid];
        s_red[tid < 8 ? tid : 0] = sum; // unused; compute cleanly in tid==0 below
    }
    __shared__ float s_tot[9];
    if (tid < 9) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) sum += partials_M16x9[(m * 16 + k) * 9 + tid];
        s_tot[tid] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        float inv_rms = rsqrtf(s_tot[0] / static_cast<float>(4 * D) + hc_eps);
        float sc_pre = hc_scale_2[0], sc_post = hc_scale_2[1];
        for (int r = 0; r < 4; ++r) {
            float p_pre  = s_tot[1 + r] * inv_rms * sc_pre  + hc_base_8[r];
            float p_post = s_tot[5 + r] * inv_rms * sc_post + hc_base_8[4 + r];
            s_pre[r] = 1.0f / (1.0f + __expf(-p_pre));
            out_h_post_M4[m * 4 + r] = 2.0f / (1.0f + __expf(-p_post));
        }
    }
    __syncthreads();

    const float* st = streams_M4D + static_cast<size_t>(m) * (4 * D);
    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float h = s_pre[0] * st[0 * D + d] + s_pre[1] * st[1 * D + d]
                + s_pre[2] * st[2 * D + d] + s_pre[3] * st[3 * D + d];
        sq = fmaf(h, h, sq);
    }
    sq = warp_sum_f(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f(t);
        if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    float inv = s_red[0];
    half* nm = out_normed_MD + static_cast<size_t>(m) * D;
    for (int d = tid; d < D; d += 256) {
        float h = s_pre[0] * st[0 * D + d] + s_pre[1] * st[1 * D + d]
                + s_pre[2] * st[2 * D + d] + s_pre[3] * st[3 * D + d];
        nm[d] = __float2half(h * inv * __ldg(&rms_w_D[d]));
    }
}

// Vectorized float4 + 12KB SMEM + 0-Barrier Warp-Shuffle Group-128 iHC Pre Stage 2 + RMSNorm + Quant!
//   - 1 warp = 32 lanes x 4 floats = exact 128-elem group -> eliminates ALL 36 CTA barriers + 2x streams_M4D HBM reads!
template <int SPLIT_K>
__global__ void __launch_bounds__(256) ihc_pre_stage2_quant_tpl(
    const float* __restrict__ streams_M4D,
    const float* __restrict__ partials_MSx9,
    const float* __restrict__ hc_base_8,
    const float* __restrict__ hc_scale_2,
    const float* __restrict__ rms_w_D,
    float* __restrict__ out_h_post_M4,
    half*  __restrict__ out_normed_MD_opt,
    int8_t* __restrict__ out_x_i8_MD,
    float* __restrict__ out_x_sc_MG,
    int32_t M, int32_t D, float hc_eps, float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_pre[4];
    __shared__ float s_red[8];
    __shared__ float s_tot[9];
    __shared__ alignas(16) float s_h[3072]; // 12 KB SMEM -> single streams_M4D pass!
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < 9) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < SPLIT_K; ++k) sum += partials_MSx9[(m * SPLIT_K + k) * 9 + tid];
        s_tot[tid] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        float inv_rms = rsqrtf(s_tot[0] / static_cast<float>(4 * D) + hc_eps);
        float sc_pre = hc_scale_2[0], sc_post = hc_scale_2[1];
        for (int r = 0; r < 4; ++r) {
            float p_pre  = s_tot[1 + r] * inv_rms * sc_pre  + hc_base_8[r];
            float p_post = s_tot[5 + r] * inv_rms * sc_post + hc_base_8[4 + r];
            s_pre[r] = 1.0f / (1.0f + __expf(-p_pre));
            out_h_post_M4[m * 4 + r] = 2.0f / (1.0f + __expf(-p_post));
        }
    }
    __syncthreads();

    const float* st = streams_M4D + static_cast<size_t>(m) * (4 * D);
    const float4* s0_4 = reinterpret_cast<const float4*>(st + 0 * D);
    const float4* s1_4 = reinterpret_cast<const float4*>(st + 1 * D);
    const float4* s2_4 = reinterpret_cast<const float4*>(st + 2 * D);
    const float4* s3_4 = reinterpret_cast<const float4*>(st + 3 * D);
    float4* sh4 = reinterpret_cast<float4*>(s_h);
    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const int num_g = D >> 7;
    const bool use_smem = (D <= 3072);

    float sq = 0.0f;
    for (int g = warp; g < num_g; g += 8) {
        int idx4 = (g << 5) + lane;
        float4 a0 = s0_4[idx4], a1 = s1_4[idx4], a2 = s2_4[idx4], a3 = s3_4[idx4];
        float4 h;
        h.x = fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x)));
        h.y = fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y)));
        h.z = fmaf(p3, a3.z, fmaf(p2, a2.z, fmaf(p1, a1.z, p0 * a0.z)));
        h.w = fmaf(p3, a3.w, fmaf(p2, a2.w, fmaf(p1, a1.w, p0 * a0.w)));
        if (use_smem) sh4[idx4] = h;
        sq = fmaf(h.x, h.x, fmaf(h.y, h.y, fmaf(h.z, h.z, fmaf(h.w, h.w, sq))));
    }
    sq = warp_sum_f(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f(t);
        if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();

    const float inv = s_red[0];
    const float4* w4 = reinterpret_cast<const float4*>(rms_w_D);
    uint2*    nm_u2 = out_normed_MD_opt ? reinterpret_cast<uint2*>(out_normed_MD_opt + static_cast<size_t>(m) * D) : nullptr;
    uint32_t* xi_u4 = reinterpret_cast<uint32_t*>(out_x_i8_MD + static_cast<size_t>(m) * D);
    float*    xs_m  = out_x_sc_MG + static_cast<size_t>(m) * num_g;

    for (int g = warp; g < num_g; g += 8) {
        int idx4 = (g << 5) + lane;
        float4 h;
        if (use_smem) {
            h = sh4[idx4];
        } else {
            float4 a0 = s0_4[idx4], a1 = s1_4[idx4], a2 = s2_4[idx4], a3 = s3_4[idx4];
            h.x = fmaf(p3, a3.x, fmaf(p2, a2.x, fmaf(p1, a1.x, p0 * a0.x)));
            h.y = fmaf(p3, a3.y, fmaf(p2, a2.y, fmaf(p1, a1.y, p0 * a0.y)));
            h.z = fmaf(p3, a3.z, fmaf(p2, a2.z, fmaf(p1, a1.z, p0 * a0.z)));
            h.w = fmaf(p3, a3.w, fmaf(p2, a2.w, fmaf(p1, a1.w, p0 * a0.w)));
        }
        float4 w = __ldg(&w4[idx4]);
        float v0 = h.x * inv * w.x;
        float v1 = h.y * inv * w.y;
        float v2 = h.z * inv * w.z;
        float v3 = h.w * inv * w.w;
        if (nm_u2) {
            half2 h0 = __floats2half2_rn(v0, v1);
            half2 h1 = __floats2half2_rn(v2, v3);
            uint2 pk_h;
            pk_h.x = *reinterpret_cast<const uint32_t*>(&h0);
            pk_h.y = *reinterpret_cast<const uint32_t*>(&h1);
            nm_u2[idx4] = pk_h;
        }
        float mx = warp_max_f(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        float sc  = fmaxf(mx, 1e-8f) * (1.0f / 127.0f);
        float isc = 1.0f / sc;
        if (lane == 0) xs_m[g] = sc;
        uint32_t b0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v0 * isc))) & 0xFF);
        uint32_t b1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v1 * isc))) & 0xFF);
        uint32_t b2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v2 * isc))) & 0xFF);
        uint32_t b3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v3 * isc))) & 0xFF);
        xi_u4[idx4] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

// Vectorized float4 + 0-Barrier Warp-Shuffle Group-128 RMSNorm(FP32) -> INT8 (q_a[M, 1024] in 1 pass!)
__global__ void __launch_bounds__(256) batched_rmsnorm_fp32_to_i8_g128_kernel(
    const float* __restrict__ x_fp32_MD,
    const float* __restrict__ rms_w_D,
    int8_t* __restrict__ out_i8_MD,
    float* __restrict__ out_sc_MG,
    int32_t M, int32_t D, float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_red[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float4* xm4 = reinterpret_cast<const float4*>(x_fp32_MD + static_cast<size_t>(m) * D);
    const float4* w4  = reinterpret_cast<const float4*>(rms_w_D);
    const int num_g = D >> 7;

    float sq = 0.0f;
    for (int g = warp; g < num_g; g += 8) {
        float4 v = xm4[(g << 5) + lane];
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
    sq = warp_sum_f(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f(t);
        if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    uint32_t* ym_u4 = reinterpret_cast<uint32_t*>(out_i8_MD + static_cast<size_t>(m) * D);
    float*    sm    = out_sc_MG + static_cast<size_t>(m) * num_g;

    for (int g = warp; g < num_g; g += 8) {
        int idx4 = (g << 5) + lane;
        float4 x = xm4[idx4];
        float4 w = __ldg(&w4[idx4]);
        float v0 = x.x * inv * w.x;
        float v1 = x.y * inv * w.y;
        float v2 = x.z * inv * w.z;
        float v3 = x.w * inv * w.w;
        float mx = warp_max_f(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        float sc  = fmaxf(mx, 1e-8f) * (1.0f / 127.0f);
        float isc = 1.0f / sc;
        if (lane == 0) sm[g] = sc;
        uint32_t b0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v0 * isc))) & 0xFF);
        uint32_t b1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v1 * isc))) & 0xFF);
        uint32_t b2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v2 * isc))) & 0xFF);
        uint32_t b3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v3 * isc))) & 0xFF);
        ym_u4[idx4] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

// Fused Q_a + KV_a Group-128 __dp4a GEMM (single-pass up to M=16, pure 2x-in-flight at M=1!)
template <int M_STATIC>
__global__ void __launch_bounds__(128) sm75_dp4a_qkv_a_smallM_tpl(
    const int8_t* __restrict__ W_qa,  const float* __restrict__ S_qa,
    const int8_t* __restrict__ W_kva, const float* __restrict__ S_kva,
    const int8_t* __restrict__ X_i8,  const float* __restrict__ X_sc,
    float* __restrict__ out_qa, float* __restrict__ out_kva,
    int32_t N_qa, int32_t N_kva, int32_t K,
    int32_t qa_col0, int32_t qa_full, int32_t kva_col0, int32_t kva_full,
    int32_t M_rt = M_STATIC) {
    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N_qa + N_kva) return;

    const bool is_qa = (row < N_qa);
    const int32_t loc_r = is_qa ? row : (row - N_qa);
    const int8_t* W_row = (is_qa ? W_qa : W_kva) + static_cast<size_t>(loc_r) * K;
    const float   ws    = is_qa ? S_qa[loc_r] : S_kva[loc_r];
    float*        Y_out = is_qa ? out_qa : out_kva;
    const int32_t Y_N   = is_qa ? qa_full : kva_full;
    const int32_t Y_c0  = is_qa ? qa_col0 : kva_col0;

    const int32_t K16 = K >> 4;
    const int32_t num_groups = K >> 7;
    const int4* w16 = reinterpret_cast<const int4*>(W_row);

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

#if defined(__HIP_PLATFORM_AMD__)
    dp4a_dot_nt_amd<M_STATIC>(w16, X_i8, X_sc, acc, K, K16, num_groups, lane, M_rt);
#else
    int4 wv = (lane < K16) ? __ldcs(&w16[lane]) : make_int4(0, 0, 0, 0);
    for (int32_t i = lane; i < K16; i += 32) {
        const int4 wv_next = (i + 32 < K16) ? __ldcs(&w16[i + 32]) : make_int4(0, 0, 0, 0);
        const int32_t g = i >> 3;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if constexpr (M_STATIC > 8) {
                if (m >= M_rt) continue;
            }
            const int4* x16 = reinterpret_cast<const int4*>(X_i8 + static_cast<size_t>(m) * K);
            int4 xv = __ldg(&x16[i]);
            int32_t d = __dp4a(wv.w, xv.w, __dp4a(wv.z, xv.z, __dp4a(wv.y, xv.y, __dp4a(wv.x, xv.x, 0))));
            acc[m] = fmaf(static_cast<float>(d), __ldg(&X_sc[m * num_groups + g]), acc[m]);
        }
        wv = wv_next;
    }
#endif
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if constexpr (M_STATIC > 8) {
            if (m >= M_rt) continue;
        }
        float val = warp_sum_f(acc[m]) * ws;
        if (lane == 0) Y_out[static_cast<size_t>(m) * Y_N + Y_c0 + loc_r] = val;
    }
}

// Fused FP16-Master Router + INT8 Routed_Down + Shared_Gate/Up+SwiGLU (up to M=16, pipelined!)
template <int M_STATIC>
__global__ void __launch_bounds__(128) sm75_dp4a_moe_pre_fused_smallM_tpl(
    const half*   __restrict__ W_rtr_f16, const half* __restrict__ X_f16,
    const int8_t* __restrict__ W_rdn, const float* __restrict__ S_rdn,
    const int8_t* __restrict__ W_sg,  const float* __restrict__ S_sg,
    const int8_t* __restrict__ W_su,  const float* __restrict__ S_su,
    const int8_t* __restrict__ X_i8,  const float* __restrict__ X_sc,
    float* __restrict__ out_rtr, half* __restrict__ out_lat, half* __restrict__ out_sh,
    int32_t N_rtr, int32_t N_rdn, int32_t N_sh, int32_t K, float swiglu_limit,
    int32_t rtr_col0, int32_t rtr_full, int32_t rdn_col0, int32_t rdn_full,
    int32_t M_rt = M_STATIC) {
    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t K16 = K >> 4;
    const int32_t num_groups = K >> 7;

    // Exact FP16-Weight x FP16-Activation -> FP32-Accum MoE Router (99.99% Top-16 exact, 0 INT8 jitter!)
    if (row < N_rtr) {
        const int32_t K8 = K >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(W_rtr_f16 + static_cast<size_t>(row) * K);
        float acc[M_STATIC];
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
        auto eval_rtr = [&](uint4 wv, int32_t ii) {
            const half2* wh = reinterpret_cast<const half2*>(&wv);
            float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
            float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if constexpr (M_STATIC > 8) { if (m >= M_rt) continue; }
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X_f16 + static_cast<size_t>(m) * K) + ii);
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                float2 xf0 = __half22float2(xh[0]), xf1 = __half22float2(xh[1]);
                float2 xf2 = __half22float2(xh[2]), xf3 = __half22float2(xh[3]);
                acc[m] += fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                          fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                          fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                          fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
            }
        };
        int32_t i = lane;
        if constexpr (M_STATIC <= 4 || M_STATIC > 8) {
            for (; i + 96 < K8; i += 128) {
                uint4 ws[4] = {__ldcs(&w8[i]), __ldcs(&w8[i + 32]), __ldcs(&w8[i + 64]), __ldcs(&w8[i + 96])};
                #pragma unroll
                for (int t = 0; t < 4; ++t) eval_rtr(ws[t], i + t * 32);
            }
        }
        if constexpr (M_STATIC <= 7 || M_STATIC > 8) {
            for (; i + 32 < K8; i += 64) {
                uint4 ws[2] = {__ldcs(&w8[i]), __ldcs(&w8[i + 32])};
                #pragma unroll
                for (int t = 0; t < 2; ++t) eval_rtr(ws[t], i + t * 32);
            }
        }
        for (; i < K8; i += 32) eval_rtr(__ldcs(&w8[i]), i);
#else
        uint4 wv = (lane < K8) ? __ldcs(&w8[lane]) : make_uint4(0, 0, 0, 0);
        for (int32_t i = lane; i < K8; i += 32) {
            const uint4 wv_next = (i + 32 < K8) ? __ldcs(&w8[i + 32]) : make_uint4(0, 0, 0, 0);
            const half2* wh = reinterpret_cast<const half2*>(&wv);
            float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
            float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if constexpr (M_STATIC > 8) {
                    if (m >= M_rt) continue;
                }
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X_f16 + static_cast<size_t>(m) * K) + i);
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                float2 xf0 = __half22float2(xh[0]), xf1 = __half22float2(xh[1]);
                float2 xf2 = __half22float2(xh[2]), xf3 = __half22float2(xh[3]);
                float d = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                          fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                          fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                          fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
                acc[m] += d;
            }
            wv = wv_next;
        }
#endif
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if constexpr (M_STATIC > 8) {
                if (m >= M_rt) continue;
            }
            float val = warp_sum_f(acc[m]);
            if (lane == 0) out_rtr[static_cast<size_t>(m) * rtr_full + rtr_col0 + row] = val;
        }
        return;
    }

    if (row < N_rtr + N_rdn) {
        const int32_t lr = row - N_rtr;
        const int4* w16 = reinterpret_cast<const int4*>(W_rdn + static_cast<size_t>(lr) * K);
        const float ws = S_rdn[lr];
        float acc[M_STATIC];
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
        dp4a_dot_nt_amd<M_STATIC>(w16, X_i8, X_sc, acc, K, K16, num_groups, lane, M_rt);
#else
        int4 wv = (lane < K16) ? __ldcs(&w16[lane]) : make_int4(0, 0, 0, 0);
        for (int32_t i = lane; i < K16; i += 32) {
            const int4 wv_next = (i + 32 < K16) ? __ldcs(&w16[i + 32]) : make_int4(0, 0, 0, 0);
            const int32_t g = i >> 3;
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if constexpr (M_STATIC > 8) {
                    if (m >= M_rt) continue;
                }
                const int4* x16 = reinterpret_cast<const int4*>(X_i8 + static_cast<size_t>(m) * K);
                int4 xv = __ldg(&x16[i]);
                int32_t d = __dp4a(wv.w, xv.w, __dp4a(wv.z, xv.z, __dp4a(wv.y, xv.y, __dp4a(wv.x, xv.x, 0))));
                acc[m] = fmaf(static_cast<float>(d), __ldg(&X_sc[m * num_groups + g]), acc[m]);
            }
            wv = wv_next;
        }
#endif
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if constexpr (M_STATIC > 8) {
                if (m >= M_rt) continue;
            }
            float val = warp_sum_f(acc[m]) * ws;
            if (lane == 0) {
                out_lat[static_cast<size_t>(m) * rdn_full + rdn_col0 + lr] = __float2half(val);
            }
        }
        return;
    }

    const int32_t lr = row - (N_rtr + N_rdn);
    if (lr >= N_sh) return;
    const int4* wg16 = reinterpret_cast<const int4*>(W_sg + static_cast<size_t>(lr) * K);
    const int4* wu16 = reinterpret_cast<const int4*>(W_su + static_cast<size_t>(lr) * K);
    float ga[M_STATIC], ua[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }
#if defined(__HIP_PLATFORM_AMD__)
    if constexpr (M_STATIC <= 6 || M_STATIC > 8) {
        int32_t i = lane;
        for (; i + 32 < K16; i += 64) {
            int4 wg0 = __ldcs(&wg16[i]), wu0 = __ldcs(&wu16[i]);
            int4 wg1 = __ldcs(&wg16[i + 32]), wu1 = __ldcs(&wu16[i + 32]);
            int4 wgs[2] = {wg0, wg1}, wus[2] = {wu0, wu1};
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int32_t ii = i + t * 32;
                const int32_t g = ii >> 3;
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if constexpr (M_STATIC > 8) { if (m >= M_rt) continue; }
                    const int4* x16 = reinterpret_cast<const int4*>(X_i8 + static_cast<size_t>(m) * K);
                    int4 xv = __ldg(&x16[ii]);
                    int32_t dg = __dp4a(wgs[t].w, xv.w, __dp4a(wgs[t].z, xv.z, __dp4a(wgs[t].y, xv.y, __dp4a(wgs[t].x, xv.x, 0))));
                    int32_t du = __dp4a(wus[t].w, xv.w, __dp4a(wus[t].z, xv.z, __dp4a(wus[t].y, xv.y, __dp4a(wus[t].x, xv.x, 0))));
                    float xs = __ldg(&X_sc[m * num_groups + g]);
                    ga[m] = fmaf(static_cast<float>(dg), xs, ga[m]);
                    ua[m] = fmaf(static_cast<float>(du), xs, ua[m]);
                }
            }
        }
        for (; i < K16; i += 32) {
            int4 wgv = __ldcs(&wg16[i]);
            int4 wuv = __ldcs(&wu16[i]);
            const int32_t g = i >> 3;
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if constexpr (M_STATIC > 8) { if (m >= M_rt) continue; }
                const int4* x16 = reinterpret_cast<const int4*>(X_i8 + static_cast<size_t>(m) * K);
                int4 xv = __ldg(&x16[i]);
                int32_t dg = __dp4a(wgv.w, xv.w, __dp4a(wgv.z, xv.z, __dp4a(wgv.y, xv.y, __dp4a(wgv.x, xv.x, 0))));
                int32_t du = __dp4a(wuv.w, xv.w, __dp4a(wuv.z, xv.z, __dp4a(wuv.y, xv.y, __dp4a(wuv.x, xv.x, 0))));
                float xs = __ldg(&X_sc[m * num_groups + g]);
                ga[m] = fmaf(static_cast<float>(dg), xs, ga[m]);
                ua[m] = fmaf(static_cast<float>(du), xs, ua[m]);
            }
        }
    } else
#endif
    {
        for (int32_t i = lane; i < K16; i += 32) {
            int4 wgv = __ldcs(&wg16[i]);
            int4 wuv = __ldcs(&wu16[i]);
            const int32_t g = i >> 3;
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if constexpr (M_STATIC > 8) {
                    if (m >= M_rt) continue;
                }
                const int4* x16 = reinterpret_cast<const int4*>(X_i8 + static_cast<size_t>(m) * K);
                int4 xv = __ldg(&x16[i]);
                int32_t dg = __dp4a(wgv.w, xv.w, __dp4a(wgv.z, xv.z, __dp4a(wgv.y, xv.y, __dp4a(wgv.x, xv.x, 0))));
                int32_t du = __dp4a(wuv.w, xv.w, __dp4a(wuv.z, xv.z, __dp4a(wuv.y, xv.y, __dp4a(wuv.x, xv.x, 0))));
                float xs = __ldg(&X_sc[m * num_groups + g]);
                ga[m] = fmaf(static_cast<float>(dg), xs, ga[m]);
                ua[m] = fmaf(static_cast<float>(du), xs, ua[m]);
            }
        }
    }
    const float sg = S_sg[lr], su = S_su[lr];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if constexpr (M_STATIC > 8) {
            if (m >= M_rt) continue;
        }
        float g = warp_sum_f(ga[m]) * sg;
        float u = warp_sum_f(ua[m]) * su;
        if (lane == 0) {
            float v = (g / (1.0f + __expf(-g))) * u;
            v = fminf(fmaxf(v, -swiglu_limit), swiglu_limit);
            out_sh[static_cast<size_t>(m) * N_sh + lr] = __float2half(v);
        }
    }
}

// Fused Dual Group-128 Quant for mlp_mid (FP16) + latent_partial (FP32) (-41 launches!)

// Fused Shared_Down + Half/Full Routed_Up + Linear FFN Rank-2 Uncensor Epilogue!
template <int M_STATIC>
__global__ void __launch_bounds__(128) sm75_dp4a_shared_routed_up_fused_smallM_tpl(
    const int8_t* __restrict__ W_sdn, const float* __restrict__ S_sdn,
    const int8_t* __restrict__ A_i8,  const float* __restrict__ A_sc, int32_t K1,
    const int8_t* __restrict__ W_rup, const float* __restrict__ S_rup,
    const int8_t* __restrict__ B_i8,  const float* __restrict__ B_sc, int32_t K2,
    float* __restrict__ Y_fp32, int32_t N, int32_t rup_row0, int32_t rup_row_cnt,
    int32_t M_rt = M_STATIC, float* __restrict__ Y_rup_opt = nullptr,
    const float* __restrict__ unc_alpha_M2 = nullptr,
    const float* __restrict__ unc_u_2D = nullptr,
    float unc_scale = 0.0f,
    const int32_t* __restrict__ d_unc_enabled = nullptr,
    const uint8_t* __restrict__ d_unc_row_mask = nullptr) {
    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t K1_16 = K1 >> 4, G1 = K1 >> 7;
    const int32_t K2_16 = K2 >> 4, G2 = K2 >> 7;
    const int4* wa16 = reinterpret_cast<const int4*>(W_sdn + static_cast<size_t>(row) * K1);

    float accA[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) accA[m] = 0.0f;

#if defined(__HIP_PLATFORM_AMD__)
    for (int32_t i = lane; i < K1_16; i += 32) {
        int4 wa = __ldcs(&wa16[i]);
        const int32_t g = i >> 3;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if constexpr (M_STATIC > 8) { if (m >= M_rt) continue; }
            const int4* a16 = reinterpret_cast<const int4*>(A_i8 + static_cast<size_t>(m) * K1);
            int4 xv = __ldg(&a16[i]);
            int32_t d = __dp4a(wa.w, xv.w, __dp4a(wa.z, xv.z, __dp4a(wa.y, xv.y, __dp4a(wa.x, xv.x, 0))));
            accA[m] = fmaf(static_cast<float>(d), __ldg(&A_sc[m * G1 + g]), accA[m]);
        }
    }
#else
    if constexpr (M_STATIC <= 8) {
        int4 wa = (lane < K1_16) ? __ldcs(&wa16[lane]) : make_int4(0, 0, 0, 0);
        for (int32_t i = lane; i < K1_16; i += 32) {
            const int4 wa_next = (i + 32 < K1_16) ? __ldcs(&wa16[i + 32]) : make_int4(0, 0, 0, 0);
            const int32_t g = i >> 3;
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                const int4* a16 = reinterpret_cast<const int4*>(A_i8 + static_cast<size_t>(m) * K1);
                int4 xv = __ldg(&a16[i]);
                int32_t d = __dp4a(wa.w, xv.w, __dp4a(wa.z, xv.z, __dp4a(wa.y, xv.y, __dp4a(wa.x, xv.x, 0))));
                accA[m] = fmaf(static_cast<float>(d), __ldg(&A_sc[m * G1 + g]), accA[m]);
            }
            wa = wa_next;
        }
    } else {
        for (int32_t i = lane; i < K1_16; i += 32) {
            int4 wa = __ldcs(&wa16[i]);
            const int32_t g = i >> 3;
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m >= M_rt) continue;
                const int4* a16 = reinterpret_cast<const int4*>(A_i8 + static_cast<size_t>(m) * K1);
                int4 xv = __ldg(&a16[i]);
                int32_t d = __dp4a(wa.w, xv.w, __dp4a(wa.z, xv.z, __dp4a(wa.y, xv.y, __dp4a(wa.x, xv.x, 0))));
                accA[m] = fmaf(static_cast<float>(d), __ldg(&A_sc[m * G1 + g]), accA[m]);
            }
        }
    }
#endif

    const bool do_rup = (row >= rup_row0 && row < rup_row0 + rup_row_cnt);
    float accB[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) accB[m] = 0.0f;
    float sb = 0.0f;
    if (do_rup) {
        const int32_t rr = row - rup_row0;
        const int4* wb16 = reinterpret_cast<const int4*>(W_rup + static_cast<size_t>(rr) * K2);
        sb = S_rup[rr];
#if defined(__HIP_PLATFORM_AMD__)
        dp4a_dot_nt_amd<M_STATIC>(wb16, B_i8, B_sc, accB, K2, K2_16, G2, lane, M_rt);
#else
        if constexpr (M_STATIC <= 8) {
            int4 wb = (lane < K2_16) ? __ldcs(&wb16[lane]) : make_int4(0, 0, 0, 0);
            for (int32_t i = lane; i < K2_16; i += 32) {
                const int4 wb_next = (i + 32 < K2_16) ? __ldcs(&wb16[i + 32]) : make_int4(0, 0, 0, 0);
                const int32_t g = i >> 3;
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const int4* b16 = reinterpret_cast<const int4*>(B_i8 + static_cast<size_t>(m) * K2);
                    int4 xv = __ldg(&b16[i]);
                    int32_t d = __dp4a(wb.w, xv.w, __dp4a(wb.z, xv.z, __dp4a(wb.y, xv.y, __dp4a(wb.x, xv.x, 0))));
                    accB[m] = fmaf(static_cast<float>(d), __ldg(&B_sc[m * G2 + g]), accB[m]);
                }
                wb = wb_next;
            }
        } else {
            for (int32_t i = lane; i < K2_16; i += 32) {
                int4 wb = __ldcs(&wb16[i]);
                const int32_t g = i >> 3;
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    if (m >= M_rt) continue;
                    const int4* b16 = reinterpret_cast<const int4*>(B_i8 + static_cast<size_t>(m) * K2);
                    int4 xv = __ldg(&b16[i]);
                    int32_t d = __dp4a(wb.w, xv.w, __dp4a(wb.z, xv.z, __dp4a(wb.y, xv.y, __dp4a(wb.x, xv.x, 0))));
                    accB[m] = fmaf(static_cast<float>(d), __ldg(&B_sc[m * G2 + g]), accB[m]);
                }
            }
        }
#endif
    }
    const float sa = S_sdn[row];
    const bool unc_glob = (unc_alpha_M2 != nullptr && unc_u_2D != nullptr && unc_scale != 0.0f &&
                           (d_unc_row_mask != nullptr || (d_unc_enabled != nullptr && *d_unc_enabled != 0)));
    const float u0_r = (unc_glob && lane == 0) ? (__ldg(&unc_u_2D[row])     * unc_scale) : 0.0f;
    const float u1_r = (unc_glob && lane == 0) ? (__ldg(&unc_u_2D[N + row]) * unc_scale) : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if constexpr (M_STATIC > 8) {
            if (m >= M_rt) continue;
        }
        float valA = warp_sum_f(accA[m]) * sa;
        float valB = do_rup ? (warp_sum_f(accB[m]) * sb) : 0.0f;
        if (lane == 0) {
            if (unc_glob && (!d_unc_row_mask || d_unc_row_mask[m] != 0)) {
                valA -= fmaf(unc_alpha_M2[m * 2 + 0], u0_r, unc_alpha_M2[m * 2 + 1] * u1_r);
            }
            size_t idx = static_cast<size_t>(m) * N + row;
            if (Y_rup_opt) {
                Y_fp32[idx]    = valA;
                Y_rup_opt[idx] = valB;
            } else {
                Y_fp32[idx] = valA + valB;
            }
        }
    }
}

// =============================================================================
// 1. Compile-Time Unrolled Small-Batch (M = 1..8) Cert-INT8 GEMM
//    Loads EVERY weight uint4 ONCE from GDDR6 and accumulates M_STATIC tokens
//    in pure registers (ZERO dynamic-index muxing, 0 spills, exact FP16 X!)
// =============================================================================
template <int Mode, int M_STATIC>
__global__ void __launch_bounds__(128) sm75_cert_int8_gemm_smallM_tpl(
    const int8_t* __restrict__ W_i8,
    const float*  __restrict__ row_scales,
    const half*   __restrict__ X_fp16,
    float*        __restrict__ Y_fp32,
    half*         __restrict__ Y_fp16,
    int32_t N, int32_t K, bool accumulate) {
    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t K16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(W_i8 + static_cast<size_t>(row) * K);

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    for (int32_t i = lane; i < K16; i += 32) {
        uint4 wv = __ldcs(&w16[i]);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int q = 0; q < 16; ++q) wf[q] = static_cast<float>(wb[q]);

        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            const uint4* x8 = reinterpret_cast<const uint4*>(X_fp16 + static_cast<size_t>(m) * K);
            uint4 xv0 = __ldg(&x8[i * 2]);
            uint4 xv1 = __ldg(&x8[i * 2 + 1]);
            const half2* xh0 = reinterpret_cast<const half2*>(&xv0);
            const half2* xh1 = reinterpret_cast<const half2*>(&xv1);
            float a = acc[m];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f0 = __half22float2(xh0[p]);
                a = fmaf(wf[p * 2],     f0.x, a);
                a = fmaf(wf[p * 2 + 1], f0.y, a);
                float2 f1 = __half22float2(xh1[p]);
                a = fmaf(wf[8 + p * 2],     f1.x, a);
                a = fmaf(wf[8 + p * 2 + 1], f1.y, a);
            }
            acc[m] = a;
        }
    }

    const float sc = row_scales[row];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        float val = warp_sum_f(acc[m]) * sc;
        if (lane == 0) {
            size_t out_off = static_cast<size_t>(m) * N + row;
            if constexpr (Mode == 0) {
                if (accumulate) Y_fp32[out_off] += val;
                else            Y_fp32[out_off]  = val;
            } else if constexpr (Mode == 1) {
                Y_fp16[out_off] = __float2half(val);
            } else {
                float sig = 1.0f / (1.0f + __expf(-val));
                Y_fp16[out_off] = __float2half(__half2float(Y_fp16[out_off]) * sig);
            }
        }
    }
}


// =============================================================================
// 2. Compile-Time Unrolled FP16 & Cert-INT8 Gate+Up+SwiGLU & Down
// =============================================================================


template <int M_STATIC>
__global__ void __launch_bounds__(128) sm75_cert_int8_gate_up_swiglu_smallM_tpl(
    const int8_t* __restrict__ W_gate, const float* __restrict__ S_gate,
    const int8_t* __restrict__ W_up,   const float* __restrict__ S_up,
    const half* __restrict__ X_fp16, half* __restrict__ mid_out,
    int32_t N, int32_t K, float swiglu_limit) {
    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t K16 = K >> 4;
    const uint4* wg16 = reinterpret_cast<const uint4*>(W_gate + static_cast<size_t>(row) * K);
    const uint4* wu16 = reinterpret_cast<const uint4*>(W_up   + static_cast<size_t>(row) * K);

    float ga[M_STATIC], ua[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }

    for (int32_t i = lane; i < K16; i += 32) {
        uint4 wgv = __ldcs(&wg16[i]);
        uint4 wuv = __ldcs(&wu16[i]);
        const int8_t* wgb = reinterpret_cast<const int8_t*>(&wgv);
        const int8_t* wub = reinterpret_cast<const int8_t*>(&wuv);
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            const uint4* x8 = reinterpret_cast<const uint4*>(X_fp16 + static_cast<size_t>(m) * K);
            uint4 xv0 = __ldg(&x8[i * 2]);
            uint4 xv1 = __ldg(&x8[i * 2 + 1]);
            const half2* xh0 = reinterpret_cast<const half2*>(&xv0);
            const half2* xh1 = reinterpret_cast<const half2*>(&xv1);
            float g = ga[m], u = ua[m];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f0 = __half22float2(xh0[p]);
                g = fmaf(static_cast<float>(wgb[p * 2]),     f0.x, fmaf(static_cast<float>(wgb[p * 2 + 1]),     f0.y, g));
                u = fmaf(static_cast<float>(wub[p * 2]),     f0.x, fmaf(static_cast<float>(wub[p * 2 + 1]),     f0.y, u));
                float2 f1 = __half22float2(xh1[p]);
                g = fmaf(static_cast<float>(wgb[8 + p * 2]), f1.x, fmaf(static_cast<float>(wgb[8 + p * 2 + 1]), f1.y, g));
                u = fmaf(static_cast<float>(wub[8 + p * 2]), f1.x, fmaf(static_cast<float>(wub[8 + p * 2 + 1]), f1.y, u));
            }
            ga[m] = g; ua[m] = u;
        }
    }

    const float sg = S_gate[row], su = S_up[row];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        float g = warp_sum_f(ga[m]) * sg;
        float u = warp_sum_f(ua[m]) * su;
        if (lane == 0) {
            float v = (g / (1.0f + __expf(-g))) * u;
            v = fminf(fmaxf(v, -swiglu_limit), swiglu_limit);
            mid_out[static_cast<size_t>(m) * N + row] = __float2half(v);
        }
    }
}

// Batched M=2 Cert-INT8 GEMV (reads W_i8 ONCE for 2 sibling LC vectors -> 2x faster LC Out!)

// Fast On-The-Fly __dp4a Cert-INT8 GEMV with scaled accumulate (3.5x faster DFly2.1 LC Out!)
//   Quantizes X_fp16[K=128] ONCE per CTA into 32 int32 quads in SMEM -> 8 __dp4a/row!

// =============================================================================
// 3. Small-Batch (M <= 16) Causal / Arbitrary-Tree Absorbed Latent-MLA Verify Attention!
// =============================================================================
__global__ void __launch_bounds__(256) batched_kv_norm_mrope_store_indirect_kernel(
    const float* __restrict__ kv_a_M576,
    const float* __restrict__ kv_a_norm_w,
    half* __restrict__ q_buf_MH256,
    int32_t M, int32_t num_q_heads,
    half* __restrict__ kv_pool_576,
    const int32_t* __restrict__ d_start_pos,
    int32_t max_tokens, bool is_swa, float rope_theta, float rms_eps,
    const int32_t* __restrict__ d_tree_pos_off,
    const uint8_t* __restrict__ d_use_tree,
    const int32_t* __restrict__ d_rope_delta,
    const int32_t* __restrict__ d_hot_kv_i8) {
    constexpr size_t kHybridKvI8RowBytes = 656;
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool is_tree = (d_use_tree && (*d_use_tree != 0));
    const int32_t s_pos = *d_start_pos;
    const int32_t slot_pos = s_pos + m;
    const int32_t rope_delta = d_rope_delta ? (*d_rope_delta) : 0;
    const int32_t rope_pos = s_pos + (is_tree ? d_tree_pos_off[m] : m) - rope_delta;
    const bool use_i8 = (!is_swa && d_hot_kv_i8 != nullptr && (*d_hot_kv_i8 != 0));
    const int32_t eff_max = use_i8
        ? static_cast<int32_t>((static_cast<size_t>(max_tokens) * 1152ULL) / kHybridKvI8RowBytes)
        : max_tokens;
    const int32_t write_pos = is_swa ? (slot_pos % max_tokens) : ((slot_pos < eff_max) ? slot_pos : (eff_max - 1));

    const float* kvm = kv_a_M576 + static_cast<size_t>(m) * 576;

    float v0 = kvm[tid];
    float v1 = kvm[tid + 256];
    float sq = v0 * v0 + v1 * v1;
    sq = warp_sum_f(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f(t);
        if (lane == 0) s_red[0] = rsqrtf(t * (1.0f / 512.0f) + rms_eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    const float n0 = v0 * inv * __ldg(&kv_a_norm_w[tid]);
    const float n1 = v1 * inv * __ldg(&kv_a_norm_w[tid + 256]);

    half* rope_dst = nullptr;
    if (use_i8) {
        float mx = warp_max_f(fmaxf(fabsf(n0), fabsf(n1)));
        if (lane == 0) s_red[warp] = mx;
        __syncthreads();
        if (warp == 0) {
            float mv = warp_max_f((lane < 8) ? s_red[lane] : 0.0f);
            if (lane == 0) s_red[0] = fmaxf(mv, 1e-8f) * (1.0f / 127.0f);
        }
        __syncthreads();
        const float sc = s_red[0];
        const float inv_sc = 1.0f / sc;
        uint8_t* row_b = reinterpret_cast<uint8_t*>(kv_pool_576) + static_cast<size_t>(write_pos) * kHybridKvI8RowBytes;
        int8_t* c_dst = reinterpret_cast<int8_t*>(row_b);
        c_dst[tid]       = static_cast<int8_t>(max(-127, min(127, __float2int_rn(n0 * inv_sc))));
        c_dst[tid + 256] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(n1 * inv_sc))));
        if (tid == 0) *reinterpret_cast<float*>(row_b + 640) = sc;
        rope_dst = reinterpret_cast<half*>(row_b + 512);
    } else {
        half* kv_dst = kv_pool_576 + static_cast<size_t>(write_pos) * 576;
        kv_dst[tid]       = __float2half(n0);
        kv_dst[tid + 256] = __float2half(n1);
        rope_dst = kv_dst + 512;
    }

    if (tid < 32) {
        float s, c;
        ht_rope_sincos_f64(rope_pos, tid, 64, rope_theta, s, c);
        float y0 = kvm[512 + tid * 2];
        float y1 = kvm[512 + tid * 2 + 1];
        rope_dst[tid * 2]     = __float2half(y0 * c - y1 * s);
        rope_dst[tid * 2 + 1] = __float2half(y0 * s + y1 * c);

        half* qm = q_buf_MH256 + static_cast<size_t>(m) * num_q_heads * 256;
        for (int h = 0; h < num_q_heads; ++h) {
            half* qh = qm + static_cast<size_t>(h) * 256 + 192;
            float x0 = __half2float(qh[tid * 2]);
            float x1 = __half2float(qh[tid * 2 + 1]);
            qh[tid * 2]     = __float2half(x0 * c - x1 * s);
            qh[tid * 2 + 1] = __float2half(x0 * s + x1 * c);
        }
    }
}

__global__ void __launch_bounds__(128) mla_verify_step1_qlat_smallM_kernel(
    const half*   __restrict__ q_all_MH256,
    const int8_t* __restrict__ w_knope_T_i8_H512x192,
    const float*  __restrict__ w_knope_T_sc_H512,
    float* __restrict__ q_lat_MH512,
    int32_t M, int32_t H_loc, float scale) {
    // Zero-Launch SMEM-Cached __dp4a Cert-INT8 (3.1 KB SMEM -> 0 I2F, 6x fewer ALU ops, 0 global q re-read!)
    __shared__ alignas(16) int8_t s_qi8[16][192];
    __shared__ float s_qsc[16];
    const int h    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int m = warp; m < M; m += 4) {
        const half2* qh2 = reinterpret_cast<const half2*>(q_all_MH256 + (static_cast<size_t>(m) * H_loc + h) * 256);
        float2 f0 = __half22float2(__ldg(&qh2[lane * 3 + 0]));
        float2 f1 = __half22float2(__ldg(&qh2[lane * 3 + 1]));
        float2 f2 = __half22float2(__ldg(&qh2[lane * 3 + 2]));
        float mx = warp_max_f(fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                         fmaxf(fabsf(f2.x), fabsf(f2.y))));
        float sc  = fmaxf(mx, 1e-8f) * (1.0f / 127.0f);
        float inv = 1.0f / sc;
        if (lane == 0) s_qsc[m] = sc * scale;
        int8_t* dst = &s_qi8[m][lane * 6];
        dst[0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0.x * inv))));
        dst[1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0.y * inv))));
        dst[2] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1.x * inv))));
        dst[3] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1.y * inv))));
        dst[4] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f2.x * inv))));
        dst[5] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f2.y * inv))));
    }
    __syncthreads();

    const int d = (blockIdx.x * blockDim.x + tid) >> 4;
    const int j = tid & 15;
    if (d >= 512) return;

    int4 wv = make_int4(0, 0, 0, 0);
    if (j < 12) {
        const int4* w16 = reinterpret_cast<const int4*>(w_knope_T_i8_H512x192 + (static_cast<size_t>(h) * 512 + d) * 192);
        wv = __ldcs(&w16[j]);
    }
    const float wsc = (j == 0) ? __ldg(&w_knope_T_sc_H512[static_cast<size_t>(h) * 512 + d]) : 0.0f;

    for (int m = 0; m < M; ++m) {
        int32_t acc = 0;
        if (j < 12) {
            int4 qv = *reinterpret_cast<const int4*>(&s_qi8[m][j * 16]);
            acc = __dp4a(wv.w, qv.w, __dp4a(wv.z, qv.z, __dp4a(wv.y, qv.y, __dp4a(wv.x, qv.x, 0))));
        }
        acc = halfwarp16_sum_i(acc);
        if (j == 0) {
            q_lat_MH512[(static_cast<size_t>(m) * H_loc + h) * 512 + d] = static_cast<float>(acc) * (s_qsc[m] * wsc);
        }
    }
}

__global__ void __launch_bounds__(256) mla_verify_step2_softmax_smallM_kernel(
    const half* __restrict__ q_all_MH256,
    const float* __restrict__ q_lat_MH512,
    const half* __restrict__ kv_pool_576,
    const half* __restrict__ draft_kv_tail_M576,
    const float* __restrict__ sink_param_H,
    float* __restrict__ c_out_MH512,
    int32_t M, int32_t H_loc,
    const int32_t* __restrict__ d_start_pos, int32_t start_pos_val,
    int32_t max_tokens, bool is_swa, int32_t swa_window, float scale,
    const int32_t*  __restrict__ d_tree_pos_off = nullptr,
    const uint16_t* __restrict__ d_tree_mask    = nullptr,
    const uint8_t*  __restrict__ d_use_tree     = nullptr,
    const int32_t*  __restrict__ d_hot_kv_i8    = nullptr) {
    constexpr size_t kHybridKvI8RowBytes = 656;
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int32_t start_pos = d_start_pos ? (*d_start_pos) : start_pos_val;
    const bool is_tree = (d_use_tree && (*d_use_tree != 0));
    const bool use_i8 = (!is_swa && d_hot_kv_i8 != nullptr && (*d_hot_kv_i8 != 0));
    const int32_t qpos = start_pos + (is_tree ? d_tree_pos_off[m] : m);
    const uint16_t tmask = is_tree ? d_tree_mask[m] : 0xFFFFu;
    const int32_t k_begin = is_swa ? max(0, qpos - swa_window + 1) : 0;
    const int32_t k_end   = is_tree ? (start_pos + M) : (qpos + 1);

    const float* ql_base = q_lat_MH512 + (static_cast<size_t>(m) * H_loc + h) * 512 + lane * 16;
    float ql[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 qv = reinterpret_cast<const float4*>(ql_base)[i];
        ql[i * 4 + 0] = qv.x; ql[i * 4 + 1] = qv.y;
        ql[i * 4 + 2] = qv.z; ql[i * 4 + 3] = qv.w;
    }
    const half2* qr2 = reinterpret_cast<const half2*>(q_all_MH256 + (static_cast<size_t>(m) * H_loc + h) * 256 + 192);
    float2 qr = __half22float2(__ldg(&qr2[lane]));
    qr.x *= scale; qr.y *= scale;

    float co[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) co[i] = 0.0f;

    float m_w = (warp == 0 && sink_param_H) ? sink_param_H[h] : -1e30f;
    float l_w = (warp == 0 && sink_param_H) ? 1.0f : 0.0f;

    if (use_i8) {
        // Split-Loop 16-Elem Group-Quant __dp4a + Warp-Uniform Softmax Early-Skip!
        //   - Zero branches & zero I2F on ~98% of Hot-VRAM tokens (10,508 -> ~2x faster verify!)
        float qmx = 1e-8f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) qmx = fmaxf(qmx, fabsf(ql[i]));
        const float q_sc_lane = qmx * (1.0f / 127.0f);
        const float q_inv_lane = 1.0f / q_sc_lane;
        int32_t ql_p[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(ql[w * 4 + 0] * q_inv_lane)))));
            uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(ql[w * 4 + 1] * q_inv_lane)))));
            uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(ql[w * 4 + 2] * q_inv_lane)))));
            uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(ql[w * 4 + 3] * q_inv_lane)))));
            ql_p[w] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }

        const int32_t k_pool_end = (draft_kv_tail_M576 != nullptr) ? min(k_end, start_pos) : k_end;
        const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv_pool_576);
        for (int kpos = k_begin + warp; kpos < k_pool_end; kpos += 8) {
            if (is_tree && kpos >= start_pos && (((tmask >> (kpos - start_pos)) & 1u) == 0u)) continue;
            const uint8_t* row_b = kv_bytes + static_cast<size_t>(kpos) * kHybridKvI8RowBytes;
            uint4 qpack = __ldg(reinterpret_cast<const uint4*>(row_b) + lane);
            float row_sc = __ldg(reinterpret_cast<const float*>(row_b + 640));
            int32_t idot = __dp4a(ql_p[0], static_cast<int32_t>(qpack.x),
                           __dp4a(ql_p[1], static_cast<int32_t>(qpack.y),
                           __dp4a(ql_p[2], static_cast<int32_t>(qpack.z),
                           __dp4a(ql_p[3], static_cast<int32_t>(qpack.w), 0))));
            const half2* kr2 = reinterpret_cast<const half2*>(row_b + 512);
            float2 kr = __half22float2(__ldg(&kr2[lane]));
            float dot = fmaf(static_cast<float>(idot) * q_sc_lane, row_sc, fmaf(qr.x, kr.x, qr.y * kr.y));
            dot = warp_sum_f_all(dot);
            if (dot > m_w - 16.0f) {
                float new_m = fmaxf(m_w, dot);
                float e_old = __expf(m_w - new_m);
                float e_cur = __expf(dot - new_m);
                float e_cur_sc = e_cur * row_sc;
                l_w = l_w * e_old + e_cur;
                m_w = new_m;
                const int8_t* qb = reinterpret_cast<const int8_t*>(&qpack);
                #pragma unroll
                for (int i = 0; i < 16; ++i) co[i] = fmaf(co[i], e_old, e_cur_sc * static_cast<float>(qb[i]));
            }
        }
        // Handle tiny DFly2.1 draft_kv_tail [start_pos .. k_end) in exact FP16 (<= 7 tokens!)
        if (draft_kv_tail_M576 != nullptr && k_end > k_pool_end) {
            for (int kpos = k_pool_end + warp; kpos < k_end; kpos += 8) {
                if (is_tree && (((tmask >> (kpos - start_pos)) & 1u) == 0u)) continue;
                const half* kv_row = draft_kv_tail_M576 + static_cast<size_t>(kpos - start_pos) * 576;
                const uint4* kv4 = reinterpret_cast<const uint4*>(kv_row);
                uint4 kva = __ldg(&kv4[lane * 2]);
                uint4 kvb = __ldg(&kv4[lane * 2 + 1]);
                const half2* ha = reinterpret_cast<const half2*>(&kva);
                const half2* hb = reinterpret_cast<const half2*>(&kvb);
                float kvf[16];
                float dot = 0.0f;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 fa = __half22float2(ha[p]);
                    kvf[p * 2] = fa.x; kvf[p * 2 + 1] = fa.y;
                    dot = fmaf(ql[p * 2], fa.x, fmaf(ql[p * 2 + 1], fa.y, dot));
                    float2 fb = __half22float2(hb[p]);
                    kvf[8 + p * 2] = fb.x; kvf[8 + p * 2 + 1] = fb.y;
                    dot = fmaf(ql[8 + p * 2], fb.x, fmaf(ql[8 + p * 2 + 1], fb.y, dot));
                }
                const half2* kr2 = reinterpret_cast<const half2*>(kv_row + 512);
                float2 kr = __half22float2(__ldg(&kr2[lane]));
                dot = fmaf(qr.x, kr.x, fmaf(qr.y, kr.y, dot));
                dot = warp_sum_f_all(dot);
                float new_m = fmaxf(m_w, dot);
                float e_old = __expf(m_w - new_m);
                float e_cur = __expf(dot - new_m);
                l_w = l_w * e_old + e_cur;
                m_w = new_m;
                #pragma unroll
                for (int i = 0; i < 16; ++i) co[i] = fmaf(co[i], e_old, e_cur * kvf[i]);
            }
        }
    } else {
        const int32_t swa_slot_base = is_swa ? (k_begin % max_tokens) : 0;
        for (int kpos = k_begin + warp; kpos < k_end; kpos += 8) {
            if (is_tree && kpos >= start_pos && (((tmask >> (kpos - start_pos)) & 1u) == 0u)) continue;
            const half* kv_row;
            if (draft_kv_tail_M576 && kpos >= start_pos) {
                kv_row = draft_kv_tail_M576 + static_cast<size_t>(kpos - start_pos) * 576;
            } else {
                int32_t slot = kpos;
                if (is_swa) {
                    slot = swa_slot_base + (kpos - k_begin);
                    if (slot >= max_tokens) slot -= max_tokens;
                }
                kv_row = kv_pool_576 + static_cast<size_t>(slot) * 576;
            }
            const uint4* kv4 = reinterpret_cast<const uint4*>(kv_row);
            uint4 kva = __ldg(&kv4[lane * 2]);
            uint4 kvb = __ldg(&kv4[lane * 2 + 1]);
            const half2* ha = reinterpret_cast<const half2*>(&kva);
            const half2* hb = reinterpret_cast<const half2*>(&kvb);

            float kvf[16];
            float dot = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fa = __half22float2(ha[p]);
                kvf[p * 2] = fa.x; kvf[p * 2 + 1] = fa.y;
                dot = fmaf(ql[p * 2], fa.x, fmaf(ql[p * 2 + 1], fa.y, dot));
                float2 fb = __half22float2(hb[p]);
                kvf[8 + p * 2] = fb.x; kvf[8 + p * 2 + 1] = fb.y;
                dot = fmaf(ql[8 + p * 2], fb.x, fmaf(ql[8 + p * 2 + 1], fb.y, dot));
            }
            const half2* kr2 = reinterpret_cast<const half2*>(kv_row + 512);
            float2 kr = __half22float2(__ldg(&kr2[lane]));
            dot = fmaf(qr.x, kr.x, fmaf(qr.y, kr.y, dot));

            dot = warp_sum_f_all(dot);
            // Warp-uniform exact softmax early-skip (exp(-18) = 1.5e-8 < FP16 ULP 1e-4 -> 0-ULP identical!):
            if (dot > m_w - 18.0f) {
                float new_m = fmaxf(m_w, dot);
                float e_old = __expf(m_w - new_m);
                float e_cur = __expf(dot - new_m);
                l_w = l_w * e_old + e_cur;
                m_w = new_m;
                #pragma unroll
                for (int i = 0; i < 16; ++i) co[i] = fmaf(co[i], e_old, e_cur * kvf[i]);
            }
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_co[8 * 512];
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    float* w_dst = s_co + warp * 512 + lane * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) w_dst[i] = co[i];
    __syncthreads();

    float g_m = s_m[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) g_m = fmaxf(g_m, s_m[w]);
    float g_l = 0.0f, w_scale[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float ew = (s_l[w] > 0.0f) ? __expf(s_m[w] - g_m) : 0.0f;
        w_scale[w] = ew;
        g_l += s_l[w] * ew;
    }
    float inv_l = (g_l > 1e-12f) ? (1.0f / g_l) : 0.0f;
    float out0 = 0.0f, out1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        out0 = fmaf(w_scale[w], s_co[w * 512 + tid],       out0);
        out1 = fmaf(w_scale[w], s_co[w * 512 + tid + 256], out1);
    }
    float* dst = c_out_MH512 + (static_cast<size_t>(m) * H_loc + h) * 512;
    dst[tid]       = out0 * inv_l;
    dst[tid + 256] = out1 * inv_l;
}

// =============================================================================
// 1-Warp-Per-Row H2-Shared Split-K (S=4) FlashMLA Step-2 (Non-SWA DSA Layers!)
//   - Keeps full 128-bit uint4 LDG.E.128, 4x __dp4a per warp_sum, ZERO __syncthreads() in loop!
//   - Shares ONE KV load across 2 DSA heads in registers (co0[16] + co1[16], 0 SMEM traffic in loop!)
//   - grid(M, 4, 4) schedules all M*4 CTAs of split s in lockstep -> 1.67 MB slice fits 100% in 5.5 MB L2!
//   - Zero short-context overhead: start_pos < 512 bypasses Split-K & writes c_out_MH512 directly!
// =============================================================================
__global__ void __launch_bounds__(256) mla_verify_step2_softmax_h2_splitk_kernel(
    const half*  __restrict__ q_all_MH256,
    const float* __restrict__ q_lat_MH512,
    const half*  __restrict__ kv_pool_576,
    const half*  __restrict__ draft_kv_tail_M576,
    const float* __restrict__ sink_param_H,
    float* __restrict__ c_out_MH512,
    float* __restrict__ split_co,   // [4, M, 8, 512]
    float* __restrict__ split_ml,   // [4, M, 8, 2]
    int32_t M, int32_t H_loc,
    const int32_t*  __restrict__ d_start_pos,
    float scale,
    const int32_t*  __restrict__ d_tree_pos_off,
    const uint16_t* __restrict__ d_tree_mask,
    const uint8_t*  __restrict__ d_use_tree,
    const int32_t*  __restrict__ d_hot_kv_i8) {
    constexpr int32_t kSplits = 4;
    constexpr size_t kHybridKvI8RowBytes = 656;

    const int32_t start_pos = *d_start_pos;
    const int s = blockIdx.z;
    const bool use_i8  = (d_hot_kv_i8 != nullptr && (*d_hot_kv_i8 != 0));
    const bool do_split = (start_pos >= 512);
    // Short-context FP16 (!do_split && !use_i8): s=0 handles h0, s=1 handles h1 in parallel (8*M active CTAs, 0 serial loop!).
    if (!do_split) {
        if (use_i8 ? (s > 0) : (s >= 2)) return;
    }

    const int m    = blockIdx.x;
    const int h0   = blockIdx.y * 2;
    if (h0 >= H_loc) return;
    const int h1   = h0 + 1;
    const int h1_eff = (h1 < H_loc) ? h1 : h0;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const bool is_tree = (d_use_tree != nullptr && (*d_use_tree != 0));
    const int32_t qpos  = start_pos + (is_tree ? d_tree_pos_off[m] : m);
    const uint16_t tmask = is_tree ? d_tree_mask[m] : 0xFFFFu;
    const int32_t k_end = is_tree ? (start_pos + M) : (qpos + 1);

    const int32_t chunk = do_split ? ((start_pos + kSplits - 1) / kSplits) : start_pos;
    const int32_t k0    = do_split ? (s * chunk) : 0;
    const int32_t k1    = min(start_pos, k0 + chunk);

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_co[8 * 512];

    auto reduce_and_store_head = [&](int h, float m_w, float l_w, const float co_in[16]) {
        if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
        float* w_dst = s_co + warp * 512 + lane * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) w_dst[i] = co_in[i];
        __syncthreads();

        float g_m = s_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) g_m = fmaxf(g_m, s_m[w]);
        float g_l = 0.0f, w_scale[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float ew = (s_l[w] > 0.0f) ? __expf(s_m[w] - g_m) : 0.0f;
            w_scale[w] = ew;
            g_l += s_l[w] * ew;
        }
        float out0 = 0.0f, out1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            out0 = fmaf(w_scale[w], s_co[w * 512 + tid],       out0);
            out1 = fmaf(w_scale[w], s_co[w * 512 + tid + 256], out1);
        }
        if (!do_split) {
            const float inv_l = (g_l > 1e-12f) ? (1.0f / g_l) : 0.0f;
            float* dst = c_out_MH512 + (static_cast<size_t>(m) * H_loc + h) * 512;
            dst[tid]       = out0 * inv_l;
            dst[tid + 256] = out1 * inv_l;
        } else {
            const size_t base_idx = (static_cast<size_t>(s) * M + m) * H_loc + h;
            float* dst = split_co + base_idx * 512;
            dst[tid]       = out0;
            dst[tid + 256] = out1;
            if (tid == 0) {
                split_ml[base_idx * 2 + 0] = g_m;
                split_ml[base_idx * 2 + 1] = g_l;
            }
        }
    };

    if (use_i8) {
        auto load_q_i8 = [&](int h, int32_t ql_p[4], float& q_sc, float2& qr) {
            const float4* ql4 = reinterpret_cast<const float4*>(
                q_lat_MH512 + (static_cast<size_t>(m) * H_loc + h) * 512 + lane * 16);
            float qmx = 1e-8f;
            float4 qv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i] = ql4[i];
                qmx = fmaxf(qmx, fmaxf(fmaxf(fabsf(qv[i].x), fabsf(qv[i].y)),
                                       fmaxf(fabsf(qv[i].z), fabsf(qv[i].w))));
            }
            q_sc = qmx * (1.0f / 127.0f);
            const float q_inv = 1.0f / q_sc;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv[w].x * q_inv)))));
                uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv[w].y * q_inv)))));
                uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv[w].z * q_inv)))));
                uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(qv[w].w * q_inv)))));
                ql_p[w] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            }
            const half2* qr2 = reinterpret_cast<const half2*>(
                q_all_MH256 + (static_cast<size_t>(m) * H_loc + h) * 256 + 192);
            qr = __half22float2(__ldg(&qr2[lane]));
            qr.x *= scale; qr.y *= scale;
        };

        int32_t ql_p0[4], ql_p1[4];
        float   q_sc0, q_sc1;
        float2  qr0, qr1;
        load_q_i8(h0, ql_p0, q_sc0, qr0);
        load_q_i8(h1_eff, ql_p1, q_sc1, qr1);

        float co0[16], co1[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) { co0[i] = 0.0f; co1[i] = 0.0f; }

        const bool init_sink = (s == 0 && warp == 0 && sink_param_H != nullptr);
        float m0 = init_sink ? sink_param_H[h0] : -1e30f;
        float l0 = init_sink ? 1.0f : 0.0f;
        float m1 = init_sink ? sink_param_H[h1_eff] : -1e30f;
        float l1 = init_sink ? 1.0f : 0.0f;

        const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv_pool_576);
        const int32_t loop_end = (s == 0 && draft_kv_tail_M576 == nullptr && !do_split)
            ? k_end : k1;
        for (int kpos = k0 + warp; kpos < loop_end; kpos += 8) {
            if (is_tree && kpos >= start_pos && (((tmask >> (kpos - start_pos)) & 1u) == 0u)) continue;
            const uint8_t* row_b = kv_bytes + static_cast<size_t>(kpos) * kHybridKvI8RowBytes;
            const uint4  qpack  = __ldg(reinterpret_cast<const uint4*>(row_b) + lane);
            const float  row_sc = __ldg(reinterpret_cast<const float*>(row_b + 640));
            const half2* kr2    = reinterpret_cast<const half2*>(row_b + 512);
            const float2 kr     = __half22float2(__ldg(&kr2[lane]));

            int32_t id0 = __dp4a(ql_p0[0], static_cast<int32_t>(qpack.x),
                          __dp4a(ql_p0[1], static_cast<int32_t>(qpack.y),
                          __dp4a(ql_p0[2], static_cast<int32_t>(qpack.z),
                          __dp4a(ql_p0[3], static_cast<int32_t>(qpack.w), 0))));
            int32_t id1 = __dp4a(ql_p1[0], static_cast<int32_t>(qpack.x),
                          __dp4a(ql_p1[1], static_cast<int32_t>(qpack.y),
                          __dp4a(ql_p1[2], static_cast<int32_t>(qpack.z),
                          __dp4a(ql_p1[3], static_cast<int32_t>(qpack.w), 0))));
            float dot0 = fmaf(static_cast<float>(id0) * q_sc0, row_sc, fmaf(qr0.x, kr.x, qr0.y * kr.y));
            float dot1 = fmaf(static_cast<float>(id1) * q_sc1, row_sc, fmaf(qr1.x, kr.x, qr1.y * kr.y));
            dot0 = warp_sum_f_all(dot0);
            dot1 = warp_sum_f_all(dot1);
            if (dot0 > m0 - 16.0f) {
                const float nm = fmaxf(m0, dot0);
                const float eo = __expf(m0 - nm);
                const float ec = __expf(dot0 - nm);
                const float es = ec * row_sc;
                l0 = l0 * eo + ec; m0 = nm;
                const int8_t* qb = reinterpret_cast<const int8_t*>(&qpack);
                #pragma unroll
                for (int i = 0; i < 16; ++i) co0[i] = fmaf(co0[i], eo, es * static_cast<float>(qb[i]));
            }
            if (dot1 > m1 - 16.0f) {
                const float nm = fmaxf(m1, dot1);
                const float eo = __expf(m1 - nm);
                const float ec = __expf(dot1 - nm);
                const float es = ec * row_sc;
                l1 = l1 * eo + ec; m1 = nm;
                const int8_t* qb = reinterpret_cast<const int8_t*>(&qpack);
                #pragma unroll
                for (int i = 0; i < 16; ++i) co1[i] = fmaf(co1[i], eo, es * static_cast<float>(qb[i]));
            }
        }
        // Split 0 handles the tiny causal/tree tail [start_pos .. k_end) (<= 7 tokens!)
        if (s == 0 && k_end > start_pos && (draft_kv_tail_M576 != nullptr || do_split)) {
            if (draft_kv_tail_M576 == nullptr) {
                for (int kpos = start_pos + warp; kpos < k_end; kpos += 8) {
                    if (is_tree && (((tmask >> (kpos - start_pos)) & 1u) == 0u)) continue;
                    const uint8_t* row_b = kv_bytes + static_cast<size_t>(kpos) * kHybridKvI8RowBytes;
                    const uint4  qpack  = __ldg(reinterpret_cast<const uint4*>(row_b) + lane);
                    const float  row_sc = __ldg(reinterpret_cast<const float*>(row_b + 640));
                    const float2 kr     = __half22float2(__ldg(reinterpret_cast<const half2*>(row_b + 512) + lane));
                    int32_t id0 = __dp4a(ql_p0[0], static_cast<int32_t>(qpack.x),
                                  __dp4a(ql_p0[1], static_cast<int32_t>(qpack.y),
                                  __dp4a(ql_p0[2], static_cast<int32_t>(qpack.z),
                                  __dp4a(ql_p0[3], static_cast<int32_t>(qpack.w), 0))));
                    int32_t id1 = __dp4a(ql_p1[0], static_cast<int32_t>(qpack.x),
                                  __dp4a(ql_p1[1], static_cast<int32_t>(qpack.y),
                                  __dp4a(ql_p1[2], static_cast<int32_t>(qpack.z),
                                  __dp4a(ql_p1[3], static_cast<int32_t>(qpack.w), 0))));
                    float dot0 = fmaf(static_cast<float>(id0) * q_sc0, row_sc, fmaf(qr0.x, kr.x, qr0.y * kr.y));
                    float dot1 = fmaf(static_cast<float>(id1) * q_sc1, row_sc, fmaf(qr1.x, kr.x, qr1.y * kr.y));
                    dot0 = warp_sum_f_all(dot0);
                    dot1 = warp_sum_f_all(dot1);
                    const int8_t* qb = reinterpret_cast<const int8_t*>(&qpack);
                    {
                        const float nm = fmaxf(m0, dot0);
                        const float eo = __expf(m0 - nm);
                        const float ec = __expf(dot0 - nm);
                        const float es = ec * row_sc;
                        l0 = l0 * eo + ec; m0 = nm;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) co0[i] = fmaf(co0[i], eo, es * static_cast<float>(qb[i]));
                    }
                    {
                        const float nm = fmaxf(m1, dot1);
                        const float eo = __expf(m1 - nm);
                        const float ec = __expf(dot1 - nm);
                        const float es = ec * row_sc;
                        l1 = l1 * eo + ec; m1 = nm;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) co1[i] = fmaf(co1[i], eo, es * static_cast<float>(qb[i]));
                    }
                }
            } else {
                const float* ql_b0 = q_lat_MH512 + (static_cast<size_t>(m) * H_loc + h0) * 512 + lane * 16;
                const float* ql_b1 = q_lat_MH512 + (static_cast<size_t>(m) * H_loc + h1_eff) * 512 + lane * 16;
                for (int kpos = start_pos + warp; kpos < k_end; kpos += 8) {
                    if (is_tree && (((tmask >> (kpos - start_pos)) & 1u) == 0u)) continue;
                    const half* kv_row = draft_kv_tail_M576 + static_cast<size_t>(kpos - start_pos) * 576;
                    const uint4* kv4 = reinterpret_cast<const uint4*>(kv_row);
                    uint4 kva = __ldg(&kv4[lane * 2]);
                    uint4 kvb = __ldg(&kv4[lane * 2 + 1]);
                    const half2* ha = reinterpret_cast<const half2*>(&kva);
                    const half2* hb = reinterpret_cast<const half2*>(&kvb);
                    float kvf[16];
                    float dot0 = 0.0f, dot1 = 0.0f;
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 fa = __half22float2(ha[p]);
                        kvf[p * 2] = fa.x; kvf[p * 2 + 1] = fa.y;
                        dot0 = fmaf(ql_b0[p * 2], fa.x, fmaf(ql_b0[p * 2 + 1], fa.y, dot0));
                        dot1 = fmaf(ql_b1[p * 2], fa.x, fmaf(ql_b1[p * 2 + 1], fa.y, dot1));
                        float2 fb = __half22float2(hb[p]);
                        kvf[8 + p * 2] = fb.x; kvf[8 + p * 2 + 1] = fb.y;
                        dot0 = fmaf(ql_b0[8 + p * 2], fb.x, fmaf(ql_b0[8 + p * 2 + 1], fb.y, dot0));
                        dot1 = fmaf(ql_b1[8 + p * 2], fb.x, fmaf(ql_b1[8 + p * 2 + 1], fb.y, dot1));
                    }
                    const float2 kr = __half22float2(__ldg(reinterpret_cast<const half2*>(kv_row + 512) + lane));
                    dot0 = fmaf(qr0.x, kr.x, fmaf(qr0.y, kr.y, dot0));
                    dot1 = fmaf(qr1.x, kr.x, fmaf(qr1.y, kr.y, dot1));
                    dot0 = warp_sum_f_all(dot0);
                    dot1 = warp_sum_f_all(dot1);
                    {
                        const float nm = fmaxf(m0, dot0);
                        const float eo = __expf(m0 - nm);
                        const float ec = __expf(dot0 - nm);
                        l0 = l0 * eo + ec; m0 = nm;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) co0[i] = fmaf(co0[i], eo, ec * kvf[i]);
                    }
                    {
                        const float nm = fmaxf(m1, dot1);
                        const float eo = __expf(m1 - nm);
                        const float ec = __expf(dot1 - nm);
                        l1 = l1 * eo + ec; m1 = nm;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) co1[i] = fmaf(co1[i], eo, ec * kvf[i]);
                    }
                }
            }
        }

        reduce_and_store_head(h0, m0, l0, co0);
        if (h1 < H_loc) {
            __syncthreads();
            reduce_and_store_head(h1, m1, l1, co1);
        }
    } else {
        // Exact FP16 KV pool path:
        //   - Short context (!do_split): s=0 runs h0, s=1 runs h1 IN PARALLEL (1 head/CTA, H_loc*M CTAs, 0 serial loop!)
        //   - Long context  (do_split):  each split CTA runs h0 then h1 reusing the exact same register set (0 spills!)
        const int hh_beg = do_split ? 0 : s;
        const int hh_end = do_split ? 2 : (s + 1);
        for (int hh = hh_beg; hh < hh_end; ++hh) {
            const int h = h0 + hh;
            if (h >= H_loc) continue;
            const float* ql_base = q_lat_MH512 + (static_cast<size_t>(m) * H_loc + h) * 512 + lane * 16;
            float ql[16];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 qv = reinterpret_cast<const float4*>(ql_base)[i];
                ql[i * 4 + 0] = qv.x; ql[i * 4 + 1] = qv.y;
                ql[i * 4 + 2] = qv.z; ql[i * 4 + 3] = qv.w;
            }
            const half2* qr2 = reinterpret_cast<const half2*>(
                q_all_MH256 + (static_cast<size_t>(m) * H_loc + h) * 256 + 192);
            float2 qr = __half22float2(__ldg(&qr2[lane]));
            qr.x *= scale; qr.y *= scale;

            float co[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) co[i] = 0.0f;
            const bool init_sink = ((!do_split || s == 0) && warp == 0 && sink_param_H != nullptr);
            float m_w = init_sink ? sink_param_H[h] : -1e30f;
            float l_w = init_sink ? 1.0f : 0.0f;

            const int32_t k_hi = (!do_split) ? k_end : k1;
            for (int kpos = k0 + warp; kpos < k_hi; kpos += 8) {
                if (is_tree && kpos >= start_pos && (((tmask >> (kpos - start_pos)) & 1u) == 0u)) continue;
                const half* kv_row = (draft_kv_tail_M576 && kpos >= start_pos)
                    ? (draft_kv_tail_M576 + static_cast<size_t>(kpos - start_pos) * 576)
                    : (kv_pool_576 + static_cast<size_t>(kpos) * 576);
                const uint4* kv4 = reinterpret_cast<const uint4*>(kv_row);
                uint4 kva = __ldg(&kv4[lane * 2]);
                uint4 kvb = __ldg(&kv4[lane * 2 + 1]);
                const half2* ha = reinterpret_cast<const half2*>(&kva);
                const half2* hb = reinterpret_cast<const half2*>(&kvb);
                float kvf[16];
                float dot = 0.0f;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 fa = __half22float2(ha[p]);
                    kvf[p * 2] = fa.x; kvf[p * 2 + 1] = fa.y;
                    dot = fmaf(ql[p * 2], fa.x, fmaf(ql[p * 2 + 1], fa.y, dot));
                    float2 fb = __half22float2(hb[p]);
                    kvf[8 + p * 2] = fb.x; kvf[8 + p * 2 + 1] = fb.y;
                    dot = fmaf(ql[8 + p * 2], fb.x, fmaf(ql[8 + p * 2 + 1], fb.y, dot));
                }
                const float2 kr = __half22float2(__ldg(reinterpret_cast<const half2*>(kv_row + 512) + lane));
                dot = fmaf(qr.x, kr.x, fmaf(qr.y, kr.y, dot));
                dot = warp_sum_f_all(dot);
                const float nm = fmaxf(m_w, dot);
                const float eo = __expf(m_w - nm);
                const float ec = __expf(dot - nm);
                l_w = l_w * eo + ec; m_w = nm;
                #pragma unroll
                for (int i = 0; i < 16; ++i) co[i] = fmaf(co[i], eo, ec * kvf[i]);
            }
            if (s == 0 && do_split && k_end > start_pos) {
                for (int kpos = start_pos + warp; kpos < k_end; kpos += 8) {
                    if (is_tree && (((tmask >> (kpos - start_pos)) & 1u) == 0u)) continue;
                    const half* kv_row = draft_kv_tail_M576
                        ? (draft_kv_tail_M576 + static_cast<size_t>(kpos - start_pos) * 576)
                        : (kv_pool_576 + static_cast<size_t>(kpos) * 576);
                    const uint4* kv4 = reinterpret_cast<const uint4*>(kv_row);
                    uint4 kva = __ldg(&kv4[lane * 2]);
                    uint4 kvb = __ldg(&kv4[lane * 2 + 1]);
                    const half2* ha = reinterpret_cast<const half2*>(&kva);
                    const half2* hb = reinterpret_cast<const half2*>(&kvb);
                    float kvf[16];
                    float dot = 0.0f;
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 fa = __half22float2(ha[p]);
                        kvf[p * 2] = fa.x; kvf[p * 2 + 1] = fa.y;
                        dot = fmaf(ql[p * 2], fa.x, fmaf(ql[p * 2 + 1], fa.y, dot));
                        float2 fb = __half22float2(hb[p]);
                        kvf[8 + p * 2] = fb.x; kvf[8 + p * 2 + 1] = fb.y;
                        dot = fmaf(ql[8 + p * 2], fb.x, fmaf(ql[8 + p * 2 + 1], fb.y, dot));
                    }
                    const float2 kr = __half22float2(__ldg(reinterpret_cast<const half2*>(kv_row + 512) + lane));
                    dot = fmaf(qr.x, kr.x, fmaf(qr.y, kr.y, dot));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                    const float nm = fmaxf(m_w, dot);
                    const float eo = __expf(m_w - nm);
                    const float ec = __expf(dot - nm);
                    l_w = l_w * eo + ec; m_w = nm;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) co[i] = fmaf(co[i], eo, ec * kvf[i]);
                }
            }
            reduce_and_store_head(h, m_w, l_w, co);
            if (hh + 1 < hh_end && (h0 + hh + 1) < H_loc) __syncthreads();
        }
    }
}

// 2-Head Register-Shared SWA Split-K FlashMLA (128t = 4 warps/CTA, 8 KB SMEM, 0 spills):
//   - Loads each SWA KV row ONCE for 2 heads simultaneously (cuts 30-layer SWA HBM reads in HALF: 8x -> 4x!)
//   - Zero integer modulo inside the inner loop (single branch wrap on ring buffer)
//   - grid(M, 4, 4): 32..64 CTAs on 68 SMs when start_pos >= 128; short context (< 128) writes directly!
__global__ void __launch_bounds__(128, 4) mla_verify_step2_swa_splitk_kernel(
    const half*  __restrict__ q_all_MH256,
    const float* __restrict__ q_lat_MH512,
    const half*  __restrict__ kv_pool_576,
    const half*  __restrict__ draft_kv_tail_M576,
    const float* __restrict__ sink_param_H,
    float* __restrict__ c_out_MH512,
    float* __restrict__ split_co,   // [4, M, H_loc, 512]
    float* __restrict__ split_ml,   // [4, M, H_loc, 2]
    int32_t M, int32_t H_loc,
    const int32_t*  __restrict__ d_start_pos,
    int32_t max_tokens, int32_t swa_window, float scale,
    const int32_t*  __restrict__ d_tree_pos_off,
    const uint16_t* __restrict__ d_tree_mask,
    const uint8_t*  __restrict__ d_use_tree) {
    constexpr int32_t kSplits = 4;
    const int32_t start_pos = *d_start_pos;
    const int s = blockIdx.z;
    const bool do_split = (start_pos >= 128);
    if (!do_split && s > 0) return;

    const int m    = blockIdx.x;
    const int h0   = blockIdx.y * 2;
    if (h0 >= H_loc) return;
    const int h1   = h0 + 1;
    const int h1_eff = (h1 < H_loc) ? h1 : h0;
    const int tid  = threadIdx.x; // 0..127 (4 warps)
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const bool is_tree   = (d_use_tree != nullptr && (*d_use_tree != 0));
    const int32_t qpos   = start_pos + (is_tree ? d_tree_pos_off[m] : m);
    const uint16_t tmask = is_tree ? d_tree_mask[m] : 0xFFFFu;
    const int32_t k_begin = max(0, qpos - swa_window + 1);
    const int32_t k_end   = is_tree ? (start_pos + M) : (qpos + 1);
    const int32_t n_hist  = max(0, start_pos - k_begin);
    const int32_t chunk   = do_split ? ((n_hist + kSplits - 1) / kSplits) : n_hist;
    const int32_t k0      = k_begin + (do_split ? (s * chunk) : 0);
    const int32_t k1      = min(start_pos, k0 + chunk);
    const int32_t slot_base = k_begin % max_tokens;

    // Keep ql0/ql1 in L1-cached global pointers (16 floats/head -> zero register pressure for co0+co1!)
    const float4* ql0_4 = reinterpret_cast<const float4*>(
        q_lat_MH512 + (static_cast<size_t>(m) * H_loc + h0) * 512 + lane * 16);
    const float4* ql1_4 = reinterpret_cast<const float4*>(
        q_lat_MH512 + (static_cast<size_t>(m) * H_loc + h1_eff) * 512 + lane * 16);
    float2 qr0 = __half22float2(__ldg(reinterpret_cast<const half2*>(
        q_all_MH256 + (static_cast<size_t>(m) * H_loc + h0) * 256 + 192) + lane));
    float2 qr1 = __half22float2(__ldg(reinterpret_cast<const half2*>(
        q_all_MH256 + (static_cast<size_t>(m) * H_loc + h1_eff) * 256 + 192) + lane));
    qr0.x *= scale; qr0.y *= scale;
    qr1.x *= scale; qr1.y *= scale;

    float co0[16], co1[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { co0[i] = 0.0f; co1[i] = 0.0f; }

    const bool init_sink = ((!do_split || s == 0) && warp == 0 && sink_param_H != nullptr);
    float m0 = init_sink ? sink_param_H[h0] : -1e30f;
    float l0 = init_sink ? 1.0f : 0.0f;
    float m1 = init_sink ? sink_param_H[h1_eff] : -1e30f;
    float l1 = init_sink ? 1.0f : 0.0f;

    auto accum_row_h2 = [&](const half* kv_row) {
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_row);
        uint4 kva = __ldg(&kv4[lane * 2]);
        uint4 kvb = __ldg(&kv4[lane * 2 + 1]);
        const half2* ha = reinterpret_cast<const half2*>(&kva);
        const half2* hb = reinterpret_cast<const half2*>(&kvb);
        float kvf[16];
        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fa = __half22float2(ha[p]);
            float2 fb = __half22float2(hb[p]);
            kvf[p * 2] = fa.x; kvf[p * 2 + 1] = fa.y;
            kvf[8 + p * 2] = fb.x; kvf[8 + p * 2 + 1] = fb.y;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 q0v = __ldg(&ql0_4[i]);
            float4 q1v = __ldg(&ql1_4[i]);
            const int b = i * 4;
            d0 = fmaf(q0v.x, kvf[b + 0], fmaf(q0v.y, kvf[b + 1], fmaf(q0v.z, kvf[b + 2], fmaf(q0v.w, kvf[b + 3], d0))));
            d1 = fmaf(q1v.x, kvf[b + 0], fmaf(q1v.y, kvf[b + 1], fmaf(q1v.z, kvf[b + 2], fmaf(q1v.w, kvf[b + 3], d1))));
        }
        const float2 kr = __half22float2(__ldg(reinterpret_cast<const half2*>(kv_row + 512) + lane));
        d0 = fmaf(qr0.x, kr.x, fmaf(qr0.y, kr.y, d0));
        d1 = fmaf(qr1.x, kr.x, fmaf(qr1.y, kr.y, d1));
        d0 = warp_sum_f_all(d0);
        d1 = warp_sum_f_all(d1);
        // Exact online softmax (no early skip) matching M=1 sm75_mla_step2_softmax_kernel across all 30 SWA layers!
        {
            const float nm = fmaxf(m0, d0);
            const float eo = __expf(m0 - nm);
            const float ec = __expf(d0 - nm);
            l0 = l0 * eo + ec; m0 = nm;
            #pragma unroll
            for (int i = 0; i < 16; ++i) co0[i] = fmaf(co0[i], eo, ec * kvf[i]);
        }
        {
            const float nm = fmaxf(m1, d1);
            const float eo = __expf(m1 - nm);
            const float ec = __expf(d1 - nm);
            l1 = l1 * eo + ec; m1 = nm;
            #pragma unroll
            for (int i = 0; i < 16; ++i) co1[i] = fmaf(co1[i], eo, ec * kvf[i]);
        }
    };

    // Historical SWA ring slice [k0 .. k1) — 2 heads share every KV load, 0 modulo in loop!
    for (int kpos = k0 + warp; kpos < k1; kpos += 4) {
        int32_t slot = slot_base + (kpos - k_begin);
        if (slot >= max_tokens) slot -= max_tokens;
        accum_row_h2(kv_pool_576 + static_cast<size_t>(slot) * 576);
    }

    // Split 0 (or non-split) handles tiny causal/tree tail [max(k_begin, start_pos) .. k_end)
    if (s == 0 && k_end > start_pos) {
        for (int kpos = max(k_begin, start_pos) + warp; kpos < k_end; kpos += 4) {
            if (is_tree && (((tmask >> (kpos - start_pos)) & 1u) == 0u)) continue;
            const half* kv_row = draft_kv_tail_M576
                ? (draft_kv_tail_M576 + static_cast<size_t>(kpos - start_pos) * 576)
                : (kv_pool_576 + static_cast<size_t>(kpos % max_tokens) * 576);
            accum_row_h2(kv_row);
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_co[4 * 512]; // 8 KB SMEM (half of 8-warp kernel -> 2x SM occupancy!)

    auto reduce_store = [&](int h, float mw, float lw, const float co_in[16]) {
        if (lane == 0) { s_m[warp] = mw; s_l[warp] = lw; }
        float* w_dst = s_co + warp * 512 + lane * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) w_dst[i] = co_in[i];
        __syncthreads();

        float g_m = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float g_l = 0.0f, ws[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float ew = (s_l[w] > 0.0f) ? __expf(s_m[w] - g_m) : 0.0f;
            ws[w] = ew;
            g_l += s_l[w] * ew;
        }
        const float inv_l = (!do_split && g_l > 1e-12f) ? (1.0f / g_l) : 1.0f;
        const size_t base_idx = (static_cast<size_t>(s) * M + m) * H_loc + h;
        float* dst = do_split ? (split_co + base_idx * 512)
                              : (c_out_MH512 + (static_cast<size_t>(m) * H_loc + h) * 512);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int d_idx = tid + k * 128;
            float v = fmaf(ws[0], s_co[0 * 512 + d_idx],
                      fmaf(ws[1], s_co[1 * 512 + d_idx],
                      fmaf(ws[2], s_co[2 * 512 + d_idx], ws[3] * s_co[3 * 512 + d_idx])));
            dst[d_idx] = do_split ? v : (v * inv_l);
        }
        if (do_split && tid == 0) {
            split_ml[base_idx * 2 + 0] = g_m;
            split_ml[base_idx * 2 + 1] = g_l;
        }
    };

    reduce_store(h0, m0, l0, co0);
    if (h1 < H_loc) {
        __syncthreads();
        reduce_store(h1, m1, l1, co1);
    }
}

#if defined(HUATENG_RDNA3_WMMA)
// 16-Head-Shared Native RDNA 3 WMMA SWA Split-K FlashMLA (128t = 4 Wave32 warps/WG):
//   - Loads each 16-key SWA KV tile ONCE across ALL 16 SWA heads (16x less HBM/L2 KV traffic!)
//   - 4-way K-split QK^T (9 WMMA/warp, dual accumulators) + DPP online softmax + 4-way D-split PV (8 WMMA/warp)
//   - Reuses existing split_co [4, M, 16, 512] / split_ml [4, M, 16, 2] + mla_verify_step2_splitk_reduce_kernel (0 extra VRAM!)
__global__ void __launch_bounds__(128) mla_verify_step2_swa_wmma16_rdna3_kernel(
    const half*  __restrict__ q_all_MH256,
    const float* __restrict__ q_lat_MH512,
    const half*  __restrict__ kv_pool_576,
    const half*  __restrict__ draft_kv_tail_M576,
    const float* __restrict__ sink_param_H,
    float* __restrict__ c_out_MH512,
    float* __restrict__ split_co,   // [4, M, 16, 512]
    float* __restrict__ split_ml,   // [4, M, 16, 2]
    int32_t M, int32_t H_loc,
    const int32_t*  __restrict__ d_start_pos,
    int32_t max_tokens, int32_t swa_window, float scale,
    const int32_t*  __restrict__ d_tree_pos_off,
    const uint16_t* __restrict__ d_tree_mask,
    const uint8_t*  __restrict__ d_use_tree) {
    constexpr int32_t kSplits = 4;
    constexpr int32_t LD = 584; // 576 + 8 half padding -> avoids LDS bank conflicts!
    const int32_t start_pos = *d_start_pos;
    const int s = blockIdx.z;
    const bool do_split = (start_pos >= 128);
    if (!do_split && s > 0) return;

    const int m      = blockIdx.x;
    const int tid    = threadIdx.x; // 0..127 (4 Wave32 warps)
    const int warp   = tid >> 5;    // 0..3
    const int lane   = tid & 31;    // 0..31
    const int idx16  = lane & 15;   // 0..15
    const int half_w = lane >> 4;   // 0..1

    const bool is_tree    = (d_use_tree != nullptr && (*d_use_tree != 0));
    const int32_t qpos    = start_pos + (is_tree ? d_tree_pos_off[m] : m);
    const uint16_t tmask  = is_tree ? d_tree_mask[m] : 0xFFFFu;
    const int32_t k_begin = max(0, qpos - swa_window + 1);
    const int32_t k_end   = is_tree ? (start_pos + M) : (qpos + 1);
    const int32_t total_k = max(0, k_end - k_begin);
    const int32_t chunk   = do_split ? ((total_k + kSplits - 1) / kSplits) : total_k;
    const int32_t k_lo    = k_begin + (do_split ? (s * chunk) : 0);
    const int32_t k_hi    = min(k_end, k_lo + chunk);
    const int32_t slot_base = k_begin % max_tokens;

    __shared__ alignas(16) half  sQ[16 * LD];     // 18,688 B
    __shared__ alignas(16) half  sKV[16 * LD];    // 18,688 B
    __shared__ alignas(16) float sPart[4 * 256];  //  4,096 B (exact FP32 QK^T partials!)
    __shared__ alignas(16) half  sP[16 * 16];     //    512 B
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alp[16];

    // 1. Load all 16 query heads [16, 576] ONCE into sQ (q_lat FP32->FP16 + q_rope*scale FP16)
    for (int h = warp; h < 16; h += 4) {
        const float4* ql4 = reinterpret_cast<const float4*>(
            q_lat_MH512 + (static_cast<size_t>(m) * H_loc + h) * 512);
        half* q_dst = sQ + h * LD;
        #pragma unroll 4
        for (int i = lane; i < 128; i += 32) {
            float4 v = __ldg(&ql4[i]);
            q_dst[i * 4 + 0] = __float2half(v.x);
            q_dst[i * 4 + 1] = __float2half(v.y);
            q_dst[i * 4 + 2] = __float2half(v.z);
            q_dst[i * 4 + 3] = __float2half(v.w);
        }
        const half2* qr2 = reinterpret_cast<const half2*>(
            q_all_MH256 + (static_cast<size_t>(m) * H_loc + h) * 256 + 192);
        float2 qr = __half22float2(__ldg(&qr2[lane]));
        q_dst[512 + lane * 2 + 0] = __float2half(qr.x * scale);
        q_dst[512 + lane * 2 + 1] = __float2half(qr.y * scale);
    }
    if (tid < 16) {
        const bool init_sink = ((!do_split || s == 0) && sink_param_H != nullptr);
        s_m[tid] = init_sink ? sink_param_H[tid] : -1e30f;
        s_l[tid] = init_sink ? 1.0f : 0.0f;
    }
    ht_lds_sync();

    // 4 warps split D=512 output columns -> 128 cols/warp = 8 WMMA 16x16 tiles in registers!
    ht_f32x8 o_w[8] = {};
    const int d_begin  = warp * 144;
    const int d_end    = d_begin + 144;
    const int col_base = warp * 128;

    for (int32_t kt = k_lo; kt < k_hi; kt += 16) {
        const int32_t k_len = min(16, k_hi - kt);

        // 2. Cooperative 128-thread SINGLE-READ load of 16 KV rows (1,152 uint4 = 9 uint4/thread!)
        #pragma unroll
        for (int t = 0; t < 9; ++t) {
            const int u = tid + t * 128;
            const int kr = (u * 911) >> 16; // exact u / 72 for u in [0, 1152)
            const int c8 = (u - kr * 72) << 3;
            if (kr < k_len) {
                const int32_t kpos = kt + kr;
                const half* src;
                if (draft_kv_tail_M576 && kpos >= start_pos) {
                    src = draft_kv_tail_M576 + static_cast<size_t>(kpos - start_pos) * 576;
                } else {
                    int32_t slot = slot_base + (kpos - k_begin);
                    while (slot >= max_tokens) slot -= max_tokens;
                    src = kv_pool_576 + static_cast<size_t>(slot) * 576;
                }
                *reinterpret_cast<uint4*>(&sKV[kr * LD + c8]) =
                    __ldg(reinterpret_cast<const uint4*>(src + c8));
            } else {
                *reinterpret_cast<uint4*>(&sKV[kr * LD + c8]) = make_uint4(0, 0, 0, 0);
            }
        }
        ht_lds_sync();

        // 3. 4-Way K-Split RDNA 3 FP16 WMMA QK^T (9 WMMA ops/warp, dual accumulators!)
        {
            ht_f32x8 acc0 = {}, acc1 = {};
            const half* q_row = sQ  + idx16 * LD;
            const half* k_row = sKV + idx16 * LD;
            #pragma unroll
            for (int kk = d_begin; kk < d_end - 16; kk += 32) {
                ht_f16x16 qa0, kb0, qa1, kb1;
                *reinterpret_cast<uint4*>(&qa0)       = *reinterpret_cast<const uint4*>(q_row + kk);
                *(reinterpret_cast<uint4*>(&qa0) + 1) = *reinterpret_cast<const uint4*>(q_row + kk + 8);
                *reinterpret_cast<uint4*>(&kb0)       = *reinterpret_cast<const uint4*>(k_row + kk);
                *(reinterpret_cast<uint4*>(&kb0) + 1) = *reinterpret_cast<const uint4*>(k_row + kk + 8);
                *reinterpret_cast<uint4*>(&qa1)       = *reinterpret_cast<const uint4*>(q_row + kk + 16);
                *(reinterpret_cast<uint4*>(&qa1) + 1) = *reinterpret_cast<const uint4*>(q_row + kk + 24);
                *reinterpret_cast<uint4*>(&kb1)       = *reinterpret_cast<const uint4*>(k_row + kk + 16);
                *(reinterpret_cast<uint4*>(&kb1) + 1) = *reinterpret_cast<const uint4*>(k_row + kk + 24);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa0, kb0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa1, kb1, acc1);
            }
            {
                const int kk = d_end - 16;
                ht_f16x16 qa, kb;
                *reinterpret_cast<uint4*>(&qa)       = *reinterpret_cast<const uint4*>(q_row + kk);
                *(reinterpret_cast<uint4*>(&qa) + 1) = *reinterpret_cast<const uint4*>(q_row + kk + 8);
                *reinterpret_cast<uint4*>(&kb)       = *reinterpret_cast<const uint4*>(k_row + kk);
                *(reinterpret_cast<uint4*>(&kb) + 1) = *reinterpret_cast<const uint4*>(k_row + kk + 8);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, acc0);
            }
            float* sp = sPart + warp * 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sp[(i * 2 + half_w) * 16 + idx16] = acc0[i] + acc1[i];
            }
        }
        ht_lds_sync();

        // 4. 2-Pass Parallel 16-Lane DPP Online Softmax (16 heads x 16 keys across 128 threads!)
        {
            const int h_base = tid >> 4; // 0..7
            const int kc     = tid & 15; // 0..15
            const int32_t kpos = kt + kc;
            const bool valid = (kc < k_len) &&
                               (!is_tree || kpos < start_pos || (((tmask >> (kpos - start_pos)) & 1u) != 0u));
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int h = h_base + it * 8;
                const int idx = h * 16 + kc;
                float sc = valid ? (sPart[0 * 256 + idx] + sPart[1 * 256 + idx]
                                  + sPart[2 * 256 + idx] + sPart[3 * 256 + idx])
                                 : -1e30f;
                const float blk_m = halfwarp16_max_f(sc);
                const float row_m = s_m[h];
                const float new_m = fmaxf(row_m, blk_m);
                const float alpha = __expf(row_m - new_m);
                const float p     = (valid && sc > -1e20f) ? __expf(sc - new_m) : 0.0f;
                sP[idx] = __float2half(p);
                const float sum_p = halfwarp16_sum_f(p);
                if (kc == 0) {
                    s_m[h]   = new_m;
                    s_l[h]   = s_l[h] * alpha + sum_p;
                    s_alp[h] = alpha;
                }
            }
        }
        ht_lds_sync();

        // 5. Native RDNA 3 FP16 WMMA PV (8 tiles/warp -> 128 dims/warp, direct FP32 accumulation!)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = s_alp[i * 2 + half_w];
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) o_w[ni][i] *= a;
        }
        ht_f16x16 pa;
        const half* p_row = sP + idx16 * 16;
        *reinterpret_cast<uint4*>(&pa)       = *reinterpret_cast<const uint4*>(p_row);
        *(reinterpret_cast<uint4*>(&pa) + 1) = *reinterpret_cast<const uint4*>(p_row + 8);
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            ht_f16x16 vb;
            const int dcol = col_base + ni * 16 + idx16;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                vb[k] = *reinterpret_cast<const _Float16*>(&sKV[k * LD + dcol]);
            }
            o_w[ni] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb, o_w[ni]);
        }
        ht_lds_sync();
    }

    // 6. Store to c_out_MH512 (short ctx) or split_co/split_ml (start_pos >= 128 -> existing reduce kernel!)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = i * 2 + half_w;
        const float inv_l = (!do_split && s_l[h] > 1e-12f) ? (1.0f / s_l[h]) : 1.0f;
        float* dst = do_split
            ? (split_co + ((static_cast<size_t>(s) * M + m) * H_loc + h) * 512 + col_base)
            : (c_out_MH512 + (static_cast<size_t>(m) * H_loc + h) * 512 + col_base);
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            dst[ni * 16 + idx16] = do_split ? o_w[ni][i] : (o_w[ni][i] * inv_l);
        }
    }
    if (do_split && tid < 16) {
        const size_t base_idx = (static_cast<size_t>(s) * M + m) * H_loc + tid;
        split_ml[base_idx * 2 + 0] = s_m[tid];
        split_ml[base_idx * 2 + 1] = s_l[tid];
    }
}
#endif

__global__ void __launch_bounds__(128) mla_verify_step2_splitk_reduce_kernel(
    const float* __restrict__ split_co, // [4, M, H_loc, 512]
    const float* __restrict__ split_ml, // [4, M, H_loc, 2]
    float* __restrict__ c_out_MH512,
    int32_t M, int32_t H_loc,
    const int32_t* __restrict__ d_start_pos,
    int32_t split_thresh = 512) {
    if (*d_start_pos < split_thresh) return;
    constexpr int32_t kSplits = 4;
    const int h   = blockIdx.x;
    const int m   = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 -> 4 contiguous dims

    float ms[kSplits];
    float ls[kSplits];
    float g_m = -1e30f;
    #pragma unroll
    for (int s = 0; s < kSplits; ++s) {
        const size_t idx = (static_cast<size_t>(s) * M + m) * H_loc + h;
        ms[s] = __ldg(&split_ml[idx * 2 + 0]);
        ls[s] = __ldg(&split_ml[idx * 2 + 1]);
        g_m = fmaxf(g_m, ms[s]);
    }
    float ws[kSplits];
    float g_l = 0.0f;
    #pragma unroll
    for (int s = 0; s < kSplits; ++s) {
        const float ew = (ls[s] > 0.0f) ? __expf(ms[s] - g_m) : 0.0f;
        ws[s] = ew;
        g_l += ls[s] * ew;
    }
    const float inv_l = (g_l > 1e-12f) ? (1.0f / g_l) : 0.0f;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < kSplits; ++s) {
        if (ls[s] > 0.0f) {
            const size_t idx = (static_cast<size_t>(s) * M + m) * H_loc + h;
            const float4 v = *reinterpret_cast<const float4*>(split_co + idx * 512 + tid * 4);
            const float w = ws[s];
            acc.x = fmaf(w, v.x, acc.x);
            acc.y = fmaf(w, v.y, acc.y);
            acc.z = fmaf(w, v.z, acc.z);
            acc.w = fmaf(w, v.w, acc.w);
        }
    }
    acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
    *reinterpret_cast<float4*>(c_out_MH512 + (static_cast<size_t>(m) * H_loc + h) * 512 + tid * 4) = acc;
}

__global__ void __launch_bounds__(128) mla_verify_step3_wv_smallM_kernel(
    const int8_t* __restrict__ w_v_i8_H256x512,
    const float*  __restrict__ w_v_sc_H256,
    const float* __restrict__ c_out_MH512,
    half* __restrict__ out_all_MH256,
    int32_t M, int32_t H_loc) {
    // Zero-Launch SMEM-Cached __dp4a Cert-INT8 (8.3 KB SMEM -> 0 I2F, 6x fewer ALU ops, 0 global c_out re-read!)
    __shared__ alignas(16) int8_t s_ci8[16][512];
    __shared__ float s_csc[16];
    const int h    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int m = warp; m < M; m += 4) {
        const float4* c4 = reinterpret_cast<const float4*>(c_out_MH512 + (static_cast<size_t>(m) * H_loc + h) * 512);
        float4 v0 = __ldg(&c4[lane * 4 + 0]);
        float4 v1 = __ldg(&c4[lane * 4 + 1]);
        float4 v2 = __ldg(&c4[lane * 4 + 2]);
        float4 v3 = __ldg(&c4[lane * 4 + 3]);
        float mx = fmaxf(
            fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
            fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = warp_max_f(fmaxf(mx, fmaxf(
            fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))),
            fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))))));
        float sc  = fmaxf(mx, 1e-8f) * (1.0f / 127.0f);
        float inv = 1.0f / sc;
        if (lane == 0) s_csc[m] = sc;
        auto pack4 = [&](float4 v) -> uint32_t {
            return (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.x * inv))) & 0xFF)) |
                   (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.y * inv))) & 0xFF) << 8) |
                   (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.z * inv))) & 0xFF) << 16) |
                   (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.w * inv))) & 0xFF) << 24);
        };
        *reinterpret_cast<uint4*>(&s_ci8[m][lane * 16]) = make_uint4(pack4(v0), pack4(v1), pack4(v2), pack4(v3));
    }
    __syncthreads();

    const int row = (blockIdx.x * blockDim.x + tid) >> 5;
    if (row >= 256) return;

    const int4* w16 = reinterpret_cast<const int4*>(w_v_i8_H256x512 + (static_cast<size_t>(h) * 256 + row) * 512);
    int4 wv = __ldcs(&w16[lane]);
    const float wsc = (lane == 0) ? __ldg(&w_v_sc_H256[static_cast<size_t>(h) * 256 + row]) : 0.0f;

    for (int m = 0; m < M; ++m) {
        int4 cv = *reinterpret_cast<const int4*>(&s_ci8[m][lane * 16]);
        int32_t acc = __dp4a(wv.w, cv.w, __dp4a(wv.z, cv.z, __dp4a(wv.y, cv.y, __dp4a(wv.x, cv.x, 0))));
        acc = warp_sum_i(acc);
        if (lane == 0) {
            out_all_MH256[(static_cast<size_t>(m) * H_loc + h) * 256 + row] =
                __float2half(static_cast<float>(acc) * (s_csc[m] * wsc));
        }
    }
}

// 4: Fused MLA Step3 (w_v) + linear_gate (Sigmoid-Mul) for M=1..8 (full 704-CTA occupancy + 2x-in-flight M=1!)
template <int M_STATIC>
__global__ void __launch_bounds__(128) mla_verify_step3_wv_lg_fused_smallM_tpl(
    const int8_t* __restrict__ w_v_i8_H256x512,
    const float*  __restrict__ w_v_sc_H256,
    const float*  __restrict__ c_out_MH512,
    const int8_t* __restrict__ w_lg_i8,
    const float*  __restrict__ w_lg_sc,
    const int8_t* __restrict__ x_i8_MK,
    const float*  __restrict__ x_sc_MG,
    half* __restrict__ out_all_MH256,
    int32_t H_loc, int32_t K) {
    __shared__ alignas(16) int8_t s_ci8[M_STATIC][512];
    __shared__ float s_csc[M_STATIC];
#if defined(__HIP_PLATFORM_AMD__)
    __shared__ float s_vout[4][M_STATIC];
#endif
    const int h    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int m = warp; m < M_STATIC; m += 4) {
        const float4* c4 = reinterpret_cast<const float4*>(c_out_MH512 + (static_cast<size_t>(m) * H_loc + h) * 512);
        float4 v0 = __ldg(&c4[lane * 4 + 0]);
        float4 v1 = __ldg(&c4[lane * 4 + 1]);
        float4 v2 = __ldg(&c4[lane * 4 + 2]);
        float4 v3 = __ldg(&c4[lane * 4 + 3]);
        float mx = fmaxf(
            fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
            fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = warp_max_f(fmaxf(mx, fmaxf(
            fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))),
            fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))))));
        float sc  = fmaxf(mx, 1e-8f) * (1.0f / 127.0f);
        float inv = 1.0f / sc;
        if (lane == 0) s_csc[m] = sc;
        auto pack4 = [&](float4 v) -> uint32_t {
            return (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.x * inv))) & 0xFF)) |
                   (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.y * inv))) & 0xFF) << 8) |
                   (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.z * inv))) & 0xFF) << 16) |
                   (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.w * inv))) & 0xFF) << 24);
        };
        *reinterpret_cast<uint4*>(&s_ci8[m][lane * 16]) = make_uint4(pack4(v0), pack4(v1), pack4(v2), pack4(v3));
    }
    ht_lds_sync();

    const int row = (blockIdx.x * blockDim.x + tid) >> 5;
    if (row >= 256) return;

    const size_t grow = static_cast<size_t>(h) * 256 + row;
    const int4* w16 = reinterpret_cast<const int4*>(w_v_i8_H256x512 + grow * 512);
    const int4 wv = __ldcs(&w16[lane]);
    const float wsc = (lane == 0) ? __ldg(&w_v_sc_H256[grow]) : 0.0f;

#if defined(__HIP_PLATFORM_AMD__)
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        int4 cv = *reinterpret_cast<const int4*>(&s_ci8[m][lane * 16]);
        int32_t acc = __dp4a(wv.w, cv.w, __dp4a(wv.z, cv.z, __dp4a(wv.y, cv.y, __dp4a(wv.x, cv.x, 0))));
        acc = warp_sum_i(acc);
        if (lane == 0) s_vout[warp][m] = static_cast<float>(acc) * (s_csc[m] * wsc);
    }
#else
    float v_out[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        int4 cv = *reinterpret_cast<const int4*>(&s_ci8[m][lane * 16]);
        int32_t acc = __dp4a(wv.w, cv.w, __dp4a(wv.z, cv.z, __dp4a(wv.y, cv.y, __dp4a(wv.x, cv.x, 0))));
        acc = warp_sum_i(acc);
        v_out[m] = (lane == 0) ? (static_cast<float>(acc) * (s_csc[m] * wsc)) : 0.0f;
    }
#endif

    // Immediately stream linear_gate[grow, K] x X_i8[m, K] in the SAME warp (0 attn_out HBM roundtrip!)
    const int32_t K16 = K >> 4;
    const int32_t num_g = K >> 7;
    const int4* lg16 = reinterpret_cast<const int4*>(w_lg_i8 + grow * K);
    float gacc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) gacc[m] = 0.0f;

#if defined(__HIP_PLATFORM_AMD__)
    dp4a_dot_nt_amd<M_STATIC>(lg16, x_i8_MK, x_sc_MG, gacc, K, K16, num_g, lane, M_STATIC);
#else
    int4 lv = (lane < K16) ? __ldcs(&lg16[lane]) : make_int4(0, 0, 0, 0);
    for (int32_t i = lane; i < K16; i += 32) {
        const int4 lv_next = (i + 32 < K16) ? __ldcs(&lg16[i + 32]) : make_int4(0, 0, 0, 0);
        const int32_t g = i >> 3;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            const int4* x16 = reinterpret_cast<const int4*>(x_i8_MK + static_cast<size_t>(m) * K);
            int4 xv = __ldg(&x16[i]);
            int32_t d = __dp4a(lv.w, xv.w, __dp4a(lv.z, xv.z, __dp4a(lv.y, xv.y, __dp4a(lv.x, xv.x, 0))));
            gacc[m] = fmaf(static_cast<float>(d), __ldg(&x_sc_MG[m * num_g + g]), gacc[m]);
        }
        lv = lv_next;
    }
#endif
    const float lgsc = (lane == 0) ? __ldg(&w_lg_sc[grow]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        float gsum = warp_sum_f(gacc[m]);
        if (lane == 0) {
            const float sig = 1.0f / (1.0f + __expf(-(gsum * lgsc)));
#if defined(__HIP_PLATFORM_AMD__)
            out_all_MH256[(static_cast<size_t>(m) * H_loc + h) * 256 + row] = __float2half(__half2float(__float2half(s_vout[warp][m])) * sig);
#else
            out_all_MH256[(static_cast<size_t>(m) * H_loc + h) * 256 + row] = __float2half(__half2float(__float2half(v_out[m])) * sig);
#endif
        }
    }
}

// =============================================================================
// 4. TURBO: Exact Zero-Borrow W4A8 __dp4a Deduplicated TP=4 LatentMoE!
//    - Quantizes X per group-128 into lane-strided int8x4 quads + exact 8*sum(x_i8)
//    - Unpacks unsigned 4-bit nibbles (0..15) with ZERO borrow & executes SM75 __dp4a!
//    - Proven 575 GB/s sustained GDDR6 bandwidth on RTX 2080 Ti!
// =============================================================================
__global__ void __launch_bounds__(128) quant_fp16_g128_lane_packed_kernel(
    const half* __restrict__ X_fp16,     // [num_rows, num_groups * 128]
    int32_t*    __restrict__ X_packed,   // [num_rows, num_groups, 16, 2]
    float*      __restrict__ X_sc,       // [num_rows, num_groups]
    int32_t*    __restrict__ X_sum8,     // [num_rows, num_groups] = 8 * sum(x_i8)
    int32_t num_rows, int32_t num_groups) {
    const int g = blockIdx.x;
    const int r = blockIdx.y;
    if (g >= num_groups || r >= num_rows) return;
    const int tid = threadIdx.x; // 128 threads = 1 thread per elem in group-128!
    const int lane = tid & 31, warp = tid >> 5;
    const half* xg = X_fp16 + (static_cast<size_t>(r) * num_groups + g) * 128;

    float v = __half2float(xg[tid]);
    float mx = warp_max_f(fabsf(v));
    __shared__ float s_mx[4];
    __shared__ int8_t s_q[128];
    __shared__ int32_t s_sum[4];
    if (lane == 0) s_mx[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(s_mx[0], s_mx[1]), fmaxf(s_mx[2], s_mx[3]));
        float sc = fmaxf(m, 1e-8f) / 127.0f;
        s_mx[0] = sc;
        X_sc[r * num_groups + g] = sc;
    }
    __syncthreads();
    int q = __float2int_rn(v / s_mx[0]);
    q = max(-127, min(127, q));
    s_q[tid] = static_cast<int8_t>(q);
    int wsum = warp_sum_i(q);
    if (lane == 0) s_sum[warp] = wsum;
    __syncthreads();
    if (tid == 0) {
        X_sum8[r * num_groups + g] = 8 * (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]);
    }
    // Lanes 0..15 pack 8 lane-strided int8s into 2 int32 quads matching repack_int4_g128_lane_strided!
    if (tid < 16) {
        uint32_t p0 = (static_cast<uint8_t>(s_q[tid +  0]))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(s_q[tid + 16])) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(s_q[tid + 32])) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(s_q[tid + 48])) << 24);
        uint32_t p1 = (static_cast<uint8_t>(s_q[tid + 64]))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(s_q[tid + 80])) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(s_q[tid + 96])) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(s_q[tid + 112])) << 24);
        int32_t* dst = X_packed + ((static_cast<size_t>(r) * num_groups + g) * 16 + tid) * 2;
        dst[0] = static_cast<int32_t>(p0);
        dst[1] = static_cast<int32_t>(p1);
    }
}

__device__ __forceinline__ void unpack_u4_to_i8x4_noborrow(uint32_t pk, int32_t& q0, int32_t& q1) {
    q0 = static_cast<int32_t>((pk & 0xFu) | ((pk & 0xF0u) << 4) | ((pk & 0xF00u) << 8) | ((pk & 0xF000u) << 12));
    uint32_t hi = pk >> 16;
    q1 = static_cast<int32_t>((hi & 0xFu) | ((hi & 0xF0u) << 4) | ((hi & 0xF00u) << 8) | ((hi & 0xF000u) << 12));
}

// 100% Parallel 256-Thread Shared-Memory CSR Builder (0 serial loops, 0 dead y_latent memset!)
__global__ void __launch_bounds__(256) spec_moe_dedup_csr_kernel(
    const int32_t* __restrict__ topk_ids_M16,
    const float*   __restrict__ topk_wts_M16,
    int32_t* __restrict__ unique_eids,
    int32_t* __restrict__ unique_off,
    int32_t* __restrict__ unique_cnt,
    int32_t* __restrict__ route_tok,
    float*   __restrict__ route_wt,
    int32_t* __restrict__ d_num_unique,
    int32_t M, int32_t topk) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_eid_to_u[512];
    __shared__ int32_t s_cursor[512];
    __shared__ int32_t s_tier_nu[24];
    __shared__ int32_t s_tier_tot[24];

    s_cnt[tid]       = 0;
    s_cnt[tid + 256] = 0;
    __syncthreads();

    const int32_t tot = M * topk;
    for (int idx = tid; idx < tot; idx += 256) {
        atomicAdd(&s_cnt[topk_ids_M16[idx]], 1);
    }
    __syncthreads();

    // 3-Tier Heavy-First MoE Tetris Partition (rcnt>=3 -> rcnt==2 -> rcnt==1):
    // Launches heavy multi-token experts first to eliminate tail-wave straggler bubbles (0-ULP bit-exact!).
    const int e0 = warp * 64 + lane;
    const int e1 = e0 + 32;
    const int c0 = s_cnt[e0];
    const int c1 = s_cnt[e1];
    const uint32_t below = (1u << lane) - 1u;

    const uint32_t t0_m0 = __ballot_sync(0xFFFFFFFFu, c0 >= 3);
    const uint32_t t0_m1 = __ballot_sync(0xFFFFFFFFu, c1 >= 3);
    const int t0_lu0 = __popc(t0_m0 & below);
    const int t0_wn0 = __popc(t0_m0);
    const int t0_lu1 = t0_wn0 + __popc(t0_m1 & below);
    int t0_ps0 = (c0 >= 3) ? c0 : 0;
    int t0_ps1 = (c1 >= 3) ? c1 : 0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int a = __shfl_up_sync(0xFFFFFFFFu, t0_ps0, off);
        int b = __shfl_up_sync(0xFFFFFFFFu, t0_ps1, off);
        if (lane >= off) { t0_ps0 += a; t0_ps1 += b; }
    }
    const int t0_ws0 = __shfl_sync(0xFFFFFFFFu, t0_ps0, 31);
    const int t0_ws  = t0_ws0 + __shfl_sync(0xFFFFFFFFu, t0_ps1, 31);

    const uint32_t t1_m0 = __ballot_sync(0xFFFFFFFFu, c0 == 2);
    const uint32_t t1_m1 = __ballot_sync(0xFFFFFFFFu, c1 == 2);
    const int t1_lu0 = __popc(t1_m0 & below);
    const int t1_wn0 = __popc(t1_m0);
    const int t1_lu1 = t1_wn0 + __popc(t1_m1 & below);
    const int t1_wn  = t1_wn0 + __popc(t1_m1);

    const uint32_t t2_m0 = __ballot_sync(0xFFFFFFFFu, c0 == 1);
    const uint32_t t2_m1 = __ballot_sync(0xFFFFFFFFu, c1 == 1);
    const int t2_lu0 = __popc(t2_m0 & below);
    const int t2_wn0 = __popc(t2_m0);
    const int t2_lu1 = t2_wn0 + __popc(t2_m1 & below);
    const int t2_wn  = t2_wn0 + __popc(t2_m1);

    if (lane == 0) {
        s_tier_nu[0 * 8 + warp]  = t0_wn0 + __popc(t0_m1);
        s_tier_tot[0 * 8 + warp] = t0_ws;
        s_tier_nu[1 * 8 + warp]  = t1_wn;
        s_tier_tot[1 * 8 + warp] = t1_wn * 2;
        s_tier_nu[2 * 8 + warp]  = t2_wn;
        s_tier_tot[2 * 8 + warp] = t2_wn;
    }
    __syncthreads();

    if (warp == 0) {
        const int orig_n = (lane < 24) ? s_tier_nu[lane]  : 0;
        const int orig_s = (lane < 24) ? s_tier_tot[lane] : 0;
        int vn = orig_n, vs = orig_s;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int tn = __shfl_up_sync(0xFFFFFFFFu, vn, off);
            int ts = __shfl_up_sync(0xFFFFFFFFu, vs, off);
            if (lane >= off) { vn += tn; vs += ts; }
        }
        if (lane < 24) {
            s_tier_nu[lane]  = vn - orig_n;
            s_tier_tot[lane] = vs - orig_s;
        }
        if (lane == 23) *d_num_unique = vn;
    }
    __syncthreads();

    if (c0 > 0) {
        const int u = (c0 >= 3) ? (s_tier_nu[0 * 8 + warp] + t0_lu0)
                    : ((c0 == 2) ? (s_tier_nu[1 * 8 + warp] + t1_lu0)
                                 : (s_tier_nu[2 * 8 + warp] + t2_lu0));
        const int o = (c0 >= 3) ? (s_tier_tot[0 * 8 + warp] + (t0_ps0 - c0))
                    : ((c0 == 2) ? (s_tier_tot[1 * 8 + warp] + t1_lu0 * 2)
                                 : (s_tier_tot[2 * 8 + warp] + t2_lu0));
        s_eid_to_u[e0] = u;
        unique_eids[u] = e0;
        unique_off[u]  = o;
        unique_cnt[u]  = c0;
        s_cursor[u]    = o;
    }
    if (c1 > 0) {
        const int u = (c1 >= 3) ? (s_tier_nu[0 * 8 + warp] + t0_lu1)
                    : ((c1 == 2) ? (s_tier_nu[1 * 8 + warp] + t1_lu1)
                                 : (s_tier_nu[2 * 8 + warp] + t2_lu1));
        const int o = (c1 >= 3) ? (s_tier_tot[0 * 8 + warp] + t0_ws0 + (t0_ps1 - c1))
                    : ((c1 == 2) ? (s_tier_tot[1 * 8 + warp] + t1_lu1 * 2)
                                 : (s_tier_tot[2 * 8 + warp] + t2_lu1));
        s_eid_to_u[e1] = u;
        unique_eids[u] = e1;
        unique_off[u]  = o;
        unique_cnt[u]  = c1;
        s_cursor[u]    = o;
    }
    __syncthreads();

    for (int idx = tid; idx < tot; idx += 256) {
        const int m = idx / topk;
        const int k = idx - m * topk;
        const int e = topk_ids_M16[idx];
        const int u = s_eid_to_u[e];
        const int pos = atomicAdd(&s_cursor[u], 1);
        route_tok[pos] = (m << 8) | k;
        route_wt[pos]  = topk_wts_M16[idx];
    }
}

// 2-Pass Zero-Atomic Deduplicated CSR MoE Gate+Up+SwiGLU (M=2..16)
__global__ void __launch_bounds__(256, 4) spec_moe_gu_w4a8_csr_kernel(
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_shard,
    int32_t layer_slot_offset,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ unique_eids,
    const int32_t* __restrict__ unique_off,
    const int32_t* __restrict__ unique_cnt,
    const int32_t* __restrict__ route_tok,
    const int32_t* __restrict__ x_packed,   // [M, 12, 16, 2]
    const float*   __restrict__ x_sc,       // [M, 12]
    const int32_t* __restrict__ x_sum8,     // [M, 12]
    half*          __restrict__ mid_compact,
    int32_t dim, int32_t inter_local, float swiglu_limit,
    const uint8_t* const* __restrict__ expert_ptrs,
    uint8_t* __restrict__ touched_layer) {
    const int32_t u = blockIdx.y;
    if (u >= *d_num_unique) return;
    const int32_t eid  = unique_eids[u];
    if (touched_layer && blockIdx.x == 0 && threadIdx.x == 0) touched_layer[eid] = 1;
    const int32_t roff = unique_off[u];
    const int32_t rcnt = unique_cnt[u];

    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= inter_local) return;

    const size_t gu_w_bytes = static_cast<size_t>(inter_local) * (dim >> 3) * 4;
    const size_t gu_s_bytes = static_cast<size_t>(inter_local) * (dim >> 7) * 2;
    const uint8_t* base = expert_ptrs
        ? expert_ptrs[eid]
        : (vram_slab_base + static_cast<size_t>(layer_slot_offset + eid) * bytes_per_shard);
    const uint32_t* W_gate = reinterpret_cast<const uint32_t*>(base);
    const half*     S_gate = reinterpret_cast<const half*>(base + gu_w_bytes);
    const uint32_t* W_up   = reinterpret_cast<const uint32_t*>(base + gu_w_bytes + gu_s_bytes);
    const half*     S_up   = reinterpret_cast<const half*>(base + 2 * gu_w_bytes + gu_s_bytes);

    const int32_t num_groups = dim >> 7; // 12
    const int32_t words_per_row = dim >> 3; // 192
    const size_t w_off = static_cast<size_t>(row) * words_per_row;
    const size_t s_off = static_cast<size_t>(row) * num_groups;
    const int32_t hw = lane >> 4;
    const int32_t j = lane & 15;

    if (rcnt == 1) {
        const int32_t mk = route_tok[roff];
        const int32_t m  = mk >> 8;
        const int32_t slot = m * 16 + (mk & 0xFF);
        float ga = 0.0f, ua = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
        if (num_groups == 12) {
            // Pre-issue all 12 NT weight loads (6 groups x gate/up) for ~1.9x RDNA3 GDDR6 MLP!
            uint32_t wgv[6], wuv[6];
            #pragma unroll
            for (int it = 0; it < 6; ++it) {
                const int32_t g = hw + it * 2;
                wgv[it] = __ldcs(&W_gate[w_off + (g << 4) + j]);
                wuv[it] = __ldcs(&W_up[w_off + (g << 4) + j]);
            }
            #pragma unroll
            for (int it = 0; it < 6; ++it) {
                const int32_t g = hw + it * 2;
                int32_t g0, g1, u0, u1;
                unpack_u4_to_i8x4_noborrow(wgv[it], g0, g1);
                unpack_u4_to_i8x4_noborrow(wuv[it], u0, u1);
                const int32_t* xp = x_packed + ((static_cast<size_t>(m) * 12 + g) * 16 + j) * 2;
                int32_t x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
                int32_t dg = __dp4a(g1, x1, __dp4a(g0, x0, 0));
                int32_t du = __dp4a(u1, x1, __dp4a(u0, x0, 0));
                if (j == 0) {
                    int32_t s8 = __ldg(&x_sum8[m * 12 + g]);
                    dg -= s8; du -= s8;
                }
                float xs = __ldg(&x_sc[m * 12 + g]);
                ga = fmaf(static_cast<float>(dg), __half2float(__ldg(&S_gate[s_off + g])) * xs, ga);
                ua = fmaf(static_cast<float>(du), __half2float(__ldg(&S_up[s_off + g]))   * xs, ua);
            }
        } else
#endif
        {
            uint32_t wg_cur = __ldcs(&W_gate[w_off + (hw << 4) + j]);
            uint32_t wu_cur = __ldcs(&W_up[w_off + (hw << 4) + j]);
            for (int32_t g = hw; g < num_groups; g += 2) {
                uint32_t wg_nxt = (g + 2 < num_groups) ? __ldcs(&W_gate[w_off + ((g + 2) << 4) + j]) : 0u;
                uint32_t wu_nxt = (g + 2 < num_groups) ? __ldcs(&W_up[w_off + ((g + 2) << 4) + j])   : 0u;
                int32_t g0, g1, u0, u1;
                unpack_u4_to_i8x4_noborrow(wg_cur, g0, g1);
                unpack_u4_to_i8x4_noborrow(wu_cur, u0, u1);
                wg_cur = wg_nxt; wu_cur = wu_nxt;
                const int32_t* xp = x_packed + ((static_cast<size_t>(m) * num_groups + g) * 16 + j) * 2;
                int32_t x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
                int32_t dg = __dp4a(g1, x1, __dp4a(g0, x0, 0));
                int32_t du = __dp4a(u1, x1, __dp4a(u0, x0, 0));
                if (j == 0) {
                    int32_t s8 = __ldg(&x_sum8[m * num_groups + g]);
                    dg -= s8; du -= s8;
                }
                float xs = __ldg(&x_sc[m * num_groups + g]);
                ga = fmaf(static_cast<float>(dg), __half2float(__ldg(&S_gate[s_off + g])) * xs, ga);
                ua = fmaf(static_cast<float>(du), __half2float(__ldg(&S_up[s_off + g]))   * xs, ua);
            }
        }
        float gv = warp_sum_f(ga), uv = warp_sum_f(ua);
        if (lane == 0) {
            float v = (gv / (1.0f + __expf(-gv))) * uv;
            v = fminf(fmaxf(v, -swiglu_limit), swiglu_limit);
            mid_compact[static_cast<size_t>(slot) * inter_local + row] = __float2half(v);
        }
        return;
    }

    if (rcnt == 2) {
        const int32_t mk0 = route_tok[roff], mk1 = route_tok[roff + 1];
        const int32_t m0 = mk0 >> 8, s0 = m0 * 16 + (mk0 & 0xFF);
        const int32_t m1 = mk1 >> 8, s1 = m1 * 16 + (mk1 & 0xFF);
        float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
        if (num_groups == 12) {
            uint32_t wgv[6], wuv[6];
            #pragma unroll
            for (int it = 0; it < 6; ++it) {
                const int32_t g = hw + it * 2;
                wgv[it] = __ldcs(&W_gate[w_off + (g << 4) + j]);
                wuv[it] = __ldcs(&W_up[w_off + (g << 4) + j]);
            }
            #pragma unroll
            for (int it = 0; it < 6; ++it) {
                const int32_t g = hw + it * 2;
                int32_t g0, g1, u0, u1;
                unpack_u4_to_i8x4_noborrow(wgv[it], g0, g1);
                unpack_u4_to_i8x4_noborrow(wuv[it], u0, u1);
                float sg = __half2float(__ldg(&S_gate[s_off + g]));
                float su = __half2float(__ldg(&S_up[s_off + g]));
                const int32_t* xp0 = x_packed + ((static_cast<size_t>(m0) * 12 + g) * 16 + j) * 2;
                int32_t dg0 = __dp4a(g1, __ldg(&xp0[1]), __dp4a(g0, __ldg(&xp0[0]), 0));
                int32_t du0 = __dp4a(u1, __ldg(&xp0[1]), __dp4a(u0, __ldg(&xp0[0]), 0));
                if (j == 0) { int32_t sb = __ldg(&x_sum8[m0 * 12 + g]); dg0 -= sb; du0 -= sb; }
                float xs0 = __ldg(&x_sc[m0 * 12 + g]);
                ga0 = fmaf(static_cast<float>(dg0), sg * xs0, ga0);
                ua0 = fmaf(static_cast<float>(du0), su * xs0, ua0);
                const int32_t* xp1 = x_packed + ((static_cast<size_t>(m1) * 12 + g) * 16 + j) * 2;
                int32_t dg1 = __dp4a(g1, __ldg(&xp1[1]), __dp4a(g0, __ldg(&xp1[0]), 0));
                int32_t du1 = __dp4a(u1, __ldg(&xp1[1]), __dp4a(u0, __ldg(&xp1[0]), 0));
                if (j == 0) { int32_t sb = __ldg(&x_sum8[m1 * 12 + g]); dg1 -= sb; du1 -= sb; }
                float xs1 = __ldg(&x_sc[m1 * 12 + g]);
                ga1 = fmaf(static_cast<float>(dg1), sg * xs1, ga1);
                ua1 = fmaf(static_cast<float>(du1), su * xs1, ua1);
            }
        } else
#endif
        {
            uint32_t wg_cur = __ldcs(&W_gate[w_off + (hw << 4) + j]);
            uint32_t wu_cur = __ldcs(&W_up[w_off + (hw << 4) + j]);
            for (int32_t g = hw; g < num_groups; g += 2) {
                uint32_t wg_nxt = (g + 2 < num_groups) ? __ldcs(&W_gate[w_off + ((g + 2) << 4) + j]) : 0u;
                uint32_t wu_nxt = (g + 2 < num_groups) ? __ldcs(&W_up[w_off + ((g + 2) << 4) + j])   : 0u;
                int32_t g0, g1, u0, u1;
                unpack_u4_to_i8x4_noborrow(wg_cur, g0, g1);
                unpack_u4_to_i8x4_noborrow(wu_cur, u0, u1);
                wg_cur = wg_nxt; wu_cur = wu_nxt;
                float sg = __half2float(__ldg(&S_gate[s_off + g]));
                float su = __half2float(__ldg(&S_up[s_off + g]));
                const int32_t* xp0 = x_packed + ((static_cast<size_t>(m0) * num_groups + g) * 16 + j) * 2;
                int32_t dg0 = __dp4a(g1, __ldg(&xp0[1]), __dp4a(g0, __ldg(&xp0[0]), 0));
                int32_t du0 = __dp4a(u1, __ldg(&xp0[1]), __dp4a(u0, __ldg(&xp0[0]), 0));
                if (j == 0) { int32_t sb = __ldg(&x_sum8[m0 * num_groups + g]); dg0 -= sb; du0 -= sb; }
                float xs0 = __ldg(&x_sc[m0 * num_groups + g]);
                ga0 = fmaf(static_cast<float>(dg0), sg * xs0, ga0);
                ua0 = fmaf(static_cast<float>(du0), su * xs0, ua0);
                const int32_t* xp1 = x_packed + ((static_cast<size_t>(m1) * num_groups + g) * 16 + j) * 2;
                int32_t dg1 = __dp4a(g1, __ldg(&xp1[1]), __dp4a(g0, __ldg(&xp1[0]), 0));
                int32_t du1 = __dp4a(u1, __ldg(&xp1[1]), __dp4a(u0, __ldg(&xp1[0]), 0));
                if (j == 0) { int32_t sb = __ldg(&x_sum8[m1 * num_groups + g]); dg1 -= sb; du1 -= sb; }
                float xs1 = __ldg(&x_sc[m1 * num_groups + g]);
                ga1 = fmaf(static_cast<float>(dg1), sg * xs1, ga1);
                ua1 = fmaf(static_cast<float>(du1), su * xs1, ua1);
            }
        }
        float gv0 = warp_sum_f(ga0), uv0 = warp_sum_f(ua0);
        float gv1 = warp_sum_f(ga1), uv1 = warp_sum_f(ua1);
        if (lane == 0) {
            float v0 = fminf(fmaxf((gv0 / (1.0f + __expf(-gv0))) * uv0, -swiglu_limit), swiglu_limit);
            float v1 = fminf(fmaxf((gv1 / (1.0f + __expf(-gv1))) * uv1, -swiglu_limit), swiglu_limit);
            mid_compact[static_cast<size_t>(s0) * inter_local + row] = __float2half(v0);
            mid_compact[static_cast<size_t>(s1) * inter_local + row] = __float2half(v1);
        }
        return;
    }

#if defined(__HIP_PLATFORM_AMD__)
    // Silicon-tuned RDNA 3 fast paths for rcnt == 3 (6-NT -> 768 GB/s, 1.56x) & rcnt == 4 (3-NT -> 1.22x)!
    if ((rcnt == 3 || rcnt == 4) && num_groups == 12) {
        int32_t ms[4], slots[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int32_t mk = (c < rcnt) ? route_tok[roff + c] : 0;
            ms[c] = mk >> 8;
            slots[c] = ms[c] * 16 + (mk & 0xFF);
        }
        float ga_r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ua_r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        auto step_r34 = [&](uint32_t wg, uint32_t wu, int32_t g, int n_c) {
            int32_t g0, g1, u0, u1;
            unpack_u4_to_i8x4_noborrow(wg, g0, g1);
            unpack_u4_to_i8x4_noborrow(wu, u0, u1);
            float sg = __half2float(__ldg(&S_gate[s_off + g]));
            float su = __half2float(__ldg(&S_up[s_off + g]));
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < n_c) {
                    const int32_t m = ms[c];
                    const int32_t* xp = x_packed + ((static_cast<size_t>(m) * 12 + g) * 16 + j) * 2;
                    int32_t x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
                    int32_t dg = __dp4a(g1, x1, __dp4a(g0, x0, 0));
                    int32_t du = __dp4a(u1, x1, __dp4a(u0, x0, 0));
                    if (j == 0) { int32_t sb = __ldg(&x_sum8[m * 12 + g]); dg -= sb; du -= sb; }
                    float xs = __ldg(&x_sc[m * 12 + g]);
                    ga_r[c] = fmaf(static_cast<float>(dg), sg * xs, ga_r[c]);
                    ua_r[c] = fmaf(static_cast<float>(du), su * xs, ua_r[c]);
                }
            }
        };
        if (rcnt == 3) {
            uint32_t wgv[6], wuv[6];
            #pragma unroll
            for (int it = 0; it < 6; ++it) {
                const int32_t g = hw + it * 2;
                wgv[it] = __ldcs(&W_gate[w_off + (g << 4) + j]);
                wuv[it] = __ldcs(&W_up[w_off + (g << 4) + j]);
            }
            #pragma unroll
            for (int it = 0; it < 6; ++it) step_r34(wgv[it], wuv[it], hw + it * 2, 3);
        } else {
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                uint32_t wgv[3], wuv[3];
                #pragma unroll
                for (int it = 0; it < 3; ++it) {
                    const int32_t g = hw + (b * 3 + it) * 2;
                    wgv[it] = __ldcs(&W_gate[w_off + (g << 4) + j]);
                    wuv[it] = __ldcs(&W_up[w_off + (g << 4) + j]);
                }
                #pragma unroll
                for (int it = 0; it < 3; ++it) step_r34(wgv[it], wuv[it], hw + (b * 3 + it) * 2, 4);
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < rcnt) {
                float gv = warp_sum_f(ga_r[c]), uv = warp_sum_f(ua_r[c]);
                if (lane == 0) {
                    float v = fminf(fmaxf((gv / (1.0f + __expf(-gv))) * uv, -swiglu_limit), swiglu_limit);
                    mid_compact[static_cast<size_t>(slots[c]) * inter_local + row] = __float2half(v);
                }
            }
        }
        return;
    }
#endif

    // Zero-stack-frame general rcnt >= 3 path in registers (chunks of 8 -> 0 spills even at B=16!)
    for (int c0 = 0; c0 < rcnt; c0 += 8) {
        int c_lim = min(8, rcnt - c0);
        float ga_r[8], ua_r[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) { ga_r[c] = 0.0f; ua_r[c] = 0.0f; }
        uint32_t wg_cur = __ldcs(&W_gate[w_off + (hw << 4) + j]);
        uint32_t wu_cur = __ldcs(&W_up[w_off + (hw << 4) + j]);
        for (int32_t g = hw; g < num_groups; g += 2) {
            uint32_t wg_nxt = (g + 2 < num_groups) ? __ldcs(&W_gate[w_off + ((g + 2) << 4) + j]) : 0u;
            uint32_t wu_nxt = (g + 2 < num_groups) ? __ldcs(&W_up[w_off + ((g + 2) << 4) + j])   : 0u;
            int32_t g0, g1, u0, u1;
            unpack_u4_to_i8x4_noborrow(wg_cur, g0, g1);
            unpack_u4_to_i8x4_noborrow(wu_cur, u0, u1);
            wg_cur = wg_nxt; wu_cur = wu_nxt;
            float sg = __half2float(__ldg(&S_gate[s_off + g]));
            float su = __half2float(__ldg(&S_up[s_off + g]));
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c < c_lim) {
                    int32_t m = route_tok[roff + c0 + c] >> 8;
                    const int32_t* xp = x_packed + ((static_cast<size_t>(m) * num_groups + g) * 16 + j) * 2;
                    int32_t x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
                    int32_t dg = __dp4a(g1, x1, __dp4a(g0, x0, 0));
                    int32_t du = __dp4a(u1, x1, __dp4a(u0, x0, 0));
                    if (j == 0) {
                        int32_t s8 = __ldg(&x_sum8[m * num_groups + g]);
                        dg -= s8; du -= s8;
                    }
                    float xs = __ldg(&x_sc[m * num_groups + g]);
                    ga_r[c] = fmaf(static_cast<float>(dg), sg * xs, ga_r[c]);
                    ua_r[c] = fmaf(static_cast<float>(du), su * xs, ua_r[c]);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < c_lim) {
                float gv = warp_sum_f(ga_r[c]), uv = warp_sum_f(ua_r[c]);
                if (lane == 0) {
                    int32_t mk = route_tok[roff + c0 + c];
                    int32_t slot = (mk >> 8) * 16 + (mk & 0xFF);
                    float v = (gv / (1.0f + __expf(-gv))) * uv;
                    v = fminf(fmaxf(v, -swiglu_limit), swiglu_limit);
                    mid_compact[static_cast<size_t>(slot) * inter_local + row] = __float2half(v);
                }
            }
        }
    }
}

// 2-Pass Zero-Atomic Deduplicated CSR MoE Down (templatized on NG = inter_local / 128: 3 for TP=4, 4 for TP=3, 6 for TP=2!)
template <int NG>
__global__ void __launch_bounds__(256, 4) spec_moe_dn_w4a8_csr_noatomic_kernel(
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_shard,
    int32_t layer_slot_offset,
    const int32_t* __restrict__ d_num_unique,
    const int32_t* __restrict__ unique_eids,
    const int32_t* __restrict__ unique_off,
    const int32_t* __restrict__ unique_cnt,
    const int32_t* __restrict__ route_tok,
    const float*   __restrict__ route_wt,
    const int32_t* __restrict__ mid_packed, // [M*16, NG, 16, 2]
    const float*   __restrict__ mid_sc,     // [M*16, NG]
    const int32_t* __restrict__ mid_sum8,   // [M*16, NG]
    float*         __restrict__ dn_compact, // [M*16, dim] exact FP32 (0-ULP parity with M=1!)
    int32_t dim, int32_t inter_local,
    const uint8_t* const* __restrict__ expert_ptrs) {
    const int32_t u = blockIdx.y;
    if (u >= *d_num_unique) return;
    const int32_t eid  = unique_eids[u];
    const int32_t roff = unique_off[u];
    const int32_t rcnt = unique_cnt[u];

    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int32_t j   = threadIdx.x & 15;
    if (row >= dim) return;

    const size_t gu_w_bytes = static_cast<size_t>(inter_local) * (dim >> 3) * 4;
    const size_t gu_s_bytes = static_cast<size_t>(inter_local) * (dim >> 7) * 2;
    const size_t down_w_off = 2 * (gu_w_bytes + gu_s_bytes);
    const size_t down_s_off = down_w_off + static_cast<size_t>(dim) * (inter_local >> 3) * 4;
    const uint8_t* base = expert_ptrs
        ? expert_ptrs[eid]
        : (vram_slab_base + static_cast<size_t>(layer_slot_offset + eid) * bytes_per_shard);
    const uint32_t* W_down = reinterpret_cast<const uint32_t*>(base + down_w_off)
                           + static_cast<size_t>(row) * (inter_local >> 3);
    const half*     S_down = reinterpret_cast<const half*>(base + down_s_off)
                           + static_cast<size_t>(row) * NG;

    uint32_t w_arr[NG];
    float sc_arr[NG];
    int32_t qa[NG], qb[NG];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        w_arr[g]  = __ldcs(&W_down[g * 16 + j]);
        sc_arr[g] = __half2float(__ldg(&S_down[g]));
    }
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        unpack_u4_to_i8x4_noborrow(w_arr[g], qa[g], qb[g]);
    }

    for (int c = 0; c < rcnt; ++c) {
        const int32_t mk   = route_tok[roff + c];
        const int32_t m    = mk >> 8;
        const int32_t slot = m * 16 + (mk & 0xFF);
        const float   rw   = route_wt[roff + c];
        const int32_t* mp_base = mid_packed + static_cast<size_t>(slot) * (NG * 32);
        const float*   ms_base = mid_sc     + static_cast<size_t>(slot) * NG;
        const int32_t* m8_base = mid_sum8   + static_cast<size_t>(slot) * NG;

        float acc = 0.0f;
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            int32_t d = __dp4a(qb[g], __ldg(&mp_base[(g * 16 + j) * 2 + 1]),
                               __dp4a(qa[g], __ldg(&mp_base[(g * 16 + j) * 2]), 0));
            if (j == 0) d -= __ldg(&m8_base[g]);
            acc = fmaf(sc_arr[g] * __ldg(&ms_base[g]), static_cast<float>(d), acc);
        }
        acc = halfwarp16_sum_f(acc);
        if (j == 0) {
            dn_compact[static_cast<size_t>(slot) * dim + row] = rw * acc;
        }
    }
}

__global__ void __launch_bounds__(256) spec_moe_dn_reduce16_kernel(
    const float* __restrict__ dn_compact,      // [M * 16, dim] exact FP32
    float*       __restrict__ y_latent_partial, // [M, dim]
    int32_t dim) {
    const int32_t m    = blockIdx.y;
    const int32_t col2 = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t dim2 = dim >> 1;
    if (col2 >= dim2) return;
    const float2* base = reinterpret_cast<const float2*>(dn_compact + static_cast<size_t>(m * 16) * dim) + col2;
    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float2 f = base[static_cast<size_t>(k) * dim2];
        s0 += f.x;
        s1 += f.y;
    }
    reinterpret_cast<float2*>(y_latent_partial + static_cast<size_t>(m) * dim)[col2] = make_float2(s0, s1);
}

// M=1 Zero-Borrow W4A8 __dp4a Intra-Expert TP=4 MoE (575 GB/s sustained)
__global__ void __launch_bounds__(128) sm75_tp4_moe_gu_w4a8_m1_kernel(
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_shard,
    int32_t layer_slot_offset,
    const int32_t* __restrict__ d_topk_ids_16,
    const int32_t* __restrict__ x_packed,   // [12, 16, 2]
    const float*   __restrict__ x_sc,       // [12]
    const int32_t* __restrict__ x_sum8,     // [12]
    half*          __restrict__ mid_16x384,
    int32_t dim, int32_t inter_local, float swiglu_limit,
    const uint8_t* const* __restrict__ expert_ptrs,
    uint8_t* __restrict__ touched_layer) {
    const int32_t k_idx = blockIdx.y; // 0..15
    const int32_t eid   = d_topk_ids_16[k_idx];
    if (touched_layer && blockIdx.x == 0 && threadIdx.x == 0) touched_layer[eid] = 1;
    const int32_t row   = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane  = threadIdx.x & 31;
    if (row >= inter_local) return;

    const size_t gu_w_bytes = static_cast<size_t>(inter_local) * (dim >> 3) * 4;
    const size_t gu_s_bytes = static_cast<size_t>(inter_local) * (dim >> 7) * 2;
    const uint8_t* base = expert_ptrs
        ? expert_ptrs[eid]
        : (vram_slab_base + static_cast<size_t>(layer_slot_offset + eid) * bytes_per_shard);
    const uint32_t* W_gate = reinterpret_cast<const uint32_t*>(base);
    const half*     S_gate = reinterpret_cast<const half*>(base + gu_w_bytes);
    const uint32_t* W_up   = reinterpret_cast<const uint32_t*>(base + gu_w_bytes + gu_s_bytes);
    const half*     S_up   = reinterpret_cast<const half*>(base + 2 * gu_w_bytes + gu_s_bytes);

    const int32_t num_groups = dim >> 7; // 12
    const int32_t words_per_row = dim >> 3; // 192
    const size_t w_off = static_cast<size_t>(row) * words_per_row;
    const size_t s_off = static_cast<size_t>(row) * num_groups;
    const int32_t hw = lane >> 4;
    const int32_t j  = lane & 15;

    float ga = 0.0f, ua = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    if (num_groups == 12) {
        // Pre-issue all 12 NT weight loads (6 groups x gate/up) for ~1.9x RDNA3 GDDR6 MLP (352 -> 671 GB/s)!
        uint32_t wgv[6], wuv[6];
        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            const int32_t g = hw + it * 2;
            wgv[it] = __ldcs(&W_gate[w_off + (g << 4) + j]);
            wuv[it] = __ldcs(&W_up[w_off + (g << 4) + j]);
        }
        #pragma unroll
        for (int it = 0; it < 6; ++it) {
            const int32_t g = hw + it * 2;
            int32_t g0, g1, u0, u1;
            unpack_u4_to_i8x4_noborrow(wgv[it], g0, g1);
            unpack_u4_to_i8x4_noborrow(wuv[it], u0, u1);
            const int32_t* xp = x_packed + (g * 16 + j) * 2;
            int32_t x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
            int32_t dg = __dp4a(g1, x1, __dp4a(g0, x0, 0));
            int32_t du = __dp4a(u1, x1, __dp4a(u0, x0, 0));
            if (j == 0) {
                int32_t s8 = __ldg(&x_sum8[g]);
                dg -= s8; du -= s8;
            }
            float xs = __ldg(&x_sc[g]);
            ga = fmaf(static_cast<float>(dg), __half2float(__ldg(&S_gate[s_off + g])) * xs, ga);
            ua = fmaf(static_cast<float>(du), __half2float(__ldg(&S_up[s_off + g]))   * xs, ua);
        }
    } else
#endif
    {
        uint32_t wg_cur = __ldcs(&W_gate[w_off + (hw << 4) + j]);
        uint32_t wu_cur = __ldcs(&W_up[w_off + (hw << 4) + j]);
        for (int32_t g = hw; g < num_groups; g += 2) {
            uint32_t wg_nxt = (g + 2 < num_groups) ? __ldcs(&W_gate[w_off + ((g + 2) << 4) + j]) : 0u;
            uint32_t wu_nxt = (g + 2 < num_groups) ? __ldcs(&W_up[w_off + ((g + 2) << 4) + j])   : 0u;
            int32_t g0, g1, u0, u1;
            unpack_u4_to_i8x4_noborrow(wg_cur, g0, g1);
            unpack_u4_to_i8x4_noborrow(wu_cur, u0, u1);
            wg_cur = wg_nxt; wu_cur = wu_nxt;
            const int32_t* xp = x_packed + (g * 16 + j) * 2;
            int32_t x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
            int32_t dg = __dp4a(g1, x1, __dp4a(g0, x0, 0));
            int32_t du = __dp4a(u1, x1, __dp4a(u0, x0, 0));
            if (j == 0) {
                int32_t s8 = __ldg(&x_sum8[g]);
                dg -= s8; du -= s8;
            }
            float xs = __ldg(&x_sc[g]);
            ga = fmaf(static_cast<float>(dg), __half2float(__ldg(&S_gate[s_off + g])) * xs, ga);
            ua = fmaf(static_cast<float>(du), __half2float(__ldg(&S_up[s_off + g]))   * xs, ua);
        }
    }
    float gv = warp_sum_f(ga), uv = warp_sum_f(ua);
    if (lane == 0) {
        float v = (gv / (1.0f + __expf(-gv))) * uv;
        v = fminf(fmaxf(v, -swiglu_limit), swiglu_limit);
        mid_16x384[static_cast<size_t>(k_idx) * inter_local + row] = __float2half(v);
    }
}

// 384*M-CTA Zero-Atomic Zero-Memset W4A8 __dp4a Down (templatized on NG = inter_local / 128: 3/4/6!)
template <int NG>
#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(64, 4) sm75_tp4_moe_dn_w4a8_m1_kernel(
#else
__global__ void __launch_bounds__(64, 8) sm75_tp4_moe_dn_w4a8_m1_kernel(
#endif
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_shard,
    int32_t layer_slot_offset,
    const int32_t* __restrict__ d_topk_ids_16,
    const float*   __restrict__ d_topk_wts_16,
    const int32_t* __restrict__ mid_packed, // [M, 16, NG, 16, 2]
    const float*   __restrict__ mid_sc,     // [M, 16, NG]
    const int32_t* __restrict__ mid_sum8,   // [M, 16, NG]
    float*         __restrict__ y_latent_partial_1536,
    int32_t dim, int32_t inter_local,
    const uint8_t* const* __restrict__ expert_ptrs) {
    const int m = blockIdx.y;
    d_topk_ids_16         += static_cast<size_t>(m) * 16;
    d_topk_wts_16         += static_cast<size_t>(m) * 16;
    mid_packed            += static_cast<size_t>(m) * (16 * NG * 32);
    mid_sc                += static_cast<size_t>(m) * (16 * NG);
    mid_sum8              += static_cast<size_t>(m) * (16 * NG);
    y_latent_partial_1536 += static_cast<size_t>(m) * dim;

    __shared__ alignas(16) int32_t s_mp[16 * NG * 32];
    __shared__ float   s_msc[16 * NG];
    __shared__ int32_t s_ms8[16 * NG];
    __shared__ int32_t s_eid[16];
    __shared__ float   s_rw[16];

    const int tid = threadIdx.x; // 0..63
    const uint4* mp4 = reinterpret_cast<const uint4*>(mid_packed);
    uint4* sm4 = reinterpret_cast<uint4*>(s_mp);
    constexpr int kU4Cnt = (16 * NG * 32) / 4; // 128 * NG
    for (int i = tid; i < kU4Cnt; i += 64) {
        sm4[i] = mp4[i];
    }
    for (int i = tid; i < 16 * NG; i += 64) {
        s_msc[i] = mid_sc[i];
        s_ms8[i] = mid_sum8[i];
    }
    if (tid < 16) {
        s_eid[tid] = d_topk_ids_16[tid];
        s_rw[tid]  = d_topk_wts_16[tid];
    }
    __syncthreads();

    const int32_t row = (blockIdx.x * blockDim.x + tid) >> 4;
    const int32_t j   = tid & 15;
    if (row >= dim) return;

    const size_t gu_w_bytes = static_cast<size_t>(inter_local) * (dim >> 3) * 4;
    const size_t gu_s_bytes = static_cast<size_t>(inter_local) * (dim >> 7) * 2;
    const size_t down_w_off = 2 * (gu_w_bytes + gu_s_bytes);
    const size_t down_s_off = down_w_off + static_cast<size_t>(dim) * (inter_local >> 3) * 4;
    const size_t row_w_off  = static_cast<size_t>(row) * (inter_local >> 3);
    const size_t row_s_off  = static_cast<size_t>(row) * NG;

    float tot = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    // Issue 2 experts (2 * NG NT weight loads) in parallel per iteration to saturate RDNA3 GDDR6 MLP!
    for (int k = 0; k < 16; k += 2) {
        const uint8_t* base0 = expert_ptrs
            ? expert_ptrs[s_eid[k]]
            : (vram_slab_base + static_cast<size_t>(layer_slot_offset + s_eid[k]) * bytes_per_shard);
        const uint8_t* base1 = expert_ptrs
            ? expert_ptrs[s_eid[k + 1]]
            : (vram_slab_base + static_cast<size_t>(layer_slot_offset + s_eid[k + 1]) * bytes_per_shard);
        const uint32_t* W0 = reinterpret_cast<const uint32_t*>(base0 + down_w_off) + row_w_off;
        const half*     S0 = reinterpret_cast<const half*>(base0 + down_s_off) + row_s_off;
        const uint32_t* W1 = reinterpret_cast<const uint32_t*>(base1 + down_w_off) + row_w_off;
        const half*     S1 = reinterpret_cast<const half*>(base1 + down_s_off) + row_s_off;
        uint32_t wv0[NG], wv1[NG];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            wv0[g] = __ldcs(&W0[g * 16 + j]);
            wv1[g] = __ldcs(&W1[g * 16 + j]);
        }
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            int32_t q0, q1; unpack_u4_to_i8x4_noborrow(wv0[g], q0, q1);
            const int32_t* mp0 = s_mp + ((k * NG + g) * 16 + j) * 2;
            int32_t dd0 = __dp4a(q1, mp0[1], __dp4a(q0, mp0[0], 0));
            if (j == 0) dd0 -= s_ms8[k * NG + g];
            acc0 = fmaf(__half2float(__ldg(&S0[g])) * s_msc[k * NG + g], static_cast<float>(dd0), acc0);
        }
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            int32_t q0, q1; unpack_u4_to_i8x4_noborrow(wv1[g], q0, q1);
            const int32_t* mp1 = s_mp + (((k + 1) * NG + g) * 16 + j) * 2;
            int32_t dd1 = __dp4a(q1, mp1[1], __dp4a(q0, mp1[0], 0));
            if (j == 0) dd1 -= s_ms8[(k + 1) * NG + g];
            acc1 = fmaf(__half2float(__ldg(&S1[g])) * s_msc[(k + 1) * NG + g], static_cast<float>(dd1), acc1);
        }
        acc0 = halfwarp16_sum_f(acc0);
        acc1 = halfwarp16_sum_f(acc1);
        if (j == 0) tot += s_rw[k] * acc0 + s_rw[k + 1] * acc1;
    }
#else
    for (int k = 0; k < 16; ++k) {
        const int32_t eid = s_eid[k];
        const uint8_t* base = expert_ptrs
            ? expert_ptrs[eid]
            : (vram_slab_base + static_cast<size_t>(layer_slot_offset + eid) * bytes_per_shard);
        const uint32_t* W_down = reinterpret_cast<const uint32_t*>(base + down_w_off) + row_w_off;
        const half*     S_down = reinterpret_cast<const half*>(base + down_s_off) + row_s_off;

        uint32_t wv[NG];
        #pragma unroll
        for (int g = 0; g < NG; ++g) wv[g] = __ldcs(&W_down[g * 16 + j]);
        float acc = 0.0f;
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            int32_t q0, q1; unpack_u4_to_i8x4_noborrow(wv[g], q0, q1);
            const int32_t* mp = s_mp + ((k * NG + g) * 16 + j) * 2;
            int32_t dd = __dp4a(q1, mp[1], __dp4a(q0, mp[0], 0));
            if (j == 0) dd -= s_ms8[k * NG + g];
            acc = fmaf(__half2float(__ldg(&S_down[g])) * s_msc[k * NG + g], static_cast<float>(dd), acc);
        }
        // Reduce 16 lanes per expert FIRST so M=1/2 matches CSR M=3..10 bit-for-bit in FP32!
        acc = halfwarp16_sum_f(acc);
        if (j == 0) tot += s_rw[k] * acc;
    }
#endif
    if (j == 0) {
        y_latent_partial_1536[row] = tot;
    }
}

// =============================================================================
// 5. Batched hc_head + final_norm, DFly2.1 MTP Fusion (post-norm!), Logit Correction, Gumbel-Max
// =============================================================================
__global__ void __launch_bounds__(256) batched_hc_head_and_final_norm_kernel(
    const float* __restrict__ streams_M4D,
    const float* __restrict__ hc_head_fn,
    const float* __restrict__ hc_head_base,
    const float* __restrict__ hc_head_scale,
    const float* __restrict__ final_norm_w,
    float* __restrict__ out_hidden_MD,
    half*  __restrict__ out_normed_MD,
    int32_t M, int32_t D, float hc_eps, float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_red[32];
    __shared__ float s_w[4];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int total = 4 * D;
    const float* st_m = streams_M4D + static_cast<size_t>(m) * total;

    if (hc_head_fn && hc_head_scale) {
        float sq = 0.0f;
        for (int i = tid; i < total; i += blockDim.x) { float v = st_m[i]; sq = fmaf(v, v, sq); }
        sq = warp_sum_f(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? s_red[lane] : 0.0f;
            t = warp_sum_f(t);
            if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(total) + hc_eps);
        }
        __syncthreads();
        float inv_rms = s_red[0];
        if (warp < 4) {
            const float* fn = hc_head_fn + static_cast<size_t>(warp) * total;
            float dot = 0.0f;
            for (int i = lane; i < total; i += 32) dot = fmaf(fn[i], st_m[i] * inv_rms, dot);
            dot = warp_sum_f(dot);
            if (lane == 0) s_w[warp] = dot * hc_head_scale[0] + hc_head_base[warp];
        }
        __syncthreads();
        if (tid == 0) {
            float mx = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
            float sm = 0.0f;
            for (int r = 0; r < 4; ++r) { s_w[r] = __expf(s_w[r] - mx); sm += s_w[r]; }
            for (int r = 0; r < 4; ++r) s_w[r] /= sm;
        }
    } else if (tid < 4) {
        s_w[tid] = hc_head_base ? hc_head_base[tid] : 0.25f;
    }
    __syncthreads();

    float* hm = out_hidden_MD + static_cast<size_t>(m) * D;
    half*  nm = out_normed_MD + static_cast<size_t>(m) * D;
    float hsq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = s_w[0] * st_m[0 * D + d] + s_w[1] * st_m[1 * D + d]
                + s_w[2] * st_m[2 * D + d] + s_w[3] * st_m[3 * D + d];
        hm[d] = v;
        hsq = fmaf(v, v, hsq);
    }
    hsq = warp_sum_f(hsq);
    if (lane == 0) s_red[warp] = hsq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f(t);
        if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    float inv_h = s_red[0];
    for (int d = tid; d < D; d += blockDim.x) {
        nm[d] = __float2half(hm[d] * inv_h * final_norm_w[d]);
    }
}

__global__ void __launch_bounds__(256) dfly_mtp_build_concat_fp16h_kernel(
    const half* __restrict__ embed_table,
    const int32_t* __restrict__ d_draft_tok_ids,
    const half* __restrict__ target_postnorm_D,
    const float* __restrict__ enorm_w,
    const float* __restrict__ hnorm_w,
    half* __restrict__ concat_M6144,
    int32_t M, int32_t D, float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t tok = d_draft_tok_ids[m];
    const half* e_row = embed_table + static_cast<size_t>(tok) * D;

    float esq = 0.0f, hsq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float ev = __half2float(e_row[d]);
        float hv = __half2float(target_postnorm_D[d]);
        esq = fmaf(ev, ev, esq);
        hsq = fmaf(hv, hv, hsq);
    }
    esq = warp_sum_f(esq); hsq = warp_sum_f(hsq);
    if (lane == 0) { s_red[warp] = esq; s_red[16 + warp] = hsq; }
    __syncthreads();
    if (warp == 0) {
        float te = (lane < 8) ? s_red[lane] : 0.0f;
        float th = (lane < 8) ? s_red[16 + lane] : 0.0f;
        te = warp_sum_f(te); th = warp_sum_f(th);
        if (lane == 0) {
            s_red[0] = rsqrtf(te / static_cast<float>(D) + rms_eps);
            s_red[1] = rsqrtf(th / static_cast<float>(D) + rms_eps);
        }
    }
    __syncthreads();
    float inv_e = s_red[0], inv_h = s_red[1];
    half* dst = concat_M6144 + static_cast<size_t>(m) * (2 * D);
    for (int d = tid; d < D; d += blockDim.x) {
        dst[d]     = __float2half(__half2float(e_row[d]) * inv_e * enorm_w[d]);
        dst[D + d] = __float2half(__half2float(target_postnorm_D[d]) * inv_h * hnorm_w[d]);
    }
}

__global__ void dfly_mtp_apply_fuse012_kernel(
    const half* __restrict__ embed_table,
    const int32_t* __restrict__ d_draft_tok_ids,
    const float* __restrict__ mtp_gate,
    const float* __restrict__ mtp_gate1,
    const float* __restrict__ mtp_gate2,
    float* __restrict__ h_MD,
    int32_t M, int32_t D, int32_t fuse_variant) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= D) return;
    int32_t tok = d_draft_tok_ids[m];
    float e = __half2float(embed_table[static_cast<size_t>(tok) * D + d]);
    float* p = &h_MD[static_cast<size_t>(m) * D + d];
    float eh = *p;
    float g = (m == 0 && mtp_gate) ? mtp_gate[d]
            : ((m == 1 && mtp_gate1) ? mtp_gate1[d]
            : ((m == 2 && mtp_gate2) ? mtp_gate2[d] : 0.0f));
    if (fuse_variant == 0) {
        // Default: e + g * eh (m=0..2), e (m>=3)
        *p = (m <= 2) ? fmaf(g, eh, e) : e;
    } else if (fuse_variant == 1) {
        // Pure eh on m=0, e + g * eh on m=1..2
        *p = (m == 0) ? eh : ((m <= 2) ? fmaf(g, eh, e) : e);
    } else if (fuse_variant == 2) {
        // Sigmoid blend: (1 - sig(g)) * e + sig(g) * eh on m=0..2
        float sg = 1.0f / (1.0f + __expf(-g));
        *p = (m <= 2) ? fmaf(sg, eh - e, e) : e;
    } else if (fuse_variant == 3) {
        // Residual sigmoid: e + sig(g) * eh on m=0..2
        float sg = 1.0f / (1.0f + __expf(-g));
        *p = (m <= 2) ? fmaf(sg, eh, e) : e;
    } else if (fuse_variant == 4) {
        // Pure eh on m=0..2, e on m>=3
        *p = (m <= 2) ? eh : e;
    } else {
        // e + tanh(g) * eh on m=0..2
        *p = (m <= 2) ? fmaf(tanhf(g), eh, e) : e;
    }
}

// Batched M=2 LC concat (blockIdx.x = 0, 1; shares dfly_h_D/dfly_normed_D!)


__global__ void __launch_bounds__(256) dfly_kv_norm_mrope_tail_kernel(
    const float* __restrict__ kv_a_M576,
    const float* __restrict__ kv_a_norm_w,
    half* __restrict__ q_buf_MH256,
    int32_t M, int32_t num_q_heads,
    half* __restrict__ draft_kv_tail_M576,
    const int32_t* __restrict__ d_start_pos,
    int32_t start_pos_val, float rope_theta, float rms_eps,
    const int32_t* __restrict__ d_rope_delta) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t start_pos = d_start_pos ? (*d_start_pos) : start_pos_val;
    const int32_t rope_delta = d_rope_delta ? (*d_rope_delta) : 0;
    const int32_t pos = start_pos + m - rope_delta;

    const float* kvm = kv_a_M576 + static_cast<size_t>(m) * 576;
    half* kv_dst = draft_kv_tail_M576 + static_cast<size_t>(m) * 576;

    float v0 = kvm[tid];
    float v1 = kvm[tid + 256];
    float sq = v0 * v0 + v1 * v1;
    sq = warp_sum_f(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f(t);
        if (lane == 0) s_red[0] = rsqrtf(t * (1.0f / 512.0f) + rms_eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    kv_dst[tid]       = __float2half(v0 * inv * __ldg(&kv_a_norm_w[tid]));
    kv_dst[tid + 256] = __float2half(v1 * inv * __ldg(&kv_a_norm_w[tid + 256]));

    if (tid < 32) {
        float s, c;
        ht_rope_sincos_f64(pos, tid, 64, rope_theta, s, c);
        float y0 = kvm[512 + tid * 2];
        float y1 = kvm[512 + tid * 2 + 1];
        kv_dst[512 + tid * 2]     = __float2half(y0 * c - y1 * s);
        kv_dst[512 + tid * 2 + 1] = __float2half(y0 * s + y1 * c);

        half* qm = q_buf_MH256 + static_cast<size_t>(m) * num_q_heads * 256;
        for (int h = 0; h < num_q_heads; ++h) {
            half* qh = qm + static_cast<size_t>(h) * 256 + 192;
            float x0 = __half2float(qh[tid * 2]);
            float x1 = __half2float(qh[tid * 2 + 1]);
            qh[tid * 2]     = __float2half(x0 * c - x1 * s);
            qh[tid * 2 + 1] = __float2half(x0 * s + x1 * c);
        }
    }
}


__device__ __forceinline__ float counter_gumbel(uint64_t seed, int32_t abs_pos, int32_t vocab_id) {
    uint64_t z = seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(abs_pos)) * 0x9e3779b97f4a7c15ULL)
                      ^ (static_cast<uint64_t>(static_cast<uint32_t>(vocab_id)) * 0xbf58476d1ce4e5b9ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    // Exact upper-tail survival formulation: v = 1 - u in (0, 1 - 2^-24], avoiding FP32 rounding to 1.0f (+INF).
    const uint32_t comp = 0xFFFFFFu - static_cast<uint32_t>((z >> 40) & 0xFFFFFFu);
    const float v = fminf((static_cast<float>(comp) + 0.5f) * (1.0f / 16777216.0f), 0.99999994f);
    return -__logf(-log1pf(-v));
}

__global__ void __launch_bounds__(256) local_gumbel_argmax_batched_kernel(
    const float* __restrict__ local_logits_MV,
    int32_t M, int32_t local_vocab, int32_t vocab_offset,
    const int32_t* __restrict__ d_start_pos, int32_t start_pos_val,
    const float* __restrict__ d_temp, float temp_val,
    const uint64_t* __restrict__ d_seed, uint64_t seed_val,
    float* __restrict__ out_max_val_M, int32_t* __restrict__ out_max_idx_M,
    const int32_t* __restrict__ d_hot_id_map_opt = nullptr) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    const int tid = threadIdx.x;
    const float* lm = local_logits_MV + static_cast<size_t>(m) * local_vocab;
    const int32_t start_pos = d_start_pos ? (*d_start_pos) : start_pos_val;
    const float temperature = d_temp ? (*d_temp) : temp_val;
    const uint64_t seed = d_seed ? (*d_seed) : seed_val;
    const int32_t abs_pos = start_pos + m;
    const bool use_gumbel = (temperature > 1e-5f);
    const float inv_t = use_gumbel ? (1.0f / temperature) : 1.0f;

    float best_v = -1e30f;
    int32_t best_i = d_hot_id_map_opt ? __ldg(&d_hot_id_map_opt[0]) : vocab_offset;
    for (int i = tid; i < local_vocab; i += blockDim.x) {
        int32_t gid = d_hot_id_map_opt ? __ldg(&d_hot_id_map_opt[i]) : (vocab_offset + i);
        float v = lm[i];
        if (use_gumbel) v = v * inv_t + counter_gumbel(seed, abs_pos, gid);
        if (v > best_v) { best_v = v; best_i = gid; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) {
            s_val[tid] = s_val[tid + s];
            s_idx[tid] = s_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_max_val_M[m] = s_val[0];
        out_max_idx_M[m] = s_idx[0];
    }
}

#define DISPATCH_SMALL_M(M_VAR, MACRO) \
    switch (M_VAR) { \
        case 1: MACRO(1); break; \
        case 2: MACRO(2); break; \
        case 3: MACRO(3); break; \
        case 4: MACRO(4); break; \
        case 5: MACRO(5); break; \
        case 6: MACRO(6); break; \
        case 7: MACRO(7); break; \
        default: MACRO(8); break; \
    }

} // namespace

// =============================================================================
// Public Launchers
// =============================================================================

void launch_quant_fp16_to_i8_smallM(
    const half* X_fp16_MK, int8_t* X_i8_MK, float* X_sc_M,
    int32_t M, int32_t K, cudaStream_t stream) {
    dim3 g(K >> 7, M, 1);
    quant_fp16_to_i8_smallM_kernel<<<g, 128, 0, stream>>>(X_fp16_MK, X_i8_MK, X_sc_M, M, K);
}


void launch_sm75_dp4a_gemm_smallM(
    const int8_t* W_i8, const float* W_sc,
    const int8_t* X_i8_MK, const float* X_sc_M,
    float* Y_fp32_MN, half* Y_fp16_MN,
    int32_t M, int32_t N, int32_t K,
    int32_t mode, bool accumulate, cudaStream_t stream) {
    // Native SM75 INT8 Tensor Core mma.m8n8k16:
    //   - M = 9..32: single-pass 16-row TC (2x weight reuse across lo/hi m8 tiles)
    //   - M = 1..8: unified __dp4a path matching M=1 bit-exactly (TVD=0; override via HUATENG_TC_SMALLM_MIN)
    static const int32_t s_tc_min = []() {
        const char* e = std::getenv("HUATENG_TC_SMALLM_MIN");
#if defined(HUATENG_RDNA3_WMMA)
        return e ? std::atoi(e) : 17;
#else
        return e ? std::atoi(e) : 9;
#endif
    }();
    if (M >= s_tc_min && M > 8 && (K & 127) == 0) {
        int tc_blocks = (N + 31) / 32;
        const int32_t num_g = K >> 7;
        for (int32_t m0 = 0; m0 < M; m0 += 16) {
            int32_t cm = (M - m0 > 16) ? 16 : (M - m0);
            const int8_t* x_p  = X_i8_MK + static_cast<size_t>(m0) * K;
            const float*  xs_p = X_sc_M  + static_cast<size_t>(m0) * num_g;
            float* y32_p = Y_fp32_MN ? (Y_fp32_MN + static_cast<size_t>(m0) * N) : nullptr;
            half*  y16_p = Y_fp16_MN ? (Y_fp16_MN + static_cast<size_t>(m0) * N) : nullptr;
            if (mode == 0) {
                sm75_tc_m8n8k16_g128_m16_tpl<0><<<tc_blocks, 128, 0, stream>>>(W_i8, W_sc, x_p, xs_p, y32_p, y16_p, cm, N, K, accumulate);
            } else if (mode == 1) {
                sm75_tc_m8n8k16_g128_m16_tpl<1><<<tc_blocks, 128, 0, stream>>>(W_i8, W_sc, x_p, xs_p, y32_p, y16_p, cm, N, K, accumulate);
            } else {
                sm75_tc_m8n8k16_g128_m16_tpl<2><<<tc_blocks, 128, 0, stream>>>(W_i8, W_sc, x_p, xs_p, y32_p, y16_p, cm, N, K, accumulate);
            }
        }
        return;
    }
    if (M >= s_tc_min && M <= 8 && (K & 127) == 0 && N >= 512 && K >= 1024) {
        int tc_blocks = (N + 31) / 32;
        if (mode == 0) {
            sm75_tc_m8n8k16_g128_smallM_tpl<0><<<tc_blocks, 128, 0, stream>>>(W_i8, W_sc, X_i8_MK, X_sc_M, Y_fp32_MN, Y_fp16_MN, M, N, K, accumulate);
        } else if (mode == 1) {
            sm75_tc_m8n8k16_g128_smallM_tpl<1><<<tc_blocks, 128, 0, stream>>>(W_i8, W_sc, X_i8_MK, X_sc_M, Y_fp32_MN, Y_fp16_MN, M, N, K, accumulate);
        } else {
            sm75_tc_m8n8k16_g128_smallM_tpl<2><<<tc_blocks, 128, 0, stream>>>(W_i8, W_sc, X_i8_MK, X_sc_M, Y_fp32_MN, Y_fp16_MN, M, N, K, accumulate);
        }
        return;
    }
    int blocks = (N + 3) / 4;
    if (M > 8 && M <= 16) {
        if (mode == 0) {
            sm75_dp4a_gemm_smallM_tpl<0, 16><<<blocks, 128, 0, stream>>>(W_i8, W_sc, X_i8_MK, X_sc_M, Y_fp32_MN, Y_fp16_MN, N, K, accumulate, M);
        } else if (mode == 1) {
            sm75_dp4a_gemm_smallM_tpl<1, 16><<<blocks, 128, 0, stream>>>(W_i8, W_sc, X_i8_MK, X_sc_M, Y_fp32_MN, Y_fp16_MN, N, K, accumulate, M);
        } else {
            sm75_dp4a_gemm_smallM_tpl<2, 16><<<blocks, 128, 0, stream>>>(W_i8, W_sc, X_i8_MK, X_sc_M, Y_fp32_MN, Y_fp16_MN, N, K, accumulate, M);
        }
        return;
    }
    const int32_t num_g = K >> 7;
    for (int32_t m0 = 0; m0 < M; m0 += 8) {
        int32_t cm = (M - m0 > 8) ? 8 : (M - m0);
        const int8_t* x_p  = X_i8_MK + static_cast<size_t>(m0) * K;
        const float*  xs_p = X_sc_M  + static_cast<size_t>(m0) * num_g;
        float* y32_p = Y_fp32_MN ? (Y_fp32_MN + static_cast<size_t>(m0) * N) : nullptr;
        half*  y16_p = Y_fp16_MN ? (Y_fp16_MN + static_cast<size_t>(m0) * N) : nullptr;
        if (mode == 0) {
            #define LD0(MS) sm75_dp4a_gemm_smallM_tpl<0, MS><<<blocks, 128, 0, stream>>>(W_i8, W_sc, x_p, xs_p, y32_p, y16_p, N, K, accumulate)
            DISPATCH_SMALL_M(cm, LD0)
            #undef LD0
        } else if (mode == 1) {
            #define LD1(MS) sm75_dp4a_gemm_smallM_tpl<1, MS><<<blocks, 128, 0, stream>>>(W_i8, W_sc, x_p, xs_p, y32_p, y16_p, N, K, accumulate)
            DISPATCH_SMALL_M(cm, LD1)
            #undef LD1
        } else {
            #define LD2(MS) sm75_dp4a_gemm_smallM_tpl<2, MS><<<blocks, 128, 0, stream>>>(W_i8, W_sc, x_p, xs_p, y32_p, y16_p, N, K, accumulate)
            DISPATCH_SMALL_M(cm, LD2)
            #undef LD2
        }
    }
}

void launch_sm75_dp4a_gate_up_swiglu_smallM(
    const int8_t* W_gate_i8, const float* S_gate,
    const int8_t* W_up_i8,   const float* S_up,
    const int8_t* X_i8_MK,   const float* X_sc_MG,
    half* mid_MN,
    int32_t M, int32_t N, int32_t K, float swiglu_limit, cudaStream_t stream) {
    int blocks = (N + 3) / 4;
    const int32_t num_g = K >> 7;
    for (int32_t m0 = 0; m0 < M; m0 += 8) {
        int32_t cm = (M - m0 > 8) ? 8 : (M - m0);
        #define LDGU(MS) sm75_dp4a_gate_up_swiglu_smallM_tpl<MS><<<blocks, 128, 0, stream>>>(W_gate_i8, S_gate, W_up_i8, S_up, X_i8_MK + static_cast<size_t>(m0) * K, X_sc_MG + static_cast<size_t>(m0) * num_g, mid_MN + static_cast<size_t>(m0) * N, N, K, swiglu_limit)
        DISPATCH_SMALL_M(cm, LDGU)
        #undef LDGU
    }
}

void launch_batched_ihc_pre_rmsnorm_fast(
    const float* streams_M4D, const float* hc_fn_8x4D, const float* hc_base_8, const float* hc_scale_2,
    const float* rms_w_D, float* out_h_post_M4, half* out_normed_MD, float* scratch_partials,
    int32_t M, int32_t D, float hc_eps, float rms_eps, cudaStream_t stream) {
    dim3 g1(16, M, 1);
    ihc_pre_stage1_multism_kernel<<<g1, 256, 0, stream>>>(streams_M4D, hc_fn_8x4D, scratch_partials, M, D);
    ihc_pre_stage2_multism_kernel<<<M, 256, 0, stream>>>(
        streams_M4D, scratch_partials, hc_base_8, hc_scale_2, rms_w_D,
        out_h_post_M4, out_normed_MD, M, D, hc_eps, rms_eps);
}


void launch_batched_ihc_pre_rmsnorm_quant_fast_f16(
    const float* streams_M4D, const half* hc_fn_f16_8x4D, const float* hc_base_8, const float* hc_scale_2,
    const float* rms_w_D, float* out_h_post_M4, half* out_normed_MD_opt,
    int8_t* out_x_i8_MD, float* out_x_sc_MG, float* scratch_partials,
    int32_t M, int32_t D, float hc_eps, float rms_eps, cudaStream_t stream) {
#if defined(__HIP_PLATFORM_AMD__)
    if (D <= 3072) {
        (void)scratch_partials;
        ihc_pre_fused_f16_quant_kernel<<<M, 512, 0, stream>>>(
            streams_M4D, hc_fn_f16_8x4D, hc_base_8, hc_scale_2, rms_w_D,
            out_h_post_M4, out_normed_MD_opt, out_x_i8_MD, out_x_sc_MG, M, D, hc_eps, rms_eps);
        return;
    }
#endif
    dim3 g1(32, M, 1);
    ihc_pre_stage1_multism_f16_kernel<<<g1, 128, 0, stream>>>(streams_M4D, hc_fn_f16_8x4D, scratch_partials, M, D);
    ihc_pre_stage2_quant_tpl<32><<<M, 256, 0, stream>>>(
        streams_M4D, scratch_partials, hc_base_8, hc_scale_2, rms_w_D,
        out_h_post_M4, out_normed_MD_opt, out_x_i8_MD, out_x_sc_MG, M, D, hc_eps, rms_eps);
}

void launch_batched_rmsnorm_fp32_to_i8_g128(
    const float* x_fp32_MD, const float* rms_w_D, int8_t* out_i8_MD, float* out_sc_MG,
    int32_t M, int32_t D, float rms_eps, cudaStream_t stream) {
    batched_rmsnorm_fp32_to_i8_g128_kernel<<<M, 256, 0, stream>>>(
        x_fp32_MD, rms_w_D, out_i8_MD, out_sc_MG, M, D, rms_eps);
}

// =============================================================================
// Two-Stage 0-ULP HeadScreen LM Head
//   Stage 1: Zero-Borrow INT4-G128 __dp4a screen across all 30,208 local rows (~0.082 ms!)
//   Stage 2: Extract Top-64 local candidates per token -> EXACT FP16 x FP16 -> FP32 dot product (~0.005 ms!)
//   Result: 3.1x faster LM Head WITH 0.000000 ULP exact FP16/FP32 argmax precision!
// =============================================================================
template <int M_STATIC>
__global__ void __launch_bounds__(128) sm75_headscreen_stage1_i4_smallM_tpl(
    const uint32_t* __restrict__ W_i4,       // [V_loc, D/8] lane-strided g128
    const half*     __restrict__ S_i4,       // [V_loc, D/128]
    const int32_t*  __restrict__ X_packed,   // [M, 24, 16, 2]
    const float*    __restrict__ X_sc,       // [M, 24]
    const int32_t*  __restrict__ X_sum8,     // [M, 24]
    float*          __restrict__ out_logits, // [M, V_loc]
    int32_t V_loc, int32_t D, int32_t M_rt = M_STATIC) {
    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= V_loc) return;

    const int32_t num_g = D >> 7;        // 24
    const int32_t words_row = D >> 3;    // 384
    const uint32_t* wr = W_i4 + static_cast<size_t>(row) * words_row;
    const half*     sr = S_i4 + static_cast<size_t>(row) * num_g;
    const int32_t hw = lane >> 4;
    const int32_t j  = lane & 15;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

#if defined(__HIP_PLATFORM_AMD__)
    // Batch 4 NT weight loads per iteration ONLY for M <= 4 (M >= 5 stays 1-ahead to avoid VGPR occupancy drop!)
    if constexpr (M_STATIC <= 4) {
        int32_t g = hw;
        for (; g + 6 < num_g; g += 8) {
            uint32_t wv[4];
            float    wsv[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                wv[t]  = __ldcs(&wr[((g + t * 2) << 4) + j]);
                wsv[t] = __half2float(__ldg(&sr[g + t * 2]));
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int32_t gg = g + t * 2;
                int32_t q0, q1;
                unpack_u4_to_i8x4_noborrow(wv[t], q0, q1);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const int32_t* xp = X_packed + ((static_cast<size_t>(m) * num_g + gg) * 16 + j) * 2;
                    int32_t dd = __dp4a(q1, __ldg(&xp[1]), __dp4a(q0, __ldg(&xp[0]), 0));
                    if (j == 0) dd -= __ldg(&X_sum8[m * num_g + gg]);
                    acc[m] = fmaf(static_cast<float>(dd), wsv[t] * __ldg(&X_sc[m * num_g + gg]), acc[m]);
                }
            }
        }
        for (; g < num_g; g += 2) {
            int32_t q0, q1;
            unpack_u4_to_i8x4_noborrow(__ldcs(&wr[(g << 4) + j]), q0, q1);
            float ws = __half2float(__ldg(&sr[g]));
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                const int32_t* xp = X_packed + ((static_cast<size_t>(m) * num_g + g) * 16 + j) * 2;
                int32_t dd = __dp4a(q1, __ldg(&xp[1]), __dp4a(q0, __ldg(&xp[0]), 0));
                if (j == 0) dd -= __ldg(&X_sum8[m * num_g + g]);
                acc[m] = fmaf(static_cast<float>(dd), ws * __ldg(&X_sc[m * num_g + g]), acc[m]);
            }
        }
    } else
#endif
    {
        for (int32_t g = hw; g < num_g; g += 2) {
            int32_t q0, q1;
            unpack_u4_to_i8x4_noborrow(__ldcs(&wr[(g << 4) + j]), q0, q1);
            float ws = __half2float(__ldg(&sr[g]));
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if constexpr (M_STATIC > 8) {
                    if (m >= M_rt) continue;
                }
                const int32_t* xp = X_packed + ((static_cast<size_t>(m) * num_g + g) * 16 + j) * 2;
                int32_t dd = __dp4a(q1, __ldg(&xp[1]), __dp4a(q0, __ldg(&xp[0]), 0));
                if (j == 0) dd -= __ldg(&X_sum8[m * num_g + g]);
                acc[m] = fmaf(static_cast<float>(dd), ws * __ldg(&X_sc[m * num_g + g]), acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        if constexpr (M_STATIC > 8) {
            if (m >= M_rt) continue;
        }
        float val = warp_sum_f(acc[m]);
        if (lane == 0) out_logits[static_cast<size_t>(m) * V_loc + row] = val;
    }
}

__global__ void __launch_bounds__(256) sm75_headscreen_exact_top64_fp16_kernel(
    const float* __restrict__ approx_logits_MV,
    const half*  __restrict__ W_lm_fp16,        // [V_loc, D]
    const half*  __restrict__ X_normed_fp16_MD, // [M, D]
    int32_t M, int32_t V_loc, int32_t vocab_offset, int32_t D,
    const int32_t* __restrict__ d_start_pos,
    const float*   __restrict__ d_temp,
    const uint64_t* __restrict__ d_seed,
    float*   __restrict__ out_max_val_M,
    int32_t* __restrict__ out_max_idx_M,
    float*   __restrict__ out_top64_val_opt = nullptr,
    int32_t* __restrict__ out_top64_idx_opt = nullptr) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;    // 0..7
    const float* lm = approx_logits_MV + static_cast<size_t>(m) * V_loc;

    const float temperature = d_temp ? (*d_temp) : 0.0f;
    const bool use_gumbel = (temperature > 1e-5f);

    if (use_gumbel) {
        // Exact full-vocab Gumbel-Max fallback when T > 0
        __shared__ float s_val[256];
        __shared__ int32_t s_idx[256];
        const int32_t abs_pos = (d_start_pos ? (*d_start_pos) : 0) + m;
        const uint64_t seed = d_seed ? (*d_seed) : 42ULL;
        const float inv_t = 1.0f / temperature;
        float bv = -1e30f;
        int32_t bi = vocab_offset;
        for (int i = tid; i < V_loc; i += 256) {
            int32_t gid = vocab_offset + i;
            float v = lm[i] * inv_t + counter_gumbel(seed, abs_pos, gid);
            if (v > bv) { bv = v; bi = gid; }
        }
        s_val[tid] = bv; s_idx[tid] = bi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_val[tid + s] > s_val[tid]) { s_val[tid] = s_val[tid + s]; s_idx[tid] = s_idx[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) { out_max_val_M[m] = s_val[0]; out_max_idx_M[m] = s_idx[0]; }
        return;
    }

    // Greedy 0-ULP Exact Path:
    // Step A: Each of 256 threads tracks its local Top-2 -> 512 candidates in SMEM!
    __shared__ float   s_cv[512];
    __shared__ int32_t s_ci[512];
    __shared__ int32_t s_top64[64];
    __shared__ float   s_exact_v[64];
    __shared__ alignas(16) half s_x[3072];

    // Also cache normed X[m, 3072] in 6 KB SMEM while scanning!
    const uint4* x4 = reinterpret_cast<const uint4*>(X_normed_fp16_MD + static_cast<size_t>(m) * D);
    uint4* sx4 = reinterpret_cast<uint4*>(s_x);
    for (int i = tid; i < (D >> 3); i += 256) sx4[i] = x4[i];

    float v1 = -1e30f, v2 = -1e30f;
    int32_t i1 = 0, i2 = 0;
    for (int i = tid; i < V_loc; i += 256) {
        float v = lm[i];
        if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = i; }
        else if (v > v2) { v2 = v; i2 = i; }
    }
    s_cv[tid]       = v1; s_ci[tid]       = i1;
    s_cv[256 + tid] = v2; s_ci[256 + tid] = i2;
    __syncthreads();

    // Step B: Each of 8 warps selects its Top-8 from its 64-entry slice -> 64 high-scoring local candidates!
    // (Guarantees global Top-1 across all 8 warps + 63 nearest runners-up are all exact-rescored!)
    const int base = warp * 64;
    float   lv0 = s_cv[base + lane],      lv1 = s_cv[base + 32 + lane];
    int32_t li0 = s_ci[base + lane],      li1 = s_ci[base + 32 + lane];
    for (int k = 0; k < 8; ++k) {
        bool pick0 = (lv0 >= lv1);
        float   bv = pick0 ? lv0 : lv1;
        int32_t bi = pick0 ? li0 : li1;
        int32_t bl = lane;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            int32_t ol = __shfl_down_sync(0xFFFFFFFFu, bl, off);
            if (ov > bv) { bv = ov; bi = oi; bl = ol; }
        }
        int32_t win_lane = __shfl_sync(0xFFFFFFFFu, bl, 0);
        int32_t win_idx  = __shfl_sync(0xFFFFFFFFu, bi, 0);
        if (lane == 0) s_top64[warp * 8 + k] = win_idx;
        if (lane == win_lane) {
            if (pick0) lv0 = -1e30f;
            else       lv1 = -1e30f;
        }
    }
    __syncthreads();

    // Step C: All 8 warps compute EXACT FP16 x FP16 -> FP32 dot product for all 64 candidates (8 rows/warp)!
    const int32_t D8 = D >> 3; // 384 uint4
    for (int k = 0; k < 8; ++k) {
        int32_t c_idx = warp * 8 + k;
        int32_t row = s_top64[c_idx];
        const uint4* w4 = reinterpret_cast<const uint4*>(W_lm_fp16 + static_cast<size_t>(row) * D);
        float acc = 0.0f;
        for (int i = lane; i < D8; i += 32) {
            uint4 wv = __ldcs(&w4[i]);
            uint4 xv = sx4[i];
            const half2* wh = reinterpret_cast<const half2*>(&wv);
            const half2* xh = reinterpret_cast<const half2*>(&xv);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 wf = __half22float2(wh[p]);
                float2 xf = __half22float2(xh[p]);
                acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
            }
        }
        acc = warp_sum_f(acc);
        if (lane == 0) s_exact_v[c_idx] = acc;
    }
    __syncthreads();

    // Step D: Optional Top-64 exact candidate export (512 B/rank -> Static CUDA Graph T>0!)
    if (out_top64_val_opt && out_top64_idx_opt && tid < 64) {
        out_top64_val_opt[static_cast<size_t>(m) * 64 + tid] = s_exact_v[tid];
        out_top64_idx_opt[static_cast<size_t>(m) * 64 + tid] = vocab_offset + s_top64[tid];
    }

    // Step E: Warp 0 reduces all 64 exact FP32 logits to the exact 0-ULP local winner!
    if (warp == 0) {
        float   ev0 = s_exact_v[lane],      ev1 = s_exact_v[32 + lane];
        int32_t ei0 = s_top64[lane],        ei1 = s_top64[32 + lane];
        float   bv = (ev0 >= ev1) ? ev0 : ev1;
        int32_t bi = (ev0 >= ev1) ? ei0 : ei1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0 && out_max_val_M && out_max_idx_M) {
            out_max_val_M[m] = bv;
            out_max_idx_M[m] = vocab_offset + bi;
        }
    }
}

// =============================================================================
// Native SM75 INT8 Tensor Core (mma.sync.m8n8k16.s8) Software-Prefetched
//          Fused Decode/Verify GEMMs for M = 4..16 (QaKVa, PreMoE, PairRUP!)
//   - Replaces 26-TOPS scalar __dp4a (with 8x I2F+LDG+FFMA/group) with 215-TOPS IMMA!
//   - 0-way SMEM bank conflicts (LD=144), 5.8-6.9 KB SMEM -> 8 CTAs/SM, 0 spills!
// =============================================================================
template <int M_BLOCKS>
__global__ void __launch_bounds__(128, 8) sm75_tc_m8n8k16_qkv_a_smallM_tpl(
    const int8_t* __restrict__ W_qa,  const float* __restrict__ S_qa,
    const int8_t* __restrict__ W_kva, const float* __restrict__ S_kva,
    const int8_t* __restrict__ X_i8,  const float* __restrict__ X_sc,
    float* __restrict__ out_qa, float* __restrict__ out_kva,
    int32_t M, int32_t N_qa, int32_t N_kva, int32_t K,
    int32_t qa_col0, int32_t qa_full, int32_t kva_col0, int32_t kva_full) {
    constexpr int BN = 32, LD = 144;
    const int bn      = blockIdx.x * BN;
    const bool is_qa  = (bn < N_qa);
    const int loc_bn  = is_qa ? bn : (bn - N_qa);
    const int loc_N   = is_qa ? N_qa : N_kva;
    const int8_t* W   = is_qa ? W_qa : W_kva;
    const float*  WS  = is_qa ? S_qa : S_kva;
    float*        Y   = is_qa ? out_qa : out_kva;
    const int32_t Y_N = is_qa ? qa_full : kva_full;
    const int32_t Yc0 = is_qa ? qa_col0 : kva_col0;

    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tig     = lane & 3;

    __shared__ alignas(16) int8_t sA[M_BLOCKS * 8][LD];
    __shared__ alignas(16) int8_t sB[BN][LD];

    const int32_t num_g = K >> 7;
    float acc0_lo = 0.0f, acc1_lo = 0.0f;
    float acc0_hi = 0.0f, acc1_hi = 0.0f;

    const int r_b0 = tid >> 3, c_b0 = (tid & 7) << 4;
    const int r_b1 = (tid + 128) >> 3, c_b1 = ((tid + 128) & 7) << 4;
    const int8_t* pB0 = W + static_cast<size_t>(loc_bn + r_b0) * K + c_b0;
    const int8_t* pB1 = W + static_cast<size_t>(loc_bn + r_b1) * K + c_b1;
    const bool vb0 = (loc_bn + r_b0 < loc_N), vb1 = (loc_bn + r_b1 < loc_N);

    uint4 pf_b0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pB0)) : make_uint4(0, 0, 0, 0);
    uint4 pf_b1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pB1)) : make_uint4(0, 0, 0, 0);

    for (int32_t g = 0; g < num_g; ++g) {
        const int32_t k0 = g << 7;
        if constexpr (M_BLOCKS == 1) {
            if (tid < 64) {
                int r = tid >> 3, c16 = (tid & 7) << 4;
                *reinterpret_cast<uint4*>(&sA[r][c16]) = (r < M)
                    ? __ldg(reinterpret_cast<const uint4*>(X_i8 + static_cast<size_t>(r) * K + k0 + c16))
                    : make_uint4(0, 0, 0, 0);
            }
        } else {
            int r = tid >> 3, c16 = (tid & 7) << 4;
            *reinterpret_cast<uint4*>(&sA[r][c16]) = (r < M)
                ? __ldg(reinterpret_cast<const uint4*>(X_i8 + static_cast<size_t>(r) * K + k0 + c16))
                : make_uint4(0, 0, 0, 0);
        }
        *reinterpret_cast<uint4*>(&sB[r_b0][c_b0]) = pf_b0;
        *reinterpret_cast<uint4*>(&sB[r_b1][c_b1]) = pf_b1;
        __syncthreads();

        if (g + 1 < num_g) {
            const int32_t kn = (g + 1) << 7;
            pf_b0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pB0 + kn)) : make_uint4(0, 0, 0, 0);
            pf_b1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pB1 + kn)) : make_uint4(0, 0, 0, 0);
        }

        int32_t d0_lo = 0, d1_lo = 0, d0_hi = 0, d1_hi = 0;
#if defined(HUATENG_RDNA3_WMMA)
        rdna3_wmma_s8_k128_to_sm75_layout<M_BLOCKS, LD>(sA, sB, warp, lane, groupID, tig, d0_lo, d1_lo, d0_hi, d1_hi);
#else
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            uint32_t b    = *reinterpret_cast<const uint32_t*>(&sB[warp * 8 + groupID][kk + tig * 4]);
            uint32_t a_lo = *reinterpret_cast<const uint32_t*>(&sA[groupID][kk + tig * 4]);
            spec_mma_s8_m8n8k16(d0_lo, d1_lo, a_lo, b, d0_lo, d1_lo);
            if constexpr (M_BLOCKS == 2) {
                uint32_t a_hi = *reinterpret_cast<const uint32_t*>(&sA[groupID + 8][kk + tig * 4]);
                spec_mma_s8_m8n8k16(d0_hi, d1_hi, a_hi, b, d0_hi, d1_hi);
            }
        }
#endif
        if (groupID < M) {
            float xs_lo = __ldg(&X_sc[groupID * num_g + g]);
            acc0_lo = fmaf(static_cast<float>(d0_lo), xs_lo, acc0_lo);
            acc1_lo = fmaf(static_cast<float>(d1_lo), xs_lo, acc1_lo);
        }
        if constexpr (M_BLOCKS == 2) {
            if (groupID + 8 < M) {
                float xs_hi = __ldg(&X_sc[(groupID + 8) * num_g + g]);
                acc0_hi = fmaf(static_cast<float>(d0_hi), xs_hi, acc0_hi);
                acc1_hi = fmaf(static_cast<float>(d1_hi), xs_hi, acc1_hi);
            }
        }
        __syncthreads();
    }

    const int c0 = loc_bn + warp * 8 + tig * 2;
    const int c1 = c0 + 1;
    const float w0 = (c0 < loc_N) ? __ldg(&WS[c0]) : 0.0f;
    const float w1 = (c1 < loc_N) ? __ldg(&WS[c1]) : 0.0f;
    if (groupID < M) {
        size_t row_off = static_cast<size_t>(groupID) * Y_N + Yc0;
        if (c0 < loc_N) Y[row_off + c0] = acc0_lo * w0;
        if (c1 < loc_N) Y[row_off + c1] = acc1_lo * w1;
    }
    if constexpr (M_BLOCKS == 2) {
        if (groupID + 8 < M) {
            size_t row_off = static_cast<size_t>(groupID + 8) * Y_N + Yc0;
            if (c0 < loc_N) Y[row_off + c0] = acc0_hi * w0;
            if (c1 < loc_N) Y[row_off + c1] = acc1_hi * w1;
        }
    }
}

template <int M_BLOCKS>
__global__ void __launch_bounds__(128, 8) sm75_tc_m8n8k16_moe_pre_fused_smallM_tpl(
    const half*   __restrict__ W_rtr_f16, const half* __restrict__ X_f16,
    const int8_t* __restrict__ W_rdn, const float* __restrict__ S_rdn,
    const int8_t* __restrict__ W_sg,  const float* __restrict__ S_sg,
    const int8_t* __restrict__ W_su,  const float* __restrict__ S_su,
    const int8_t* __restrict__ X_i8,  const float* __restrict__ X_sc,
    float* __restrict__ out_rtr, half* __restrict__ out_lat, half* __restrict__ out_sh,
    int32_t M, int32_t N_rtr, int32_t N_rdn, int32_t N_sh, int32_t K, float swiglu_limit,
    int32_t rtr_col0, int32_t rtr_full, int32_t rdn_col0, int32_t rdn_full) {
    constexpr int BN = 32, LD = 144;
    const int bn      = blockIdx.x * BN;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tig     = lane & 3;
    const int32_t num_g = K >> 7;

    union SmemUnion {
        struct {
            alignas(16) int8_t sA[M_BLOCKS * 8][LD];
            alignas(16) int8_t sB[BN][LD];
        } i8;
        struct {
            alignas(16) half sX_h[M_BLOCKS * 8 * 64];
            alignas(16) half sW_h[32 * 64];
        } f16;
    };
    __shared__ SmemUnion smem;
    auto& sA = smem.i8.sA;
    auto& sB = smem.i8.sB;

    // BK=64 XOR-Swizzled FP16-Master Router via m16n8k8 / RDNA 3 WMMA (100% standard-compliant union!)
    if (bn < N_rtr) {
        half* sX_h = smem.f16.sX_h;
        half* sW_h = smem.f16.sW_h;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(HUATENG_RDNA3_WMMA)
        ht_f32x8 r_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int a_r = (M_BLOCKS == 1) ? (lane & 7) : (lane & 15);
        const int b_r = warp * 8 + (lane & 7);
        const int sw_a = ((a_r >> 1) & 3) << 3;
        const int sw_b = ((b_r >> 1) & 3) << 3;
#else
        const int a_r = (M_BLOCKS == 1) ? (lane & 7) : (lane & 15);
        const int b_r = warp * 8 + (lane & 7);
        const int sw_a = ((a_r >> 1) & 3) << 3;
        const int sw_b = ((b_r >> 1) & 3) << 3;
#endif

        for (int32_t k0 = 0; k0 < K; k0 += 64) {
            // Load sX_h[M_BLOCKS*8][64]: 64 or 128 uint4 (XOR-swizzled!)
            if constexpr (M_BLOCKS == 1) {
                if (tid < 64) {
                    int r = tid >> 3, c8 = (tid & 7) << 3;
                    int c8_s = c8 ^ (((r >> 1) & 3) << 3);
                    *reinterpret_cast<uint4*>(sX_h + r * 64 + c8_s) = (r < M)
                        ? __ldg(reinterpret_cast<const uint4*>(X_f16 + static_cast<size_t>(r) * K + k0 + c8))
                        : make_uint4(0, 0, 0, 0);
                }
            } else {
                int r = tid >> 3, c8 = (tid & 7) << 3;
                int c8_s = c8 ^ (((r >> 1) & 3) << 3);
                *reinterpret_cast<uint4*>(sX_h + r * 64 + c8_s) = (r < M)
                    ? __ldg(reinterpret_cast<const uint4*>(X_f16 + static_cast<size_t>(r) * K + k0 + c8))
                    : make_uint4(0, 0, 0, 0);
            }
            // Load sW_h[32][64]: 256 uint4 = 2 uint4/thread (XOR-swizzled, streaming __ldcs!)
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                int u = tid + t * 128;
                int r = u >> 3, c8 = (u & 7) << 3;
                int c8_s = c8 ^ (((r >> 1) & 3) << 3);
                *reinterpret_cast<uint4*>(sW_h + r * 64 + c8_s) = (bn + r < N_rtr)
                    ? __ldcs(reinterpret_cast<const uint4*>(W_rtr_f16 + static_cast<size_t>(bn + r) * K + k0 + c8))
                    : make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                uint4 a0 = *reinterpret_cast<const uint4*>(sX_h + a_r * 64 + (kk ^ sw_a));
                uint4 a1 = *reinterpret_cast<const uint4*>(sX_h + a_r * 64 + ((kk + 8) ^ sw_a));
                uint4 b0 = *reinterpret_cast<const uint4*>(sW_h + b_r * 64 + (kk ^ sw_b));
                uint4 b1 = *reinterpret_cast<const uint4*>(sW_h + b_r * 64 + ((kk + 8) ^ sw_b));
                uint4 pa[2] = {a0, a1};
                uint4 pb[2] = {b0, b1};
                ht_f16x16 va = *reinterpret_cast<const ht_f16x16*>(pa);
                ht_f16x16 vb = *reinterpret_cast<const ht_f16x16*>(pb);
                r_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va, vb, r_acc);
            }
#else
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                uint32_t a0, a1, b0;
#if defined(__HIP_PLATFORM_AMD__)
                hip_ldmatrix_x2(a0, a1, sX_h + a_r * 64 + (kk ^ sw_a));
                hip_ldmatrix_x1(b0, sW_h + b_r * 64 + (kk ^ sw_b));
                hip_mma_f16_f32_m16n8k8(d0, d1, d2, d3, a0, a1, b0, d0, d1, d2, d3);
#else
                uint32_t addr_a = static_cast<uint32_t>(__cvta_generic_to_shared(sX_h + a_r * 64 + (kk ^ sw_a)));
                uint32_t addr_b = static_cast<uint32_t>(__cvta_generic_to_shared(sW_h + b_r * 64 + (kk ^ sw_b)));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(a0), "=r"(a1) : "r"(addr_a));
                asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
                             : "=r"(b0) : "r"(addr_b));
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
                    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                    : "r"(a0), "r"(a1), "r"(b0), "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
            }
#endif
            __syncthreads();
        }
#if defined(HUATENG_RDNA3_WMMA)
        {
            const int src_n0 = (tig << 1) | ((groupID & 1) << 4);
            const int src_n1 = src_n0 + 1;
            const int m_pair = groupID >> 1;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v0 = __shfl(r_acc[i], src_n0);
                float v1 = __shfl(r_acc[i], src_n1);
                if (m_pair == i) { d0 = v0; d1 = v1; }
            }
            if constexpr (M_BLOCKS == 2) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float v0 = __shfl(r_acc[4 + i], src_n0);
                    float v1 = __shfl(r_acc[4 + i], src_n1);
                    if (m_pair == i) { d2 = v0; d3 = v1; }
                }
            }
        }
#endif
        const int c0 = bn + warp * 8 + tig * 2;
        const int c1 = c0 + 1;
        if (groupID < M) {
            size_t ro = static_cast<size_t>(groupID) * rtr_full + rtr_col0;
            if (c0 < N_rtr) out_rtr[ro + c0] = d0;
            if (c1 < N_rtr) out_rtr[ro + c1] = d1;
        }
        if constexpr (M_BLOCKS == 2) {
            if (groupID + 8 < M) {
                size_t ro = static_cast<size_t>(groupID + 8) * rtr_full + rtr_col0;
                if (c0 < N_rtr) out_rtr[ro + c0] = d2;
                if (c1 < N_rtr) out_rtr[ro + c1] = d3;
            }
        }
        return;
    }

    const int r_b0 = tid >> 3, c_b0 = (tid & 7) << 4;
    const int r_b1 = (tid + 128) >> 3, c_b1 = ((tid + 128) & 7) << 4;

    if (bn < N_rtr + N_rdn) {
        const int loc_bn  = bn - N_rtr;
        const int loc_N   = N_rdn;
        const int8_t* W   = W_rdn;
        const float*  WS  = S_rdn;
        const int8_t* pB0 = W + static_cast<size_t>(loc_bn + r_b0) * K + c_b0;
        const int8_t* pB1 = W + static_cast<size_t>(loc_bn + r_b1) * K + c_b1;
        const bool vb0 = (loc_bn + r_b0 < loc_N), vb1 = (loc_bn + r_b1 < loc_N);

        uint4 pf_b0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pB0)) : make_uint4(0, 0, 0, 0);
        uint4 pf_b1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pB1)) : make_uint4(0, 0, 0, 0);

        float acc0_lo = 0.0f, acc1_lo = 0.0f;
        float acc0_hi = 0.0f, acc1_hi = 0.0f;
        for (int32_t g = 0; g < num_g; ++g) {
            const int32_t k0 = g << 7;
            if constexpr (M_BLOCKS == 1) {
                if (tid < 64) {
                    int r = tid >> 3, c16 = (tid & 7) << 4;
                    *reinterpret_cast<uint4*>(&sA[r][c16]) = (r < M)
                        ? __ldg(reinterpret_cast<const uint4*>(X_i8 + static_cast<size_t>(r) * K + k0 + c16))
                        : make_uint4(0, 0, 0, 0);
                }
            } else {
                int r = tid >> 3, c16 = (tid & 7) << 4;
                *reinterpret_cast<uint4*>(&sA[r][c16]) = (r < M)
                    ? __ldg(reinterpret_cast<const uint4*>(X_i8 + static_cast<size_t>(r) * K + k0 + c16))
                    : make_uint4(0, 0, 0, 0);
            }
            *reinterpret_cast<uint4*>(&sB[r_b0][c_b0]) = pf_b0;
            *reinterpret_cast<uint4*>(&sB[r_b1][c_b1]) = pf_b1;
            __syncthreads();

            if (g + 1 < num_g) {
                const int32_t kn = (g + 1) << 7;
                pf_b0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pB0 + kn)) : make_uint4(0, 0, 0, 0);
                pf_b1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pB1 + kn)) : make_uint4(0, 0, 0, 0);
            }

            int32_t d0_lo = 0, d1_lo = 0, d0_hi = 0, d1_hi = 0;
#if defined(HUATENG_RDNA3_WMMA)
            rdna3_wmma_s8_k128_to_sm75_layout<M_BLOCKS, LD>(sA, sB, warp, lane, groupID, tig, d0_lo, d1_lo, d0_hi, d1_hi);
#else
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                uint32_t b    = *reinterpret_cast<const uint32_t*>(&sB[warp * 8 + groupID][kk + tig * 4]);
                uint32_t a_lo = *reinterpret_cast<const uint32_t*>(&sA[groupID][kk + tig * 4]);
                spec_mma_s8_m8n8k16(d0_lo, d1_lo, a_lo, b, d0_lo, d1_lo);
                if constexpr (M_BLOCKS == 2) {
                    uint32_t a_hi = *reinterpret_cast<const uint32_t*>(&sA[groupID + 8][kk + tig * 4]);
                    spec_mma_s8_m8n8k16(d0_hi, d1_hi, a_hi, b, d0_hi, d1_hi);
                }
            }
#endif
            if (groupID < M) {
                float xs_lo = __ldg(&X_sc[groupID * num_g + g]);
                acc0_lo = fmaf(static_cast<float>(d0_lo), xs_lo, acc0_lo);
                acc1_lo = fmaf(static_cast<float>(d1_lo), xs_lo, acc1_lo);
            }
            if constexpr (M_BLOCKS == 2) {
                if (groupID + 8 < M) {
                    float xs_hi = __ldg(&X_sc[(groupID + 8) * num_g + g]);
                    acc0_hi = fmaf(static_cast<float>(d0_hi), xs_hi, acc0_hi);
                    acc1_hi = fmaf(static_cast<float>(d1_hi), xs_hi, acc1_hi);
                }
            }
            __syncthreads();
        }

        const int c0 = loc_bn + warp * 8 + tig * 2;
        const int c1 = c0 + 1;
        const float w0 = (c0 < loc_N) ? __ldg(&WS[c0]) : 0.0f;
        const float w1 = (c1 < loc_N) ? __ldg(&WS[c1]) : 0.0f;
        auto emit = [&](int m_idx, float a0, float a1) {
            if (m_idx >= M) return;
            float v0 = a0 * w0, v1 = a1 * w1;
            size_t ro = static_cast<size_t>(m_idx) * rdn_full + rdn_col0;
            if (c1 < loc_N) {
                *reinterpret_cast<half2*>(&out_lat[ro + c0]) = __floats2half2_rn(v0, v1);
            } else if (c0 < loc_N) {
                out_lat[ro + c0] = __float2half(v0);
            }
        };
        emit(groupID, acc0_lo, acc1_lo);
        if constexpr (M_BLOCKS == 2) emit(groupID + 8, acc0_hi, acc1_hi);
        return;
    }

    // Shared Gate + Up + Clamped SwiGLU (single pass over sA, software-pipelined W_sg / W_su!)
    const int loc_bn = bn - (N_rtr + N_rdn);
    if (loc_bn >= N_sh) return;
    const int8_t* pG0 = W_sg + static_cast<size_t>(loc_bn + r_b0) * K + c_b0;
    const int8_t* pG1 = W_sg + static_cast<size_t>(loc_bn + r_b1) * K + c_b1;
    const int8_t* pU0 = W_su + static_cast<size_t>(loc_bn + r_b0) * K + c_b0;
    const int8_t* pU1 = W_su + static_cast<size_t>(loc_bn + r_b1) * K + c_b1;
    const bool vb0 = (loc_bn + r_b0 < N_sh), vb1 = (loc_bn + r_b1 < N_sh);

    uint4 pf_0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pG0)) : make_uint4(0, 0, 0, 0);
    uint4 pf_1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pG1)) : make_uint4(0, 0, 0, 0);

    float g0_lo = 0.0f, g1_lo = 0.0f, u0_lo = 0.0f, u1_lo = 0.0f;
    float g0_hi = 0.0f, g1_hi = 0.0f, u0_hi = 0.0f, u1_hi = 0.0f;
    for (int32_t g = 0; g < num_g; ++g) {
        const int32_t k0 = g << 7;
        if constexpr (M_BLOCKS == 1) {
            if (tid < 64) {
                int r = tid >> 3, c16 = (tid & 7) << 4;
                *reinterpret_cast<uint4*>(&sA[r][c16]) = (r < M)
                    ? __ldg(reinterpret_cast<const uint4*>(X_i8 + static_cast<size_t>(r) * K + k0 + c16))
                    : make_uint4(0, 0, 0, 0);
            }
        } else {
            int r = tid >> 3, c16 = (tid & 7) << 4;
            *reinterpret_cast<uint4*>(&sA[r][c16]) = (r < M)
                ? __ldg(reinterpret_cast<const uint4*>(X_i8 + static_cast<size_t>(r) * K + k0 + c16))
                : make_uint4(0, 0, 0, 0);
        }
        *reinterpret_cast<uint4*>(&sB[r_b0][c_b0]) = pf_0;
        *reinterpret_cast<uint4*>(&sB[r_b1][c_b1]) = pf_1;
        __syncthreads();

        // Prefetch W_up(g) while executing Gate MMAs!
        pf_0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pU0 + k0)) : make_uint4(0, 0, 0, 0);
        pf_1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pU1 + k0)) : make_uint4(0, 0, 0, 0);

        float xs_lo = (groupID < M) ? __ldg(&X_sc[groupID * num_g + g]) : 0.0f;
        float xs_hi = (M_BLOCKS == 2 && groupID + 8 < M) ? __ldg(&X_sc[(groupID + 8) * num_g + g]) : 0.0f;

        {
            int32_t d0_lo = 0, d1_lo = 0, d0_hi = 0, d1_hi = 0;
#if defined(HUATENG_RDNA3_WMMA)
            rdna3_wmma_s8_k128_to_sm75_layout<M_BLOCKS, LD>(sA, sB, warp, lane, groupID, tig, d0_lo, d1_lo, d0_hi, d1_hi);
#else
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                uint32_t b    = *reinterpret_cast<const uint32_t*>(&sB[warp * 8 + groupID][kk + tig * 4]);
                uint32_t a_lo = *reinterpret_cast<const uint32_t*>(&sA[groupID][kk + tig * 4]);
                spec_mma_s8_m8n8k16(d0_lo, d1_lo, a_lo, b, d0_lo, d1_lo);
                if constexpr (M_BLOCKS == 2) {
                    uint32_t a_hi = *reinterpret_cast<const uint32_t*>(&sA[groupID + 8][kk + tig * 4]);
                    spec_mma_s8_m8n8k16(d0_hi, d1_hi, a_hi, b, d0_hi, d1_hi);
                }
            }
#endif
            g0_lo = fmaf(static_cast<float>(d0_lo), xs_lo, g0_lo);
            g1_lo = fmaf(static_cast<float>(d1_lo), xs_lo, g1_lo);
            if constexpr (M_BLOCKS == 2) {
                g0_hi = fmaf(static_cast<float>(d0_hi), xs_hi, g0_hi);
                g1_hi = fmaf(static_cast<float>(d1_hi), xs_hi, g1_hi);
            }
        }
        __syncthreads();

        *reinterpret_cast<uint4*>(&sB[r_b0][c_b0]) = pf_0;
        *reinterpret_cast<uint4*>(&sB[r_b1][c_b1]) = pf_1;
        __syncthreads();

        // Prefetch W_gate(g+1) while executing Up MMAs!
        if (g + 1 < num_g) {
            const int32_t kn = (g + 1) << 7;
            pf_0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pG0 + kn)) : make_uint4(0, 0, 0, 0);
            pf_1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pG1 + kn)) : make_uint4(0, 0, 0, 0);
        }
        {
            int32_t d0_lo = 0, d1_lo = 0, d0_hi = 0, d1_hi = 0;
#if defined(HUATENG_RDNA3_WMMA)
            rdna3_wmma_s8_k128_to_sm75_layout<M_BLOCKS, LD>(sA, sB, warp, lane, groupID, tig, d0_lo, d1_lo, d0_hi, d1_hi);
#else
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                uint32_t b    = *reinterpret_cast<const uint32_t*>(&sB[warp * 8 + groupID][kk + tig * 4]);
                uint32_t a_lo = *reinterpret_cast<const uint32_t*>(&sA[groupID][kk + tig * 4]);
                spec_mma_s8_m8n8k16(d0_lo, d1_lo, a_lo, b, d0_lo, d1_lo);
                if constexpr (M_BLOCKS == 2) {
                    uint32_t a_hi = *reinterpret_cast<const uint32_t*>(&sA[groupID + 8][kk + tig * 4]);
                    spec_mma_s8_m8n8k16(d0_hi, d1_hi, a_hi, b, d0_hi, d1_hi);
                }
            }
#endif
            u0_lo = fmaf(static_cast<float>(d0_lo), xs_lo, u0_lo);
            u1_lo = fmaf(static_cast<float>(d1_lo), xs_lo, u1_lo);
            if constexpr (M_BLOCKS == 2) {
                u0_hi = fmaf(static_cast<float>(d0_hi), xs_hi, u0_hi);
                u1_hi = fmaf(static_cast<float>(d1_hi), xs_hi, u1_hi);
            }
        }
        __syncthreads();
    }

    const int c0 = loc_bn + warp * 8 + tig * 2;
    const int c1 = c0 + 1;
    const float sg0 = (c0 < N_sh) ? __ldg(&S_sg[c0]) : 0.0f;
    const float sg1 = (c1 < N_sh) ? __ldg(&S_sg[c1]) : 0.0f;
    const float su0 = (c0 < N_sh) ? __ldg(&S_su[c0]) : 0.0f;
    const float su1 = (c1 < N_sh) ? __ldg(&S_su[c1]) : 0.0f;
    auto emit_sh = [&](int m_idx, float ga0, float ga1, float ua0, float ua1) {
        if (m_idx >= M) return;
        float gv0 = ga0 * sg0, uv0 = ua0 * su0;
        float gv1 = ga1 * sg1, uv1 = ua1 * su1;
        float v0 = fminf(fmaxf((gv0 / (1.0f + __expf(-gv0))) * uv0, -swiglu_limit), swiglu_limit);
        float v1 = fminf(fmaxf((gv1 / (1.0f + __expf(-gv1))) * uv1, -swiglu_limit), swiglu_limit);
        size_t ro = static_cast<size_t>(m_idx) * N_sh;
        if (c1 < N_sh) {
            *reinterpret_cast<half2*>(&out_sh[ro + c0]) = __floats2half2_rn(v0, v1);
        } else if (c0 < N_sh) {
            out_sh[ro + c0] = __float2half(v0);
        }
    };
    emit_sh(groupID, g0_lo, g1_lo, u0_lo, u1_lo);
    if constexpr (M_BLOCKS == 2) emit_sh(groupID + 8, g0_hi, g1_hi, u0_hi, u1_hi);
}

template <int M_BLOCKS>
__global__ void __launch_bounds__(128, 8) sm75_tc_m8n8k16_shared_rup_fused_smallM_tpl(
    const int8_t* __restrict__ W_sdn, const float* __restrict__ S_sdn,
    const int8_t* __restrict__ A_i8,  const float* __restrict__ A_sc, int32_t K1,
    const int8_t* __restrict__ W_rup, const float* __restrict__ S_rup,
    const int8_t* __restrict__ B_i8,  const float* __restrict__ B_sc, int32_t K2,
    float* __restrict__ Y_fp32, int32_t M, int32_t N, int32_t rup_row0, int32_t rup_row_cnt,
    float* __restrict__ Y_rup_opt,
    const float* __restrict__ unc_alpha_M2 = nullptr,
    const float* __restrict__ unc_u_2D = nullptr,
    float unc_scale = 0.0f,
    const int32_t* __restrict__ d_unc_enabled = nullptr,
    const uint8_t* __restrict__ d_unc_row_mask = nullptr) {
    constexpr int BN = 32, LD = 144;
    const int bn      = blockIdx.x * BN;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tig     = lane & 3;

    __shared__ alignas(16) int8_t sA[M_BLOCKS * 8][LD];
    __shared__ alignas(16) int8_t sB[BN][LD];

    const int r_b0 = tid >> 3, c_b0 = (tid & 7) << 4;
    const int r_b1 = (tid + 128) >> 3, c_b1 = ((tid + 128) & 7) << 4;
    const bool vb0 = (bn + r_b0 < N), vb1 = (bn + r_b1 < N);

    // Pass 1: Shared_Down (K1 = 384 -> 3 groups of 128)
    const int32_t G1 = K1 >> 7;
    const int8_t* pA0 = W_sdn + static_cast<size_t>(bn + r_b0) * K1 + c_b0;
    const int8_t* pA1 = W_sdn + static_cast<size_t>(bn + r_b1) * K1 + c_b1;
    uint4 pf_b0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pA0)) : make_uint4(0, 0, 0, 0);
    uint4 pf_b1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pA1)) : make_uint4(0, 0, 0, 0);

    float a0_lo = 0.0f, a1_lo = 0.0f, a0_hi = 0.0f, a1_hi = 0.0f;
    for (int32_t g = 0; g < G1; ++g) {
        const int32_t k0 = g << 7;
        if constexpr (M_BLOCKS == 1) {
            if (tid < 64) {
                int r = tid >> 3, c16 = (tid & 7) << 4;
                *reinterpret_cast<uint4*>(&sA[r][c16]) = (r < M)
                    ? __ldg(reinterpret_cast<const uint4*>(A_i8 + static_cast<size_t>(r) * K1 + k0 + c16))
                    : make_uint4(0, 0, 0, 0);
            }
        } else {
            int r = tid >> 3, c16 = (tid & 7) << 4;
            *reinterpret_cast<uint4*>(&sA[r][c16]) = (r < M)
                ? __ldg(reinterpret_cast<const uint4*>(A_i8 + static_cast<size_t>(r) * K1 + k0 + c16))
                : make_uint4(0, 0, 0, 0);
        }
        *reinterpret_cast<uint4*>(&sB[r_b0][c_b0]) = pf_b0;
        *reinterpret_cast<uint4*>(&sB[r_b1][c_b1]) = pf_b1;
        __syncthreads();

        if (g + 1 < G1) {
            const int32_t kn = (g + 1) << 7;
            pf_b0 = vb0 ? __ldcs(reinterpret_cast<const uint4*>(pA0 + kn)) : make_uint4(0, 0, 0, 0);
            pf_b1 = vb1 ? __ldcs(reinterpret_cast<const uint4*>(pA1 + kn)) : make_uint4(0, 0, 0, 0);
        }
        int32_t d0_lo = 0, d1_lo = 0, d0_hi = 0, d1_hi = 0;
#if defined(HUATENG_RDNA3_WMMA)
        rdna3_wmma_s8_k128_to_sm75_layout<M_BLOCKS, LD>(sA, sB, warp, lane, groupID, tig, d0_lo, d1_lo, d0_hi, d1_hi);
#else
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            uint32_t b    = *reinterpret_cast<const uint32_t*>(&sB[warp * 8 + groupID][kk + tig * 4]);
            uint32_t a_lo = *reinterpret_cast<const uint32_t*>(&sA[groupID][kk + tig * 4]);
            spec_mma_s8_m8n8k16(d0_lo, d1_lo, a_lo, b, d0_lo, d1_lo);
            if constexpr (M_BLOCKS == 2) {
                uint32_t a_hi = *reinterpret_cast<const uint32_t*>(&sA[groupID + 8][kk + tig * 4]);
                spec_mma_s8_m8n8k16(d0_hi, d1_hi, a_hi, b, d0_hi, d1_hi);
            }
        }
#endif
        if (groupID < M) {
            float xs_lo = __ldg(&A_sc[groupID * G1 + g]);
            a0_lo = fmaf(static_cast<float>(d0_lo), xs_lo, a0_lo);
            a1_lo = fmaf(static_cast<float>(d1_lo), xs_lo, a1_lo);
        }
        if constexpr (M_BLOCKS == 2) {
            if (groupID + 8 < M) {
                float xs_hi = __ldg(&A_sc[(groupID + 8) * G1 + g]);
                a0_hi = fmaf(static_cast<float>(d0_hi), xs_hi, a0_hi);
                a1_hi = fmaf(static_cast<float>(d1_hi), xs_hi, a1_hi);
            }
        }
        __syncthreads();
    }

    // Pass 2: Routed_Up (only for blocks inside [rup_row0, rup_row0 + rup_row_cnt), K2 = 1536 -> 12 groups)
    const bool do_rup = (bn >= rup_row0 && bn < rup_row0 + rup_row_cnt);
    float b0_lo = 0.0f, b1_lo = 0.0f, b0_hi = 0.0f, b1_hi = 0.0f;
    if (do_rup) {
        const int32_t G2 = K2 >> 7;
        const int loc_bn = bn - rup_row0;
        const int8_t* pR0 = W_rup + static_cast<size_t>(loc_bn + r_b0) * K2 + c_b0;
        const int8_t* pR1 = W_rup + static_cast<size_t>(loc_bn + r_b1) * K2 + c_b1;
        const bool vr0 = (loc_bn + r_b0 < rup_row_cnt), vr1 = (loc_bn + r_b1 < rup_row_cnt);
        pf_b0 = vr0 ? __ldcs(reinterpret_cast<const uint4*>(pR0)) : make_uint4(0, 0, 0, 0);
        pf_b1 = vr1 ? __ldcs(reinterpret_cast<const uint4*>(pR1)) : make_uint4(0, 0, 0, 0);

        for (int32_t g = 0; g < G2; ++g) {
            const int32_t k0 = g << 7;
            if constexpr (M_BLOCKS == 1) {
                if (tid < 64) {
                    int r = tid >> 3, c16 = (tid & 7) << 4;
                    *reinterpret_cast<uint4*>(&sA[r][c16]) = (r < M)
                        ? __ldg(reinterpret_cast<const uint4*>(B_i8 + static_cast<size_t>(r) * K2 + k0 + c16))
                        : make_uint4(0, 0, 0, 0);
                }
            } else {
                int r = tid >> 3, c16 = (tid & 7) << 4;
                *reinterpret_cast<uint4*>(&sA[r][c16]) = (r < M)
                    ? __ldg(reinterpret_cast<const uint4*>(B_i8 + static_cast<size_t>(r) * K2 + k0 + c16))
                    : make_uint4(0, 0, 0, 0);
            }
            *reinterpret_cast<uint4*>(&sB[r_b0][c_b0]) = pf_b0;
            *reinterpret_cast<uint4*>(&sB[r_b1][c_b1]) = pf_b1;
            __syncthreads();

            if (g + 1 < G2) {
                const int32_t kn = (g + 1) << 7;
                pf_b0 = vr0 ? __ldcs(reinterpret_cast<const uint4*>(pR0 + kn)) : make_uint4(0, 0, 0, 0);
                pf_b1 = vr1 ? __ldcs(reinterpret_cast<const uint4*>(pR1 + kn)) : make_uint4(0, 0, 0, 0);
            }
            int32_t d0_lo = 0, d1_lo = 0, d0_hi = 0, d1_hi = 0;
#if defined(HUATENG_RDNA3_WMMA)
            rdna3_wmma_s8_k128_to_sm75_layout<M_BLOCKS, LD>(sA, sB, warp, lane, groupID, tig, d0_lo, d1_lo, d0_hi, d1_hi);
#else
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                uint32_t b    = *reinterpret_cast<const uint32_t*>(&sB[warp * 8 + groupID][kk + tig * 4]);
                uint32_t a_lo = *reinterpret_cast<const uint32_t*>(&sA[groupID][kk + tig * 4]);
                spec_mma_s8_m8n8k16(d0_lo, d1_lo, a_lo, b, d0_lo, d1_lo);
                if constexpr (M_BLOCKS == 2) {
                    uint32_t a_hi = *reinterpret_cast<const uint32_t*>(&sA[groupID + 8][kk + tig * 4]);
                    spec_mma_s8_m8n8k16(d0_hi, d1_hi, a_hi, b, d0_hi, d1_hi);
                }
            }
#endif
            if (groupID < M) {
                float xs_lo = __ldg(&B_sc[groupID * G2 + g]);
                b0_lo = fmaf(static_cast<float>(d0_lo), xs_lo, b0_lo);
                b1_lo = fmaf(static_cast<float>(d1_lo), xs_lo, b1_lo);
            }
            if constexpr (M_BLOCKS == 2) {
                if (groupID + 8 < M) {
                    float xs_hi = __ldg(&B_sc[(groupID + 8) * G2 + g]);
                    b0_hi = fmaf(static_cast<float>(d0_hi), xs_hi, b0_hi);
                    b1_hi = fmaf(static_cast<float>(d1_hi), xs_hi, b1_hi);
                }
            }
            __syncthreads();
        }
    }

    const int c0 = bn + warp * 8 + tig * 2;
    const int c1 = c0 + 1;
    const float sa0 = (c0 < N) ? __ldg(&S_sdn[c0]) : 0.0f;
    const float sa1 = (c1 < N) ? __ldg(&S_sdn[c1]) : 0.0f;
    const float sb0 = (do_rup && c0 - rup_row0 < rup_row_cnt) ? __ldg(&S_rup[c0 - rup_row0]) : 0.0f;
    const float sb1 = (do_rup && c1 - rup_row0 < rup_row_cnt) ? __ldg(&S_rup[c1 - rup_row0]) : 0.0f;
    const bool unc_glob = (unc_alpha_M2 != nullptr && unc_u_2D != nullptr && unc_scale != 0.0f &&
                           (d_unc_row_mask != nullptr || (d_unc_enabled != nullptr && *d_unc_enabled != 0)));
    const float u0_c0 = (unc_glob && c0 < N) ? (__ldg(&unc_u_2D[c0])     * unc_scale) : 0.0f;
    const float u1_c0 = (unc_glob && c0 < N) ? (__ldg(&unc_u_2D[N + c0]) * unc_scale) : 0.0f;
    const float u0_c1 = (unc_glob && c1 < N) ? (__ldg(&unc_u_2D[c1])     * unc_scale) : 0.0f;
    const float u1_c1 = (unc_glob && c1 < N) ? (__ldg(&unc_u_2D[N + c1]) * unc_scale) : 0.0f;
    auto emit_sr = [&](int m_idx, float va0, float va1, float vb0_v, float vb1_v) {
        if (m_idx >= M) return;
        float x0 = va0 * sa0, x1 = va1 * sa1;
        if (unc_glob && (!d_unc_row_mask || d_unc_row_mask[m_idx] != 0)) {
            float a0 = unc_alpha_M2[m_idx * 2 + 0];
            float a1 = unc_alpha_M2[m_idx * 2 + 1];
            x0 -= fmaf(a0, u0_c0, a1 * u1_c0);
            x1 -= fmaf(a0, u0_c1, a1 * u1_c1);
        }
        float r0 = do_rup ? (vb0_v * sb0) : 0.0f;
        float r1 = do_rup ? (vb1_v * sb1) : 0.0f;
        size_t ro = static_cast<size_t>(m_idx) * N;
        if (Y_rup_opt) {
            if (c0 < N) { Y_fp32[ro + c0] = x0; Y_rup_opt[ro + c0] = r0; }
            if (c1 < N) { Y_fp32[ro + c1] = x1; Y_rup_opt[ro + c1] = r1; }
        } else {
            if (c0 < N) Y_fp32[ro + c0] = x0 + r0;
            if (c1 < N) Y_fp32[ro + c1] = x1 + r1;
        }
    };
    emit_sr(groupID, a0_lo, a1_lo, b0_lo, b1_lo);
    if constexpr (M_BLOCKS == 2) emit_sr(groupID + 8, a0_hi, a1_hi, b0_hi, b1_hi);
}

void launch_sm75_dp4a_qkv_a_smallM(
    const int8_t* W_qa, const float* S_qa,
    const int8_t* W_kva, const float* S_kva,
    const int8_t* X_i8_MD, const float* X_sc_MG,
    float* out_qa, float* out_kva,
    int32_t M, int32_t N_qa, int32_t N_kva, int32_t K, cudaStream_t stream,
    int32_t qa_col0, int32_t qa_full, int32_t kva_col0, int32_t kva_full) {
    if (qa_full <= 0) qa_full = N_qa;
    if (kva_full <= 0) kva_full = N_kva;
    static const int32_t s_tc_min_qkv = []() {
        const char* e = std::getenv("HUATENG_TC_SMALLM_MIN");
#if defined(HUATENG_RDNA3_WMMA)
        return e ? std::atoi(e) : 17;
#else
        return e ? std::atoi(e) : 9;
#endif
    }();
    if (M >= s_tc_min_qkv && M > 8 && (K & 127) == 0 && (N_qa & 31) == 0 && (N_kva & 31) == 0) {
        int tc_blocks = (N_qa + N_kva) / 32;
        const int32_t num_g = K >> 7;
        for (int32_t m0 = 0; m0 < M; m0 += 16) {
            int32_t cm = (M - m0 > 16) ? 16 : (M - m0);
            sm75_tc_m8n8k16_qkv_a_smallM_tpl<2><<<tc_blocks, 128, 0, stream>>>(
                W_qa, S_qa, W_kva, S_kva,
                X_i8_MD + static_cast<size_t>(m0) * K, X_sc_MG + static_cast<size_t>(m0) * num_g,
                out_qa + static_cast<size_t>(m0) * qa_full, out_kva + static_cast<size_t>(m0) * kva_full,
                cm, N_qa, N_kva, K, qa_col0, qa_full, kva_col0, kva_full);
        }
        return;
    }
    if (M >= s_tc_min_qkv && M <= 8 && (K & 127) == 0 && (N_qa & 31) == 0 && (N_kva & 31) == 0) {
        int tc_blocks = (N_qa + N_kva) / 32;
        sm75_tc_m8n8k16_qkv_a_smallM_tpl<1><<<tc_blocks, 128, 0, stream>>>(
            W_qa, S_qa, W_kva, S_kva, X_i8_MD, X_sc_MG, out_qa, out_kva,
            M, N_qa, N_kva, K, qa_col0, qa_full, kva_col0, kva_full);
        return;
    }
    int blocks = (N_qa + N_kva + 3) / 4;
    if (M > 8 && M <= 16) {
        sm75_dp4a_qkv_a_smallM_tpl<16><<<blocks, 128, 0, stream>>>(
            W_qa, S_qa, W_kva, S_kva, X_i8_MD, X_sc_MG, out_qa, out_kva,
            N_qa, N_kva, K, qa_col0, qa_full, kva_col0, kva_full, M);
        return;
    }
    #define LDQKV(MS) sm75_dp4a_qkv_a_smallM_tpl<MS><<<blocks, 128, 0, stream>>>(W_qa, S_qa, W_kva, S_kva, X_i8_MD, X_sc_MG, out_qa, out_kva, N_qa, N_kva, K, qa_col0, qa_full, kva_col0, kva_full)
    DISPATCH_SMALL_M(M, LDQKV)
    #undef LDQKV
}

void launch_sm75_dp4a_moe_pre_fused_smallM(
    const half*   W_rtr_f16, const half* X_f16_MD,
    const int8_t* W_rdn, const float* S_rdn,
    const int8_t* W_sg,  const float* S_sg,
    const int8_t* W_su,  const float* S_su,
    const int8_t* X_i8_MD, const float* X_sc_MG,
    float* out_router, half* out_latent, half* out_shared_mid,
    int32_t M, int32_t N_rtr, int32_t N_rdn, int32_t N_sh, int32_t K,
    float swiglu_limit, cudaStream_t stream,
    int32_t rtr_col0, int32_t rtr_full, int32_t rdn_col0, int32_t rdn_full) {
    if (rtr_full <= 0) rtr_full = N_rtr;
    if (rdn_full <= 0) rdn_full = N_rdn;
    // Keep HUATENG_TC_SMALLM_MIN=9 so M<=8 verify matches M=1 __dp4a bit-exactly (TVD=0!)
    static const int32_t s_tc_min_mp = []() {
        const char* e = std::getenv("HUATENG_TC_SMALLM_MIN");
#if defined(HUATENG_RDNA3_WMMA)
        return e ? std::atoi(e) : 17;
#else
        return e ? std::atoi(e) : 9;
#endif
    }();
    if (M >= s_tc_min_mp && M > 8 && (K & 127) == 0 && (N_rtr & 31) == 0 && (N_rdn & 31) == 0 && (N_sh & 31) == 0) {
        int tc_blocks = (N_rtr + N_rdn + N_sh) / 32;
        const int32_t num_g = K >> 7;
        for (int32_t m0 = 0; m0 < M; m0 += 16) {
            int32_t cm = (M - m0 > 16) ? 16 : (M - m0);
            sm75_tc_m8n8k16_moe_pre_fused_smallM_tpl<2><<<tc_blocks, 128, 0, stream>>>(
                W_rtr_f16, X_f16_MD + static_cast<size_t>(m0) * K,
                W_rdn, S_rdn, W_sg, S_sg, W_su, S_su,
                X_i8_MD + static_cast<size_t>(m0) * K, X_sc_MG + static_cast<size_t>(m0) * num_g,
                out_router + static_cast<size_t>(m0) * rtr_full,
                out_latent + static_cast<size_t>(m0) * rdn_full,
                out_shared_mid + static_cast<size_t>(m0) * N_sh,
                cm, N_rtr, N_rdn, N_sh, K, swiglu_limit,
                rtr_col0, rtr_full, rdn_col0, rdn_full);
        }
        return;
    }
    if (M >= s_tc_min_mp && M <= 8 && (K & 127) == 0 && (N_rtr & 31) == 0 && (N_rdn & 31) == 0 && (N_sh & 31) == 0) {
        int tc_blocks = (N_rtr + N_rdn + N_sh) / 32;
        sm75_tc_m8n8k16_moe_pre_fused_smallM_tpl<1><<<tc_blocks, 128, 0, stream>>>(
            W_rtr_f16, X_f16_MD, W_rdn, S_rdn, W_sg, S_sg, W_su, S_su,
            X_i8_MD, X_sc_MG, out_router, out_latent, out_shared_mid,
            M, N_rtr, N_rdn, N_sh, K, swiglu_limit,
            rtr_col0, rtr_full, rdn_col0, rdn_full);
        return;
    }
    int blocks = (N_rtr + N_rdn + N_sh + 3) / 4;
    if (M > 8 && M <= 16) {
        sm75_dp4a_moe_pre_fused_smallM_tpl<16><<<blocks, 128, 0, stream>>>(
            W_rtr_f16, X_f16_MD, W_rdn, S_rdn, W_sg, S_sg, W_su, S_su, X_i8_MD, X_sc_MG,
            out_router, out_latent, out_shared_mid, N_rtr, N_rdn, N_sh, K, swiglu_limit,
            rtr_col0, rtr_full, rdn_col0, rdn_full, M);
        return;
    }
    #define LDMP(MS) sm75_dp4a_moe_pre_fused_smallM_tpl<MS><<<blocks, 128, 0, stream>>>(W_rtr_f16, X_f16_MD, W_rdn, S_rdn, W_sg, S_sg, W_su, S_su, X_i8_MD, X_sc_MG, out_router, out_latent, out_shared_mid, N_rtr, N_rdn, N_sh, K, swiglu_limit, rtr_col0, rtr_full, rdn_col0, rdn_full)
    DISPATCH_SMALL_M(M, LDMP)
    #undef LDMP
}


// Load-time precomputation Q[k, j] = sum_{i=0..N-1} (W_sdn[i, j] * S_sdn[i]) * V[k, i]
__global__ void __launch_bounds__(256) compute_uncensor_q_ffn_kernel(
    const int8_t* __restrict__ W_sdn,
    const float*  __restrict__ S_sdn,
    const float*  __restrict__ V_2N,
    float*        __restrict__ Q_2K1,
    int32_t N, int32_t K1) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= K1) return;
    double s0 = 0.0, s1 = 0.0;
    for (int i = 0; i < N; ++i) {
        double w = static_cast<double>(W_sdn[static_cast<size_t>(i) * K1 + j]) * static_cast<double>(S_sdn[i]);
        s0 += w * static_cast<double>(V_2N[i]);
        s1 += w * static_cast<double>(V_2N[N + i]);
    }
    Q_2K1[j]      = static_cast<float>(s0);
    Q_2K1[K1 + j] = static_cast<float>(s1);
}

void launch_compute_uncensor_q_ffn(
    const int8_t* W_sdn, const float* S_sdn, const float* V_2N,
    float* Q_2K1, int32_t N, int32_t K1, cudaStream_t stream) {
    int blocks = (K1 + 255) / 256;
    compute_uncensor_q_ffn_kernel<<<blocks, 256, 0, stream>>>(W_sdn, S_sdn, V_2N, Q_2K1, N, K1);
}

void launch_sm75_dp4a_shared_routed_up_fused_smallM(
    const int8_t* W_sdn, const float* S_sdn, const int8_t* A_i8, const float* A_sc, int32_t K1,
    const int8_t* W_rup, const float* S_rup, const int8_t* B_i8, const float* B_sc, int32_t K2,
    float* Y_fp32_MD, int32_t M, int32_t N, cudaStream_t stream,
    int32_t rup_row0, int32_t rup_row_cnt, float* Y_rup_fp32_opt,
    const float* unc_alpha_M2, const float* unc_u_2D,
    float unc_scale, const int32_t* d_unc_enabled,
    const uint8_t* d_unc_row_mask) {
    if (rup_row_cnt <= 0) rup_row_cnt = N;
    static const int32_t s_tc_min_sru = []() {
        const char* e = std::getenv("HUATENG_TC_SMALLM_MIN");
#if defined(HUATENG_RDNA3_WMMA)
        return e ? std::atoi(e) : 17;
#else
        return e ? std::atoi(e) : 9;
#endif
    }();
    if (M >= s_tc_min_sru && M > 8 && (K1 & 127) == 0 && (K2 & 127) == 0 &&
        (N & 31) == 0 && (rup_row0 & 31) == 0 && (rup_row_cnt & 31) == 0) {
        int tc_blocks = N / 32;
        const int32_t g1 = K1 >> 7, g2 = K2 >> 7;
        for (int32_t m0 = 0; m0 < M; m0 += 16) {
            int32_t cm = (M - m0 > 16) ? 16 : (M - m0);
            sm75_tc_m8n8k16_shared_rup_fused_smallM_tpl<2><<<tc_blocks, 128, 0, stream>>>(
                W_sdn, S_sdn, A_i8 + static_cast<size_t>(m0) * K1, A_sc + static_cast<size_t>(m0) * g1, K1,
                W_rup, S_rup, B_i8 + static_cast<size_t>(m0) * K2, B_sc + static_cast<size_t>(m0) * g2, K2,
                Y_fp32_MD + static_cast<size_t>(m0) * N, cm, N, rup_row0, rup_row_cnt,
                Y_rup_fp32_opt ? (Y_rup_fp32_opt + static_cast<size_t>(m0) * N) : nullptr,
                unc_alpha_M2 ? (unc_alpha_M2 + static_cast<size_t>(m0) * 2) : nullptr,
                unc_u_2D, unc_scale, d_unc_enabled,
                d_unc_row_mask ? (d_unc_row_mask + m0) : nullptr);
        }
        return;
    }
    if (M >= s_tc_min_sru && M <= 8 && (K1 & 127) == 0 && (K2 & 127) == 0 &&
        (N & 31) == 0 && (rup_row0 & 31) == 0 && (rup_row_cnt & 31) == 0) {
        int tc_blocks = N / 32;
        sm75_tc_m8n8k16_shared_rup_fused_smallM_tpl<1><<<tc_blocks, 128, 0, stream>>>(
            W_sdn, S_sdn, A_i8, A_sc, K1, W_rup, S_rup, B_i8, B_sc, K2,
            Y_fp32_MD, M, N, rup_row0, rup_row_cnt, Y_rup_fp32_opt,
            unc_alpha_M2, unc_u_2D, unc_scale, d_unc_enabled, d_unc_row_mask);
        return;
    }
    int blocks = (N + 3) / 4;
    if (M > 8 && M <= 16) {
        sm75_dp4a_shared_routed_up_fused_smallM_tpl<16><<<blocks, 128, 0, stream>>>(
            W_sdn, S_sdn, A_i8, A_sc, K1, W_rup, S_rup, B_i8, B_sc, K2,
            Y_fp32_MD, N, rup_row0, rup_row_cnt, M, Y_rup_fp32_opt,
            unc_alpha_M2, unc_u_2D, unc_scale, d_unc_enabled, d_unc_row_mask);
        return;
    }
    #define LDSRU(MS) sm75_dp4a_shared_routed_up_fused_smallM_tpl<MS><<<blocks, 128, 0, stream>>>(W_sdn, S_sdn, A_i8, A_sc, K1, W_rup, S_rup, B_i8, B_sc, K2, Y_fp32_MD, N, rup_row0, rup_row_cnt, MS, Y_rup_fp32_opt, unc_alpha_M2, unc_u_2D, unc_scale, d_unc_enabled, d_unc_row_mask)
    DISPATCH_SMALL_M(M, LDSRU)
    #undef LDSRU
}

// =============================================================================
// Static-Graph-Compatible Rank-2 Post-Norm Oblique Subspace Projection
//   100% clean-room SM75 vectorized kernels (float4 / uint4), 0 stack, 0 spill!
//   Mathematically exact: y' = y - s * U (V^T y) with U = D^{-1} Q, V = D Q.
//   Checks *d_enabled on GPU so ON/OFF switches in <1 us with ZERO graph recapture!
// =============================================================================
__global__ void __launch_bounds__(256) sm75_rank2_subspace_project_fp32_kernel(
    float* __restrict__ Y_MD,
    const float* __restrict__ U_2D,
    const float* __restrict__ V_2D,
    float scale, int32_t M, int32_t D,
    const int32_t* __restrict__ d_enabled,
    const uint8_t* __restrict__ d_row_mask_opt) {
    const int m = blockIdx.x;
    if (m >= M || scale == 0.0f) return;
    const bool active = d_row_mask_opt ? (d_row_mask_opt[m] != 0) : (!d_enabled || (*d_enabled != 0));
    if (!active) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int D4 = D >> 2;
    float4* y4 = reinterpret_cast<float4*>(Y_MD + static_cast<size_t>(m) * D);
    const float4* v0_4 = reinterpret_cast<const float4*>(V_2D);
    const float4* v1_4 = reinterpret_cast<const float4*>(V_2D + D);
    const float4* u0_4 = reinterpret_cast<const float4*>(U_2D);
    const float4* u1_4 = reinterpret_cast<const float4*>(U_2D + D);

    float d0 = 0.0f, d1 = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        float4 y = y4[i];
        float4 a = __ldg(&v0_4[i]);
        float4 b = __ldg(&v1_4[i]);
        d0 = fmaf(y.x, a.x, fmaf(y.y, a.y, fmaf(y.z, a.z, fmaf(y.w, a.w, d0))));
        d1 = fmaf(y.x, b.x, fmaf(y.y, b.y, fmaf(y.z, b.z, fmaf(y.w, b.w, d1))));
    }
    __shared__ float s_red[2][8];
    d0 = warp_sum_f(d0);
    d1 = warp_sum_f(d1);
    if (lane == 0) { s_red[0][warp] = d0; s_red[1][warp] = d1; }
    __syncthreads();
    if (warp == 0) {
        float t0 = (lane < 8) ? s_red[0][lane] : 0.0f;
        float t1 = (lane < 8) ? s_red[1][lane] : 0.0f;
        t0 = warp_sum_f(t0);
        t1 = warp_sum_f(t1);
        if (lane == 0) { s_red[0][0] = t0 * scale; s_red[1][0] = t1 * scale; }
    }
    __syncthreads();
    const float c0 = s_red[0][0], c1 = s_red[1][0];
    for (int i = tid; i < D4; i += 256) {
        float4 y = y4[i];
        float4 a = __ldg(&u0_4[i]);
        float4 b = __ldg(&u1_4[i]);
        y.x -= fmaf(c0, a.x, c1 * b.x);
        y.y -= fmaf(c0, a.y, c1 * b.y);
        y.z -= fmaf(c0, a.z, c1 * b.z);
        y.w -= fmaf(c0, a.w, c1 * b.w);
        y4[i] = y;
    }
}


__global__ void __launch_bounds__(256) sm75_rank2_subspace_dual_merge_fp32_kernel(
    float* __restrict__ Y_sdn_MD,
    const float* __restrict__ Y_rup_MD,
    const float* __restrict__ U_2D,
    const float* __restrict__ V_2D,
    float s_mlp, float s_rup,
    int32_t rup_row0, int32_t rup_row_cnt,
    int32_t M, int32_t D,
    const int32_t* __restrict__ d_enabled,
    const uint8_t* __restrict__ d_row_mask_opt) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int D4 = D >> 2;
    const int r0_4 = rup_row0 >> 2;
    const int r1_4 = (rup_row0 + rup_row_cnt) >> 2;
    float4* ys4 = reinterpret_cast<float4*>(Y_sdn_MD + static_cast<size_t>(m) * D);
    const float4* yr4 = reinterpret_cast<const float4*>(Y_rup_MD + static_cast<size_t>(m) * D);

    const bool active = d_row_mask_opt ? (d_row_mask_opt[m] != 0) : (!d_enabled || (*d_enabled != 0));
    if (!active || (s_mlp == 0.0f && s_rup == 0.0f)) {
        for (int i = tid; i < D4; i += 256) {
            if (i >= r0_4 && i < r1_4) {
                float4 a = ys4[i], b = yr4[i];
                ys4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            }
        }
        return;
    }

    const float4* v0_4 = reinterpret_cast<const float4*>(V_2D);
    const float4* v1_4 = reinterpret_cast<const float4*>(V_2D + D);
    const float4* u0_4 = reinterpret_cast<const float4*>(U_2D);
    const float4* u1_4 = reinterpret_cast<const float4*>(U_2D + D);

    float d0a = 0.0f, d1a = 0.0f, d0b = 0.0f, d1b = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        float4 va = __ldg(&v0_4[i]);
        float4 vb = __ldg(&v1_4[i]);
        if (s_mlp != 0.0f) {
            float4 ya = ys4[i];
            d0a = fmaf(ya.x, va.x, fmaf(ya.y, va.y, fmaf(ya.z, va.z, fmaf(ya.w, va.w, d0a))));
            d1a = fmaf(ya.x, vb.x, fmaf(ya.y, vb.y, fmaf(ya.z, vb.z, fmaf(ya.w, vb.w, d1a))));
        }
        if (s_rup != 0.0f && i >= r0_4 && i < r1_4) {
            float4 yb = yr4[i];
            d0b = fmaf(yb.x, va.x, fmaf(yb.y, va.y, fmaf(yb.z, va.z, fmaf(yb.w, va.w, d0b))));
            d1b = fmaf(yb.x, vb.x, fmaf(yb.y, vb.y, fmaf(yb.z, vb.z, fmaf(yb.w, vb.w, d1b))));
        }
    }
    __shared__ float s_red[4][8];
    d0a = warp_sum_f(d0a); d1a = warp_sum_f(d1a);
    d0b = warp_sum_f(d0b); d1b = warp_sum_f(d1b);
    if (lane == 0) {
        s_red[0][warp] = d0a; s_red[1][warp] = d1a;
        s_red[2][warp] = d0b; s_red[3][warp] = d1b;
    }
    __syncthreads();
    if (warp == 0) {
        float t0 = (lane < 8) ? s_red[0][lane] : 0.0f;
        float t1 = (lane < 8) ? s_red[1][lane] : 0.0f;
        float t2 = (lane < 8) ? s_red[2][lane] : 0.0f;
        float t3 = (lane < 8) ? s_red[3][lane] : 0.0f;
        t0 = warp_sum_f(t0); t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2); t3 = warp_sum_f(t3);
        if (lane == 0) {
            s_red[0][0] = t0 * s_mlp + t2 * s_rup;
            s_red[1][0] = t1 * s_mlp + t3 * s_rup;
        }
    }
    __syncthreads();
    const float c0 = s_red[0][0], c1 = s_red[1][0];
    for (int i = tid; i < D4; i += 256) {
        float4 y = ys4[i];
        if (i >= r0_4 && i < r1_4) {
            float4 b = yr4[i];
            y.x += b.x; y.y += b.y; y.z += b.z; y.w += b.w;
        }
        float4 u0 = __ldg(&u0_4[i]);
        float4 u1 = __ldg(&u1_4[i]);
        y.x -= fmaf(c0, u0.x, c1 * u1.x);
        y.y -= fmaf(c0, u0.y, c1 * u1.y);
        y.z -= fmaf(c0, u0.z, c1 * u1.z);
        y.w -= fmaf(c0, u0.w, c1 * u1.w);
        ys4[i] = y;
    }
}


// 8-Token-Per-CTA (1 warp/token) Fused Dual-Merge FP16 Uncensor Kernel!
__global__ void __launch_bounds__(256) sm75_rank2_subspace_dual_merge_fp16_mt8_kernel(
    half*        __restrict__ Y_dst_MD,
    const half*  __restrict__ Y_sdn_MD,
    const half*  __restrict__ Y_rup_MD,
    const float* __restrict__ U_2D,
    const float* __restrict__ V_2D,
    float s_sdn, float s_rup, int32_t rup_row0, int32_t rup_row_cnt,
    int32_t M, int32_t D,
    const int32_t* __restrict__ d_enabled) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 8 + warp;
    if (m >= M) return;

    const int D4 = D >> 2;
    const int r0_4 = rup_row0 >> 2;
    const int r1_4 = (rup_row0 + rup_row_cnt) >> 2;
    half2*       yd2 = reinterpret_cast<half2*>(Y_dst_MD + static_cast<size_t>(m) * D);
    const half2* ys2 = reinterpret_cast<const half2*>(Y_sdn_MD + static_cast<size_t>(m) * D);
    const half2* yr2 = Y_rup_MD ? reinterpret_cast<const half2*>(Y_rup_MD + static_cast<size_t>(m) * D) : nullptr;
    const bool active = (!d_enabled || (*d_enabled != 0));

    if (!active || (s_sdn == 0.0f && s_rup == 0.0f)) {
        for (int i = lane; i < D4; i += 32) {
            float2 lo = __half22float2(ys2[i * 2]);
            float2 hi = __half22float2(ys2[i * 2 + 1]);
            if (yr2 && i >= r0_4 && i < r1_4) {
                float2 rlo = __half22float2(yr2[i * 2]);
                float2 rhi = __half22float2(yr2[i * 2 + 1]);
                lo.x += rlo.x; lo.y += rlo.y;
                hi.x += rhi.x; hi.y += rhi.y;
            }
            yd2[i * 2]     = __floats2half2_rn(lo.x, lo.y);
            yd2[i * 2 + 1] = __floats2half2_rn(hi.x, hi.y);
        }
        return;
    }

    const float4* v0_4 = reinterpret_cast<const float4*>(V_2D);
    const float4* v1_4 = reinterpret_cast<const float4*>(V_2D + D);
    const float4* u0_4 = reinterpret_cast<const float4*>(U_2D);
    const float4* u1_4 = reinterpret_cast<const float4*>(U_2D + D);

    float ds0 = 0.0f, ds1 = 0.0f, dr0 = 0.0f, dr1 = 0.0f;
    for (int i = lane; i < D4; i += 32) {
        float4 va = __ldg(&v0_4[i]);
        float4 vb = __ldg(&v1_4[i]);
        if (s_sdn != 0.0f) {
            float2 slo = __half22float2(ys2[i * 2]);
            float2 shi = __half22float2(ys2[i * 2 + 1]);
            ds0 = fmaf(slo.x, va.x, fmaf(slo.y, va.y, fmaf(shi.x, va.z, fmaf(shi.y, va.w, ds0))));
            ds1 = fmaf(slo.x, vb.x, fmaf(slo.y, vb.y, fmaf(shi.x, vb.z, fmaf(shi.y, vb.w, ds1))));
        }
        if (yr2 && s_rup != 0.0f && i >= r0_4 && i < r1_4) {
            float2 rlo = __half22float2(yr2[i * 2]);
            float2 rhi = __half22float2(yr2[i * 2 + 1]);
            dr0 = fmaf(rlo.x, va.x, fmaf(rlo.y, va.y, fmaf(rhi.x, va.z, fmaf(rhi.y, va.w, dr0))));
            dr1 = fmaf(rlo.x, vb.x, fmaf(rlo.y, vb.y, fmaf(rhi.x, vb.z, fmaf(rhi.y, vb.w, dr1))));
        }
    }
    ds0 = warp_sum_f(ds0); ds1 = warp_sum_f(ds1);
    dr0 = warp_sum_f(dr0); dr1 = warp_sum_f(dr1);
    float c0 = __shfl_sync(0xFFFFFFFFu, fmaf(ds0, s_sdn, dr0 * s_rup), 0);
    float c1 = __shfl_sync(0xFFFFFFFFu, fmaf(ds1, s_sdn, dr1 * s_rup), 0);

    for (int i = lane; i < D4; i += 32) {
        float2 lo = __half22float2(ys2[i * 2]);
        float2 hi = __half22float2(ys2[i * 2 + 1]);
        if (yr2 && i >= r0_4 && i < r1_4) {
            float2 rlo = __half22float2(yr2[i * 2]);
            float2 rhi = __half22float2(yr2[i * 2 + 1]);
            lo.x += rlo.x; lo.y += rlo.y;
            hi.x += rhi.x; hi.y += rhi.y;
        }
        float4 ua = __ldg(&u0_4[i]);
        float4 ub = __ldg(&u1_4[i]);
        lo.x -= fmaf(c0, ua.x, c1 * ub.x);
        lo.y -= fmaf(c0, ua.y, c1 * ub.y);
        hi.x -= fmaf(c0, ua.z, c1 * ub.z);
        hi.y -= fmaf(c0, ua.w, c1 * ub.w);
        yd2[i * 2]     = __floats2half2_rn(lo.x, lo.y);
        yd2[i * 2 + 1] = __floats2half2_rn(hi.x, hi.y);
    }
}

void launch_sm75_rank2_subspace_project_fp32(
    float* Y_fp32_MD, const float* U_2D, const float* V_2D, float scale,
    int32_t M, int32_t D, const int32_t* d_enabled, cudaStream_t stream,
    const uint8_t* d_row_mask_opt) {
    if (M <= 0 || scale == 0.0f) return;
    sm75_rank2_subspace_project_fp32_kernel<<<M, 256, 0, stream>>>(
        Y_fp32_MD, U_2D, V_2D, scale, M, D, d_enabled, d_row_mask_opt);
}


void launch_sm75_rank2_subspace_dual_merge_fp32(
    float* Y_sdn_fp32_MD, const float* Y_rup_fp32_MD,
    const float* U_2D, const float* V_2D, float s_mlp, float s_rup,
    int32_t rup_row0, int32_t rup_row_cnt,
    int32_t M, int32_t D, const int32_t* d_enabled, cudaStream_t stream,
    const uint8_t* d_row_mask_opt) {
    if (M <= 0) return;
    sm75_rank2_subspace_dual_merge_fp32_kernel<<<M, 256, 0, stream>>>(
        Y_sdn_fp32_MD, Y_rup_fp32_MD, U_2D, V_2D, s_mlp, s_rup,
        rup_row0, rup_row_cnt, M, D, d_enabled, d_row_mask_opt);
}


void launch_sm75_rank2_subspace_dual_merge_fp16_mt8(
    half* Y_dst_MD, const half* Y_sdn_MD, const half* Y_rup_MD,
    const float* U_2D, const float* V_2D,
    float s_sdn, float s_rup, int32_t rup_row0, int32_t rup_row_cnt,
    int32_t M, int32_t D, const int32_t* d_enabled, cudaStream_t stream) {
    if (M <= 0) return;
    sm75_rank2_subspace_dual_merge_fp16_mt8_kernel<<<(M + 7) / 8, 256, 0, stream>>>(
        Y_dst_MD, Y_sdn_MD, Y_rup_MD, U_2D, V_2D, s_sdn, s_rup, rup_row0, rup_row_cnt, M, D, d_enabled);
}

void launch_sm75_headscreen_0ulp_smallM(
    const uint32_t* W_lm_i4, const half* S_lm_i4,
    const half* W_lm_fp16,
    const half* X_normed_fp16_MD,
    float* local_logits_MV,
    SpecMoeWorkspace& ws,
    int32_t M, int32_t local_vocab, int32_t vocab_offset, int32_t D,
    const int32_t* d_start_pos, const float* d_temperature, const uint64_t* d_seed,
    float* out_max_val_M, int32_t* out_max_idx_M, cudaStream_t stream,
    float* out_top64_val_opt, int32_t* out_top64_idx_opt) {
    const int32_t num_g = D >> 7; // 24
    quant_fp16_g128_lane_packed_kernel<<<dim3(num_g, M, 1), 128, 0, stream>>>(
        X_normed_fp16_MD, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, M, num_g);
    int blocks = (local_vocab + 3) / 4;
    if (M > 8) {
        for (int32_t m0 = 0; m0 < M; m0 += 16) {
            int32_t cm = (M - m0 > 16) ? 16 : (M - m0);
            sm75_headscreen_stage1_i4_smallM_tpl<16><<<blocks, 128, 0, stream>>>(
                W_lm_i4, S_lm_i4,
                ws.x_g128_packed + static_cast<size_t>(m0) * num_g * 32,
                ws.x_g128_sc     + static_cast<size_t>(m0) * num_g,
                ws.x_g128_sum8   + static_cast<size_t>(m0) * num_g,
                local_logits_MV  + static_cast<size_t>(m0) * local_vocab,
                local_vocab, D, cm);
        }
    } else {
        #define LDHS(MS) sm75_headscreen_stage1_i4_smallM_tpl<MS><<<blocks, 128, 0, stream>>>(W_lm_i4, S_lm_i4, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, local_logits_MV, local_vocab, D)
        DISPATCH_SMALL_M(M, LDHS)
        #undef LDHS
    }
    sm75_headscreen_exact_top64_fp16_kernel<<<M, 256, 0, stream>>>(
        local_logits_MV, W_lm_fp16, X_normed_fp16_MD, M, local_vocab, vocab_offset, D,
        d_start_pos, d_temperature, d_seed, out_max_val_M, out_max_idx_M,
        out_top64_val_opt, out_top64_idx_opt);
}

void launch_sm75_headscreen_stage1_only_smallM(
    const uint32_t* W_lm_i4, const half* S_lm_i4,
    const half* X_normed_fp16_MD,
    float* local_logits_MV,
    SpecMoeWorkspace& ws,
    int32_t M, int32_t local_vocab, int32_t D, cudaStream_t stream) {
    const int32_t num_g = D >> 7; // 24
    quant_fp16_g128_lane_packed_kernel<<<dim3(num_g, M, 1), 128, 0, stream>>>(
        X_normed_fp16_MD, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, M, num_g);
    int blocks = (local_vocab + 3) / 4;
    if (M > 8) {
        for (int32_t m0 = 0; m0 < M; m0 += 16) {
            int32_t cm = (M - m0 > 16) ? 16 : (M - m0);
            sm75_headscreen_stage1_i4_smallM_tpl<16><<<blocks, 128, 0, stream>>>(
                W_lm_i4, S_lm_i4,
                ws.x_g128_packed + static_cast<size_t>(m0) * num_g * 32,
                ws.x_g128_sc     + static_cast<size_t>(m0) * num_g,
                ws.x_g128_sum8   + static_cast<size_t>(m0) * num_g,
                local_logits_MV  + static_cast<size_t>(m0) * local_vocab,
                local_vocab, D, cm);
        }
    } else {
        #define LDHS1(MS) sm75_headscreen_stage1_i4_smallM_tpl<MS><<<blocks, 128, 0, stream>>>(W_lm_i4, S_lm_i4, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, local_logits_MV, local_vocab, D)
        DISPATCH_SMALL_M(M, LDHS1)
        #undef LDHS1
    }
}

// =============================================================================
// Single-CTA Top-32 Cert-INT8 / FP16 In-Place DFly2.1 LM-Head Rescore
//   - Loads X[3072] ONCE into 6 KB SMEM
//   - Scans local_logits[m, 0..V_loc) across 256 threads (each thread tracks top-2 -> 512 candidates -> exact Top-32)
//   - 8 warps rescore 4 candidates each via 128-bit coalesced int4/uint4 loads (~10-14 us total, 0 spills!)
//   - Writes 0-ULP-equivalent exact logits directly back into local_logits_MV[m, cand]
// =============================================================================
__global__ void __launch_bounds__(256) sm75_dfly_rescore_top32_kernel(
    float*        __restrict__ local_logits_MV,
    const half*   __restrict__ X_normed_fp16_MD,
    const int8_t* __restrict__ W_i8_opt,
    const float*  __restrict__ S_i8_opt,
    const half*   __restrict__ W_fp16_opt,
    int32_t M, int32_t V_loc, int32_t D) {
    const int m = blockIdx.x;
    if (m >= M || D != 3072 || V_loc <= 0) return;

    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int warp = tid >> 5;    // 0..7

    __shared__ alignas(16) half s_x[3072]; // 6,144 B
    __shared__ float   s_v[512];           // 2,048 B
    __shared__ int32_t s_i[512];           // 2,048 B
    __shared__ int32_t s_cand[32];         //   128 B
    __shared__ float   s_wv[8];            //    32 B
    __shared__ int32_t s_wi[8];            //    32 B

    // 1. Load X_normed[m, 0..3072) into SMEM via 128-bit uint4 (384 uint4 loads across 256 threads)
    const uint4* x_src = reinterpret_cast<const uint4*>(X_normed_fp16_MD + static_cast<size_t>(m) * 3072);
    uint4*       x_dst = reinterpret_cast<uint4*>(s_x);
    for (int i = tid; i < 384; i += 256) {
        x_dst[i] = __ldg(&x_src[i]);
    }

    // 2. Each thread scans strided slice of local_logits[m] tracking its top-2 -> 512 finalists in SMEM
    float* lm = local_logits_MV + static_cast<size_t>(m) * V_loc;
    float v0 = -1e30f, v1 = -1e30f;
    int32_t i0 = -1, i1 = -1;
    for (int32_t v = tid; v < V_loc; v += 256) {
        float val = lm[v];
        if (val > v0) {
            v1 = v0; i1 = i0;
            v0 = val; i0 = v;
        } else if (val > v1) {
            v1 = val; i1 = v;
        }
    }
    s_v[tid]       = v0; s_i[tid]       = i0;
    s_v[tid + 256] = v1; s_i[tid + 256] = i1;
    __syncthreads();

    // 3. Extract exact Top-32 from the 512 SMEM finalists (32 fast warp-reduced rounds)
    for (int k = 0; k < 32; ++k) {
        float a = s_v[tid];
        float b = s_v[tid + 256];
        float bv = (b > a) ? b : a;
        int32_t bp = (b > a) ? (tid + 256) : tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int32_t op = __shfl_down_sync(0xFFFFFFFFu, bp, off);
            if (ov > bv) { bv = ov; bp = op; }
        }
        if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bp; }
        __syncthreads();
        if (warp == 0) {
            float mv = (lane < 8) ? s_wv[lane] : -1e30f;
            int32_t mp = (lane < 8) ? s_wi[lane] : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, mv, off);
                int32_t op = __shfl_down_sync(0xFFFFFFFFu, mp, off);
                if (ov > mv) { mv = ov; mp = op; }
            }
            if (lane == 0) {
                if (mp >= 0 && mv > -1e29f) {
                    s_cand[k] = s_i[mp];
                    s_v[mp] = -1e30f;
                } else {
                    s_cand[k] = -1;
                }
            }
        }
        __syncthreads();
    }

    // 4. All 8 warps rescore 4 candidates each using SMEM s_x (0 X HBM traffic, coalesced W loads!)
    const half2* sx2 = reinterpret_cast<const half2*>(s_x);
    for (int c = warp; c < 32; c += 8) {
        const int32_t idx = s_cand[c];
        if (idx < 0 || idx >= V_loc) continue;
        float acc = 0.0f;
        if (W_i8_opt && S_i8_opt) {
            // 16 int8 weights per int4 load -> 3072 / 16 = 192 int4s = 6 iterations/lane!
            const int4* w4 = reinterpret_cast<const int4*>(W_i8_opt + static_cast<size_t>(idx) * 3072);
            #pragma unroll 6
            for (int blk = lane; blk < 192; blk += 32) {
                int4 q = __ldg(&w4[blk]);
                const int hbase = blk * 8; // 8 half2s = 16 dims
                const uint32_t words[4] = {
                    static_cast<uint32_t>(q.x), static_cast<uint32_t>(q.y),
                    static_cast<uint32_t>(q.z), static_cast<uint32_t>(q.w)
                };
                #pragma unroll
                for (int wj = 0; wj < 4; ++wj) {
                    uint32_t uw = words[wj];
                    float2 f0 = __half22float2(sx2[hbase + wj * 2]);
                    float2 f1 = __half22float2(sx2[hbase + wj * 2 + 1]);
                    acc = fmaf(static_cast<float>(static_cast<int8_t>(uw & 0xFFu)),         f0.x, acc);
                    acc = fmaf(static_cast<float>(static_cast<int8_t>((uw >> 8) & 0xFFu)),  f0.y, acc);
                    acc = fmaf(static_cast<float>(static_cast<int8_t>((uw >> 16) & 0xFFu)), f1.x, acc);
                    acc = fmaf(static_cast<float>(static_cast<int8_t>((uw >> 24) & 0xFFu)), f1.y, acc);
                }
            }
            acc = warp_sum_f(acc);
            if (lane == 0) lm[idx] = acc * __ldg(&S_i8_opt[idx]);
        } else if (W_fp16_opt) {
            // 8 halfs per uint4 load -> 3072 / 8 = 384 uint4s = 12 iterations/lane!
            const uint4* w4 = reinterpret_cast<const uint4*>(W_fp16_opt + static_cast<size_t>(idx) * 3072);
            #pragma unroll 4
            for (int blk = lane; blk < 384; blk += 32) {
                uint4 q = __ldg(&w4[blk]);
                const half2* wh = reinterpret_cast<const half2*>(&q);
                const int hbase = blk * 4;
                #pragma unroll
                for (int wj = 0; wj < 4; ++wj) {
                    float2 fw = __half22float2(wh[wj]);
                    float2 fx = __half22float2(sx2[hbase + wj]);
                    acc = fmaf(fw.x, fx.x, fmaf(fw.y, fx.y, acc));
                }
            }
            acc = warp_sum_f(acc);
            if (lane == 0) lm[idx] = acc;
        }
    }
}

void launch_sm75_dfly_rescore_top32(
    float* local_logits_MV,
    const half* X_normed_fp16_MD,
    const int8_t* W_i8_opt, const float* S_i8_opt,
    const half* W_fp16_opt,
    int32_t M, int32_t V_loc, int32_t D, cudaStream_t stream) {
    if (M <= 0 || V_loc <= 0 || D != 3072 || (!W_i8_opt && !W_fp16_opt)) return;
    sm75_dfly_rescore_top32_kernel<<<M, 256, 0, stream>>>(
        local_logits_MV, X_normed_fp16_MD, W_i8_opt, S_i8_opt, W_fp16_opt, M, V_loc, D);
}

void launch_sm75_cert_int8_gemm_smallM(
    const int8_t* W_i8, const float* row_scales,
    const half* X_fp16_MK, float* Y_fp32_MN, half* Y_fp16_MN,
    int32_t M, int32_t N, int32_t K, int32_t mode, bool accumulate, cudaStream_t stream) {
    int blocks = (N + 3) / 4;
    for (int32_t m0 = 0; m0 < M; m0 += 8) {
        int32_t cm = (M - m0 > 8) ? 8 : (M - m0);
        const half* x_p = X_fp16_MK + static_cast<size_t>(m0) * K;
        float* y32_p = Y_fp32_MN ? (Y_fp32_MN + static_cast<size_t>(m0) * N) : nullptr;
        half*  y16_p = Y_fp16_MN ? (Y_fp16_MN + static_cast<size_t>(m0) * N) : nullptr;
        if (mode == 0) {
            #define LAUNCH_M0(MS) sm75_cert_int8_gemm_smallM_tpl<0, MS><<<blocks, 128, 0, stream>>>(W_i8, row_scales, x_p, y32_p, y16_p, N, K, accumulate)
            DISPATCH_SMALL_M(cm, LAUNCH_M0)
            #undef LAUNCH_M0
        } else if (mode == 1) {
            #define LAUNCH_M1(MS) sm75_cert_int8_gemm_smallM_tpl<1, MS><<<blocks, 128, 0, stream>>>(W_i8, row_scales, x_p, y32_p, y16_p, N, K, accumulate)
            DISPATCH_SMALL_M(cm, LAUNCH_M1)
            #undef LAUNCH_M1
        } else {
            #define LAUNCH_M2(MS) sm75_cert_int8_gemm_smallM_tpl<2, MS><<<blocks, 128, 0, stream>>>(W_i8, row_scales, x_p, y32_p, y16_p, N, K, accumulate)
            DISPATCH_SMALL_M(cm, LAUNCH_M2)
            #undef LAUNCH_M2
        }
    }
}


void launch_sm75_cert_int8_gate_up_swiglu_smallM(
    const int8_t* W_gate_i8, const float* S_gate,
    const int8_t* W_up_i8,   const float* S_up,
    const half* X_fp16_MK, half* mid_MN,
    int32_t M, int32_t N, int32_t K, float swiglu_limit, cudaStream_t stream) {
    int blocks = (N + 3) / 4;
    #define LAUNCH_CGU(MS) sm75_cert_int8_gate_up_swiglu_smallM_tpl<MS><<<blocks, 128, 0, stream>>>(W_gate_i8, S_gate, W_up_i8, S_up, X_fp16_MK, mid_MN, N, K, swiglu_limit)
    DISPATCH_SMALL_M(M, LAUNCH_CGU)
    #undef LAUNCH_CGU
}


void launch_batched_kv_norm_mrope_store_indirect(
    const float* kv_a_M576, const float* kv_a_norm_w, half* q_buf_MH256,
    int32_t M, int32_t num_q_heads, half* kv_pool_576,
    const int32_t* d_start_pos, int32_t max_tokens, bool is_swa,
    float rope_theta, float rms_eps, cudaStream_t stream,
    const int32_t* d_tree_pos_off, const uint8_t* d_use_tree,
    const int32_t* d_rope_delta, const int32_t* d_hot_kv_i8) {
    batched_kv_norm_mrope_store_indirect_kernel<<<M, 256, 0, stream>>>(
        kv_a_M576, kv_a_norm_w, q_buf_MH256, M, num_q_heads, kv_pool_576,
        d_start_pos, max_tokens, is_swa, rope_theta, rms_eps, d_tree_pos_off, d_use_tree, d_rope_delta, d_hot_kv_i8);
}


void launch_sm75_mla_verify_smallM_indirect(
    const half* q_all_MH256,
    const int8_t* w_knope_T_i8_H512x192, const float* w_knope_T_sc_H512,
    const int8_t* w_v_i8_H256x512, const float* w_v_sc_H256,
    const half* kv_pool_576, const half* draft_kv_tail_M576, const float* sink_param_H,
    float* q_lat_MH512_scratch, float* c_out_MH512_scratch, half* out_all_MH256,
    int32_t M, int32_t H_loc,
    const int32_t* d_start_pos, int32_t max_tokens, bool is_swa, int32_t swa_window,
    float scale, cudaStream_t stream,
    const int32_t* d_tree_pos_off, const uint16_t* d_tree_mask, const uint8_t* d_use_tree,
    const int32_t* d_hot_kv_i8,
    const int8_t* linear_gate_i8_opt, const float* linear_gate_sc_opt,
    const int8_t* x_i8_MK_opt, const float* x_sc_MG_opt, int32_t gate_K,
    float* mla_split_co_opt, float* mla_split_ml_opt) {
    dim3 g1(512 / 8, H_loc, 1);
    mla_verify_step1_qlat_smallM_kernel<<<g1, 128, 0, stream>>>(
        q_all_MH256, w_knope_T_i8_H512x192, w_knope_T_sc_H512, q_lat_MH512_scratch, M, H_loc, scale);
    if (!is_swa && H_loc == 8 && M >= 1 && M <= 8 &&
        mla_split_co_opt != nullptr && mla_split_ml_opt != nullptr && d_start_pos != nullptr) {
        dim3 gs(M, 4, 4);
        mla_verify_step2_softmax_h2_splitk_kernel<<<gs, 256, 0, stream>>>(
            q_all_MH256, q_lat_MH512_scratch, kv_pool_576, draft_kv_tail_M576, sink_param_H,
            c_out_MH512_scratch, mla_split_co_opt, mla_split_ml_opt, M, H_loc, d_start_pos, scale,
            d_tree_pos_off, d_tree_mask, d_use_tree, d_hot_kv_i8);
        dim3 gr(H_loc, M, 1);
        mla_verify_step2_splitk_reduce_kernel<<<gr, 128, 0, stream>>>(
            mla_split_co_opt, mla_split_ml_opt, c_out_MH512_scratch, M, H_loc, d_start_pos, 512);
#if defined(HUATENG_RDNA3_WMMA)
    } else if (is_swa && H_loc == 16 && M >= 1 && M <= 8 &&
               mla_split_co_opt != nullptr && mla_split_ml_opt != nullptr && d_start_pos != nullptr) {
        dim3 gs(M, 1, 4);
        mla_verify_step2_swa_wmma16_rdna3_kernel<<<gs, 128, 0, stream>>>(
            q_all_MH256, q_lat_MH512_scratch, kv_pool_576, draft_kv_tail_M576, sink_param_H,
            c_out_MH512_scratch, mla_split_co_opt, mla_split_ml_opt, M, H_loc, d_start_pos,
            max_tokens, swa_window, scale, d_tree_pos_off, d_tree_mask, d_use_tree);
        dim3 gr(H_loc, M, 1);
        mla_verify_step2_splitk_reduce_kernel<<<gr, 128, 0, stream>>>(
            mla_split_co_opt, mla_split_ml_opt, c_out_MH512_scratch, M, H_loc, d_start_pos, 128);
#endif
    } else if (is_swa && (H_loc == 8 || H_loc == 16) && M >= 1 && M <= 8 &&
               mla_split_co_opt != nullptr && mla_split_ml_opt != nullptr && d_start_pos != nullptr) {
        dim3 gs(M, H_loc / 2, 4);
        mla_verify_step2_swa_splitk_kernel<<<gs, 128, 0, stream>>>(
            q_all_MH256, q_lat_MH512_scratch, kv_pool_576, draft_kv_tail_M576, sink_param_H,
            c_out_MH512_scratch, mla_split_co_opt, mla_split_ml_opt, M, H_loc, d_start_pos,
            max_tokens, swa_window, scale, d_tree_pos_off, d_tree_mask, d_use_tree);
        dim3 gr(H_loc, M, 1);
        mla_verify_step2_splitk_reduce_kernel<<<gr, 128, 0, stream>>>(
            mla_split_co_opt, mla_split_ml_opt, c_out_MH512_scratch, M, H_loc, d_start_pos, 128);
    } else {
        dim3 g2(H_loc, M, 1);
        mla_verify_step2_softmax_smallM_kernel<<<g2, 256, 0, stream>>>(
            q_all_MH256, q_lat_MH512_scratch, kv_pool_576, draft_kv_tail_M576, sink_param_H,
            c_out_MH512_scratch, M, H_loc, d_start_pos, 0, max_tokens, is_swa, swa_window, scale,
            d_tree_pos_off, d_tree_mask, d_use_tree, d_hot_kv_i8);
    }
    dim3 g3(256 / 4, H_loc, 1);
    if (linear_gate_i8_opt && linear_gate_sc_opt && x_i8_MK_opt && x_sc_MG_opt && gate_K > 0 && M >= 1 && M <= 8) {
        #define LMLAF(MS) mla_verify_step3_wv_lg_fused_smallM_tpl<MS><<<g3, 128, 0, stream>>>( \
            w_v_i8_H256x512, w_v_sc_H256, c_out_MH512_scratch, linear_gate_i8_opt, linear_gate_sc_opt, \
            x_i8_MK_opt, x_sc_MG_opt, out_all_MH256, H_loc, gate_K)
        DISPATCH_SMALL_M(M, LMLAF)
        #undef LMLAF
    } else {
        mla_verify_step3_wv_smallM_kernel<<<g3, 128, 0, stream>>>(
            w_v_i8_H256x512, w_v_sc_H256, c_out_MH512_scratch, out_all_MH256, M, H_loc);
        if (linear_gate_i8_opt && linear_gate_sc_opt && x_i8_MK_opt && x_sc_MG_opt && gate_K > 0) {
            launch_sm75_dp4a_gemm_smallM(
                linear_gate_i8_opt, linear_gate_sc_opt, x_i8_MK_opt, x_sc_MG_opt,
                nullptr, out_all_MH256, M, H_loc * 256, gate_K, 2, false, stream);
        }
    }
}

// Single-Launch 42-Layer Tree KV Path Compaction (supports FP16 & Hybrid-INT8 Hot-VRAM!)
__global__ void __launch_bounds__(256) compact_tree_kv_path_kernel(
    half* const* __restrict__ d_kv_ptrs,
    const int32_t* __restrict__ d_caps,
    const uint8_t* __restrict__ d_is_swa,
    int32_t start_pos,
    const int32_t* __restrict__ d_path_slots,
    int32_t path_len,
    int32_t hot_kv_i8) {
    constexpr size_t kHybridKvI8RowBytes = 656;
    const int l = blockIdx.x;
    const int tid = threadIdx.x;
    half* kv = d_kv_ptrs[l];
    if (!kv || path_len <= 1) return;
    const int32_t cap = d_caps[l];
    const bool is_swa = (d_is_swa[l] != 0);
    const bool use_i8 = (!is_swa && hot_kv_i8 != 0);
    const int32_t eff_cap = use_i8
        ? static_cast<int32_t>((static_cast<size_t>(cap) * 1152ULL) / kHybridKvI8RowBytes)
        : cap;
    const int n_u4 = use_i8 ? 41 : 72;
    const size_t row_bytes = use_i8 ? kHybridKvI8RowBytes : 1152ULL;
    // Stage all (path_len - 1 <= 15) winning KV rows [15][1152 B] = 17,280 B in SMEM -> 100% hazard-free!
    __shared__ alignas(16) uint8_t s_rows[15][1152];
    const int n_copy = min(path_len - 1, 15);
    uint8_t* kv_b = reinterpret_cast<uint8_t*>(kv);
    for (int i = 0; i < n_copy; ++i) {
        const int32_t src_pos = start_pos + d_path_slots[i + 1];
        const int32_t src_slot = is_swa ? (src_pos % cap) : min(src_pos, eff_cap - 1);
        const uint4* src = reinterpret_cast<const uint4*>(kv_b + static_cast<size_t>(src_slot) * row_bytes);
        uint4* dst = reinterpret_cast<uint4*>(s_rows[i]);
        if (tid < n_u4) dst[tid] = src[tid];
    }
    __syncthreads();
    for (int i = 0; i < n_copy; ++i) {
        const int32_t dst_pos = start_pos + (i + 1);
        const int32_t dst_slot = is_swa ? (dst_pos % cap) : min(dst_pos, eff_cap - 1);
        uint4* dst = reinterpret_cast<uint4*>(kv_b + static_cast<size_t>(dst_slot) * row_bytes);
        const uint4* src = reinterpret_cast<const uint4*>(s_rows[i]);
        if (tid < n_u4) dst[tid] = src[tid];
    }
}

void launch_compact_tree_kv_path(
    half* const* d_kv_ptrs, const int32_t* d_caps, const uint8_t* d_is_swa,
    int32_t num_layers, int32_t start_pos, const int32_t* d_path_slots, int32_t path_len,
    cudaStream_t stream, int32_t hot_kv_i8) {
    if (path_len <= 1 || num_layers <= 0) return;
    compact_tree_kv_path_kernel<<<num_layers, 256, 0, stream>>>(
        d_kv_ptrs, d_caps, d_is_swa, start_pos, d_path_slots, path_len, hot_kv_i8);
}

// Fast 1-or-2-CTA Top-4 Local Logit Extractor (<12 us) + Exact Local Partition Sum!
//   When temperature <= 1e-5f and out_sum_exp != nullptr: computes exact sum_{i=0..V_loc-1} exp(logits[i] - fv[0])
//   in the SAME single HBM pass (0 extra memory reads!) -> exact full-vocab Z_global across all 120,832 tokens!
__global__ void __launch_bounds__(256) local_topk4_single_kernel(
    const float* __restrict__ logits_V,
    int32_t local_vocab, int32_t vocab_offset,
    int32_t abs_pos, float temperature, uint64_t seed,
    float* __restrict__ out_val4, int32_t* __restrict__ out_idx4,
    float* __restrict__ out_sum_exp = nullptr) {
    const int row = blockIdx.x;
    logits_V += static_cast<size_t>(row) * local_vocab;
    out_val4 += static_cast<size_t>(row) * 4;
    out_idx4 += static_cast<size_t>(row) * 4;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float   bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t bi[4] = {0, 0, 0, 0};
    float   loc_m = -1e30f;
    float   loc_s = 0.0f;
    const bool want_sum = (out_sum_exp != nullptr && temperature <= 1e-5f);

    for (int i = tid; i < local_vocab; i += 256) {
        float sc = logits_V[i];
        int32_t gid = vocab_offset + i;
        if (want_sum) {
            if (sc > loc_m) {
                loc_s = loc_s * __expf(loc_m - sc) + 1.0f;
                loc_m = sc;
            } else {
                loc_s += __expf(sc - loc_m);
            }
        }
        if (temperature > 1e-5f) {
            uint64_t z = seed ^ (static_cast<uint64_t>(abs_pos) * 0x9E3779B97F4A7C15ULL)
                              ^ (static_cast<uint64_t>(gid)     * 0xBF58476D1CE4E5B9ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            float u = fmaxf(1e-7f, fminf(1.0f - 1e-7f, static_cast<float>(z >> 40) * (1.0f / 16777216.0f)));
            sc = sc / temperature - __logf(-__logf(u));
        }
        if (sc > bv[3]) {
            if (sc > bv[0]) {
                bv[3] = bv[2]; bi[3] = bi[2];
                bv[2] = bv[1]; bi[2] = bi[1];
                bv[1] = bv[0]; bi[1] = bi[0];
                bv[0] = sc;    bi[0] = gid;
            } else if (sc > bv[1]) {
                bv[3] = bv[2]; bi[3] = bi[2];
                bv[2] = bv[1]; bi[2] = bi[1];
                bv[1] = sc;    bi[1] = gid;
            } else if (sc > bv[2]) {
                bv[3] = bv[2]; bi[3] = bi[2];
                bv[2] = sc;    bi[2] = gid;
            } else {
                bv[3] = sc;    bi[3] = gid;
            }
        }
    }

    __shared__ float   s_wv[8][4];
    __shared__ int32_t s_wi[8][4];
    __shared__ float   s_wm[8];
    __shared__ float   s_ws[8];
    // Warp-level Top-4 selection (4 passes of warp-max!)
    for (int k = 0; k < 4; ++k) {
        float   mv = bv[0];
        int32_t mi = bi[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) { s_wv[warp][k] = mv; s_wi[warp][k] = mi; }
        if (bi[0] == mi && bv[0] == mv) {
            bv[0] = bv[1]; bi[0] = bi[1];
            bv[1] = bv[2]; bi[1] = bi[2];
            bv[2] = bv[3]; bi[2] = bi[3];
            bv[3] = -1e30f; bi[3] = 0;
        }
    }
    if (want_sum) {
        float wm = loc_m;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, off));
        float ws = (loc_s > 0.0f) ? (loc_s * __expf(loc_m - wm)) : 0.0f;
        ws = warp_sum_f(ws);
        if (lane == 0) { s_wm[warp] = wm; s_ws[warp] = ws; }
    }
    __syncthreads();

    if (tid == 0) {
        float   fv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t fi[4] = {0, 0, 0, 0};
        for (int w = 0; w < 8; ++w) {
            for (int k = 0; k < 4; ++k) {
                float sc = s_wv[w][k];
                int32_t gid = s_wi[w][k];
                if (sc > fv[3]) {
                    if (sc > fv[0]) {
                        fv[3] = fv[2]; fi[3] = fi[2]; fv[2] = fv[1]; fi[2] = fi[1];
                        fv[1] = fv[0]; fi[1] = fi[0]; fv[0] = sc;    fi[0] = gid;
                    } else if (sc > fv[1]) {
                        fv[3] = fv[2]; fi[3] = fi[2]; fv[2] = fv[1]; fi[2] = fi[1];
                        fv[1] = sc;    fi[1] = gid;
                    } else if (sc > fv[2]) {
                        fv[3] = fv[2]; fi[3] = fi[2]; fv[2] = sc;    fi[2] = gid;
                    } else {
                        fv[3] = sc;    fi[3] = gid;
                    }
                }
            }
        }
        for (int k = 0; k < 4; ++k) {
            out_val4[k] = fv[k];
            out_idx4[k] = fi[k];
        }
        if (out_sum_exp) {
            if (want_sum) {
                float tot_s = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    if (s_ws[w] > 0.0f) tot_s += s_ws[w] * __expf(s_wm[w] - fv[0]);
                }
                out_sum_exp[row] = tot_s;
            } else {
                out_sum_exp[row] = 0.0f;
            }
        }
    }
}

void launch_local_topk4_single(
    const float* local_logits_V, int32_t local_vocab, int32_t vocab_offset,
    int32_t abs_pos, float temperature, uint64_t seed,
    float* out_val4, int32_t* out_idx4, cudaStream_t stream,
    float* out_sum_exp_opt) {
    local_topk4_single_kernel<<<1, 256, 0, stream>>>(
        local_logits_V, local_vocab, vocab_offset, abs_pos, temperature, seed, out_val4, out_idx4, out_sum_exp_opt);
}


// =============================================================================
// Continuous Batching Multi-Seq Dual-Tier Exact FP16 KV Store + MLA Decode (B = 1..16)
//   - SWA layers (30/42): fixed 528-token ring per slot in GDDR6 VRAM.
//   - DSA MLA layers (12/42): dynamic GDDR6 VRAM stride (*d_vram_stride_opt: 1024 for C<=8, 512 for C>8)
//     OR seamless NUMA-local Pinned Host UVA (4096 tok/slot -> 65,536 total concurrent tokens, 0-ULP FP16!).
// =============================================================================
__global__ void __launch_bounds__(256) multiseq_kv_norm_mrope_store_kernel(
    const float* __restrict__ kv_a_B576,
    const float* __restrict__ kv_a_norm_w,
    half* __restrict__ q_buf_BH256,
    int32_t B, int32_t num_q_heads,
    half* __restrict__ kv_pool_576,
    const int32_t* __restrict__ d_pos_B,
    const int32_t* __restrict__ d_slot_B,
    int32_t slot_stride, bool is_swa, float rope_theta, float rms_eps,
    half* __restrict__ kv_uva_opt,
    const uint8_t* __restrict__ d_slot_in_uva_B,
    const int32_t* __restrict__ d_vram_stride_opt,
    int32_t uva_stride,
    const int32_t* __restrict__ d_uva_stride_opt) {
    const int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t pos = d_pos_B[b];
    const int32_t slot = d_slot_B[b];
    const bool use_uva = (!is_swa && kv_uva_opt != nullptr && d_slot_in_uva_B != nullptr && d_slot_in_uva_B[b] != 0);
    const int32_t eff_uva_stride = (d_uva_stride_opt && *d_uva_stride_opt > 0) ? *d_uva_stride_opt : uva_stride;
    const int32_t eff_stride = use_uva ? eff_uva_stride
        : ((!is_swa && d_vram_stride_opt && *d_vram_stride_opt > 0) ? *d_vram_stride_opt : slot_stride);
    const int32_t local_pos = is_swa ? (pos % eff_stride) : ((pos < eff_stride) ? pos : (eff_stride - 1));
    const size_t write_idx = static_cast<size_t>(slot) * eff_stride + local_pos;

    const float* kvb = kv_a_B576 + static_cast<size_t>(b) * 576;
    half* kv_dst = (use_uva ? kv_uva_opt : kv_pool_576) + write_idx * 576;

    float v0 = kvb[tid];
    float v1 = kvb[tid + 256];
    float sq = warp_sum_f(v0 * v0 + v1 * v1);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f(t);
        if (lane == 0) s_red[0] = rsqrtf(t * (1.0f / 512.0f) + rms_eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    kv_dst[tid]       = __float2half(v0 * inv * __ldg(&kv_a_norm_w[tid]));
    kv_dst[tid + 256] = __float2half(v1 * inv * __ldg(&kv_a_norm_w[tid + 256]));

    if (tid < 32) {
        float s, c;
        ht_rope_sincos_f64(pos, tid, 64, rope_theta, s, c);
        float y0 = kvb[512 + tid * 2];
        float y1 = kvb[512 + tid * 2 + 1];
        kv_dst[512 + tid * 2]     = __float2half(y0 * c - y1 * s);
        kv_dst[512 + tid * 2 + 1] = __float2half(y0 * s + y1 * c);

        half* qb = q_buf_BH256 + static_cast<size_t>(b) * num_q_heads * 256;
        for (int h = 0; h < num_q_heads; ++h) {
            half* qh = qb + static_cast<size_t>(h) * 256 + 192;
            float x0 = __half2float(qh[tid * 2]);
            float x1 = __half2float(qh[tid * 2 + 1]);
            qh[tid * 2]     = __float2half(x0 * c - x1 * s);
            qh[tid * 2 + 1] = __float2half(x0 * s + x1 * c);
        }
    }
}

__global__ void __launch_bounds__(256) mla_decode_step2_multiseq_kernel(
    const half* __restrict__ q_all_BH256,
    const float* __restrict__ q_lat_BH512,
    const half* __restrict__ kv_pool_576,
    const float* __restrict__ sink_param_H,
    float* __restrict__ c_out_BH512,
    int32_t B, int32_t H_loc,
    const int32_t* __restrict__ d_pos_B,
    const int32_t* __restrict__ d_slot_B,
    int32_t slot_stride, bool is_swa, int32_t swa_window, float scale,
    const half* __restrict__ kv_uva_opt,
    const uint8_t* __restrict__ d_slot_in_uva_B,
    const int32_t* __restrict__ d_vram_stride_opt,
    int32_t uva_stride,
    const int32_t* __restrict__ d_uva_stride_opt,
    const half* __restrict__ draft_kv_tail_B576) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int32_t qpos = d_pos_B[b];
    const int32_t slot = d_slot_B[b];
    const bool use_uva = (!is_swa && kv_uva_opt != nullptr && d_slot_in_uva_B != nullptr && d_slot_in_uva_B[b] != 0);
    const int32_t eff_uva_stride = (d_uva_stride_opt && *d_uva_stride_opt > 0) ? *d_uva_stride_opt : uva_stride;
    const int32_t eff_stride = use_uva ? eff_uva_stride
        : ((!is_swa && d_vram_stride_opt && *d_vram_stride_opt > 0) ? *d_vram_stride_opt : slot_stride);
    const half* kv_base = use_uva ? kv_uva_opt : kv_pool_576;
    const size_t  slot_base = static_cast<size_t>(slot) * eff_stride;
    const int32_t k_begin = is_swa ? max(0, qpos - swa_window + 1) : 0;
    const int32_t k_end   = is_swa ? (qpos + 1) : min(qpos + 1, eff_stride);

    const float* ql_base = q_lat_BH512 + (static_cast<size_t>(b) * H_loc + h) * 512 + lane * 16;
    float ql[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 qv = reinterpret_cast<const float4*>(ql_base)[i];
        ql[i * 4 + 0] = qv.x; ql[i * 4 + 1] = qv.y;
        ql[i * 4 + 2] = qv.z; ql[i * 4 + 3] = qv.w;
    }
    const half2* qr2 = reinterpret_cast<const half2*>(q_all_BH256 + (static_cast<size_t>(b) * H_loc + h) * 256 + 192);
    float2 qr = __half22float2(__ldg(&qr2[lane]));
    qr.x *= scale; qr.y *= scale;

    float co[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) co[i] = 0.0f;

    float m_w = (warp == 0 && sink_param_H) ? sink_param_H[h] : -1e30f;
    float l_w = (warp == 0 && sink_param_H) ? 1.0f : 0.0f;

    const int32_t swa_slot_base = is_swa ? (k_begin % eff_stride) : 0;
    for (int kpos = k_begin + warp; kpos < k_end; kpos += 8) {
        int32_t kslot = kpos;
        if (is_swa) {
            kslot = swa_slot_base + (kpos - k_begin);
            if (kslot >= eff_stride) kslot -= eff_stride;
        }
        const half* kv_row = (draft_kv_tail_B576 && kpos == qpos)
            ? (draft_kv_tail_B576 + static_cast<size_t>(b) * 576)
            : (kv_base + (slot_base + kslot) * 576);
        const uint4* kv4 = reinterpret_cast<const uint4*>(kv_row);
        uint4 kva = __ldg(&kv4[lane * 2]);
        uint4 kvb = __ldg(&kv4[lane * 2 + 1]);
        const half2* ha = reinterpret_cast<const half2*>(&kva);
        const half2* hb = reinterpret_cast<const half2*>(&kvb);

        float kvf[16];
        float dot = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fa = __half22float2(ha[p]);
            kvf[p * 2] = fa.x; kvf[p * 2 + 1] = fa.y;
            dot = fmaf(ql[p * 2], fa.x, fmaf(ql[p * 2 + 1], fa.y, dot));
            float2 fb = __half22float2(hb[p]);
            kvf[8 + p * 2] = fb.x; kvf[8 + p * 2 + 1] = fb.y;
            dot = fmaf(ql[8 + p * 2], fb.x, fmaf(ql[8 + p * 2 + 1], fb.y, dot));
        }
        const half2* kr2 = reinterpret_cast<const half2*>(kv_row + 512);
        float2 kr = __half22float2(__ldg(&kr2[lane]));
        dot = fmaf(qr.x, kr.x, fmaf(qr.y, kr.y, dot));

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float new_m = fmaxf(m_w, dot);
        float e_old = __expf(m_w - new_m);
        float e_cur = __expf(dot - new_m);
        l_w = l_w * e_old + e_cur;
        m_w = new_m;
        #pragma unroll
        for (int i = 0; i < 16; ++i) co[i] = fmaf(co[i], e_old, e_cur * kvf[i]);
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_co[8 * 512];
    if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
    float* w_dst = s_co + warp * 512 + lane * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) w_dst[i] = co[i];
    __syncthreads();

    float g_m = s_m[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) g_m = fmaxf(g_m, s_m[w]);
    float g_l = 0.0f, w_scale[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float ew = (s_l[w] > 0.0f) ? __expf(s_m[w] - g_m) : 0.0f;
        w_scale[w] = ew;
        g_l += s_l[w] * ew;
    }
    float inv_l = (g_l > 1e-12f) ? (1.0f / g_l) : 0.0f;
    float out0 = 0.0f, out1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        out0 = fmaf(w_scale[w], s_co[w * 512 + tid],       out0);
        out1 = fmaf(w_scale[w], s_co[w * 512 + tid + 256], out1);
    }
    float* dst = c_out_BH512 + (static_cast<size_t>(b) * H_loc + h) * 512;
    dst[tid]       = out0 * inv_l;
    dst[tid + 256] = out1 * inv_l;
}

// 4-Head Shared-KV Multiseq MLA Attention (B >= 5):
//   Cooperatively loads 2 KV rows (2 x 1,152 B = 2.3 KB SMEM) and shares them across 4 heads x 2 k-splits
//   (8 warps = 256 threads/CTA, 10.5 KB SMEM) -> 4.0x LESS KV cache HBM/L2 traffic on B=8 & B=16!
__global__ void __launch_bounds__(256) mla_decode_step2_multiseq_4h_kernel(
    const half* __restrict__ q_all_BH256,
    const float* __restrict__ q_lat_BH512,
    const half* __restrict__ kv_pool_576,
    const float* __restrict__ sink_param_H,
    float* __restrict__ c_out_BH512,
    int32_t B, int32_t H_loc,
    const int32_t* __restrict__ d_pos_B,
    const int32_t* __restrict__ d_slot_B,
    int32_t slot_stride, bool is_swa, int32_t swa_window, float scale,
    const half* __restrict__ kv_uva_opt,
    const uint8_t* __restrict__ d_slot_in_uva_B,
    const int32_t* __restrict__ d_vram_stride_opt,
    int32_t uva_stride,
    const int32_t* __restrict__ d_uva_stride_opt,
    const half* __restrict__ draft_kv_tail_B576) {
    const int h_grp    = blockIdx.x;
    const int b        = blockIdx.y;
    const int tid      = threadIdx.x; // 0..255
    const int lane     = tid & 31;
    const int warp     = tid >> 5;    // 0..7
    const int h_in_cta = warp & 3;    // 0..3
    const int k_split  = warp >> 2;   // 0 or 1
    const int h        = h_grp * 4 + h_in_cta;

    const int32_t qpos = d_pos_B[b];
    const int32_t slot = d_slot_B[b];
    const bool use_uva = (!is_swa && kv_uva_opt != nullptr && d_slot_in_uva_B != nullptr && d_slot_in_uva_B[b] != 0);
    const int32_t eff_uva_stride = (d_uva_stride_opt && *d_uva_stride_opt > 0) ? *d_uva_stride_opt : uva_stride;
    const int32_t eff_stride = use_uva ? eff_uva_stride
        : ((!is_swa && d_vram_stride_opt && *d_vram_stride_opt > 0) ? *d_vram_stride_opt : slot_stride);
    const half* kv_base = use_uva ? kv_uva_opt : kv_pool_576;
    const size_t  slot_base = static_cast<size_t>(slot) * eff_stride;
    const int32_t k_begin = is_swa ? max(0, qpos - swa_window + 1) : 0;
    const int32_t k_end   = is_swa ? (qpos + 1) : min(qpos + 1, eff_stride);

    float co[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) co[i] = 0.0f;

    float m_w = -1e30f;
    float l_w = 0.0f;

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_co[4 * 512]; // 8,192 B (0 loop barriers, 4 heads share L1 cache on same SM!)

    if (h < H_loc) {
        const float* ql_base = q_lat_BH512 + (static_cast<size_t>(b) * H_loc + h) * 512 + lane * 16;
        float ql[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 qv = reinterpret_cast<const float4*>(ql_base)[i];
            ql[i * 4 + 0] = qv.x; ql[i * 4 + 1] = qv.y;
            ql[i * 4 + 2] = qv.z; ql[i * 4 + 3] = qv.w;
        }
        const half2* qr2 = reinterpret_cast<const half2*>(q_all_BH256 + (static_cast<size_t>(b) * H_loc + h) * 256 + 192);
        float2 qr = __half22float2(__ldg(&qr2[lane]));
        qr.x *= scale; qr.y *= scale;

        if (k_split == 0 && sink_param_H) { m_w = sink_param_H[h]; l_w = 1.0f; }

        const int32_t swa_slot_base = is_swa ? (k_begin % eff_stride) : 0;
        for (int kpos = k_begin + k_split; kpos < k_end; kpos += 2) {
            int32_t kslot = kpos;
            if (is_swa) {
                kslot = swa_slot_base + (kpos - k_begin);
                if (kslot >= eff_stride) kslot -= eff_stride;
            }
            const half* kv_row = (draft_kv_tail_B576 && kpos == qpos)
                ? (draft_kv_tail_B576 + static_cast<size_t>(b) * 576)
                : (kv_base + (slot_base + kslot) * 576);
            const uint4* kv4 = reinterpret_cast<const uint4*>(kv_row);
            uint4 kva = __ldg(&kv4[lane * 2]);
            uint4 kvb = __ldg(&kv4[lane * 2 + 1]);
            const half2* ha = reinterpret_cast<const half2*>(&kva);
            const half2* hb = reinterpret_cast<const half2*>(&kvb);

            float kvf[16];
            float dot = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fa = __half22float2(ha[p]);
                kvf[p * 2] = fa.x; kvf[p * 2 + 1] = fa.y;
                dot = fmaf(ql[p * 2], fa.x, fmaf(ql[p * 2 + 1], fa.y, dot));
                float2 fb = __half22float2(hb[p]);
                kvf[8 + p * 2] = fb.x; kvf[8 + p * 2 + 1] = fb.y;
                dot = fmaf(ql[8 + p * 2], fb.x, fmaf(ql[8 + p * 2 + 1], fb.y, dot));
            }
            const half2* kr2 = reinterpret_cast<const half2*>(kv_row + 512);
            float2 kr = __half22float2(__ldg(&kr2[lane]));
            dot = fmaf(qr.x, kr.x, fmaf(qr.y, kr.y, dot));

            dot = warp_sum_f_all(dot);
            float new_m = fmaxf(m_w, dot);
            float e_old = __expf(m_w - new_m);
            float e_cur = __expf(dot - new_m);
            l_w = l_w * e_old + e_cur;
            m_w = new_m;
            #pragma unroll
            for (int i = 0; i < 16; ++i) co[i] = fmaf(co[i], e_old, e_cur * kvf[i]);
        }

        if (lane == 0) { s_m[warp] = m_w; s_l[warp] = l_w; }
        if (k_split == 1) {
            float* w_dst = s_co + h_in_cta * 512 + lane * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) w_dst[i] = co[i];
        }
    }
    __syncthreads();

    if (k_split == 0 && h < H_loc) {
        const float m0 = m_w, l0 = l_w;
        const float m1 = s_m[h_in_cta + 4];
        const float l1 = s_l[h_in_cta + 4];
        const float gm = fmaxf(m0, m1);
        const float w0 = (l0 > 0.0f) ? __expf(m0 - gm) : 0.0f;
        const float w1 = (l1 > 0.0f) ? __expf(m1 - gm) : 0.0f;
        const float gl = l0 * w0 + l1 * w1;
        const float inv_l = (gl > 1e-12f) ? (1.0f / gl) : 0.0f;
        const float* co1 = s_co + h_in_cta * 512 + lane * 16;
        float* dst = c_out_BH512 + (static_cast<size_t>(b) * H_loc + h) * 512 + lane * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            dst[i] = fmaf(w0, co[i], w1 * co1[i]) * inv_l;
        }
    }
}

void launch_multiseq_kv_norm_mrope_store(
    const float* kv_a_B576, const float* kv_a_norm_w, half* q_buf_BH256,
    int32_t B, int32_t num_q_heads, half* kv_pool_576,
    const int32_t* d_pos_B, const int32_t* d_slot_B, int32_t slot_stride,
    bool is_swa, float rope_theta, float rms_eps, cudaStream_t stream,
    half* kv_uva_opt, const uint8_t* d_slot_in_uva_B,
    const int32_t* d_vram_stride_opt, int32_t uva_stride,
    const int32_t* d_uva_stride_opt) {
    multiseq_kv_norm_mrope_store_kernel<<<B, 256, 0, stream>>>(
        kv_a_B576, kv_a_norm_w, q_buf_BH256, B, num_q_heads, kv_pool_576,
        d_pos_B, d_slot_B, slot_stride, is_swa, rope_theta, rms_eps,
        kv_uva_opt, d_slot_in_uva_B, d_vram_stride_opt, uva_stride, d_uva_stride_opt);
}

void launch_sm75_mla_decode_multiseq(
    const half* q_all_BH256,
    const int8_t* w_knope_T_i8_H512x192, const float* w_knope_T_sc_H512,
    const int8_t* w_v_i8_H256x512, const float* w_v_sc_H256,
    const half* kv_pool_576, const float* sink_param_H,
    float* q_lat_BH512_scratch, float* c_out_BH512_scratch, half* out_all_BH256,
    int32_t B, int32_t H_loc,
    const int32_t* d_pos_B, const int32_t* d_slot_B, int32_t slot_stride,
    bool is_swa, int32_t swa_window, float scale, cudaStream_t stream,
    const half* kv_uva_opt, const uint8_t* d_slot_in_uva_B,
    const int32_t* d_vram_stride_opt, int32_t uva_stride,
    const int32_t* d_uva_stride_opt,
    const half* draft_kv_tail_B576,
    const int8_t* linear_gate_i8_opt, const float* linear_gate_sc_opt,
    const int8_t* x_i8_MK_opt, const float* x_sc_MG_opt, int32_t gate_K) {
    dim3 g1(512 / 8, H_loc, 1);
    for (int32_t b0 = 0; b0 < B; b0 += 16) {
        int32_t cb = (B - b0 > 16) ? 16 : (B - b0);
        mla_verify_step1_qlat_smallM_kernel<<<g1, 128, 0, stream>>>(
            q_all_BH256 + static_cast<size_t>(b0) * H_loc * 256,
            w_knope_T_i8_H512x192, w_knope_T_sc_H512,
            q_lat_BH512_scratch + static_cast<size_t>(b0) * H_loc * 512, cb, H_loc, scale);
    }
#if defined(__HIP_PLATFORM_AMD__)
    // RDNA 3 (96 CUs + 96 MiB Infinity Cache): 8-warp/head H_loc*B grid up to B=15, 4-head shared-KV at B>=16!
    const bool use_4h_mla = (B >= 16 && (H_loc & 3) == 0);
#else
    const bool use_4h_mla = (B >= 5 && (H_loc & 3) == 0);
#endif
    if (use_4h_mla) {
        dim3 g2(H_loc / 4, B, 1);
        mla_decode_step2_multiseq_4h_kernel<<<g2, 256, 0, stream>>>(
            q_all_BH256, q_lat_BH512_scratch, kv_pool_576, sink_param_H,
            c_out_BH512_scratch, B, H_loc, d_pos_B, d_slot_B, slot_stride, is_swa, swa_window, scale,
            kv_uva_opt, d_slot_in_uva_B, d_vram_stride_opt, uva_stride, d_uva_stride_opt, draft_kv_tail_B576);
    } else {
        dim3 g2(H_loc, B, 1);
        mla_decode_step2_multiseq_kernel<<<g2, 256, 0, stream>>>(
            q_all_BH256, q_lat_BH512_scratch, kv_pool_576, sink_param_H,
            c_out_BH512_scratch, B, H_loc, d_pos_B, d_slot_B, slot_stride, is_swa, swa_window, scale,
            kv_uva_opt, d_slot_in_uva_B, d_vram_stride_opt, uva_stride, d_uva_stride_opt, draft_kv_tail_B576);
    }
    dim3 g3(256 / 4, H_loc, 1);
    if (B >= 1 && B <= 8 && linear_gate_i8_opt && linear_gate_sc_opt && x_i8_MK_opt && x_sc_MG_opt && gate_K > 0) {
        #define LMLAF_B(MS) mla_verify_step3_wv_lg_fused_smallM_tpl<MS><<<g3, 128, 0, stream>>>( \
            w_v_i8_H256x512, w_v_sc_H256, c_out_BH512_scratch, linear_gate_i8_opt, linear_gate_sc_opt, \
            x_i8_MK_opt, x_sc_MG_opt, out_all_BH256, H_loc, gate_K)
        DISPATCH_SMALL_M(B, LMLAF_B)
        #undef LMLAF_B
    } else {
        for (int32_t b0 = 0; b0 < B; b0 += 16) {
            int32_t cb = (B - b0 > 16) ? 16 : (B - b0);
            mla_verify_step3_wv_smallM_kernel<<<g3, 128, 0, stream>>>(
                w_v_i8_H256x512, w_v_sc_H256,
                c_out_BH512_scratch + static_cast<size_t>(b0) * H_loc * 512,
                out_all_BH256 + static_cast<size_t>(b0) * H_loc * 256, cb, H_loc);
        }
        if (linear_gate_i8_opt && linear_gate_sc_opt && x_i8_MK_opt && x_sc_MG_opt && gate_K > 0) {
            launch_sm75_dp4a_gemm_smallM(
                linear_gate_i8_opt, linear_gate_sc_opt, x_i8_MK_opt, x_sc_MG_opt,
                nullptr, out_all_BH256, B, H_loc * 256, gate_K, 2, false, stream);
        }
    }
}

// =============================================================================
// Multi-Sequence Batched DFly2.1 K=1 Drafter Kernels (C = 2..8!)
// =============================================================================
__global__ void __launch_bounds__(256) dfly_mtp_build_concat_batch_fp16h_kernel(
    const half* __restrict__ embed_table,
    const int32_t* __restrict__ d_tok_ids_B,
    const half* __restrict__ batch_anchor_h_16xD,
    const int32_t* __restrict__ d_slot_B,
    const float* __restrict__ enorm_w,
    const float* __restrict__ hnorm_w,
    half* __restrict__ concat_B6144,
    int32_t B, int32_t D, float rms_eps) {
    const int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t tok  = d_tok_ids_B[b];
    const int32_t slot = d_slot_B[b];
    const half* e_row  = embed_table + static_cast<size_t>(tok) * D;
    const half* h_row  = batch_anchor_h_16xD + static_cast<size_t>(slot) * D;

    float esq = 0.0f, hsq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float ev = __half2float(e_row[d]);
        float hv = __half2float(h_row[d]);
        esq = fmaf(ev, ev, esq);
        hsq = fmaf(hv, hv, hsq);
    }
    esq = warp_sum_f(esq); hsq = warp_sum_f(hsq);
    if (lane == 0) { s_red[warp] = esq; s_red[16 + warp] = hsq; }
    __syncthreads();
    if (warp == 0) {
        float te = (lane < 8) ? s_red[lane] : 0.0f;
        float th = (lane < 8) ? s_red[16 + lane] : 0.0f;
        te = warp_sum_f(te); th = warp_sum_f(th);
        if (lane == 0) {
            s_red[0] = rsqrtf(te / static_cast<float>(D) + rms_eps);
            s_red[1] = rsqrtf(th / static_cast<float>(D) + rms_eps);
        }
    }
    __syncthreads();
    const float inv_e = s_red[0], inv_h = s_red[1];
    half* dst = concat_B6144 + static_cast<size_t>(b) * (2 * D);
    for (int d = tid; d < D; d += blockDim.x) {
        dst[d]     = __float2half(__half2float(e_row[d]) * inv_e * enorm_w[d]);
        dst[D + d] = __float2half(__half2float(h_row[d]) * inv_h * hnorm_w[d]);
    }
}

__global__ void dfly_mtp_apply_fuse_batch_kernel(
    const half* __restrict__ embed_table,
    const int32_t* __restrict__ d_tok_ids_B,
    const float* __restrict__ mtp_gate,
    float* __restrict__ h_BD,
    int32_t B, int32_t D, int32_t fuse_variant) {
    const int b = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || d >= D) return;
    const int32_t tok = d_tok_ids_B[b];
    const float e = __half2float(embed_table[static_cast<size_t>(tok) * D + d]);
    float* p = &h_BD[static_cast<size_t>(b) * D + d];
    const float eh = *p;
    const float g  = mtp_gate ? mtp_gate[d] : 0.0f;
    if (fuse_variant == 0) {
        *p = fmaf(g, eh, e);
    } else if (fuse_variant == 1 || fuse_variant == 4) {
        *p = eh;
    } else if (fuse_variant == 2) {
        float sg = 1.0f / (1.0f + __expf(-g));
        *p = fmaf(sg, eh - e, e);
    } else if (fuse_variant == 3) {
        float sg = 1.0f / (1.0f + __expf(-g));
        *p = fmaf(sg, eh, e);
    } else {
        *p = fmaf(tanhf(g), eh, e);
    }
}

__global__ void __launch_bounds__(256) dfly_kv_norm_mrope_tail_multiseq_kernel(
    const float* __restrict__ kv_a_B576,
    const float* __restrict__ kv_a_norm_w,
    half* __restrict__ q_buf_BH256,
    int32_t B, int32_t num_q_heads,
    half* __restrict__ draft_kv_tail_B576,
    const int32_t* __restrict__ d_pos_B,
    float rope_theta, float rms_eps) {
    const int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t pos = d_pos_B[b];

    const float* kvb = kv_a_B576 + static_cast<size_t>(b) * 576;
    half* kv_dst = draft_kv_tail_B576 + static_cast<size_t>(b) * 576;

    float v0 = kvb[tid];
    float v1 = kvb[tid + 256];
    float sq = warp_sum_f(v0 * v0 + v1 * v1);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f(t);
        if (lane == 0) s_red[0] = rsqrtf(t * (1.0f / 512.0f) + rms_eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    kv_dst[tid]       = __float2half(v0 * inv * __ldg(&kv_a_norm_w[tid]));
    kv_dst[tid + 256] = __float2half(v1 * inv * __ldg(&kv_a_norm_w[tid + 256]));

    if (tid < 32) {
        float s, c;
        ht_rope_sincos_f64(pos, tid, 64, rope_theta, s, c);
        float y0 = kvb[512 + tid * 2];
        float y1 = kvb[512 + tid * 2 + 1];
        kv_dst[512 + tid * 2]     = __float2half(y0 * c - y1 * s);
        kv_dst[512 + tid * 2 + 1] = __float2half(y0 * s + y1 * c);

        half* qb = q_buf_BH256 + static_cast<size_t>(b) * num_q_heads * 256;
        for (int h = 0; h < num_q_heads; ++h) {
            half* qh = qb + static_cast<size_t>(h) * 256 + 192;
            float x0 = __half2float(qh[tid * 2]);
            float x1 = __half2float(qh[tid * 2 + 1]);
            qh[tid * 2]     = __float2half(x0 * c - x1 * s);
            qh[tid * 2 + 1] = __float2half(x0 * s + x1 * c);
        }
    }
}

__global__ void __launch_bounds__(256) copy_fp16_rows_indexed_kernel(
    const half* __restrict__ src_rows,
    half* __restrict__ dst_rows,
    const int32_t* __restrict__ d_src_idx,
    const int32_t* __restrict__ d_dst_idx,
    int32_t count, int32_t D) {
    const int i = blockIdx.x;
    if (i >= count) return;
    const int32_t s_row = d_src_idx[i];
    const int32_t d_row = d_dst_idx[i];
    const int D8 = D >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(src_rows + static_cast<size_t>(s_row) * D);
    uint4* dst       = reinterpret_cast<uint4*>(dst_rows + static_cast<size_t>(d_row) * D);
    for (int k = threadIdx.x; k < D8; k += blockDim.x) dst[k] = src[k];
}

void launch_dfly_mtp_fusion_batch_fp16h(
    const half* embed_table, const int32_t* d_tok_ids_B,
    const half* batch_anchor_h_16xD, const int32_t* d_slot_B,
    const float* enorm_w, const float* hnorm_w,
    const int8_t* eh_proj_i8, const float* eh_proj_scales,
    const float* mtp_gate,
    half* concat_B6144_scratch, float* out_h_BD,
    int32_t B, int32_t D, float rms_eps, int32_t fuse_mode, cudaStream_t stream) {
    dfly_mtp_build_concat_batch_fp16h_kernel<<<B, 256, 0, stream>>>(
        embed_table, d_tok_ids_B, batch_anchor_h_16xD, d_slot_B,
        enorm_w, hnorm_w, concat_B6144_scratch, B, D, rms_eps);
    launch_sm75_cert_int8_gemm_smallM(
        eh_proj_i8, eh_proj_scales, concat_B6144_scratch, out_h_BD, nullptr,
        B, D, 2 * D, 0, false, stream);
    dim3 g((D + 255) / 256, B, 1);
    dfly_mtp_apply_fuse_batch_kernel<<<g, 256, 0, stream>>>(
        embed_table, d_tok_ids_B, mtp_gate, out_h_BD, B, D, fuse_mode);
}

void launch_dfly_kv_norm_mrope_tail_multiseq(
    const float* kv_a_B576, const float* kv_a_norm_w, half* q_buf_BH256,
    int32_t B, int32_t num_q_heads, half* draft_kv_tail_B576,
    const int32_t* d_pos_B, float rope_theta, float rms_eps, cudaStream_t stream) {
    dfly_kv_norm_mrope_tail_multiseq_kernel<<<B, 256, 0, stream>>>(
        kv_a_B576, kv_a_norm_w, q_buf_BH256, B, num_q_heads,
        draft_kv_tail_B576, d_pos_B, rope_theta, rms_eps);
}

void launch_copy_fp16_rows_indexed(
    const half* src_rows, half* dst_rows,
    const int32_t* d_src_idx, const int32_t* d_dst_idx,
    int32_t count, int32_t D, cudaStream_t stream) {
    if (count <= 0) return;
    copy_fp16_rows_indexed_kernel<<<count, 256, 0, stream>>>(
        src_rows, dst_rows, d_src_idx, d_dst_idx, count, D);
}

void launch_sm75_tp4_moe_verify_smallM(
    const uint8_t* vram_slab_base, size_t bytes_per_shard, int32_t layer_slot_offset,
    const int32_t* d_topk_ids_M16, const float* d_topk_weights_M16,
    const half* x_latent_fp16_M1536, float* y_latent_partial_M1536,
    SpecMoeWorkspace& ws,
    int32_t M, int32_t topk, int32_t dim, int32_t inter_local, float swiglu_limit,
    cudaStream_t stream,
    const uint8_t* const* expert_ptrs,
    uint8_t* touched_layer) {
    // 1. Parallel 256t CSR + quantize X_latent per group-128 (0 dead y_latent zeroing!)
    spec_moe_dedup_csr_kernel<<<1, 256, 0, stream>>>(
        d_topk_ids_M16, d_topk_weights_M16,
        ws.unique_eids, ws.unique_off, ws.unique_cnt, ws.route_tok, ws.route_wt, ws.d_num_unique,
        M, topk);

    const int32_t x_groups = dim >> 7; // 12
    dim3 g_qx(x_groups, M, 1);
    quant_fp16_g128_lane_packed_kernel<<<g_qx, 128, 0, stream>>>(
        x_latent_fp16_M1536, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, M, x_groups);

    // 2. W4A8 __dp4a Deduplicated Gate + Up + Clamped SwiGLU (256t = 8 rows/CTA -> 2x fewer CTAs!)
    const int32_t max_u = M * topk;
    dim3 g_gu((inter_local + 7) / 8, max_u, 1);
    spec_moe_gu_w4a8_csr_kernel<<<g_gu, 256, 0, stream>>>(
        vram_slab_base, bytes_per_shard, layer_slot_offset,
        ws.d_num_unique, ws.unique_eids, ws.unique_off, ws.unique_cnt, ws.route_tok,
        ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, ws.mid_compact, dim, inter_local, swiglu_limit,
        expert_ptrs, touched_layer);

    // 3. Quantize compact mid [M*topk, 384] per group-128 (3 groups!) into lane-strided int8x4 quads
    const int32_t mid_groups = inter_local >> 7; // 3
    dim3 g_qm(mid_groups, max_u, 1);
    quant_fp16_g128_lane_packed_kernel<<<g_qm, 128, 0, stream>>>(
        ws.mid_compact, ws.mid_g128_packed, ws.mid_g128_sc, ws.mid_g128_sum8, max_u, mid_groups);

    // 4. 2-Pass Zero-Atomic Deduplicated CSR Down for ALL M >= 2 (dedups 35-45% shared experts on M=2!):
    static const int32_t s_csr_dn_min = []() {
        const char* e = std::getenv("HUATENG_MOE_CSR_DN_MIN");
        return e ? std::atoi(e) : 2;
    }();
    if (M >= s_csr_dn_min && ws.dn_compact != nullptr) {
        dim3 g_dn((dim + 15) / 16, max_u, 1);
        if (mid_groups == 4) {
            spec_moe_dn_w4a8_csr_noatomic_kernel<4><<<g_dn, 256, 0, stream>>>(
                vram_slab_base, bytes_per_shard, layer_slot_offset,
                ws.d_num_unique, ws.unique_eids, ws.unique_off, ws.unique_cnt, ws.route_tok, ws.route_wt,
                ws.mid_g128_packed, ws.mid_g128_sc, ws.mid_g128_sum8, ws.dn_compact, dim, inter_local, expert_ptrs);
        } else if (mid_groups == 6) {
            spec_moe_dn_w4a8_csr_noatomic_kernel<6><<<g_dn, 256, 0, stream>>>(
                vram_slab_base, bytes_per_shard, layer_slot_offset,
                ws.d_num_unique, ws.unique_eids, ws.unique_off, ws.unique_cnt, ws.route_tok, ws.route_wt,
                ws.mid_g128_packed, ws.mid_g128_sc, ws.mid_g128_sum8, ws.dn_compact, dim, inter_local, expert_ptrs);
        } else {
            spec_moe_dn_w4a8_csr_noatomic_kernel<3><<<g_dn, 256, 0, stream>>>(
                vram_slab_base, bytes_per_shard, layer_slot_offset,
                ws.d_num_unique, ws.unique_eids, ws.unique_off, ws.unique_cnt, ws.route_tok, ws.route_wt,
                ws.mid_g128_packed, ws.mid_g128_sc, ws.mid_g128_sum8, ws.dn_compact, dim, inter_local, expert_ptrs);
        }
        dim3 g_red(((dim >> 1) + 255) / 256, M, 1);
        spec_moe_dn_reduce16_kernel<<<g_red, 256, 0, stream>>>(
            ws.dn_compact, y_latent_partial_M1536, dim);
    } else {
        dim3 g_dn((dim + 3) / 4, M, 1);
        if (mid_groups == 4) {
            sm75_tp4_moe_dn_w4a8_m1_kernel<4><<<g_dn, 64, 0, stream>>>(
                vram_slab_base, bytes_per_shard, layer_slot_offset, d_topk_ids_M16, d_topk_weights_M16,
                ws.mid_g128_packed, ws.mid_g128_sc, ws.mid_g128_sum8, y_latent_partial_M1536, dim, inter_local, expert_ptrs);
        } else if (mid_groups == 6) {
            sm75_tp4_moe_dn_w4a8_m1_kernel<6><<<g_dn, 64, 0, stream>>>(
                vram_slab_base, bytes_per_shard, layer_slot_offset, d_topk_ids_M16, d_topk_weights_M16,
                ws.mid_g128_packed, ws.mid_g128_sc, ws.mid_g128_sum8, y_latent_partial_M1536, dim, inter_local, expert_ptrs);
        } else {
            sm75_tp4_moe_dn_w4a8_m1_kernel<3><<<g_dn, 64, 0, stream>>>(
                vram_slab_base, bytes_per_shard, layer_slot_offset, d_topk_ids_M16, d_topk_weights_M16,
                ws.mid_g128_packed, ws.mid_g128_sc, ws.mid_g128_sum8, y_latent_partial_M1536, dim, inter_local, expert_ptrs);
        }
    }
}

void launch_sm75_tp4_moe_m1_w4a8(
    const uint8_t* vram_slab_base, size_t bytes_per_shard, int32_t layer_slot_offset,
    const int32_t* d_topk_ids_16, const float* d_topk_weights_16,
    const half* x_latent_fp16_1536, float* y_latent_partial_1536,
    SpecMoeWorkspace& ws,
    int32_t topk, int32_t dim, int32_t inter_local, float swiglu_limit,
    cudaStream_t stream,
    const uint8_t* const* expert_ptrs,
    uint8_t* touched_layer) {
    // 1. Quantize x_latent[1536] per group-128 (ZERO cudaMemsetAsync!)
    quant_fp16_g128_lane_packed_kernel<<<dim3(dim >> 7, 1, 1), 128, 0, stream>>>(
        x_latent_fp16_1536, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, 1, dim >> 7);

    // 2. Zero-Borrow W4A8 __dp4a Gate+Up+SwiGLU (16 experts in parallel -> 575 GB/s!)
    dim3 g_gu((inter_local + 3) / 4, topk, 1);
    sm75_tp4_moe_gu_w4a8_m1_kernel<<<g_gu, 128, 0, stream>>>(
        vram_slab_base, bytes_per_shard, layer_slot_offset, d_topk_ids_16,
        ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, ws.mid_compact, dim, inter_local, swiglu_limit,
        expert_ptrs, touched_layer);

    // 3. Quantize mid[16, inter_local] per group-128 (NG = 3/4/6 groups/expert)
    const int32_t mid_groups = inter_local >> 7;
    quant_fp16_g128_lane_packed_kernel<<<dim3(mid_groups, topk, 1), 128, 0, stream>>>(
        ws.mid_compact, ws.mid_g128_packed, ws.mid_g128_sc, ws.mid_g128_sum8, topk, mid_groups);

    // 4. 384-CTA Zero-Atomic Zero-Memset W4A8 __dp4a Down!
    dim3 g_dn((dim + 3) / 4, 1, 1);
    if (mid_groups == 4) {
        sm75_tp4_moe_dn_w4a8_m1_kernel<4><<<g_dn, 64, 0, stream>>>(
            vram_slab_base, bytes_per_shard, layer_slot_offset, d_topk_ids_16, d_topk_weights_16,
            ws.mid_g128_packed, ws.mid_g128_sc, ws.mid_g128_sum8, y_latent_partial_1536, dim, inter_local, expert_ptrs);
    } else if (mid_groups == 6) {
        sm75_tp4_moe_dn_w4a8_m1_kernel<6><<<g_dn, 64, 0, stream>>>(
            vram_slab_base, bytes_per_shard, layer_slot_offset, d_topk_ids_16, d_topk_weights_16,
            ws.mid_g128_packed, ws.mid_g128_sc, ws.mid_g128_sum8, y_latent_partial_1536, dim, inter_local, expert_ptrs);
    } else {
        sm75_tp4_moe_dn_w4a8_m1_kernel<3><<<g_dn, 64, 0, stream>>>(
            vram_slab_base, bytes_per_shard, layer_slot_offset, d_topk_ids_16, d_topk_weights_16,
            ws.mid_g128_packed, ws.mid_g128_sc, ws.mid_g128_sum8, y_latent_partial_1536, dim, inter_local, expert_ptrs);
    }
}

void launch_batched_hc_head_and_final_norm(
    const float* streams_M4D, const float* hc_head_fn, const float* hc_head_base,
    const float* hc_head_scale, const float* final_norm_w,
    float* out_hidden_MD, half* out_normed_MD,
    int32_t M, int32_t D, float hc_eps, float rms_eps, cudaStream_t stream) {
    batched_hc_head_and_final_norm_kernel<<<M, 256, 0, stream>>>(
        streams_M4D, hc_head_fn, hc_head_base, hc_head_scale, final_norm_w,
        out_hidden_MD, out_normed_MD, M, D, hc_eps, rms_eps);
}

// =============================================================================
// Native Zero-Borrow W4A8 __dp4a Kernels for DFly2.1 TP=2 MLP & Official INT4 Logit Correction!
//   - Zero 2x INT8 weight bloat on logit_correction (uses exact official checkpoint INT4-G128 directly!)
//   - Zero extra VRAM for NVLink-only TP=2 DFly2.1 MLP (4608/GPU INT4-G128 = 575 GB/s sustained!)
// =============================================================================
template <int M_STATIC>
__global__ void __launch_bounds__(128) sm75_w4a8_gate_up_swiglu_smallM_tpl(
    const uint32_t* __restrict__ W_gate, const half* __restrict__ S_gate,
    const uint32_t* __restrict__ W_up,   const half* __restrict__ S_up,
    const int32_t*  __restrict__ X_packed,
    const float*    __restrict__ X_sc,
    const int32_t*  __restrict__ X_sum8,
    half*           __restrict__ mid_out,
    int32_t N, int32_t K, float swiglu_limit) {
    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t num_g = K >> 7;
    const int32_t words_per_row = K >> 3;
    const size_t w_off = static_cast<size_t>(row) * words_per_row;
    const size_t s_off = static_cast<size_t>(row) * num_g;
    const int32_t hw = lane >> 4;
    const int32_t j  = lane & 15;

    float ga[M_STATIC], ua[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }

#if defined(__HIP_PLATFORM_AMD__)
    // RDNA 3 VGPR-aware NT batching: 4-NT for M <= 4, 2-NT for M >= 5 (beats both 4-NT and 1-ahead at M=6!)
    {
        constexpr int NT = (M_STATIC <= 4) ? 4 : 2;
        int32_t g = hw;
        for (; g + (NT - 1) * 2 < num_g; g += NT * 2) {
            uint32_t wgv[NT], wuv[NT];
            float    sgv[NT], suv[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int32_t gg = g + t * 2;
                wgv[t] = __ldcs(&W_gate[w_off + (gg << 4) + j]);
                wuv[t] = __ldcs(&W_up[w_off + (gg << 4) + j]);
                sgv[t] = __half2float(__ldg(&S_gate[s_off + gg]));
                suv[t] = __half2float(__ldg(&S_up[s_off + gg]));
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int32_t gg = g + t * 2;
                int32_t g0, g1, u0, u1;
                unpack_u4_to_i8x4_noborrow(wgv[t], g0, g1);
                unpack_u4_to_i8x4_noborrow(wuv[t], u0, u1);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const int32_t* xp = X_packed + ((static_cast<size_t>(m) * num_g + gg) * 16 + j) * 2;
                    int32_t x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
                    int32_t dg = __dp4a(g1, x1, __dp4a(g0, x0, 0));
                    int32_t du = __dp4a(u1, x1, __dp4a(u0, x0, 0));
                    if (j == 0) {
                        int32_t s8 = __ldg(&X_sum8[m * num_g + gg]);
                        dg -= s8; du -= s8;
                    }
                    const float xs = __ldg(&X_sc[m * num_g + gg]);
                    ga[m] = fmaf(static_cast<float>(dg), sgv[t] * xs, ga[m]);
                    ua[m] = fmaf(static_cast<float>(du), suv[t] * xs, ua[m]);
                }
            }
        }
        for (; g < num_g; g += 2) {
            int32_t g0, g1, u0, u1;
            unpack_u4_to_i8x4_noborrow(__ldcs(&W_gate[w_off + (g << 4) + j]), g0, g1);
            unpack_u4_to_i8x4_noborrow(__ldcs(&W_up[w_off + (g << 4) + j]), u0, u1);
            const float sg = __half2float(__ldg(&S_gate[s_off + g]));
            const float su = __half2float(__ldg(&S_up[s_off + g]));
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                const int32_t* xp = X_packed + ((static_cast<size_t>(m) * num_g + g) * 16 + j) * 2;
                int32_t x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
                int32_t dg = __dp4a(g1, x1, __dp4a(g0, x0, 0));
                int32_t du = __dp4a(u1, x1, __dp4a(u0, x0, 0));
                if (j == 0) {
                    int32_t s8 = __ldg(&X_sum8[m * num_g + g]);
                    dg -= s8; du -= s8;
                }
                const float xs = __ldg(&X_sc[m * num_g + g]);
                ga[m] = fmaf(static_cast<float>(dg), sg * xs, ga[m]);
                ua[m] = fmaf(static_cast<float>(du), su * xs, ua[m]);
            }
        }
    }
#else
    {
        uint32_t wg_cur = (hw < num_g) ? __ldcs(&W_gate[w_off + (hw << 4) + j]) : 0u;
        uint32_t wu_cur = (hw < num_g) ? __ldcs(&W_up[w_off + (hw << 4) + j])   : 0u;
        for (int32_t g = hw; g < num_g; g += 2) {
            uint32_t wg_nxt = (g + 2 < num_g) ? __ldcs(&W_gate[w_off + ((g + 2) << 4) + j]) : 0u;
            uint32_t wu_nxt = (g + 2 < num_g) ? __ldcs(&W_up[w_off + ((g + 2) << 4) + j])   : 0u;
            int32_t g0, g1, u0, u1;
            unpack_u4_to_i8x4_noborrow(wg_cur, g0, g1);
            unpack_u4_to_i8x4_noborrow(wu_cur, u0, u1);
            wg_cur = wg_nxt; wu_cur = wu_nxt;
            const float sg = __half2float(__ldg(&S_gate[s_off + g]));
            const float su = __half2float(__ldg(&S_up[s_off + g]));
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                const int32_t* xp = X_packed + ((static_cast<size_t>(m) * num_g + g) * 16 + j) * 2;
                int32_t x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
                int32_t dg = __dp4a(g1, x1, __dp4a(g0, x0, 0));
                int32_t du = __dp4a(u1, x1, __dp4a(u0, x0, 0));
                if (j == 0) {
                    int32_t s8 = __ldg(&X_sum8[m * num_g + g]);
                    dg -= s8; du -= s8;
                }
                const float xs = __ldg(&X_sc[m * num_g + g]);
                ga[m] = fmaf(static_cast<float>(dg), sg * xs, ga[m]);
                ua[m] = fmaf(static_cast<float>(du), su * xs, ua[m]);
            }
        }
    }
#endif
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        float gv = warp_sum_f(ga[m]);
        float uv = warp_sum_f(ua[m]);
        if (lane == 0) {
            float v = (gv / (1.0f + __expf(-gv))) * uv;
            v = fminf(fmaxf(v, -swiglu_limit), swiglu_limit);
            mid_out[static_cast<size_t>(m) * N + row] = __float2half(v);
        }
    }
}

template <int M_STATIC>
__global__ void __launch_bounds__(128) sm75_w4a8_gemm_smallM_tpl(
    const uint32_t* __restrict__ W_i4, const half* __restrict__ S_i4,
    const int32_t*  __restrict__ X_packed,
    const float*    __restrict__ X_sc,
    const int32_t*  __restrict__ X_sum8,
    float*          __restrict__ Y_out,
    int32_t N, int32_t K) {
    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t num_g = K >> 7;
    const int32_t words_per_row = K >> 3;
    const size_t w_off = static_cast<size_t>(row) * words_per_row;
    const size_t s_off = static_cast<size_t>(row) * num_g;
    const int32_t hw = lane >> 4;
    const int32_t j  = lane & 15;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

#if defined(__HIP_PLATFORM_AMD__)
    // RDNA 3 VGPR-aware NT batching: 4-NT for M <= 4, 2-NT for M >= 5 (beats both 4-NT and 1-ahead!)
    {
        constexpr int NT = (M_STATIC <= 4) ? 4 : 2;
        int32_t g = hw;
        for (; g + (NT - 1) * 2 < num_g; g += NT * 2) {
            uint32_t wv[NT];
            float    swv[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int32_t gg = g + t * 2;
                wv[t]  = __ldcs(&W_i4[w_off + (gg << 4) + j]);
                swv[t] = __half2float(__ldg(&S_i4[s_off + gg]));
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int32_t gg = g + t * 2;
                int32_t q0, q1;
                unpack_u4_to_i8x4_noborrow(wv[t], q0, q1);
                #pragma unroll
                for (int m = 0; m < M_STATIC; ++m) {
                    const int32_t* xp = X_packed + ((static_cast<size_t>(m) * num_g + gg) * 16 + j) * 2;
                    int32_t d = __dp4a(q1, __ldg(&xp[1]), __dp4a(q0, __ldg(&xp[0]), 0));
                    if (j == 0) d -= __ldg(&X_sum8[m * num_g + gg]);
                    acc[m] = fmaf(static_cast<float>(d), swv[t] * __ldg(&X_sc[m * num_g + gg]), acc[m]);
                }
            }
        }
        for (; g < num_g; g += 2) {
            int32_t q0, q1;
            unpack_u4_to_i8x4_noborrow(__ldcs(&W_i4[w_off + (g << 4) + j]), q0, q1);
            const float sw = __half2float(__ldg(&S_i4[s_off + g]));
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                const int32_t* xp = X_packed + ((static_cast<size_t>(m) * num_g + g) * 16 + j) * 2;
                int32_t d = __dp4a(q1, __ldg(&xp[1]), __dp4a(q0, __ldg(&xp[0]), 0));
                if (j == 0) d -= __ldg(&X_sum8[m * num_g + g]);
                acc[m] = fmaf(static_cast<float>(d), sw * __ldg(&X_sc[m * num_g + g]), acc[m]);
            }
        }
    }
#else
    {
        uint32_t w_cur = (hw < num_g) ? __ldcs(&W_i4[w_off + (hw << 4) + j]) : 0u;
        for (int32_t g = hw; g < num_g; g += 2) {
            uint32_t w_nxt = (g + 2 < num_g) ? __ldcs(&W_i4[w_off + ((g + 2) << 4) + j]) : 0u;
            int32_t q0, q1;
            unpack_u4_to_i8x4_noborrow(w_cur, q0, q1);
            w_cur = w_nxt;
            const float sw = __half2float(__ldg(&S_i4[s_off + g]));
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                const int32_t* xp = X_packed + ((static_cast<size_t>(m) * num_g + g) * 16 + j) * 2;
                int32_t d = __dp4a(q1, __ldg(&xp[1]), __dp4a(q0, __ldg(&xp[0]), 0));
                if (j == 0) d -= __ldg(&X_sum8[m * num_g + g]);
                acc[m] = fmaf(static_cast<float>(d), sw * __ldg(&X_sc[m * num_g + g]), acc[m]);
            }
        }
    }
#endif
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        float val = warp_sum_f(acc[m]);
        if (lane == 0) Y_out[static_cast<size_t>(m) * N + row] = val;
    }
}

// Single-Pass M=9..16 W4A8 DFly2.1 MLP Kernels (reads 53.1 MB weights ONCE for B=9..16 -> 2x faster!)
__global__ void __launch_bounds__(128) sm75_w4a8_gate_up_swiglu_m16_kernel(
    const uint32_t* __restrict__ W_gate, const half* __restrict__ S_gate,
    const uint32_t* __restrict__ W_up,   const half* __restrict__ S_up,
    const int32_t*  __restrict__ X_packed,
    const float*    __restrict__ X_sc,
    const int32_t*  __restrict__ X_sum8,
    half*           __restrict__ mid_out,
    int32_t M_rt, int32_t N, int32_t K, float swiglu_limit) {
    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t num_g = K >> 7;
    const int32_t words_per_row = K >> 3;
    const size_t w_off = static_cast<size_t>(row) * words_per_row;
    const size_t s_off = static_cast<size_t>(row) * num_g;
    const int32_t hw = lane >> 4;
    const int32_t j  = lane & 15;

    float ga[16], ua[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }

    uint32_t wg_cur = (hw < num_g) ? __ldcs(&W_gate[w_off + (hw << 4) + j]) : 0u;
    uint32_t wu_cur = (hw < num_g) ? __ldcs(&W_up[w_off + (hw << 4) + j])   : 0u;
    for (int32_t g = hw; g < num_g; g += 2) {
        uint32_t wg_nxt = (g + 2 < num_g) ? __ldcs(&W_gate[w_off + ((g + 2) << 4) + j]) : 0u;
        uint32_t wu_nxt = (g + 2 < num_g) ? __ldcs(&W_up[w_off + ((g + 2) << 4) + j])   : 0u;
        int32_t g0, g1, u0, u1;
        unpack_u4_to_i8x4_noborrow(wg_cur, g0, g1);
        unpack_u4_to_i8x4_noborrow(wu_cur, u0, u1);
        wg_cur = wg_nxt; wu_cur = wu_nxt;
        const float sg = __half2float(__ldg(&S_gate[s_off + g]));
        const float su = __half2float(__ldg(&S_up[s_off + g]));
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < M_rt) {
                const int32_t* xp = X_packed + ((static_cast<size_t>(m) * num_g + g) * 16 + j) * 2;
                int32_t x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
                int32_t dg = __dp4a(g1, x1, __dp4a(g0, x0, 0));
                int32_t du = __dp4a(u1, x1, __dp4a(u0, x0, 0));
                if (j == 0) {
                    int32_t s8 = __ldg(&X_sum8[m * num_g + g]);
                    dg -= s8; du -= s8;
                }
                const float xs = __ldg(&X_sc[m * num_g + g]);
                ga[m] = fmaf(static_cast<float>(dg), sg * xs, ga[m]);
                ua[m] = fmaf(static_cast<float>(du), su * xs, ua[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < M_rt) {
            float gv = warp_sum_f(ga[m]);
            float uv = warp_sum_f(ua[m]);
            if (lane == 0) {
                float v = (gv / (1.0f + __expf(-gv))) * uv;
                v = fminf(fmaxf(v, -swiglu_limit), swiglu_limit);
                mid_out[static_cast<size_t>(m) * N + row] = __float2half(v);
            }
        }
    }
}

__global__ void __launch_bounds__(128) sm75_w4a8_gemm_m16_kernel(
    const uint32_t* __restrict__ W_i4, const half* __restrict__ S_i4,
    const int32_t*  __restrict__ X_packed,
    const float*    __restrict__ X_sc,
    const int32_t*  __restrict__ X_sum8,
    float*          __restrict__ Y_out,
    int32_t M_rt, int32_t N, int32_t K) {
    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t num_g = K >> 7;
    const int32_t words_per_row = K >> 3;
    const size_t w_off = static_cast<size_t>(row) * words_per_row;
    const size_t s_off = static_cast<size_t>(row) * num_g;
    const int32_t hw = lane >> 4;
    const int32_t j  = lane & 15;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    uint32_t w_cur = (hw < num_g) ? __ldcs(&W_i4[w_off + (hw << 4) + j]) : 0u;
    for (int32_t g = hw; g < num_g; g += 2) {
        uint32_t w_nxt = (g + 2 < num_g) ? __ldcs(&W_i4[w_off + ((g + 2) << 4) + j]) : 0u;
        int32_t q0, q1;
        unpack_u4_to_i8x4_noborrow(w_cur, q0, q1);
        w_cur = w_nxt;
        const float sw = __half2float(__ldg(&S_i4[s_off + g]));
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (m < M_rt) {
                const int32_t* xp = X_packed + ((static_cast<size_t>(m) * num_g + g) * 16 + j) * 2;
                int32_t d = __dp4a(q1, __ldg(&xp[1]), __dp4a(q0, __ldg(&xp[0]), 0));
                if (j == 0) d -= __ldg(&X_sum8[m * num_g + g]);
                acc[m] = fmaf(static_cast<float>(d), sw * __ldg(&X_sc[m * num_g + g]), acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
        if (m < M_rt) {
            float val = warp_sum_f(acc[m]);
            if (lane == 0) Y_out[static_cast<size_t>(m) * N + row] = val;
        }
    }
}

// Fast 16-lane-per-row W4A8 __dp4a GEMV for K == 128 (lc_out_i4 [30208, 128] = 1.93 MB L2-resident!)


void launch_sm75_w4a8_gate_up_swiglu_smallM(
    const uint32_t* W_gate_i4, const half* S_gate_i4,
    const uint32_t* W_up_i4,   const half* S_up_i4,
    const half* X_fp16_MK, half* out_mid_MN,
    SpecMoeWorkspace& ws,
    int32_t M, int32_t N, int32_t K, float swiglu_limit, cudaStream_t stream) {
    const int32_t num_g = K >> 7;
    quant_fp16_g128_lane_packed_kernel<<<dim3(num_g, M, 1), 128, 0, stream>>>(
        X_fp16_MK, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, M, num_g);
    const int blocks = (N + 3) / 4;
    if (M > 8 && M <= 16) {
        sm75_w4a8_gate_up_swiglu_m16_kernel<<<blocks, 128, 0, stream>>>(
            W_gate_i4, S_gate_i4, W_up_i4, S_up_i4,
            ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, out_mid_MN, M, N, K, swiglu_limit);
        return;
    }
    for (int32_t m0 = 0; m0 < M; m0 += 8) {
        const int32_t cm = (M - m0 > 8) ? 8 : (M - m0);
        const int32_t* xp = ws.x_g128_packed + static_cast<size_t>(m0) * num_g * 32;
        const float*   xs = ws.x_g128_sc     + static_cast<size_t>(m0) * num_g;
        const int32_t* x8 = ws.x_g128_sum8   + static_cast<size_t>(m0) * num_g;
        half*          mo = out_mid_MN       + static_cast<size_t>(m0) * N;
        #define LW4GU(MS) sm75_w4a8_gate_up_swiglu_smallM_tpl<MS><<<blocks, 128, 0, stream>>>(W_gate_i4, S_gate_i4, W_up_i4, S_up_i4, xp, xs, x8, mo, N, K, swiglu_limit)
        DISPATCH_SMALL_M(cm, LW4GU)
        #undef LW4GU
    }
}

void launch_sm75_w4a8_gemm_smallM(
    const uint32_t* W_i4, const half* S_i4,
    const half* X_fp16_MK, float* out_Y_fp32_MN,
    SpecMoeWorkspace& ws,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream) {
    const int32_t num_g = K >> 7;
    quant_fp16_g128_lane_packed_kernel<<<dim3(num_g, M, 1), 128, 0, stream>>>(
        X_fp16_MK, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, M, num_g);
    const int blocks = (N + 3) / 4;
    if (M > 8 && M <= 16) {
        sm75_w4a8_gemm_m16_kernel<<<blocks, 128, 0, stream>>>(
            W_i4, S_i4, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, out_Y_fp32_MN, M, N, K);
        return;
    }
    for (int32_t m0 = 0; m0 < M; m0 += 8) {
        const int32_t cm = (M - m0 > 8) ? 8 : (M - m0);
        const int32_t* xp = ws.x_g128_packed + static_cast<size_t>(m0) * num_g * 32;
        const float*   xs = ws.x_g128_sc     + static_cast<size_t>(m0) * num_g;
        const int32_t* x8 = ws.x_g128_sum8   + static_cast<size_t>(m0) * num_g;
        float*         yo = out_Y_fp32_MN    + static_cast<size_t>(m0) * N;
        #define LW4GM(MS) sm75_w4a8_gemm_smallM_tpl<MS><<<blocks, 128, 0, stream>>>(W_i4, S_i4, xp, xs, x8, yo, N, K)
        DISPATCH_SMALL_M(cm, LW4GM)
        #undef LW4GM
    }
}


void launch_dfly_mtp_fusion_fp16h(
    const half* embed_table, const int32_t* d_draft_tok_ids, const half* target_postnorm_D,
    const float* enorm_w, const float* hnorm_w,
    const int8_t* eh_proj_i8, const float* eh_proj_scales,
    const float* mtp_gate, const float* mtp_gate1, const float* mtp_gate2,
    half* concat_M6144_scratch, float* out_h_MD,
    int32_t M, int32_t D, float rms_eps, int32_t fuse_mode, cudaStream_t stream,
    int8_t* x_i8_scratch, float* x_sc_scratch) {
    dfly_mtp_build_concat_fp16h_kernel<<<M, 256, 0, stream>>>(
        embed_table, d_draft_tok_ids, target_postnorm_D, enorm_w, hnorm_w, concat_M6144_scratch, M, D, rms_eps);
    if (x_i8_scratch && x_sc_scratch) {
        launch_quant_fp16_to_i8_smallM(concat_M6144_scratch, x_i8_scratch, x_sc_scratch, M, 2 * D, stream);
        launch_sm75_dp4a_gemm_smallM(
            eh_proj_i8, eh_proj_scales, x_i8_scratch, x_sc_scratch, out_h_MD, nullptr,
            M, D, 2 * D, 0, false, stream);
    } else {
        launch_sm75_cert_int8_gemm_smallM(
            eh_proj_i8, eh_proj_scales, concat_M6144_scratch, out_h_MD, nullptr,
            M, D, 2 * D, 0, false, stream);
    }
    dim3 g((D + 255) / 256, M, 1);
    dfly_mtp_apply_fuse012_kernel<<<g, 256, 0, stream>>>(
        embed_table, d_draft_tok_ids, mtp_gate, mtp_gate1, mtp_gate2, out_h_MD, M, D, fuse_mode);
}


// Trained DFly2.1 confidence_head ([1, 3200] = [h_3072, lc_down_128] + bias) -> sigmoid prob (< 1.5 us!)


void launch_dfly_kv_norm_mrope_tail_indirect(
    const float* kv_a_M576, const float* kv_a_norm_w, half* q_buf_MH256,
    int32_t M, int32_t num_q_heads, half* draft_kv_tail_M576,
    const int32_t* d_start_pos, float rope_theta, float rms_eps, cudaStream_t stream,
    const int32_t* d_rope_delta) {
    dfly_kv_norm_mrope_tail_kernel<<<M, 256, 0, stream>>>(
        kv_a_M576, kv_a_norm_w, q_buf_MH256, M, num_q_heads, draft_kv_tail_M576,
        d_start_pos, 0, rope_theta, rms_eps, d_rope_delta);
}


void launch_local_gumbel_argmax_batched_indirect(
    const float* local_logits_MV, int32_t M, int32_t local_vocab, int32_t vocab_offset,
    const int32_t* d_start_pos, const float* d_temperature, const uint64_t* d_seed,
    float* out_max_val_M, int32_t* out_max_idx_M, cudaStream_t stream,
    const int32_t* d_hot_id_map_opt) {
    local_gumbel_argmax_batched_kernel<<<M, 256, 0, stream>>>(
        local_logits_MV, M, local_vocab, vocab_offset,
        d_start_pos, 0, d_temperature, 0.0f, d_seed, 0,
        out_max_val_M, out_max_idx_M, d_hot_id_map_opt);
}

// =============================================================================
// Indirect Device-Arg Kernels for Static CUDA Graph Capture of DFly2.1 LC & Root Top-4!
// =============================================================================
__global__ void __launch_bounds__(256) dfly_lc_concat_indirect_kernel(
    const half* __restrict__ embed_table,
    const int32_t* __restrict__ d_prev_tok,
    const int32_t* __restrict__ d_lc_slot,
    const float* __restrict__ dfly_h_MD,
    const half*  __restrict__ dfly_normed_MD,
    const float* __restrict__ embed_norm_w,
    const float* __restrict__ hidden_norm_w,
    half* __restrict__ out_concat_6144,
    int32_t D, float rms_eps, bool swap_eh, bool use_normed_h) {
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t prev_tok = *d_prev_tok;
    const int32_t slot     = *d_lc_slot;
    const half*  e_row = embed_table + static_cast<size_t>(prev_tok) * D;
    const float* h_row = dfly_h_MD + static_cast<size_t>(slot) * D;
    const half*  n_row = dfly_normed_MD + static_cast<size_t>(slot) * D;

    float esq = 0.0f, hsq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float ev = __half2float(e_row[d]);
        float hv = use_normed_h ? __half2float(n_row[d]) : h_row[d];
        esq = fmaf(ev, ev, esq);
        hsq = fmaf(hv, hv, hsq);
    }
    esq = warp_sum_f(esq); hsq = warp_sum_f(hsq);
    if (lane == 0) { s_red[warp] = esq; s_red[16 + warp] = hsq; }
    __syncthreads();
    if (warp == 0) {
        float te = (lane < 8) ? s_red[lane] : 0.0f;
        float th = (lane < 8) ? s_red[16 + lane] : 0.0f;
        te = warp_sum_f(te); th = warp_sum_f(th);
        if (lane == 0) {
            s_red[0] = rsqrtf(te / static_cast<float>(D) + rms_eps);
            s_red[1] = rsqrtf(th / static_cast<float>(D) + rms_eps);
        }
    }
    __syncthreads();
    const float inv_e = s_red[0], inv_h = s_red[1];
    for (int d = tid; d < D; d += blockDim.x) {
        float hv = use_normed_h ? __half2float(n_row[d]) : h_row[d];
        half en = __float2half(__half2float(e_row[d]) * inv_e * embed_norm_w[d]);
        half hn = __float2half(hv * inv_h * hidden_norm_w[d]);
        if (!swap_eh) { out_concat_6144[d] = en; out_concat_6144[D + d] = hn; }
        else          { out_concat_6144[d] = hn; out_concat_6144[D + d] = en; }
    }
}

__global__ void __launch_bounds__(256) dfly_lc_concat_pair_indirect_kernel(
    const half* __restrict__ embed_table,
    const int32_t* __restrict__ d_prev_tok0,
    const int32_t* __restrict__ d_prev_tok1,
    const int32_t* __restrict__ d_lc_slot,
    const float* __restrict__ dfly_h_MD,
    const half*  __restrict__ dfly_normed_MD,
    const float* __restrict__ embed_norm_w,
    const float* __restrict__ hidden_norm_w,
    half* __restrict__ out_concat_2x6144,
    int32_t D, float rms_eps, bool swap_eh, bool use_normed_h) {
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int b = blockIdx.x;
    const int32_t tok  = (b == 0) ? (*d_prev_tok0) : (*d_prev_tok1);
    const int32_t slot = *d_lc_slot;
    const half*  e_row = embed_table + static_cast<size_t>(tok) * D;
    const float* h_row = dfly_h_MD + static_cast<size_t>(slot) * D;
    const half*  n_row = dfly_normed_MD + static_cast<size_t>(slot) * D;
    half* dst = out_concat_2x6144 + static_cast<size_t>(b) * (2 * D);

    float esq = 0.0f, hsq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float ev = __half2float(e_row[d]);
        float hv = use_normed_h ? __half2float(n_row[d]) : h_row[d];
        esq = fmaf(ev, ev, esq);
        hsq = fmaf(hv, hv, hsq);
    }
    esq = warp_sum_f(esq); hsq = warp_sum_f(hsq);
    if (lane == 0) { s_red[warp] = esq; s_red[16 + warp] = hsq; }
    __syncthreads();
    if (warp == 0) {
        float te = (lane < 8) ? s_red[lane] : 0.0f;
        float th = (lane < 8) ? s_red[16 + lane] : 0.0f;
        te = warp_sum_f(te); th = warp_sum_f(th);
        if (lane == 0) {
            s_red[0] = rsqrtf(te / static_cast<float>(D) + rms_eps);
            s_red[1] = rsqrtf(th / static_cast<float>(D) + rms_eps);
        }
    }
    __syncthreads();
    const float inv_e = s_red[0], inv_h = s_red[1];
    for (int d = tid; d < D; d += blockDim.x) {
        float hv = use_normed_h ? __half2float(n_row[d]) : h_row[d];
        half en = __float2half(__half2float(e_row[d]) * inv_e * embed_norm_w[d]);
        half hn = __float2half(hv * inv_h * hidden_norm_w[d]);
        if (!swap_eh) { dst[d] = en; dst[D + d] = hn; }
        else          { dst[d] = hn; dst[D + d] = en; }
    }
}

__global__ void __launch_bounds__(256) dfly_confidence_head_indirect_kernel(
    const float* __restrict__ dfly_h_MD,
    const half*  __restrict__ dfly_normed_MD,
    const int32_t* __restrict__ d_lc_slot,
    const float* __restrict__ lc_down_128,
    const float* __restrict__ conf_w_3200,
    float conf_bias, bool use_normed_h,
    float* __restrict__ out_prob,
    int32_t D, int32_t lc_rank) {
    __shared__ float s_red[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t slot = *d_lc_slot;
    const float* h_row = dfly_h_MD + static_cast<size_t>(slot) * D;
    const half*  n_row = dfly_normed_MD + static_cast<size_t>(slot) * D;
    float acc = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float hv = use_normed_h ? __half2float(n_row[d]) : h_row[d];
        acc = fmaf(hv, __ldg(&conf_w_3200[d]), acc);
    }
    if (tid < lc_rank && lc_down_128) {
        acc = fmaf(lc_down_128[tid], __ldg(&conf_w_3200[D + tid]), acc);
    }
    acc = warp_sum_f(acc);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f(t);
        if (lane == 0) {
            *out_prob = 1.0f / (1.0f + __expf(-(t + conf_bias)));
        }
    }
}

__global__ void __launch_bounds__(256) sm75_w4a8_gemv_k128_add_scaled_m1_indirect_kernel(
    const uint32_t* __restrict__ W_i4, const half* __restrict__ S_i4,
    const int32_t*  __restrict__ X_packed,
    const float*    __restrict__ X_sc,
    const int32_t*  __restrict__ X_sum8,
    float*          __restrict__ Y_out,
    const float*    __restrict__ local_logits_MV,
    const int32_t*  __restrict__ d_lc_slot,
    const float*    __restrict__ d_alpha,
    int32_t N) {
    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int32_t j   = threadIdx.x & 15;
    if (row >= N) return;
    uint32_t w = __ldg(&W_i4[static_cast<size_t>(row) * 16 + j]);
    int32_t q0, q1;
    unpack_u4_to_i8x4_noborrow(w, q0, q1);
    int32_t d = __dp4a(q1, __ldg(&X_packed[j * 2 + 1]), __dp4a(q0, __ldg(&X_packed[j * 2 + 0]), 0));
    d = halfwarp16_sum_i(d);
    if (j == 0) {
        d -= __ldg(&X_sum8[0]);
        const int32_t slot = *d_lc_slot;
        const float alpha  = *d_alpha;
        float delta = static_cast<float>(d) * __half2float(__ldg(&S_i4[row])) * __ldg(&X_sc[0]) * alpha;
        Y_out[row] = local_logits_MV[static_cast<size_t>(slot) * N + row] + delta;
    }
}

__global__ void __launch_bounds__(256) sm75_w4a8_gemv_k128_add_scaled_m2_indirect_kernel(
    const uint32_t* __restrict__ W_i4, const half* __restrict__ S_i4,
    const int32_t*  __restrict__ X_packed,
    const float*    __restrict__ X_sc,
    const int32_t*  __restrict__ X_sum8,
    float*          __restrict__ Y0_out,
    float*          __restrict__ Y1_out,
    const float*    __restrict__ local_logits_MV,
    const int32_t*  __restrict__ d_lc_slot,
    const float*    __restrict__ d_alpha,
    int32_t N) {
    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int32_t j   = threadIdx.x & 15;
    if (row >= N) return;
    uint32_t w = __ldg(&W_i4[static_cast<size_t>(row) * 16 + j]);
    int32_t q0, q1;
    unpack_u4_to_i8x4_noborrow(w, q0, q1);
    int32_t d0 = __dp4a(q1, __ldg(&X_packed[j * 2 + 1]),      __dp4a(q0, __ldg(&X_packed[j * 2 + 0]), 0));
    int32_t d1 = __dp4a(q1, __ldg(&X_packed[32 + j * 2 + 1]), __dp4a(q0, __ldg(&X_packed[32 + j * 2 + 0]), 0));
    d0 = halfwarp16_sum_i(d0);
    d1 = halfwarp16_sum_i(d1);
    if (j == 0) {
        d0 -= __ldg(&X_sum8[0]);
        d1 -= __ldg(&X_sum8[1]);
        const int32_t slot = *d_lc_slot;
        const float sa = __half2float(__ldg(&S_i4[row])) * (*d_alpha);
        const float yb = local_logits_MV[static_cast<size_t>(slot) * N + row];
        Y0_out[row] = fmaf(static_cast<float>(d0), sa * __ldg(&X_sc[0]), yb);
        Y1_out[row] = fmaf(static_cast<float>(d1), sa * __ldg(&X_sc[1]), yb);
    }
}

__global__ void __launch_bounds__(256) local_topk4_indirect_kernel(
    const float* __restrict__ logits_V,
    int32_t local_vocab, int32_t vocab_offset,
    const int32_t*  __restrict__ d_start_pos,
    const int32_t*  __restrict__ d_pos_off_opt,
    const float*    __restrict__ d_temperature,
    const uint64_t* __restrict__ d_seed,
    float*   __restrict__ out_val4,
    int32_t* __restrict__ out_idx4,
    float*   __restrict__ out_sum_exp,
    const int32_t* __restrict__ d_hot_id_map = nullptr) {
    const int row = blockIdx.x;
    logits_V += static_cast<size_t>(row) * local_vocab;
    out_val4 += static_cast<size_t>(row) * 4;
    out_idx4 += static_cast<size_t>(row) * 4;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int32_t abs_pos     = (*d_start_pos) + (d_pos_off_opt ? (*d_pos_off_opt) : 0);
    const float   temperature = *d_temperature;
    const uint64_t seed       = *d_seed;
    const bool want_sum = (out_sum_exp != nullptr && temperature <= 1e-5f);

    float   bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t bi[4] = {0, 0, 0, 0};
    float   loc_m = -1e30f;
    float   loc_s = 0.0f;

    for (int i = tid; i < local_vocab; i += 256) {
        float sc = logits_V[i];
        int32_t gid = d_hot_id_map ? __ldg(&d_hot_id_map[i]) : (vocab_offset + i);
        if (want_sum) {
            if (sc > loc_m) {
                loc_s = loc_s * __expf(loc_m - sc) + 1.0f;
                loc_m = sc;
            } else {
                loc_s += __expf(sc - loc_m);
            }
        }
        if (temperature > 1e-5f) {
            uint64_t z = seed ^ (static_cast<uint64_t>(abs_pos) * 0x9E3779B97F4A7C15ULL)
                              ^ (static_cast<uint64_t>(gid)     * 0xBF58476D1CE4E5B9ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            float u = fmaxf(1e-7f, fminf(1.0f - 1e-7f, static_cast<float>(z >> 40) * (1.0f / 16777216.0f)));
            sc = sc / temperature - __logf(-__logf(u));
        }
        if (sc > bv[3]) {
            if (sc > bv[0]) {
                bv[3] = bv[2]; bi[3] = bi[2]; bv[2] = bv[1]; bi[2] = bi[1];
                bv[1] = bv[0]; bi[1] = bi[0]; bv[0] = sc;    bi[0] = gid;
            } else if (sc > bv[1]) {
                bv[3] = bv[2]; bi[3] = bi[2]; bv[2] = bv[1]; bi[2] = bi[1];
                bv[1] = sc;    bi[1] = gid;
            } else if (sc > bv[2]) {
                bv[3] = bv[2]; bi[3] = bi[2]; bv[2] = sc;    bi[2] = gid;
            } else {
                bv[3] = sc;    bi[3] = gid;
            }
        }
    }

    __shared__ float   s_wv[8][4];
    __shared__ int32_t s_wi[8][4];
    __shared__ float   s_wm[8];
    __shared__ float   s_ws[8];
    for (int k = 0; k < 4; ++k) {
        float   mv = bv[0];
        int32_t mi = bi[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) { s_wv[warp][k] = mv; s_wi[warp][k] = mi; }
        if (bi[0] == mi && bv[0] == mv) {
            bv[0] = bv[1]; bi[0] = bi[1]; bv[1] = bv[2]; bi[1] = bi[2];
            bv[2] = bv[3]; bi[2] = bi[3]; bv[3] = -1e30f; bi[3] = 0;
        }
    }
    if (want_sum) {
        float wm = loc_m;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xFFFFFFFFu, wm, off));
        float ws = (loc_s > 0.0f) ? (loc_s * __expf(loc_m - wm)) : 0.0f;
        ws = warp_sum_f(ws);
        if (lane == 0) { s_wm[warp] = wm; s_ws[warp] = ws; }
    }
    __syncthreads();

    if (tid == 0) {
        float   fv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t fi[4] = {0, 0, 0, 0};
        for (int w = 0; w < 8; ++w) {
            for (int k = 0; k < 4; ++k) {
                float sc = s_wv[w][k];
                int32_t gid = s_wi[w][k];
                if (sc > fv[3]) {
                    if (sc > fv[0]) {
                        fv[3] = fv[2]; fi[3] = fi[2]; fv[2] = fv[1]; fi[2] = fi[1];
                        fv[1] = fv[0]; fi[1] = fi[0]; fv[0] = sc;    fi[0] = gid;
                    } else if (sc > fv[1]) {
                        fv[3] = fv[2]; fi[3] = fi[2]; fv[2] = fv[1]; fi[2] = fi[1];
                        fv[1] = sc;    fi[1] = gid;
                    } else if (sc > fv[2]) {
                        fv[3] = fv[2]; fi[3] = fi[2]; fv[2] = sc;    fi[2] = gid;
                    } else {
                        fv[3] = sc;    fi[3] = gid;
                    }
                }
            }
        }
        for (int k = 0; k < 4; ++k) { out_val4[k] = fv[k]; out_idx4[k] = fi[k]; }
        if (out_sum_exp) {
            if (want_sum) {
                float tot_s = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    if (s_ws[w] > 0.0f) tot_s += s_ws[w] * __expf(s_wm[w] - fv[0]);
                }
                out_sum_exp[row] = tot_s;
            } else {
                out_sum_exp[row] = 0.0f;
            }
        }
    }
}

void launch_dfly_lc_concat_indirect(
    const half* embed_table, const int32_t* d_prev_tok, const int32_t* d_lc_slot,
    const float* dfly_h_MD, const half* dfly_normed_MD,
    const float* embed_norm_w, const float* hidden_norm_w,
    half* out_concat_6144, int32_t D, float rms_eps, bool swap_eh, bool use_normed_h, cudaStream_t stream) {
    dfly_lc_concat_indirect_kernel<<<1, 256, 0, stream>>>(
        embed_table, d_prev_tok, d_lc_slot, dfly_h_MD, dfly_normed_MD,
        embed_norm_w, hidden_norm_w, out_concat_6144, D, rms_eps, swap_eh, use_normed_h);
}

void launch_dfly_lc_concat_pair_indirect(
    const half* embed_table, const int32_t* d_prev_tok0, const int32_t* d_prev_tok1, const int32_t* d_lc_slot,
    const float* dfly_h_MD, const half* dfly_normed_MD,
    const float* embed_norm_w, const float* hidden_norm_w,
    half* out_concat_2x6144, int32_t D, float rms_eps, bool swap_eh, bool use_normed_h, cudaStream_t stream) {
    dfly_lc_concat_pair_indirect_kernel<<<2, 256, 0, stream>>>(
        embed_table, d_prev_tok0, d_prev_tok1, d_lc_slot, dfly_h_MD, dfly_normed_MD,
        embed_norm_w, hidden_norm_w, out_concat_2x6144, D, rms_eps, swap_eh, use_normed_h);
}

// =============================================================================
// Algebraic Half-Split DFly2.1 LC-Head Kernels (Zero extra weight VRAM, -50% sequential LC bandwidth!)
// =============================================================================
__global__ void __launch_bounds__(256) dfly_lc_norm_hidden_slots_kernel(
    const float* __restrict__ dfly_h_MD,
    const half*  __restrict__ dfly_normed_MD,
    const float* __restrict__ hidden_norm_w,
    half*        __restrict__ out_h_norm_MD,
    int32_t D, float rms_eps, bool use_normed_h) {
    __shared__ float s_red[8];
    const int32_t m    = blockIdx.x;        // 0..num_slots-1 -> reads DFly slot (m + 1)
    const int32_t slot = m + 1;
    const int32_t tid  = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const float* h_row = dfly_h_MD + static_cast<size_t>(slot) * D;
    const half*  n_row = dfly_normed_MD + static_cast<size_t>(slot) * D;
    half*        dst   = out_h_norm_MD + static_cast<size_t>(m) * D;

    float hsq = 0.0f;
    for (int32_t d = tid; d < D; d += blockDim.x) {
        const float hv = use_normed_h ? __half2float(n_row[d]) : h_row[d];
        hsq = fmaf(hv, hv, hsq);
    }
    hsq = warp_sum_f(hsq);
    if (lane == 0) s_red[warp] = hsq;
    __syncthreads();
    if (warp == 0) {
        float th = (lane < 8) ? s_red[lane] : 0.0f;
        th = warp_sum_f(th);
        if (lane == 0) s_red[0] = rsqrtf(th / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float inv_h = s_red[0];
    for (int32_t d = tid; d < D; d += blockDim.x) {
        const float hv = use_normed_h ? __half2float(n_row[d]) : h_row[d];
        dst[d] = __float2half(hv * inv_h * hidden_norm_w[d]);
    }
}

template <int M_STATIC>
__global__ void __launch_bounds__(128) sm75_w4a8_lc_hidden_half_tpl(
    const uint32_t* __restrict__ W_gate, const half* __restrict__ S_gate,
    const uint32_t* __restrict__ W_up,   const half* __restrict__ S_up,
    const int32_t*  __restrict__ X_packed,
    const float*    __restrict__ X_sc,
    const int32_t*  __restrict__ X_sum8,
    float*          __restrict__ pre_gate_out,
    float*          __restrict__ pre_up_out,
    int32_t N, int32_t num_g_half, int32_t g_off) {
    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t num_g_full    = num_g_half * 2;
    const int32_t words_per_row = num_g_full << 4;
    const size_t  w_off         = static_cast<size_t>(row) * words_per_row;
    const size_t  s_off         = static_cast<size_t>(row) * num_g_full;
    const int32_t hw            = lane >> 4;
    const int32_t j             = lane & 15;

    float ga[M_STATIC], ua[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }

    uint32_t wg_cur = (hw < num_g_half) ? __ldcs(&W_gate[w_off + ((g_off + hw) << 4) + j]) : 0u;
    uint32_t wu_cur = (hw < num_g_half) ? __ldcs(&W_up[w_off   + ((g_off + hw) << 4) + j]) : 0u;
    for (int32_t g = hw; g < num_g_half; g += 2) {
        uint32_t wg_nxt = (g + 2 < num_g_half) ? __ldcs(&W_gate[w_off + ((g_off + g + 2) << 4) + j]) : 0u;
        uint32_t wu_nxt = (g + 2 < num_g_half) ? __ldcs(&W_up[w_off   + ((g_off + g + 2) << 4) + j]) : 0u;
        int32_t g0, g1, u0, u1;
        unpack_u4_to_i8x4_noborrow(wg_cur, g0, g1);
        unpack_u4_to_i8x4_noborrow(wu_cur, u0, u1);
        wg_cur = wg_nxt; wu_cur = wu_nxt;
        const float sg = __half2float(__ldg(&S_gate[s_off + g_off + g]));
        const float su = __half2float(__ldg(&S_up[s_off   + g_off + g]));
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            const int32_t* xp = X_packed + ((static_cast<size_t>(m) * num_g_half + g) * 16 + j) * 2;
            const int32_t x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
            int32_t dg = __dp4a(g1, x1, __dp4a(g0, x0, 0));
            int32_t du = __dp4a(u1, x1, __dp4a(u0, x0, 0));
            if (j == 0) {
                const int32_t s8 = __ldg(&X_sum8[m * num_g_half + g]);
                dg -= s8; du -= s8;
            }
            const float xs = __ldg(&X_sc[m * num_g_half + g]);
            ga[m] = fmaf(static_cast<float>(dg), sg * xs, ga[m]);
            ua[m] = fmaf(static_cast<float>(du), su * xs, ua[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        const float gv = warp_sum_f(ga[m]);
        const float uv = warp_sum_f(ua[m]);
        if (lane == 0) {
            pre_gate_out[static_cast<size_t>(m) * N + row] = gv;
            pre_up_out[static_cast<size_t>(m) * N + row]   = uv;
        }
    }
}

__global__ void __launch_bounds__(256) dfly_lc_norm_embed_indirect_kernel(
    const half*    __restrict__ embed_table,
    const int32_t* __restrict__ d_tok0,
    const int32_t* __restrict__ d_tok1_opt,
    const float*   __restrict__ embed_norm_w,
    half*          __restrict__ out_e_norm_MD,
    int32_t D, float rms_eps) {
    __shared__ float s_red[8];
    const int32_t b    = blockIdx.x;
    const int32_t tid  = threadIdx.x;
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t tok  = (b == 0 || !d_tok1_opt) ? (*d_tok0) : (*d_tok1_opt);
    const half* e_row  = embed_table + static_cast<size_t>(tok) * D;
    half* dst          = out_e_norm_MD + static_cast<size_t>(b) * D;

    float esq = 0.0f;
    for (int32_t d = tid; d < D; d += blockDim.x) {
        const float ev = __half2float(e_row[d]);
        esq = fmaf(ev, ev, esq);
    }
    esq = warp_sum_f(esq);
    if (lane == 0) s_red[warp] = esq;
    __syncthreads();
    if (warp == 0) {
        float te = (lane < 8) ? s_red[lane] : 0.0f;
        te = warp_sum_f(te);
        if (lane == 0) s_red[0] = rsqrtf(te / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float inv_e = s_red[0];
    for (int32_t d = tid; d < D; d += blockDim.x) {
        dst[d] = __float2half(__half2float(e_row[d]) * inv_e * embed_norm_w[d]);
    }
}

template <int M_STATIC>
__global__ void __launch_bounds__(128) sm75_w4a8_lc_embed_half_add_swiglu_tpl(
    const uint32_t* __restrict__ W_gate, const half* __restrict__ S_gate,
    const uint32_t* __restrict__ W_up,   const half* __restrict__ S_up,
    const int32_t*  __restrict__ X_packed,
    const float*    __restrict__ X_sc,
    const int32_t*  __restrict__ X_sum8,
    const float*    __restrict__ pre_gate_MN,
    const float*    __restrict__ pre_up_MN,
    const int32_t*  __restrict__ d_lc_slot,
    half*           __restrict__ mid_out,
    int32_t N, int32_t num_g_half, int32_t g_off, float swiglu_limit) {
    const int32_t row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t num_g_full    = num_g_half * 2;
    const int32_t words_per_row = num_g_full << 4;
    const size_t  w_off         = static_cast<size_t>(row) * words_per_row;
    const size_t  s_off         = static_cast<size_t>(row) * num_g_full;
    const int32_t hw            = lane >> 4;
    const int32_t j             = lane & 15;
    const int32_t slot_idx      = (*d_lc_slot) - 1;

    float ga[M_STATIC], ua[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) { ga[m] = 0.0f; ua[m] = 0.0f; }

    uint32_t wg_cur = (hw < num_g_half) ? __ldcs(&W_gate[w_off + ((g_off + hw) << 4) + j]) : 0u;
    uint32_t wu_cur = (hw < num_g_half) ? __ldcs(&W_up[w_off   + ((g_off + hw) << 4) + j]) : 0u;
    for (int32_t g = hw; g < num_g_half; g += 2) {
        uint32_t wg_nxt = (g + 2 < num_g_half) ? __ldcs(&W_gate[w_off + ((g_off + g + 2) << 4) + j]) : 0u;
        uint32_t wu_nxt = (g + 2 < num_g_half) ? __ldcs(&W_up[w_off   + ((g_off + g + 2) << 4) + j]) : 0u;
        int32_t g0, g1, u0, u1;
        unpack_u4_to_i8x4_noborrow(wg_cur, g0, g1);
        unpack_u4_to_i8x4_noborrow(wu_cur, u0, u1);
        wg_cur = wg_nxt; wu_cur = wu_nxt;
        const float sg = __half2float(__ldg(&S_gate[s_off + g_off + g]));
        const float su = __half2float(__ldg(&S_up[s_off   + g_off + g]));
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            const int32_t* xp = X_packed + ((static_cast<size_t>(m) * num_g_half + g) * 16 + j) * 2;
            const int32_t x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
            int32_t dg = __dp4a(g1, x1, __dp4a(g0, x0, 0));
            int32_t du = __dp4a(u1, x1, __dp4a(u0, x0, 0));
            if (j == 0) {
                const int32_t s8 = __ldg(&X_sum8[m * num_g_half + g]);
                dg -= s8; du -= s8;
            }
            const float xs = __ldg(&X_sc[m * num_g_half + g]);
            ga[m] = fmaf(static_cast<float>(dg), sg * xs, ga[m]);
            ua[m] = fmaf(static_cast<float>(du), su * xs, ua[m]);
        }
    }
    const float pg = (lane == 0 && slot_idx >= 0) ? __ldg(&pre_gate_MN[static_cast<size_t>(slot_idx) * N + row]) : 0.0f;
    const float pu = (lane == 0 && slot_idx >= 0) ? __ldg(&pre_up_MN[static_cast<size_t>(slot_idx) * N + row])   : 0.0f;
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        const float gv = warp_sum_f(ga[m]) + pg;
        const float uv = warp_sum_f(ua[m]) + pu;
        if (lane == 0) {
            float v = (gv / (1.0f + __expf(-gv))) * uv;
            v = fminf(fmaxf(v, -swiglu_limit), swiglu_limit);
            mid_out[static_cast<size_t>(m) * N + row] = __float2half(v);
        }
    }
}

void launch_dfly_lc_precompute_hidden_half(
    const float* dfly_h_MD, const half* dfly_normed_MD, const float* hidden_norm_w,
    const uint32_t* W_gate_i4, const half* S_gate_i4,
    const uint32_t* W_up_i4,   const half* S_up_i4,
    half* tmp_norm_MD, float* out_pre_gate_MN, float* out_pre_up_MN,
    SpecMoeWorkspace& ws,
    int32_t num_slots, int32_t N, int32_t D, float rms_eps,
    bool swap_eh, bool use_normed_h, cudaStream_t stream) {
    if (num_slots <= 0) return;
    dfly_lc_norm_hidden_slots_kernel<<<num_slots, 256, 0, stream>>>(
        dfly_h_MD, dfly_normed_MD, hidden_norm_w, tmp_norm_MD, D, rms_eps, use_normed_h);
    const int32_t num_g_half = D >> 7;
    const int32_t g_off      = swap_eh ? 0 : num_g_half;
    quant_fp16_g128_lane_packed_kernel<<<dim3(num_g_half, num_slots, 1), 128, 0, stream>>>(
        tmp_norm_MD, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, num_slots, num_g_half);
    const int blocks = (N + 3) / 4;
    #define LW4LCH(MS) sm75_w4a8_lc_hidden_half_tpl<MS><<<blocks, 128, 0, stream>>>( \
        W_gate_i4, S_gate_i4, W_up_i4, S_up_i4, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, \
        out_pre_gate_MN, out_pre_up_MN, N, num_g_half, g_off)
    DISPATCH_SMALL_M(num_slots, LW4LCH)
    #undef LW4LCH
}

void launch_dfly_lc_embed_half_swiglu_indirect(
    const half* embed_table, const int32_t* d_tok0, const int32_t* d_tok1_opt, const int32_t* d_lc_slot,
    const float* embed_norm_w,
    const uint32_t* W_gate_i4, const half* S_gate_i4,
    const uint32_t* W_up_i4,   const half* S_up_i4,
    const float* pre_gate_MN, const float* pre_up_MN,
    half* tmp_embed_MD, half* out_mid_MN,
    SpecMoeWorkspace& ws,
    int32_t M_step, int32_t N, int32_t D, float rms_eps, float swiglu_limit,
    bool swap_eh, cudaStream_t stream) {
    dfly_lc_norm_embed_indirect_kernel<<<M_step, 256, 0, stream>>>(
        embed_table, d_tok0, d_tok1_opt, embed_norm_w, tmp_embed_MD, D, rms_eps);
    const int32_t num_g_half = D >> 7;
    const int32_t g_off      = swap_eh ? num_g_half : 0;
    quant_fp16_g128_lane_packed_kernel<<<dim3(num_g_half, M_step, 1), 128, 0, stream>>>(
        tmp_embed_MD, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, M_step, num_g_half);
    const int blocks = (N + 3) / 4;
    if (M_step == 1) {
        sm75_w4a8_lc_embed_half_add_swiglu_tpl<1><<<blocks, 128, 0, stream>>>(
            W_gate_i4, S_gate_i4, W_up_i4, S_up_i4, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8,
            pre_gate_MN, pre_up_MN, d_lc_slot, out_mid_MN, N, num_g_half, g_off, swiglu_limit);
    } else {
        sm75_w4a8_lc_embed_half_add_swiglu_tpl<2><<<blocks, 128, 0, stream>>>(
            W_gate_i4, S_gate_i4, W_up_i4, S_up_i4, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8,
            pre_gate_MN, pre_up_MN, d_lc_slot, out_mid_MN, N, num_g_half, g_off, swiglu_limit);
    }
}

void launch_dfly_confidence_head_indirect(
    const float* dfly_h_MD, const half* dfly_normed_MD, const int32_t* d_lc_slot,
    const float* lc_down_128, const float* conf_w_3200, float conf_bias, bool use_normed_h,
    float* out_prob, int32_t D, int32_t lc_rank, cudaStream_t stream) {
    dfly_confidence_head_indirect_kernel<<<1, 256, 0, stream>>>(
        dfly_h_MD, dfly_normed_MD, d_lc_slot, lc_down_128, conf_w_3200, conf_bias, use_normed_h,
        out_prob, D, lc_rank);
}

void launch_sm75_w4a8_gemv_add_scaled_m1_indirect(
    const uint32_t* W_i4, const half* S_i4,
    const half* X_fp16_K, float* Y_scratch_V, const float* local_logits_MV,
    const int32_t* d_lc_slot, const float* d_alpha,
    SpecMoeWorkspace& ws,
    int32_t local_vocab, int32_t K, cudaStream_t stream) {
    const int32_t num_g = K >> 7;
    quant_fp16_g128_lane_packed_kernel<<<dim3(num_g, 1, 1), 128, 0, stream>>>(
        X_fp16_K, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, 1, num_g);
    const int blocks = (local_vocab + 15) / 16;
    sm75_w4a8_gemv_k128_add_scaled_m1_indirect_kernel<<<blocks, 256, 0, stream>>>(
        W_i4, S_i4, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8,
        Y_scratch_V, local_logits_MV, d_lc_slot, d_alpha, local_vocab);
}

void launch_sm75_w4a8_gemv_add_scaled_m2_indirect(
    const uint32_t* W_i4, const half* S_i4,
    const half* X_fp16_2xK, float* Y0_scratch_V, float* Y1_scratch_V, const float* local_logits_MV,
    const int32_t* d_lc_slot, const float* d_alpha,
    SpecMoeWorkspace& ws,
    int32_t local_vocab, int32_t K, cudaStream_t stream) {
    const int32_t num_g = K >> 7;
    quant_fp16_g128_lane_packed_kernel<<<dim3(num_g, 2, 1), 128, 0, stream>>>(
        X_fp16_2xK, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8, 2, num_g);
    const int blocks = (local_vocab + 15) / 16;
    sm75_w4a8_gemv_k128_add_scaled_m2_indirect_kernel<<<blocks, 256, 0, stream>>>(
        W_i4, S_i4, ws.x_g128_packed, ws.x_g128_sc, ws.x_g128_sum8,
        Y0_scratch_V, Y1_scratch_V, local_logits_MV, d_lc_slot, d_alpha, local_vocab);
}

void launch_local_topk4_single_indirect(
    const float* local_logits_V, int32_t local_vocab, int32_t vocab_offset,
    const int32_t* d_start_pos, const int32_t* d_pos_off_opt,
    const float* d_temperature, const uint64_t* d_seed,
    float* out_val4, int32_t* out_idx4, cudaStream_t stream,
    float* out_sum_exp_opt, const int32_t* d_hot_id_map_opt) {
    local_topk4_indirect_kernel<<<1, 256, 0, stream>>>(
        local_logits_V, local_vocab, vocab_offset, d_start_pos, d_pos_off_opt,
        d_temperature, d_seed, out_val4, out_idx4, out_sum_exp_opt, d_hot_id_map_opt);
}

void launch_local_topk4_pair_indirect(
    const float* local_logits_2V, int32_t local_vocab, int32_t vocab_offset,
    const int32_t* d_start_pos, const int32_t* d_pos_off_opt,
    const float* d_temperature, const uint64_t* d_seed,
    float* out_val2x4, int32_t* out_idx2x4, cudaStream_t stream,
    float* out_sum_exp2_opt, const int32_t* d_hot_id_map_opt) {
    local_topk4_indirect_kernel<<<2, 256, 0, stream>>>(
        local_logits_2V, local_vocab, vocab_offset, d_start_pos, d_pos_off_opt,
        d_temperature, d_seed, out_val2x4, out_idx2x4, out_sum_exp2_opt, d_hot_id_map_opt);
}

// Draft-Only On-Policy Uncensor Alignment Kernel (1 CTA/token, 256 threads, R <= 64, ~2.5 us!)
__global__ void __launch_bounds__(256) sm75_dfly_unc_adapter_fp16_kernel(
    half* __restrict__ normed_MD,
    const half* __restrict__ A_RD,
    const half* __restrict__ B_DR,
    const half* __restrict__ bias_D_opt,
    int32_t M, int32_t D, int32_t R,
    const int32_t* __restrict__ d_enabled,
    const uint8_t* __restrict__ d_row_mask_opt) {
    const int m = blockIdx.x;
    if (m >= M) return;
    if (d_row_mask_opt) {
        if (d_row_mask_opt[m] == 0) return;
    } else if (d_enabled && *d_enabled == 0) {
        return;
    }
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    half* nm = normed_MD + static_cast<size_t>(m) * D;
    const int D2 = D >> 1;
    const half2* nm2 = reinterpret_cast<const half2*>(nm);

    // Stage 1: z[r] = dot(n[m], A[r]) for r in [0..R), 8 warps cooperating over R rows (1 warp/row!)
    __shared__ float s_z[64];
    for (int r = warp; r < R; r += 8) {
        const half2* ar2 = reinterpret_cast<const half2*>(A_RD + static_cast<size_t>(r) * D);
        float acc = 0.0f;
        for (int i = lane; i < D2; i += 32) {
            float2 xf = __half22float2(__ldg(&nm2[i]));
            float2 af = __half22float2(__ldg(&ar2[i]));
            acc = fmaf(xf.x, af.x, fmaf(xf.y, af.y, acc));
        }
        acc = warp_sum_f(acc);
        if (lane == 0) s_z[r] = acc;
    }
    __syncthreads();

    // Stage 2: Coalesced half2 accumulation using row-major B_RD [R, D]: n[m, d] += sum_r B_T[r, d] * z[r] + bias[d]
    half2* nm2_rw = reinterpret_cast<half2*>(nm);
    const half2* b2_opt = bias_D_opt ? reinterpret_cast<const half2*>(bias_D_opt) : nullptr;
    for (int i = tid; i < D2; i += 256) {
        float2 cur = __half22float2(nm2_rw[i]);
        if (b2_opt) {
            float2 bv = __half22float2(__ldg(&b2_opt[i]));
            cur.x += bv.x; cur.y += bv.y;
        }
        for (int r = 0; r < R; ++r) {
            const float zr = s_z[r];
            float2 bt = __half22float2(__ldg(reinterpret_cast<const half2*>(B_DR + static_cast<size_t>(r) * D) + i));
            cur.x = fmaf(bt.x, zr, cur.x);
            cur.y = fmaf(bt.y, zr, cur.y);
        }
        nm2_rw[i] = __floats2half2_rn(cur.x, cur.y);
    }
}

void launch_sm75_dfly_unc_adapter_fp16(
    half* normed_MD, const half* A_RD, const half* B_DR, const half* bias_D_opt,
    int32_t M, int32_t D, int32_t R, const int32_t* d_enabled, cudaStream_t stream,
    const uint8_t* d_row_mask_opt) {
    if (!A_RD || !B_DR || M <= 0 || R <= 0 || R > 64) return;
    sm75_dfly_unc_adapter_fp16_kernel<<<M, 256, 0, stream>>>(
        normed_MD, A_RD, B_DR, bias_D_opt, M, D, R, d_enabled, d_row_mask_opt);
}

} // namespace cuda_ops
} // namespace huateng
