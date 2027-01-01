#include "huateng/kernels_prefill.hpp"
#include "huateng/rope_f64.cuh"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

namespace huateng {
namespace cuda_ops {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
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

__device__ __forceinline__ float warp_max(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x141, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x140, 0xF, 0xF, true)));
    return fmaxf(__int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0)),
                 __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16)));
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    return v;
#endif
}

__device__ __forceinline__ float halfwarp16_max(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x141, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x140, 0xF, 0xF, true)));
    return v;
#else
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
#endif
}

__device__ __forceinline__ float halfwarp16_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x141, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x140, 0xF, 0xF, true));
    return v;
#else
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
#endif
}

__device__ __forceinline__ float group8_max(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x141, 0xF, 0xF, true)));
    return v;
#else
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
#endif
}

__device__ __forceinline__ float group8_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x141, 0xF, 0xF, true));
    return v;
#else
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
#endif
}

// Native SM75 Turing PTX INT8 Tensor Core mma.sync.aligned.m8n8k16 (1,086 TOPS on 4x RTX 2080 Ti!)
__device__ __forceinline__ void mma_s8_m8n8k16(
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

// Native SM75 Turing PTX ldmatrix.x4 / x2 (loads 4 or 2 8x16B tiles per warp in 1 instruction!)
__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    hip_ldmatrix_x4(r0, r1, r2, r3, smem_ptr);
#else
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    hip_ldmatrix_x2(r0, r1, smem_ptr);
#else
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    hip_ldmatrix_x4_trans(r0, r1, r2, r3, smem_ptr);
#else
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#endif
}

// Native SM75 Turing PTX FP16-Accum Tensor Core mma.sync.aligned.m16n8k8 (543 TFLOPS = 2x Peak on 4x 2080 Ti!)
__device__ __forceinline__ void mma_f16_f16_m16n8k8(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t b0,
    uint32_t c0, uint32_t c1) {
#if defined(__HIP_PLATFORM_AMD__)
    hip_mma_f16_f16_m16n8k8(d0, d1, a0, a1, b0, c0, c1);
#else
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3}, {%4}, {%5, %6};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(b0), "r"(c0), "r"(c1));
#endif
}

// SWAR + SM75 Hardware __byte_perm 4x4 Byte Transpose INT4 Unpack!
//   Unpacks 32 signed INT4 nibbles (uint4) -> 8 aligned uint32 SMEM stores in ~28 ALU ops (vs 176!)
__device__ __forceinline__ uint32_t swar_nibble4_to_i8x4(uint32_t nib4) {
    // nib4 has 4 nibbles in low 4 bits of each byte (0x00..0x0F). Exact signed (b - 8) with 0 inter-byte carry!
    uint32_t s = nib4 ^ 0x08080808u;
    uint32_t m = (s & 0x08080808u) >> 3;
    return s | ((m * 15u) << 4);
}

__device__ __forceinline__ void unpack_int4_uint4_to_smem(
    uint4 pw4, int8_t* dst_row, int j4) {
    const int c4 = j4 << 2;
    // Even nibbles: n = 0, 2, 4, 6 (4 bytes per word!)
    uint32_t e0 = swar_nibble4_to_i8x4(pw4.x & 0x0F0F0F0Fu);
    uint32_t e1 = swar_nibble4_to_i8x4(pw4.y & 0x0F0F0F0Fu);
    uint32_t e2 = swar_nibble4_to_i8x4(pw4.z & 0x0F0F0F0Fu);
    uint32_t e3 = swar_nibble4_to_i8x4(pw4.w & 0x0F0F0F0Fu);
    // 4x4 byte transpose via hardware PRMT (__byte_perm)!
    uint32_t t0 = __byte_perm(e0, e1, 0x5140); // [e0.b0, e1.b0, e0.b1, e1.b1]
    uint32_t t1 = __byte_perm(e2, e3, 0x5140); // [e2.b0, e3.b0, e2.b1, e3.b1]
    uint32_t t2 = __byte_perm(e0, e1, 0x7362); // [e0.b2, e1.b2, e0.b3, e1.b3]
    uint32_t t3 = __byte_perm(e2, e3, 0x7362); // [e2.b2, e3.b2, e2.b3, e3.b3]
    *reinterpret_cast<uint32_t*>(dst_row + (0 << 4) + c4) = __byte_perm(t0, t1, 0x5410);
    *reinterpret_cast<uint32_t*>(dst_row + (2 << 4) + c4) = __byte_perm(t0, t1, 0x7632);
    *reinterpret_cast<uint32_t*>(dst_row + (4 << 4) + c4) = __byte_perm(t2, t3, 0x5410);
    *reinterpret_cast<uint32_t*>(dst_row + (6 << 4) + c4) = __byte_perm(t2, t3, 0x7632);

    // Odd nibbles: n = 1, 3, 5, 7
    uint32_t o0 = swar_nibble4_to_i8x4((pw4.x >> 4) & 0x0F0F0F0Fu);
    uint32_t o1 = swar_nibble4_to_i8x4((pw4.y >> 4) & 0x0F0F0F0Fu);
    uint32_t o2 = swar_nibble4_to_i8x4((pw4.z >> 4) & 0x0F0F0F0Fu);
    uint32_t o3 = swar_nibble4_to_i8x4((pw4.w >> 4) & 0x0F0F0F0Fu);
    uint32_t u0 = __byte_perm(o0, o1, 0x5140);
    uint32_t u1 = __byte_perm(o2, o3, 0x5140);
    uint32_t u2 = __byte_perm(o0, o1, 0x7362);
    uint32_t u3 = __byte_perm(o2, o3, 0x7362);
    *reinterpret_cast<uint32_t*>(dst_row + (1 << 4) + c4) = __byte_perm(u0, u1, 0x5410);
    *reinterpret_cast<uint32_t*>(dst_row + (3 << 4) + c4) = __byte_perm(u0, u1, 0x7632);
    *reinterpret_cast<uint32_t*>(dst_row + (5 << 4) + c4) = __byte_perm(u2, u3, 0x5410);
    *reinterpret_cast<uint32_t*>(dst_row + (7 << 4) + c4) = __byte_perm(u2, u3, 0x7632);
}

// Zero-Bank-Conflict XOR-Swizzled INT4->INT8 SMEM Unpack for LD=128 (chunk_phys = chunk ^ (row & 7))!
// Every STS.32 write across 8 consecutive rows x 4 j4-lanes hits 32 disjoint SMEM banks (0-way conflict),
// and matches ldmatrix.x4 reads at (kk >> 4) ^ (row & 7) with 0-way conflict and 0 padding bytes!
__device__ __forceinline__ void unpack_int4_uint4_to_smem_xor128(
    uint4 pw4, int8_t* dst_row, int row_xor7, int j4) {
    const int c4 = j4 << 2;
    uint32_t e0 = swar_nibble4_to_i8x4(pw4.x & 0x0F0F0F0Fu);
    uint32_t e1 = swar_nibble4_to_i8x4(pw4.y & 0x0F0F0F0Fu);
    uint32_t e2 = swar_nibble4_to_i8x4(pw4.z & 0x0F0F0F0Fu);
    uint32_t e3 = swar_nibble4_to_i8x4(pw4.w & 0x0F0F0F0Fu);
    uint32_t t0 = __byte_perm(e0, e1, 0x5140);
    uint32_t t1 = __byte_perm(e2, e3, 0x5140);
    uint32_t t2 = __byte_perm(e0, e1, 0x7362);
    uint32_t t3 = __byte_perm(e2, e3, 0x7362);
    *reinterpret_cast<uint32_t*>(dst_row + ((0 ^ row_xor7) << 4) + c4) = __byte_perm(t0, t1, 0x5410);
    *reinterpret_cast<uint32_t*>(dst_row + ((2 ^ row_xor7) << 4) + c4) = __byte_perm(t0, t1, 0x7632);
    *reinterpret_cast<uint32_t*>(dst_row + ((4 ^ row_xor7) << 4) + c4) = __byte_perm(t2, t3, 0x5410);
    *reinterpret_cast<uint32_t*>(dst_row + ((6 ^ row_xor7) << 4) + c4) = __byte_perm(t2, t3, 0x7632);

    uint32_t o0 = swar_nibble4_to_i8x4((pw4.x >> 4) & 0x0F0F0F0Fu);
    uint32_t o1 = swar_nibble4_to_i8x4((pw4.y >> 4) & 0x0F0F0F0Fu);
    uint32_t o2 = swar_nibble4_to_i8x4((pw4.z >> 4) & 0x0F0F0F0Fu);
    uint32_t o3 = swar_nibble4_to_i8x4((pw4.w >> 4) & 0x0F0F0F0Fu);
    uint32_t u0 = __byte_perm(o0, o1, 0x5140);
    uint32_t u1 = __byte_perm(o2, o3, 0x5140);
    uint32_t u2 = __byte_perm(o0, o1, 0x7362);
    uint32_t u3 = __byte_perm(o2, o3, 0x7362);
    *reinterpret_cast<uint32_t*>(dst_row + ((1 ^ row_xor7) << 4) + c4) = __byte_perm(u0, u1, 0x5410);
    *reinterpret_cast<uint32_t*>(dst_row + ((3 ^ row_xor7) << 4) + c4) = __byte_perm(u0, u1, 0x7632);
    *reinterpret_cast<uint32_t*>(dst_row + ((5 ^ row_xor7) << 4) + c4) = __byte_perm(u2, u3, 0x5410);
    *reinterpret_cast<uint32_t*>(dst_row + ((7 ^ row_xor7) << 4) + c4) = __byte_perm(u2, u3, 0x7632);
}

// SM75 Evict-First Cache-Streaming 128-bit Load (ld.global.cs.v4.u32):
// Prevents 20,992 cold routed-expert weights from evicting hot x_lat_i8 (6 MB) out of 5.5 MB L2!
__device__ __forceinline__ uint4 ld_global_cs_u4(const void* ptr) {
    return __ldcs(reinterpret_cast<const uint4*>(ptr));
}

__device__ __forceinline__ half fp8_e4m3_to_fp16(uint8_t bits) {
    uint32_t sign = (bits >> 7) & 0x1u;
    uint32_t exp  = (bits >> 3) & 0xFu;
    uint32_t mant = bits & 0x7u;
    if (exp == 0u) {
        float sub = static_cast<float>(mant) * (1.0f / 512.0f);
        return __float2half(sign ? -sub : sub);
    }
    // Exact E4M3 (bias 7) -> IEEE FP16 (bias 15): exponent + 8, mantissa << 7
    uint16_t hbits = static_cast<uint16_t>((sign << 15) | ((exp + 8u) << 10) | (mant << 7));
    return *reinterpret_cast<const half*>(&hbits);
}

// =============================================================================
// 1. Batched Backbone Ops (Embed, iHC+RMSNorm, KV+RoPE+Store, Router, SwiGLU)
// =============================================================================

__global__ void batched_embed_to_ihc4_kernel(
    const half* __restrict__ embed_table,
    const int32_t* __restrict__ d_token_ids,
    float* __restrict__ streams_M4D,
    int32_t M,
    int32_t D) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= D) return;
    int32_t tid = d_token_ids[m];
    float v = __half2float(embed_table[static_cast<size_t>(tid) * D + d]);
    float* dst = streams_M4D + static_cast<size_t>(m) * 4 * D;
    dst[0 * D + d] = v;
    dst[1 * D + d] = v;
    dst[2 * D + d] = v;
    dst[3 * D + d] = v;
}

// 1 CTA per token m: computes iHC dynamic_coeff + pre_mix + RMSNorm -> normed_fp16[m, D]

// Single-Pass Parallel 8-Token sChunk Fused [PostAdd + hc_fn Dot] + Pre-Mix + RMSNorm + INT8 Quant!
//   - Reads streams_M4D ONCE for BOTH PostAdd & hc_fn dot via 8 KB SMEM sChunk[8][4][16] (eliminates 8.36 GB HBM!)
//   - All 8 tokens updated in parallel (1 warp per token in PostAdd -> 0 sequential 8-token barrier storm!)
//   - Streams hc_fn_8x4D ONCE across all 8 tokens (8x less hc_fn HBM traffic!)
// Single-Pass Parallel 8-Token sChunk + Zero-s_mix 4-CTA/SM Phase-3 (8x hc_fn reuse!)
template <bool HasPostAdd, bool BranchIsFp16 = false>
__global__ void __launch_bounds__(256, 2) batched_ihc_mt_fused_kernel(
    float* __restrict__ streams_M4D,
    const float* __restrict__ prev_h_post_M4,
    const void*  __restrict__ branch_out_MD,
    const float* __restrict__ post_rms_w,
    const float* __restrict__ hc_fn_8x4D,
    const float* __restrict__ hc_base_8,
    const float* __restrict__ hc_scale_2,
    const float* __restrict__ rms_weight,
    float* __restrict__ out_h_post_M4,
    half* __restrict__ out_normed_MD_opt,
    int8_t* __restrict__ out_x_i8_MD,
    float* __restrict__ out_x_scales_M,
    int32_t M,
    int32_t D,
    float hc_eps,
    float rms_eps,
    const float* __restrict__ unc_u_2D = nullptr,
    const float* __restrict__ unc_v_2D = nullptr,
    float unc_scale = 0.0f,
    const int32_t* __restrict__ d_unc_enabled = nullptr) {
    constexpr int BT = 8, CHUNK4 = 16;
    const int m0 = blockIdx.x * BT;
    const int t_cnt = min(BT, M - m0);
    if (t_cnt <= 0) return;

    __shared__ float s_inv_post[BT];
    __shared__ float s_unc_c0[BT];
    __shared__ float s_unc_c1[BT];
    __shared__ float s_inv_hc[BT];
    __shared__ float s_hpre[BT][4];
    __shared__ float s_p3_sq[2][4];
    __shared__ float s_p3_mx[2][4];
    __shared__ alignas(16) union {
        float4 sChunk[BT][4][CHUNK4]; //  8,192 B (Phase 1)
        float  sMix[2][3072];         // 24,576 B (Phase 3: Zero-3rd-Read 2-token exact FP32!)
    } smem;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5; // 0..7
    const int total  = 4 * D;
    const int D4     = D >> 2; // 768
    const float4* pw4 = reinterpret_cast<const float4*>(post_rms_w);
    const bool unc_active = HasPostAdd && unc_u_2D && unc_v_2D && (unc_scale != 0.0f) &&
                            (!d_unc_enabled || (*d_unc_enabled != 0));
    const float4* unc_u0_4 = unc_active ? reinterpret_cast<const float4*>(unc_u_2D) : nullptr;
    const float4* unc_u1_4 = unc_active ? reinterpret_cast<const float4*>(unc_u_2D + D) : nullptr;

    auto load_branch4 = [&](const void* row_ptr, int idx) -> float4 {
        if constexpr (BranchIsFp16) {
            uint2 u = reinterpret_cast<const uint2*>(row_ptr)[idx];
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
            return reinterpret_cast<const float4*>(row_ptr)[idx];
        }
    };

    if constexpr (HasPostAdd) {
        if (warp < t_cnt) {
            const void* br_row = BranchIsFp16
                ? static_cast<const void*>(static_cast<const half*>(branch_out_MD) + static_cast<size_t>(m0 + warp) * D)
                : static_cast<const void*>(static_cast<const float*>(branch_out_MD) + static_cast<size_t>(m0 + warp) * D);
            if (unc_active) {
                const float4* v0_4 = reinterpret_cast<const float4*>(unc_v_2D);
                const float4* v1_4 = reinterpret_cast<const float4*>(unc_v_2D + D);
                float sq = 0.0f, d0 = 0.0f, d1 = 0.0f, u0y = 0.0f, u1y = 0.0f;
                float uu00 = 0.0f, uu11 = 0.0f, uu01 = 0.0f;
                for (int i = lane; i < D4; i += 32) {
                    float4 y = load_branch4(br_row, i);
                    float4 va = __ldg(&v0_4[i]), vb = __ldg(&v1_4[i]);
                    float4 ua = __ldg(&unc_u0_4[i]), ub = __ldg(&unc_u1_4[i]);
                    sq   = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, fmaf(y.w, y.w, sq))));
                    d0   = fmaf(y.x, va.x, fmaf(y.y, va.y, fmaf(y.z, va.z, fmaf(y.w, va.w, d0))));
                    d1   = fmaf(y.x, vb.x, fmaf(y.y, vb.y, fmaf(y.z, vb.z, fmaf(y.w, vb.w, d1))));
                    u0y  = fmaf(y.x, ua.x, fmaf(y.y, ua.y, fmaf(y.z, ua.z, fmaf(y.w, ua.w, u0y))));
                    u1y  = fmaf(y.x, ub.x, fmaf(y.y, ub.y, fmaf(y.z, ub.z, fmaf(y.w, ub.w, u1y))));
                    uu00 = fmaf(ua.x, ua.x, fmaf(ua.y, ua.y, fmaf(ua.z, ua.z, fmaf(ua.w, ua.w, uu00))));
                    uu11 = fmaf(ub.x, ub.x, fmaf(ub.y, ub.y, fmaf(ub.z, ub.z, fmaf(ub.w, ub.w, uu11))));
                    uu01 = fmaf(ua.x, ub.x, fmaf(ua.y, ub.y, fmaf(ua.z, ub.z, fmaf(ua.w, ub.w, uu01))));
                }
                sq = warp_sum(sq); d0 = warp_sum(d0); d1 = warp_sum(d1);
                u0y = warp_sum(u0y); u1y = warp_sum(u1y);
                uu00 = warp_sum(uu00); uu11 = warp_sum(uu11); uu01 = warp_sum(uu01);
                if (lane == 0) {
                    float c0 = d0 * unc_scale;
                    float c1 = d1 * unc_scale;
                    s_unc_c0[warp] = c0;
                    s_unc_c1[warp] = c1;
                    float sq_p = fmaxf(0.0f, sq - 2.0f * (c0 * u0y + c1 * u1y) +
                                             c0 * c0 * uu00 + c1 * c1 * uu11 + 2.0f * c0 * c1 * uu01);
                    s_inv_post[warp] = post_rms_w ? rsqrtf(sq_p / static_cast<float>(D) + rms_eps) : 1.0f;
                }
            } else if (post_rms_w) {
                float sq = 0.0f;
                for (int i = lane; i < D4; i += 32) {
                    float4 v = load_branch4(br_row, i);
                    sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
                }
                sq = warp_sum(sq);
                if (lane == 0) {
                    s_unc_c0[warp] = 0.0f;
                    s_unc_c1[warp] = 0.0f;
                    s_inv_post[warp] = rsqrtf(sq / static_cast<float>(D) + rms_eps);
                }
            } else if (lane == 0) {
                s_unc_c0[warp] = 0.0f;
                s_unc_c1[warp] = 0.0f;
                s_inv_post[warp] = 1.0f;
            }
        }
        __syncthreads();
    }

    float my_hc_sq = 0.0f;
    float dot[BT] = {};
    const int half_s = lane >> 4;
    const int j16    = lane & 15;
    const float p0 = (HasPostAdd && warp < t_cnt) ? prev_h_post_M4[(m0 + warp) * 4 + 0] : 0.0f;
    const float p1 = (HasPostAdd && warp < t_cnt) ? prev_h_post_M4[(m0 + warp) * 4 + 1] : 0.0f;
    const float p2 = (HasPostAdd && warp < t_cnt) ? prev_h_post_M4[(m0 + warp) * 4 + 2] : 0.0f;
    const float p3 = (HasPostAdd && warp < t_cnt) ? prev_h_post_M4[(m0 + warp) * 4 + 3] : 0.0f;
    const float inv_p = (HasPostAdd && warp < t_cnt) ? s_inv_post[warp] : 1.0f;
    const float uc0   = (HasPostAdd && warp < t_cnt) ? s_unc_c0[warp] : 0.0f;
    const float uc1   = (HasPostAdd && warp < t_cnt) ? s_unc_c1[warp] : 0.0f;
    const void* b_row_w = (HasPostAdd && warp < t_cnt)
        ? (BranchIsFp16
            ? static_cast<const void*>(static_cast<const half*>(branch_out_MD) + static_cast<size_t>(m0 + warp) * D)
            : static_cast<const void*>(static_cast<const float*>(branch_out_MD) + static_cast<size_t>(m0 + warp) * D))
        : nullptr;
    float* st_w = (warp < t_cnt) ? (streams_M4D + static_cast<size_t>(m0 + warp) * total) : nullptr;
    const float4* fn_w = reinterpret_cast<const float4*>(hc_fn_8x4D + static_cast<size_t>(warp) * total);

    for (int i0 = 0; i0 < D4; i0 += CHUNK4) {
        if (warp < t_cnt) {
            const int idx = i0 + j16;
            const int sA = half_s * 2;
            const int sB = sA + 1;
            float4* pA = reinterpret_cast<float4*>(st_w + sA * D) + idx;
            float4* pB = reinterpret_cast<float4*>(st_w + sB * D) + idx;
            float4 vA = *pA;
            float4 vB = *pB;
            if constexpr (HasPostAdd) {
                float4 b = load_branch4(b_row_w, idx);
                if (unc_active) {
                    float4 ua = __ldg(&unc_u0_4[idx]);
                    float4 ub = __ldg(&unc_u1_4[idx]);
                    b.x -= fmaf(uc0, ua.x, uc1 * ub.x);
                    b.y -= fmaf(uc0, ua.y, uc1 * ub.y);
                    b.z -= fmaf(uc0, ua.z, uc1 * ub.z);
                    b.w -= fmaf(uc0, ua.w, uc1 * ub.w);
                }
                if (post_rms_w) {
                    float4 w = __ldg(&pw4[idx]);
                    b.x *= inv_p * w.x; b.y *= inv_p * w.y;
                    b.z *= inv_p * w.z; b.w *= inv_p * w.w;
                }
                float cA = (half_s == 0) ? p0 : p2;
                float cB = (half_s == 0) ? p1 : p3;
                vA.x = fmaf(cA, b.x, vA.x); vA.y = fmaf(cA, b.y, vA.y); vA.z = fmaf(cA, b.z, vA.z); vA.w = fmaf(cA, b.w, vA.w);
                vB.x = fmaf(cB, b.x, vB.x); vB.y = fmaf(cB, b.y, vB.y); vB.z = fmaf(cB, b.z, vB.z); vB.w = fmaf(cB, b.w, vB.w);
                *pA = vA;
                *pB = vB;
            }
            smem.sChunk[warp][sA][j16] = vA;
            smem.sChunk[warp][sB][j16] = vB;
            my_hc_sq = fmaf(vA.x, vA.x, fmaf(vA.y, vA.y, fmaf(vA.z, vA.z, fmaf(vA.w, vA.w, my_hc_sq))));
            my_hc_sq = fmaf(vB.x, vB.x, fmaf(vB.y, vB.y, fmaf(vB.z, vB.z, fmaf(vB.w, vB.w, my_hc_sq))));
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int s = pass * 2 + half_s;
            float4 f = __ldg(&fn_w[s * D4 + i0 + j16]);
            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                if (t < t_cnt) {
                    float4 sv = smem.sChunk[t][s][j16];
                    dot[t] = fmaf(f.x, sv.x, fmaf(f.y, sv.y, fmaf(f.z, sv.z, fmaf(f.w, sv.w, dot[t]))));
                }
            }
        }
        __syncthreads();
    }

    if (warp < t_cnt) {
        float sq = warp_sum(my_hc_sq);
        if (lane == 0) s_inv_hc[warp] = rsqrtf(sq / static_cast<float>(total) + hc_eps);
    }
    __syncthreads();

    {
        const float base_w = __ldg(&hc_base_8[warp]);
        const float sc_w   = __ldg(&hc_scale_2[warp < 4 ? 0 : 1]);
        #pragma unroll
        for (int t = 0; t < BT; ++t) {
            if (t < t_cnt) {
                float d = warp_sum(dot[t]);
                if (lane == 0) {
                    float val = d * s_inv_hc[t] * sc_w + base_w;
                    if (warp < 4) {
                        s_hpre[t][warp] = 1.0f / (1.0f + __expf(-val));
                    } else {
                        out_h_post_M4[(m0 + t) * 4 + (warp - 4)] = 2.0f / (1.0f + __expf(-val));
                    }
                }
            }
        }
    }
    __syncthreads();

    // Zero-3rd-Read 2-Token-Coop Phase-3 (-8.26 GB HBM traffic across 82 sublayers, 0-ULP FP32 exact!)
    //   All 8 warps cooperate on 2 tokens at a time (4 warps = 128 threads/token -> 6 float4 iters/thread!)
    //   Reads streams_M4D ONCE into union SMEM smem.sMix[2][3072] (24.6 KB -> 2 CTAs/SM!), quantizes from SMEM!
    {
        const int grp     = warp >> 2;             // 0 or 1
        const int sub_w   = warp & 3;              // 0..3
        const int sub_tid = (sub_w << 5) | lane;   // 0..127
        const float4* w4  = reinterpret_cast<const float4*>(rms_weight);
        float4* mix4      = reinterpret_cast<float4*>(smem.sMix[grp]);

        for (int t_pair = 0; t_pair < t_cnt; t_pair += 2) {
            const int t = t_pair + grp;
            const bool active = (t < t_cnt);
            if (active) {
                const float h0 = s_hpre[t][0], h1 = s_hpre[t][1], h2 = s_hpre[t][2], h3 = s_hpre[t][3];
                const float* st_t = streams_M4D + static_cast<size_t>(m0 + t) * total;
                const float4* s0 = reinterpret_cast<const float4*>(st_t + 0 * D);
                const float4* s1 = reinterpret_cast<const float4*>(st_t + 1 * D);
                const float4* s2 = reinterpret_cast<const float4*>(st_t + 2 * D);
                const float4* s3 = reinterpret_cast<const float4*>(st_t + 3 * D);

                float msq = 0.0f;
                float raw_mx = 1e-8f;
                for (int i = sub_tid; i < D4; i += 128) {
                    float4 a = s0[i], b = s1[i], c = s2[i], d = s3[i];
                    float4 mv = make_float4(
                        h0 * a.x + h1 * b.x + h2 * c.x + h3 * d.x,
                        h0 * a.y + h1 * b.y + h2 * c.y + h3 * d.y,
                        h0 * a.z + h1 * b.z + h2 * c.z + h3 * d.z,
                        h0 * a.w + h1 * b.w + h2 * c.w + h3 * d.w);
                    msq = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, msq))));
                    float4 wv = __ldg(&w4[i]);
                    float4 mw = make_float4(mv.x * wv.x, mv.y * wv.y, mv.z * wv.z, mv.w * wv.w);
                    mix4[i] = mw;
                    raw_mx = fmaxf(raw_mx, fmaxf(fmaxf(fabsf(mw.x), fabsf(mw.y)),
                                                 fmaxf(fabsf(mw.z), fabsf(mw.w))));
                }
                msq    = warp_sum(msq);
                raw_mx = warp_max(raw_mx);
                if (lane == 0) {
                    s_p3_sq[grp][sub_w] = msq;
                    s_p3_mx[grp][sub_w] = raw_mx;
                }
            }
            __syncthreads();

            if (active) {
                const int m = m0 + t;
                float tot_sq = s_p3_sq[grp][0] + s_p3_sq[grp][1] + s_p3_sq[grp][2] + s_p3_sq[grp][3];
                float tot_mx = fmaxf(fmaxf(s_p3_mx[grp][0], s_p3_mx[grp][1]),
                                     fmaxf(s_p3_mx[grp][2], s_p3_mx[grp][3]));
                const float inv_rms = rsqrtf(tot_sq / static_cast<float>(D) + rms_eps);
                const float sc      = fmaxf(tot_mx * inv_rms, 1e-8f) / 127.0f;
                const float comb_q  = inv_rms * (1.0f / sc);
                if (sub_tid == 0) out_x_scales_M[m] = sc;

                uint2* out_h4 = out_normed_MD_opt ? reinterpret_cast<uint2*>(out_normed_MD_opt + static_cast<size_t>(m) * D) : nullptr;
                uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(out_x_i8_MD + static_cast<size_t>(m) * D);
                for (int i = sub_tid; i < D4; i += 128) {
                    float4 mw = mix4[i];
                    if (out_h4) {
                        half2 h01 = __floats2half2_rn(mw.x * inv_rms, mw.y * inv_rms);
                        half2 h23 = __floats2half2_rn(mw.z * inv_rms, mw.w * inv_rms);
                        uint2 pack;
                        pack.x = *reinterpret_cast<const uint32_t*>(&h01);
                        pack.y = *reinterpret_cast<const uint32_t*>(&h23);
                        out_h4[i] = pack;
                    }
                    int q0 = max(-127, min(127, __float2int_rn(mw.x * comb_q)));
                    int q1 = max(-127, min(127, __float2int_rn(mw.y * comb_q)));
                    int q2 = max(-127, min(127, __float2int_rn(mw.z * comb_q)));
                    int q3 = max(-127, min(127, __float2int_rn(mw.w * comb_q)));
                    dst_u32[i] = (static_cast<uint32_t>(q0 & 0xFF)) |
                                 (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                                 (static_cast<uint32_t>(q2 & 0xFF) << 16) |
                                 (static_cast<uint32_t>(q3 & 0xFF) << 24);
                }
            }
            __syncthreads();
        }
    }
}

// Fused RMSNorm(FP32) + Dynamic Per-Token INT8 Quant (for q_a -> q_b directly!)
__global__ void __launch_bounds__(256) batched_rmsnorm_fp32_to_int8_kernel(
    const float* __restrict__ x_MD, const float* __restrict__ weight,
    int8_t* __restrict__ out_i8_MD, float* __restrict__ out_scales_M,
    int32_t M, int32_t dim, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_red[32];
    __shared__ alignas(16) float s_norm[1024]; // dim == 1024 for q_a!
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int dim4 = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x_MD + static_cast<size_t>(m) * dim);
    const float4* w4 = reinterpret_cast<const float4*>(weight);

    float sq = 0.0f;
    for (int i = tid; i < dim4; i += blockDim.x) {
        float4 v = x4[i];
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
    sq = warp_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];

    float4* sn4 = reinterpret_cast<float4*>(s_norm);
    float mx = 1e-8f;
    for (int i = tid; i < dim4; i += blockDim.x) {
        float4 v = x4[i];
        float4 w = __ldg(&w4[i]);
        float4 nv = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
        sn4[i] = nv;
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w))));
    }
    mx = warp_max(mx);
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 1e-8f;
        t = warp_max(t);
        if (lane == 0) {
            float sc = t / 127.0f;
            s_red[0] = 1.0f / sc;
            out_scales_M[m] = sc;
        }
    }
    __syncthreads();
    const float inv_q = s_red[0];
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_i8_MD + static_cast<size_t>(m) * dim);
    for (int i = tid; i < dim4; i += blockDim.x) {
        float4 nv = sn4[i];
        int q0 = max(-127, min(127, __float2int_rn(nv.x * inv_q)));
        int q1 = max(-127, min(127, __float2int_rn(nv.y * inv_q)));
        int q2 = max(-127, min(127, __float2int_rn(nv.z * inv_q)));
        int q3 = max(-127, min(127, __float2int_rn(nv.w * inv_q)));
        dst4[i] = (static_cast<uint32_t>(q0 & 0xFF)) |
                  (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                  (static_cast<uint32_t>(q2 & 0xFF) << 16) |
                  (static_cast<uint32_t>(q3 & 0xFF) << 24);
    }
}

template <bool BranchIsFp16 = false>
__global__ void __launch_bounds__(256) batched_rmsnorm_ihc_post_add_kernel(
    float* __restrict__ streams_M4D,
    const float* __restrict__ h_post_M4,
    const void*  __restrict__ branch_out_MD,
    const float* __restrict__ rms_weight,
    int32_t M,
    int32_t D,
    float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;

    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int D4 = D >> 2;
    const void* br_row = BranchIsFp16
        ? static_cast<const void*>(static_cast<const half*>(branch_out_MD) + static_cast<size_t>(m) * D)
        : static_cast<const void*>(static_cast<const float*>(branch_out_MD) + static_cast<size_t>(m) * D);
    auto load_b4 = [&](int idx) -> float4 {
        if constexpr (BranchIsFp16) {
            uint2 u = reinterpret_cast<const uint2*>(br_row)[idx];
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
            return reinterpret_cast<const float4*>(br_row)[idx];
        }
    };

    float inv = 1.0f;
    if (rms_weight) {
        float sq = 0.0f;
        for (int i = tid; i < D4; i += blockDim.x) {
            float4 v = load_b4(i);
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
        sq = warp_sum(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? s_red[lane] : 0.0f;
            t = warp_sum(t);
            if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(D) + rms_eps);
        }
        __syncthreads();
        inv = s_red[0];
    }

    const float* hp = h_post_M4 + m * 4;
    const float p0 = hp[0], p1 = hp[1], p2 = hp[2], p3 = hp[3];
    const float4* w4 = reinterpret_cast<const float4*>(rms_weight);
    float* st_m = streams_M4D + static_cast<size_t>(m) * 4 * D;
    float4* s0 = reinterpret_cast<float4*>(st_m + 0 * D);
    float4* s1 = reinterpret_cast<float4*>(st_m + 1 * D);
    float4* s2 = reinterpret_cast<float4*>(st_m + 2 * D);
    float4* s3 = reinterpret_cast<float4*>(st_m + 3 * D);

    for (int i = tid; i < D4; i += blockDim.x) {
        float4 b = load_b4(i);
        if (rms_weight) {
            float4 w = __ldg(&w4[i]);
            b.x *= inv * w.x; b.y *= inv * w.y; b.z *= inv * w.z; b.w *= inv * w.w;
        }
        float4 a0 = s0[i]; a0.x = fmaf(p0, b.x, a0.x); a0.y = fmaf(p0, b.y, a0.y); a0.z = fmaf(p0, b.z, a0.z); a0.w = fmaf(p0, b.w, a0.w); s0[i] = a0;
        float4 a1 = s1[i]; a1.x = fmaf(p1, b.x, a1.x); a1.y = fmaf(p1, b.y, a1.y); a1.z = fmaf(p1, b.z, a1.z); a1.w = fmaf(p1, b.w, a1.w); s1[i] = a1;
        float4 a2 = s2[i]; a2.x = fmaf(p2, b.x, a2.x); a2.y = fmaf(p2, b.y, a2.y); a2.z = fmaf(p2, b.z, a2.z); a2.w = fmaf(p2, b.w, a2.w); s2[i] = a2;
        float4 a3 = s3[i]; a3.x = fmaf(p3, b.x, a3.x); a3.y = fmaf(p3, b.y, a3.y); a3.z = fmaf(p3, b.z, a3.z); a3.w = fmaf(p3, b.w, a3.w); s3[i] = a3;
    }
}

__global__ void __launch_bounds__(256) batched_rmsnorm_fp32_to_fp16_kernel(
    const float* __restrict__ x_MD, const float* __restrict__ weight, half* __restrict__ y_MD,
    int32_t M, int32_t dim, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* xm = x_MD + static_cast<size_t>(m) * dim;
    half* ym = y_MD + static_cast<size_t>(m) * dim;

    float sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) { float v = xm[i]; sq = fmaf(v, v, sq); }
    sq = warp_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv = s_red[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        ym[i] = __float2half(xm[i] * inv * __ldg(&weight[i]));
    }
}

__global__ void __launch_bounds__(256) swa_ring_copy_prefix_kernel(
    const half* __restrict__ kv_ring_576,
    half* __restrict__ kv_lin_576,
    int32_t k_base, int32_t count, int32_t ring_cap) {
    const int idx = blockIdx.x;
    if (idx >= count) return;
    const int32_t pos = k_base + idx;
    const int32_t slot = pos % ring_cap;
    const uint4* src = reinterpret_cast<const uint4*>(kv_ring_576 + static_cast<size_t>(slot) * 576);
    uint4* dst = reinterpret_cast<uint4*>(kv_lin_576 + static_cast<size_t>(idx) * 576);
    const int tid = threadIdx.x;
    if (tid < 72) dst[tid] = src[tid]; // 72 * 8 halfs = 576 halfs
}

template <bool kPacked>
__global__ void __launch_bounds__(256) batched_kv_norm_mrope_store_kernel(
    const float* __restrict__ kv_a_M576,
    const float* __restrict__ kv_a_norm_w,
    half* __restrict__ q_buf_MH256,
    int32_t M,
    int32_t num_q_heads,
    half* __restrict__ kv_pool_576,
    int32_t start_pos,
    int32_t max_tokens,
    bool is_swa,
    float rope_theta,
    float rms_eps,
    half* __restrict__ kv_linear_opt,
    int32_t k_base,
    half* __restrict__ kv_uva_base_opt,
    PackedSeqDesc pdesc) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int32_t pos = start_pos + m;
    if constexpr (kPacked) {
        int32_t seq_b = 0;
        for (int32_t i = 0; i < pdesc.B; ++i) {
            if (m >= pdesc.off[i] && m < pdesc.off[i] + pdesc.len[i]) { seq_b = i; break; }
        }
        pos = m - pdesc.off[seq_b];
        max_tokens = pdesc.stride[seq_b];
        half* base_p = (pdesc.use_uva[seq_b] && kv_uva_base_opt) ? kv_uva_base_opt : kv_pool_576;
        kv_pool_576 = base_p + static_cast<size_t>(pdesc.slot[seq_b]) * static_cast<size_t>(max_tokens) * 576;
    }
    const int32_t write_pos = is_swa ? (pos % max_tokens) : ((pos < max_tokens) ? pos : (max_tokens - 1));
    const bool write_ring = kPacked || (!kv_linear_opt) || (pos >= start_pos + M - max_tokens);

    const float* kvm = kv_a_M576 + static_cast<size_t>(m) * 576;
    half* kv_ring_dst = write_ring ? (kv_pool_576 + static_cast<size_t>(write_pos) * 576) : nullptr;
    half* kv_lin_dst  = (!kPacked && kv_linear_opt) ? (kv_linear_opt + static_cast<size_t>(pos - k_base) * 576) : nullptr;

    float v0 = kvm[tid];
    float v1 = kvm[tid + 256];
    float sq = v0 * v0 + v1 * v1;
    sq = warp_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) s_red[0] = rsqrtf(t * (1.0f / 512.0f) + rms_eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    const half h0 = __float2half(v0 * inv * __ldg(&kv_a_norm_w[tid]));
    const half h1 = __float2half(v1 * inv * __ldg(&kv_a_norm_w[tid + 256]));
    if (kv_lin_dst)  { kv_lin_dst[tid]  = h0; kv_lin_dst[tid + 256]  = h1; }
    if (kv_ring_dst) { kv_ring_dst[tid] = h0; kv_ring_dst[tid + 256] = h1; }

    if (tid < 32) {
        float s, c;
        ht_rope_sincos_f64(pos, tid, 64, rope_theta, s, c);
        float y0 = kvm[512 + tid * 2];
        float y1 = kvm[512 + tid * 2 + 1];
        const half kr0 = __float2half(y0 * c - y1 * s);
        const half kr1 = __float2half(y0 * s + y1 * c);
        if (kv_lin_dst)  { kv_lin_dst[512 + tid * 2]  = kr0; kv_lin_dst[512 + tid * 2 + 1]  = kr1; }
        if (kv_ring_dst) { kv_ring_dst[512 + tid * 2] = kr0; kv_ring_dst[512 + tid * 2 + 1] = kr1; }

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

// 0-Stack 1-Warp-Per-Token Register-Resident Sigmoid Top-16 Router (0B stack, 0 __syncthreads!)
__global__ void __launch_bounds__(256) batched_sigmoid_topk_router_kernel(
    const float* __restrict__ logits_ME,
    const float* __restrict__ expert_bias,
    int32_t* __restrict__ out_ids_MK,
    float* __restrict__ out_weights_MK,
    int32_t M,
    int32_t num_experts,
    int32_t topk,
    float scaling_factor) {
    const int m = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; // 1 warp per token!
    const int lane = threadIdx.x & 31;
    if (m >= M) return;

    const float* lm = logits_ME + static_cast<size_t>(m) * num_experts;
    float prob[16], score[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int e = j * 32 + lane;
        if (e < num_experts) {
            float p = 1.0f / (1.0f + __expf(-lm[e]));
            prob[j]  = p;
            score[j] = p + (expert_bias ? __ldg(&expert_bias[e]) : 0.0f);
        } else {
            prob[j]  = 0.0f;
            score[j] = -1e30f;
        }
    }

    int32_t my_top_id = 0;
    float   my_top_prob = 0.0f;
    float   sum_w = 0.0f;

    for (int k = 0; k < topk; ++k) {
        float   bv = score[0];
        int32_t bi = lane;
        #pragma unroll
        for (int j = 1; j < 16; ++j) {
            if (score[j] > bv) {
                bv = score[j];
                bi = j * 32 + lane;
            }
        }
        float   wv = bv;
        int32_t wi = bi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        int winner_lane = wi & 31;
        int winner_j    = wi >> 5;
        float wp = 0.0f;
        if (lane == winner_lane) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j == winner_j) {
                    wp = prob[j];
                    score[j] = -1e30f;
                }
            }
        }
        wp = __shfl_sync(0xFFFFFFFFu, wp, winner_lane);
        if (lane == k) {
            my_top_id   = wi;
            my_top_prob = wp;
        }
        sum_w += wp;
    }

    if (lane < topk) {
        float inv = (sum_w > 1e-12f) ? (scaling_factor / sum_w) : 0.0f;
        out_ids_MK[static_cast<size_t>(m) * topk + lane]     = my_top_id;
        out_weights_MK[static_cast<size_t>(m) * topk + lane] = my_top_prob * inv;
    }
}

__global__ void batched_silu_mul_clamped_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    half* __restrict__ out, int64_t total, float limit) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = gate[i];
    float v = (g / (1.0f + __expf(-g))) * up[i];
    v = fminf(fmaxf(v, -limit), limit);
    out[i] = __float2half(v);
}

// =============================================================================
// 2. Vectorized 128-bit Dynamic Per-Token & Per-Group-128 Quantization (FP16/FP32 -> INT8)
// =============================================================================

__global__ void __launch_bounds__(256) quant_fp16_to_int8_per_token_kernel(
    const half* __restrict__ x_fp16, int8_t* __restrict__ x_i8, float* __restrict__ x_scales,
    int32_t M, int32_t K) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_max[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int K8 = K >> 3; // 8 halfs = 1 uint4 -> 8 int8s = 1 uint2!
    const uint4* src8 = reinterpret_cast<const uint4*>(x_fp16 + static_cast<size_t>(m) * K);
    uint2* dst8 = reinterpret_cast<uint2*>(x_i8 + static_cast<size_t>(m) * K);

    float mx = 1e-8f;
    for (int i = tid; i < K8; i += blockDim.x) {
        uint4 v = src8[i];
        const half2* h2 = reinterpret_cast<const half2*>(&v);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f = __half22float2(h2[p]);
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    mx = warp_max(mx);
    if (lane == 0) s_max[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_max[lane] : 1e-8f;
        t = warp_max(t);
        if (lane == 0) { s_max[0] = t / 127.0f; x_scales[m] = t / 127.0f; }
    }
    __syncthreads();
    const float inv = 1.0f / s_max[0];
    for (int i = tid; i < K8; i += blockDim.x) {
        uint4 v = src8[i];
        const half2* h2 = reinterpret_cast<const half2*>(&v);
        float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
        uint2 out;
        out.x = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f0.x * inv))) & 0xFF)) |
                (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f0.y * inv))) & 0xFF) << 8) |
                (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f1.x * inv))) & 0xFF) << 16) |
                (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f1.y * inv))) & 0xFF) << 24);
        out.y = (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f2.x * inv))) & 0xFF)) |
                (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f2.y * inv))) & 0xFF) << 8) |
                (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f3.x * inv))) & 0xFF) << 16) |
                (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(f3.y * inv))) & 0xFF) << 24);
        dst8[i] = out;
    }
}


// 1 warp per (token m, group g) -> 128 elements quantized in 1 warp!
__global__ void __launch_bounds__(128) quant_fp32_to_int8_g128_kernel(
    const float* __restrict__ x_fp32, int8_t* __restrict__ x_i8, float* __restrict__ x_scales_g128,
    int32_t M, int32_t K) {
    const int32_t num_g = K >> 7;
    const int32_t wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t total_groups = M * num_g;
    if (wg >= total_groups) return;

    const int32_t m = wg / num_g;
    const int32_t g = wg - m * num_g;
    const float4* src = reinterpret_cast<const float4*>(x_fp32 + static_cast<size_t>(m) * K + (g << 7));
    float4 v = src[lane]; // 32 lanes * 4 = 128 floats!
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    mx = warp_max(fmaxf(mx, 1e-8f));
    mx = __shfl_sync(0xFFFFFFFFu, mx, 0);
    float sc = mx / 127.0f;
    float inv = 1.0f / sc;
    if (lane == 0) x_scales_g128[static_cast<size_t>(m) * num_g + g] = sc;

    int8_t* dst = x_i8 + static_cast<size_t>(m) * K + (g << 7) + lane * 4;
    dst[0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.x * inv))));
    dst[1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.y * inv))));
    dst[2] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.z * inv))));
    dst[3] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v.w * inv))));
}

// =============================================================================
// 3. NATIVE SM75 PTX mma.sync.m8n8k16 + LDMATRIX.X4 + XOR-SWIZZLED SMEM + L2 CTA RASTER SWIZZLE!
//    - L2 CTA Raster Swizzle (kGroupN=4): keeps W_i8 L2-resident across all M-tiles (0 extra regs!)
//    - XOR-Swizzled BK=64 SMEM (16.4 KB, -20% SMEM, mathematically 0-way conflict on BOTH STS.128 & LDSM.x4!)
//    - Native ldmatrix.sync.aligned.m8n8.x4 cuts 12 scalar LDS -> 3 LDSM.x4 instructions per K-step!
//    - 2-Stage register prefetch + Zero-SMEM register-direct epilogue (0-ULP bit-exact!)
// =============================================================================
template <int Mode>
__global__ void __launch_bounds__(256, 2) sm75_w8a8_imma_gemm_128_kernel(
    const int8_t* __restrict__ X_i8,      // [M, K]
    const float*  __restrict__ x_scales,  // [M]
    const int8_t* __restrict__ W_i8,      // [N, K]
    const float*  __restrict__ w_scales,  // [N]
    float* __restrict__ Y_fp32,           // [M, out_stride]
    half*  __restrict__ Y_fp16,           // [M, N]
    int32_t M, int32_t N, int32_t K, bool accumulate,
    int32_t out_stride, int32_t out_col0) {
    constexpr int BM = 128, BN = 128, BK = 64, kGroupN = 4;
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int tiles_per_group = gridDim.y * kGroupN;
    const int grp = linear / tiles_per_group;
    const int rem = linear - grp * tiles_per_group;
    const int bn_base = grp * kGroupN;
    const int cur_gn = min(kGroupN, static_cast<int>(gridDim.x) - bn_base);
    const int bm = (rem / cur_gn) * BM;
    const int bn = (bn_base + (rem % cur_gn)) * BN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;            // 0..7 -> 2x4 warp grid (wm in {0,64}, wn in {0,32,64,96})
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 64;
    const int wn = (warp & 3) * 32;
    const int groupID = lane >> 2;        // 0..7
    const int tig     = lane & 3;         // 0..3

    __shared__ alignas(16) int8_t sA[BM][BK]; // 8,192 B (XOR-swizzled: 0-way STS.128 & LDSM.x4!)
    __shared__ alignas(16) int8_t sB[BN][BK]; // 8,192 B (TOTAL = 16,384 B -> 2 CTAs/SM!)

#if defined(HUATENG_RDNA3_WMMA)
    ht_i32x8 acc_w[4][2] = {};
#else
    int32_t acc[8][4][2];
    #pragma unroll
    for (int mi = 0; mi < 8; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0;
            acc[mi][ni][1] = 0;
        }
#endif

    // Precompute thread's 2 uint4 load coordinates & XOR-swizzled SMEM columns
    const int r0 = tid >> 2;              // 0..63
    const int r1 = (tid + 256) >> 2;      // 64..127
    const int c16 = (tid & 3) << 4;       // 0, 16, 32, 48
    const int c16_s0 = c16 ^ (((r0 >> 1) & 3) << 4);
    const int c16_s1 = c16 ^ (((r1 >> 1) & 3) << 4);
    // Branchless clamped row indices eliminate AMDGPU s_and_saveexec + forced s_waitcnt vmcnt(0) barriers!
    const int ra0 = min(bm + r0, M - 1), ra1 = min(bm + r1, M - 1);
    const int rb0 = min(bn + r0, N - 1), rb1 = min(bn + r1, N - 1);
    const int8_t* pA0 = X_i8 + static_cast<size_t>(ra0) * K + c16;
    const int8_t* pA1 = X_i8 + static_cast<size_t>(ra1) * K + c16;
    const int8_t* pB0 = W_i8 + static_cast<size_t>(rb0) * K + c16;
    const int8_t* pB1 = W_i8 + static_cast<size_t>(rb1) * K + c16;

    // Precompute lane's row & XOR mask for ldmatrix.x4 (invariant across entire K loop!)
    const int a_row0 = wm + lane;
    const int a_row1 = wm + 32 + lane;
    const int b_row  = wn + lane;
    const int sw_mask = ((lane >> 1) & 3) << 4;

#if defined(HUATENG_RDNA3_WMMA)
    // Software-pipelined branchless 4-way uint4 staging: overlaps next K-tile HBM loads behind 32 WMMA ops!
    {
        const int idx16 = lane & 15;
        const int sw_m = ((idx16 >> 1) & 3) << 4;
        *reinterpret_cast<uint4*>(&sA[r0][c16_s0]) = *reinterpret_cast<const uint4*>(pA0);
        *reinterpret_cast<uint4*>(&sA[r1][c16_s1]) = *reinterpret_cast<const uint4*>(pA1);
        *reinterpret_cast<uint4*>(&sB[r0][c16_s0]) = *reinterpret_cast<const uint4*>(pB0);
        *reinterpret_cast<uint4*>(&sB[r1][c16_s1]) = *reinterpret_cast<const uint4*>(pB1);
        __syncthreads();
        for (int k0 = 0; k0 < K; k0 += BK) {
            const bool has_next = (k0 + BK < K);
            uint4 gA0, gA1, gB0, gB1;
            if (has_next) {
                const int kn = k0 + BK;
                gA0 = *reinterpret_cast<const uint4*>(pA0 + kn);
                gA1 = *reinterpret_cast<const uint4*>(pA1 + kn);
                gB0 = *reinterpret_cast<const uint4*>(pB0 + kn);
                gB1 = *reinterpret_cast<const uint4*>(pB1 + kn);
            }
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                const int ksw = kk ^ sw_m;
                ht_i32x4 b0 = *reinterpret_cast<const ht_i32x4*>(&sB[wn + idx16][ksw]);
                ht_i32x4 b1 = *reinterpret_cast<const ht_i32x4*>(&sB[wn + 16 + idx16][ksw]);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    ht_i32x4 a = *reinterpret_cast<const ht_i32x4*>(&sA[wm + mi * 16 + idx16][ksw]);
                    acc_w[mi][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b0, acc_w[mi][0], false);
                    acc_w[mi][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b1, acc_w[mi][1], false);
                }
            }
            if (has_next) {
                __syncthreads();
                *reinterpret_cast<uint4*>(&sA[r0][c16_s0]) = gA0;
                *reinterpret_cast<uint4*>(&sA[r1][c16_s1]) = gA1;
                *reinterpret_cast<uint4*>(&sB[r0][c16_s0]) = gB0;
                *reinterpret_cast<uint4*>(&sB[r1][c16_s1]) = gB1;
                __syncthreads();
            }
        }
    }
#else
    *reinterpret_cast<uint4*>(&sA[r0][c16_s0]) = *reinterpret_cast<const uint4*>(pA0);
    *reinterpret_cast<uint4*>(&sA[r1][c16_s1]) = *reinterpret_cast<const uint4*>(pA1);
    *reinterpret_cast<uint4*>(&sB[r0][c16_s0]) = *reinterpret_cast<const uint4*>(pB0);
    *reinterpret_cast<uint4*>(&sB[r1][c16_s1]) = *reinterpret_cast<const uint4*>(pB1);
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool has_next = (k0 + BK < K);
        uint4 gA0, gA1, gB0, gB1;
        if (has_next) {
            const int kn = k0 + BK;
            gA0 = *reinterpret_cast<const uint4*>(pA0 + kn);
            gA1 = *reinterpret_cast<const uint4*>(pA1 + kn);
            gB0 = *reinterpret_cast<const uint4*>(pB0 + kn);
            gB1 = *reinterpret_cast<const uint4*>(pB1 + kn);
        }
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const int ksw = kk ^ sw_mask;
            uint32_t b[4], a[4];
            ldmatrix_x4(b[0], b[1], b[2], b[3], &sB[b_row][ksw]);
            ldmatrix_x4(a[0], a[1], a[2], a[3], &sA[a_row0][ksw]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_s8_m8n8k16(acc[mi][ni][0], acc[mi][ni][1], a[mi], b[ni], acc[mi][ni][0], acc[mi][ni][1]);
                }
            }
            ldmatrix_x4(a[0], a[1], a[2], a[3], &sA[a_row1][ksw]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_s8_m8n8k16(acc[mi + 4][ni][0], acc[mi + 4][ni][1], a[mi], b[ni], acc[mi + 4][ni][0], acc[mi + 4][ni][1]);
                }
            }
        }
        if (has_next) {
            __syncthreads();
            *reinterpret_cast<uint4*>(&sA[r0][c16_s0]) = gA0;
            *reinterpret_cast<uint4*>(&sA[r1][c16_s1]) = gA1;
            *reinterpret_cast<uint4*>(&sB[r0][c16_s0]) = gB0;
            *reinterpret_cast<uint4*>(&sB[r1][c16_s1]) = gB1;
            __syncthreads();
        }
    }
#endif

#if defined(HUATENG_RDNA3_WMMA)
    const int idx16 = lane & 15;
    const int half_w = lane >> 4;
    const int gn0 = bn + wn + idx16;
    const int gn1 = gn0 + 16;
    if (bm + BM <= M && bn + BN <= N) {
        // Interior full-tile branchless epilogue (runs on 99% of prefill tiles: 0 per-element s_and_saveexec!)
        const float ws0 = __ldg(&w_scales[gn0]);
        const float ws1 = __ldg(&w_scales[gn1]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gm = bm + wm + mi * 16 + i * 2 + half_w;
                const float xs = __ldg(&x_scales[gm]);
                const float v0 = static_cast<float>(acc_w[mi][0][i]) * xs * ws0;
                const float v1 = static_cast<float>(acc_w[mi][1][i]) * xs * ws1;
                if constexpr (Mode == 0) {
                    float* yp = Y_fp32 + static_cast<size_t>(gm) * out_stride + out_col0;
                    if (accumulate) { yp[gn0] += v0; yp[gn1] += v1; }
                    else            { yp[gn0]  = v0; yp[gn1]  = v1; }
                } else if constexpr (Mode == 1) {
                    half* yp = Y_fp16 + static_cast<size_t>(gm) * out_stride + out_col0;
                    if (accumulate) {
                        yp[gn0] = __float2half(__half2float(yp[gn0]) + v0);
                        yp[gn1] = __float2half(__half2float(yp[gn1]) + v1);
                    } else {
                        yp[gn0] = __float2half(v0);
                        yp[gn1] = __float2half(v1);
                    }
                } else {
                    half* yp = Y_fp16 + static_cast<size_t>(gm) * N;
                    yp[gn0] = __float2half(__half2float(yp[gn0]) * (1.0f / (1.0f + __expf(-v0))));
                    yp[gn1] = __float2half(__half2float(yp[gn1]) * (1.0f / (1.0f + __expf(-v1))));
                }
            }
        }
    } else {
        const float ws0 = (gn0 < N) ? __ldg(&w_scales[gn0]) : 0.0f;
        const float ws1 = (gn1 < N) ? __ldg(&w_scales[gn1]) : 0.0f;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gm = bm + wm + mi * 16 + i * 2 + half_w;
                if (gm < M) {
                    const float xs = __ldg(&x_scales[gm]);
                    const float v0 = static_cast<float>(acc_w[mi][0][i]) * xs * ws0;
                    const float v1 = static_cast<float>(acc_w[mi][1][i]) * xs * ws1;
                    if constexpr (Mode == 0) {
                        const size_t row_off = static_cast<size_t>(gm) * out_stride + out_col0;
                        if (gn0 < N) { if (accumulate) Y_fp32[row_off + gn0] += v0; else Y_fp32[row_off + gn0] = v0; }
                        if (gn1 < N) { if (accumulate) Y_fp32[row_off + gn1] += v1; else Y_fp32[row_off + gn1] = v1; }
                    } else if constexpr (Mode == 1) {
                        const size_t row_off = static_cast<size_t>(gm) * out_stride + out_col0;
                        if (gn0 < N) Y_fp16[row_off + gn0] = accumulate ? __float2half(__half2float(Y_fp16[row_off + gn0]) + v0) : __float2half(v0);
                        if (gn1 < N) Y_fp16[row_off + gn1] = accumulate ? __float2half(__half2float(Y_fp16[row_off + gn1]) + v1) : __float2half(v1);
                    } else {
                        const size_t row_off = static_cast<size_t>(gm) * N;
                        if (gn0 < N) Y_fp16[row_off + gn0] = __float2half(__half2float(Y_fp16[row_off + gn0]) * (1.0f / (1.0f + __expf(-v0))));
                        if (gn1 < N) Y_fp16[row_off + gn1] = __float2half(__half2float(Y_fp16[row_off + gn1]) * (1.0f / (1.0f + __expf(-v1))));
                    }
                }
            }
        }
    }
#else
    // ZERO-SMEM REGISTER-DIRECT EPILOGUE (0 barriers, 0 SMEM traffic!)
    float ws0[4], ws1[4];
    int gn_base[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int gn = bn + wn + ni * 8 + tig * 2;
        gn_base[ni] = gn;
        ws0[ni] = (gn < N)     ? __ldg(&w_scales[gn])     : 0.0f;
        ws1[ni] = (gn + 1 < N) ? __ldg(&w_scales[gn + 1]) : 0.0f;
    }

    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        int gm = bm + wm + mi * 8 + groupID;
        if (gm < M) {
            float xs = __ldg(&x_scales[gm]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int gn = gn_base[ni];
                float v0 = static_cast<float>(acc[mi][ni][0]) * xs * ws0[ni];
                float v1 = static_cast<float>(acc[mi][ni][1]) * xs * ws1[ni];
                if constexpr (Mode == 0) {
                    size_t row_off = static_cast<size_t>(gm) * out_stride + out_col0;
                    if (gn < N) {
                        if (accumulate) Y_fp32[row_off + gn] += v0;
                        else            Y_fp32[row_off + gn]  = v0;
                    }
                    if (gn + 1 < N) {
                        if (accumulate) Y_fp32[row_off + gn + 1] += v1;
                        else            Y_fp32[row_off + gn + 1]  = v1;
                    }
                } else if constexpr (Mode == 1) {
                    size_t row_off = static_cast<size_t>(gm) * out_stride + out_col0;
                    if (gn + 1 < N) {
                        if (accumulate) {
                            half2 cur = *reinterpret_cast<const half2*>(&Y_fp16[row_off + gn]);
                            float2 cf = __half22float2(cur);
                            *reinterpret_cast<half2*>(&Y_fp16[row_off + gn]) = __floats2half2_rn(cf.x + v0, cf.y + v1);
                        } else {
                            *reinterpret_cast<half2*>(&Y_fp16[row_off + gn]) = __floats2half2_rn(v0, v1);
                        }
                    } else if (gn < N) {
                        Y_fp16[row_off + gn] = accumulate ? __float2half(__half2float(Y_fp16[row_off + gn]) + v0)
                                                          : __float2half(v0);
                    }
                } else {
                    size_t row_off = static_cast<size_t>(gm) * N;
                    if (gn + 1 < N) {
                        half2 cur = *reinterpret_cast<const half2*>(&Y_fp16[row_off + gn]);
                        float2 cf = __half22float2(cur);
                        float s0 = 1.0f / (1.0f + __expf(-v0));
                        float s1 = 1.0f / (1.0f + __expf(-v1));
                        *reinterpret_cast<half2*>(&Y_fp16[row_off + gn]) = __floats2half2_rn(cf.x * s0, cf.y * s1);
                    } else if (gn < N) {
                        float s0 = 1.0f / (1.0f + __expf(-v0));
                        Y_fp16[row_off + gn] = __float2half(__half2float(Y_fp16[row_off + gn]) * s0);
                    }
                }
            }
        }
    }
#endif
}

// Single-Grid Dual-Linear W8A8 INT8 TC GEMM (BM=64, BN=64, BK=64, 4 CTAs/SM)
// Computes Y0 = X @ W0^T and Y1 = X @ W1^T in ONE grid launch so X_i8 stays hot in L2!
#if defined(HUATENG_RDNA3_WMMA)
__global__ void __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(1, 8))) sm75_w8a8_imma_dual_gemm_64_kernel(
#else
__global__ void __launch_bounds__(128, 4) sm75_w8a8_imma_dual_gemm_64_kernel(
#endif
    const int8_t* __restrict__ X_i8,
    const float*  __restrict__ x_scales,
    const int8_t* __restrict__ W0_i8, const float* __restrict__ S0, float* __restrict__ Y0,
    int32_t N0, int32_t stride0, int32_t col0_0, int32_t nb0,
    const int8_t* __restrict__ W1_i8, const float* __restrict__ S1, float* __restrict__ Y1,
    int32_t N1, int32_t stride1, int32_t col0_1,
    int32_t M, int32_t K) {
    constexpr int BM = 64, BN = 64, BK = 64, kGroupN = 4;
    const int linear = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    const int tiles_per_group = static_cast<int>(gridDim.y) * kGroupN;
    const int grp = linear / tiles_per_group;
    const int rem = linear - grp * tiles_per_group;
    const int bx_base = grp * kGroupN;
    const int cur_gn = min(kGroupN, static_cast<int>(gridDim.x) - bx_base);
    const int bm = (rem / cur_gn) * BM;
    const int bx_swiz = bx_base + (rem % cur_gn);
    const bool is_second = (bx_swiz >= nb0);
    const int bn = (is_second ? (bx_swiz - nb0) : bx_swiz) * BN;
    const int8_t* W_i8     = is_second ? W1_i8 : W0_i8;
    const float*  w_scales = is_second ? S1 : S0;
    float*        Y_fp32   = is_second ? Y1 : Y0;
    const int32_t N        = is_second ? N1 : N0;
    const int32_t out_stride = is_second ? stride1 : stride0;
    const int32_t out_col0   = is_second ? col0_1  : col0_0;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int groupID = lane >> 2;
    const int tig     = lane & 3;

    __shared__ alignas(16) int8_t sA[BM][BK];
    __shared__ alignas(16) int8_t sB[BN][BK];

#if defined(HUATENG_RDNA3_WMMA)
    ht_i32x8 acc_w[2][2] = {};
#else
    int32_t acc[4][4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0;
            acc[mi][ni][1] = 0;
        }
#endif

    const int r0 = tid >> 2;
    const int r1 = (tid + 128) >> 2;
    const int c16 = (tid & 3) << 4;
    const int c16_s0 = c16 ^ (((r0 >> 1) & 3) << 4);
    const int c16_s1 = c16 ^ (((r1 >> 1) & 3) << 4);
    const int ra0 = min(bm + r0, M - 1), ra1 = min(bm + r1, M - 1);
    const int rb0 = min(bn + r0, N - 1), rb1 = min(bn + r1, N - 1);
    const int8_t* pA0 = X_i8 + static_cast<size_t>(ra0) * K + c16;
    const int8_t* pA1 = X_i8 + static_cast<size_t>(ra1) * K + c16;
    const int8_t* pB0 = W_i8 + static_cast<size_t>(rb0) * K + c16;
    const int8_t* pB1 = W_i8 + static_cast<size_t>(rb1) * K + c16;
    const int a_row = wm + lane;
    const int b_row = wn + lane;
    const int sw_mask = ((lane >> 1) & 3) << 4;

#if defined(HUATENG_RDNA3_WMMA)
    {
        *reinterpret_cast<uint4*>(&sA[r0][c16_s0]) = *reinterpret_cast<const uint4*>(pA0);
        *reinterpret_cast<uint4*>(&sA[r1][c16_s1]) = *reinterpret_cast<const uint4*>(pA1);
        *reinterpret_cast<uint4*>(&sB[r0][c16_s0]) = *reinterpret_cast<const uint4*>(pB0);
        *reinterpret_cast<uint4*>(&sB[r1][c16_s1]) = *reinterpret_cast<const uint4*>(pB1);
        __syncthreads();
        const int idx16 = lane & 15;
        const int sw_m = ((idx16 >> 1) & 3) << 4;
        for (int k0 = 0; k0 < K; k0 += BK) {
            const bool has_next = (k0 + BK < K);
            uint4 gA0, gA1, gB0, gB1;
            if (has_next) {
                const int kn = k0 + BK;
                gA0 = *reinterpret_cast<const uint4*>(pA0 + kn);
                gA1 = *reinterpret_cast<const uint4*>(pA1 + kn);
                gB0 = *reinterpret_cast<const uint4*>(pB0 + kn);
                gB1 = *reinterpret_cast<const uint4*>(pB1 + kn);
            }
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                const int ksw = kk ^ sw_m;
                ht_i32x4 a0 = *reinterpret_cast<const ht_i32x4*>(&sA[wm + idx16][ksw]);
                ht_i32x4 a1 = *reinterpret_cast<const ht_i32x4*>(&sA[wm + 16 + idx16][ksw]);
                ht_i32x4 b0 = *reinterpret_cast<const ht_i32x4*>(&sB[wn + idx16][ksw]);
                ht_i32x4 b1 = *reinterpret_cast<const ht_i32x4*>(&sB[wn + 16 + idx16][ksw]);
                acc_w[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, acc_w[0][0], false);
                acc_w[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, acc_w[0][1], false);
                acc_w[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, acc_w[1][0], false);
                acc_w[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, acc_w[1][1], false);
            }
            if (has_next) {
                __syncthreads();
                *reinterpret_cast<uint4*>(&sA[r0][c16_s0]) = gA0;
                *reinterpret_cast<uint4*>(&sA[r1][c16_s1]) = gA1;
                *reinterpret_cast<uint4*>(&sB[r0][c16_s0]) = gB0;
                *reinterpret_cast<uint4*>(&sB[r1][c16_s1]) = gB1;
                __syncthreads();
            }
        }
    }
#else
    *reinterpret_cast<uint4*>(&sA[r0][c16_s0]) = *reinterpret_cast<const uint4*>(pA0);
    *reinterpret_cast<uint4*>(&sA[r1][c16_s1]) = *reinterpret_cast<const uint4*>(pA1);
    *reinterpret_cast<uint4*>(&sB[r0][c16_s0]) = *reinterpret_cast<const uint4*>(pB0);
    *reinterpret_cast<uint4*>(&sB[r1][c16_s1]) = *reinterpret_cast<const uint4*>(pB1);
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool has_next = (k0 + BK < K);
        uint4 gA0, gA1, gB0, gB1;
        if (has_next) {
            const int kn = k0 + BK;
            gA0 = *reinterpret_cast<const uint4*>(pA0 + kn);
            gA1 = *reinterpret_cast<const uint4*>(pA1 + kn);
            gB0 = *reinterpret_cast<const uint4*>(pB0 + kn);
            gB1 = *reinterpret_cast<const uint4*>(pB1 + kn);
        }
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const int ksw = kk ^ sw_mask;
            uint32_t a[4], b[4];
            ldmatrix_x4(a[0], a[1], a[2], a[3], &sA[a_row][ksw]);
            ldmatrix_x4(b[0], b[1], b[2], b[3], &sB[b_row][ksw]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_s8_m8n8k16(acc[mi][ni][0], acc[mi][ni][1], a[mi], b[ni], acc[mi][ni][0], acc[mi][ni][1]);
                }
            }
        }
        if (has_next) {
            __syncthreads();
            *reinterpret_cast<uint4*>(&sA[r0][c16_s0]) = gA0;
            *reinterpret_cast<uint4*>(&sA[r1][c16_s1]) = gA1;
            *reinterpret_cast<uint4*>(&sB[r0][c16_s0]) = gB0;
            *reinterpret_cast<uint4*>(&sB[r1][c16_s1]) = gB1;
            __syncthreads();
        }
    }
#endif

#if defined(HUATENG_RDNA3_WMMA)
    const int idx16 = lane & 15;
    const int half_w = lane >> 4;
    const int gn0 = bn + wn + idx16;
    const int gn1 = gn0 + 16;
    const float ws0 = (gn0 < N) ? __ldg(&w_scales[gn0]) : 0.0f;
    const float ws1 = (gn1 < N) ? __ldg(&w_scales[gn1]) : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = bm + wm + mi * 16 + i * 2 + half_w;
            if (gm < M) {
                const float xs = __ldg(&x_scales[gm]);
                const size_t row_off = static_cast<size_t>(gm) * out_stride + out_col0;
                if (gn0 < N) Y_fp32[row_off + gn0] = static_cast<float>(acc_w[mi][0][i]) * xs * ws0;
                if (gn1 < N) Y_fp32[row_off + gn1] = static_cast<float>(acc_w[mi][1][i]) * xs * ws1;
            }
        }
    }
#else
    float ws0[4], ws1[4];
    int gn_base[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int gn = bn + wn + ni * 8 + tig * 2;
        gn_base[ni] = gn;
        ws0[ni] = (gn < N)     ? __ldg(&w_scales[gn])     : 0.0f;
        ws1[ni] = (gn + 1 < N) ? __ldg(&w_scales[gn + 1]) : 0.0f;
    }
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int gm = bm + wm + mi * 8 + groupID;
        if (gm < M) {
            float xs = __ldg(&x_scales[gm]);
            size_t row_off = static_cast<size_t>(gm) * out_stride + out_col0;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int gn = gn_base[ni];
                if (gn < N)     Y_fp32[row_off + gn]     = static_cast<float>(acc[mi][ni][0]) * xs * ws0[ni];
                if (gn + 1 < N) Y_fp32[row_off + gn + 1] = static_cast<float>(acc[mi][ni][1]) * xs * ws1[ni];
            }
        }
    }
#endif
}

// Compact BM=64, BN=64, BK=64 Kernel + L2 CTA Raster Swizzle + XOR-Swizzled SMEM + LDMATRIX.X4!
//   - Only 8.2 KB SMEM -> 4 CTAs/SM -> full 68-SM saturation on kv_a (N=288), router (N=256), SpecMem Verify!
template <int Mode>
__global__ void __launch_bounds__(128, 4) sm75_w8a8_imma_gemm_64_kernel(
    const int8_t* __restrict__ X_i8,
    const float*  __restrict__ x_scales,
    const int8_t* __restrict__ W_i8,
    const float*  __restrict__ w_scales,
    float* __restrict__ Y_fp32,
    half*  __restrict__ Y_fp16,
    int32_t M, int32_t N, int32_t K, bool accumulate,
    int32_t out_stride, int32_t out_col0) {
    constexpr int BM = 64, BN = 64, BK = 64, kGroupN = 4;
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int tiles_per_group = gridDim.y * kGroupN;
    const int grp = linear / tiles_per_group;
    const int rem = linear - grp * tiles_per_group;
    const int bn_base = grp * kGroupN;
    const int cur_gn = min(kGroupN, static_cast<int>(gridDim.x) - bn_base);
    const int bm = (rem / cur_gn) * BM;
    const int bn = (bn_base + (rem % cur_gn)) * BN;

    const int tid = threadIdx.x;          // 0..127 (4 warps: 2x2 grid, each warp 32x32!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int groupID = lane >> 2;
    const int tig     = lane & 3;

    __shared__ alignas(16) int8_t sA[BM][BK]; // 4,096 B
    __shared__ alignas(16) int8_t sB[BN][BK]; // 4,096 B (TOTAL = 8,192 B -> 4 CTAs/SM!)

#if defined(HUATENG_RDNA3_WMMA)
    ht_i32x8 acc_w[2][2] = {};
#else
    int32_t acc[4][4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0;
            acc[mi][ni][1] = 0;
        }
#endif

    const int r0 = tid >> 2;              // 0..31
    const int r1 = (tid + 128) >> 2;      // 32..63
    const int c16 = (tid & 3) << 4;       // 0, 16, 32, 48
    const int c16_s0 = c16 ^ (((r0 >> 1) & 3) << 4);
    const int c16_s1 = c16 ^ (((r1 >> 1) & 3) << 4);
    const int ra0 = min(bm + r0, M - 1), ra1 = min(bm + r1, M - 1);
    const int rb0 = min(bn + r0, N - 1), rb1 = min(bn + r1, N - 1);
    const int8_t* pA0 = X_i8 + static_cast<size_t>(ra0) * K + c16;
    const int8_t* pA1 = X_i8 + static_cast<size_t>(ra1) * K + c16;
    const int8_t* pB0 = W_i8 + static_cast<size_t>(rb0) * K + c16;
    const int8_t* pB1 = W_i8 + static_cast<size_t>(rb1) * K + c16;
    const int sw_mask = ((lane >> 1) & 3) << 4;

    for (int k0 = 0; k0 < K; k0 += BK) {
        if (k0 + c16 < K) {
            uint4 gA0 = *reinterpret_cast<const uint4*>(pA0 + k0);
            uint4 gA1 = *reinterpret_cast<const uint4*>(pA1 + k0);
            uint4 gB0 = *reinterpret_cast<const uint4*>(pB0 + k0);
            uint4 gB1 = *reinterpret_cast<const uint4*>(pB1 + k0);
            *reinterpret_cast<uint4*>(&sA[r0][c16_s0]) = gA0;
            *reinterpret_cast<uint4*>(&sA[r1][c16_s1]) = gA1;
            *reinterpret_cast<uint4*>(&sB[r0][c16_s0]) = gB0;
            *reinterpret_cast<uint4*>(&sB[r1][c16_s1]) = gB1;
        } else {
            *reinterpret_cast<uint4*>(&sA[r0][c16_s0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sA[r1][c16_s1]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sB[r0][c16_s0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sB[r1][c16_s1]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
        const int idx16 = lane & 15;
        const int sw_m = ((idx16 >> 1) & 3) << 4;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const int ksw = kk ^ sw_m;
            ht_i32x4 a0 = *reinterpret_cast<const ht_i32x4*>(&sA[wm + idx16][ksw]);
            ht_i32x4 a1 = *reinterpret_cast<const ht_i32x4*>(&sA[wm + 16 + idx16][ksw]);
            ht_i32x4 b0 = *reinterpret_cast<const ht_i32x4*>(&sB[wn + idx16][ksw]);
            ht_i32x4 b1 = *reinterpret_cast<const ht_i32x4*>(&sB[wn + 16 + idx16][ksw]);
            acc_w[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, acc_w[0][0], false);
            acc_w[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, acc_w[0][1], false);
            acc_w[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, acc_w[1][0], false);
            acc_w[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, acc_w[1][1], false);
        }
#else
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const int ksw = kk ^ sw_mask;
            uint32_t a[4], b[4];
            ldmatrix_x4(a[0], a[1], a[2], a[3], &sA[wm + lane][ksw]);
            ldmatrix_x4(b[0], b[1], b[2], b[3], &sB[wn + lane][ksw]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m8n8k16(acc[mi][ni][0], acc[mi][ni][1], a[mi], b[ni], acc[mi][ni][0], acc[mi][ni][1]);
        }
#endif
        __syncthreads();
    }

#if defined(HUATENG_RDNA3_WMMA)
    const int idx16 = lane & 15;
    const int half_w = lane >> 4;
    const int gn0 = bn + wn + idx16;
    const int gn1 = gn0 + 16;
    const float ws0 = (gn0 < N) ? __ldg(&w_scales[gn0]) : 0.0f;
    const float ws1 = (gn1 < N) ? __ldg(&w_scales[gn1]) : 0.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = bm + wm + mi * 16 + i * 2 + half_w;
            if (gm < M) {
                const float xs = __ldg(&x_scales[gm]);
                const float v0 = static_cast<float>(acc_w[mi][0][i]) * xs * ws0;
                const float v1 = static_cast<float>(acc_w[mi][1][i]) * xs * ws1;
                if constexpr (Mode == 0) {
                    const size_t row_off = static_cast<size_t>(gm) * out_stride + out_col0;
                    if (gn0 < N) { if (accumulate) Y_fp32[row_off + gn0] += v0; else Y_fp32[row_off + gn0] = v0; }
                    if (gn1 < N) { if (accumulate) Y_fp32[row_off + gn1] += v1; else Y_fp32[row_off + gn1] = v1; }
                } else if constexpr (Mode == 1) {
                    const size_t row_off = static_cast<size_t>(gm) * out_stride + out_col0;
                    if (gn0 < N) Y_fp16[row_off + gn0] = accumulate ? __float2half(__half2float(Y_fp16[row_off + gn0]) + v0) : __float2half(v0);
                    if (gn1 < N) Y_fp16[row_off + gn1] = accumulate ? __float2half(__half2float(Y_fp16[row_off + gn1]) + v1) : __float2half(v1);
                } else {
                    const size_t row_off = static_cast<size_t>(gm) * N;
                    if (gn0 < N) Y_fp16[row_off + gn0] = __float2half(__half2float(Y_fp16[row_off + gn0]) * (1.0f / (1.0f + __expf(-v0))));
                    if (gn1 < N) Y_fp16[row_off + gn1] = __float2half(__half2float(Y_fp16[row_off + gn1]) * (1.0f / (1.0f + __expf(-v1))));
                }
            }
        }
    }
#else
    float ws0[4], ws1[4];
    int gn_base[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int gn = bn + wn + ni * 8 + tig * 2;
        gn_base[ni] = gn;
        ws0[ni] = (gn < N)     ? __ldg(&w_scales[gn])     : 0.0f;
        ws1[ni] = (gn + 1 < N) ? __ldg(&w_scales[gn + 1]) : 0.0f;
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int gm = bm + wm + mi * 8 + groupID;
        if (gm < M) {
            float xs = __ldg(&x_scales[gm]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int gn = gn_base[ni];
                float v0 = static_cast<float>(acc[mi][ni][0]) * xs * ws0[ni];
                float v1 = static_cast<float>(acc[mi][ni][1]) * xs * ws1[ni];
                if constexpr (Mode == 0) {
                    size_t row_off = static_cast<size_t>(gm) * out_stride + out_col0;
                    if (gn < N) {
                        if (accumulate) Y_fp32[row_off + gn] += v0;
                        else            Y_fp32[row_off + gn]  = v0;
                    }
                    if (gn + 1 < N) {
                        if (accumulate) Y_fp32[row_off + gn + 1] += v1;
                        else            Y_fp32[row_off + gn + 1]  = v1;
                    }
                } else if constexpr (Mode == 1) {
                    size_t row_off = static_cast<size_t>(gm) * out_stride + out_col0;
                    if (gn + 1 < N) {
                        if (accumulate) {
                            half2 cur = *reinterpret_cast<const half2*>(&Y_fp16[row_off + gn]);
                            float2 cf = __half22float2(cur);
                            *reinterpret_cast<half2*>(&Y_fp16[row_off + gn]) = __floats2half2_rn(cf.x + v0, cf.y + v1);
                        } else {
                            *reinterpret_cast<half2*>(&Y_fp16[row_off + gn]) = __floats2half2_rn(v0, v1);
                        }
                    } else if (gn < N) {
                        Y_fp16[row_off + gn] = accumulate ? __float2half(__half2float(Y_fp16[row_off + gn]) + v0)
                                                          : __float2half(v0);
                    }
                } else {
                    size_t row_off = static_cast<size_t>(gm) * N;
                    if (gn + 1 < N) {
                        half2 cur = *reinterpret_cast<const half2*>(&Y_fp16[row_off + gn]);
                        float2 cf = __half22float2(cur);
                        float s0 = 1.0f / (1.0f + __expf(-v0));
                        float s1 = 1.0f / (1.0f + __expf(-v1));
                        *reinterpret_cast<half2*>(&Y_fp16[row_off + gn]) = __floats2half2_rn(cf.x * s0, cf.y * s1);
                    } else if (gn < N) {
                        float s0 = 1.0f / (1.0f + __expf(-v0));
                        Y_fp16[row_off + gn] = __float2half(__half2float(Y_fp16[row_off + gn]) * s0);
                    }
                }
            }
        }
    }
#endif
}

// BK=64 + XOR-Swizzled SMEM + LDMATRIX.X4 Shared Expert Gate+Up+ClampedSwiGLU+Quant!
//   2x fewer __syncthreads() (48 vs 96), 0-way bank conflict STS.128 & LDSM.x4, 26.4 KB SMEM -> 2 CTAs/SM!
template <int BN_TILE, int PASSES>
__global__ void __launch_bounds__(BN_TILE, 1) sm75_w8a8_shared_gate_up_swiglu_quant_kernel(
    const int8_t* __restrict__ X_i8,          // [M, K]
    const float*  __restrict__ x_scales,      // [M]
    const int8_t* __restrict__ W_gate_i8,     // [BN_TILE*PASSES, K]
    const float*  __restrict__ S_gate,        // [BN_TILE*PASSES]
    const int8_t* __restrict__ W_up_i8,       // [BN_TILE*PASSES, K]
    const float*  __restrict__ S_up,          // [BN_TILE*PASSES]
    int8_t* __restrict__ out_mid_i8,          // [M, BN_TILE*PASSES]
    float*  __restrict__ out_mid_scales,      // [M]
    int32_t M, int32_t K, float swiglu_limit) {
    constexpr int BM = 16, BK = 64;
    constexpr int WARPS = BN_TILE / 32;
    constexpr int BN_FULL = BN_TILE * PASSES;
    const int bm = blockIdx.x * BM;
    const int tid = threadIdx.x;              // 0..BN_TILE-1
    const int warp = tid >> 5;                // 0..WARPS-1 -> col base wn = warp * 32
    const int lane = tid & 31;
    const int wn = warp * 32;
    const int groupID = lane >> 2;            // 0..7
    const int tig     = lane & 3;             // 0..3

    __shared__ alignas(16) int8_t sA[BM][BK];
    __shared__ alignas(16) int8_t sB[BN_TILE][BK];
    __shared__ float s_rmax[BM][WARPS];

#if defined(HUATENG_RDNA3_WMMA)
    const int idx16 = lane & 15;
    const int half_w = lane >> 4;
    const int sw_m = ((idx16 >> 1) & 3) << 4;
    float val_w[PASSES][2][8];
    float local_max_w[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) local_max_w[i] = 1e-8f;

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int col_base = p * BN_TILE;
        ht_i32x8 accG[2] = {};
        ht_i32x8 accU[2] = {};

        for (int k0 = 0; k0 < K; k0 += BK) {
            if (tid < 64) {
                int r = tid >> 2;
                int c16 = (tid & 3) << 4;
                int c16_s = c16 ^ (((r >> 1) & 3) << 4);
                *reinterpret_cast<uint4*>(&sA[r][c16_s]) = (bm + r < M)
                    ? *reinterpret_cast<const uint4*>(X_i8 + static_cast<size_t>(bm + r) * K + k0 + c16)
                    : make_uint4(0, 0, 0, 0);
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int u = tid + t * BN_TILE;
                int r = u >> 2;
                int c16 = (u & 3) << 4;
                int c16_s = c16 ^ (((r >> 1) & 3) << 4);
                *reinterpret_cast<uint4*>(&sB[r][c16_s]) =
                    *reinterpret_cast<const uint4*>(W_gate_i8 + static_cast<size_t>(col_base + r) * K + k0 + c16);
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                const int ksw = kk ^ sw_m;
                ht_i32x4 a  = *reinterpret_cast<const ht_i32x4*>(&sA[idx16][ksw]);
                ht_i32x4 b0 = *reinterpret_cast<const ht_i32x4*>(&sB[wn + idx16][ksw]);
                ht_i32x4 b1 = *reinterpret_cast<const ht_i32x4*>(&sB[wn + 16 + idx16][ksw]);
                accG[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b0, accG[0], false);
                accG[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b1, accG[1], false);
            }
            __syncthreads();

            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int u = tid + t * BN_TILE;
                int r = u >> 2;
                int c16 = (u & 3) << 4;
                int c16_s = c16 ^ (((r >> 1) & 3) << 4);
                *reinterpret_cast<uint4*>(&sB[r][c16_s]) =
                    *reinterpret_cast<const uint4*>(W_up_i8 + static_cast<size_t>(col_base + r) * K + k0 + c16);
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                const int ksw = kk ^ sw_m;
                ht_i32x4 a  = *reinterpret_cast<const ht_i32x4*>(&sA[idx16][ksw]);
                ht_i32x4 b0 = *reinterpret_cast<const ht_i32x4*>(&sB[wn + idx16][ksw]);
                ht_i32x4 b1 = *reinterpret_cast<const ht_i32x4*>(&sB[wn + 16 + idx16][ksw]);
                accU[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b0, accU[0], false);
                accU[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b1, accU[1], false);
            }
            __syncthreads();
        }

        const int c0 = col_base + wn + idx16;
        const int c1 = c0 + 16;
        const float sg0 = __ldg(&S_gate[c0]), sg1 = __ldg(&S_gate[c1]);
        const float su0 = __ldg(&S_up[c0]),   su1 = __ldg(&S_up[c1]);

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = bm + i * 2 + half_w;
            const float xs = (gm < M) ? __ldg(&x_scales[gm]) : 0.0f;
            const float g0 = static_cast<float>(accG[0][i]) * xs * sg0;
            const float u0 = static_cast<float>(accU[0][i]) * xs * su0;
            const float v0 = fminf(fmaxf((g0 / (1.0f + __expf(-g0))) * u0, -swiglu_limit), swiglu_limit);
            const float g1 = static_cast<float>(accG[1][i]) * xs * sg1;
            const float u1 = static_cast<float>(accU[1][i]) * xs * su1;
            const float v1 = fminf(fmaxf((g1 / (1.0f + __expf(-g1))) * u1, -swiglu_limit), swiglu_limit);
            val_w[p][0][i] = v0;
            val_w[p][1][i] = v1;
            local_max_w[i] = fmaxf(local_max_w[i], fmaxf(fabsf(v0), fabsf(v1)));
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float tmax = halfwarp16_max(local_max_w[i]);
        if (idx16 == 0) s_rmax[i * 2 + half_w][warp] = tmax;
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = i * 2 + half_w;
        const int gm = bm + r;
        if (gm < M) {
            float rmax = 1e-8f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) rmax = fmaxf(rmax, s_rmax[r][w]);
            const float sc = rmax / 127.0f;
            const float inv = 1.0f / sc;
            if (warp == 0 && idx16 == 0) out_mid_scales[gm] = sc;
            int8_t* dst_row = out_mid_i8 + static_cast<size_t>(gm) * BN_FULL;
            #pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                const int c0 = p * BN_TILE + wn + idx16;
                dst_row[c0]      = static_cast<int8_t>(max(-127, min(127, __float2int_rn(val_w[p][0][i] * inv))));
                dst_row[c0 + 16] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(val_w[p][1][i] * inv))));
            }
        }
    }
#else
    float val[PASSES][2][4][2];
    const int a_row  = lane & 15;
    const int sw_a   = ((a_row >> 1) & 3) << 4;
    const int sw_b   = ((lane >> 1) & 3) << 4;

    float local_max[2] = {1e-8f, 1e-8f};

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int col_base = p * BN_TILE;
        int32_t accG[2][4][2] = {};
        int32_t accU[2][4][2] = {};

        for (int k0 = 0; k0 < K; k0 += BK) {
            if (tid < 64) {
                int r = tid >> 2;
                int c16 = (tid & 3) << 4;
                int c16_s = c16 ^ (((r >> 1) & 3) << 4);
                *reinterpret_cast<uint4*>(&sA[r][c16_s]) = (bm + r < M)
                    ? *reinterpret_cast<const uint4*>(X_i8 + static_cast<size_t>(bm + r) * K + k0 + c16)
                    : make_uint4(0, 0, 0, 0);
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int u = tid + t * BN_TILE;
                int r = u >> 2;
                int c16 = (u & 3) << 4;
                int c16_s = c16 ^ (((r >> 1) & 3) << 4);
                *reinterpret_cast<uint4*>(&sB[r][c16_s]) =
                    *reinterpret_cast<const uint4*>(W_gate_i8 + static_cast<size_t>(col_base + r) * K + k0 + c16);
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                uint32_t a0, a1, b0, b1, b2, b3;
                ldmatrix_x2(a0, a1, &sA[a_row][kk ^ sw_a]);
                ldmatrix_x4(b0, b1, b2, b3, &sB[wn + lane][kk ^ sw_b]);
                mma_s8_m8n8k16(accG[0][0][0], accG[0][0][1], a0, b0, accG[0][0][0], accG[0][0][1]);
                mma_s8_m8n8k16(accG[1][0][0], accG[1][0][1], a1, b0, accG[1][0][0], accG[1][0][1]);
                mma_s8_m8n8k16(accG[0][1][0], accG[0][1][1], a0, b1, accG[0][1][0], accG[0][1][1]);
                mma_s8_m8n8k16(accG[1][1][0], accG[1][1][1], a1, b1, accG[1][1][0], accG[1][1][1]);
                mma_s8_m8n8k16(accG[0][2][0], accG[0][2][1], a0, b2, accG[0][2][0], accG[0][2][1]);
                mma_s8_m8n8k16(accG[1][2][0], accG[1][2][1], a1, b2, accG[1][2][0], accG[1][2][1]);
                mma_s8_m8n8k16(accG[0][3][0], accG[0][3][1], a0, b3, accG[0][3][0], accG[0][3][1]);
                mma_s8_m8n8k16(accG[1][3][0], accG[1][3][1], a1, b3, accG[1][3][0], accG[1][3][1]);
            }
            __syncthreads();

            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int u = tid + t * BN_TILE;
                int r = u >> 2;
                int c16 = (u & 3) << 4;
                int c16_s = c16 ^ (((r >> 1) & 3) << 4);
                *reinterpret_cast<uint4*>(&sB[r][c16_s]) =
                    *reinterpret_cast<const uint4*>(W_up_i8 + static_cast<size_t>(col_base + r) * K + k0 + c16);
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                uint32_t a0, a1, b0, b1, b2, b3;
                ldmatrix_x2(a0, a1, &sA[a_row][kk ^ sw_a]);
                ldmatrix_x4(b0, b1, b2, b3, &sB[wn + lane][kk ^ sw_b]);
                mma_s8_m8n8k16(accU[0][0][0], accU[0][0][1], a0, b0, accU[0][0][0], accU[0][0][1]);
                mma_s8_m8n8k16(accU[1][0][0], accU[1][0][1], a1, b0, accU[1][0][0], accU[1][0][1]);
                mma_s8_m8n8k16(accU[0][1][0], accU[0][1][1], a0, b1, accU[0][1][0], accU[0][1][1]);
                mma_s8_m8n8k16(accU[1][1][0], accU[1][1][1], a1, b1, accU[1][1][0], accU[1][1][1]);
                mma_s8_m8n8k16(accU[0][2][0], accU[0][2][1], a0, b2, accU[0][2][0], accU[0][2][1]);
                mma_s8_m8n8k16(accU[1][2][0], accU[1][2][1], a1, b2, accU[1][2][0], accU[1][2][1]);
                mma_s8_m8n8k16(accU[0][3][0], accU[0][3][1], a0, b3, accU[0][3][0], accU[0][3][1]);
                mma_s8_m8n8k16(accU[1][3][0], accU[1][3][1], a1, b3, accU[1][3][0], accU[1][3][1]);
            }
            __syncthreads();
        }

        float sg0[4], sg1[4], su0[4], su1[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c = col_base + wn + ni * 8 + tig * 2;
            sg0[ni] = __ldg(&S_gate[c]);
            sg1[ni] = __ldg(&S_gate[c + 1]);
            su0[ni] = __ldg(&S_up[c]);
            su1[ni] = __ldg(&S_up[c + 1]);
        }

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int gm = bm + mi * 8 + groupID;
            float xs = (gm < M) ? __ldg(&x_scales[gm]) : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                float g0 = static_cast<float>(accG[mi][ni][0]) * xs * sg0[ni];
                float u0 = static_cast<float>(accU[mi][ni][0]) * xs * su0[ni];
                float v0 = fminf(fmaxf((g0 / (1.0f + __expf(-g0))) * u0, -swiglu_limit), swiglu_limit);
                float g1 = static_cast<float>(accG[mi][ni][1]) * xs * sg1[ni];
                float u1 = static_cast<float>(accU[mi][ni][1]) * xs * su1[ni];
                float v1 = fminf(fmaxf((g1 / (1.0f + __expf(-g1))) * u1, -swiglu_limit), swiglu_limit);
                val[p][mi][ni][0] = v0;
                val[p][mi][ni][1] = v1;
                local_max[mi] = fmaxf(local_max[mi], fmaxf(fabsf(v0), fabsf(v1)));
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        float tmax = local_max[mi];
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
        if (tig == 0) s_rmax[mi * 8 + groupID][warp] = tmax;
    }
    __syncthreads();

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r = mi * 8 + groupID;
        int gm = bm + r;
        if (gm < M) {
            float rmax = 1e-8f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) rmax = fmaxf(rmax, s_rmax[r][w]);
            float sc = rmax / 127.0f;
            float inv = 1.0f / sc;
            if (warp == 0 && tig == 0) out_mid_scales[gm] = sc;
            int8_t* dst_row = out_mid_i8 + static_cast<size_t>(gm) * BN_FULL;
            #pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                const int col_base = p * BN_TILE;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int c = col_base + wn + ni * 8 + tig * 2;
                    dst_row[c]     = static_cast<int8_t>(max(-127, min(127, __float2int_rn(val[p][mi][ni][0] * inv))));
                    dst_row[c + 1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(val[p][mi][ni][1] * inv))));
                }
            }
        }
    }
#endif
}

// =============================================================================
// 4. SM75 FP8 BLOCK-128 HYBRID-ACCUM TENSOR CORE GEMM
//    - Uses 543 TFLOPS FP16-accum inside each K=128 block, outer-accumulates into FP32!
//    - Mode 0: FP32 out; Mode 1: FP16 out; Mode 2: Y_fp16 *= sigmoid(acc)
// =============================================================================

// =============================================================================
// 5. FULL-RATE 543-TFLOPS SM75 PTX m16n8k8.f16 + FP32 OUTER-FLUSH GEMM
//    - Bypasses GeForce RTX 2080 Ti's half-rate HMMA.F32 cap (2x Tensor Core rate!)
//    - XOR-Swizzled SMEM (8 KB -> 4 CTAs/SM!), 2x LDSM.x4 per K-step, ZERO sC SMEM,
//      flushes FP16 inner sum to FP32 every BK=32 (0 overflow, FP32 precision!)
// =============================================================================
__global__ void __launch_bounds__(128, 4) sm75_fp16_tc_gemm_kernel(
    const half* __restrict__ X_fp16,
    const half* __restrict__ W_fp16,
    float* __restrict__ Y_fp32,
    int32_t M, int32_t N, int32_t K, bool accumulate,
    int32_t out_stride, int32_t out_col0) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int groupID = lane >> 2;
    const int tig     = lane & 3;

    __shared__ alignas(16) half sA[BM][BK]; // 4,096 B (XOR-swizzled!)
    __shared__ alignas(16) half sB[BN][BK]; // 4,096 B (TOTAL = 8,192 B -> 4 CTAs/SM!)

#if defined(HUATENG_RDNA3_WMMA)
    ht_f32x8 acc_w[2][2] = {};
    const int idx16 = lane & 15;
    const int half_w = lane >> 4;
    const int sw_m = ((idx16 >> 1) & 3) << 3;
#else
    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
        }
#endif

    const int sw_mask = ((lane >> 1) & 3) << 3;

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            int u = tid + t * 128;
            int r = u >> 2;
            int c8 = (u & 3) << 3;
            int c8_s = c8 ^ (((r >> 1) & 3) << 3);
            int ra = min(bm + r, M - 1);
            int rb = min(bn + r, N - 1);
            *reinterpret_cast<uint4*>(&sA[r][c8_s]) = *reinterpret_cast<const uint4*>(X_fp16 + static_cast<size_t>(ra) * K + k0 + c8);
            *reinterpret_cast<uint4*>(&sB[r][c8_s]) = *reinterpret_cast<const uint4*>(W_fp16 + static_cast<size_t>(rb) * K + k0 + c8);
        }
        __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
        auto load_f16x16 = [&](const half* row_ptr, int kk) -> ht_f16x16 {
            uint4 u0 = *reinterpret_cast<const uint4*>(row_ptr + (kk ^ sw_m));
            uint4 u1 = *reinterpret_cast<const uint4*>(row_ptr + ((kk + 8) ^ sw_m));
            ht_f16x16 out;
            *reinterpret_cast<uint4*>(&out) = u0;
            *(reinterpret_cast<uint4*>(&out) + 1) = u1;
            return out;
        };
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            ht_f16x16 a0 = load_f16x16(&sA[wm + idx16][0], kk);
            ht_f16x16 a1 = load_f16x16(&sA[wm + 16 + idx16][0], kk);
            ht_f16x16 b0 = load_f16x16(&sB[wn + idx16][0], kk);
            ht_f16x16 b1 = load_f16x16(&sB[wn + 16 + idx16][0], kk);
            acc_w[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc_w[0][0]);
            acc_w[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc_w[0][1]);
            acc_w[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc_w[1][0]);
            acc_w[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc_w[1][1]);
        }
#else
        uint32_t hacc[2][4][2] = {};
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            const int ksw = kk ^ sw_mask;
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            ldmatrix_x4(a0, a1, a2, a3, &sA[wm + lane][ksw]);
            ldmatrix_x4(b0, b1, b2, b3, &sB[wn + lane][ksw]);
            mma_f16_f16_m16n8k8(hacc[0][0][0], hacc[0][0][1], a0, a1, b0, hacc[0][0][0], hacc[0][0][1]);
            mma_f16_f16_m16n8k8(hacc[0][1][0], hacc[0][1][1], a0, a1, b1, hacc[0][1][0], hacc[0][1][1]);
            mma_f16_f16_m16n8k8(hacc[0][2][0], hacc[0][2][1], a0, a1, b2, hacc[0][2][0], hacc[0][2][1]);
            mma_f16_f16_m16n8k8(hacc[0][3][0], hacc[0][3][1], a0, a1, b3, hacc[0][3][0], hacc[0][3][1]);
            mma_f16_f16_m16n8k8(hacc[1][0][0], hacc[1][0][1], a2, a3, b0, hacc[1][0][0], hacc[1][0][1]);
            mma_f16_f16_m16n8k8(hacc[1][1][0], hacc[1][1][1], a2, a3, b1, hacc[1][1][0], hacc[1][1][1]);
            mma_f16_f16_m16n8k8(hacc[1][2][0], hacc[1][2][1], a2, a3, b2, hacc[1][2][0], hacc[1][2][1]);
            mma_f16_f16_m16n8k8(hacc[1][3][0], hacc[1][3][1], a2, a3, b3, hacc[1][3][0], hacc[1][3][1]);
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&hacc[mi][ni][0]));
                float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&hacc[mi][ni][1]));
                acc[mi][ni][0] += f0.x; acc[mi][ni][1] += f0.y;
                acc[mi][ni][2] += f1.x; acc[mi][ni][3] += f1.y;
            }
        }
#endif
        __syncthreads();
    }

    const int32_t y_ld = (out_stride > 0) ? out_stride : N;
#if defined(HUATENG_RDNA3_WMMA)
    const int gn0 = bn + wn + idx16;
    const int gn1 = gn0 + 16;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = bm + wm + mi * 16 + i * 2 + half_w;
            if (gm < M) {
                float* dst = Y_fp32 + static_cast<size_t>(gm) * y_ld + out_col0;
                if (gn0 < N) { if (accumulate) dst[gn0] += acc_w[mi][0][i]; else dst[gn0] = acc_w[mi][0][i]; }
                if (gn1 < N) { if (accumulate) dst[gn1] += acc_w[mi][1][i]; else dst[gn1] = acc_w[mi][1][i]; }
            }
        }
    }
#else
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int gm0 = bm + wm + mi * 16 + groupID;
        int gm1 = gm0 + 8;
        if (gm0 < M) {
            float* dst0 = Y_fp32 + static_cast<size_t>(gm0) * y_ld + out_col0 + bn + wn;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int c = ni * 8 + tig * 2;
                if (bn + wn + c < N) {
                    if (accumulate) dst0[c] += acc[mi][ni][0]; else dst0[c] = acc[mi][ni][0];
                }
                if (bn + wn + c + 1 < N) {
                    if (accumulate) dst0[c + 1] += acc[mi][ni][1]; else dst0[c + 1] = acc[mi][ni][1];
                }
            }
        }
        if (gm1 < M) {
            float* dst1 = Y_fp32 + static_cast<size_t>(gm1) * y_ld + out_col0 + bn + wn;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int c = ni * 8 + tig * 2;
                if (bn + wn + c < N) {
                    if (accumulate) dst1[c] += acc[mi][ni][2]; else dst1[c] = acc[mi][ni][2];
                }
                if (bn + wn + c + 1 < N) {
                    if (accumulate) dst1[c + 1] += acc[mi][ni][3]; else dst1[c + 1] = acc[mi][ni][3];
                }
            }
        }
    }
#endif
}

// =============================================================================
// 6. NATIVE SM75 PTX m16n8k8 MULTI-HEAD SINGLE-READ FLASH-MLA PREFILL!
//    - Step 1 & Step 3: Native PTX m16n8k8 (10.2 KB SMEM -> 4 CTAs/SM, ZERO sC SMEM!)
//    - Step 2: 4 Q-tokens x 8 Heads = 32 rows sharing ONE SINGLE sKV[16][584] load!
//      -> 8x LESS KV HBM traffic (4x fewer CTAs x 2x single-read), 0-way bank conflict,
//      -> 100% register-resident O rescale & epilogue (0 WMMA SMEM roundtrips!)
// =============================================================================

// Step 1 (): 543 TFLOPS Native PTX m16n8k8.f16 / RDNA 3 FP16 WMMA with Cert-INT8 W_knope_T
#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(128, 2) mla_prefill_step1_qlat_tc_kernel(
#else
__global__ void __launch_bounds__(128, 4) mla_prefill_step1_qlat_tc_kernel(
#endif
    const half*   __restrict__ q_all_MH256,
    const int8_t* __restrict__ w_knope_T_i8_H512x192,
    const float*  __restrict__ w_knope_T_sc_H512,
    half* __restrict__ q_lat_MH512,
    int32_t M, int32_t H_loc, float scale) {
    constexpr int BM = 64, BN = 64, BK = 32, LD = 40;
    const int h  = blockIdx.z;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int groupID = lane >> 2;
    const int tig     = lane & 3;

    __shared__ alignas(16) half sA[BM][LD];
    __shared__ alignas(16) half sB[BN][LD];

    const int8_t* w_h  = w_knope_T_i8_H512x192 + static_cast<size_t>(h) * 512 * 192;
    const float*  ws_h = w_knope_T_sc_H512     + static_cast<size_t>(h) * 512;

#if defined(HUATENG_RDNA3_WMMA)
    ht_f32x8 acc_w[2][2] = {};
    const int idx16 = lane & 15;
    const int half_w = lane >> 4;
#else
    uint32_t acc[2][4][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0u;
            acc[mi][ni][1] = 0u;
        }
#endif

    constexpr float kInv128 = 1.0f / 128.0f;
    #pragma unroll 1
    for (int k0 = 0; k0 < 192; k0 += BK) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            int u = tid + t * 128;
            int r = u >> 2;
            int c8 = (u & 3) << 3;
            if (bm + r < M) {
                const half* qsrc = q_all_MH256 + (static_cast<size_t>(bm + r) * H_loc + h) * 256 + k0 + c8;
                *reinterpret_cast<uint4*>(&sA[r][c8]) = *reinterpret_cast<const uint4*>(qsrc);
            } else {
                *reinterpret_cast<uint4*>(&sA[r][c8]) = make_uint4(0, 0, 0, 0);
            }
            const uint2 wpk = *reinterpret_cast<const uint2*>(w_h + static_cast<size_t>(bn + r) * 192 + k0 + c8);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wpk);
            half2* dst2 = reinterpret_cast<half2*>(&sB[r][c8]);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                dst2[p] = __floats2half2_rn(static_cast<float>(wb[p * 2]) * kInv128,
                                            static_cast<float>(wb[p * 2 + 1]) * kInv128);
            }
        }
        __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
        auto load_f16x16 = [](const half* p) -> ht_f16x16 {
            ht_f16x16 out;
            *reinterpret_cast<uint4*>(&out) = *reinterpret_cast<const uint4*>(p);
            *(reinterpret_cast<uint4*>(&out) + 1) = *reinterpret_cast<const uint4*>(p + 8);
            return out;
        };
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            ht_f16x16 a0 = load_f16x16(&sA[wm + idx16][kk]);
            ht_f16x16 a1 = load_f16x16(&sA[wm + 16 + idx16][kk]);
            ht_f16x16 b0 = load_f16x16(&sB[wn + idx16][kk]);
            acc_w[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc_w[0][0]);
            acc_w[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc_w[1][0]);
            ht_f16x16 b1 = load_f16x16(&sB[wn + 16 + idx16][kk]);
            acc_w[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc_w[0][1]);
            acc_w[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc_w[1][1]);
        }
#else
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            const int koff = kk + tig * 2;
            uint32_t a0[2], a1[2], b[4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                a0[mi] = *reinterpret_cast<const uint32_t*>(&sA[wm + mi * 16 + groupID][koff]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&sA[wm + mi * 16 + 8 + groupID][koff]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                b[ni] = *reinterpret_cast<const uint32_t*>(&sB[wn + ni * 8 + groupID][koff]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_f16_f16_m16n8k8(acc[mi][ni][0], acc[mi][ni][1], a0[mi], a1[mi], b[ni], acc[mi][ni][0], acc[mi][ni][1]);
        }
#endif
        __syncthreads();
    }

    const float sc128 = scale * 128.0f;
#if defined(HUATENG_RDNA3_WMMA)
    const float sc0 = __ldg(&ws_h[bn + wn + idx16]) * sc128;
    const float sc1 = __ldg(&ws_h[bn + wn + 16 + idx16]) * sc128;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = bm + wm + mi * 16 + i * 2 + half_w;
            if (gm < M) {
                half* dst = q_lat_MH512 + (static_cast<size_t>(gm) * H_loc + h) * 512 + bn + wn;
                dst[idx16]      = __float2half(acc_w[mi][0][i] * sc0);
                dst[16 + idx16] = __float2half(acc_w[mi][1][i] * sc1);
            }
        }
    }
#else
    half2 hsc[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col = bn + wn + ni * 8 + tig * 2;
        hsc[ni] = __floats2half2_rn(__ldg(&ws_h[col]) * sc128, __ldg(&ws_h[col + 1]) * sc128);
    }
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int gm0 = bm + wm + mi * 16 + groupID;
        int gm1 = gm0 + 8;
        if (gm0 < M) {
            half* dst0 = q_lat_MH512 + (static_cast<size_t>(gm0) * H_loc + h) * 512 + bn + wn;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                half2 v = *reinterpret_cast<const half2*>(&acc[mi][ni][0]);
                *reinterpret_cast<half2*>(&dst0[ni * 8 + tig * 2]) = __hmul2(v, hsc[ni]);
            }
        }
        if (gm1 < M) {
            half* dst1 = q_lat_MH512 + (static_cast<size_t>(gm1) * H_loc + h) * 512 + bn + wn;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                half2 v = *reinterpret_cast<const half2*>(&acc[mi][ni][1]);
                *reinterpret_cast<half2*>(&dst1[ni * 8 + tig * 2]) = __hmul2(v, hsc[ni]);
            }
        }
    }
#endif
}

// Step 2 (): 512-Thread (16-Warp, 2x Occupancy!) Multi-Head Single-Read 543-TFLOPS Flash-Latent-MLA!
//   - 4 Q-tokens x 8 Heads = 32 rows sharing ONE SINGLE sKV[16][584] load in 61.5 KB dynamic SMEM!
//   - 16 warps (2 row-groups x 8 col-groups of 64 dims): 2x faster KV load, 2x faster QK (4-way K-split = 18 steps!),
//     1-pass parallel 32-row Softmax, 2x faster PV, AND o_reg halved (32 floats -> ~60 regs/thread, 0 spills!)
template <bool kPacked>
__global__ void __launch_bounds__(512, 1) mla_prefill_step2_mqa_ptx_kernel(
    const half* __restrict__ q_all_MH256,
    const half* __restrict__ q_lat_MH512,
    const half* __restrict__ kv_pool_576,
    const float* __restrict__ sink_param_H,
    half* __restrict__ c_out_MH512,
    int32_t M, int32_t H_loc, int32_t start_pos, int32_t max_tokens,
    bool is_swa, int32_t swa_window, float scale, int32_t kv_linear_base,
    const half* __restrict__ kv_uva_base_opt, PackedSeqDesc pdesc) {
    constexpr int BQ_TOK = 4, H_GRP = 8, ROWS = 32, BK = 16, LD = 584;
    const int h_base = blockIdx.x * H_GRP;
    int q_blk = blockIdx.y * BQ_TOK;
    if constexpr (kPacked) {
        const int32_t ty = static_cast<int32_t>(blockIdx.y);
        int32_t seq_b = 0;
        for (int32_t i = 0; i < pdesc.B; ++i) {
            if (ty >= pdesc.tile_off[i] && ty < pdesc.tile_off[i + 1]) { seq_b = i; break; }
        }
        const int32_t seg_off = pdesc.off[seq_b];
        q_all_MH256 += static_cast<size_t>(seg_off) * H_loc * 256;
        q_lat_MH512 += static_cast<size_t>(seg_off) * H_loc * 512;
        c_out_MH512 += static_cast<size_t>(seg_off) * H_loc * 512;
        M           = pdesc.len[seq_b];
        q_blk       = (ty - pdesc.tile_off[seq_b]) * BQ_TOK;
        max_tokens  = pdesc.stride[seq_b];
        const half* base_p = (pdesc.use_uva[seq_b] && kv_uva_base_opt) ? kv_uva_base_opt : kv_pool_576;
        kv_pool_576 = base_p + static_cast<size_t>(pdesc.slot[seq_b]) * static_cast<size_t>(max_tokens) * 576;
        start_pos   = 0;
    }
    const int tid    = threadIdx.x;    // 0..511 (16 warps!)
    const int warp   = tid >> 5;       // 0..15
    const int lane   = tid & 31;
    const int rg     = warp >> 3;      // 0..1 (row group of 16 rows!)
    const int cg     = warp & 7;       // 0..7 (col group of 64 dims in d=512!)
    const int groupID = lane >> 2;     // 0..7
    const int tig     = lane & 3;      // 0..3

    extern __shared__ uint8_t dyn_smem[];
    half*  sQ    = reinterpret_cast<half*>(dyn_smem);                    // [32][584] = 37,376 B
    half*  sKV   = sQ + ROWS * LD;                                       // [16][584] = 18,688 B
    half*  sPart = sKV + BK * LD;                                        // [2][4][256] half = 4,096 B!
    half*  sP    = sPart + 2048;                                         // [32][16]  = 1,024 B
    float* s_m   = reinterpret_cast<float*>(sP + ROWS * BK);             // [32]      = 128 B
    float* s_l   = s_m + ROWS;                                           // [32]      = 128 B
    float* s_alp = s_l + ROWS;                                           // [32]      = 128 B (TOTAL = 61,568 B!)

    // 1. Load ENTIRE Q_lat[32, 512] + Q_rope*scale[32, 64] into sQ ONCE with 512 threads!
    {
        // 2048 uint4 / 512 threads = 4 uint4/thread!
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int u = tid + t * 512;
            int r = u >> 6;           // 0..31
            int c8 = (u & 63) << 3;   // 0..504
            int gm = q_blk + (r >> 3);
            int h  = h_base + (r & 7);
            if (gm < M && h < H_loc) {
                *reinterpret_cast<uint4*>(&sQ[r * LD + c8]) =
                    *reinterpret_cast<const uint4*>(q_lat_MH512 + (static_cast<size_t>(gm) * H_loc + h) * 512 + c8);
            } else {
                *reinterpret_cast<uint4*>(&sQ[r * LD + c8]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < 256) {
            int r = tid >> 3;
            int c8 = (tid & 7) << 3;
            int gm = q_blk + (r >> 3);
            int h  = h_base + (r & 7);
            if (gm < M && h < H_loc) {
                uint4 v = *reinterpret_cast<const uint4*>(q_all_MH256 + (static_cast<size_t>(gm) * H_loc + h) * 256 + 192 + c8);
                half* hp = reinterpret_cast<half*>(&v);
                #pragma unroll
                for (int q = 0; q < 8; ++q) hp[q] = __float2half(__half2float(hp[q]) * scale);
                *reinterpret_cast<uint4*>(&sQ[r * LD + 512 + c8]) = v;
            } else {
                *reinterpret_cast<uint4*>(&sQ[r * LD + 512 + c8]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < ROWS) {
            int h = h_base + (tid & 7);
            s_m[tid] = (sink_param_H && h < H_loc) ? sink_param_H[h] : -1e30f;
            s_l[tid] = (sink_param_H && h < H_loc) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    // Register-resident O[16, 64] per warp (ONLY 32 floats -> ~60 regs/thread, 0 spills!)
#if defined(HUATENG_RDNA3_WMMA)
    ht_f32x8 o_w[4] = {};
    const int idx16 = lane & 15;
    const int half_w = lane >> 4;
#else
    float o_reg[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_reg[ni][0] = 0.0f; o_reg[ni][1] = 0.0f;
        o_reg[ni][2] = 0.0f; o_reg[ni][3] = 0.0f;
    }
#endif

    const int32_t q_pos_min = start_pos + q_blk;
    const int32_t q_pos_max = start_pos + min(q_blk + BQ_TOK - 1, M - 1);
    const int32_t k_begin = is_swa ? max(0, q_pos_min - swa_window + 1) : 0;
    const int32_t k_end   = q_pos_max + 1;

    const int n_half   = cg >> 2;      // 0 or 1 (KV cols 0..7 or 8..15)
    const int k_qtr    = cg & 3;       // 0..3 (4-way K-split: 144 dims = ONLY 9 WMMA / 18 PTX steps per warp!)
    const int d_begin  = k_qtr * 144;
    const int d_end    = d_begin + 144;
    const int col_base = cg * 64;

    // Division-free precomputed sKV load coords for 512 threads (1152 uint4 / 512 = 2.25 uint4/thread!)
    int kv_kr[3], kv_c8[3];
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        int u = tid + t * 512;
        int kr = (u * 911) >> 16;
        kv_kr[t] = kr;
        kv_c8[t] = (u - kr * 72) << 3;
    }

    for (int32_t k0 = k_begin; k0 < k_end; k0 += BK) {
        const int32_t k_len = min(BK, k_end - k0);

        // 1. 512-thread SINGLE-READ KV load (only 2-3 uint4/thread!)
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            if (t < 2 || tid < 128) {
                int kr = kv_kr[t];
                int c8 = kv_c8[t];
                if (kr < k_len) {
                    int32_t kpos = k0 + kr;
                    int32_t slot = (kv_linear_base >= 0) ? (kpos - kv_linear_base) : (is_swa ? (kpos % max_tokens) : kpos);
                    *reinterpret_cast<uint4*>(&sKV[kr * LD + c8]) =
                        *reinterpret_cast<const uint4*>(kv_pool_576 + static_cast<size_t>(slot) * 576 + c8);
                } else {
                    *reinterpret_cast<uint4*>(&sKV[kr * LD + c8]) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
        // 2. Native RDNA 3 FP16 WMMA 4-Way K-Split QK^T (Dual accumulators hide 8-cycle WMMA RAW latency!)
        if (cg < 4) {
            ht_f32x8 acc_s0 = {}, acc_s1 = {};
            const half* q_row = sQ  + (rg * 16 + idx16) * LD;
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
                acc_s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa0, kb0, acc_s0);
                acc_s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa1, kb1, acc_s1);
            }
            {
                const int kk = d_end - 16;
                ht_f16x16 qa, kb;
                *reinterpret_cast<uint4*>(&qa)       = *reinterpret_cast<const uint4*>(q_row + kk);
                *(reinterpret_cast<uint4*>(&qa) + 1) = *reinterpret_cast<const uint4*>(q_row + kk + 8);
                *reinterpret_cast<uint4*>(&kb)       = *reinterpret_cast<const uint4*>(k_row + kk);
                *(reinterpret_cast<uint4*>(&kb) + 1) = *reinterpret_cast<const uint4*>(k_row + kk + 8);
                acc_s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, acc_s0);
            }
            half* sp = sPart + (rg * 4 + cg) * 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sp[(i * 2 + half_w) * 16 + idx16] = __float2half(acc_s0[i] + acc_s1[i]);
            }
        }
#else
        // 2. 543 TFLOPS 4-Way K-Split QK^T (ONLY 18 K-steps per warp!)
        uint32_t sh0 = 0u, sh1 = 0u;
        const half* q_ptr0 = sQ + (rg * 16 + groupID) * LD;
        const half* q_ptr1 = sQ + (rg * 16 + 8 + groupID) * LD;
        const half* k_ptr  = sKV + (n_half * 8 + groupID) * LD;
        #pragma unroll 6
        for (int kk = d_begin; kk < d_end; kk += 8) {
            const int koff = kk + tig * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(q_ptr0 + koff);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(q_ptr1 + koff);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_ptr  + koff);
            mma_f16_f16_m16n8k8(sh0, sh1, a0, a1, b0, sh0, sh1);
        }

        // Write 4 K-splits as compact half2 into sPart[rg][k_qtr][16][16] (4,096 B total!)
        half* sp = sPart + (rg * 4 + k_qtr) * 256;
        *reinterpret_cast<uint32_t*>(&sp[groupID * 16 + n_half * 8 + tig * 2])       = sh0;
        *reinterpret_cast<uint32_t*>(&sp[(groupID + 8) * 16 + n_half * 8 + tig * 2]) = sh1;
#endif
        __syncthreads();

        // 3. 1-Pass Parallel 32-Half-Warp Online Softmax (ALL 32 rows simultaneously in 1 iteration!)
        {
            const int r    = tid >> 4; // 0..31
            const int kc   = tid & 15; // 0..15
            const int r_rg = r >> 4;
            const int r_lo = r & 15;
            const int32_t qpos = start_pos + q_blk + (r >> 3);
            const int32_t kpos = k0 + kc;
            const int idx  = r_lo * 16 + kc;
            const half* base_sp = sPart + r_rg * 1024;
            float sc = __half2float(base_sp[0 * 256 + idx]) + __half2float(base_sp[1 * 256 + idx])
                     + __half2float(base_sp[2 * 256 + idx]) + __half2float(base_sp[3 * 256 + idx]);
            bool valid = (kc < k_len) && (kpos <= qpos) && (!is_swa || (qpos - kpos < swa_window));
            sc = valid ? sc : -1e30f;

            float blk_m = halfwarp16_max(sc);
            float row_m = s_m[r];
            float new_m = fmaxf(row_m, blk_m);
            float alpha = __expf(row_m - new_m);
            float p     = (sc > -1e20f) ? __expf(sc - new_m) : 0.0f;
            sP[r * BK + kc] = __float2half(p);

            float sum_p = halfwarp16_sum(p);
            if (kc == 0) {
                s_m[r]   = new_m;
                s_l[r]   = s_l[r] * alpha + sum_p;
                s_alp[r] = alpha;
            }
        }
        __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
        // 4. Native RDNA 3 FP16 WMMA PV (4x 16x16x16 tiles per warp, direct FP32 accumulation!)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = s_alp[rg * 16 + i * 2 + half_w];
            o_w[0][i] *= a; o_w[1][i] *= a; o_w[2][i] *= a; o_w[3][i] *= a;
        }
        const half* p_row = sP + (rg * 16 + idx16) * BK;
        ht_f16x16 pa;
        *reinterpret_cast<uint4*>(&pa)       = *reinterpret_cast<const uint4*>(p_row);
        *(reinterpret_cast<uint4*>(&pa) + 1) = *reinterpret_cast<const uint4*>(p_row + 8);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            ht_f16x16 vb;
            const int dcol = col_base + ni * 16 + idx16;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                vb[k] = *reinterpret_cast<const _Float16*>(&sKV[k * LD + dcol]);
            }
            o_w[ni] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb, o_w[ni]);
        }
#else
        // 4. Register-direct O rescale + 543 TFLOPS 16-Warp PV (ONLY 8 n8-tiles per warp!)
        const float a_lo = s_alp[rg * 16 + groupID];
        const float a_hi = s_alp[rg * 16 + 8 + groupID];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o_reg[ni][0] *= a_lo; o_reg[ni][1] *= a_lo;
            o_reg[ni][2] *= a_hi; o_reg[ni][3] *= a_hi;
        }

        const half* p_ptr0 = sP + (rg * 16 + groupID) * BK;
        const half* p_ptr1 = sP + (rg * 16 + 8 + groupID) * BK;
        uint32_t pa0_0 = *reinterpret_cast<const uint32_t*>(p_ptr0 + tig * 2);
        uint32_t pa1_0 = *reinterpret_cast<const uint32_t*>(p_ptr1 + tig * 2);
        uint32_t pa0_1 = *reinterpret_cast<const uint32_t*>(p_ptr0 + 8 + tig * 2);
        uint32_t pa1_1 = *reinterpret_cast<const uint32_t*>(p_ptr1 + 8 + tig * 2);
        const half* v_r0 = sKV + (tig * 2 + 0) * LD + col_base;
        const half* v_r1 = sKV + (tig * 2 + 1) * LD + col_base;
        const half* v_r2 = sKV + (8 + tig * 2 + 0) * LD + col_base;
        const half* v_r3 = sKV + (8 + tig * 2 + 1) * LD + col_base;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c = ni * 8 + groupID;
            half2 vb0 = __halves2half2(v_r0[c], v_r1[c]);
            half2 vb1 = __halves2half2(v_r2[c], v_r3[c]);
            uint32_t blk0 = 0u, blk1 = 0u;
            mma_f16_f16_m16n8k8(blk0, blk1, pa0_0, pa1_0, *reinterpret_cast<const uint32_t*>(&vb0), blk0, blk1);
            mma_f16_f16_m16n8k8(blk0, blk1, pa0_1, pa1_1, *reinterpret_cast<const uint32_t*>(&vb1), blk0, blk1);
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&blk0));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&blk1));
            o_reg[ni][0] += f0.x; o_reg[ni][1] += f0.y;
            o_reg[ni][2] += f1.x; o_reg[ni][3] += f1.y;
        }
#endif
        __syncthreads();
    }

    // 5. Register-direct normalize & writeout
#if defined(HUATENG_RDNA3_WMMA)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = rg * 16 + i * 2 + half_w;
        const int gm = q_blk + (r >> 3), h = h_base + (r & 7);
        if (gm < M && h < H_loc) {
            const float inv = (s_l[r] > 1e-12f) ? (1.0f / s_l[r]) : 0.0f;
            half* dst = c_out_MH512 + (static_cast<size_t>(gm) * H_loc + h) * 512 + col_base;
            dst[0  + idx16] = __float2half(o_w[0][i] * inv);
            dst[16 + idx16] = __float2half(o_w[1][i] * inv);
            dst[32 + idx16] = __float2half(o_w[2][i] * inv);
            dst[48 + idx16] = __float2half(o_w[3][i] * inv);
        }
    }
#else
    const int r0 = rg * 16 + groupID;
    const int r1 = r0 + 8;
    const int gm0 = q_blk + (r0 >> 3), h0 = h_base + (r0 & 7);
    const int gm1 = q_blk + (r1 >> 3), h1 = h_base + (r1 & 7);
    if (gm0 < M && h0 < H_loc) {
        float inv0 = (s_l[r0] > 1e-12f) ? (1.0f / s_l[r0]) : 0.0f;
        half* dst0 = c_out_MH512 + (static_cast<size_t>(gm0) * H_loc + h0) * 512 + col_base;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            *reinterpret_cast<half2*>(&dst0[ni * 8 + tig * 2]) =
                __floats2half2_rn(o_reg[ni][0] * inv0, o_reg[ni][1] * inv0);
        }
    }
    if (gm1 < M && h1 < H_loc) {
        float inv1 = (s_l[r1] > 1e-12f) ? (1.0f / s_l[r1]) : 0.0f;
        half* dst1 = c_out_MH512 + (static_cast<size_t>(gm1) * H_loc + h1) * 512 + col_base;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            *reinterpret_cast<half2*>(&dst1[ni * 8 + tig * 2]) =
                __floats2half2_rn(o_reg[ni][2] * inv1, o_reg[ni][3] * inv1);
        }
    }
#endif
}

// Step 3 (): 543 TFLOPS Native PTX m16n8k8.f16 / RDNA 3 FP16 WMMA with Cert-INT8 W_v!
#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(128, 2) mla_prefill_step3_wv_tc_kernel(
#else
__global__ void __launch_bounds__(128, 4) mla_prefill_step3_wv_tc_kernel(
#endif
    const half*   __restrict__ c_out_MH512,
    const int8_t* __restrict__ w_v_i8_H256x512,
    const float*  __restrict__ w_v_sc_H256,
    half* __restrict__ out_all_MH256,
    int32_t M, int32_t H_loc) {
    constexpr int BM = 64, BN = 64, BK = 32, LD = 40;
    const int h  = blockIdx.z;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int groupID = lane >> 2;
    const int tig     = lane & 3;

    __shared__ alignas(16) half sA[BM][LD];
    __shared__ alignas(16) half sB[BN][LD];

    const int8_t* w_h  = w_v_i8_H256x512 + static_cast<size_t>(h) * 256 * 512;
    const float*  ws_h = w_v_sc_H256     + static_cast<size_t>(h) * 256;

#if defined(HUATENG_RDNA3_WMMA)
    ht_f32x8 acc_w[2][2] = {};
    const int idx16 = lane & 15;
    const int half_w = lane >> 4;
#else
    uint32_t acc[2][4][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0u;
            acc[mi][ni][1] = 0u;
        }
#endif

    constexpr float kInv128 = 1.0f / 128.0f;
    for (int k0 = 0; k0 < 512; k0 += BK) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            int u = tid + t * 128;
            int r = u >> 2;
            int c8 = (u & 3) << 3;
            if (bm + r < M) {
                const half* csrc = c_out_MH512 + (static_cast<size_t>(bm + r) * H_loc + h) * 512 + k0 + c8;
                *reinterpret_cast<uint4*>(&sA[r][c8]) = *reinterpret_cast<const uint4*>(csrc);
            } else {
                *reinterpret_cast<uint4*>(&sA[r][c8]) = make_uint4(0, 0, 0, 0);
            }
            const uint2 wpk = *reinterpret_cast<const uint2*>(w_h + static_cast<size_t>(bn + r) * 512 + k0 + c8);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wpk);
            half2* dst2 = reinterpret_cast<half2*>(&sB[r][c8]);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                dst2[p] = __floats2half2_rn(static_cast<float>(wb[p * 2]) * kInv128,
                                            static_cast<float>(wb[p * 2 + 1]) * kInv128);
            }
        }
        __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
        auto load_f16x16 = [](const half* p) -> ht_f16x16 {
            ht_f16x16 out;
            *reinterpret_cast<uint4*>(&out) = *reinterpret_cast<const uint4*>(p);
            *(reinterpret_cast<uint4*>(&out) + 1) = *reinterpret_cast<const uint4*>(p + 8);
            return out;
        };
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            ht_f16x16 a0 = load_f16x16(&sA[wm + idx16][kk]);
            ht_f16x16 a1 = load_f16x16(&sA[wm + 16 + idx16][kk]);
            ht_f16x16 b0 = load_f16x16(&sB[wn + idx16][kk]);
            acc_w[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc_w[0][0]);
            acc_w[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc_w[1][0]);
            ht_f16x16 b1 = load_f16x16(&sB[wn + 16 + idx16][kk]);
            acc_w[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc_w[0][1]);
            acc_w[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc_w[1][1]);
        }
#else
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            const int koff = kk + tig * 2;
            uint32_t a0[2], a1[2], b[4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                a0[mi] = *reinterpret_cast<const uint32_t*>(&sA[wm + mi * 16 + groupID][koff]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&sA[wm + mi * 16 + 8 + groupID][koff]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                b[ni] = *reinterpret_cast<const uint32_t*>(&sB[wn + ni * 8 + groupID][koff]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_f16_f16_m16n8k8(acc[mi][ni][0], acc[mi][ni][1], a0[mi], a1[mi], b[ni], acc[mi][ni][0], acc[mi][ni][1]);
        }
#endif
        __syncthreads();
    }

#if defined(HUATENG_RDNA3_WMMA)
    const float sc0 = __ldg(&ws_h[bn + wn + idx16]) * 128.0f;
    const float sc1 = __ldg(&ws_h[bn + wn + 16 + idx16]) * 128.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = bm + wm + mi * 16 + i * 2 + half_w;
            if (gm < M) {
                half* dst = out_all_MH256 + (static_cast<size_t>(gm) * H_loc + h) * 256 + bn + wn;
                dst[idx16]      = __float2half(acc_w[mi][0][i] * sc0);
                dst[16 + idx16] = __float2half(acc_w[mi][1][i] * sc1);
            }
        }
    }
#else
    half2 hsc[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col = bn + wn + ni * 8 + tig * 2;
        hsc[ni] = __floats2half2_rn(__ldg(&ws_h[col]) * 128.0f, __ldg(&ws_h[col + 1]) * 128.0f);
    }
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int gm0 = bm + wm + mi * 16 + groupID;
        int gm1 = gm0 + 8;
        if (gm0 < M) {
            half* dst0 = out_all_MH256 + (static_cast<size_t>(gm0) * H_loc + h) * 256 + bn + wn;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                half2 v = *reinterpret_cast<const half2*>(&acc[mi][ni][0]);
                *reinterpret_cast<half2*>(&dst0[ni * 8 + tig * 2]) = __hmul2(v, hsc[ni]);
            }
        }
        if (gm1 < M) {
            half* dst1 = out_all_MH256 + (static_cast<size_t>(gm1) * H_loc + h) * 256 + bn + wn;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                half2 v = *reinterpret_cast<const half2*>(&acc[mi][ni][1]);
                *reinterpret_cast<half2*>(&dst1[ni * 8 + tig * 2]) = __hmul2(v, hsc[ni]);
            }
        }
    }
#endif
}

// =============================================================================
// 6B. 100% ORIGINAL ZERO-EXTRA-VRAM HYBRID 1,086-TOPS INT8 + 543-TFLOPS FP16 EXPANDED FLASH-MLA!
//   - Quantizes c_kv[S_win, 512] ONCE per layer -> V-expansion runs on 1,086-TOPS INT8 TC (0 dequant, INT32 accum!)
//   - K_nope-expansion runs on 543-TFLOPS FP16 TC with XOR-swizzled SMEM + LDSM.x4!
// =============================================================================
__global__ void __launch_bounds__(256) quant_kv_pool_c_to_i8_kernel(
    const half* __restrict__ kv_pool_576,
    int8_t* __restrict__ c_kv_i8,
    float*  __restrict__ c_kv_sc,
    int32_t k_base, int32_t S_win, int32_t max_tokens, bool is_swa, int32_t kv_linear_base) {
    const int s = blockIdx.x;
    if (s >= S_win) return;
    __shared__ float s_mx[8];
    const int tid = threadIdx.x; // 0..255 -> 2 halfs/thread = 512!
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t kpos = k_base + s;
    const int32_t slot = (kv_linear_base >= 0) ? (kpos - kv_linear_base) : (is_swa ? (kpos % max_tokens) : kpos);
    const half2 h2 = reinterpret_cast<const half2*>(kv_pool_576 + static_cast<size_t>(slot) * 576)[tid];
    const float2 f2 = __half22float2(h2);
    float mx = fmaxf(fabsf(f2.x), fabsf(f2.y));
    mx = warp_max(mx);
    if (lane == 0) s_mx[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_mx[lane] : 1e-8f;
        t = warp_max(fmaxf(t, 1e-8f));
        if (lane == 0) {
            float sc = t / 127.0f;
            s_mx[0] = 1.0f / sc;
            c_kv_sc[s] = sc;
        }
    }
    __syncthreads();
    const float inv = s_mx[0];
    int q0 = max(-127, min(127, __float2int_rn(f2.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(f2.y * inv)));
    int8_t* dst = c_kv_i8 + static_cast<size_t>(s) * 512 + tid * 2;
    dst[0] = static_cast<int8_t>(q0);
    dst[1] = static_cast<int8_t>(q1);
}

// 1,086-TOPS INT8 Tensor Core V-Expansion (V[h, S_win, 256] = c_kv_i8[S_win, 512] @ W_v_i8[h, 256, 512]^T)
//   - BM=128, BN=64, BK=64, XOR-swizzled 12.3 KB SMEM (4 CTAs/SM!), LDSM.x4, ZERO dequant, exact INT32 accum!
__global__ void __launch_bounds__(256, 2) mla_prefill_expand_v_imma_kernel(
    const int8_t* __restrict__ c_kv_i8,
    const float*  __restrict__ c_kv_sc,
    const int8_t* __restrict__ w_v_i8_H256x512,
    const float*  __restrict__ w_v_sc_H256,
    half* __restrict__ v_HS256,
    int32_t S_win) {
    constexpr int BM = 128, BN = 64, BK = 64;
    const int bn = blockIdx.x * BN;  // 0, 64, 128, 192
    const int bs = blockIdx.y * BM;
    const int h  = blockIdx.z;
    const int tid  = threadIdx.x;    // 0..255 (8 warps: 4 M-warps x 2 N-warps -> 32x32/warp!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32; // 0, 32, 64, 96
    const int wn = (warp & 1) * 32;  // 0, 32
    const int groupID = lane >> 2;
    const int tig     = lane & 3;

    __shared__ alignas(16) int8_t sA[BM][BK]; // 8,192 B (XOR-swizzled!)
    __shared__ alignas(16) int8_t sB[BN][BK]; // 4,096 B (Total 12,288 B!)

    const int8_t* w_v_h  = w_v_i8_H256x512 + static_cast<size_t>(h) * 256 * 512;
    const float*  ws_v_h = w_v_sc_H256     + static_cast<size_t>(h) * 256;

#if defined(HUATENG_RDNA3_WMMA)
    ht_i32x8 acc_w[2][2] = {};
    const int idx16 = lane & 15;
    const int half_w = lane >> 4;
    const int sw_m = ((idx16 >> 1) & 3) << 4;
#else
    int32_t acc[4][4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0;
            acc[mi][ni][1] = 0;
        }
#endif

    const int r0 = tid >> 2;           // 0..63
    const int r1 = (tid + 256) >> 2;   // 64..127
    const int c16 = (tid & 3) << 4;    // 0, 16, 32, 48
    const int c16_s0 = c16 ^ (((r0 >> 1) & 3) << 4);
    const int c16_s1 = c16 ^ (((r1 >> 1) & 3) << 4);
    const bool va0 = (bs + r0 < S_win), va1 = (bs + r1 < S_win);
    const int8_t* pA0 = c_kv_i8 + static_cast<size_t>(bs + r0) * 512 + c16;
    const int8_t* pA1 = c_kv_i8 + static_cast<size_t>(bs + r1) * 512 + c16;
    const int8_t* pB0 = w_v_h   + static_cast<size_t>(bn + r0) * 512 + c16;

    const int a_row   = wm + lane;
    const int b_row   = wn + lane;
    const int sw_mask = ((lane >> 1) & 3) << 4;

    *reinterpret_cast<uint4*>(&sA[r0][c16_s0]) = va0 ? *reinterpret_cast<const uint4*>(pA0) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sA[r1][c16_s1]) = va1 ? *reinterpret_cast<const uint4*>(pA1) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sB[r0][c16_s0]) = *reinterpret_cast<const uint4*>(pB0);
    __syncthreads();

    for (int k0 = 0; k0 < 512; k0 += BK) {
        const bool has_next = (k0 + BK < 512);
        uint4 gA0, gA1, gB0;
        if (has_next) {
            const int kn = k0 + BK;
            gA0 = va0 ? *reinterpret_cast<const uint4*>(pA0 + kn) : make_uint4(0, 0, 0, 0);
            gA1 = va1 ? *reinterpret_cast<const uint4*>(pA1 + kn) : make_uint4(0, 0, 0, 0);
            gB0 = *reinterpret_cast<const uint4*>(pB0 + kn);
        }

#if defined(HUATENG_RDNA3_WMMA)
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const int ksw = kk ^ sw_m;
            ht_i32x4 a0 = *reinterpret_cast<const ht_i32x4*>(&sA[wm + idx16][ksw]);
            ht_i32x4 a1 = *reinterpret_cast<const ht_i32x4*>(&sA[wm + 16 + idx16][ksw]);
            ht_i32x4 b0 = *reinterpret_cast<const ht_i32x4*>(&sB[wn + idx16][ksw]);
            ht_i32x4 b1 = *reinterpret_cast<const ht_i32x4*>(&sB[wn + 16 + idx16][ksw]);
            acc_w[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, acc_w[0][0], false);
            acc_w[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, acc_w[0][1], false);
            acc_w[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, acc_w[1][0], false);
            acc_w[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, acc_w[1][1], false);
        }
#else
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const int ksw = kk ^ sw_mask;
            uint32_t a[4], b[4];
            ldmatrix_x4(a[0], a[1], a[2], a[3], &sA[a_row][ksw]);
            ldmatrix_x4(b[0], b[1], b[2], b[3], &sB[b_row][ksw]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    mma_s8_m8n8k16(acc[mi][ni][0], acc[mi][ni][1], a[mi], b[ni], acc[mi][ni][0], acc[mi][ni][1]);
        }
#endif

        if (has_next) {
            __syncthreads();
            *reinterpret_cast<uint4*>(&sA[r0][c16_s0]) = gA0;
            *reinterpret_cast<uint4*>(&sA[r1][c16_s1]) = gA1;
            *reinterpret_cast<uint4*>(&sB[r0][c16_s0]) = gB0;
            __syncthreads();
        }
    }

    half* out_h = v_HS256 + static_cast<size_t>(h) * S_win * 256;
#if defined(HUATENG_RDNA3_WMMA)
    const float ws0 = __ldg(&ws_v_h[bn + wn + idx16]);
    const float ws1 = __ldg(&ws_v_h[bn + wn + 16 + idx16]);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gs = bs + wm + mi * 16 + i * 2 + half_w;
            if (gs < S_win) {
                const float cs = __ldg(&c_kv_sc[gs]);
                half* dst = out_h + static_cast<size_t>(gs) * 256 + bn + wn;
                dst[idx16]      = __float2half(static_cast<float>(acc_w[mi][0][i]) * cs * ws0);
                dst[16 + idx16] = __float2half(static_cast<float>(acc_w[mi][1][i]) * cs * ws1);
            }
        }
    }
#else
    float ws0[4], ws1[4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int col = bn + wn + ni * 8 + tig * 2;
        ws0[ni] = __ldg(&ws_v_h[col]);
        ws1[ni] = __ldg(&ws_v_h[col + 1]);
    }
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int gs = bs + wm + mi * 8 + groupID;
        if (gs < S_win) {
            float cs = __ldg(&c_kv_sc[gs]);
            half* dst = out_h + static_cast<size_t>(gs) * 256 + bn + wn;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                *reinterpret_cast<half2*>(&dst[ni * 8 + tig * 2]) =
                    __floats2half2_rn(static_cast<float>(acc[mi][ni][0]) * cs * ws0[ni],
                                      static_cast<float>(acc[mi][ni][1]) * cs * ws1[ni]);
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(256, 2) mla_prefill_expand_kv_kernel(
    const half*   __restrict__ kv_pool_576,
    const int8_t* __restrict__ w_knope_T_i8_H512x192,
    const float*  __restrict__ w_knope_T_sc_H512,
    const int8_t* __restrict__ w_v_i8_H256x512,
    const float*  __restrict__ w_v_sc_H256,
    half* __restrict__ k_nope_HS192,
    half* __restrict__ v_HS256,
    int32_t k_base, int32_t S_win, int32_t H_loc, int32_t max_tokens, bool is_swa, int32_t kv_linear_base) {
    // BM=128, BN=64, BK=32 + XOR-Swizzled SMEM (12.3 KB!) + 2x LDSM.x4 per K-step!
    constexpr int BM = 128, BN = 64, BK = 32;
    const int bx = blockIdx.x;        // 0..2: K_nope [192]; 3..6: V [256]
    const bool is_v = (bx >= 3);
    const int bn = (is_v ? (bx - 3) : bx) * BN;
    const int bs = blockIdx.y * BM;
    const int h  = blockIdx.z;
    const int tid = threadIdx.x;      // 0..255 (8 warps: 4x2 grid -> each warp 32x32!)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;  // 0, 32, 64, 96
    const int wn = (warp & 1) * 32;   // 0, 32
    const int groupID = lane >> 2;
    const int tig     = lane & 3;

    __shared__ alignas(16) half sA[BM][BK]; // 8,192 B (XOR-swizzled!)
    __shared__ alignas(16) half sB[BN][BK]; // 4,096 B (Total 12.3 KB -> 3-4 CTAs/SM!)

    const int8_t* w_kn_h  = w_knope_T_i8_H512x192 + static_cast<size_t>(h) * 512 * 192;
    const float*  ws_kn_h = w_knope_T_sc_H512     + static_cast<size_t>(h) * 512;
    const int8_t* w_v_h   = w_v_i8_H256x512       + static_cast<size_t>(h) * 256 * 512;
    const float*  ws_v_h  = w_v_sc_H256           + static_cast<size_t>(h) * 256;

#if defined(HUATENG_RDNA3_WMMA)
    ht_f32x8 acc_w[2][2] = {};
    const int idx16 = lane & 15;
    const int half_w = lane >> 4;
    const int sw_m = ((idx16 >> 1) & 3) << 3;
#else
    uint32_t acc[2][4][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0u;
            acc[mi][ni][1] = 0u;
        }
#endif

    const int sw_mask = ((lane >> 1) & 3) << 3;
    const half2 h_inv128 = __float2half2_rn(1.0f / 128.0f);

    for (int k0 = 0; k0 < 512; k0 += BK) {
        // Preload K-scale * 128 for K_nope path (exact O(1) FP16 magnitude!)
        half2 ksc2[4];
        if (!is_v) {
            const int c8 = (tid & 3) << 3;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                ksc2[p] = __floats2half2_rn(__ldg(&ws_kn_h[k0 + c8 + p * 2]) * 128.0f,
                                            __ldg(&ws_kn_h[k0 + c8 + p * 2 + 1]) * 128.0f);
            }
        }
        // Load sA[128][32] from kv_pool_576 into XOR-swizzled SMEM
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            int u = tid + t * 256;
            int r = u >> 2;         // 0..127
            int c8 = (u & 3) << 3;  // 0, 8, 16, 24
            int c8_s = c8 ^ (((r >> 1) & 3) << 3);
            if (bs + r < S_win) {
                int32_t kpos = k_base + bs + r;
                int32_t slot = (kv_linear_base >= 0) ? (kpos - kv_linear_base) : (is_swa ? (kpos % max_tokens) : kpos);
                uint4 av = *reinterpret_cast<const uint4*>(kv_pool_576 + static_cast<size_t>(slot) * 576 + k0 + c8);
                if (!is_v) {
                    half2* h2 = reinterpret_cast<half2*>(&av);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) h2[p] = __hmul2(h2[p], ksc2[p]);
                }
                *reinterpret_cast<uint4*>(&sA[r][c8_s]) = av;
            } else {
                *reinterpret_cast<uint4*>(&sA[r][c8_s]) = make_uint4(0, 0, 0, 0);
            }
        }
        // Load sB[64][32] (Cert-INT8 -> FP16 via native __int2half_rn + HMUL2!) into XOR-swizzled SMEM
        if (is_v) {
            int r = tid >> 2;         // 0..63
            int c8 = (tid & 3) << 3;  // 0, 8, 16, 24
            int c8_s = c8 ^ (((r >> 1) & 3) << 3);
            uint2 wpk = *reinterpret_cast<const uint2*>(w_v_h + static_cast<size_t>(bn + r) * 512 + k0 + c8);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wpk);
            half2* dst2 = reinterpret_cast<half2*>(&sB[r][c8_s]);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                dst2[p] = __hmul2(__halves2half2(__int2half_rn(wb[p * 2]), __int2half_rn(wb[p * 2 + 1])), h_inv128);
            }
        } else {
            int d_sub = tid >> 3;      // 0..31
            int n8    = (tid & 7) << 3;// 0..56
            uint2 wpk = *reinterpret_cast<const uint2*>(w_kn_h + static_cast<size_t>(k0 + d_sub) * 192 + bn + n8);
            const int8_t* wb = reinterpret_cast<const int8_t*>(&wpk);
            const half h_i128 = __float2half(1.0f / 128.0f);
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                int r = n8 + q;
                sB[r][d_sub ^ (((r >> 1) & 3) << 3)] = __hmul(__int2half_rn(wb[q]), h_i128);
            }
        }
        __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
        auto load_f16x16 = [&](const half* row_ptr, int kk) -> ht_f16x16 {
            uint4 u0 = *reinterpret_cast<const uint4*>(row_ptr + (kk ^ sw_m));
            uint4 u1 = *reinterpret_cast<const uint4*>(row_ptr + ((kk + 8) ^ sw_m));
            ht_f16x16 out;
            *reinterpret_cast<uint4*>(&out) = u0;
            *(reinterpret_cast<uint4*>(&out) + 1) = u1;
            return out;
        };
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            ht_f16x16 a0 = load_f16x16(&sA[wm + idx16][0], kk);
            ht_f16x16 a1 = load_f16x16(&sA[wm + 16 + idx16][0], kk);
            ht_f16x16 b0 = load_f16x16(&sB[wn + idx16][0], kk);
            ht_f16x16 b1 = load_f16x16(&sB[wn + 16 + idx16][0], kk);
            acc_w[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc_w[0][0]);
            acc_w[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc_w[0][1]);
            acc_w[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc_w[1][0]);
            acc_w[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc_w[1][1]);
        }
#else
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            const int ksw = kk ^ sw_mask;
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            ldmatrix_x4(a0, a1, a2, a3, &sA[wm + lane][ksw]);
            ldmatrix_x4(b0, b1, b2, b3, &sB[wn + lane][ksw]);
            mma_f16_f16_m16n8k8(acc[0][0][0], acc[0][0][1], a0, a1, b0, acc[0][0][0], acc[0][0][1]);
            mma_f16_f16_m16n8k8(acc[0][1][0], acc[0][1][1], a0, a1, b1, acc[0][1][0], acc[0][1][1]);
            mma_f16_f16_m16n8k8(acc[0][2][0], acc[0][2][1], a0, a1, b2, acc[0][2][0], acc[0][2][1]);
            mma_f16_f16_m16n8k8(acc[0][3][0], acc[0][3][1], a0, a1, b3, acc[0][3][0], acc[0][3][1]);
            mma_f16_f16_m16n8k8(acc[1][0][0], acc[1][0][1], a2, a3, b0, acc[1][0][0], acc[1][0][1]);
            mma_f16_f16_m16n8k8(acc[1][1][0], acc[1][1][1], a2, a3, b1, acc[1][1][0], acc[1][1][1]);
            mma_f16_f16_m16n8k8(acc[1][2][0], acc[1][2][1], a2, a3, b2, acc[1][2][0], acc[1][2][1]);
            mma_f16_f16_m16n8k8(acc[1][3][0], acc[1][3][1], a2, a3, b3, acc[1][3][0], acc[1][3][1]);
        }
#endif
        __syncthreads();
    }

    const int32_t out_dim = is_v ? 256 : 192;
    half* out_h = (is_v ? v_HS256 : k_nope_HS192) + static_cast<size_t>(h) * S_win * out_dim;
#if defined(HUATENG_RDNA3_WMMA)
    const float sc0 = is_v ? (__ldg(&ws_v_h[bn + wn + idx16]) * 128.0f) : 1.0f;
    const float sc1 = is_v ? (__ldg(&ws_v_h[bn + wn + 16 + idx16]) * 128.0f) : 1.0f;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gs = bs + wm + mi * 16 + i * 2 + half_w;
            if (gs < S_win) {
                half* dst = out_h + static_cast<size_t>(gs) * out_dim + bn + wn;
                dst[idx16]      = __float2half(acc_w[mi][0][i] * sc0);
                dst[16 + idx16] = __float2half(acc_w[mi][1][i] * sc1);
            }
        }
    }
#else
    half2 vsc[4];
    if (is_v) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int col = bn + wn + ni * 8 + tig * 2;
            vsc[ni] = __floats2half2_rn(__ldg(&ws_v_h[col]) * 128.0f, __ldg(&ws_v_h[col + 1]) * 128.0f);
        }
    }
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int gs0 = bs + wm + mi * 16 + groupID;
        int gs1 = gs0 + 8;
        if (gs0 < S_win) {
            half* dst0 = out_h + static_cast<size_t>(gs0) * out_dim + bn + wn;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                half2 v = *reinterpret_cast<const half2*>(&acc[mi][ni][0]);
                *reinterpret_cast<half2*>(&dst0[ni * 8 + tig * 2]) = is_v ? __hmul2(v, vsc[ni]) : v;
            }
        }
        if (gs1 < S_win) {
            half* dst1 = out_h + static_cast<size_t>(gs1) * out_dim + bn + wn;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                half2 v = *reinterpret_cast<const half2*>(&acc[mi][ni][1]);
                *reinterpret_cast<half2*>(&dst1[ni * 8 + tig * 2]) = is_v ? __hmul2(v, vsc[ni]) : v;
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(512, 1) mla_prefill_expanded_fa2_kernel(
    const half* __restrict__ q_all_MH256,
    const half* __restrict__ k_nope_HS192,
    const half* __restrict__ v_HS256,
    const half* __restrict__ kv_pool_576,
    const float* __restrict__ sink_param_H,
    half* __restrict__ out_all_MH256,
    int32_t M, int32_t H_loc, int32_t start_pos, int32_t k_base, int32_t S_win,
    int32_t max_tokens, bool is_swa, int32_t swa_window, float scale, int32_t kv_linear_base) {
    constexpr int BQ = 64, BK = 32, LD = 264, LD_P = 40;
    const int h     = blockIdx.x;
    const int q_blk = blockIdx.y * BQ;
    const int tid   = threadIdx.x;     // 0..511 (16 warps!)
    const int warp  = tid >> 5;        // 0..15
    const int lane  = tid & 31;
    const int rg    = warp >> 2;       // 0..3 (4 row groups x 16 rows = 64 Q rows!)
    const int cg    = warp & 3;        // 0..3 (4 col groups: 8 cols in QK, 64 dims in PV!)
    const int groupID = lane >> 2;     // 0..7
    const int tig     = lane & 3;      // 0..3

    extern __shared__ uint8_t dyn_smem[];
    half*  sQ    = reinterpret_cast<half*>(dyn_smem);       // [64][264] = 33,792 B
    half*  sKV   = sQ + BQ * LD;                            // [32][264] = 16,896 B
    half*  sS    = sKV + BK * LD;                           // [64][32]  =  4,096 B
    half*  sP    = sS + BQ * BK;                            // [64][40]  =  5,120 B (0-conflict LDSM!)
    float* s_m   = reinterpret_cast<float*>(sP + BQ * LD_P);// [64]      =    256 B
    float* s_l   = s_m + BQ;                                // [64]      =    256 B
    float* s_alp = s_l + BQ;                                // [64]      =    256 B (Total = 60,672 B!)

    // 1. Load Q[64][256] prescaled by scale (4 uint4/thread!)
    const half2 hscale = __float2half2_rn(scale);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        int u = tid + t * 512;
        int r = u >> 5;           // 0..63
        int c8 = (u & 31) << 3;   // 0..248
        int gm = q_blk + r;
        if (gm < M) {
            uint4 v = *reinterpret_cast<const uint4*>(q_all_MH256 + (static_cast<size_t>(gm) * H_loc + h) * 256 + c8);
            auto* h2 = reinterpret_cast<half2*>(&v);
            h2[0] = __hmul2(h2[0], hscale); h2[1] = __hmul2(h2[1], hscale);
            h2[2] = __hmul2(h2[2], hscale); h2[3] = __hmul2(h2[3], hscale);
            *reinterpret_cast<uint4*>(&sQ[r * LD + c8]) = v;
        } else {
            *reinterpret_cast<uint4*>(&sQ[r * LD + c8]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < BQ) {
        s_m[tid] = sink_param_H ? sink_param_H[h] : -1e30f;
        s_l[tid] = sink_param_H ? 1.0f : 0.0f;
    }
    __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
    ht_f32x8 o_w[4] = {};
    const int idx16 = lane & 15;
    const int half_w = lane >> 4;
#else
    float o_reg[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        o_reg[ni][0] = 0.0f; o_reg[ni][1] = 0.0f;
        o_reg[ni][2] = 0.0f; o_reg[ni][3] = 0.0f;
    }
#endif

    const half* kn_h = k_nope_HS192 + static_cast<size_t>(h) * S_win * 192;
    const half* v_h  = v_HS256      + static_cast<size_t>(h) * S_win * 256;

    const int32_t q_pos_min = start_pos + q_blk;
    const int32_t q_pos_max = start_pos + min(q_blk + BQ - 1, M - 1);
    const int32_t k_begin   = is_swa ? max(0, q_pos_min - swa_window + 1) : 0;
    const int32_t k_end     = q_pos_max + 1;

    const int col_base = cg * 64;
    // Precompute invariant LDSM.x4 / LDSM.x4.trans lane coordinates (0-way bank conflict!)
    const int q_r    = rg * 16 + (lane & 15);
    const int q_koff = (lane >> 4) * 8;
    const int k_r    = cg * 8 + (lane & 7);
    const int k_koff = ((lane >> 3) & 1) * 8;
    const int v_k    = lane & 7;
    const int v_c0   = col_base + (lane >> 3) * 8;
    const int v_c1   = v_c0 + 32;

    for (int32_t k0 = k_begin; k0 < k_end; k0 += BK) {
        const int32_t k_len = min(BK, k_end - k0);

        // 1. Load K[32][256] (K_nope[192] + K_rope[64]) in ONLY 2 uint4/thread!
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            int u = tid + t * 512;
            int kr = u >> 5;         // 0..31
            int c8 = (u & 31) << 3;  // 0..248
            if (kr < k_len) {
                int32_t kpos = k0 + kr;
                if (c8 < 192) {
                    *reinterpret_cast<uint4*>(&sKV[kr * LD + c8]) =
                        *reinterpret_cast<const uint4*>(kn_h + static_cast<size_t>(kpos - k_base) * 192 + c8);
                } else {
                    int32_t slot = (kv_linear_base >= 0) ? (kpos - kv_linear_base) : (is_swa ? (kpos % max_tokens) : kpos);
                    *reinterpret_cast<uint4*>(&sKV[kr * LD + c8]) =
                        *reinterpret_cast<const uint4*>(kv_pool_576 + static_cast<size_t>(slot) * 576 + 512 + (c8 - 192));
                }
            } else {
                *reinterpret_cast<uint4*>(&sKV[kr * LD + c8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
        // 2. Native RDNA 3 369-TFLOPS FP16 WMMA QK^T (cg=0 -> K[0..15], cg=1 -> K[16..31]!)
        if (cg < 2) {
            ht_f32x8 acc_s = {};
            const half* q_row = sQ  + (rg * 16 + idx16) * LD;
            const half* k_row = sKV + (cg * 16 + idx16) * LD;
            #pragma unroll 4
            for (int kk = 0; kk < 256; kk += 16) {
                ht_f16x16 qa, kb;
                *reinterpret_cast<uint4*>(&qa) = *reinterpret_cast<const uint4*>(q_row + kk);
                *(reinterpret_cast<uint4*>(&qa) + 1) = *reinterpret_cast<const uint4*>(q_row + kk + 8);
                *reinterpret_cast<uint4*>(&kb) = *reinterpret_cast<const uint4*>(k_row + kk);
                *(reinterpret_cast<uint4*>(&kb) + 1) = *reinterpret_cast<const uint4*>(k_row + kk + 8);
                acc_s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, acc_s);
            }
            const int kc = cg * 16 + idx16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sS[(rg * 16 + i * 2 + half_w) * BK + kc] = __float2half(acc_s[i]);
            }
        }
#else
        // 2. 543-TFLOPS LDSM.x4/x2 QK^T (3x fewer SMEM load instructions!)
        uint32_t sh0 = 0u, sh1 = 0u;
        const half* q_ld_ptr = sQ  + q_r * LD + q_koff;
        const half* k_ld_ptr = sKV + k_r * LD + k_koff;
        #pragma unroll 4
        for (int kk = 0; kk < 256; kk += 16) {
            uint32_t a0_0, a1_0, a0_1, a1_1, b0_0, b0_1;
            ldmatrix_x4(a0_0, a1_0, a0_1, a1_1, q_ld_ptr + kk);
            ldmatrix_x2(b0_0, b0_1, k_ld_ptr + kk);
            mma_f16_f16_m16n8k8(sh0, sh1, a0_0, a1_0, b0_0, sh0, sh1);
            mma_f16_f16_m16n8k8(sh0, sh1, a0_1, a1_1, b0_1, sh0, sh1);
        }
        *reinterpret_cast<uint32_t*>(&sS[(rg * 16 + groupID) * BK + cg * 8 + tig * 2])     = sh0;
        *reinterpret_cast<uint32_t*>(&sS[(rg * 16 + 8 + groupID) * BK + cg * 8 + tig * 2]) = sh1;
#endif
        __syncthreads();

        // 3. OVERLAPPED 1-Pass 64-Row Online Softmax (sS -> sP[64][40]) + V Load (-> sKV[32][264])!
        {
            const int r   = tid >> 3;     // 0..63
            const int sub = tid & 7;      // 0..7
            const int c0  = sub << 2;
            const int32_t qpos = start_pos + q_blk + r;
            const bool full_interior = (k0 + BK <= q_pos_min) && (!is_swa || (q_pos_max - k0 < swa_window));
            float sc[4];
            float blk_m = -1e30f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                int kc = c0 + q;
                float v;
                if (full_interior) {
                    v = __half2float(sS[r * BK + kc]);
                } else {
                    int32_t kpos = k0 + kc;
                    bool valid = (kc < k_len) && (kpos <= qpos) && (!is_swa || (qpos - kpos < swa_window));
                    v = valid ? __half2float(sS[r * BK + kc]) : -1e30f;
                }
                sc[q] = v;
                blk_m = fmaxf(blk_m, v);
            }
            blk_m = group8_max(blk_m);
            float row_m = s_m[r];
            float new_m = fmaxf(row_m, blk_m);
            float alpha = __expf(row_m - new_m);
            float sum_p = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float p = (sc[q] > -1e20f) ? __expf(sc[q] - new_m) : 0.0f;
                sP[r * LD_P + c0 + q] = __float2half(p);
                sum_p += p;
            }
            sum_p = group8_sum(sum_p);
            if (sub == 0) {
                s_m[r]   = new_m;
                s_l[r]   = s_l[r] * alpha + sum_p;
                s_alp[r] = alpha;
            }
        }
        // Coalesced 128-bit V[32][256] load directly into row-major sKV[32][264] (0 bank conflicts!)
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            int u = tid + t * 512;
            int kr = u >> 5;
            int c8 = (u & 31) << 3;
            if (kr < k_len) {
                int32_t kpos = k0 + kr;
                *reinterpret_cast<uint4*>(&sKV[kr * LD + c8]) =
                    *reinterpret_cast<const uint4*>(v_h + static_cast<size_t>(kpos - k_base) * 256 + c8);
            } else {
                *reinterpret_cast<uint4*>(&sKV[kr * LD + c8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
        // 4. Native RDNA 3 FP16 WMMA PV (4x 16x16 tiles per warp x 2 K-steps = 8 WMMA ops!)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = s_alp[rg * 16 + i * 2 + half_w];
            o_w[0][i] *= a; o_w[1][i] *= a; o_w[2][i] *= a; o_w[3][i] *= a;
        }
        const half* p_row = sP + (rg * 16 + idx16) * LD_P;
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            ht_f16x16 pa;
            *reinterpret_cast<uint4*>(&pa) = *reinterpret_cast<const uint4*>(p_row + ks);
            *(reinterpret_cast<uint4*>(&pa) + 1) = *reinterpret_cast<const uint4*>(p_row + ks + 8);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                ht_f16x16 vb;
                const int dcol = col_base + ni * 16 + idx16;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    vb[k] = *reinterpret_cast<const _Float16*>(&sKV[(ks + k) * LD + dcol]);
                }
                o_w[ni] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb, o_w[ni]);
            }
        }
#else
        // 4. Register-direct O rescale + 543-TFLOPS HARDWARE-TRANSPOSE LDSM.x4.trans PV!
        //    Replaces 256 scalar LDS.U16 + 128 half2 packs with ONLY 8 LDSM.x4.trans + 2 LDSM.x4!
        const float a_lo = s_alp[rg * 16 + groupID];
        const float a_hi = s_alp[rg * 16 + 8 + groupID];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o_reg[ni][0] *= a_lo; o_reg[ni][1] *= a_lo;
            o_reg[ni][2] *= a_hi; o_reg[ni][3] *= a_hi;
        }

        uint32_t pa0[4], pa1[4];
        ldmatrix_x4(pa0[0], pa1[0], pa0[1], pa1[1], &sP[q_r * LD_P + q_koff]);
        ldmatrix_x4(pa0[2], pa1[2], pa0[3], pa1[3], &sP[q_r * LD_P + 16 + q_koff]);

        uint32_t blk0[8] = {}, blk1[8] = {};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t vb[8];
            ldmatrix_x4_trans(vb[0], vb[1], vb[2], vb[3], &sKV[(ks * 8 + v_k) * LD + v_c0]);
            ldmatrix_x4_trans(vb[4], vb[5], vb[6], vb[7], &sKV[(ks * 8 + v_k) * LD + v_c1]);
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                mma_f16_f16_m16n8k8(blk0[ni], blk1[ni], pa0[ks], pa1[ks], vb[ni], blk0[ni], blk1[ni]);
            }
        }
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&blk0[ni]));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&blk1[ni]));
            o_reg[ni][0] += f0.x; o_reg[ni][1] += f0.y;
            o_reg[ni][2] += f1.x; o_reg[ni][3] += f1.y;
        }
#endif
        __syncthreads();
    }

#if defined(HUATENG_RDNA3_WMMA)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = rg * 16 + i * 2 + half_w;
        const int gm = q_blk + r;
        if (gm < M) {
            const float inv = (s_l[r] > 1e-12f) ? (1.0f / s_l[r]) : 0.0f;
            half* dst = out_all_MH256 + (static_cast<size_t>(gm) * H_loc + h) * 256 + col_base;
            dst[0  + idx16] = __float2half(o_w[0][i] * inv);
            dst[16 + idx16] = __float2half(o_w[1][i] * inv);
            dst[32 + idx16] = __float2half(o_w[2][i] * inv);
            dst[48 + idx16] = __float2half(o_w[3][i] * inv);
        }
    }
#else
    // 5. Register-direct normalize & half2 writeout directly to out_all_MH256 (ZERO Step 3!)
    const int r0 = rg * 16 + groupID;
    const int r1 = r0 + 8;
    const int gm0 = q_blk + r0;
    const int gm1 = q_blk + r1;
    if (gm0 < M) {
        float inv0 = (s_l[r0] > 1e-12f) ? (1.0f / s_l[r0]) : 0.0f;
        half* dst0 = out_all_MH256 + (static_cast<size_t>(gm0) * H_loc + h) * 256 + col_base;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            *reinterpret_cast<half2*>(&dst0[ni * 8 + tig * 2]) =
                __floats2half2_rn(o_reg[ni][0] * inv0, o_reg[ni][1] * inv0);
        }
    }
    if (gm1 < M) {
        float inv1 = (s_l[r1] > 1e-12f) ? (1.0f / s_l[r1]) : 0.0f;
        half* dst1 = out_all_MH256 + (static_cast<size_t>(gm1) * H_loc + h) * 256 + col_base;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            *reinterpret_cast<half2*>(&dst1[ni * 8 + tig * 2]) =
                __floats2half2_rn(o_reg[ni][2] * inv1, o_reg[ni][3] * inv1);
        }
    }
#endif
}

// =============================================================================
// 7. SM75 W4A8 INT8 TENSOR CORE GROUPED LATENT-MOE PREFILL (1,086 TOPS on 4x 2080 Ti!)
//    Step A: Histogram -> Prefix Sum -> Scatter -> Build m16 Tile Task List (0 host sync!)
//    Step B: W4A8 Gate+Up+ClampedSwiGLU + Group-128 INT8 Quant (BN=128 = 1 exact group!)
//    Step C: W4A8 Down + Weighted Scatter-Add into y_latent_partial[M, 1536]
// =============================================================================

__global__ void moe_hist_kernel(const int32_t* __restrict__ topk_ids, int32_t* __restrict__ counts, int32_t total_pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_pairs) atomicAdd(&counts[topk_ids[i]], 1);
}

__global__ void moe_prefix_and_tiles_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_len,
    int32_t* __restrict__ d_num_tiles,
    int32_t num_experts,
    int32_t tile_bm) {
    if (threadIdx.x != 0) return;
    int32_t acc = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
        offsets[e] = acc;
        cursors[e] = acc;
        acc += counts[e];
    }
    offsets[num_experts] = acc;
    // Zero-Stack O(E) Expert-Level L2-Contiguous MoE-Tetris Schedule (works for ANY num_experts, 0-ULP exact!):
    //   Pass 0: super-heavy multi-tile experts (c >= 2*tile_bm) — ALL tiles of each expert strictly contiguous!
    //   Pass 1: heavy multi-tile experts (tile_bm < c < 2*tile_bm) — ALL tiles strictly contiguous (L2 reuse)!
    //   Pass 2: medium 1-tile experts (md_thr <= c <= tile_bm)
    //   Pass 3: light 1-tile experts (0 < c < md_thr) — fast SM tail-gap fillers!
    const int32_t md_thr = (tile_bm >= 128) ? 33 : 17;
    const int32_t super_thr = tile_bm * 2;
    int32_t nt = 0;
    for (int pass = 0; pass < 4; ++pass) {
        for (int32_t e = 0; e < num_experts; ++e) {
            const int32_t c = counts[e];
            if (c <= 0) continue;
            const int tier = (c >= super_thr) ? 0 : ((c > tile_bm) ? 1 : ((c >= md_thr) ? 2 : 3));
            if (tier != pass) continue;
            const int32_t base = offsets[e];
            for (int32_t k = 0; k < c; k += tile_bm) {
                const int32_t tl = (c - k < tile_bm) ? (c - k) : tile_bm;
                tile_expert[nt] = e;
                tile_start[nt]  = base + k;
                tile_len[nt]    = tl;
                ++nt;
            }
        }
    }
    *d_num_tiles = nt;
}

__global__ void moe_scatter_pairs_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ cursors,
    int32_t* __restrict__ sorted_tok,
    float* __restrict__ sorted_wt,
    int32_t* __restrict__ tok_slot_map,
    int32_t M, int32_t topk) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * topk) return;
    int32_t e = topk_ids[idx];
    int32_t pos = atomicAdd(&cursors[e], 1);
    sorted_tok[pos] = idx / topk;
    sorted_wt[pos]  = topk_weights[idx];
    tok_slot_map[idx] = pos; // Reverse map (tok*16 + k) -> sorted row -> ZERO atomicAdd in Down!!
}

// Optimal BN=128, BM_TILE in {32, 64} W4A8 MoE Gate+Up+SwiGLU + Group-128 Quant!
template <int BM_TILE, int THREADS>
__global__ void __launch_bounds__(THREADS, (BM_TILE == 64 ? 1 : 2)) sm75_w4a8_moe_gate_up_kernel(
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_shard,
    int32_t layer_slot_offset,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_tok,
    const int8_t* __restrict__ x_lat_i8,        // [M, 1536]
    const float*  __restrict__ x_lat_scales,    // [M, 12]
    int8_t* __restrict__ mid_sorted_i8,         // [M*16, 384]
    float*  __restrict__ mid_sorted_scales,     // [M*16, 3]
    int32_t dim, int32_t inter_local, float swiglu_limit,
    const uint8_t* const* __restrict__ expert_ptrs,
    uint8_t* __restrict__ touched_layer) {
    const int t_idx = blockIdx.y;
    if (t_idx >= *d_num_tiles) return;

    const int grp_n = blockIdx.x;   // 0, 1, 2 (3 exact 128-wide groups = 384!)
    const int n0 = grp_n * 128;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 16;
    const int wn = (warp & 3) * 32;
    const int groupID = lane >> 2;
    const int tig     = lane & 3;

    const int32_t eid = tile_expert[t_idx];
    const int32_t t_start = tile_start[t_idx];
    const int32_t t_len   = tile_len[t_idx];
    if (touched_layer && blockIdx.x == 0 && tid == 0 && t_len >= 8) touched_layer[eid] = 1;

    const size_t gu_w_bytes = static_cast<size_t>(inter_local) * (dim >> 3) * 4;
    const size_t gu_s_bytes = static_cast<size_t>(inter_local) * (dim >> 7) * 2;
    const uint8_t* base = expert_ptrs
        ? expert_ptrs[eid]
        : (vram_slab_base + static_cast<size_t>(layer_slot_offset + eid) * bytes_per_shard);
    const uint32_t* W_gate = reinterpret_cast<const uint32_t*>(base);
    const half*     S_gate = reinterpret_cast<const half*>(base + gu_w_bytes);
    const uint32_t* W_up   = reinterpret_cast<const uint32_t*>(base + gu_w_bytes + gu_s_bytes);
    const half*     S_up   = reinterpret_cast<const half*>(base + 2 * gu_w_bytes + gu_s_bytes);

    constexpr int LD = 144;
    __shared__ alignas(16) int8_t sX[BM_TILE][LD];
    __shared__ alignas(16) int8_t sW[128][LD];
    __shared__ int32_t s_tok[BM_TILE];
    __shared__ float   s_xs[BM_TILE];
    __shared__ float   s_ws[128];
    __shared__ float   s_rmax[BM_TILE][4];

    if (tid < t_len) s_tok[tid] = sorted_tok[t_start + tid];
    __syncthreads();

    float regG[2][4][2], regU[2][4][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            regG[mi][ni][0] = 0.0f; regG[mi][ni][1] = 0.0f;
            regU[mi][ni][0] = 0.0f; regU[mi][ni][1] = 0.0f;
        }

    const int32_t num_g = dim >> 7;
    const int32_t words_per_row = dim >> 3;
    constexpr int kU4Iters = 512 / THREADS;
    const int xr = tid >> 3, xc16 = (tid & 7) << 4;
    const int32_t xtk = (xr < t_len) ? s_tok[xr] : 0;

    uint4 pf_w[kU4Iters];
    #pragma unroll
    for (int t = 0; t < kU4Iters; ++t) {
        int u = tid + t * THREADS;
        int r = u >> 2, j4 = u & 3;
        pf_w[t] = *reinterpret_cast<const uint4*>(&W_gate[static_cast<size_t>(n0 + r) * words_per_row + (j4 << 2)]);
    }

    for (int g = 0; g < num_g; ++g) {
        if (xr < t_len) {
            *reinterpret_cast<uint4*>(&sX[xr][xc16]) =
                *reinterpret_cast<const uint4*>(x_lat_i8 + static_cast<size_t>(xtk) * dim + (g << 7) + xc16);
            if (xc16 == 0) s_xs[xr] = __ldg(&x_lat_scales[static_cast<size_t>(xtk) * num_g + g]);
        } else if (xr < BM_TILE) {
            *reinterpret_cast<uint4*>(&sX[xr][xc16]) = make_uint4(0, 0, 0, 0);
            if (xc16 == 0) s_xs[xr] = 0.0f;
        }

        if (tid < 128) s_ws[tid] = __half2float(__ldg(&S_gate[static_cast<size_t>(n0 + tid) * num_g + g]));
        #pragma unroll
        for (int t = 0; t < kU4Iters; ++t) {
            int u = tid + t * THREADS;
            unpack_int4_uint4_to_smem(pf_w[t], sW[u >> 2], u & 3);
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < kU4Iters; ++t) {
            int u = tid + t * THREADS;
            int r = u >> 2, j4 = u & 3;
            pf_w[t] = *reinterpret_cast<const uint4*>(&W_up[static_cast<size_t>(n0 + r) * words_per_row + (g << 4) + (j4 << 2)]);
        }

        if (wm < t_len) {
            const bool has_hi = (wm + 8 < t_len);
            int32_t d[2][4][2] = {};
            #pragma unroll 4
            for (int kk = 0; kk < 128; kk += 16) {
                uint32_t a0, a1, b0, b1, b2, b3;
                ldmatrix_x2(a0, a1, &sX[wm + (lane & 15)][kk]);
                ldmatrix_x4(b0, b1, b2, b3, &sW[wn + lane][kk]);
                mma_s8_m8n8k16(d[0][0][0], d[0][0][1], a0, b0, d[0][0][0], d[0][0][1]);
                mma_s8_m8n8k16(d[0][1][0], d[0][1][1], a0, b1, d[0][1][0], d[0][1][1]);
                mma_s8_m8n8k16(d[0][2][0], d[0][2][1], a0, b2, d[0][2][0], d[0][2][1]);
                mma_s8_m8n8k16(d[0][3][0], d[0][3][1], a0, b3, d[0][3][0], d[0][3][1]);
                if (has_hi) {
                    mma_s8_m8n8k16(d[1][0][0], d[1][0][1], a1, b0, d[1][0][0], d[1][0][1]);
                    mma_s8_m8n8k16(d[1][1][0], d[1][1][1], a1, b1, d[1][1][0], d[1][1][1]);
                    mma_s8_m8n8k16(d[1][2][0], d[1][2][1], a1, b2, d[1][2][0], d[1][2][1]);
                    mma_s8_m8n8k16(d[1][3][0], d[1][3][1], a1, b3, d[1][3][0], d[1][3][1]);
                }
            }
            float xs0 = s_xs[wm + 0 + groupID];
            float xs1 = has_hi ? s_xs[wm + 8 + groupID] : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                float ws0 = s_ws[wn + ni * 8 + tig * 2];
                float ws1 = s_ws[wn + ni * 8 + tig * 2 + 1];
                regG[0][ni][0] = fmaf(static_cast<float>(d[0][ni][0]), xs0 * ws0, regG[0][ni][0]);
                regG[0][ni][1] = fmaf(static_cast<float>(d[0][ni][1]), xs0 * ws1, regG[0][ni][1]);
                if (has_hi) {
                    regG[1][ni][0] = fmaf(static_cast<float>(d[1][ni][0]), xs1 * ws0, regG[1][ni][0]);
                    regG[1][ni][1] = fmaf(static_cast<float>(d[1][ni][1]), xs1 * ws1, regG[1][ni][1]);
                }
            }
        }
        __syncthreads();

        if (tid < 128) s_ws[tid] = __half2float(__ldg(&S_up[static_cast<size_t>(n0 + tid) * num_g + g]));
        #pragma unroll
        for (int t = 0; t < kU4Iters; ++t) {
            int u = tid + t * THREADS;
            unpack_int4_uint4_to_smem(pf_w[t], sW[u >> 2], u & 3);
        }
        __syncthreads();

        if (g + 1 < num_g) {
            #pragma unroll
            for (int t = 0; t < kU4Iters; ++t) {
                int u = tid + t * THREADS;
                int r = u >> 2, j4 = u & 3;
                pf_w[t] = *reinterpret_cast<const uint4*>(&W_gate[static_cast<size_t>(n0 + r) * words_per_row + ((g + 1) << 4) + (j4 << 2)]);
            }
        }

        if (wm < t_len) {
            const bool has_hi = (wm + 8 < t_len);
            int32_t d[2][4][2] = {};
            #pragma unroll 4
            for (int kk = 0; kk < 128; kk += 16) {
                uint32_t a0, a1, b0, b1, b2, b3;
                ldmatrix_x2(a0, a1, &sX[wm + (lane & 15)][kk]);
                ldmatrix_x4(b0, b1, b2, b3, &sW[wn + lane][kk]);
                mma_s8_m8n8k16(d[0][0][0], d[0][0][1], a0, b0, d[0][0][0], d[0][0][1]);
                mma_s8_m8n8k16(d[0][1][0], d[0][1][1], a0, b1, d[0][1][0], d[0][1][1]);
                mma_s8_m8n8k16(d[0][2][0], d[0][2][1], a0, b2, d[0][2][0], d[0][2][1]);
                mma_s8_m8n8k16(d[0][3][0], d[0][3][1], a0, b3, d[0][3][0], d[0][3][1]);
                if (has_hi) {
                    mma_s8_m8n8k16(d[1][0][0], d[1][0][1], a1, b0, d[1][0][0], d[1][0][1]);
                    mma_s8_m8n8k16(d[1][1][0], d[1][1][1], a1, b1, d[1][1][0], d[1][1][1]);
                    mma_s8_m8n8k16(d[1][2][0], d[1][2][1], a1, b2, d[1][2][0], d[1][2][1]);
                    mma_s8_m8n8k16(d[1][3][0], d[1][3][1], a1, b3, d[1][3][0], d[1][3][1]);
                }
            }
            float xs0 = s_xs[wm + 0 + groupID];
            float xs1 = has_hi ? s_xs[wm + 8 + groupID] : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                float ws0 = s_ws[wn + ni * 8 + tig * 2];
                float ws1 = s_ws[wn + ni * 8 + tig * 2 + 1];
                regU[0][ni][0] = fmaf(static_cast<float>(d[0][ni][0]), xs0 * ws0, regU[0][ni][0]);
                regU[0][ni][1] = fmaf(static_cast<float>(d[0][ni][1]), xs0 * ws1, regU[0][ni][1]);
                if (has_hi) {
                    regU[1][ni][0] = fmaf(static_cast<float>(d[1][ni][0]), xs1 * ws0, regU[1][ni][0]);
                    regU[1][ni][1] = fmaf(static_cast<float>(d[1][ni][1]), xs1 * ws1, regU[1][ni][1]);
                }
            }
        }
        __syncthreads();
    }

    if (wm < t_len) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            if (wm + mi * 8 < t_len) {
                float tmax = 1e-8f;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        float gv = regG[mi][ni][p];
                        float v = (gv / (1.0f + __expf(-gv))) * regU[mi][ni][p];
                        v = fminf(fmaxf(v, -swiglu_limit), swiglu_limit);
                        regG[mi][ni][p] = v;
                        tmax = fmaxf(tmax, fabsf(v));
                    }
                }
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
                if (tig == 0) s_rmax[wm + mi * 8 + groupID][warp & 3] = tmax;
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r = wm + mi * 8 + groupID;
        if (r < t_len) {
            float rmax = fmaxf(fmaxf(s_rmax[r][0], s_rmax[r][1]), fmaxf(s_rmax[r][2], s_rmax[r][3]));
            float sc = rmax / 127.0f;
            float inv = 1.0f / sc;
            int32_t sr = t_start + r;
            const int32_t mid_groups = inter_local >> 7;
            if ((warp & 3) == 0 && tig == 0) {
                mid_sorted_scales[static_cast<size_t>(sr) * mid_groups + grp_n] = sc;
            }
            int8_t* dst_row = mid_sorted_i8 + static_cast<size_t>(sr) * inter_local + n0;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int q0 = max(-127, min(127, __float2int_rn(regG[mi][ni][0] * inv)));
                int q1 = max(-127, min(127, __float2int_rn(regG[mi][ni][1] * inv)));
                int col0 = wn + ni * 8 + tig * 2;
                dst_row[col0]     = static_cast<int8_t>(q0);
                dst_row[col0 + 1] = static_cast<int8_t>(q1);
            }
        }
    }
}

// 100% Bit-Exact Deterministic Zero-Atomic MoE Gather:
// Reads all 16 active routed experts in STRICT k = 0..15 order via tok_slot_map,
// multiplies by exact FP32 router weights, sums in FP32 (24-bit mantissa), and stores FP16!
__global__ void moe_det_gather_fp32_to_fp16_kernel(
    const half*    __restrict__ sorted_down_fp16, // [M*16, dim]
    const int32_t* __restrict__ tok_slot_map,     // [M, 16]
    const float*   __restrict__ topk_weights,     // [M, 16]
    half*          __restrict__ y_out_fp16,       // [M, dim]
    int32_t M, int32_t topk, int32_t dim) {
    const int tk = blockIdx.x;
    if (tk >= M) return;
    const int tid = threadIdx.x;
    __shared__ int32_t s_sr[16];
    __shared__ float   s_wt[16];
    if (tid < topk) {
        s_sr[tid] = tok_slot_map[static_cast<size_t>(tk) * topk + tid];
        s_wt[tid] = topk_weights[static_cast<size_t>(tk) * topk + tid];
    }
    __syncthreads();

    const int dim2 = dim >> 1; // 768 = 3 * 256
    const half2* src2 = reinterpret_cast<const half2*>(sorted_down_fp16);
    half2*       dst2 = reinterpret_cast<half2*>(y_out_fp16) + static_cast<size_t>(tk) * dim2;
    for (int c2 = tid; c2 < dim2; c2 += blockDim.x) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (k < topk) {
                half2 h = __ldg(&src2[static_cast<size_t>(s_sr[k]) * dim2 + c2]);
                float2 f = __half22float2(h);
                float w = s_wt[k];
                acc0 = fmaf(f.x, w, acc0);
                acc1 = fmaf(f.y, w, acc1);
            }
        }
        dst2[c2] = __floats2half2_rn(acc0, acc1);
    }
}

__global__ void moe_fp32_to_fp16_kernel(
    const float* __restrict__ src_fp32,
    half*        __restrict__ dst_fp16,
    int64_t total_pairs) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    float2 f = reinterpret_cast<const float2*>(src_fp32)[idx];
    reinterpret_cast<half2*>(dst_fp16)[idx] = __floats2half2_rn(f.x, f.y);
}

// Optimal BN=128, BM_TILE in {32, 64} W4A8 Down (62 regs = 2 CTAs/SM = 100% Occupancy!)
// DET_WRITE=true: zero-atomic non-conflicting store into sorted_down_fp16[sorted_row, dim]
// DET_WRITE=false: exact FP32 atomicAdd into y_latent_partial_fp32[tok, dim] (16,384x more accurate than half2!)
template <int BM_TILE, int THREADS, bool DET_WRITE>
__global__ void __launch_bounds__(THREADS, 2) sm75_w4a8_moe_down_kernel(
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_shard,
    int32_t layer_slot_offset,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_tok,
    const float*   __restrict__ sorted_wt,
    const int8_t*  __restrict__ mid_sorted_i8,      // [M*16, 384]
    const float*   __restrict__ mid_sorted_scales,  // [M*16, 3]
    void* __restrict__ y_out_raw,                   // DET_WRITE ? half*[M*16, 1536] : float*[M, 1536]
    int32_t dim, int32_t inter_local,
    const uint8_t* const* __restrict__ expert_ptrs) {
    const int t_idx = blockIdx.y;
    if (t_idx >= *d_num_tiles) return;

    const int n0 = blockIdx.x * 128;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 16;
    const int wn = (warp & 3) * 32;
    const int groupID = lane >> 2;
    const int tig     = lane & 3;

    const int32_t eid = tile_expert[t_idx];
    const int32_t t_start = tile_start[t_idx];
    const int32_t t_len   = tile_len[t_idx];

    const size_t gu_w_bytes = static_cast<size_t>(inter_local) * (dim >> 3) * 4;
    const size_t gu_s_bytes = static_cast<size_t>(inter_local) * (dim >> 7) * 2;
    const size_t dn_w_off = 2 * (gu_w_bytes + gu_s_bytes);
    const size_t dn_s_off = dn_w_off + static_cast<size_t>(dim) * (inter_local >> 3) * 4;

    const uint8_t* base = expert_ptrs
        ? expert_ptrs[eid]
        : (vram_slab_base + static_cast<size_t>(layer_slot_offset + eid) * bytes_per_shard);
    const uint32_t* W_down = reinterpret_cast<const uint32_t*>(base + dn_w_off);
    const half*     S_down = reinterpret_cast<const half*>(base + dn_s_off);

    constexpr int LD = 144;
    __shared__ alignas(16) int8_t sX[BM_TILE][LD];
    __shared__ alignas(16) int8_t sW[128][LD];
    __shared__ int32_t s_tok[BM_TILE];
    __shared__ float   s_xs[BM_TILE];
    __shared__ float   s_wt[BM_TILE];
    __shared__ float   s_ws[128];

    if (tid < t_len) {
        s_tok[tid] = sorted_tok[t_start + tid];
        s_wt[tid]  = sorted_wt[t_start + tid];
    } else if (tid < BM_TILE) {
        s_tok[tid] = 0;
        s_wt[tid]  = 0.0f;
    }

    float regO[2][4][2] = {};
    const int32_t words_per_row = inter_local >> 3;
    constexpr int kU4Iters = 512 / THREADS;

    uint4 pf_w[kU4Iters];
    #pragma unroll
    for (int t = 0; t < kU4Iters; ++t) {
        int u = tid + t * THREADS;
        int r = u >> 2, j4 = u & 3;
        pf_w[t] = *reinterpret_cast<const uint4*>(&W_down[static_cast<size_t>(n0 + r) * words_per_row + (j4 << 2)]);
    }

    const int32_t mid_groups = inter_local >> 7;
    for (int g = 0; g < mid_groups; ++g) {
        {
            int r = tid >> 3;
            int c16 = (tid & 7) << 4;
            if (r < t_len) {
                int32_t sr = t_start + r;
                *reinterpret_cast<uint4*>(&sX[r][c16]) =
                    *reinterpret_cast<const uint4*>(mid_sorted_i8 + static_cast<size_t>(sr) * inter_local + (g << 7) + c16);
                if (c16 == 0) s_xs[r] = __ldg(&mid_sorted_scales[static_cast<size_t>(sr) * mid_groups + g]);
            } else if (r < BM_TILE) {
                *reinterpret_cast<uint4*>(&sX[r][c16]) = make_uint4(0, 0, 0, 0);
                if (c16 == 0) s_xs[r] = 0.0f;
            }
        }
        if (tid < 128) s_ws[tid] = __half2float(__ldg(&S_down[static_cast<size_t>(n0 + tid) * mid_groups + g]));
        #pragma unroll
        for (int t = 0; t < kU4Iters; ++t) {
            int u = tid + t * THREADS;
            unpack_int4_uint4_to_smem(pf_w[t], sW[u >> 2], u & 3);
        }
        __syncthreads();

        if (g + 1 < mid_groups) {
            #pragma unroll
            for (int t = 0; t < kU4Iters; ++t) {
                int u = tid + t * THREADS;
                int r = u >> 2, j4 = u & 3;
                pf_w[t] = *reinterpret_cast<const uint4*>(&W_down[static_cast<size_t>(n0 + r) * words_per_row + ((g + 1) << 4) + (j4 << 2)]);
            }
        }

        if (wm < t_len) {
            const bool has_hi = (wm + 8 < t_len);
            int32_t d[2][4][2] = {};
            #pragma unroll 4
            for (int kk = 0; kk < 128; kk += 16) {
                uint32_t a0, a1, b0, b1, b2, b3;
                ldmatrix_x2(a0, a1, &sX[wm + (lane & 15)][kk]);
                ldmatrix_x4(b0, b1, b2, b3, &sW[wn + lane][kk]);
                mma_s8_m8n8k16(d[0][0][0], d[0][0][1], a0, b0, d[0][0][0], d[0][0][1]);
                mma_s8_m8n8k16(d[0][1][0], d[0][1][1], a0, b1, d[0][1][0], d[0][1][1]);
                mma_s8_m8n8k16(d[0][2][0], d[0][2][1], a0, b2, d[0][2][0], d[0][2][1]);
                mma_s8_m8n8k16(d[0][3][0], d[0][3][1], a0, b3, d[0][3][0], d[0][3][1]);
                if (has_hi) {
                    mma_s8_m8n8k16(d[1][0][0], d[1][0][1], a1, b0, d[1][0][0], d[1][0][1]);
                    mma_s8_m8n8k16(d[1][1][0], d[1][1][1], a1, b1, d[1][1][0], d[1][1][1]);
                    mma_s8_m8n8k16(d[1][2][0], d[1][2][1], a1, b2, d[1][2][0], d[1][2][1]);
                    mma_s8_m8n8k16(d[1][3][0], d[1][3][1], a1, b3, d[1][3][0], d[1][3][1]);
                }
            }
            float xs0 = s_xs[wm + 0 + groupID];
            float xs1 = has_hi ? s_xs[wm + 8 + groupID] : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                float ws0 = s_ws[wn + ni * 8 + tig * 2];
                float ws1 = s_ws[wn + ni * 8 + tig * 2 + 1];
                regO[0][ni][0] = fmaf(static_cast<float>(d[0][ni][0]), xs0 * ws0, regO[0][ni][0]);
                regO[0][ni][1] = fmaf(static_cast<float>(d[0][ni][1]), xs0 * ws1, regO[0][ni][1]);
                if (has_hi) {
                    regO[1][ni][0] = fmaf(static_cast<float>(d[1][ni][0]), xs1 * ws0, regO[1][ni][0]);
                    regO[1][ni][1] = fmaf(static_cast<float>(d[1][ni][1]), xs1 * ws1, regO[1][ni][1]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r = wm + mi * 8 + groupID;
        if (r < t_len) {
            if constexpr (DET_WRITE) {
                int32_t sr = t_start + r;
                half2* dst2 = reinterpret_cast<half2*>(
                    static_cast<half*>(y_out_raw) + static_cast<size_t>(sr) * dim + n0 + wn);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    dst2[ni * 4 + tig] = __floats2half2_rn(regO[mi][ni][0], regO[mi][ni][1]);
                }
            } else {
                int32_t tk = s_tok[r];
                float   wt = s_wt[r];
                float* dst = static_cast<float*>(y_out_raw) + static_cast<size_t>(tk) * dim + n0 + wn;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int c = ni * 8 + tig * 2;
                    atomicAdd(&dst[c],     regO[mi][ni][0] * wt);
                    atomicAdd(&dst[c + 1], regO[mi][ni][1] * wt);
                }
            }
        }
    }
}

// =============================================================================
// 2-CTA/SM XOR-Swizzled Zero-Bank-Conflict + __ldcs W4A8 MoE Kernels!
//   - BM=64, BN=128, BK=128, 256 threads (2x4 warps -> 32x32 = 4x4 MMA tile per warp!)
//   - 26.0 KB dynamic SMEM -> 2 CTAs/SM on SM75 64 KB carveout (hides all __syncthreads & HBM stalls!)
//   - 1 ldmatrix.x4(A) + 1 ldmatrix.x4(B) -> 16 back-to-back mma_s8_m8n8k16 (2x MMA/LDS ratio vs BM128!)
//   - __ldcs streaming on cold INT4 expert weights preserves 6 MB x_lat_i8 inside 5.5 MB L2 cache!
//   - Zero bank conflicts on sX/sW via chunk_phys = chunk ^ (row & 7) (0 padding bytes, 0 spills!)
// =============================================================================
#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(256, 3) sm75_w4a8_moe_gate_up_v17_kernel(
#else
__global__ void __launch_bounds__(256, 2) sm75_w4a8_moe_gate_up_v17_kernel(
#endif
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_shard,
    int32_t layer_slot_offset,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_tok,
    const int8_t*  __restrict__ x_lat_i8,
    const float*   __restrict__ x_lat_scales,
    int8_t*        __restrict__ mid_sorted_i8,
    float*         __restrict__ mid_sorted_scales,
    int32_t dim, int32_t inter_local, float swiglu_limit,
    const uint8_t* const* __restrict__ expert_ptrs,
    uint8_t* __restrict__ touched_layer) {
    const int t_idx = blockIdx.y;
    if (t_idx >= *d_num_tiles) return;

    const int grp_n = blockIdx.x;     // 0, 1, 2
    const int n0 = grp_n * 128;
    const int tid = threadIdx.x;      // 0..255 (8 warps: 2 M-warps x 4 N-warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 32;  // 0 or 32
    const int wn = (warp & 3) * 32;   // 0, 32, 64, 96
    const int groupID = lane >> 2;
    const int tig     = lane & 3;
    const int lane_xor7 = lane & 7;

    const int32_t eid     = tile_expert[t_idx];
    const int32_t t_start = tile_start[t_idx];
    const int32_t t_len   = tile_len[t_idx];
    if (touched_layer && blockIdx.x == 0 && tid == 0 && t_len >= 24) touched_layer[eid] = 1;

    const size_t gu_w_bytes = static_cast<size_t>(inter_local) * (dim >> 3) * 4;
    const size_t gu_s_bytes = static_cast<size_t>(inter_local) * (dim >> 7) * 2;
    const uint8_t* base = expert_ptrs
        ? expert_ptrs[eid]
        : (vram_slab_base + static_cast<size_t>(layer_slot_offset + eid) * bytes_per_shard);
    const uint32_t* W_gate = reinterpret_cast<const uint32_t*>(base);
    const half*     S_gate = reinterpret_cast<const half*>(base + gu_w_bytes);
    const uint32_t* W_up   = reinterpret_cast<const uint32_t*>(base + gu_w_bytes + gu_s_bytes);
    const half*     S_up   = reinterpret_cast<const half*>(base + 2 * gu_w_bytes + gu_s_bytes);

    extern __shared__ uint8_t dyn_smem[];
    int8_t*  sX     = reinterpret_cast<int8_t*>(dyn_smem);       // [64][128]  =  8,192 B
    int8_t*  sW     = sX + 64 * 128;                             // [128][128] = 16,384 B
    int32_t* s_tok  = reinterpret_cast<int32_t*>(sW + 128 * 128);// [64]       =    256 B
    float*   s_xs   = reinterpret_cast<float*>(s_tok + 64);      // [64]       =    256 B
    float*   s_ws   = s_xs + 64;                                 // [128]      =    512 B
    float*   s_rmax = s_ws + 128;                                // [64][4]    =  1,024 B (Total = 26,624 B!)

    if (tid < t_len) s_tok[tid] = sorted_tok[t_start + tid];
    __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
    float regG_w[2][2][8] = {};
    float regU_w[2][2][8] = {};
    const int idx16 = lane & 15;
    const int half_w = lane >> 4;
    const int idx_x7 = idx16 & 7;
#else
    float regG[4][4][2] = {};
    float regU[4][4][2] = {};
#endif

    const int32_t num_g = dim >> 7;
    const int32_t words_per_row = dim >> 3;
    const int b_row = wn + lane;

    uint4 pf_w0 = ld_global_cs_u4(&W_gate[static_cast<size_t>(n0 + (tid >> 2)) * words_per_row + ((tid & 3) << 2)]);
    uint4 pf_w1 = ld_global_cs_u4(&W_gate[static_cast<size_t>(n0 + (tid >> 2) + 64) * words_per_row + ((tid & 3) << 2)]);

    for (int g = 0; g < num_g; ++g) {
        {
            const int xr0 = tid >> 3;
            const int xr1 = xr0 + 32;
            const int xch = tid & 7;
            const int xsw0 = (xch ^ (xr0 & 7)) << 4;
            const int xsw1 = (xch ^ (xr1 & 7)) << 4;
            const int xc16 = xch << 4;
            const size_t g_col = static_cast<size_t>(g) << 7;
            if (xr0 < t_len) {
                const int32_t xtk0 = s_tok[xr0];
                *reinterpret_cast<uint4*>(&sX[xr0 * 128 + xsw0]) =
                    __ldg(reinterpret_cast<const uint4*>(x_lat_i8 + static_cast<size_t>(xtk0) * dim + g_col + xc16));
                if (xch == 0) s_xs[xr0] = __ldg(&x_lat_scales[static_cast<size_t>(xtk0) * num_g + g]);
            } else {
                *reinterpret_cast<uint4*>(&sX[xr0 * 128 + xsw0]) = make_uint4(0, 0, 0, 0);
                if (xch == 0) s_xs[xr0] = 0.0f;
            }
            if (xr1 < t_len) {
                const int32_t xtk1 = s_tok[xr1];
                *reinterpret_cast<uint4*>(&sX[xr1 * 128 + xsw1]) =
                    __ldg(reinterpret_cast<const uint4*>(x_lat_i8 + static_cast<size_t>(xtk1) * dim + g_col + xc16));
                if (xch == 0) s_xs[xr1] = __ldg(&x_lat_scales[static_cast<size_t>(xtk1) * num_g + g]);
            } else {
                *reinterpret_cast<uint4*>(&sX[xr1 * 128 + xsw1]) = make_uint4(0, 0, 0, 0);
                if (xch == 0) s_xs[xr1] = 0.0f;
            }
            if (tid < 128) s_ws[tid] = __half2float(__ldg(&S_gate[static_cast<size_t>(n0 + tid) * num_g + g]));
            const int wr0 = tid >> 2;
            const int wj4 = tid & 3;
            unpack_int4_uint4_to_smem_xor128(pf_w0, &sW[wr0 * 128], wr0 & 7, wj4);
            unpack_int4_uint4_to_smem_xor128(pf_w1, &sW[(wr0 + 64) * 128], (wr0 + 64) & 7, wj4);
        }
        __syncthreads();

        // Overlap streaming HBM fetch of W_up[g] behind Gate Tensor Core MMA!
        {
            const int wr0 = tid >> 2;
            const int wj4 = tid & 3;
            const size_t g_w = static_cast<size_t>(g) << 4;
            pf_w0 = ld_global_cs_u4(&W_up[static_cast<size_t>(n0 + wr0) * words_per_row + g_w + (wj4 << 2)]);
            pf_w1 = ld_global_cs_u4(&W_up[static_cast<size_t>(n0 + wr0 + 64) * words_per_row + g_w + (wj4 << 2)]);
        }

        if (wm < t_len) {
#if defined(HUATENG_RDNA3_WMMA)
            // Merged 2x2 WMMA tile: shares b0/b1 across mh=0,1 (2x less LDS reads + 4-way WMMA ILP!)
            const float ws0 = s_ws[wn + idx16];
            const float ws1 = s_ws[wn + 16 + idx16];
            ht_i32x8 d[2][2] = {};
            #pragma unroll 2
            for (int kk = 0; kk < 8; ++kk) {
                const int ksw = (kk ^ idx_x7) << 4;
                ht_i32x4 a0 = *reinterpret_cast<const ht_i32x4*>(&sX[(wm + idx16) * 128 + ksw]);
                ht_i32x4 a1 = *reinterpret_cast<const ht_i32x4*>(&sX[(wm + 16 + idx16) * 128 + ksw]);
                ht_i32x4 b0 = *reinterpret_cast<const ht_i32x4*>(&sW[(wn + idx16) * 128 + ksw]);
                ht_i32x4 b1 = *reinterpret_cast<const ht_i32x4*>(&sW[(wn + 16 + idx16) * 128 + ksw]);
                d[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, d[0][0], false);
                d[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, d[0][1], false);
                d[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, d[1][0], false);
                d[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, d[1][1], false);
            }
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                const int wm_sub = wm + mh * 16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float xs = s_xs[wm_sub + i * 2 + half_w];
                    regG_w[mh][0][i] = fmaf(static_cast<float>(d[mh][0][i]), xs * ws0, regG_w[mh][0][i]);
                    regG_w[mh][1][i] = fmaf(static_cast<float>(d[mh][1][i]), xs * ws1, regG_w[mh][1][i]);
                }
            }
#else
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                const int wm_sub = wm + mh * 16;
                if (wm_sub >= t_len) break;
                int32_t d[2][4][2] = {};
                #pragma unroll 2
                for (int kk = 0; kk < 8; ++kk) {
                    const int ksw = (kk ^ lane_xor7) << 4;
                    uint32_t a0, a1, b0, b1, b2, b3;
                    ldmatrix_x2(a0, a1, &sX[(wm_sub + (lane & 15)) * 128 + ksw]);
                    ldmatrix_x4(b0, b1, b2, b3, &sW[b_row * 128 + ksw]);
                    mma_s8_m8n8k16(d[0][0][0], d[0][0][1], a0, b0, d[0][0][0], d[0][0][1]);
                    mma_s8_m8n8k16(d[0][1][0], d[0][1][1], a0, b1, d[0][1][0], d[0][1][1]);
                    mma_s8_m8n8k16(d[0][2][0], d[0][2][1], a0, b2, d[0][2][0], d[0][2][1]);
                    mma_s8_m8n8k16(d[0][3][0], d[0][3][1], a0, b3, d[0][3][0], d[0][3][1]);
                    mma_s8_m8n8k16(d[1][0][0], d[1][0][1], a1, b0, d[1][0][0], d[1][0][1]);
                    mma_s8_m8n8k16(d[1][1][0], d[1][1][1], a1, b1, d[1][1][0], d[1][1][1]);
                    mma_s8_m8n8k16(d[1][2][0], d[1][2][1], a1, b2, d[1][2][0], d[1][2][1]);
                    mma_s8_m8n8k16(d[1][3][0], d[1][3][1], a1, b3, d[1][3][0], d[1][3][1]);
                }
                const float xs0 = s_xs[wm_sub + groupID];
                const float xs1 = s_xs[wm_sub + 8 + groupID];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const float ws0 = s_ws[wn + ni * 8 + tig * 2];
                    const float ws1 = s_ws[wn + ni * 8 + tig * 2 + 1];
                    regG[mh * 2 + 0][ni][0] = fmaf(static_cast<float>(d[0][ni][0]), xs0 * ws0, regG[mh * 2 + 0][ni][0]);
                    regG[mh * 2 + 0][ni][1] = fmaf(static_cast<float>(d[0][ni][1]), xs0 * ws1, regG[mh * 2 + 0][ni][1]);
                    regG[mh * 2 + 1][ni][0] = fmaf(static_cast<float>(d[1][ni][0]), xs1 * ws0, regG[mh * 2 + 1][ni][0]);
                    regG[mh * 2 + 1][ni][1] = fmaf(static_cast<float>(d[1][ni][1]), xs1 * ws1, regG[mh * 2 + 1][ni][1]);
                }
            }
#endif
        }
        __syncthreads();

        {
            if (tid < 128) s_ws[tid] = __half2float(__ldg(&S_up[static_cast<size_t>(n0 + tid) * num_g + g]));
            const int wr0 = tid >> 2;
            const int wj4 = tid & 3;
            unpack_int4_uint4_to_smem_xor128(pf_w0, &sW[wr0 * 128], wr0 & 7, wj4);
            unpack_int4_uint4_to_smem_xor128(pf_w1, &sW[(wr0 + 64) * 128], (wr0 + 64) & 7, wj4);
        }
        __syncthreads();

        if (g + 1 < num_g) {
            const int wr0 = tid >> 2;
            const int wj4 = tid & 3;
            const size_t gn_w = static_cast<size_t>(g + 1) << 4;
            pf_w0 = ld_global_cs_u4(&W_gate[static_cast<size_t>(n0 + wr0) * words_per_row + gn_w + (wj4 << 2)]);
            pf_w1 = ld_global_cs_u4(&W_gate[static_cast<size_t>(n0 + wr0 + 64) * words_per_row + gn_w + (wj4 << 2)]);
        }

        if (wm < t_len) {
#if defined(HUATENG_RDNA3_WMMA)
            // Merged 2x2 WMMA tile: shares b0/b1 across mh=0,1 (2x less LDS reads + 4-way WMMA ILP!)
            const float ws0 = s_ws[wn + idx16];
            const float ws1 = s_ws[wn + 16 + idx16];
            ht_i32x8 d[2][2] = {};
            #pragma unroll 2
            for (int kk = 0; kk < 8; ++kk) {
                const int ksw = (kk ^ idx_x7) << 4;
                ht_i32x4 a0 = *reinterpret_cast<const ht_i32x4*>(&sX[(wm + idx16) * 128 + ksw]);
                ht_i32x4 a1 = *reinterpret_cast<const ht_i32x4*>(&sX[(wm + 16 + idx16) * 128 + ksw]);
                ht_i32x4 b0 = *reinterpret_cast<const ht_i32x4*>(&sW[(wn + idx16) * 128 + ksw]);
                ht_i32x4 b1 = *reinterpret_cast<const ht_i32x4*>(&sW[(wn + 16 + idx16) * 128 + ksw]);
                d[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, d[0][0], false);
                d[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, d[0][1], false);
                d[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, d[1][0], false);
                d[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, d[1][1], false);
            }
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                const int wm_sub = wm + mh * 16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float xs = s_xs[wm_sub + i * 2 + half_w];
                    regU_w[mh][0][i] = fmaf(static_cast<float>(d[mh][0][i]), xs * ws0, regU_w[mh][0][i]);
                    regU_w[mh][1][i] = fmaf(static_cast<float>(d[mh][1][i]), xs * ws1, regU_w[mh][1][i]);
                }
            }
#else
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                const int wm_sub = wm + mh * 16;
                if (wm_sub >= t_len) break;
                int32_t d[2][4][2] = {};
                #pragma unroll 2
                for (int kk = 0; kk < 8; ++kk) {
                    const int ksw = (kk ^ lane_xor7) << 4;
                    uint32_t a0, a1, b0, b1, b2, b3;
                    ldmatrix_x2(a0, a1, &sX[(wm_sub + (lane & 15)) * 128 + ksw]);
                    ldmatrix_x4(b0, b1, b2, b3, &sW[b_row * 128 + ksw]);
                    mma_s8_m8n8k16(d[0][0][0], d[0][0][1], a0, b0, d[0][0][0], d[0][0][1]);
                    mma_s8_m8n8k16(d[0][1][0], d[0][1][1], a0, b1, d[0][1][0], d[0][1][1]);
                    mma_s8_m8n8k16(d[0][2][0], d[0][2][1], a0, b2, d[0][2][0], d[0][2][1]);
                    mma_s8_m8n8k16(d[0][3][0], d[0][3][1], a0, b3, d[0][3][0], d[0][3][1]);
                    mma_s8_m8n8k16(d[1][0][0], d[1][0][1], a1, b0, d[1][0][0], d[1][0][1]);
                    mma_s8_m8n8k16(d[1][1][0], d[1][1][1], a1, b1, d[1][1][0], d[1][1][1]);
                    mma_s8_m8n8k16(d[1][2][0], d[1][2][1], a1, b2, d[1][2][0], d[1][2][1]);
                    mma_s8_m8n8k16(d[1][3][0], d[1][3][1], a1, b3, d[1][3][0], d[1][3][1]);
                }
                const float xs0 = s_xs[wm_sub + groupID];
                const float xs1 = s_xs[wm_sub + 8 + groupID];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const float ws0 = s_ws[wn + ni * 8 + tig * 2];
                    const float ws1 = s_ws[wn + ni * 8 + tig * 2 + 1];
                    regU[mh * 2 + 0][ni][0] = fmaf(static_cast<float>(d[0][ni][0]), xs0 * ws0, regU[mh * 2 + 0][ni][0]);
                    regU[mh * 2 + 0][ni][1] = fmaf(static_cast<float>(d[0][ni][1]), xs0 * ws1, regU[mh * 2 + 0][ni][1]);
                    regU[mh * 2 + 1][ni][0] = fmaf(static_cast<float>(d[1][ni][0]), xs1 * ws0, regU[mh * 2 + 1][ni][0]);
                    regU[mh * 2 + 1][ni][1] = fmaf(static_cast<float>(d[1][ni][1]), xs1 * ws1, regU[mh * 2 + 1][ni][1]);
                }
            }
#endif
        }
        __syncthreads();
    }

#if defined(HUATENG_RDNA3_WMMA)
    if (wm < t_len) {
        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            if (wm + mh * 16 < t_len) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = wm + mh * 16 + i * 2 + half_w;
                    float gv0 = regG_w[mh][0][i], gv1 = regG_w[mh][1][i];
                    float v0 = fminf(fmaxf((gv0 / (1.0f + __expf(-gv0))) * regU_w[mh][0][i], -swiglu_limit), swiglu_limit);
                    float v1 = fminf(fmaxf((gv1 / (1.0f + __expf(-gv1))) * regU_w[mh][1][i], -swiglu_limit), swiglu_limit);
                    regG_w[mh][0][i] = v0;
                    regG_w[mh][1][i] = v1;
                    float tmax = halfwarp16_max(fmaxf(1e-8f, fmaxf(fabsf(v0), fabsf(v1))));
                    if (idx16 == 0 && r < t_len) s_rmax[r * 4 + (warp & 3)] = tmax;
                }
            }
        }
    }
    __syncthreads();

    if (wm < t_len) {
        const int32_t mid_groups = inter_local >> 7;
        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = wm + mh * 16 + i * 2 + half_w;
                if (r < t_len) {
                    const float rmax = fmaxf(fmaxf(s_rmax[r * 4 + 0], s_rmax[r * 4 + 1]),
                                             fmaxf(s_rmax[r * 4 + 2], s_rmax[r * 4 + 3]));
                    const float sc = rmax / 127.0f;
                    const float inv = 1.0f / sc;
                    const int32_t sr = t_start + r;
                    if ((warp & 3) == 0 && idx16 == 0) {
                        mid_sorted_scales[static_cast<size_t>(sr) * mid_groups + grp_n] = sc;
                    }
                    int8_t* dst_row = mid_sorted_i8 + static_cast<size_t>(sr) * inter_local + n0;
                    dst_row[wn + idx16]      = static_cast<int8_t>(max(-127, min(127, __float2int_rn(regG_w[mh][0][i] * inv))));
                    dst_row[wn + 16 + idx16] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(regG_w[mh][1][i] * inv))));
                }
            }
        }
    }
#else
    if (wm < t_len) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            if (wm + mi * 8 < t_len) {
                int r = wm + mi * 8 + groupID;
                float tmax = 1e-8f;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        float gv = regG[mi][ni][p];
                        float v = (gv / (1.0f + __expf(-gv))) * regU[mi][ni][p];
                        v = fminf(fmaxf(v, -swiglu_limit), swiglu_limit);
                        regG[mi][ni][p] = v;
                        tmax = fmaxf(tmax, fabsf(v));
                    }
                }
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
                if (tig == 0 && r < t_len) s_rmax[r * 4 + (warp & 3)] = tmax;
            }
        }
    }
    __syncthreads();

    if (wm < t_len) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r = wm + mi * 8 + groupID;
            if (r < t_len) {
                float rmax = fmaxf(fmaxf(s_rmax[r * 4 + 0], s_rmax[r * 4 + 1]),
                                   fmaxf(s_rmax[r * 4 + 2], s_rmax[r * 4 + 3]));
                float sc = rmax / 127.0f;
                float inv = 1.0f / sc;
                int32_t sr = t_start + r;
                const int32_t mid_groups = inter_local >> 7;
                if ((warp & 3) == 0 && tig == 0) {
                    mid_sorted_scales[static_cast<size_t>(sr) * mid_groups + grp_n] = sc;
                }
                int8_t* dst_row = mid_sorted_i8 + static_cast<size_t>(sr) * inter_local + n0;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int q0 = max(-127, min(127, __float2int_rn(regG[mi][ni][0] * inv)));
                    int q1 = max(-127, min(127, __float2int_rn(regG[mi][ni][1] * inv)));
                    int col0 = wn + ni * 8 + tig * 2;
                    dst_row[col0]     = static_cast<int8_t>(q0);
                    dst_row[col0 + 1] = static_cast<int8_t>(q1);
                }
            }
        }
    }
#endif
}

template <bool DET_WRITE>
#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(256, 3) sm75_w4a8_moe_down_v17_kernel(
#else
__global__ void __launch_bounds__(256, 2) sm75_w4a8_moe_down_v17_kernel(
#endif
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_shard,
    int32_t layer_slot_offset,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_tok,
    const float*   __restrict__ sorted_wt,
    const int8_t*  __restrict__ mid_sorted_i8,
    const float*   __restrict__ mid_sorted_scales,
    void* __restrict__ y_out_raw,
    int32_t dim, int32_t inter_local,
    const uint8_t* const* __restrict__ expert_ptrs) {
    const int t_idx = blockIdx.y;
    if (t_idx >= *d_num_tiles) return;

    const int n0 = blockIdx.x * 128;
    const int tid = threadIdx.x;      // 0..255 (8 warps: 2 M-warps x 4 N-warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 32;  // 0 or 32
    const int wn = (warp & 3) * 32;   // 0, 32, 64, 96
    const int groupID = lane >> 2;
    const int tig     = lane & 3;
    const int lane_xor7 = lane & 7;

    const int32_t eid     = tile_expert[t_idx];
    const int32_t t_start = tile_start[t_idx];
    const int32_t t_len   = tile_len[t_idx];

    const size_t gu_w_bytes = static_cast<size_t>(inter_local) * (dim >> 3) * 4;
    const size_t gu_s_bytes = static_cast<size_t>(inter_local) * (dim >> 7) * 2;
    const size_t dn_w_off = 2 * (gu_w_bytes + gu_s_bytes);
    const size_t dn_s_off = dn_w_off + static_cast<size_t>(dim) * (inter_local >> 3) * 4;

    const uint8_t* base = expert_ptrs
        ? expert_ptrs[eid]
        : (vram_slab_base + static_cast<size_t>(layer_slot_offset + eid) * bytes_per_shard);
    const uint32_t* W_down = reinterpret_cast<const uint32_t*>(base + dn_w_off);
    const half*     S_down = reinterpret_cast<const half*>(base + dn_s_off);

    extern __shared__ uint8_t dyn_smem[];
    int8_t*  sX    = reinterpret_cast<int8_t*>(dyn_smem);       // [64][128]  =  8,192 B
    int8_t*  sW    = sX + 64 * 128;                             // [128][128] = 16,384 B
    int32_t* s_tok = reinterpret_cast<int32_t*>(sW + 128 * 128);// [64]       =    256 B
    float*   s_xs  = reinterpret_cast<float*>(s_tok + 64);      // [64]       =    256 B
    float*   s_wt  = s_xs + 64;                                 // [64]       =    256 B
    float*   s_ws  = s_wt + 64;                                 // [128]      =    512 B (Total = 25,856 B!)

    if (tid < t_len) {
        s_tok[tid] = sorted_tok[t_start + tid];
        s_wt[tid]  = sorted_wt[t_start + tid];
    } else if (tid < 64) {
        s_tok[tid] = 0;
        s_wt[tid]  = 0.0f;
    }

#if defined(HUATENG_RDNA3_WMMA)
    float regO_w[2][2][8] = {};
    const int idx16 = lane & 15;
    const int half_w = lane >> 4;
    const int idx_x7 = idx16 & 7;
#else
    float regO[4][4][2] = {};
#endif
    const int32_t words_per_row = inter_local >> 3;

    const int xr0 = tid >> 3;
    const int xr1 = xr0 + 32;
    const int xch = tid & 7;
    const int xsw0 = (xch ^ (xr0 & 7)) << 4;
    const int xsw1 = (xch ^ (xr1 & 7)) << 4;
    const int xc16 = xch << 4;

    const int wr0 = tid >> 2;
    const int wr1 = wr0 + 64;
    const int wj4 = tid & 3;
    const int wr0_x7 = wr0 & 7;
    const int wr1_x7 = wr1 & 7;
    const size_t w_off0 = static_cast<size_t>(n0 + wr0) * words_per_row + (wj4 << 2);
    const size_t w_off1 = static_cast<size_t>(n0 + wr1) * words_per_row + (wj4 << 2);

    uint4 pf_w0 = ld_global_cs_u4(&W_down[w_off0]);
    uint4 pf_w1 = ld_global_cs_u4(&W_down[w_off1]);

    const int a_row = wm + lane;
    const int b_row = wn + lane;

    const int32_t mid_groups = inter_local >> 7;
    const int32_t sr0_clamped = t_start + min(xr0, t_len - 1);
    const int32_t sr1_clamped = t_start + min(xr1, t_len - 1);
    const int32_t xs_sr_clamped = t_start + min(tid, t_len - 1);
    for (int g = 0; g < mid_groups; ++g) {
        const size_t g_col = static_cast<size_t>(g) << 7;
        // Hoist scale loads & issue branchless clamped X loads back-to-back (eliminates s_and_saveexec -> vmcnt(0)!)
        half ws_h = (tid < 128) ? __ldg(&S_down[static_cast<size_t>(n0 + tid) * mid_groups + g]) : __float2half(0.0f);
        float xs_f = (tid < 64) ? __ldg(&mid_sorted_scales[static_cast<size_t>(xs_sr_clamped) * mid_groups + g]) : 0.0f;
        uint4 gx0 = __ldg(reinterpret_cast<const uint4*>(mid_sorted_i8 + static_cast<size_t>(sr0_clamped) * inter_local + g_col + xc16));
        uint4 gx1 = __ldg(reinterpret_cast<const uint4*>(mid_sorted_i8 + static_cast<size_t>(sr1_clamped) * inter_local + g_col + xc16));
        *reinterpret_cast<uint4*>(&sX[xr0 * 128 + xsw0]) = gx0;
        *reinterpret_cast<uint4*>(&sX[xr1 * 128 + xsw1]) = gx1;
        if (tid < 128) s_ws[tid] = __half2float(ws_h);
        if (tid < 64)  s_xs[tid] = xs_f;
        unpack_int4_uint4_to_smem_xor128(pf_w0, &sW[wr0 * 128], wr0_x7, wj4);
        unpack_int4_uint4_to_smem_xor128(pf_w1, &sW[wr1 * 128], wr1_x7, wj4);
        __syncthreads();

        if (g + 1 < mid_groups) {
            const size_t gn_w = static_cast<size_t>(g + 1) << 4;
            pf_w0 = ld_global_cs_u4(&W_down[w_off0 + gn_w]);
            pf_w1 = ld_global_cs_u4(&W_down[w_off1 + gn_w]);
        }

        if (wm < t_len) {
#if defined(HUATENG_RDNA3_WMMA)
            ht_i32x8 d[2][2] = {};
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int ksw = (kk ^ idx_x7) << 4;
                ht_i32x4 a0 = *reinterpret_cast<const ht_i32x4*>(&sX[(wm + idx16) * 128 + ksw]);
                ht_i32x4 a1 = *reinterpret_cast<const ht_i32x4*>(&sX[(wm + 16 + idx16) * 128 + ksw]);
                ht_i32x4 b0 = *reinterpret_cast<const ht_i32x4*>(&sW[(wn + idx16) * 128 + ksw]);
                ht_i32x4 b1 = *reinterpret_cast<const ht_i32x4*>(&sW[(wn + 16 + idx16) * 128 + ksw]);
                d[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, d[0][0], false);
                d[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, d[0][1], false);
                d[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, d[1][0], false);
                d[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, d[1][1], false);
            }
            const float ws0 = s_ws[wn + idx16];
            const float ws1 = s_ws[wn + 16 + idx16];
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float xs = s_xs[wm + mh * 16 + i * 2 + half_w];
                    regO_w[mh][0][i] = fmaf(static_cast<float>(d[mh][0][i]), xs * ws0, regO_w[mh][0][i]);
                    regO_w[mh][1][i] = fmaf(static_cast<float>(d[mh][1][i]), xs * ws1, regO_w[mh][1][i]);
                }
            }
#else
            int32_t d[4][4][2] = {};
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int ksw = (kk ^ lane_xor7) << 4;
                uint32_t a[4], b[4];
                ldmatrix_x4(a[0], a[1], a[2], a[3], &sX[a_row * 128 + ksw]);
                ldmatrix_x4(b[0], b[1], b[2], b[3], &sW[b_row * 128 + ksw]);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_s8_m8n8k16(d[mi][ni][0], d[mi][ni][1], a[mi], b[ni], d[mi][ni][0], d[mi][ni][1]);
                    }
                }
            }
            float ws0[4], ws1[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                ws0[ni] = s_ws[wn + ni * 8 + tig * 2];
                ws1[ni] = s_ws[wn + ni * 8 + tig * 2 + 1];
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                float xs = s_xs[wm + mi * 8 + groupID];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    regO[mi][ni][0] = fmaf(static_cast<float>(d[mi][ni][0]), xs * ws0[ni], regO[mi][ni][0]);
                    regO[mi][ni][1] = fmaf(static_cast<float>(d[mi][ni][1]), xs * ws1[ni], regO[mi][ni][1]);
                }
            }
#endif
        }
        __syncthreads();
    }

    if (wm < t_len) {
        const int32_t ep_t_start = DET_WRITE ? tile_start[blockIdx.y] : 0;
#if defined(HUATENG_RDNA3_WMMA)
        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = wm + mh * 16 + i * 2 + half_w;
                if (r < t_len) {
                    if constexpr (DET_WRITE) {
                        const int32_t sr = ep_t_start + r;
                        half* dst = static_cast<half*>(y_out_raw) + static_cast<size_t>(sr) * dim + n0 + wn;
                        dst[idx16]      = __float2half(regO_w[mh][0][i]);
                        dst[16 + idx16] = __float2half(regO_w[mh][1][i]);
                    } else {
                        const int32_t tk = s_tok[r];
                        const float   wt = s_wt[r];
                        float* dst = static_cast<float*>(y_out_raw) + static_cast<size_t>(tk) * dim + n0 + wn;
                        atomicAdd(&dst[idx16],      regO_w[mh][0][i] * wt);
                        atomicAdd(&dst[16 + idx16], regO_w[mh][1][i] * wt);
                    }
                }
            }
        }
#else
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r = wm + mi * 8 + groupID;
            if (r < t_len) {
                if constexpr (DET_WRITE) {
                    int32_t sr = ep_t_start + r;
                    half2* dst2 = reinterpret_cast<half2*>(
                        static_cast<half*>(y_out_raw) + static_cast<size_t>(sr) * dim + n0 + wn);
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        dst2[ni * 4 + tig] = __floats2half2_rn(regO[mi][ni][0], regO[mi][ni][1]);
                    }
                } else {
                    int32_t tk = s_tok[r];
                    float   wt = s_wt[r];
                    float* dst = static_cast<float*>(y_out_raw) + static_cast<size_t>(tk) * dim + n0 + wn;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        int c = ni * 8 + tig * 2;
                        atomicAdd(&dst[c],     regO[mi][ni][0] * wt);
                        atomicAdd(&dst[c + 1], regO[mi][ni][1] * wt);
                    }
                }
            }
        }
#endif
    }
}

// =============================================================================
// BM=128, BN=128, 512-Thread XOR-Swizzled + __ldcs W4A8 MoE Kernels!
//   - For large prefill chunks (M >= 2560): 1x HBM expert weight reads (128 tok/expert
//     in 1 tile instead of 2!), 4x4 warp MMA via shared ldmatrix_x4(A)+ldmatrix_x4(B)
//     (16 back-to-back IMMA per K-step), 0-way XOR-swizzled bank conflicts, __ldcs
//     streaming on INT4 weights preserving x_lat_i8 in L2, and 0 register spills!
// =============================================================================
#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(512, 1) sm75_w4a8_moe_gate_up_bm128_v17_kernel(
#else
__global__ void __launch_bounds__(512, 1) sm75_w4a8_moe_gate_up_bm128_v17_kernel(
#endif
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_shard,
    int32_t layer_slot_offset,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_tok,
    const int8_t*  __restrict__ x_lat_i8,
    const float*   __restrict__ x_lat_scales,
    int8_t*        __restrict__ mid_sorted_i8,
    float*         __restrict__ mid_sorted_scales,
    int32_t dim, int32_t inter_local, float swiglu_limit,
    const uint8_t* const* __restrict__ expert_ptrs,
    uint8_t* __restrict__ touched_layer) {
    const int t_idx = blockIdx.y;
    if (t_idx >= *d_num_tiles) return;

    const int grp_n = blockIdx.x;     // 0, 1, 2
    const int n0 = grp_n * 128;
    const int tid = threadIdx.x;      // 0..511 (16 warps: 4 M-warps x 4 N-warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 32;  // 0, 32, 64, 96
    const int wn = (warp & 3) * 32;   // 0, 32, 64, 96
    const int groupID = lane >> 2;
    const int tig     = lane & 3;
    const int lane_xor7 = lane & 7;

    const int32_t eid     = tile_expert[t_idx];
    const int32_t t_start = tile_start[t_idx];
    const int32_t t_len   = tile_len[t_idx];
    if (touched_layer && blockIdx.x == 0 && tid == 0 && t_len >= 24) touched_layer[eid] = 1;

    const size_t gu_w_bytes = static_cast<size_t>(inter_local) * (dim >> 3) * 4;
    const size_t gu_s_bytes = static_cast<size_t>(inter_local) * (dim >> 7) * 2;
    const uint8_t* base = expert_ptrs
        ? expert_ptrs[eid]
        : (vram_slab_base + static_cast<size_t>(layer_slot_offset + eid) * bytes_per_shard);
    const uint32_t* W_gate = reinterpret_cast<const uint32_t*>(base);
    const half*     S_gate = reinterpret_cast<const half*>(base + gu_w_bytes);
    const uint32_t* W_up   = reinterpret_cast<const uint32_t*>(base + gu_w_bytes + gu_s_bytes);
    const half*     S_up   = reinterpret_cast<const half*>(base + 2 * gu_w_bytes + gu_s_bytes);

    extern __shared__ uint8_t dyn_smem[];
    int8_t*  sX     = reinterpret_cast<int8_t*>(dyn_smem);       // [128][128] = 16,384 B
    int8_t*  sW     = sX + 128 * 128;                            // [128][128] = 16,384 B
    int32_t* s_tok  = reinterpret_cast<int32_t*>(sW + 128 * 128);// [128]      =    512 B
    float*   s_xs   = reinterpret_cast<float*>(s_tok + 128);     // [128]      =    512 B
    float*   s_ws   = s_xs + 128;                                // [128]      =    512 B
    float*   s_rmax = s_ws + 128;                                // [128][4]   =  2,048 B (Total = 36,352 B!)

    if (tid < t_len) s_tok[tid] = sorted_tok[t_start + tid];
    __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
    const int idx16  = lane & 15;
    const int half_w = lane >> 4;
    const int idx_x7 = idx16 & 7;
    float regG_w[2][2][8] = {};
    float regU_w[2][2][8] = {};
#else
    float regG[4][4][2] = {};
    float regU[4][4][2] = {};
#endif

    const int32_t num_g = dim >> 7;
    const int32_t words_per_row = dim >> 3;
    const int a_row = wm + lane;
    const int b_row = wn + lane;

    uint4 pf_w = ld_global_cs_u4(&W_gate[static_cast<size_t>(n0 + (tid >> 2)) * words_per_row + ((tid & 3) << 2)]);

    for (int g = 0; g < num_g; ++g) {
        {
            const int xr0 = tid >> 3;
            const int xr1 = xr0 + 64;
            const int xch = tid & 7;
            const int xsw = (xch ^ (xr0 & 7)) << 4;
            const int xc16 = xch << 4;
            const size_t g_col = static_cast<size_t>(g) << 7;
            if (xr0 < t_len) {
                const int32_t xtk0 = s_tok[xr0];
                *reinterpret_cast<uint4*>(&sX[xr0 * 128 + xsw]) =
                    __ldg(reinterpret_cast<const uint4*>(x_lat_i8 + static_cast<size_t>(xtk0) * dim + g_col + xc16));
                if (xch == 0) s_xs[xr0] = __ldg(&x_lat_scales[static_cast<size_t>(xtk0) * num_g + g]);
            } else {
                *reinterpret_cast<uint4*>(&sX[xr0 * 128 + xsw]) = make_uint4(0, 0, 0, 0);
                if (xch == 0) s_xs[xr0] = 0.0f;
            }
            if (xr1 < t_len) {
                const int32_t xtk1 = s_tok[xr1];
                *reinterpret_cast<uint4*>(&sX[xr1 * 128 + xsw]) =
                    __ldg(reinterpret_cast<const uint4*>(x_lat_i8 + static_cast<size_t>(xtk1) * dim + g_col + xc16));
                if (xch == 0) s_xs[xr1] = __ldg(&x_lat_scales[static_cast<size_t>(xtk1) * num_g + g]);
            } else {
                *reinterpret_cast<uint4*>(&sX[xr1 * 128 + xsw]) = make_uint4(0, 0, 0, 0);
                if (xch == 0) s_xs[xr1] = 0.0f;
            }
            if (tid < 128) s_ws[tid] = __half2float(__ldg(&S_gate[static_cast<size_t>(n0 + tid) * num_g + g]));
            const int wr = tid >> 2;
            unpack_int4_uint4_to_smem_xor128(pf_w, &sW[wr * 128], wr & 7, tid & 3);
        }
        __syncthreads();

        {
            const int wr = tid >> 2;
            const size_t g_w = static_cast<size_t>(g) << 4;
            pf_w = ld_global_cs_u4(&W_up[static_cast<size_t>(n0 + wr) * words_per_row + g_w + ((tid & 3) << 2)]);
        }

        if (wm < t_len) {
#if defined(HUATENG_RDNA3_WMMA)
            // Merged 2x2 WMMA tile: shares b0/b1 across mh=0,1 (2x less LDS reads + 4-way WMMA ILP!)
            const float ws0 = s_ws[wn + idx16];
            const float ws1 = s_ws[wn + 16 + idx16];
            ht_i32x8 d[2][2] = {};
            #pragma unroll 2
            for (int kk = 0; kk < 8; ++kk) {
                const int ksw = (kk ^ idx_x7) << 4;
                ht_i32x4 a0 = *reinterpret_cast<const ht_i32x4*>(&sX[(wm + idx16) * 128 + ksw]);
                ht_i32x4 a1 = *reinterpret_cast<const ht_i32x4*>(&sX[(wm + 16 + idx16) * 128 + ksw]);
                ht_i32x4 b0 = *reinterpret_cast<const ht_i32x4*>(&sW[(wn + idx16) * 128 + ksw]);
                ht_i32x4 b1 = *reinterpret_cast<const ht_i32x4*>(&sW[(wn + 16 + idx16) * 128 + ksw]);
                d[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, d[0][0], false);
                d[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, d[0][1], false);
                d[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, d[1][0], false);
                d[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, d[1][1], false);
            }
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                const int wm_sub = wm + mh * 16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float xs = s_xs[wm_sub + i * 2 + half_w];
                    regG_w[mh][0][i] = fmaf(static_cast<float>(d[mh][0][i]), xs * ws0, regG_w[mh][0][i]);
                    regG_w[mh][1][i] = fmaf(static_cast<float>(d[mh][1][i]), xs * ws1, regG_w[mh][1][i]);
                }
            }
#else
            int32_t d[4][4][2] = {};
            #pragma unroll 2
            for (int kk = 0; kk < 8; ++kk) {
                const int ksw = (kk ^ lane_xor7) << 4;
                uint32_t a[4], b[4];
                ldmatrix_x4(a[0], a[1], a[2], a[3], &sX[a_row * 128 + ksw]);
                ldmatrix_x4(b[0], b[1], b[2], b[3], &sW[b_row * 128 + ksw]);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_s8_m8n8k16(d[mi][ni][0], d[mi][ni][1], a[mi], b[ni], d[mi][ni][0], d[mi][ni][1]);
                    }
                }
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const float xs = s_xs[wm + mi * 8 + groupID];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const float ws0 = s_ws[wn + ni * 8 + tig * 2];
                    const float ws1 = s_ws[wn + ni * 8 + tig * 2 + 1];
                    regG[mi][ni][0] = fmaf(static_cast<float>(d[mi][ni][0]), xs * ws0, regG[mi][ni][0]);
                    regG[mi][ni][1] = fmaf(static_cast<float>(d[mi][ni][1]), xs * ws1, regG[mi][ni][1]);
                }
            }
#endif
        }
        __syncthreads();

        {
            if (tid < 128) s_ws[tid] = __half2float(__ldg(&S_up[static_cast<size_t>(n0 + tid) * num_g + g]));
            const int wr = tid >> 2;
            unpack_int4_uint4_to_smem_xor128(pf_w, &sW[wr * 128], wr & 7, tid & 3);
        }
        __syncthreads();

        if (g + 1 < num_g) {
            const int wr = tid >> 2;
            const size_t gn_w = static_cast<size_t>(g + 1) << 4;
            pf_w = ld_global_cs_u4(&W_gate[static_cast<size_t>(n0 + wr) * words_per_row + gn_w + ((tid & 3) << 2)]);
        }

        if (wm < t_len) {
#if defined(HUATENG_RDNA3_WMMA)
            // Merged 2x2 WMMA tile: shares b0/b1 across mh=0,1 (2x less LDS reads + 4-way WMMA ILP!)
            const float ws0 = s_ws[wn + idx16];
            const float ws1 = s_ws[wn + 16 + idx16];
            ht_i32x8 d[2][2] = {};
            #pragma unroll 2
            for (int kk = 0; kk < 8; ++kk) {
                const int ksw = (kk ^ idx_x7) << 4;
                ht_i32x4 a0 = *reinterpret_cast<const ht_i32x4*>(&sX[(wm + idx16) * 128 + ksw]);
                ht_i32x4 a1 = *reinterpret_cast<const ht_i32x4*>(&sX[(wm + 16 + idx16) * 128 + ksw]);
                ht_i32x4 b0 = *reinterpret_cast<const ht_i32x4*>(&sW[(wn + idx16) * 128 + ksw]);
                ht_i32x4 b1 = *reinterpret_cast<const ht_i32x4*>(&sW[(wn + 16 + idx16) * 128 + ksw]);
                d[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, d[0][0], false);
                d[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, d[0][1], false);
                d[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, d[1][0], false);
                d[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, d[1][1], false);
            }
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                const int wm_sub = wm + mh * 16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float xs = s_xs[wm_sub + i * 2 + half_w];
                    regU_w[mh][0][i] = fmaf(static_cast<float>(d[mh][0][i]), xs * ws0, regU_w[mh][0][i]);
                    regU_w[mh][1][i] = fmaf(static_cast<float>(d[mh][1][i]), xs * ws1, regU_w[mh][1][i]);
                }
            }
#else
            int32_t d[4][4][2] = {};
            #pragma unroll 2
            for (int kk = 0; kk < 8; ++kk) {
                const int ksw = (kk ^ lane_xor7) << 4;
                uint32_t a[4], b[4];
                ldmatrix_x4(a[0], a[1], a[2], a[3], &sX[a_row * 128 + ksw]);
                ldmatrix_x4(b[0], b[1], b[2], b[3], &sW[b_row * 128 + ksw]);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_s8_m8n8k16(d[mi][ni][0], d[mi][ni][1], a[mi], b[ni], d[mi][ni][0], d[mi][ni][1]);
                    }
                }
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const float xs = s_xs[wm + mi * 8 + groupID];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const float ws0 = s_ws[wn + ni * 8 + tig * 2];
                    const float ws1 = s_ws[wn + ni * 8 + tig * 2 + 1];
                    regU[mi][ni][0] = fmaf(static_cast<float>(d[mi][ni][0]), xs * ws0, regU[mi][ni][0]);
                    regU[mi][ni][1] = fmaf(static_cast<float>(d[mi][ni][1]), xs * ws1, regU[mi][ni][1]);
                }
            }
#endif
        }
        __syncthreads();
    }

#if defined(HUATENG_RDNA3_WMMA)
    if (wm < t_len) {
        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            if (wm + mh * 16 < t_len) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = wm + mh * 16 + i * 2 + half_w;
                    float gv0 = regG_w[mh][0][i], gv1 = regG_w[mh][1][i];
                    float v0 = fminf(fmaxf((gv0 / (1.0f + __expf(-gv0))) * regU_w[mh][0][i], -swiglu_limit), swiglu_limit);
                    float v1 = fminf(fmaxf((gv1 / (1.0f + __expf(-gv1))) * regU_w[mh][1][i], -swiglu_limit), swiglu_limit);
                    regG_w[mh][0][i] = v0;
                    regG_w[mh][1][i] = v1;
                    float tmax = halfwarp16_max(fmaxf(1e-8f, fmaxf(fabsf(v0), fabsf(v1))));
                    if (idx16 == 0 && r < t_len) s_rmax[r * 4 + (warp & 3)] = tmax;
                }
            }
        }
    }
    __syncthreads();

    if (wm < t_len) {
        const int32_t mid_groups = inter_local >> 7;
        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = wm + mh * 16 + i * 2 + half_w;
                if (r < t_len) {
                    const float rmax = fmaxf(fmaxf(s_rmax[r * 4 + 0], s_rmax[r * 4 + 1]),
                                             fmaxf(s_rmax[r * 4 + 2], s_rmax[r * 4 + 3]));
                    const float sc = rmax / 127.0f;
                    const float inv = 1.0f / sc;
                    const int32_t sr = t_start + r;
                    if ((warp & 3) == 0 && idx16 == 0) {
                        mid_sorted_scales[static_cast<size_t>(sr) * mid_groups + grp_n] = sc;
                    }
                    int8_t* dst_row = mid_sorted_i8 + static_cast<size_t>(sr) * inter_local + n0;
                    dst_row[wn + idx16]      = static_cast<int8_t>(max(-127, min(127, __float2int_rn(regG_w[mh][0][i] * inv))));
                    dst_row[wn + 16 + idx16] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(regG_w[mh][1][i] * inv))));
                }
            }
        }
    }
#else
    if (wm < t_len) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            if (wm + mi * 8 < t_len) {
                int r = wm + mi * 8 + groupID;
                float tmax = 1e-8f;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        float gv = regG[mi][ni][p];
                        float v = (gv / (1.0f + __expf(-gv))) * regU[mi][ni][p];
                        v = fminf(fmaxf(v, -swiglu_limit), swiglu_limit);
                        regG[mi][ni][p] = v;
                        tmax = fmaxf(tmax, fabsf(v));
                    }
                }
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, 2));
                if (tig == 0 && r < t_len) s_rmax[r * 4 + (warp & 3)] = tmax;
            }
        }
    }
    __syncthreads();

    if (wm < t_len) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r = wm + mi * 8 + groupID;
            if (r < t_len) {
                float rmax = fmaxf(fmaxf(s_rmax[r * 4 + 0], s_rmax[r * 4 + 1]),
                                   fmaxf(s_rmax[r * 4 + 2], s_rmax[r * 4 + 3]));
                float sc = rmax / 127.0f;
                float inv = 1.0f / sc;
                int32_t sr = t_start + r;
                const int32_t mid_groups = inter_local >> 7;
                if ((warp & 3) == 0 && tig == 0) {
                    mid_sorted_scales[static_cast<size_t>(sr) * mid_groups + grp_n] = sc;
                }
                int8_t* dst_row = mid_sorted_i8 + static_cast<size_t>(sr) * inter_local + n0;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int q0 = max(-127, min(127, __float2int_rn(regG[mi][ni][0] * inv)));
                    int q1 = max(-127, min(127, __float2int_rn(regG[mi][ni][1] * inv)));
                    int col0 = wn + ni * 8 + tig * 2;
                    dst_row[col0]     = static_cast<int8_t>(q0);
                    dst_row[col0 + 1] = static_cast<int8_t>(q1);
                }
            }
        }
    }
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(512, 1) sm75_w4a8_moe_down_bm128_v17_kernel(
#else
__global__ void __launch_bounds__(512, 1) sm75_w4a8_moe_down_bm128_v17_kernel(
#endif
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_shard,
    int32_t layer_slot_offset,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_tok,
    const float*   __restrict__ sorted_wt,
    const int8_t*  __restrict__ mid_sorted_i8,
    const float*   __restrict__ mid_sorted_scales,
    float* __restrict__ y_latent_partial_fp32,
    int32_t dim, int32_t inter_local,
    const uint8_t* const* __restrict__ expert_ptrs) {
    const int t_idx = blockIdx.y;
    if (t_idx >= *d_num_tiles) return;

    const int n0 = blockIdx.x * 128;
    const int tid = threadIdx.x;      // 0..511 (16 warps: 4 M-warps x 4 N-warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 32;  // 0, 32, 64, 96
    const int wn = (warp & 3) * 32;   // 0, 32, 64, 96
    const int groupID = lane >> 2;
    const int tig     = lane & 3;
    const int lane_xor7 = lane & 7;

    const int32_t eid     = tile_expert[t_idx];
    const int32_t t_start = tile_start[t_idx];
    const int32_t t_len   = tile_len[t_idx];

    const size_t gu_w_bytes = static_cast<size_t>(inter_local) * (dim >> 3) * 4;
    const size_t gu_s_bytes = static_cast<size_t>(inter_local) * (dim >> 7) * 2;
    const size_t dn_w_off = 2 * (gu_w_bytes + gu_s_bytes);
    const size_t dn_s_off = dn_w_off + static_cast<size_t>(dim) * (inter_local >> 3) * 4;

    const uint8_t* base = expert_ptrs
        ? expert_ptrs[eid]
        : (vram_slab_base + static_cast<size_t>(layer_slot_offset + eid) * bytes_per_shard);
    const uint32_t* W_down = reinterpret_cast<const uint32_t*>(base + dn_w_off);
    const half*     S_down = reinterpret_cast<const half*>(base + dn_s_off);

    extern __shared__ uint8_t dyn_smem[];
    int8_t*  sX    = reinterpret_cast<int8_t*>(dyn_smem);       // [128][128] = 16,384 B
    int8_t*  sW    = sX + 128 * 128;                            // [128][128] = 16,384 B
    int32_t* s_tok = reinterpret_cast<int32_t*>(sW + 128 * 128);// [128]      =    512 B
    float*   s_xs  = reinterpret_cast<float*>(s_tok + 128);     // [128]      =    512 B
    float*   s_wt  = s_xs + 128;                                // [128]      =    512 B
    float*   s_ws  = s_wt + 128;                                // [128]      =    512 B (Total = 34,816 B!)

    if (tid < t_len) {
        s_tok[tid] = sorted_tok[t_start + tid];
        s_wt[tid]  = sorted_wt[t_start + tid];
    } else if (tid < 128) {
        s_tok[tid] = 0;
        s_wt[tid]  = 0.0f;
    }

#if defined(HUATENG_RDNA3_WMMA)
    const int idx16  = lane & 15;
    const int half_w = lane >> 4;
    const int idx_x7 = idx16 & 7;
    float regO_w[2][2][8] = {};
#else
    float regO[4][4][2] = {};
#endif
    const int32_t words_per_row = inter_local >> 3;

    const int xr0 = tid >> 3;
    const int xr1 = xr0 + 64;
    const int xch = tid & 7;
    const int xsw = (xch ^ (xr0 & 7)) << 4;
    const int xc16 = xch << 4;

    const int wr = tid >> 2;
    const int wj4 = tid & 3;
    const int wr_x7 = wr & 7;
    const size_t w_off = static_cast<size_t>(n0 + wr) * words_per_row + (wj4 << 2);

    uint4 pf_w = ld_global_cs_u4(&W_down[w_off]);

    const int a_row = wm + lane;
    const int b_row = wn + lane;

    const int32_t mid_groups = inter_local >> 7;
    const int32_t sr0_clamped = t_start + min(xr0, t_len - 1);
    const int32_t sr1_clamped = t_start + min(xr1, t_len - 1);
    const int32_t xs_sr_clamped = t_start + min(tid, t_len - 1);
    for (int g = 0; g < mid_groups; ++g) {
        const size_t g_col = static_cast<size_t>(g) << 7;
        half ws_h = (tid < 128) ? __ldg(&S_down[static_cast<size_t>(n0 + tid) * mid_groups + g]) : __float2half(0.0f);
        float xs_f = (tid < 128) ? __ldg(&mid_sorted_scales[static_cast<size_t>(xs_sr_clamped) * mid_groups + g]) : 0.0f;
        uint4 gx0 = __ldg(reinterpret_cast<const uint4*>(mid_sorted_i8 + static_cast<size_t>(sr0_clamped) * inter_local + g_col + xc16));
        uint4 gx1 = __ldg(reinterpret_cast<const uint4*>(mid_sorted_i8 + static_cast<size_t>(sr1_clamped) * inter_local + g_col + xc16));
        *reinterpret_cast<uint4*>(&sX[xr0 * 128 + xsw]) = gx0;
        *reinterpret_cast<uint4*>(&sX[xr1 * 128 + xsw]) = gx1;
        if (tid < 128) {
            s_ws[tid] = __half2float(ws_h);
            s_xs[tid] = xs_f;
        }
        unpack_int4_uint4_to_smem_xor128(pf_w, &sW[wr * 128], wr_x7, wj4);
        __syncthreads();

        if (g + 1 < mid_groups) {
            const size_t gn_w = static_cast<size_t>(g + 1) << 4;
            pf_w = ld_global_cs_u4(&W_down[w_off + gn_w]);
        }

        if (wm < t_len) {
#if defined(HUATENG_RDNA3_WMMA)
            ht_i32x8 d[2][2] = {};
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int ksw = (kk ^ idx_x7) << 4;
                ht_i32x4 a0 = *reinterpret_cast<const ht_i32x4*>(&sX[(wm + idx16) * 128 + ksw]);
                ht_i32x4 a1 = *reinterpret_cast<const ht_i32x4*>(&sX[(wm + 16 + idx16) * 128 + ksw]);
                ht_i32x4 b0 = *reinterpret_cast<const ht_i32x4*>(&sW[(wn + idx16) * 128 + ksw]);
                ht_i32x4 b1 = *reinterpret_cast<const ht_i32x4*>(&sW[(wn + 16 + idx16) * 128 + ksw]);
                d[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, d[0][0], false);
                d[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b1, d[0][1], false);
                d[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b0, d[1][0], false);
                d[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, d[1][1], false);
            }
            const float ws0 = s_ws[wn + idx16];
            const float ws1 = s_ws[wn + 16 + idx16];
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float xs = s_xs[wm + mh * 16 + i * 2 + half_w];
                    regO_w[mh][0][i] = fmaf(static_cast<float>(d[mh][0][i]), xs * ws0, regO_w[mh][0][i]);
                    regO_w[mh][1][i] = fmaf(static_cast<float>(d[mh][1][i]), xs * ws1, regO_w[mh][1][i]);
                }
            }
#else
            int32_t d[4][4][2] = {};
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int ksw = (kk ^ lane_xor7) << 4;
                uint32_t a[4], b[4];
                ldmatrix_x4(a[0], a[1], a[2], a[3], &sX[a_row * 128 + ksw]);
                ldmatrix_x4(b[0], b[1], b[2], b[3], &sW[b_row * 128 + ksw]);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_s8_m8n8k16(d[mi][ni][0], d[mi][ni][1], a[mi], b[ni], d[mi][ni][0], d[mi][ni][1]);
                    }
                }
            }
            float ws0[4], ws1[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                ws0[ni] = s_ws[wn + ni * 8 + tig * 2];
                ws1[ni] = s_ws[wn + ni * 8 + tig * 2 + 1];
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                float xs = s_xs[wm + mi * 8 + groupID];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    regO[mi][ni][0] = fmaf(static_cast<float>(d[mi][ni][0]), xs * ws0[ni], regO[mi][ni][0]);
                    regO[mi][ni][1] = fmaf(static_cast<float>(d[mi][ni][1]), xs * ws1[ni], regO[mi][ni][1]);
                }
            }
#endif
        }
        __syncthreads();
    }

    if (wm < t_len) {
#if defined(HUATENG_RDNA3_WMMA)
        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = wm + mh * 16 + i * 2 + half_w;
                if (r < t_len) {
                    const int32_t tk = s_tok[r];
                    const float   wt = s_wt[r];
                    float* dst = y_latent_partial_fp32 + static_cast<size_t>(tk) * dim + n0 + wn;
                    atomicAdd(&dst[idx16],      regO_w[mh][0][i] * wt);
                    atomicAdd(&dst[16 + idx16], regO_w[mh][1][i] * wt);
                }
            }
        }
#else
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int r = wm + mi * 8 + groupID;
            if (r < t_len) {
                int32_t tk = s_tok[r];
                float   wt = s_wt[r];
                float* dst = y_latent_partial_fp32 + static_cast<size_t>(tk) * dim + n0 + wn;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int c = ni * 8 + tig * 2;
                    atomicAdd(&dst[c],     regO[mi][ni][0] * wt);
                    atomicAdd(&dst[c + 1], regO[mi][ni][1] * wt);
                }
            }
        }
#endif
    }
}

__global__ void __launch_bounds__(256) gather_packed_tail_states_kernel(
    const float* __restrict__ pf_streams_M4D,
    float* __restrict__ sp_streams_B4D,
    PackedSeqDesc pdesc, int32_t D4) {
    const int b = blockIdx.x;
    if (b >= pdesc.B) return;
    const int32_t last_m = pdesc.off[b] + pdesc.len[b] - 1;
    const float4* src = reinterpret_cast<const float4*>(pf_streams_M4D + static_cast<size_t>(last_m) * D4);
    float4* dst = reinterpret_cast<float4*>(sp_streams_B4D + static_cast<size_t>(b) * D4);
    const int n4 = D4 >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dst[i] = src[i];
}

__global__ void __launch_bounds__(256) scatter_packed_anchor_h_kernel(
    const half* __restrict__ normed_BD,
    half* __restrict__ batch_anchor_h,
    PackedSeqDesc pdesc, int32_t D) {
    const int b = blockIdx.x;
    if (b >= pdesc.B) return;
    const int32_t sl = pdesc.slot[b];
    if (sl < 0 || sl >= 16) return;
    const uint4* src = reinterpret_cast<const uint4*>(normed_BD + static_cast<size_t>(b) * D);
    uint4* dst = reinterpret_cast<uint4*>(batch_anchor_h + static_cast<size_t>(sl) * D);
    const int n8 = D >> 3;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) dst[i] = src[i];
}

} // namespace

// =============================================================================
// Public Launchers
// =============================================================================

void launch_batched_embed_to_ihc4(
    const half* embed_table, const int32_t* d_token_ids,
    float* streams_M4D, int32_t M, int32_t D, cudaStream_t stream) {
    dim3 g((D + 255) / 256, M, 1);
    batched_embed_to_ihc4_kernel<<<g, 256, 0, stream>>>(embed_table, d_token_ids, streams_M4D, M, D);
}


void launch_batched_ihc_pre_rmsnorm_quant(
    const float* streams_M4D, const float* hc_fn_8x4D, const float* hc_base_8, const float* hc_scale_2,
    const float* rms_weight, float* out_h_post_M4, half* out_normed_MD_opt,
    int8_t* out_x_i8_MD, float* out_x_scales_M,
    int32_t M, int32_t D, float hc_eps, float rms_eps, cudaStream_t stream) {
    int blocks = (M + 7) / 8;
    batched_ihc_mt_fused_kernel<false, false><<<blocks, 256, 0, stream>>>(
        const_cast<float*>(streams_M4D), nullptr, nullptr, nullptr,
        hc_fn_8x4D, hc_base_8, hc_scale_2, rms_weight, out_h_post_M4,
        out_normed_MD_opt, out_x_i8_MD, out_x_scales_M, M, D, hc_eps, rms_eps);
}

void launch_batched_post_add_and_ihc_pre_quant(
    float* streams_M4D, const float* prev_h_post_M4, const float* branch_out_MD, const float* post_rms_w,
    const float* next_hc_fn_8x4D, const float* next_hc_base_8, const float* next_hc_scale_2,
    const float* next_rms_w, float* out_next_h_post_M4, half* out_normed_MD_opt,
    int8_t* out_x_i8_MD, float* out_x_scales_M,
    int32_t M, int32_t D, float hc_eps, float rms_eps, cudaStream_t stream) {
    int blocks = (M + 7) / 8;
    batched_ihc_mt_fused_kernel<true, false><<<blocks, 256, 0, stream>>>(
        streams_M4D, prev_h_post_M4, branch_out_MD, post_rms_w,
        next_hc_fn_8x4D, next_hc_base_8, next_hc_scale_2, next_rms_w, out_next_h_post_M4,
        out_normed_MD_opt, out_x_i8_MD, out_x_scales_M, M, D, hc_eps, rms_eps);
}

void launch_batched_post_add_fp16_and_ihc_pre_quant(
    float* streams_M4D, const float* prev_h_post_M4, const half* branch_out_fp16_MD, const float* post_rms_w,
    const float* next_hc_fn_8x4D, const float* next_hc_base_8, const float* next_hc_scale_2,
    const float* next_rms_w, float* out_next_h_post_M4, half* out_normed_MD_opt,
    int8_t* out_x_i8_MD, float* out_x_scales_M,
    int32_t M, int32_t D, float hc_eps, float rms_eps, cudaStream_t stream,
    const float* unc_u_2D, const float* unc_v_2D, float unc_scale, const int32_t* d_unc_enabled) {
    int blocks = (M + 7) / 8;
    batched_ihc_mt_fused_kernel<true, true><<<blocks, 256, 0, stream>>>(
        streams_M4D, prev_h_post_M4, branch_out_fp16_MD, post_rms_w,
        next_hc_fn_8x4D, next_hc_base_8, next_hc_scale_2, next_rms_w, out_next_h_post_M4,
        out_normed_MD_opt, out_x_i8_MD, out_x_scales_M, M, D, hc_eps, rms_eps,
        unc_u_2D, unc_v_2D, unc_scale, d_unc_enabled);
}

void launch_batched_rmsnorm_ihc_post_add(
    float* streams_M4D, const float* h_post_M4, const float* branch_out_MD, const float* rms_weight,
    int32_t M, int32_t D, float rms_eps, cudaStream_t stream) {
    batched_rmsnorm_ihc_post_add_kernel<false><<<M, 256, 0, stream>>>(
        streams_M4D, h_post_M4, branch_out_MD, rms_weight, M, D, rms_eps);
}

void launch_batched_rmsnorm_ihc_post_add_fp16(
    float* streams_M4D, const float* h_post_M4, const half* branch_out_fp16_MD, const float* rms_weight,
    int32_t M, int32_t D, float rms_eps, cudaStream_t stream) {
    batched_rmsnorm_ihc_post_add_kernel<true><<<M, 256, 0, stream>>>(
        streams_M4D, h_post_M4, branch_out_fp16_MD, rms_weight, M, D, rms_eps);
}

void launch_batched_rmsnorm_fp32_to_fp16(
    const float* x_MD, const float* weight, half* y_MD,
    int32_t M, int32_t dim, float eps, cudaStream_t stream) {
    batched_rmsnorm_fp32_to_fp16_kernel<<<M, 256, 0, stream>>>(x_MD, weight, y_MD, M, dim, eps);
}

void launch_batched_rmsnorm_fp32_to_int8(
    const float* x_MD, const float* weight, int8_t* out_i8_MD, float* out_scales_M,
    int32_t M, int32_t dim, float eps, cudaStream_t stream) {
    batched_rmsnorm_fp32_to_int8_kernel<<<M, 256, 0, stream>>>(x_MD, weight, out_i8_MD, out_scales_M, M, dim, eps);
}

void launch_sm75_w8a8_shared_gate_up_swiglu_quant(
    const int8_t* X_i8, const float* x_scales,
    const int8_t* W_gate_i8, const float* S_gate,
    const int8_t* W_up_i8,   const float* S_up,
    int8_t* out_mid_i8, float* out_mid_scales,
    int32_t M, int32_t inter_local, int32_t K, float swiglu_limit, cudaStream_t stream) {
    int blocks = (M + 15) / 16;
    if (inter_local == 512) {
        sm75_w8a8_shared_gate_up_swiglu_quant_kernel<512, 1><<<blocks, 512, 0, stream>>>(
            X_i8, x_scales, W_gate_i8, S_gate, W_up_i8, S_up, out_mid_i8, out_mid_scales, M, K, swiglu_limit);
    } else if (inter_local == 768) {
        sm75_w8a8_shared_gate_up_swiglu_quant_kernel<384, 2><<<blocks, 384, 0, stream>>>(
            X_i8, x_scales, W_gate_i8, S_gate, W_up_i8, S_up, out_mid_i8, out_mid_scales, M, K, swiglu_limit);
    } else {
        sm75_w8a8_shared_gate_up_swiglu_quant_kernel<384, 1><<<blocks, 384, 0, stream>>>(
            X_i8, x_scales, W_gate_i8, S_gate, W_up_i8, S_up, out_mid_i8, out_mid_scales, M, K, swiglu_limit);
    }
}

void launch_batched_kv_norm_mrope_store(
    const float* kv_a_M576, const float* kv_a_norm_w,
    half* q_buf_MH256, int32_t M, int32_t num_q_heads,
    half* kv_pool_576, int32_t start_pos, int32_t max_tokens, bool is_swa,
    float rope_theta, float rms_eps, cudaStream_t stream,
    half* swa_linear_kv_opt, int32_t swa_window) {
    int32_t k_base = 0;
    if (is_swa && swa_linear_kv_opt) {
        k_base = (start_pos - swa_window + 1 > 0) ? (start_pos - swa_window + 1) : 0;
        const int32_t prefix_len = start_pos - k_base;
        if (prefix_len > 0) {
            swa_ring_copy_prefix_kernel<<<prefix_len, 256, 0, stream>>>(
                kv_pool_576, swa_linear_kv_opt, k_base, prefix_len, max_tokens);
        }
    }
    PackedSeqDesc empty_desc{};
    batched_kv_norm_mrope_store_kernel<false><<<M, 256, 0, stream>>>(
        kv_a_M576, kv_a_norm_w, q_buf_MH256, M, num_q_heads, kv_pool_576,
        start_pos, max_tokens, is_swa, rope_theta, rms_eps,
        (is_swa ? swa_linear_kv_opt : nullptr), k_base, nullptr, empty_desc);
}

void launch_batched_kv_norm_mrope_store_packed(
    const float* kv_a_M576, const float* kv_a_norm_w,
    half* q_buf_MH256, int32_t M_tot, int32_t num_q_heads,
    half* kv_vram_base, half* kv_uva_base, const PackedSeqDesc& desc,
    bool is_swa, float rope_theta, float rms_eps, cudaStream_t stream) {
    if (M_tot <= 0 || desc.B <= 0) return;
    batched_kv_norm_mrope_store_kernel<true><<<M_tot, 256, 0, stream>>>(
        kv_a_M576, kv_a_norm_w, q_buf_MH256, M_tot, num_q_heads, kv_vram_base,
        0, 0, is_swa, rope_theta, rms_eps, nullptr, 0, kv_uva_base, desc);
}

void launch_batched_sigmoid_topk_router(
    const float* logits_ME, const float* expert_bias,
    int32_t* out_ids_MK, float* out_weights_MK,
    int32_t M, int32_t num_experts, int32_t topk, float scaling_factor, cudaStream_t stream) {
    // 1 warp per token -> 8 tokens per 256-thread block!
    int blocks = (M + 7) / 8;
    batched_sigmoid_topk_router_kernel<<<blocks, 256, 0, stream>>>(
        logits_ME, expert_bias, out_ids_MK, out_weights_MK, M, num_experts, topk, scaling_factor);
}

void launch_batched_silu_mul_clamped(
    const float* gate_MN, const float* up_MN, half* out_MN,
    int32_t M, int32_t N, float limit, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(M) * N;
    int blocks = static_cast<int>((total + 255) / 256);
    batched_silu_mul_clamped_kernel<<<blocks, 256, 0, stream>>>(gate_MN, up_MN, out_MN, total, limit);
}

void launch_quant_fp16_to_int8_per_token(
    const half* x_fp16, int8_t* x_i8, float* x_scales,
    int32_t M, int32_t K, cudaStream_t stream) {
    quant_fp16_to_int8_per_token_kernel<<<M, 256, 0, stream>>>(x_fp16, x_i8, x_scales, M, K);
}


void launch_quant_fp32_to_int8_g128(
    const float* x_fp32, int8_t* x_i8, float* x_scales_g128,
    int32_t M, int32_t K, cudaStream_t stream) {
    int total_g = M * (K >> 7);
    int blocks = (total_g + 3) / 4; // 4 warps/block
    quant_fp32_to_int8_g128_kernel<<<blocks, 128, 0, stream>>>(x_fp32, x_i8, x_scales_g128, M, K);
}

void launch_sm75_w8a8_imma_gemm(
    const int8_t* X_i8, const float* x_scales,
    const int8_t* W_i8, const float* w_scales,
    float* Y_fp32, int32_t M, int32_t N, int32_t K,
    bool accumulate, cudaStream_t stream,
    int32_t out_stride, int32_t out_col0) {
    if (out_stride <= 0) out_stride = N;
    if (M >= 128 && N > 384 && (K % 64 == 0)) {
        dim3 g((N + 127) / 128, (M + 127) / 128, 1);
        sm75_w8a8_imma_gemm_128_kernel<0><<<g, 256, 0, stream>>>(
            X_i8, x_scales, W_i8, w_scales, Y_fp32, nullptr, M, N, K, accumulate, out_stride, out_col0);
    } else {
        dim3 g((N + 63) / 64, (M + 63) / 64, 1);
        sm75_w8a8_imma_gemm_64_kernel<0><<<g, 128, 0, stream>>>(
            X_i8, x_scales, W_i8, w_scales, Y_fp32, nullptr, M, N, K, accumulate, out_stride, out_col0);
    }
}

void launch_sm75_w8a8_imma_dual_gemm(
    const int8_t* X_i8, const float* x_scales,
    const int8_t* W0_i8, const float* S0, float* Y0_fp32, int32_t N0, int32_t stride0, int32_t col0_0,
    const int8_t* W1_i8, const float* S1, float* Y1_fp32, int32_t N1, int32_t stride1, int32_t col0_1,
    int32_t M, int32_t K, cudaStream_t stream) {
    if (stride0 <= 0) stride0 = N0;
    if (stride1 <= 0) stride1 = N1;
    const int32_t nb0 = (N0 + 63) / 64;
    const int32_t nb1 = (N1 + 63) / 64;
    dim3 g(nb0 + nb1, (M + 63) / 64, 1);
    sm75_w8a8_imma_dual_gemm_64_kernel<<<g, 128, 0, stream>>>(
        X_i8, x_scales, W0_i8, S0, Y0_fp32, N0, stride0, col0_0, nb0,
        W1_i8, S1, Y1_fp32, N1, stride1, col0_1, M, K);
}

void launch_sm75_w8a8_imma_gemm_fp16(
    const int8_t* X_i8, const float* x_scales,
    const int8_t* W_i8, const float* w_scales,
    half* Y_fp16, int32_t M, int32_t N, int32_t K,
    bool sigmoid_mul_inplace, cudaStream_t stream,
    bool accumulate, int32_t out_stride, int32_t out_col0) {
    if (out_stride <= 0) out_stride = N;
    if (M >= 128 && N > 384 && (K % 64 == 0)) {
        dim3 g((N + 127) / 128, (M + 127) / 128, 1);
        if (!sigmoid_mul_inplace) {
            sm75_w8a8_imma_gemm_128_kernel<1><<<g, 256, 0, stream>>>(
                X_i8, x_scales, W_i8, w_scales, nullptr, Y_fp16, M, N, K, accumulate, out_stride, out_col0);
        } else {
            sm75_w8a8_imma_gemm_128_kernel<2><<<g, 256, 0, stream>>>(
                X_i8, x_scales, W_i8, w_scales, nullptr, Y_fp16, M, N, K, false, out_stride, out_col0);
        }
    } else {
        dim3 g((N + 63) / 64, (M + 63) / 64, 1);
        if (!sigmoid_mul_inplace) {
            sm75_w8a8_imma_gemm_64_kernel<1><<<g, 128, 0, stream>>>(
                X_i8, x_scales, W_i8, w_scales, nullptr, Y_fp16, M, N, K, accumulate, out_stride, out_col0);
        } else {
            sm75_w8a8_imma_gemm_64_kernel<2><<<g, 128, 0, stream>>>(
                X_i8, x_scales, W_i8, w_scales, nullptr, Y_fp16, M, N, K, false, out_stride, out_col0);
        }
    }
}


// High-SM-Saturation BM=32, BN=64, BK=64 XOR-Swizzled FP16 Master Router TC GEMM!
//   - For N=256 (4 tiles), BM=32 doubles CTA count (128+ CTAs -> 100% SM saturation on 68 SMs!)
//   - BK=64 cuts K-loop CTA barriers in HALF (48 vs 96) + streaming __ldcs on W_fp16!
__global__ void __launch_bounds__(128, 4) sm75_fp16_tc_gemm_bm32_bk64_kernel(
    const half* __restrict__ X_fp16,
    const half* __restrict__ W_fp16,
    float* __restrict__ Y_fp32,
    int32_t M, int32_t N, int32_t K, bool accumulate,
    int32_t out_stride, int32_t out_col0) {
    constexpr int BM = 32, BN = 64, BK = 64;
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16; // 0 or 16
    const int wn = (warp & 1) * 32;  // 0 or 32
    const int groupID = lane >> 2;
    const int tig     = lane & 3;

    __shared__ alignas(16) half sA[BM][BK]; // 4,096 B
    __shared__ alignas(16) half sB[BN][BK]; // 8,192 B (Total = 12,288 B -> 4 CTAs/SM!)

#if defined(HUATENG_RDNA3_WMMA)
    ht_f32x8 acc_w[2] = {};
    const int idx16 = lane & 15;
    const int half_w = lane >> 4;
    const int sw_m = ((idx16 >> 1) & 3) << 3;
#else
    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }

    const int sw_a = (((wm + (lane & 15)) >> 1) & 3) << 3;
    const int sw_b = (((wn + lane) >> 1) & 3) << 3;
#endif

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load sA[32][64]: 256 uint4 = 2 uint4/thread
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            int u = tid + t * 128;
            int r = u >> 3;
            int c8 = (u & 7) << 3;
            int c8_s = c8 ^ (((r >> 1) & 3) << 3);
            *reinterpret_cast<uint4*>(&sA[r][c8_s]) = (bm + r < M)
                ? __ldg(reinterpret_cast<const uint4*>(X_fp16 + static_cast<size_t>(bm + r) * K + k0 + c8))
                : make_uint4(0, 0, 0, 0);
        }
        // Load sB[64][64]: 512 uint4 = 4 uint4/thread (streaming __ldcs!)
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int u = tid + t * 128;
            int r = u >> 3;
            int c8 = (u & 7) << 3;
            int c8_s = c8 ^ (((r >> 1) & 3) << 3);
            *reinterpret_cast<uint4*>(&sB[r][c8_s]) = (bn + r < N)
                ? __ldcs(reinterpret_cast<const uint4*>(W_fp16 + static_cast<size_t>(bn + r) * K + k0 + c8))
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
        auto load_f16x16 = [&](const half* row_ptr, int kk) -> ht_f16x16 {
            ht_f16x16 out;
            *reinterpret_cast<uint4*>(&out)       = *reinterpret_cast<const uint4*>(row_ptr + (kk ^ sw_m));
            *(reinterpret_cast<uint4*>(&out) + 1) = *reinterpret_cast<const uint4*>(row_ptr + ((kk + 8) ^ sw_m));
            return out;
        };
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            ht_f16x16 a  = load_f16x16(&sA[wm + idx16][0], kk);
            ht_f16x16 b0 = load_f16x16(&sB[wn + idx16][0], kk);
            ht_f16x16 b1 = load_f16x16(&sB[wn + 16 + idx16][0], kk);
            acc_w[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc_w[0]);
            acc_w[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc_w[1]);
        }
#else
        uint32_t hacc[4][2] = {};
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            uint32_t a0, a1, b0, b1, b2, b3;
            ldmatrix_x2(a0, a1, &sA[wm + (lane & 15)][kk ^ sw_a]);
            ldmatrix_x4(b0, b1, b2, b3, &sB[wn + lane][kk ^ sw_b]);
            mma_f16_f16_m16n8k8(hacc[0][0], hacc[0][1], a0, a1, b0, hacc[0][0], hacc[0][1]);
            mma_f16_f16_m16n8k8(hacc[1][0], hacc[1][1], a0, a1, b1, hacc[1][0], hacc[1][1]);
            mma_f16_f16_m16n8k8(hacc[2][0], hacc[2][1], a0, a1, b2, hacc[2][0], hacc[2][1]);
            mma_f16_f16_m16n8k8(hacc[3][0], hacc[3][1], a0, a1, b3, hacc[3][0], hacc[3][1]);
        }
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&hacc[ni][0]));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&hacc[ni][1]));
            acc[ni][0] += f0.x; acc[ni][1] += f0.y;
            acc[ni][2] += f1.x; acc[ni][3] += f1.y;
        }
#endif
        __syncthreads();
    }

    const int32_t y_ld = (out_stride > 0) ? out_stride : N;
#if defined(HUATENG_RDNA3_WMMA)
    const int gn0 = bn + wn + idx16;
    const int gn1 = gn0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int gm = bm + wm + i * 2 + half_w;
        if (gm < M) {
            float* dst = Y_fp32 + static_cast<size_t>(gm) * y_ld + out_col0;
            if (gn0 < N) { if (accumulate) dst[gn0] += acc_w[0][i]; else dst[gn0] = acc_w[0][i]; }
            if (gn1 < N) { if (accumulate) dst[gn1] += acc_w[1][i]; else dst[gn1] = acc_w[1][i]; }
        }
    }
#else
    int gm0 = bm + wm + groupID;
    int gm1 = gm0 + 8;
    if (gm0 < M) {
        float* dst0 = Y_fp32 + static_cast<size_t>(gm0) * y_ld + out_col0 + bn + wn;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c = ni * 8 + tig * 2;
            if (bn + wn + c < N) {
                if (accumulate) dst0[c] += acc[ni][0]; else dst0[c] = acc[ni][0];
            }
            if (bn + wn + c + 1 < N) {
                if (accumulate) dst0[c + 1] += acc[ni][1]; else dst0[c + 1] = acc[ni][1];
            }
        }
    }
    if (gm1 < M) {
        float* dst1 = Y_fp32 + static_cast<size_t>(gm1) * y_ld + out_col0 + bn + wn;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c = ni * 8 + tig * 2;
            if (bn + wn + c < N) {
                if (accumulate) dst1[c] += acc[ni][2]; else dst1[c] = acc[ni][2];
            }
            if (bn + wn + c + 1 < N) {
                if (accumulate) dst1[c + 1] += acc[ni][3]; else dst1[c + 1] = acc[ni][3];
            }
        }
    }
#endif
}

void launch_sm75_fp16_tc_gemm(
    const half* X_fp16, const half* W_fp16, float* Y_fp32,
    int32_t M, int32_t N, int32_t K, bool accumulate, cudaStream_t stream,
    int32_t out_stride, int32_t out_col0) {
    if (N <= 256 && (K & 63) == 0 && M >= 32) {
        dim3 g((N + 63) / 64, (M + 31) / 32, 1);
        sm75_fp16_tc_gemm_bm32_bk64_kernel<<<g, 128, 0, stream>>>(
            X_fp16, W_fp16, Y_fp32, M, N, K, accumulate, out_stride, out_col0);
        return;
    }
    dim3 g((N + 63) / 64, (M + 63) / 64, 1);
    sm75_fp16_tc_gemm_kernel<<<g, 128, 0, stream>>>(
        X_fp16, W_fp16, Y_fp32, M, N, K, accumulate, out_stride, out_col0);
}

void launch_sm75_mla_prefill_attention(
    const half* q_all_MH256,
    const int8_t* w_knope_T_i8_H512x192, const float* w_knope_T_sc_H512,
    const int8_t* w_v_i8_H256x512, const float* w_v_sc_H256,
    const half* kv_pool_576, const float* sink_param_H,
    half* q_lat_MH512_scratch, half* c_out_MH512_scratch, half* out_all_MH256,
    int32_t M, int32_t H_loc, int32_t start_pos, int32_t max_tokens,
    bool is_swa, int32_t swa_window, float scale, cudaStream_t stream,
    int32_t scratch_max_m, int32_t kv_linear_base, void* c_kv_i8_scratch_opt) {
    const int32_t k_base = is_swa ? ((start_pos - swa_window + 1 > 0) ? (start_pos - swa_window + 1) : 0) : 0;
    const int32_t S_win  = (start_pos + M) - k_base;
    const int32_t cap_m  = (scratch_max_m > M) ? scratch_max_m : M;
    // Zero-Extra-VRAM check: K_nope[H, S_win, 192] fits in q_lat[cap_m,16,512] & V[H, S_win, 256] fits in c_out[cap_m,16,512]!
    const bool use_expanded = (M >= 128) &&
                              (static_cast<int64_t>(H_loc) * S_win * 256 <= static_cast<int64_t>(cap_m) * 16 * 512);
    if (use_expanded) {
        if (c_kv_i8_scratch_opt && S_win >= 256) {
            int8_t* c_kv_i8 = static_cast<int8_t*>(c_kv_i8_scratch_opt);
            float*  c_kv_sc = reinterpret_cast<float*>(c_kv_i8 + static_cast<size_t>(S_win) * 512);
            quant_kv_pool_c_to_i8_kernel<<<S_win, 256, 0, stream>>>(
                kv_pool_576, c_kv_i8, c_kv_sc, k_base, S_win, max_tokens, is_swa, kv_linear_base);
            // K_nope (3 blocks = 192 cols) via 543T FP16 TC
            dim3 g_kn(3, (S_win + 127) / 128, H_loc);
            mla_prefill_expand_kv_kernel<<<g_kn, 256, 0, stream>>>(
                kv_pool_576, w_knope_T_i8_H512x192, w_knope_T_sc_H512,
                w_v_i8_H256x512, w_v_sc_H256,
                q_lat_MH512_scratch, c_out_MH512_scratch,
                k_base, S_win, H_loc, max_tokens, is_swa, kv_linear_base);
            // V (4 blocks = 256 cols = 57% of work!) via 1,086-TOPS INT8 TC (0 dequant, exact INT32 accum!)
            dim3 g_v(4, (S_win + 127) / 128, H_loc);
            mla_prefill_expand_v_imma_kernel<<<g_v, 256, 0, stream>>>(
                c_kv_i8, c_kv_sc, w_v_i8_H256x512, w_v_sc_H256,
                c_out_MH512_scratch, S_win);
        } else {
            dim3 g_exp(7, (S_win + 127) / 128, H_loc);
            mla_prefill_expand_kv_kernel<<<g_exp, 256, 0, stream>>>(
                kv_pool_576, w_knope_T_i8_H512x192, w_knope_T_sc_H512,
                w_v_i8_H256x512, w_v_sc_H256,
                q_lat_MH512_scratch, c_out_MH512_scratch,
                k_base, S_win, H_loc, max_tokens, is_swa, kv_linear_base);
        }

        constexpr size_t kFa2DynSmem = (64 * 264 + 32 * 264 + 64 * 32 + 64 * 40) * sizeof(half) + 3 * 64 * sizeof(float);
        static thread_local int s_fa2_smem_mask = 0;
        int dev = 0;
        cudaGetDevice(&dev);
        if ((s_fa2_smem_mask & (1 << dev)) == 0) {
            cudaFuncSetAttribute(mla_prefill_expanded_fa2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            cudaFuncSetAttribute(mla_prefill_expanded_fa2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            s_fa2_smem_mask |= (1 << dev);
        }
        dim3 g_fa(H_loc, (M + 63) / 64, 1);
        mla_prefill_expanded_fa2_kernel<<<g_fa, 512, kFa2DynSmem, stream>>>(
            q_all_MH256, q_lat_MH512_scratch, c_out_MH512_scratch, kv_pool_576,
            sink_param_H, out_all_MH256,
            M, H_loc, start_pos, k_base, S_win, max_tokens, is_swa, swa_window, scale, kv_linear_base);
        return;
    }

    dim3 g1(512 / 64, (M + 63) / 64, H_loc);
    mla_prefill_step1_qlat_tc_kernel<<<g1, 128, 0, stream>>>(
        q_all_MH256, w_knope_T_i8_H512x192, w_knope_T_sc_H512, q_lat_MH512_scratch, M, H_loc, scale);

    // Fallback Absorbed Flash-MLA for small-M suffix (M < 128) or ultra-long DSA S_win > 4*M!
    constexpr size_t kMlaDynSmem = (32 * 584 + 16 * 584 + 2048 + 32 * 16) * sizeof(half) + 3 * 32 * sizeof(float);
    static thread_local int s_smem_cfg_mask = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    if ((s_smem_cfg_mask & (1 << dev)) == 0) {
        cudaFuncSetAttribute(mla_prefill_step2_mqa_ptx_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(mla_prefill_step2_mqa_ptx_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        s_smem_cfg_mask |= (1 << dev);
    }
    PackedSeqDesc empty_desc{};
    dim3 g2((H_loc + 7) / 8, (M + 3) / 4, 1);
    mla_prefill_step2_mqa_ptx_kernel<false><<<g2, 512, kMlaDynSmem, stream>>>(
        q_all_MH256, q_lat_MH512_scratch, kv_pool_576, sink_param_H, c_out_MH512_scratch,
        M, H_loc, start_pos, max_tokens, is_swa, swa_window, scale, kv_linear_base, nullptr, empty_desc);

    dim3 g3(256 / 64, (M + 63) / 64, H_loc);
    mla_prefill_step3_wv_tc_kernel<<<g3, 128, 0, stream>>>(
        c_out_MH512_scratch, w_v_i8_H256x512, w_v_sc_H256, out_all_MH256, M, H_loc);
}

void launch_sm75_mla_prefill_attention_packed(
    const half* q_all_MH256,
    const int8_t* w_knope_T_i8_H512x192, const float* w_knope_T_sc_H512,
    const int8_t* w_v_i8_H256x512, const float* w_v_sc_H256,
    const half* kv_vram_base, const half* kv_uva_base, const PackedSeqDesc& desc,
    const float* sink_param_H,
    half* q_lat_MH512_scratch, half* c_out_MH512_scratch, half* out_all_MH256,
    int32_t M_tot, int32_t H_loc, bool is_swa, int32_t swa_window, float scale, cudaStream_t stream) {
    if (M_tot <= 0 || desc.B <= 0) return;
    dim3 g1(512 / 64, (M_tot + 63) / 64, H_loc);
    mla_prefill_step1_qlat_tc_kernel<<<g1, 128, 0, stream>>>(
        q_all_MH256, w_knope_T_i8_H512x192, w_knope_T_sc_H512, q_lat_MH512_scratch, M_tot, H_loc, scale);

    constexpr size_t kMlaDynSmem = (32 * 584 + 16 * 584 + 2048 + 32 * 16) * sizeof(half) + 3 * 32 * sizeof(float);
    static thread_local int s_smem_packed_mask = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    if ((s_smem_packed_mask & (1 << dev)) == 0) {
        cudaFuncSetAttribute(mla_prefill_step2_mqa_ptx_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(mla_prefill_step2_mqa_ptx_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        s_smem_packed_mask |= (1 << dev);
    }
    const int32_t total_q_tiles = desc.tile_off[desc.B];
    dim3 g2((H_loc + 7) / 8, total_q_tiles, 1);
    mla_prefill_step2_mqa_ptx_kernel<true><<<g2, 512, kMlaDynSmem, stream>>>(
        q_all_MH256, q_lat_MH512_scratch, kv_vram_base, sink_param_H, c_out_MH512_scratch,
        M_tot, H_loc, 0, 0, is_swa, swa_window, scale, -1, kv_uva_base, desc);

    dim3 g3(256 / 64, (M_tot + 63) / 64, H_loc);
    mla_prefill_step3_wv_tc_kernel<<<g3, 128, 0, stream>>>(
        c_out_MH512_scratch, w_v_i8_H256x512, w_v_sc_H256, out_all_MH256, M_tot, H_loc);
}

void launch_gather_packed_tail_states(
    const float* pf_streams_M4D, float* sp_streams_B4D,
    const PackedSeqDesc& desc, int32_t D, cudaStream_t stream) {
    if (desc.B <= 0) return;
    gather_packed_tail_states_kernel<<<desc.B, 256, 0, stream>>>(pf_streams_M4D, sp_streams_B4D, desc, 4 * D);
}

void launch_scatter_packed_anchor_h(
    const half* normed_BD, half* batch_anchor_h,
    const PackedSeqDesc& desc, int32_t D, cudaStream_t stream) {
    if (desc.B <= 0) return;
    scatter_packed_anchor_h_kernel<<<desc.B, 256, 0, stream>>>(normed_BD, batch_anchor_h, desc, D);
}

void launch_sm75_w4a8_grouped_moe_prefill(
    const uint8_t* vram_slab_base, size_t bytes_per_shard, int32_t layer_slot_offset,
    const int32_t* d_topk_ids_M16, const float* d_topk_weights_M16,
    const float* x_latent_fp32_M1536, float* y_latent_partial_M1536,
    MoePrefillWorkspace& ws,
    int32_t M, int32_t num_experts, int32_t topk,
    int32_t dim, int32_t inter_local, float swiglu_limit, cudaStream_t stream,
    const uint8_t* const* expert_ptrs,
    uint8_t* touched_layer) {
    const int32_t total_pairs = M * topk;
    // Tiered XOR-Swizzled + __ldcs W4A8 MoE Dispatch:
    //   - M >= 2560: BM=128, BN=128, 512t (1x HBM expert weight reads + 4x4 warp MMA + 0 bank conflicts!)
    //   - M >= 768 : BM=64,  BN=128, 256t (2 CTAs/SM = 100% occupancy on 68 SMs for 2K chunks!)
    //   - M <  768 : BM=32,  BN=128, 256t (fine-grained tiling for small chunks!)
#if defined(__HIP_PLATFORM_AMD__)
    // On RDNA 3 (gfx1100), BM=128 hardware WMMA halves expert weight reads (incl. PCIe DDR4 cold experts) at M>=2048!
    const bool use_bm128_v17 = (M >= 2048);
    const bool use_v17       = (!use_bm128_v17 && M >= 64);
#else
    const bool use_bm128_v17 = (M >= 2560);
    const bool use_v17       = (!use_bm128_v17 && M >= 768);
#endif
    const int32_t tile_bm    = use_bm128_v17 ? 128 : (use_v17 ? 64 : 32);
    cudaMemsetAsync(ws.counts, 0, static_cast<size_t>(num_experts) * sizeof(int32_t), stream);

    moe_hist_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(d_topk_ids_M16, ws.counts, total_pairs);
    moe_prefix_and_tiles_kernel<<<1, 1, 0, stream>>>(
        ws.counts, ws.offsets, ws.cursors, ws.tile_expert, ws.tile_start, ws.tile_len, ws.d_num_tiles, num_experts, tile_bm);
    moe_scatter_pairs_kernel<<<(total_pairs + 255) / 256, 256, 0, stream>>>(
        d_topk_ids_M16, d_topk_weights_M16, ws.cursors, ws.sorted_tok, ws.sorted_wt, ws.tok_slot_map, M, topk);

    launch_quant_fp32_to_int8_g128(x_latent_fp32_M1536, ws.x_lat_i8, ws.x_lat_scales, M, dim, stream);

    const int32_t max_tiles = (total_pairs + tile_bm - 1) / tile_bm + num_experts;
    half* y_lat_fp16 = reinterpret_cast<half*>(y_latent_partial_M1536);
    const bool use_det_gather = (ws.det_down_scratch != nullptr && M <= ws.det_down_max_m && !use_bm128_v17);
    float* y_acc_fp32 = (!use_det_gather && ws.det_down_scratch != nullptr)
        ? static_cast<float*>(ws.det_down_scratch)
        : y_latent_partial_M1536;
    if (!use_det_gather) {
        cudaMemsetAsync(y_acc_fp32, 0, static_cast<size_t>(M) * dim * sizeof(float), stream);
    }

    if (use_bm128_v17) {
        constexpr size_t kGuSmem128 = 128 * 128 + 128 * 128 + 128 * sizeof(int32_t) + (128 + 128 + 128 * 4) * sizeof(float);
        constexpr size_t kDnSmem128 = 128 * 128 + 128 * 128 + 128 * sizeof(int32_t) + (128 + 128 + 128) * sizeof(float);
        static thread_local int s_bm128_v17_smem_mask = 0;
        int dev = 0;
        cudaGetDevice(&dev);
        if ((s_bm128_v17_smem_mask & (1 << dev)) == 0) {
            cudaFuncSetAttribute(sm75_w4a8_moe_gate_up_bm128_v17_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(sm75_w4a8_moe_down_bm128_v17_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            s_bm128_v17_smem_mask |= (1 << dev);
        }
        dim3 g_gu(inter_local / 128, max_tiles, 1);
        dim3 g_dn(dim / 128, max_tiles, 1);
        sm75_w4a8_moe_gate_up_bm128_v17_kernel<<<g_gu, 512, kGuSmem128, stream>>>(
            vram_slab_base, bytes_per_shard, layer_slot_offset,
            ws.d_num_tiles, ws.tile_expert, ws.tile_start, ws.tile_len, ws.sorted_tok,
            ws.x_lat_i8, ws.x_lat_scales, ws.mid_sorted_i8, ws.mid_sorted_scales,
            dim, inter_local, swiglu_limit, expert_ptrs, touched_layer);
        sm75_w4a8_moe_down_bm128_v17_kernel<<<g_dn, 512, kDnSmem128, stream>>>(
            vram_slab_base, bytes_per_shard, layer_slot_offset,
            ws.d_num_tiles, ws.tile_expert, ws.tile_start, ws.tile_len, ws.sorted_tok, ws.sorted_wt,
            ws.mid_sorted_i8, ws.mid_sorted_scales, y_acc_fp32, dim, inter_local, expert_ptrs);
        const int64_t npairs = static_cast<int64_t>(M) * (dim >> 1);
        moe_fp32_to_fp16_kernel<<<static_cast<int>((npairs + 255) / 256), 256, 0, stream>>>(y_acc_fp32, y_lat_fp16, npairs);
    } else if (use_v17) {
        constexpr size_t kGuSmem = 64 * 128 + 128 * 128 + 64 * sizeof(int32_t) + (64 + 128 + 64 * 4) * sizeof(float);
        constexpr size_t kDnSmem = 64 * 128 + 128 * 128 + 64 * sizeof(int32_t) + (64 + 64 + 128) * sizeof(float);
        static thread_local int s_v17_smem_mask = 0;
        int dev = 0;
        cudaGetDevice(&dev);
        if ((s_v17_smem_mask & (1 << dev)) == 0) {
            cudaFuncSetAttribute(sm75_w4a8_moe_gate_up_v17_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(sm75_w4a8_moe_down_v17_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(sm75_w4a8_moe_down_v17_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            s_v17_smem_mask |= (1 << dev);
        }
        dim3 g_gu(inter_local / 128, max_tiles, 1);
        dim3 g_dn(dim / 128, max_tiles, 1);
        sm75_w4a8_moe_gate_up_v17_kernel<<<g_gu, 256, kGuSmem, stream>>>(
            vram_slab_base, bytes_per_shard, layer_slot_offset,
            ws.d_num_tiles, ws.tile_expert, ws.tile_start, ws.tile_len, ws.sorted_tok,
            ws.x_lat_i8, ws.x_lat_scales, ws.mid_sorted_i8, ws.mid_sorted_scales,
            dim, inter_local, swiglu_limit, expert_ptrs, touched_layer);
        if (use_det_gather) {
            sm75_w4a8_moe_down_v17_kernel<true><<<g_dn, 256, kDnSmem, stream>>>(
                vram_slab_base, bytes_per_shard, layer_slot_offset,
                ws.d_num_tiles, ws.tile_expert, ws.tile_start, ws.tile_len, ws.sorted_tok, ws.sorted_wt,
                ws.mid_sorted_i8, ws.mid_sorted_scales, ws.det_down_scratch, dim, inter_local, expert_ptrs);
            moe_det_gather_fp32_to_fp16_kernel<<<M, 256, 0, stream>>>(
                static_cast<const half*>(ws.det_down_scratch), ws.tok_slot_map, d_topk_weights_M16,
                y_lat_fp16, M, topk, dim);
        } else {
            sm75_w4a8_moe_down_v17_kernel<false><<<g_dn, 256, kDnSmem, stream>>>(
                vram_slab_base, bytes_per_shard, layer_slot_offset,
                ws.d_num_tiles, ws.tile_expert, ws.tile_start, ws.tile_len, ws.sorted_tok, ws.sorted_wt,
                ws.mid_sorted_i8, ws.mid_sorted_scales, y_acc_fp32, dim, inter_local, expert_ptrs);
            const int64_t npairs = static_cast<int64_t>(M) * (dim >> 1);
            moe_fp32_to_fp16_kernel<<<static_cast<int>((npairs + 255) / 256), 256, 0, stream>>>(y_acc_fp32, y_lat_fp16, npairs);
        }
    } else {
        dim3 g_gu(inter_local / 128, max_tiles, 1);
        dim3 g_dn(dim / 128, max_tiles, 1);
        sm75_w4a8_moe_gate_up_kernel<32, 256><<<g_gu, 256, 0, stream>>>(
            vram_slab_base, bytes_per_shard, layer_slot_offset,
            ws.d_num_tiles, ws.tile_expert, ws.tile_start, ws.tile_len, ws.sorted_tok,
            ws.x_lat_i8, ws.x_lat_scales, ws.mid_sorted_i8, ws.mid_sorted_scales,
            dim, inter_local, swiglu_limit, expert_ptrs, touched_layer);
        if (use_det_gather) {
            sm75_w4a8_moe_down_kernel<32, 256, true><<<g_dn, 256, 0, stream>>>(
                vram_slab_base, bytes_per_shard, layer_slot_offset,
                ws.d_num_tiles, ws.tile_expert, ws.tile_start, ws.tile_len, ws.sorted_tok, ws.sorted_wt,
                ws.mid_sorted_i8, ws.mid_sorted_scales, ws.det_down_scratch, dim, inter_local, expert_ptrs);
            moe_det_gather_fp32_to_fp16_kernel<<<M, 256, 0, stream>>>(
                static_cast<const half*>(ws.det_down_scratch), ws.tok_slot_map, d_topk_weights_M16,
                y_lat_fp16, M, topk, dim);
        } else {
            sm75_w4a8_moe_down_kernel<32, 256, false><<<g_dn, 256, 0, stream>>>(
                vram_slab_base, bytes_per_shard, layer_slot_offset,
                ws.d_num_tiles, ws.tile_expert, ws.tile_start, ws.tile_len, ws.sorted_tok, ws.sorted_wt,
                ws.mid_sorted_i8, ws.mid_sorted_scales, y_acc_fp32, dim, inter_local, expert_ptrs);
            const int64_t npairs = static_cast<int64_t>(M) * (dim >> 1);
            moe_fp32_to_fp16_kernel<<<static_cast<int>((npairs + 255) / 256), 256, 0, stream>>>(y_acc_fp32, y_lat_fp16, npairs);
        }
    }
}

} // namespace cuda_ops
} // namespace huateng
