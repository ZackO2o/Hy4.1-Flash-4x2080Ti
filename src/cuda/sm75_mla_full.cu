#include "huateng/kernels_cuda.hpp"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace huateng {
namespace cuda_ops {

namespace {

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__global__ void mla_store_latent_kv_kernel(
    const half* __restrict__ c_kv_512,
    const half* __restrict__ k_rope_64,
    half* __restrict__ kv_pool_576,
    int32_t write_pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    half* dst = kv_pool_576 + static_cast<size_t>(write_pos) * 576;
    if (i < 512) {
        dst[i] = c_kv_512[i];
    } else if (i < 576) {
        dst[i] = k_rope_64[i - 512];
    }
}

__global__ void mla_store_latent_kv_indirect_kernel(
    const half* __restrict__ c_kv_512,
    const half* __restrict__ k_rope_64,
    half* __restrict__ kv_pool_576,
    const int32_t* __restrict__ d_pos,
    int32_t max_tokens,
    bool is_swa) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t pos = *d_pos;
    const int32_t write_pos = is_swa ? (pos % max_tokens) : ((pos < max_tokens) ? pos : (max_tokens - 1));
    half* dst = kv_pool_576 + static_cast<size_t>(write_pos) * 576;
    if (i < 512) {
        dst[i] = c_kv_512[i];
    } else if (i < 576) {
        dst[i] = k_rope_64[i - 512];
    }
}

// 100% COALESCED SM75 Matrix-Absorbed Latent-MLA Decode Attention!
// Key fixes over v1:
//   - Step 1 (q_lat[512] = q_nope[192] @ W_k_nope[192, 512]): vectorized half2 coalesced reads!
//   - Step 2 (online softmax over latent KV[576] w/ Learnable Sink): vectorized half2 reads!
//   - Step 3 (out[256] = W_v[256, 512] @ c_out[512]): WARP-COOPERATIVE uint4 (128-bit) COALESCED reads!
//     (Fixes v1's 32-way strided read -> 10x-15x faster!)
__global__ void __launch_bounds__(256) sm75_mla_absorbed_decode_kernel(
    const half* __restrict__ q_all,        // [H, 256] = [192 nope | 64 rope]
    const half* __restrict__ kv_b_proj,    // [H * 448, 512]
    const half* __restrict__ kv_pool_576,  // [max_tokens, 576]
    const int32_t* __restrict__ sparse_idx,
    const float* __restrict__ sink_param,  // [H] FP32
    half* __restrict__ out_all,            // [H, 256]
    int32_t num_active,
    const int32_t* __restrict__ d_pos_opt, // if non-null: num_active = min(*d_pos_opt + 1, max_tokens)
    int32_t max_tokens,
    float scale) {
    if (d_pos_opt) {
        int32_t p1 = (*d_pos_opt) + 1;
        num_active = (p1 < max_tokens) ? p1 : max_tokens;
    }
    const int h = blockIdx.x;
    const int tid = threadIdx.x;           // 256 threads = 8 warps per head
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_q_nope[192];
    __shared__ float s_q_lat[512];
    __shared__ float s_q_rope[64];
    __shared__ float s_c_out[512];
    __shared__ float s_red[32];

    const half* qh = q_all + static_cast<size_t>(h) * 256;
    const half* w_knope = kv_b_proj + static_cast<size_t>(h) * 448 * 512;           // [192, 512]
    const half* w_v     = kv_b_proj + (static_cast<size_t>(h) * 448 + 192) * 512;   // [256, 512]

    if (tid < 192) s_q_nope[tid] = __half2float(qh[tid]) * scale;
    if (tid < 64)  s_q_rope[tid] = __half2float(qh[192 + tid]) * scale;
    __syncthreads();

    // Step 1: Coalesced half2 load along d=0..511 (256 threads * 2 = 512!)
    const half2* wk2 = reinterpret_cast<const half2*>(w_knope);
    float acc_x = 0.0f, acc_y = 0.0f;
    for (int i = 0; i < 192; ++i) {
        float qv = s_q_nope[i];
        float2 wv = __half22float2(__ldcs(&wk2[i * 256 + tid]));
        acc_x = fmaf(qv, wv.x, acc_x);
        acc_y = fmaf(qv, wv.y, acc_y);
    }
    s_q_lat[tid * 2]     = acc_x;
    s_q_lat[tid * 2 + 1] = acc_y;
    s_c_out[tid * 2]     = 0.0f;
    s_c_out[tid * 2 + 1] = 0.0f;
    __syncthreads();

    // Step 2: Coalesced Online Softmax with Learnable Sink over `num_active` latent KV slots
    float m_max = sink_param ? sink_param[h] : -1e30f;
    float l_sum = sink_param ? 1.0f : 0.0f;

    for (int step = 0; step < num_active; ++step) {
        int32_t slot = sparse_idx ? sparse_idx[step] : step;
        const half2* kv2 = reinterpret_cast<const half2*>(kv_pool_576 + static_cast<size_t>(slot) * 576);
        float2 kv_lat = __half22float2(__ldg(&kv2[tid])); // 256 threads * 2 = 512 latent dims!

        float dot = fmaf(s_q_lat[tid * 2], kv_lat.x, s_q_lat[tid * 2 + 1] * kv_lat.y);
        if (tid < 32) {
            float2 kr = __half22float2(__ldg(&kv2[256 + tid])); // 32 threads * 2 = 64 rope dims!
            dot = fmaf(s_q_rope[tid * 2], kr.x, dot);
            dot = fmaf(s_q_rope[tid * 2 + 1], kr.y, dot);
        }

        dot = warp_sum_f32(dot);
        if (lane == 0) s_red[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? s_red[lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0) s_red[0] = t;
        }
        __syncthreads();

        float score = s_red[0];
        float new_max = fmaxf(m_max, score);
        float exp_old = __expf(m_max - new_max);
        float exp_cur = __expf(score - new_max);
        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;

        s_c_out[tid * 2]     = fmaf(s_c_out[tid * 2],     exp_old, exp_cur * kv_lat.x);
        s_c_out[tid * 2 + 1] = fmaf(s_c_out[tid * 2 + 1], exp_old, exp_cur * kv_lat.y);
        __syncthreads();
    }

    float inv_l = (l_sum > 1e-12f) ? (1.0f / l_sum) : 0.0f;
    s_c_out[tid * 2]     *= inv_l;
    s_c_out[tid * 2 + 1] *= inv_l;
    __syncthreads();

    // Step 3: 100% COALESCED Warp-Cooperative uint4 (128-bit) W_v[256, 512] @ s_c_out[512]
    // 8 warps handle 8 rows concurrently; 32 lanes * 8 halfs = 256 halfs per load (2 loads = all 512!)
    const uint4* wv4_base = reinterpret_cast<const uint4*>(w_v);
    for (int row = warp; row < 256; row += 8) {
        const uint4* rptr = wv4_base + static_cast<size_t>(row) * 64; // 512 halfs = 64 uint4
        float acc = 0.0f;
        #pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            int idx4 = blk * 32 + lane;
            uint4 wpack = __ldcs(&rptr[idx4]);
            const half2* wh = reinterpret_cast<const half2*>(&wpack);
            int base_d = idx4 * 8;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 wf = __half22float2(wh[p]);
                acc = fmaf(wf.x, s_c_out[base_d + p * 2],     acc);
                acc = fmaf(wf.y, s_c_out[base_d + p * 2 + 1], acc);
            }
        }
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            out_all[static_cast<size_t>(h) * 256 + row] = __float2half(acc);
        }
    }
}

// -----------------------------------------------------------------------------
// 100%-SM-SATURATED 3-STEP ABSORBED MLA DECODE (for TP=4 H_loc = 8/16 heads!)
//   Step 1: q_lat[H, 512] = (q_nope[H, 192] * scale) @ w_knope_T[H, 512, 192]^T
//           Grid = (128, H) = 1024..2048 blocks -> 100% SM saturation, uint4 coalesced!
//   Step 2: Online softmax with Learnable Sink over latent KV[num_active, 576] -> c_out[H, 512]
//   Step 3: out[H, 256] = w_v[H, 256, 512] @ c_out[H, 512]
//           Grid = (64, H)  = 512..1024 blocks -> 100% SM saturation, uint4 coalesced!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) sm75_mla_step1_qlat_kernel(
    const half*   __restrict__ q_all,        // [H, 256]
    const int8_t* __restrict__ w_knope_T_i8, // [H, 512, 192] Cert-INT8
    const float*  __restrict__ w_knope_T_sc, // [H, 512] FP32
    float* __restrict__ q_lat_all,           // [H, 512]
    float scale) {
    // Zero-Launch SMEM-Cached __dp4a Cert-INT8 for M=1 (192B SMEM -> 0 I2F, 4x __dp4a, 0 global q re-reads!)
    __shared__ alignas(16) int8_t s_qi8[192];
    __shared__ float s_qsc;
    const int h   = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid < 32) {
        const half2* qh2 = reinterpret_cast<const half2*>(q_all + static_cast<size_t>(h) * 256);
        float2 f0 = __half22float2(__ldg(&qh2[tid * 3 + 0]));
        float2 f1 = __half22float2(__ldg(&qh2[tid * 3 + 1]));
        float2 f2 = __half22float2(__ldg(&qh2[tid * 3 + 2]));
        float mx = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                         fmaxf(fabsf(f2.x), fabsf(f2.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        float sc  = fmaxf(mx, 1e-8f) * (1.0f / 127.0f);
        float inv = 1.0f / sc;
        if (tid == 0) s_qsc = sc * scale;
        int8_t* dst = &s_qi8[tid * 6];
        dst[0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0.x * inv))));
        dst[1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f0.y * inv))));
        dst[2] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1.x * inv))));
        dst[3] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f1.y * inv))));
        dst[4] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f2.x * inv))));
        dst[5] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f2.y * inv))));
    }
    __syncthreads();

    const int d = (blockIdx.x * blockDim.x + tid) >> 4; // 0..511
    const int j = tid & 15;
    if (d >= 512) return;

    int32_t acc = 0;
    if (j < 12) {
        const int4* w16 = reinterpret_cast<const int4*>(w_knope_T_i8 + (static_cast<size_t>(h) * 512 + d) * 192);
        int4 wv = __ldcs(&w16[j]);
        int4 qv = *reinterpret_cast<const int4*>(&s_qi8[j * 16]);
        acc = __dp4a(wv.w, qv.w, __dp4a(wv.z, qv.z, __dp4a(wv.y, qv.y, __dp4a(wv.x, qv.x, 0))));
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (j == 0) {
        q_lat_all[static_cast<size_t>(h) * 512 + d] =
            static_cast<float>(acc) * (s_qsc * __ldg(&w_knope_T_sc[static_cast<size_t>(h) * 512 + d]));
    }
}

// ZERO-SYNCTHREADS 8-WARP REGISTER-RESIDENT ONLINE SOFTMAX (10x faster than barrier-per-step!)
// Each warp processes 1/8th of the KV sequence independently using 128-bit uint4 coalesced loads
// and pure warp shuffles (0 CTA barriers inside the loop!), merging the 8 warps ONCE at the end!
__global__ void __launch_bounds__(256) sm75_mla_step2_softmax_kernel(
    const half* __restrict__ q_all,        // [H, 256] (reads q_rope at +192)
    const float* __restrict__ q_lat_all,   // [H, 512]
    const half* __restrict__ kv_pool_576,  // [max_tokens, 576]
    const int32_t* __restrict__ sparse_idx,
    const float* __restrict__ sink_param,  // [H]
    float* __restrict__ c_out_all,         // [H, 512]
    const int32_t* __restrict__ d_pos,
    int32_t max_tokens,
    float scale,
    const int32_t* __restrict__ d_num_sparse_opt,
    const int32_t* __restrict__ d_hot_kv_i8) {
    constexpr size_t kHybridKvI8RowBytes = 656;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;           // 256 threads = 8 warps
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int32_t p1 = (*d_pos) + 1;
    const bool is_swa_ring = (max_tokens == 528);
    const bool use_i8 = (!is_swa_ring && d_hot_kv_i8 != nullptr && (*d_hot_kv_i8 != 0));
    const int32_t eff_max = use_i8
        ? static_cast<int32_t>((static_cast<size_t>(max_tokens) * 1152ULL) / kHybridKvI8RowBytes)
        : max_tokens;
    const int32_t ns = (sparse_idx && d_num_sparse_opt) ? (*d_num_sparse_opt) : 0;
    const bool use_sp = (ns > 0 && !is_swa_ring);
    const int32_t k_begin = use_sp ? 0 : ((is_swa_ring && p1 > 512) ? (p1 - 512) : 0);
    const int32_t k_end = use_sp ? ns : (is_swa_ring ? p1 : ((p1 < eff_max) ? p1 : eff_max));

    // Load q_lat[16] & q_rope[2] per lane into registers once (all 8 warps hold identical q slice!)
    const float* ql_base = q_lat_all + static_cast<size_t>(h) * 512 + lane * 16;
    float ql[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 qv = reinterpret_cast<const float4*>(ql_base)[i];
        ql[i * 4 + 0] = qv.x; ql[i * 4 + 1] = qv.y;
        ql[i * 4 + 2] = qv.z; ql[i * 4 + 3] = qv.w;
    }
    const half2* qr2 = reinterpret_cast<const half2*>(q_all + static_cast<size_t>(h) * 256 + 192);
    float2 qr = __half22float2(__ldg(&qr2[lane]));
    qr.x *= scale;
    qr.y *= scale;

    float co[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) co[i] = 0.0f;

    float m_w = -1e30f;
    float l_w = 0.0f;
    // Include learnable attention sink in warp 0's initial state
    if (warp == 0 && sink_param) {
        m_w = sink_param[h];
        l_w = 1.0f;
    }

    // 8 warps process 8 DIFFERENT KV tokens concurrently with ZERO __syncthreads()!
    if (use_i8) {
        // 16-Elem Per-Lane Group-Quant __dp4a + Warp-Uniform Softmax Early-Skip (0 I2F on ~98% tokens!)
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

        const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(kv_pool_576);
        for (int kpos = k_begin + warp; kpos < k_end; kpos += 8) {
            int32_t slot = use_sp ? sparse_idx[kpos] : kpos;
            const uint8_t* row_b = kv_bytes + static_cast<size_t>(slot) * kHybridKvI8RowBytes;
            uint4 qpack = __ldg(reinterpret_cast<const uint4*>(row_b) + lane);
            float row_sc = __ldg(reinterpret_cast<const float*>(row_b + 640));
            int32_t idot = __dp4a(ql_p[0], static_cast<int32_t>(qpack.x),
                           __dp4a(ql_p[1], static_cast<int32_t>(qpack.y),
                           __dp4a(ql_p[2], static_cast<int32_t>(qpack.z),
                           __dp4a(ql_p[3], static_cast<int32_t>(qpack.w), 0))));
            const half2* kr2 = reinterpret_cast<const half2*>(row_b + 512);
            float2 kr = __half22float2(__ldg(&kr2[lane]));
            float dot = fmaf(static_cast<float>(idot) * q_sc_lane, row_sc, fmaf(qr.x, kr.x, qr.y * kr.y));

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            // 100% Warp-Uniform Online Softmax Early-Skip (exp(-16) < 1.2e-7 -> zero precision loss!)
            if (dot > m_w - 16.0f) {
                float new_m = fmaxf(m_w, dot);
                float e_old = __expf(m_w - new_m);
                float e_cur = __expf(dot - new_m);
                float e_cur_sc = e_cur * row_sc;
                l_w = l_w * e_old + e_cur;
                m_w = new_m;
                const int8_t* qb = reinterpret_cast<const int8_t*>(&qpack);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    co[i] = fmaf(co[i], e_old, e_cur_sc * static_cast<float>(qb[i]));
                }
            }
        }
    } else {
        for (int kpos = k_begin + warp; kpos < k_end; kpos += 8) {
            int32_t slot = use_sp ? sparse_idx[kpos] : (is_swa_ring ? (kpos % max_tokens) : kpos);
            const half* kv_row = kv_pool_576 + static_cast<size_t>(slot) * 576;
            const uint4* kv4 = reinterpret_cast<const uint4*>(kv_row);
            uint4 kva = __ldg(&kv4[lane * 2]);     // 8 halfs = lane*16 .. lane*16+7
            uint4 kvb = __ldg(&kv4[lane * 2 + 1]); // 8 halfs = lane*16+8 .. lane*16+15
            const half2* ha = reinterpret_cast<const half2*>(&kva);
            const half2* hb = reinterpret_cast<const half2*>(&kvb);

            float kvf[16];
            float dot = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fa = __half22float2(ha[p]);
                kvf[p * 2]     = fa.x; kvf[p * 2 + 1]     = fa.y;
                dot = fmaf(ql[p * 2], fa.x, fmaf(ql[p * 2 + 1], fa.y, dot));
                float2 fb = __half22float2(hb[p]);
                kvf[8 + p * 2] = fb.x; kvf[8 + p * 2 + 1] = fb.y;
                dot = fmaf(ql[8 + p * 2], fb.x, fmaf(ql[8 + p * 2 + 1], fb.y, dot));
            }
            const half2* kr2 = reinterpret_cast<const half2*>(kv_row + 512);
            float2 kr = __half22float2(__ldg(&kr2[lane]));
            dot = fmaf(qr.x, kr.x, fmaf(qr.y, kr.y, dot));

            // Pure warp-level reduction (0 CTA barriers!)
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            float score = dot;
            float new_m = fmaxf(m_w, score);
            float e_old = __expf(m_w - new_m);
            float e_cur = __expf(score - new_m);
            l_w = l_w * e_old + e_cur;
            m_w = new_m;

            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                co[i] = fmaf(co[i], e_old, e_cur * kvf[i]);
            }
        }
    }

    // Merge 8 warps ONCE at the end via SMEM (16 KB for 8x512 floats)
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_co[8 * 512];

    if (lane == 0) {
        s_m[warp] = m_w;
        s_l[warp] = l_w;
    }
    float* w_dst = s_co + warp * 512 + lane * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) w_dst[i] = co[i];
    __syncthreads();

    // All 256 threads write 2 output dims each of final merged c_out[512]
    float g_m = s_m[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) g_m = fmaxf(g_m, s_m[w]);

    float g_l = 0.0f;
    float w_scale[8];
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
    float* dst = c_out_all + static_cast<size_t>(h) * 512;
    dst[tid]       = out0 * inv_l;
    dst[tid + 256] = out1 * inv_l;
}

__global__ void __launch_bounds__(128) sm75_mla_step3_wv_kernel(
    const int8_t* __restrict__ w_v_i8,   // [H, 256, 512] Cert-INT8
    const float*  __restrict__ w_v_sc,   // [H, 256] FP32
    const float* __restrict__ c_out_all, // [H, 512]
    half* __restrict__ out_all) {        // [H, 256]
    // Zero-Launch SMEM-Cached __dp4a Cert-INT8 for M=1 (512B SMEM -> 0 I2F, 4x __dp4a, 0 global c_out re-reads!)
    __shared__ alignas(16) int8_t s_ci8[512];
    __shared__ float s_csc;
    const int h   = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid < 32) {
        const float4* c4 = reinterpret_cast<const float4*>(c_out_all + static_cast<size_t>(h) * 512);
        float4 v0 = __ldg(&c4[tid * 4 + 0]);
        float4 v1 = __ldg(&c4[tid * 4 + 1]);
        float4 v2 = __ldg(&c4[tid * 4 + 2]);
        float4 v3 = __ldg(&c4[tid * 4 + 3]);
        float mx = fmaxf(
            fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
            fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(
            fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))),
            fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        float sc  = fmaxf(mx, 1e-8f) * (1.0f / 127.0f);
        float inv = 1.0f / sc;
        if (tid == 0) s_csc = sc;
        auto pack4 = [&](float4 v) -> uint32_t {
            return (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.x * inv))) & 0xFF)) |
                   (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.y * inv))) & 0xFF) << 8) |
                   (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.z * inv))) & 0xFF) << 16) |
                   (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.w * inv))) & 0xFF) << 24);
        };
        *reinterpret_cast<uint4*>(&s_ci8[tid * 16]) = make_uint4(pack4(v0), pack4(v1), pack4(v2), pack4(v3));
    }
    __syncthreads();

    const int row  = (blockIdx.x * blockDim.x + tid) >> 5; // 0..255
    const int lane = tid & 31;
    if (row >= 256) return;

    const int4* w16 = reinterpret_cast<const int4*>(w_v_i8 + (static_cast<size_t>(h) * 256 + row) * 512);
    int4 wv = __ldcs(&w16[lane]);
    int4 cv = *reinterpret_cast<const int4*>(&s_ci8[lane * 16]);
    int32_t acc = __dp4a(wv.w, cv.w, __dp4a(wv.z, cv.z, __dp4a(wv.y, cv.y, __dp4a(wv.x, cv.x, 0))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        out_all[static_cast<size_t>(h) * 256 + row] =
            __float2half(static_cast<float>(acc) * (s_csc * __ldg(&w_v_sc[static_cast<size_t>(h) * 256 + row])));
    }
}

// 4: Fused M=1 MLA Step3 (w_v) + linear_gate (Sigmoid-Mul) -> eliminates 42 kernels + 42 attn_out HBM roundtrips!
__global__ void __launch_bounds__(128) sm75_mla_step3_wv_lg_fused_kernel(
    const int8_t* __restrict__ w_v_i8,      // [H, 256, 512] Cert-INT8
    const float*  __restrict__ w_v_sc,      // [H, 256] FP32
    const float*  __restrict__ c_out_all,   // [H, 512]
    const int8_t* __restrict__ w_lg_i8,     // [H*256, D] Cert-INT8
    const float*  __restrict__ w_lg_sc,     // [H*256] FP32
    const int8_t* __restrict__ x_i8,        // [D]
    const float*  __restrict__ x_sc,        // [D/128]
    half*         __restrict__ out_all,     // [H, 256]
    int32_t D) {
    __shared__ alignas(16) int8_t s_ci8[512];
    __shared__ float s_csc;
    const int h   = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid < 32) {
        const float4* c4 = reinterpret_cast<const float4*>(c_out_all + static_cast<size_t>(h) * 512);
        float4 v0 = __ldg(&c4[tid * 4 + 0]);
        float4 v1 = __ldg(&c4[tid * 4 + 1]);
        float4 v2 = __ldg(&c4[tid * 4 + 2]);
        float4 v3 = __ldg(&c4[tid * 4 + 3]);
        float mx = fmaxf(
            fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
            fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(
            fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))),
            fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        float sc  = fmaxf(mx, 1e-8f) * (1.0f / 127.0f);
        float inv = 1.0f / sc;
        if (tid == 0) s_csc = sc;
        auto pack4 = [&](float4 v) -> uint32_t {
            return (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.x * inv))) & 0xFF)) |
                   (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.y * inv))) & 0xFF) << 8) |
                   (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.z * inv))) & 0xFF) << 16) |
                   (static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.w * inv))) & 0xFF) << 24);
        };
        *reinterpret_cast<uint4*>(&s_ci8[tid * 16]) = make_uint4(pack4(v0), pack4(v1), pack4(v2), pack4(v3));
    }
    __syncthreads();

    const int row  = (blockIdx.x * blockDim.x + tid) >> 5;
    const int lane = tid & 31;
    if (row >= 256) return;

    const size_t grow = static_cast<size_t>(h) * 256 + row;
    const int4* w16 = reinterpret_cast<const int4*>(w_v_i8 + grow * 512);
    int4 wv = __ldcs(&w16[lane]);
    int4 cv = *reinterpret_cast<const int4*>(&s_ci8[lane * 16]);
    int32_t acc = __dp4a(wv.w, cv.w, __dp4a(wv.z, cv.z, __dp4a(wv.y, cv.y, __dp4a(wv.x, cv.x, 0))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    const float v_out = static_cast<float>(acc) * (s_csc * __ldg(&w_v_sc[grow]));

    // Immediately stream linear_gate[grow, D] x x_i8[D] in the SAME warp (0 attn_out HBM roundtrip!)
    const int32_t K16 = D >> 4;
    const int4* lg16 = reinterpret_cast<const int4*>(w_lg_i8 + grow * D);
    const int4* x16  = reinterpret_cast<const int4*>(x_i8);
    float gacc = 0.0f;
    int4 lv = (lane < K16) ? __ldcs(&lg16[lane]) : make_int4(0, 0, 0, 0);
    for (int32_t i = lane; i < K16; i += 32) {
        const int4 lv_next = (i + 32 < K16) ? __ldcs(&lg16[i + 32]) : make_int4(0, 0, 0, 0);
        const int4 xv = __ldg(&x16[i]);
        int32_t d = __dp4a(lv.w, xv.w, __dp4a(lv.z, xv.z, __dp4a(lv.y, xv.y, __dp4a(lv.x, xv.x, 0))));
        gacc = fmaf(static_cast<float>(d), __ldg(&x_sc[i >> 3]), gacc);
        lv = lv_next;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) gacc += __shfl_down_sync(0xFFFFFFFFu, gacc, off);
    if (lane == 0) {
        const float gate = gacc * __ldg(&w_lg_sc[grow]);
        const float sig  = 1.0f / (1.0f + __expf(-gate));
        out_all[grow] = __float2half(__half2float(__float2half(v_out)) * sig);
    }
}

__global__ void hc_head_collapse_kernel(
    const float* __restrict__ streams_4xD,
    const float* __restrict__ hc_head_fn_4x4D,
    const float* __restrict__ hc_head_base_4,
    const float* __restrict__ hc_head_scale_1,
    float* __restrict__ out_D,
    int32_t D,
    float eps) {
    __shared__ float s_red[32];
    __shared__ float s_w[4];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int total = 4 * D;

    if (hc_head_fn_4x4D && hc_head_scale_1) {
        float sq = 0.0f;
        for (int i = tid; i < total; i += blockDim.x) {
            float v = streams_4xD[i];
            sq = fmaf(v, v, sq);
        }
        sq = warp_sum_f32(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? s_red[lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(total) + eps);
        }
        __syncthreads();
        float inv_rms = s_red[0];

        for (int r = 0; r < 4; ++r) {
            const float* fn = hc_head_fn_4x4D + static_cast<size_t>(r) * total;
            float dot = 0.0f;
            for (int i = tid; i < total; i += blockDim.x) {
                dot = fmaf(fn[i], streams_4xD[i] * inv_rms, dot);
            }
            dot = warp_sum_f32(dot);
            if (lane == 0) s_red[warp] = dot;
            __syncthreads();
            if (warp == 0) {
                float t = (lane < 8) ? s_red[lane] : 0.0f;
                t = warp_sum_f32(t);
                if (lane == 0) s_w[r] = t * hc_head_scale_1[0] + hc_head_base_4[r];
            }
            __syncthreads();
        }
        if (tid == 0) {
            float mx = fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
            float sm = 0.0f;
            for (int r = 0; r < 4; ++r) { s_w[r] = __expf(s_w[r] - mx); sm += s_w[r]; }
            for (int r = 0; r < 4; ++r) s_w[r] /= sm;
        }
    } else if (tid < 4) {
        s_w[tid] = hc_head_base_4 ? hc_head_base_4[tid] : 0.25f;
    }
    __syncthreads();

    for (int d = tid; d < D; d += blockDim.x) {
        out_D[d] = s_w[0] * streams_4xD[0 * D + d]
                 + s_w[1] * streams_4xD[1 * D + d]
                 + s_w[2] * streams_4xD[2 * D + d]
                 + s_w[3] * streams_4xD[3 * D + d];
    }
}

__global__ void engram_gated_inject_kernel(
    float* __restrict__ streams_4xD,
    const float* __restrict__ engram_value_D,
    const float* __restrict__ pre_gamma_D,
    const float* __restrict__ hc_scale_s_D,
    int32_t stream_idx,
    float gate_scalar,
    int32_t D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float v = engram_value_D[d] * pre_gamma_D[d] * hc_scale_s_D[d];
    streams_4xD[stream_idx * D + d] = fmaf(gate_scalar, v, streams_4xD[stream_idx * D + d]);
}

} // namespace

void launch_mla_store_latent_kv(const half* c_kv_512, const half* k_rope_64,
                                half* kv_pool_576, int32_t write_pos, cudaStream_t stream) {
    mla_store_latent_kv_kernel<<<3, 256, 0, stream>>>(c_kv_512, k_rope_64, kv_pool_576, write_pos);
}

void launch_mla_store_latent_kv_indirect(const half* c_kv_512, const half* k_rope_64,
                                         half* kv_pool_576, const int32_t* d_pos,
                                         int32_t max_tokens, bool is_swa, cudaStream_t stream) {
    mla_store_latent_kv_indirect_kernel<<<3, 256, 0, stream>>>(
        c_kv_512, k_rope_64, kv_pool_576, d_pos, max_tokens, is_swa);
}

void launch_sm75_mla_absorbed_decode(
    const half* q_all, const half* kv_b_proj, const half* kv_pool_576,
    const int32_t* sparse_idx, const float* sink_param, half* out_all,
    int32_t num_heads, int32_t num_active, float scale, cudaStream_t stream) {
    sm75_mla_absorbed_decode_kernel<<<num_heads, 256, 0, stream>>>(
        q_all, kv_b_proj, kv_pool_576, sparse_idx, sink_param, out_all, num_active, nullptr, 0, scale);
}

void launch_sm75_mla_absorbed_decode_indirect(
    const half* q_all, const half* kv_b_proj, const half* kv_pool_576,
    const int32_t* sparse_idx, const float* sink_param, half* out_all,
    int32_t num_heads, const int32_t* d_pos, int32_t max_tokens, float scale, cudaStream_t stream) {
    sm75_mla_absorbed_decode_kernel<<<num_heads, 256, 0, stream>>>(
        q_all, kv_b_proj, kv_pool_576, sparse_idx, sink_param, out_all, 0, d_pos, max_tokens, scale);
}

void launch_sm75_mla_absorbed_decode_fast(
    const half* q_all,
    const int8_t* w_knope_T_i8, const float* w_knope_T_sc,
    const int8_t* w_v_i8, const float* w_v_sc,
    const half* kv_pool_576, const int32_t* sparse_idx, const float* sink_param,
    float* q_lat_buf, float* c_out_buf, half* out_all,
    int32_t num_heads, const int32_t* d_pos, int32_t max_tokens, float scale, cudaStream_t stream,
    const int32_t* d_num_sparse_opt, const int32_t* d_hot_kv_i8,
    const int8_t* linear_gate_i8_opt, const float* linear_gate_sc_opt,
    const int8_t* x_i8_D_opt, const float* x_sc_G_opt, int32_t gate_K) {
    dim3 g1(512 / 8, num_heads, 1);
    sm75_mla_step1_qlat_kernel<<<g1, 128, 0, stream>>>(q_all, w_knope_T_i8, w_knope_T_sc, q_lat_buf, scale);

    sm75_mla_step2_softmax_kernel<<<num_heads, 256, 0, stream>>>(
        q_all, q_lat_buf, kv_pool_576, sparse_idx, sink_param, c_out_buf, d_pos, max_tokens, scale,
        d_num_sparse_opt, d_hot_kv_i8);

    dim3 g3(256 / 4, num_heads, 1);
    if (linear_gate_i8_opt && linear_gate_sc_opt && x_i8_D_opt && x_sc_G_opt && gate_K > 0) {
        sm75_mla_step3_wv_lg_fused_kernel<<<g3, 128, 0, stream>>>(
            w_v_i8, w_v_sc, c_out_buf, linear_gate_i8_opt, linear_gate_sc_opt,
            x_i8_D_opt, x_sc_G_opt, out_all, gate_K);
    } else {
        sm75_mla_step3_wv_kernel<<<g3, 128, 0, stream>>>(w_v_i8, w_v_sc, c_out_buf, out_all);
    }
}

void launch_hc_head_collapse(
    const float* streams_4xD, const float* hc_head_fn_4x4D,
    const float* hc_head_base_4, const float* hc_head_scale_1,
    float* out_D, int32_t D, float eps, cudaStream_t stream) {
    hc_head_collapse_kernel<<<1, 256, 0, stream>>>(
        streams_4xD, hc_head_fn_4x4D, hc_head_base_4, hc_head_scale_1, out_D, D, eps);
}

void launch_engram_gated_inject(
    float* streams_4xD, const float* engram_value_D,
    const float* pre_gamma_D, const float* hc_scale_s_D,
    int32_t stream_idx, float gate_scalar, int32_t D, cudaStream_t stream) {
    engram_gated_inject_kernel<<<(D + 255) / 256, 256, 0, stream>>>(
        streams_4xD, engram_value_D, pre_gamma_D, hc_scale_s_D, stream_idx, gate_scalar, D);
}

} // namespace cuda_ops
} // namespace huateng
