#include "huateng/kernels_engram.hpp"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace huateng {
namespace cuda_ops {

namespace {

__device__ __forceinline__ float warp_sum_eng(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__global__ void __launch_bounds__(256) sm75_engram_value_and_key_stats_kernel(
    float*       __restrict__ vk_out_M_vk,
    const float* __restrict__ vk_bias_vk,
    const float* __restrict__ pre_gamma_3072,
    const float* __restrict__ streams_M4D,
    const float* __restrict__ norm_key_w_4xdloc,
    const float* __restrict__ norm_query_w_4x3072,
    float*       __restrict__ main_sig_M3072,
    float*       __restrict__ stats_M8,
    int32_t M,
    int32_t rank,
    int32_t key_d_loc,
    float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;

    __shared__ float s_red0[8];
    __shared__ float s_red1[8];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int vk_stride = 3072 + 4 * key_d_loc;

    float* vkm = vk_out_M_vk + static_cast<size_t>(m) * vk_stride;
    float* ms_dst = main_sig_M3072 + static_cast<size_t>(m) * 3072;
    float* stm = stats_M8 + static_cast<size_t>(m) * 8;

    // 1. Full replicated value_proj[0..3071] + bias -> exact local FP32 main_sig (0 cross-GPU AR!)
    float v_sq = 0.0f;
    for (int d = tid; d < 3072; d += 256) {
        float v = vkm[d] + __ldg(&vk_bias_vk[d]);
        vkm[d] = v;
        v_sq = fmaf(v, v, v_sq);
    }
    v_sq = warp_sum_eng(v_sq);
    if (lane == 0) s_red0[warp] = v_sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_red0[lane] : 0.0f;
        tot = warp_sum_eng(tot);
        if (lane == 0) s_red0[0] = rsqrtf(tot * (1.0f / 3072.0f) + rms_eps);
    }
    __syncthreads();
    const float v_inv = s_red0[0];
    for (int d = tid; d < 3072; d += 256) {
        ms_dst[d] = vkm[d] * v_inv * __ldg(&pre_gamma_3072[d]);
    }

    // 2. For each of the 4 iHC streams: full-3072 query RMSNorm + local-key_d_loc key_sq & key.query dot
    const int d_base = rank * key_d_loc;
    for (int s = 0; s < 4; ++s) {
        const float* q_row = streams_M4D + (static_cast<size_t>(m) * 4 + s) * 3072;
        float q_sq = 0.0f;
        for (int d = tid; d < 3072; d += 256) {
            float qv = q_row[d];
            q_sq = fmaf(qv, qv, q_sq);
        }
        q_sq = warp_sum_eng(q_sq);
        if (lane == 0) s_red0[warp] = q_sq;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red0[lane] : 0.0f;
            tot = warp_sum_eng(tot);
            if (lane == 0) s_red0[0] = rsqrtf(tot * (1.0f / 3072.0f) + rms_eps);
        }
        __syncthreads();
        const float q_inv = s_red0[0];

        float* k_row = vkm + 3072 + s * key_d_loc;
        const float* kb_row = vk_bias_vk + 3072 + s * key_d_loc;
        const float* nk_w = norm_key_w_4xdloc + s * key_d_loc;
        const float* nq_w = norm_query_w_4x3072 + s * 3072;
        float k_sq = 0.0f;
        float kq_dot = 0.0f;
        for (int dl = tid; dl < key_d_loc; dl += 256) {
            float kv = k_row[dl] + __ldg(&kb_row[dl]);
            k_sq = fmaf(kv, kv, k_sq);
            const int d = d_base + dl;
            float qn = q_row[d] * q_inv * __ldg(&nq_w[d]);
            kq_dot = fmaf(kv * __ldg(&nk_w[dl]), qn, kq_dot);
        }
        k_sq = warp_sum_eng(k_sq);
        kq_dot = warp_sum_eng(kq_dot);
        if (lane == 0) {
            s_red0[warp] = k_sq;
            s_red1[warp] = kq_dot;
        }
        __syncthreads();
        if (warp == 0) {
            float t0 = (lane < 8) ? s_red0[lane] : 0.0f;
            float t1 = (lane < 8) ? s_red1[lane] : 0.0f;
            t0 = warp_sum_eng(t0);
            t1 = warp_sum_eng(t1);
            if (lane == 0) {
                stm[s]     = t0;
                stm[4 + s] = t1;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) sm75_engram_gate_add_ihc4_kernel(
    float*         __restrict__ streams_M4D,
    const float*   __restrict__ main_sig_M3072,
    const float*   __restrict__ stats_M8,
    const float*   __restrict__ hc_scales_4x3072,
    const uint8_t* __restrict__ mask_M_opt,
    int32_t M,
    float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    if (mask_M_opt && mask_M_opt[m] == 0) return;

    const float* stm = stats_M8 + static_cast<size_t>(m) * 8;
    float g[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float k_inv = rsqrtf(stm[s] * (1.0f / 3072.0f) + rms_eps);
        float raw   = (stm[4 + s] * k_inv) * 0.018042195912175808f; // 1 / sqrt(3072)
        float sq    = (raw == 0.0f) ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(raw), 1e-6f)), raw);
        g[s]        = 1.0f / (1.0f + expf(-sq));
    }

    const float* ms_row = main_sig_M3072 + static_cast<size_t>(m) * 3072;
    float* st_base = streams_M4D + static_cast<size_t>(m) * (4 * 3072);
    for (int d = threadIdx.x; d < 3072; d += 256) {
        const float ms = ms_row[d];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float sc = __ldg(&hc_scales_4x3072[s * 3072 + d]);
            st_base[s * 3072 + d] = fmaf(g[s] + sc, ms, st_base[s * 3072 + d]);
        }
    }
}

} // namespace

void launch_sm75_engram_value_and_key_stats(
    float* vk_out_M6144, const float* vk_bias_6144, const float* pre_gamma_3072,
    const float* streams_M4D, const float* norm_key_w_4x768, const float* norm_query_w_4x3072,
    float* main_sig_M3072, float* stats_M8,
    int32_t M, int32_t rank, float rms_eps, cudaStream_t stream, int32_t key_d_loc) {
    if (M <= 0) return;
    sm75_engram_value_and_key_stats_kernel<<<M, 256, 0, stream>>>(
        vk_out_M6144, vk_bias_6144, pre_gamma_3072, streams_M4D,
        norm_key_w_4x768, norm_query_w_4x3072, main_sig_M3072, stats_M8,
        M, rank, key_d_loc, rms_eps);
}

void launch_sm75_engram_gate_add_ihc4(
    float* streams_M4D, const float* main_sig_M3072, const float* stats_M8,
    const float* hc_scales_4x3072, const uint8_t* mask_M_opt,
    int32_t M, float rms_eps, cudaStream_t stream) {
    if (M <= 0) return;
    sm75_engram_gate_add_ihc4_kernel<<<M, 256, 0, stream>>>(
        streams_M4D, main_sig_M3072, stats_M8, hc_scales_4x3072, mask_M_opt, M, rms_eps);
}

} // namespace cuda_ops
} // namespace huateng
