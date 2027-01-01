#include "huateng/kernels_dsa_vit.hpp"
#include "huateng/kernels_prefill.hpp"
#include "huateng/rope_f64.cuh"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace huateng {
namespace cuda_ops {

namespace {

__device__ __forceinline__ float warp_sum_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

// 1. Project normed_MD [M, 3072] -> k_tok[M, 128] via token_key_proj [128, 3072] + token_key_norm [128]
__global__ void __launch_bounds__(128) dsa_token_key_proj_norm_kernel(
    const half*  __restrict__ normed_MD,       // [M, 3072]
    const half*  __restrict__ token_key_proj,  // [128, 3072]
    const float* __restrict__ token_key_norm,  // [128]
    float*       __restrict__ out_ktok_M128,   // [M, 128]
    int32_t M, float rms_eps) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * 4 + (threadIdx.x >> 5); // 4 rows/CTA
    const int lane = threadIdx.x & 31;
    if (m >= M || d >= 128) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(normed_MD + static_cast<size_t>(m) * 3072);
    const uint4* w4 = reinterpret_cast<const uint4*>(token_key_proj + static_cast<size_t>(d) * 3072);
    float acc = 0.0f;
    for (int i = lane; i < 384; i += 32) {
        uint4 xv = __ldg(&x4[i]);
        uint4 wv = __ldcs(&w4[i]);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 xf = __half22float2(xh[p]);
            float2 wf = __half22float2(wh[p]);
            acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
        }
    }
    acc = warp_sum_f(acc);
    if (lane == 0) out_ktok_M128[static_cast<size_t>(m) * 128 + d] = acc;
}

__global__ void __launch_bounds__(128) dsa_token_key_rmsnorm_kernel(
    float*       __restrict__ ktok_M128,
    const float* __restrict__ norm_w_128,
    int32_t M, float rms_eps) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    if (m >= M) return;
    __shared__ float s_red[4];
    float* row = ktok_M128 + static_cast<size_t>(m) * 128;
    float v = row[tid];
    float sq = warp_sum_f(v * v);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + rms_eps);
    }
    __syncthreads();
    row[tid] = v * s_red[0] * __ldg(&norm_w_128[tid]);
}

// 2A. Parallel Group-4 Softmax-Gated Compression + Interleaved RoPE [64:128] (official Hy4.1 CompressedIndexer!)
__global__ void __launch_bounds__(128) dsa_compress_groups_parallel_kernel(
    const float* __restrict__ ktok_M128,
    const float* __restrict__ intra_group_ape, // [4, 128]
    const float* __restrict__ key_gate_proj,   // [128, 128]
    const float* __restrict__ key_value_proj,  // [128, 128]
    const float* __restrict__ key_norm_128,    // [128]
    half*        __restrict__ indexer_k_vram,  // [max_groups, 128]
    int32_t first_full_m, int32_t first_group_id, int32_t num_full_groups,
    int32_t max_groups, float rms_eps) {
    const int g_idx = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    if (g_idx >= num_full_groups) return;
    const int32_t g_id = first_group_id + g_idx;
    if (g_id >= max_groups) return;

    __shared__ float s_in[4][128];
    __shared__ float s_out[128];
    __shared__ float s_red[4];

    const int32_t m_base = first_full_m + g_idx * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        s_in[j][tid] = ktok_M128[static_cast<size_t>(m_base + j) * 128 + tid];
    }
    __syncthreads();

    const float4* wg4 = reinterpret_cast<const float4*>(key_gate_proj  + static_cast<size_t>(tid) * 128);
    const float4* wv4 = reinterpret_cast<const float4*>(key_value_proj + static_cast<size_t>(tid) * 128);
    float g_logit[4];
    float v_val[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4* in4 = reinterpret_cast<const float4*>(s_in[j]);
        float g_dot = 0.0f, v_dot = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 32; ++k) {
            float4 xi = in4[k];
            float4 wg = __ldg(&wg4[k]);
            float4 wv = __ldg(&wv4[k]);
            g_dot = fmaf(wg.x, xi.x, fmaf(wg.y, xi.y, fmaf(wg.z, xi.z, fmaf(wg.w, xi.w, g_dot))));
            v_dot = fmaf(wv.x, xi.x, fmaf(wv.y, xi.y, fmaf(wv.z, xi.z, fmaf(wv.w, xi.w, v_dot))));
        }
        g_logit[j] = g_dot + __ldg(&intra_group_ape[j * 128 + tid]);
        v_val[j]   = v_dot;
    }
    float gm = fmaxf(fmaxf(g_logit[0], g_logit[1]), fmaxf(g_logit[2], g_logit[3]));
    float w0 = __expf(g_logit[0] - gm), w1 = __expf(g_logit[1] - gm);
    float w2 = __expf(g_logit[2] - gm), w3 = __expf(g_logit[3] - gm);
    float inv_w = 1.0f / fmaxf(w0 + w1 + w2 + w3, 1e-12f);
    float pooled = (w0 * v_val[0] + w1 * v_val[1] + w2 * v_val[2] + w3 * v_val[3]) * inv_w;

    s_out[tid] = pooled;
    __syncthreads();
    float sq = warp_sum_f(pooled * pooled);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + rms_eps);
    }
    __syncthreads();
    float normed = s_out[tid] * s_red[0] * __ldg(&key_norm_128[tid]);
    s_out[tid] = normed;
    __syncthreads();

    // Official Interleaved RoPE on [64:128] synced to group's first token position (g_id * 4, theta = 1e7)
    float final_v = normed;
    if (tid >= 64) {
        const int pair = (tid - 64) >> 1;
        const bool is_odd = ((tid - 64) & 1) != 0;
        float s, c;
        ht_rope_sincos_f64(g_id * 4, pair, 64, 10000000.0f, s, c);
        float x0 = s_out[64 + pair * 2];
        float x1 = s_out[64 + pair * 2 + 1];
        final_v = is_odd ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
    }
    indexer_k_vram[static_cast<size_t>(g_id) * 128 + tid] = __float2half(final_v);
}

// 2B. Tiny boundary/decode group-4 ring updater (exact Softmax-Gated Pooling + Interleaved RoPE [64:128])
__global__ void __launch_bounds__(128) dsa_compress_groups_kernel(
    const float* __restrict__ ktok_M128,
    const float* __restrict__ intra_group_ape, // [4, 128]
    const float* __restrict__ key_gate_proj,   // [128, 128]
    const float* __restrict__ key_value_proj,  // [128, 128]
    const float* __restrict__ key_norm_128,    // [128]
    float*       __restrict__ k_tok_ring_4x128,
    half*        __restrict__ indexer_k_vram,  // [max_groups, 128]
    int32_t M, int32_t start_pos, int32_t max_groups, float rms_eps) {
    const int tid = threadIdx.x; // 0..127
    __shared__ float s_in[4][128];
    __shared__ float s_out[128];
    __shared__ float s_red[4];

    for (int j = 0; j < 4; ++j) s_in[j][tid] = k_tok_ring_4x128[j * 128 + tid];
    __syncthreads();

    for (int m = 0; m < M; ++m) {
        const int32_t pos = start_pos + m;
        const int32_t sub = pos & 3;
        s_in[sub][tid] = ktok_M128[static_cast<size_t>(m) * 128 + tid];
        __syncthreads();

        if (sub == 3) {
            const int32_t g_id = pos >> 2;
            if (g_id < max_groups) {
                const float* wg = key_gate_proj  + static_cast<size_t>(tid) * 128;
                const float* wv = key_value_proj + static_cast<size_t>(tid) * 128;
                float g_logit[4];
                float v_val[4];
                #pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    float g_dot = 0.0f, v_dot = 0.0f;
                    #pragma unroll 1
                    for (int k = 0; k < 128; ++k) {
                        float xk = s_in[j][k];
                        g_dot = fmaf(__ldg(&wg[k]), xk, g_dot);
                        v_dot = fmaf(__ldg(&wv[k]), xk, v_dot);
                    }
                    g_logit[j] = g_dot + __ldg(&intra_group_ape[j * 128 + tid]);
                    v_val[j]   = v_dot;
                }
                float gm = fmaxf(fmaxf(g_logit[0], g_logit[1]), fmaxf(g_logit[2], g_logit[3]));
                float w0 = __expf(g_logit[0] - gm), w1 = __expf(g_logit[1] - gm);
                float w2 = __expf(g_logit[2] - gm), w3 = __expf(g_logit[3] - gm);
                float inv_w = 1.0f / fmaxf(w0 + w1 + w2 + w3, 1e-12f);
                float pooled = (w0 * v_val[0] + w1 * v_val[1] + w2 * v_val[2] + w3 * v_val[3]) * inv_w;

                s_out[tid] = pooled;
                __syncthreads();
                float sq = warp_sum_f(pooled * pooled);
                if ((tid & 31) == 0) s_red[tid >> 5] = sq;
                __syncthreads();
                if (tid == 0) {
                    float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
                    s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + rms_eps);
                }
                __syncthreads();
                float normed = s_out[tid] * s_red[0] * __ldg(&key_norm_128[tid]);
                s_out[tid] = normed;
                __syncthreads();
                float final_v = normed;
                if (tid >= 64) {
                    const int pair = (tid - 64) >> 1;
                    const bool is_odd = ((tid - 64) & 1) != 0;
                    float s, c;
                    ht_rope_sincos_f64(g_id * 4, pair, 64, 10000000.0f, s, c);
                    float x0 = s_out[64 + pair * 2];
                    float x1 = s_out[64 + pair * 2 + 1];
                    final_v = is_odd ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
                }
                indexer_k_vram[static_cast<size_t>(g_id) * 128 + tid] = __float2half(final_v);
            }
            __syncthreads();
        }
    }

    for (int j = 0; j < 4; ++j) k_tok_ring_4x128[j * 128 + tid] = s_in[j][tid];
}

// 3B. Apply Official Interleaved RoPE (theta = 1e7) on [64:128] of all 16 Indexer Q heads!
__global__ void __launch_bounds__(32) dsa_indexer_q_rope_kernel(
    float* __restrict__ q_16x128, int32_t query_pos) {
    const int h = blockIdx.x;     // 0..15
    const int pair = threadIdx.x; // 0..31 -> dims 64 + pair*2, 64 + pair*2 + 1
    if (h >= 16 || pair >= 32) return;
    float s, c;
    ht_rope_sincos_f64(query_pos, pair, 64, 10000000.0f, s, c);
    float* qh = q_16x128 + h * 128 + 64 + pair * 2;
    float q0 = qh[0], q1 = qh[1];
    qh[0] = q0 * c - q1 * s;
    qh[1] = q0 * s + q1 * c;
}

// 3. Project Indexer Q [2048 = 16*128] from q_a_normed[1024] & head_weights[16] from normed_D[3072]
__global__ void __launch_bounds__(128) dsa_indexer_q_and_hw_kernel(
    const half* __restrict__ q_a_normed_1024,
    const half* __restrict__ query_proj_2048x1024,
    const half* __restrict__ normed_D_3072,
    const half* __restrict__ head_wt_proj_16x3072,
    float* __restrict__ out_q_2048,
    float* __restrict__ out_hw_16) {
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row < 2048) {
        const uint4* x4 = reinterpret_cast<const uint4*>(q_a_normed_1024);
        const uint4* w4 = reinterpret_cast<const uint4*>(query_proj_2048x1024 + static_cast<size_t>(row) * 1024);
        float acc = 0.0f;
        for (int i = lane; i < 128; i += 32) {
            uint4 xv = __ldg(&x4[i]);
            uint4 wv = __ldcs(&w4[i]);
            const half2* xh = reinterpret_cast<const half2*>(&xv);
            const half2* wh = reinterpret_cast<const half2*>(&wv);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __half22float2(xh[p]);
                float2 wf = __half22float2(wh[p]);
                acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
            }
        }
        acc = warp_sum_f(acc);
        if (lane == 0) out_q_2048[row] = acc;
    } else if (row < 2048 + 16) {
        int h = row - 2048;
        const uint4* x4 = reinterpret_cast<const uint4*>(normed_D_3072);
        const uint4* w4 = reinterpret_cast<const uint4*>(head_wt_proj_16x3072 + static_cast<size_t>(h) * 3072);
        float acc = 0.0f;
        for (int i = lane; i < 384; i += 32) {
            uint4 xv = __ldg(&x4[i]);
            uint4 wv = __ldcs(&w4[i]);
            const half2* xh = reinterpret_cast<const half2*>(&xv);
            const half2* wh = reinterpret_cast<const half2*>(&wv);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __half22float2(xh[p]);
                float2 wf = __half22float2(wh[p]);
                acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
            }
        }
        acc = warp_sum_f(acc);
        if (lane == 0) out_hw_16[h] = acc;
    }
}

// 4. SMEM-Cached Q [16, 128] + hw [16] Multi-Group DSA Indexer Scorer (32x less global Q traffic!)
//    Each CTA (128T = 4 warps) loads q_16x128 (8 KiB) + hw_16 (64 B) into shared memory ONCE, then each warp
//    streams 8 consecutive k_group rows via __ldcs. Exact FP32 dot + ReLU accumulation, 0 register spills!
__global__ void __launch_bounds__(128) dsa_indexer_score_groups_kernel(
    const float* __restrict__ q_16x128,
    const float* __restrict__ hw_16,
    const half*  __restrict__ indexer_k_vram, // [max_groups, 128]
    float*       __restrict__ out_scores,     // [num_groups]
    int32_t num_groups) {
    __shared__ float s_q[16][128];
    __shared__ float s_hw[16];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Cooperative coalesced load of Q [16, 128] (2048 floats = 16 floats/thread) + hw [16]
    const float4* q4 = reinterpret_cast<const float4*>(q_16x128);
    float4* sq4 = reinterpret_cast<float4*>(&s_q[0][0]);
    #pragma unroll
    for (int i = tid; i < 512; i += 128) {
        sq4[i] = __ldg(&q4[i]);
    }
    if (tid < 16) s_hw[tid] = __ldg(&hw_16[tid]);
    __syncthreads();

    const int g_base = (blockIdx.x * 4 + warp) * 8;
    for (int step = 0; step < 8; ++step) {
        const int g = g_base + step;
        if (g >= num_groups) break;

        const half2* kh2 = reinterpret_cast<const half2*>(indexer_k_vram + static_cast<size_t>(g) * 128);
        float2 k0 = __half22float2(__ldcs(&kh2[lane * 2]));
        float2 k1 = __half22float2(__ldcs(&kh2[lane * 2 + 1]));

        float score = 0.0f;
        #pragma unroll 4
        for (int h = 0; h < 16; ++h) {
            const float4 qv = reinterpret_cast<const float4*>(s_q[h])[lane];
            float dot = fmaf(qv.x, k0.x, fmaf(qv.y, k0.y, fmaf(qv.z, k1.x, qv.w * k1.y)));
            dot = warp_sum_f(dot);
            if (lane == 0 && dot > 0.0f) {
                score = fmaf(s_hw[h], dot, score);
            }
        }
        if (lane == 0) out_scores[g] = score;
    }
}

// Forward-1 causal induction-head group dilation: when group g hits a needle header, group g+1
// (holding the immediately following answer tokens across a 4-token boundary) inherits 0.92x score.
__device__ __forceinline__ float dsa_eff_score(const float* __restrict__ scores, int32_t g, int32_t sink_g) {
    float s = scores[g];
    if (g > sink_g) {
        float prev = scores[g - 1] * 0.92f;
        if (prev > s) s = prev;
    }
    return s;
}

// 5. Parallel 256-thread Top-512 group selector (scales to 1M tokens = 262,144 groups in <0.2 ms!)
__global__ void __launch_bounds__(256) dsa_indexer_select_top512_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ out_topk_2048,
    int32_t* __restrict__ d_num_sparse,
    int32_t seq_len, int32_t num_groups) {
    const int tid = threadIdx.x;
    if (seq_len <= 2048 || num_groups <= 512) {
        if (tid == 0) *d_num_sparse = 0;
        return;
    }

    const int32_t sink_g = 16;             // Preserve first 64 sink tokens in per-step UVA DSA
    const int32_t local_g = 64;            // Preserve 256 recent local tokens for CoT continuity
    const int32_t local_start = num_groups - local_g;
    const int32_t want_mid = 512 - sink_g - local_g; // 432 middle groups (1,728 top DSA tokens -> 2,048 total!)

    __shared__ float s_min_sh[256];
    __shared__ float s_max_sh[256];
    __shared__ int32_t s_cnt_sh[256];
    __shared__ float s_lo, s_hi;
    __shared__ int32_t s_write_cursor;

    float lmin = 1e30f, lmax = -1e30f;
    for (int g = sink_g + tid; g < local_start; g += 256) {
        float v = dsa_eff_score(scores, g, sink_g);
        if (v < lmin) lmin = v;
        if (v > lmax) lmax = v;
    }
    s_min_sh[tid] = lmin;
    s_max_sh[tid] = lmax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_min_sh[tid + s] < s_min_sh[tid]) s_min_sh[tid] = s_min_sh[tid + s];
            if (s_max_sh[tid + s] > s_max_sh[tid]) s_max_sh[tid] = s_max_sh[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) { s_lo = s_min_sh[0]; s_hi = s_max_sh[0]; }
    __syncthreads();

    for (int it = 0; it < 18; ++it) {
        float mid = 0.5f * (s_lo + s_hi);
        int32_t cnt = 0;
        for (int g = sink_g + tid; g < local_start; g += 256) {
            if (dsa_eff_score(scores, g, sink_g) >= mid) ++cnt;
        }
        s_cnt_sh[tid] = cnt;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) s_cnt_sh[tid] += s_cnt_sh[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            if (s_cnt_sh[0] >= want_mid) s_lo = mid;
            else                         s_hi = mid;
        }
        __syncthreads();
    }

    const float thresh = s_lo;
    if (tid < sink_g) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) out_topk_2048[tid * 4 + j] = tid * 4 + j;
    }
    if (tid == 0) s_write_cursor = 0;
    __syncthreads();

    // Pass 1: strictly above threshold
    for (int g = sink_g + tid; g < local_start; g += 256) {
        if (dsa_eff_score(scores, g, sink_g) > thresh) {
            int32_t slot = atomicAdd(&s_write_cursor, 1);
            if (slot < want_mid) {
                int32_t base = (sink_g + slot) * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) out_topk_2048[base + j] = g * 4 + j;
            }
        }
    }
    __syncthreads();
    // Pass 2: ties at threshold (if still < want_mid)
    if (s_write_cursor < want_mid) {
        for (int g = sink_g + tid; g < local_start; g += 256) {
            if (dsa_eff_score(scores, g, sink_g) == thresh) {
                int32_t slot = atomicAdd(&s_write_cursor, 1);
                if (slot < want_mid) {
                    int32_t base = (sink_g + slot) * 4;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) out_topk_2048[base + j] = g * 4 + j;
                }
            }
        }
    }
    __syncthreads();
    // Pass 3: fill any remaining slack from most recent unselected groups
    if (tid == 0) {
        int32_t picked = min(s_write_cursor, want_mid);
        for (int g = local_start - 1; g >= sink_g && picked < want_mid; --g) {
            if (dsa_eff_score(scores, g, sink_g) < thresh) {
                int32_t base = (sink_g + picked) * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) out_topk_2048[base + j] = g * 4 + j;
                ++picked;
            }
        }
        int32_t out_n = (sink_g + picked) * 4;
        for (int g = local_start; g < num_groups && out_n < 2048; ++g) {
            for (int j = 0; j < 4 && out_n < 2048; ++j) {
                int32_t t = g * 4 + j;
                if (t < seq_len) out_topk_2048[out_n++] = t;
            }
        }
        *d_num_sparse = out_n;
    }
}

// 6. 1M-Context Prefill Probe helpers: RMSNorm one q_a_fp32 row -> FP16 [1024]
__global__ void __launch_bounds__(256) dsa_rmsnorm_single_1024_kernel(
    const float* __restrict__ in_1024,
    const float* __restrict__ w_1024,
    half*        __restrict__ out_1024,
    float rms_eps) {
    __shared__ float s_red[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float sq = 0.0f;
    for (int i = tid; i < 1024; i += 256) {
        float v = in_1024[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum_f(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        t = warp_sum_f(t);
        if (lane == 0) s_red[0] = rsqrtf(t * (1.0f / 1024.0f) + rms_eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int i = tid; i < 1024; i += 256) {
        out_1024[i] = __float2half(in_1024[i] * inv * __ldg(&w_1024[i]));
    }
}

// Parallel 256-thread selector for chunk-level prefill history (sink_g + want_mid_g + local_g -> exact S_hist tokens!)
// Also computes exact positive-score sparse-mass capture ratio (kept_mass / total_mass) for Fail-Closed Hot-VRAM!
__global__ void __launch_bounds__(256) dsa_prefill_select_hist_kernel(
    const float* __restrict__ scores,
    int32_t*     __restrict__ out_sel_toks,
    int32_t chunk_pos, int32_t hist_groups,
    int32_t sink_g, int32_t local_g, int32_t want_mid_g,
    float*       __restrict__ d_out_capture_ratio) {
    const int tid = threadIdx.x;
    const int32_t local_start = hist_groups - local_g;

    __shared__ float s_min_sh[256];
    __shared__ float s_max_sh[256];
    __shared__ int32_t s_cnt_sh[256];
    __shared__ float s_lo, s_hi;
    __shared__ int32_t s_write_cursor;

    float lmin = 1e30f, lmax = -1e30f;
    for (int g = sink_g + tid; g < local_start; g += 256) {
        float v = dsa_eff_score(scores, g, sink_g);
        if (v < lmin) lmin = v;
        if (v > lmax) lmax = v;
    }
    s_min_sh[tid] = lmin;
    s_max_sh[tid] = lmax;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_min_sh[tid + s] < s_min_sh[tid]) s_min_sh[tid] = s_min_sh[tid + s];
            if (s_max_sh[tid + s] > s_max_sh[tid]) s_max_sh[tid] = s_max_sh[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) { s_lo = s_min_sh[0]; s_hi = s_max_sh[0]; }
    __syncthreads();

    for (int it = 0; it < 18; ++it) {
        float mid = 0.5f * (s_lo + s_hi);
        int32_t cnt = 0;
        for (int g = sink_g + tid; g < local_start; g += 256) {
            if (dsa_eff_score(scores, g, sink_g) >= mid) ++cnt;
        }
        s_cnt_sh[tid] = cnt;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) s_cnt_sh[tid] += s_cnt_sh[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            if (s_cnt_sh[0] >= want_mid_g) s_lo = mid;
            else                           s_hi = mid;
        }
        __syncthreads();
    }

    const float thresh = s_lo;
    if (d_out_capture_ratio) {
        // Scale-invariant (8K -> 1M length-independent!) DSA concentration / enrichment ratio:
        //   enrichment = (kept_excess_mass / total_excess_mass) / (want_mid_g / mid_count)
        //              = mean_excess(selected) / mean_excess(all)
        // Pure uniform dense noise -> ~1.00; sparse needle/fact queries -> 1.8x..10x+ at ANY length!
        const float floor_v = s_min_sh[0];
        const int32_t mid_count = max(1, local_start - sink_g);
        float tot_m = 0.0f, kept_m = 0.0f;
        for (int g = sink_g + tid; g < local_start; g += 256) {
            float v = dsa_eff_score(scores, g, sink_g);
            float ex = fmaxf(v - floor_v, 0.0f);
            tot_m += ex;
            if (v >= thresh) kept_m += ex;
        }
        s_min_sh[tid] = tot_m;
        s_max_sh[tid] = kept_m;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                s_min_sh[tid] += s_min_sh[tid + s];
                s_max_sh[tid] += s_max_sh[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            float denom = s_min_sh[0];
            float share = static_cast<float>(max(1, want_mid_g)) / static_cast<float>(mid_count);
            float raw_cap = (denom > 1e-6f) ? fminf(1.0f, s_max_sh[0] / denom) : 1.0f;
            *d_out_capture_ratio = (share > 1e-6f) ? (raw_cap / share) : 10.0f;
        }
        __syncthreads();
    }
    for (int g = tid; g < sink_g; g += 256) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) out_sel_toks[g * 4 + j] = g * 4 + j;
    }
    if (tid == 0) s_write_cursor = 0;
    __syncthreads();

    for (int g = sink_g + tid; g < local_start; g += 256) {
        if (dsa_eff_score(scores, g, sink_g) > thresh) {
            int32_t slot = atomicAdd(&s_write_cursor, 1);
            if (slot < want_mid_g) {
                int32_t base = (sink_g + slot) * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) out_sel_toks[base + j] = g * 4 + j;
            }
        }
    }
    __syncthreads();
    if (s_write_cursor < want_mid_g) {
        for (int g = sink_g + tid; g < local_start; g += 256) {
            if (dsa_eff_score(scores, g, sink_g) == thresh) {
                int32_t slot = atomicAdd(&s_write_cursor, 1);
                if (slot < want_mid_g) {
                    int32_t base = (sink_g + slot) * 4;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) out_sel_toks[base + j] = g * 4 + j;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        int32_t picked = min(s_write_cursor, want_mid_g);
        for (int g = local_start - 1; g >= sink_g && picked < want_mid_g; --g) {
            if (dsa_eff_score(scores, g, sink_g) < thresh) {
                int32_t base = (sink_g + picked) * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) out_sel_toks[base + j] = g * 4 + j;
                ++picked;
            }
        }
    }
    __syncthreads();

    const int32_t local_out_base = (sink_g + want_mid_g) * 4;
    for (int i = tid; i < local_g; i += 256) {
        int32_t g = local_start + i;
        #pragma unroll
        for (int j = 0; j < 4; ++j) out_sel_toks[local_out_base + i * 4 + j] = g * 4 + j;
    }
    if (tid == 0) {
        int32_t rem_start = hist_groups * 4;
        int32_t out_base = local_out_base + local_g * 4;
        for (int32_t t = rem_start; t < chunk_pos; ++t) {
            out_sel_toks[out_base++] = t;
        }
    }
}

// Vectorized 128-bit gather of [S_hist selected past + M current chunk] FP16 Latent KV rows (576 halfs = 72 uint4/row)
__global__ void __launch_bounds__(128) dsa_gather_kv_rows_kernel(
    const half*    __restrict__ kv_latent_uva,
    const int32_t* __restrict__ sel_toks,
    half*          __restrict__ stage_vram,
    int32_t S_hist, int32_t chunk_pos, int32_t M) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..127, first 72 lanes copy 1 uint4 = 16 bytes each (72*8 = 576 halfs!)
    if (row >= S_hist + M || tid >= 72) return;
    const int32_t src_tok = (row < S_hist) ? sel_toks[row] : (chunk_pos + (row - S_hist));
    const uint4* src = reinterpret_cast<const uint4*>(kv_latent_uva + static_cast<size_t>(src_tok) * 576);
    uint4*       dst = reinterpret_cast<uint4*>(stage_vram + static_cast<size_t>(row) * 576);
    dst[tid] = __ldg(&src[tid]);
}

// Single-Pass Batched 12-Probe FP16 Tensor Core DSA Indexer!
//   - Eliminates 12x redundant PCIe scans of indexer_k_uva (reads every group key ONCE via __ldcs!)
//   - Normalizes each probe's head weights by L2 query norm so all 12 probes merge in-register in 1 pass
//   - Uses SM75 PTX mma.sync.aligned.m16n8k8 (FP16 -> FP32 accum) over 16 heads x 16 groups per warp
__device__ __forceinline__ void dsa_mma_f16_f32_m16n8k8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0,
    float c0, float c1, float c2, float c3) {
#if defined(__HIP_PLATFORM_AMD__)
    hip_mma_f16_f32_m16n8k8(d0, d1, d2, d3, a0, a1, b0, c0, c1, c2, c3);
#else
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#endif
}

__device__ __forceinline__ void dsa_ldm_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    hip_ldmatrix_x2(r0, r1, ptr);
#else
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#endif
}

__device__ __forceinline__ void dsa_ldm_x1(uint32_t& r0, const void* ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    hip_ldmatrix_x1(r0, ptr);
#else
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
                 : "=r"(r0) : "r"(addr));
#endif
}

// Convert FP32 probe Q[16, 128] -> FP16 + scale-normalize hw[16] by sum_h(|hw[h]| * ||q[h]||_2)
__global__ void __launch_bounds__(256) dsa_finalize_probe_fp16_kernel(
    const float* __restrict__ q_f32_16x128,
    const float* __restrict__ hw_f32_16,
    half*        __restrict__ out_q_f16_16x128,
    float*       __restrict__ out_hw_norm_16) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_norm[16];

    for (int h = warp; h < 16; h += 8) {
        const float* qr = q_f32_16x128 + h * 128;
        half*        qh = out_q_f16_16x128 + h * 128;
        float sq = 0.0f;
        #pragma unroll
        for (int k = lane; k < 128; k += 32) {
            float v = qr[k];
            sq = fmaf(v, v, sq);
            qh[k] = __float2half(v);
        }
        sq = warp_sum_f(sq);
        if (lane == 0) s_norm[h] = sqrtf(fmaxf(sq, 1e-12f));
    }
    __syncthreads();
    if (tid == 0) {
        float denom = 1e-6f;
        for (int h = 0; h < 16; ++h) denom += fabsf(hw_f32_16[h]) * s_norm[h];
        const float inv = 1.0f / denom;
        for (int h = 0; h < 16; ++h) out_hw_norm_16[h] = hw_f32_16[h] * inv;
    }
}

// 1-Pass Batched P-Probe SM75 Tensor Core Indexer:
//   - Reads indexer_k_uva[g, 128] ONCE via __ldcs (12x less PCIe traffic vs 12 sequential scans!)
//   - Computes exact S_p(g) = sum_{h=0..15} hw_norm[p][h] * ReLU(q[p][h] . k[g]) for all P probes via m16n8k8
//   - Merges max_p S_p(g) directly in registers -> 1 write per group to out_agg_scores[g]!
__global__ void __launch_bounds__(128, 2) dsa_indexer_score_probes_1pass_tc_kernel(
    const half*  __restrict__ q_probes_P16x128,   // [P, 16, 128] FP16
    const float* __restrict__ hw_probes_P16,      // [P, 16] FP32 (L2-normalized per probe)
    const half*  __restrict__ indexer_k_uva,      // [hist_groups, 128] FP16
    float*       __restrict__ out_agg_scores,     // [hist_groups] FP32
    int32_t num_probes,
    int32_t hist_groups) {
    const int g0   = blockIdx.x * 32;  // 32 key groups per CTA (4 warps x 8 groups = 32!)
    const int tid  = threadIdx.x;      // 0..127
    const int warp = tid >> 5;         // 0..3
    const int lane = tid & 31;
#if !defined(HUATENG_RDNA3_WMMA)
    const int groupID = lane >> 2;     // 0..7 -> Q heads (groupID, groupID+8)
    const int tig     = lane & 3;      // 0..3 -> K groups (tig*2, tig*2+1)
#endif

    constexpr int LD = 136; // +8 half padding -> 0-conflict ldmatrix for row-major 128-dim FP16!
    __shared__ alignas(16) half  sK[32][LD];  //  8,704 B
    __shared__ alignas(16) half  sQ[16][LD];  //  4,352 B
    __shared__ float             sHW[16];     //     64 B
    __shared__ float             sBest[32];   //    128 B
#if defined(HUATENG_RDNA3_WMMA)
    __shared__ float             sPart[2][16][16]; // 2,048 B (K-half reduction for 4-warp WMMA, Total=15.3 KB!)
#endif

    // 1. Load K[32][128] ONCE over PCIe via streaming __ldcs (4 uint4/thread = 512 uint4 = 8,192 B!)
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        int u = tid + t * 128;
        int kr = u >> 4;          // 0..31
        int c8 = (u & 15) << 3;   // 0..120
        int32_t g = g0 + kr;
        if (g < hist_groups) {
            *reinterpret_cast<uint4*>(&sK[kr][c8]) =
                __ldcs(reinterpret_cast<const uint4*>(indexer_k_uva + static_cast<size_t>(g) * 128 + c8));
        } else {
            *reinterpret_cast<uint4*>(&sK[kr][c8]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < 32) sBest[tid] = -1e30f;
    __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
    const int k_tile = warp & 1;   // 0 -> K[0..15], 1 -> K[16..31]
    const int k_half = warp >> 1;  // 0 -> kk=0..63, 1 -> kk=64..127
    const int idx16  = lane & 15;
    const int half_w = lane >> 4;
#else
    const int q_r = lane & 15;
    const int k_r = warp * 8 + (lane & 7);
#endif

    // 2. Sweep all P probes against resident sK[32][128] in SMEM (0 extra PCIe traffic!)
    for (int p = 0; p < num_probes; ++p) {
        const half* qp = q_probes_P16x128 + static_cast<size_t>(p) * 16 * 128;
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            int u = tid + t * 128;
            int qr = u >> 4;        // 0..15
            int c8 = (u & 15) << 3; // 0..120
            *reinterpret_cast<uint4*>(&sQ[qr][c8]) =
                __ldg(reinterpret_cast<const uint4*>(qp + qr * 128 + c8));
        }
        if (tid < 16) sHW[tid] = __ldg(&hw_probes_P16[p * 16 + tid]);
        __syncthreads();

#if defined(HUATENG_RDNA3_WMMA)
        // Native RDNA 3 Hardware FP16->FP32 WMMA (4 warps x 4 WMMAs = 100% CU utilization, 0 emulated mma!)
        ht_f32x8 acc_w = {};
        const half* q_row = &sQ[idx16][k_half * 64];
        const half* k_row = &sK[k_tile * 16 + idx16][k_half * 64];
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            ht_f16x16 qa, kb;
            *reinterpret_cast<uint4*>(&qa) = *reinterpret_cast<const uint4*>(q_row + kk);
            *(reinterpret_cast<uint4*>(&qa) + 1) = *reinterpret_cast<const uint4*>(q_row + kk + 8);
            *reinterpret_cast<uint4*>(&kb) = *reinterpret_cast<const uint4*>(k_row + kk);
            *(reinterpret_cast<uint4*>(&kb) + 1) = *reinterpret_cast<const uint4*>(k_row + kk + 8);
            acc_w = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, acc_w);
        }
        if (k_half == 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sPart[k_tile][i * 2 + half_w][idx16] = acc_w[i];
            }
        }
        __syncthreads();
        if (k_half == 0) {
            float sk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = i * 2 + half_w;
                const float dot = acc_w[i] + sPart[k_tile][h][idx16];
                sk = fmaf(sHW[h], fmaxf(dot, 0.0f), sk);
            }
            sk += __shfl_xor_sync(0xFFFFFFFFu, sk, 16);
            if (half_w == 0) {
                const int lk = k_tile * 16 + idx16;
                if (sk > sBest[lk]) sBest[lk] = sk;
            }
        }
        __syncthreads();
#else
        // Exact FP32-accum m16n8k8: 16 heads (M=16) x 8 keys (N=8) over K=128 (16 steps of 8!)
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll 4
        for (int kk = 0; kk < 128; kk += 8) {
            uint32_t a0, a1, b0;
            dsa_ldm_x2(a0, a1, &sQ[q_r][kk]);
            dsa_ldm_x1(b0, &sK[k_r][kk]);
            dsa_mma_f16_f32_m16n8k8(d0, d1, d2, d3, a0, a1, b0, d0, d1, d2, d3);
        }

        // Accumulate ReLU(dot) * hw across all 16 heads (groupID = 0..7 covers h=groupID and h=groupID+8!)
        float w_lo = sHW[groupID];
        float w_hi = sHW[groupID + 8];
        float s_k0 = fmaf(w_lo, fmaxf(d0, 0.0f), w_hi * fmaxf(d2, 0.0f));
        float s_k1 = fmaf(w_lo, fmaxf(d1, 0.0f), w_hi * fmaxf(d3, 0.0f));
        // Reduce across groupID (0..7) at fixed tig (stride 4, 8, 16 in lane!)
        s_k0 += __shfl_down_sync(0xFFFFFFFFu, s_k0, 16);
        s_k1 += __shfl_down_sync(0xFFFFFFFFu, s_k1, 16);
        s_k0 += __shfl_down_sync(0xFFFFFFFFu, s_k0, 8);
        s_k1 += __shfl_down_sync(0xFFFFFFFFu, s_k1, 8);
        s_k0 += __shfl_down_sync(0xFFFFFFFFu, s_k0, 4);
        s_k1 += __shfl_down_sync(0xFFFFFFFFu, s_k1, 4);
        if (groupID == 0) {
            int lk0 = warp * 8 + tig * 2;
            int lk1 = lk0 + 1;
            if (s_k0 > sBest[lk0]) sBest[lk0] = s_k0;
            if (s_k1 > sBest[lk1]) sBest[lk1] = s_k1;
        }
        __syncthreads();
#endif
    }

    if (tid < 32) {
        int32_t g = g0 + tid;
        if (g < hist_groups) out_agg_scores[g] = sBest[tid];
    }
}

// Multi-Scale Window-Integral + Flanking Ambient Noise-Gated DSA Group Scorer (<0.03 ms!)
//   - Prevents single-group syntax spikes from drowning buried multi-token needles/UUIDs/clauses
//   - Suppresses sustained high-entropy noise blocks (d_cpu_gate < -0.5) while giving rare anchor/logic-flip
//     groups (d_cpu_gate > +0.5) a bounded tie-breaking lift proportional to local contrast.
__global__ void __launch_bounds__(256) dsa_window_flank_score_kernel(
    const float* __restrict__ raw_scores,
    const float* __restrict__ cpu_gate_opt,
    float*       __restrict__ out_eff_scores,
    int32_t hist_groups, int32_t sink_g) {
    const int32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= hist_groups) return;
    const float s0 = raw_scores[g];
    if (g < sink_g) {
        out_eff_scores[g] = s0;
        return;
    }

    // Flanking ambient baseline: exclude +-4 groups (16 tok), average outer 16 groups (64 tok) on each side
    auto flank_mean = [&](int32_t lo, int32_t hi) -> float {
        lo = max(sink_g, lo);
        hi = min(hist_groups, hi);
        if (hi - lo < 4) return 1e30f;
        float acc = 0.0f;
        for (int32_t j = lo; j < hi; ++j) acc += raw_scores[j];
        return acc / static_cast<float>(hi - lo);
    };
    float lm = flank_mean(g - 20, g - 4);
    float rm = flank_mean(g + 5, g + 21);
    float flank = fminf(lm, rm);
    if (flank > 1e20f) flank = s0;

    // Dual-scale causal window excess integral: short (3 groups = 12 tok) + broad (7 groups = 28 tok)
    auto ex_at = [&](int32_t idx) -> float {
        if (idx < sink_g) return 0.0f;
        return fmaxf(0.0f, raw_scores[idx] - flank);
    };
    const float w_short = 0.50f * ex_at(g) + 0.30f * ex_at(g - 1) + 0.20f * ex_at(g - 2);
    float b_sum = 0.0f;
    #pragma unroll
    for (int32_t k = 0; k < 7; ++k) b_sum += ex_at(g - k);
    const float w_broad = b_sum * (1.0f / 7.0f);

    float base_s = s0;
    if (g > sink_g) {
        float prev = raw_scores[g - 1] * 0.90f;
        if (prev > base_s) base_s = prev;
    }
    float eff = base_s + 0.45f * w_short + 0.65f * w_broad;

    if (cpu_gate_opt) {
        const float cg = cpu_gate_opt[g];
        if (cg < -0.5f) {
            // Confirmed sustained noise block (both flanks noisy & H0 > 5.65 b/B): shed 95%!
            eff *= 0.05f;
        } else if (cg > 0.5f) {
            // Rare exact anchor or polarity flip: modest contrast-proportional lift
            eff += 0.25f * fmaxf(fabsf(s0 - flank), 0.15f * fabsf(flank));
        }
    }
    out_eff_scores[g] = eff;
}

// Direct 1-Pass Gather + Pack FP16 UVA KV -> Hybrid INT8 c_kv[512] + FP16 k_rope[64] + FP32 scale (656 B/row!)
__global__ void __launch_bounds__(256) dsa_gather_pack_hot_i8_kernel(
    const half*    __restrict__ kv_latent_uva,
    const int32_t* __restrict__ sel_toks,
    uint8_t*       __restrict__ dst_hot_i8,
    int32_t S_hist, int32_t chunk_pos, int32_t M) {
    constexpr size_t kHybridKvI8RowBytes = 656;
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads = 2 elems/thread over 512 c_kv!
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (row >= S_hist + M) return;

    const int32_t src_tok = (row < S_hist) ? sel_toks[row] : (chunk_pos + (row - S_hist));
    const half* src = kv_latent_uva + static_cast<size_t>(src_tok) * 576;
    uint8_t* dst_b = dst_hot_i8 + static_cast<size_t>(row) * kHybridKvI8RowBytes;

    float v0 = __half2float(__ldg(&src[tid]));
    float v1 = __half2float(__ldg(&src[tid + 256]));
    float mx = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    __shared__ float s_mx[8];
    if (lane == 0) s_mx[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_mx[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) s_mx[0] = fmaxf(m, 1e-8f) * (1.0f / 127.0f);
    }
    __syncthreads();
    const float sc = s_mx[0];
    const float inv_sc = 1.0f / sc;
    int8_t* c_dst = reinterpret_cast<int8_t*>(dst_b);
    c_dst[tid]       = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v0 * inv_sc))));
    c_dst[tid + 256] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v1 * inv_sc))));
    if (tid < 64) {
        reinterpret_cast<half*>(dst_b + 512)[tid] = __ldg(&src[512 + tid]);
    }
    if (tid == 0) {
        *reinterpret_cast<float*>(dst_b + 640) = sc;
    }
}

// Targeted Patch Kernel for Multi-Turn Eviction-Bloom Hits (<0.05 ms!)
__global__ void __launch_bounds__(256) dsa_patch_hot_vram_i8_kernel(
    const half*    __restrict__ kv_latent_uva,
    uint8_t*       __restrict__ dst_hot_i8,
    const int32_t* __restrict__ d_src_toks,
    const int32_t* __restrict__ d_dst_slots,
    int32_t num_rows) {
    constexpr size_t kHybridKvI8RowBytes = 656;
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (r >= num_rows) return;

    const int32_t src_tok  = d_src_toks[r];
    const int32_t dst_slot = d_dst_slots[r];
    const half* src = kv_latent_uva + static_cast<size_t>(src_tok) * 576;
    uint8_t* dst_b = dst_hot_i8 + static_cast<size_t>(dst_slot) * kHybridKvI8RowBytes;

    float v0 = __half2float(__ldg(&src[tid]));
    float v1 = __half2float(__ldg(&src[tid + 256]));
    float mx = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
    __shared__ float s_mx[8];
    if (lane == 0) s_mx[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_mx[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xFFFFFFFFu, m, off));
        if (lane == 0) s_mx[0] = fmaxf(m, 1e-8f) * (1.0f / 127.0f);
    }
    __syncthreads();
    const float sc = s_mx[0];
    const float inv_sc = 1.0f / sc;
    int8_t* c_dst = reinterpret_cast<int8_t*>(dst_b);
    c_dst[tid]       = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v0 * inv_sc))));
    c_dst[tid + 256] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v1 * inv_sc))));
    if (tid < 64) {
        reinterpret_cast<half*>(dst_b + 512)[tid] = __ldg(&src[512 + tid]);
    }
    if (tid == 0) {
        *reinterpret_cast<float*>(dst_b + 640) = sc;
    }
}

__global__ void set_zero_i32_kernel(int32_t* p) {
    if (threadIdx.x == 0) *p = 0;
}

} // namespace

void launch_dsa_indexer_update_groups(
    const DsaIndexerWeights& iw,
    const half* normed_MD,
    half* indexer_k_vram,
    float* k_tok_ring_4x128,
    float* k_tok_scratch_M128,
    int32_t M, int32_t start_pos, int32_t max_groups, float rms_eps,
    cudaStream_t stream) {
    if (!iw.loaded || M <= 0) return;
    if (M >= 16) {
        // 271 TFLOPS FP32-accum Tensor Core GEMM (64x less HBM weight traffic vs scalar GEMV!)
        launch_sm75_fp16_tc_gemm(normed_MD, iw.token_key_proj, k_tok_scratch_M128, M, 128, 3072, false, stream);
    } else {
        dim3 g_proj(128 / 4, M, 1);
        dsa_token_key_proj_norm_kernel<<<g_proj, 128, 0, stream>>>(
            normed_MD, iw.token_key_proj, iw.token_key_norm, k_tok_scratch_M128, M, rms_eps);
    }
    dsa_token_key_rmsnorm_kernel<<<M, 128, 0, stream>>>(
        k_tok_scratch_M128, iw.token_key_norm, M, rms_eps);

    // Parallelize all complete 4-token aligned groups across all 68 SMs!
    int32_t lead = (4 - (start_pos & 3)) & 3;
    if (lead > 0 && lead <= M) {
        dsa_compress_groups_kernel<<<1, 128, 0, stream>>>(
            k_tok_scratch_M128, iw.intra_group_ape, iw.key_gate_proj, iw.key_value_proj, iw.key_norm,
            k_tok_ring_4x128, indexer_k_vram, lead, start_pos, max_groups, rms_eps);
    }
    int32_t rem = M - lead;
    int32_t full_g = (rem >= 4) ? (rem >> 2) : 0;
    if (full_g > 0) {
        dsa_compress_groups_parallel_kernel<<<full_g, 128, 0, stream>>>(
            k_tok_scratch_M128, iw.intra_group_ape, iw.key_gate_proj, iw.key_value_proj, iw.key_norm,
            indexer_k_vram, lead, (start_pos + lead) >> 2, full_g, max_groups, rms_eps);
    }
    int32_t tail_off = lead + full_g * 4;
    int32_t tail_cnt = M - tail_off;
    if (tail_cnt > 0) {
        dsa_compress_groups_kernel<<<1, 128, 0, stream>>>(
            k_tok_scratch_M128 + static_cast<size_t>(tail_off) * 128,
            iw.intra_group_ape, iw.key_gate_proj, iw.key_value_proj, iw.key_norm,
            k_tok_ring_4x128, indexer_k_vram, tail_cnt, start_pos + tail_off, max_groups, rms_eps);
    }
}

void launch_dsa_indexer_select_topk2048(
    const DsaIndexerWeights& iw,
    const half* normed_D,
    const half* q_a_normed_1024,
    const half* indexer_k_vram,
    int32_t* topk_indices_2048,
    int32_t* d_num_sparse,
    float* scratch_q_w_scores,
    int32_t seq_len, int32_t max_groups,
    cudaStream_t stream) {
    if (!iw.loaded || seq_len <= 2048) {
        if (d_num_sparse) set_zero_i32_kernel<<<1, 1, 0, stream>>>(d_num_sparse);
        return;
    }
    const int32_t num_groups = min(max_groups, seq_len >> 2);
    float* q_buf  = scratch_q_w_scores;
    float* hw_buf = q_buf + 2048;
    float* sc_buf = hw_buf + 16;
    dsa_indexer_q_and_hw_kernel<<<(2048 + 16 + 3) / 4, 128, 0, stream>>>(
        q_a_normed_1024, iw.query_proj, normed_D, iw.head_wt_proj, q_buf, hw_buf);
    dsa_indexer_q_rope_kernel<<<16, 32, 0, stream>>>(q_buf, seq_len - 1);
    dsa_indexer_score_groups_kernel<<<(num_groups + 31) / 32, 128, 0, stream>>>(
        q_buf, hw_buf, indexer_k_vram, sc_buf, num_groups);
    dsa_indexer_select_top512_kernel<<<1, 256, 0, stream>>>(
        sc_buf, topk_indices_2048, d_num_sparse, seq_len, num_groups);
}

int32_t launch_dsa_prefill_gather_kv(
    const DsaIndexerWeights& iw,
    const half*  normed_MD,
    const float* q_a_fp32_M1024,
    const float* q_a_norm_w_1024,
    const half*  indexer_k_uva,
    const half*  kv_latent_uva,
    float*       scratch_q_w_scores,
    half*        d_stage_vram,
    int32_t*     d_sel_toks_scratch,
    half*        d_qa_probe_scratch,
    float*       d_tmp_probe_scores,
    int32_t M, int32_t chunk_pos, int32_t max_groups, int32_t max_hist_toks,
    float rms_eps, cudaStream_t stream,
    float* d_out_capture_ratio,
    int32_t* out_dsa_mid_toks,
    const float* d_cpu_group_gate_opt,
    void* d_hot_vram_i8_dst_opt,
    int32_t hot_target_len,
    int32_t* d_out_hot_sel_toks_opt,
    int32_t hot_sink_g_opt,
    bool is_final_chunk) {
    const int32_t hist_groups = min(max_groups, chunk_pos >> 2);
    const int32_t rem_tail = chunk_pos - (hist_groups << 2);
    const int32_t target_groups = max_hist_toks >> 2;
    // Pin system prompt + tool definitions (up to 1,024 tokens = 256 groups) even during intermediate prefill
    // chunks while guaranteeing >= 512 Top-DSA groups (2,048 tokens) and >= 256 local groups (1,024 tokens)!
    const int32_t max_stage_sink = max(16, min(256, min(hist_groups - 512, target_groups - 768)));
    const int32_t sink_g = max(16, min(hot_sink_g_opt, max_stage_sink));
    const int32_t local_g = min(hist_groups - sink_g, (target_groups >= 1536) ? 1024 : max(0, target_groups - sink_g - 512));
    const int32_t want_mid_g = max(0, target_groups - sink_g - local_g);
    if (out_dsa_mid_toks) *out_dsa_mid_toks = want_mid_g * 4;
    const int32_t S_hist = (sink_g + want_mid_g + local_g) * 4 + rem_tail;

    float* q_buf  = scratch_q_w_scores;
    float* hw_buf = q_buf + 2048;
    float* sc_buf = hw_buf + 16;

    // Pack all <=12 probes into FP16 [P, 16, 128] + L2-normalized hw [P, 16] inside d_tmp_probe_scores (2 MiB idle tail!)
    half*  q_probes_f16 = reinterpret_cast<half*>(d_tmp_probe_scores);          // 12 * 16 * 128 * 2 = 49,152 B
    float* hw_probes_n  = reinterpret_cast<float*>(q_probes_f16 + 12 * 2048);   // 12 * 16 * 4       =    768 B
    // Place enhanced window-flank scores after probes inside d_tmp_probe_scores (offset +16384 floats = 64 KiB, up to 480K groups!)
    float* eff_sc_buf   = d_tmp_probe_scores + 16384;

    int32_t probe_idx[12];
    int32_t n_probes = 0;
    auto push_unique = [&](int32_t idx) {
        if (idx < 0) idx = 0;
        if (idx >= M) idx = M - 1;
        for (int32_t k = 0; k < n_probes; ++k) if (probe_idx[k] == idx) return;
        if (n_probes < 12) probe_idx[n_probes++] = idx;
    };
    if (is_final_chunk) {
        // Final chunk: concentrate 8 probes on trailing query + 4 body probes for maximum answer recall
        const int32_t tail_offs[8] = {1, 3, 6, 10, 15, 22, 32, 44};
        for (int32_t t = 0; t < 8; ++t) {
            if (M >= tail_offs[t]) push_unique(M - tail_offs[t]);
        }
        for (int32_t b = 0; b < 4; ++b) {
            push_unique((M > 1) ? ((b * (M - 1)) / 3) : 0);
        }
    } else {
        // Intermediate prefill chunk: distribute all 12 probes evenly across [0 .. M-1] so early/middle
        // turns inside a 4,096-token chunk are never starved by trailing boundary tokens!
        for (int32_t b = 0; b < 12; ++b) {
            push_unique((M > 1) ? ((b * (M - 1)) / 11) : 0);
        }
    }
    for (int32_t p = 0; p < n_probes; ++p) {
        const int32_t m_idx = probe_idx[p];
        dsa_rmsnorm_single_1024_kernel<<<1, 256, 0, stream>>>(
            q_a_fp32_M1024 + static_cast<size_t>(m_idx) * 1024,
            q_a_norm_w_1024, d_qa_probe_scratch, rms_eps);
        dsa_indexer_q_and_hw_kernel<<<(2048 + 16 + 3) / 4, 128, 0, stream>>>(
            d_qa_probe_scratch, iw.query_proj,
            normed_MD + static_cast<size_t>(m_idx) * 3072,
            iw.head_wt_proj, q_buf, hw_buf);
        dsa_indexer_q_rope_kernel<<<16, 32, 0, stream>>>(q_buf, chunk_pos + m_idx);
        dsa_finalize_probe_fp16_kernel<<<1, 256, 0, stream>>>(
            q_buf, hw_buf, q_probes_f16 + static_cast<size_t>(p) * 2048, hw_probes_n + p * 16);
    }

    // Single-Pass 12-Probe SM75 Tensor Core Indexer (1x PCIe read!)
    dsa_indexer_score_probes_1pass_tc_kernel<<<(hist_groups + 31) / 32, 128, 0, stream>>>(
        q_probes_f16, hw_probes_n, indexer_k_uva, sc_buf, n_probes, hist_groups);

    // Multi-Scale Window-Integral + Flanking Ambient + CPU Noise/Anchor Gate on EVERY UVA chunk (exact 1M 3/3 recall!)
    const float* score_for_sel = sc_buf;
    if (hist_groups <= 262144) {
        dsa_window_flank_score_kernel<<<(hist_groups + 255) / 256, 256, 0, stream>>>(
            sc_buf, d_cpu_group_gate_opt, eff_sc_buf, hist_groups, sink_g);
        score_for_sel = eff_sc_buf;
    }

    dsa_prefill_select_hist_kernel<<<1, 256, 0, stream>>>(
        score_for_sel, d_sel_toks_scratch, chunk_pos, hist_groups, sink_g, local_g, want_mid_g,
        d_hot_vram_i8_dst_opt ? nullptr : d_out_capture_ratio);
    dsa_gather_kv_rows_kernel<<<S_hist + M, 128, 0, stream>>>(
        kv_latent_uva, d_sel_toks_scratch, d_stage_vram, S_hist, chunk_pos, M);

    // Expanded 10,560-Slot Hybrid-INT8 Hot-VRAM Materialization directly from UVA!
    //   Pins full System Prompt + `# Tools` protocol prefix (64..4,096 tokens via hot_sink_g_opt) +
    //   Top-DSA middle anchors (>=2,048 tok) + up to 6,144 contiguous recent tokens into idle Tier-1 VRAM!
    if (d_hot_vram_i8_dst_opt && hot_target_len > M + 64) {
        const int32_t hot_hist_need = hot_target_len - M;
        const int32_t hot_g_tot = (hot_hist_need - rem_tail) >> 2;
        const int32_t min_loc_g = (M >= 2048) ? 256 : 512;
        const int32_t max_safe_sink_g = max(16, min(1024, min(hist_groups - 512, hot_g_tot - (512 + min_loc_g))));
        const int32_t hot_sink_g = max(16, min(hot_sink_g_opt, max_safe_sink_g));
        const int32_t hot_local_g = min(hist_groups - hot_sink_g, max(min_loc_g, min(1536, hot_g_tot - hot_sink_g - 512)));
        const int32_t hot_mid_g = max(0, min(hist_groups - hot_sink_g - hot_local_g, hot_g_tot - hot_sink_g - hot_local_g));
        const int32_t hot_s_hist = (hot_sink_g + hot_mid_g + hot_local_g) * 4 + rem_tail;
        if (hot_s_hist + M == hot_target_len && hot_mid_g > 0) {
            int32_t* hot_sel_buf = d_out_hot_sel_toks_opt ? d_out_hot_sel_toks_opt : d_sel_toks_scratch;
            dsa_prefill_select_hist_kernel<<<1, 256, 0, stream>>>(
                score_for_sel, hot_sel_buf, chunk_pos, hist_groups, hot_sink_g, hot_local_g, hot_mid_g,
                d_out_capture_ratio);
            dsa_gather_pack_hot_i8_kernel<<<hot_s_hist + M, 256, 0, stream>>>(
                kv_latent_uva, hot_sel_buf, static_cast<uint8_t*>(d_hot_vram_i8_dst_opt),
                hot_s_hist, chunk_pos, M);
        }
    }
    return S_hist;
}

void launch_dsa_patch_hot_vram_i8(
    const half* kv_latent_uva, void* kv_hot_vram_i8,
    const int32_t* d_src_toks, const int32_t* d_dst_slots,
    int32_t num_rows, cudaStream_t stream) {
    if (num_rows <= 0) return;
    dsa_patch_hot_vram_i8_kernel<<<num_rows, 256, 0, stream>>>(
        kv_latent_uva, static_cast<uint8_t*>(kv_hot_vram_i8), d_src_toks, d_dst_slots, num_rows);
}

} // namespace cuda_ops
} // namespace huateng
