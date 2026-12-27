#include "huateng/kernels_cuda.hpp"
#include "huateng/rope_f64.cuh"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace huateng {
namespace cuda_ops {

namespace {

// Interleaved RoPE for text decoding (all 3 MRoPE axes equal to `position` for text tokens)
__global__ void interleaved_mrope_kernel(
    half* __restrict__ q_rope,
    half* __restrict__ k_rope,
    int32_t num_q_heads,
    int32_t num_k_heads,
    int32_t rope_dim,
    int32_t position,
    float rope_theta) {
    const int pair = threadIdx.x; // 0 .. rope_dim/2 - 1 (0..31 for dim=64)
    const int head = blockIdx.x;
    if (pair * 2 >= rope_dim) return;

    float s, c;
    ht_rope_sincos_f64(position, pair, rope_dim, rope_theta, s, c);

    if (head < num_q_heads && q_rope) {
        half* qh = q_rope + head * rope_dim;
        float x0 = __half2float(qh[pair * 2]);
        float x1 = __half2float(qh[pair * 2 + 1]);
        qh[pair * 2]     = __float2half(x0 * c - x1 * s);
        qh[pair * 2 + 1] = __float2half(x0 * s + x1 * c);
    }
    if (head < num_k_heads && k_rope) {
        half* kh = k_rope + head * rope_dim;
        float y0 = __half2float(kh[pair * 2]);
        float y1 = __half2float(kh[pair * 2 + 1]);
        kh[pair * 2]     = __float2half(y0 * c - y1 * s);
        kh[pair * 2 + 1] = __float2half(y0 * s + y1 * c);
    }
}

// SM75 Online-Softmax FP32-Accumulated Decode Attention with Learnable Sink
// Handles both:
//   - 30 SWA layers (sparse_idx == nullptr, num_active <= 512)
//   - 12 DSA MLA layers (sparse_idx != nullptr, num_active <= 2048 via IndexPool)
// One block per attention head (256 threads = v_dim).
__global__ void sm75_decode_attn_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const half* __restrict__ v_cache,
    const int32_t* __restrict__ sparse_idx,
    const float* __restrict__ sink_param,
    half* __restrict__ out,
    int32_t qk_dim,
    int32_t v_dim,
    int32_t num_active,
    float scale) {
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    extern __shared__ float smem[]; // [qk_dim] for Q + [32] for warp reduce
    float* s_q = smem;
    float* s_red = smem + qk_dim;

    const half* qh = q + head * qk_dim;
    for (int d = tid; d < qk_dim; d += blockDim.x) {
        s_q[d] = __half2float(qh[d]) * scale;
    }
    __syncthreads();

    // Initialize online softmax with Hy4.1-flash learnable attention sink!
    float m_max = sink_param ? sink_param[head] : -1e30f;
    float l_sum = sink_param ? 1.0f : 0.0f;
    float v_acc = 0.0f;

    for (int step = 0; step < num_active; ++step) {
        const int32_t tok_idx = sparse_idx ? sparse_idx[step] : step;
        const half* k_ptr = k_cache + static_cast<size_t>(tok_idx) * qk_dim;

        // Parallel Q.K dot product across all 256 threads
        float dot = 0.0f;
        for (int d = tid; d < qk_dim; d += blockDim.x) {
            dot = fmaf(s_q[d], __half2float(k_ptr[d]), dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane == 0) s_red[warp] = dot;
        __syncthreads();

        if (warp == 0) {
            int nwarps = blockDim.x >> 5;
            float s = (lane < nwarps) ? s_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_down_sync(0xFFFFFFFFu, s, off);
            }
            if (lane == 0) s_red[0] = s;
        }
        __syncthreads();

        const float score = s_red[0];
        const float new_max = fmaxf(m_max, score);
        const float exp_old = __expf(m_max - new_max);
        const float exp_cur = __expf(score - new_max);

        l_sum = l_sum * exp_old + exp_cur;
        if (tid < v_dim) {
            const half* v_ptr = v_cache + static_cast<size_t>(tok_idx) * v_dim;
            v_acc = v_acc * exp_old + exp_cur * __half2float(v_ptr[tid]);
        }
        m_max = new_max;
    }

    if (tid < v_dim) {
        float inv_l = (l_sum > 1e-12f) ? (1.0f / l_sum) : 0.0f;
        out[head * v_dim + tid] = __float2half(v_acc * inv_l);
    }
}

} // namespace

void launch_interleaved_mrope(
    half* q_rope, half* k_rope, int32_t num_q_heads, int32_t num_k_heads,
    int32_t rope_dim, int32_t position, float rope_theta, cudaStream_t stream) {
    int max_heads = (num_q_heads > num_k_heads) ? num_q_heads : num_k_heads;
    interleaved_mrope_kernel<<<max_heads, rope_dim / 2, 0, stream>>>(
        q_rope, k_rope, num_q_heads, num_k_heads, rope_dim, position, rope_theta);
}

void launch_sm75_decode_attn(
    const half* q, const half* k_cache, const half* v_cache,
    const int32_t* sparse_idx, const float* sink_param, half* out,
    int32_t num_heads, int32_t qk_dim, int32_t v_dim, int32_t num_active,
    float scale, cudaStream_t stream) {
    size_t smem_bytes = static_cast<size_t>(qk_dim + 32) * sizeof(float);
    sm75_decode_attn_kernel<<<num_heads, 256, smem_bytes, stream>>>(
        q, k_cache, v_cache, sparse_idx, sink_param, out, qk_dim, v_dim, num_active, scale);
}

} // namespace cuda_ops
} // namespace huateng
