#include "huateng/kernels_cuda.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace huateng {
namespace cuda_ops {

namespace {

__global__ void rmsnorm_fp32_to_fp16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    half* __restrict__ y,
    int32_t dim,
    float eps) {
    __shared__ float s_sum[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float local_sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = x[i];
        local_sq = fmaf(v, v, local_sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, off);
    }
    if (lane == 0) s_sum[warp] = local_sq;
    __syncthreads();

    float total_sq = 0.0f;
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        total_sq = (lane < nwarps) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            total_sq += __shfl_down_sync(0xFFFFFFFFu, total_sq, off);
        }
        if (lane == 0) s_sum[0] = rsqrtf(total_sq / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    const float inv_rms = s_sum[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        y[i] = __float2half(x[i] * inv_rms * weight[i]);
    }
}

// Single-pass iHC 4-stream pre-mix: out[d] = sum_{s=0..3} h_pre[s] * streams[s, d]
__global__ void ihc_pre_mix_kernel(
    const float* __restrict__ streams_4xD,
    const float* __restrict__ h_pre_4,
    float* __restrict__ out_D,
    int32_t D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = h_pre_4[0] * streams_4xD[0 * D + d]
              + h_pre_4[1] * streams_4xD[1 * D + d]
              + h_pre_4[2] * streams_4xD[2 * D + d]
              + h_pre_4[3] * streams_4xD[3 * D + d];
    out_D[d] = acc;
}

// Single-pass iHC 4-stream post-update (reads all 4 streams into registers once -> halves VRAM traffic!)
__global__ void ihc_post_update_kernel(
    float* __restrict__ streams_4xD,
    const float* __restrict__ h_res_4x4,
    const float* __restrict__ h_post_4,
    const float* __restrict__ branch_out_D,
    int32_t D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;

    const float s0 = streams_4xD[0 * D + d];
    const float s1 = streams_4xD[1 * D + d];
    const float s2 = streams_4xD[2 * D + d];
    const float s3 = streams_4xD[3 * D + d];
    const float b  = branch_out_D[d];

    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        const float* hr = h_res_4x4 + row * 4;
        float nxt = hr[0] * s0 + hr[1] * s1 + hr[2] * s2 + hr[3] * s3 + h_post_4[row] * b;
        streams_4xD[row * D + d] = nxt;
    }
}

// Hy4.1-flash Parallel 16-Warp Top-16 Sigmoid + Expert Bias Router (512 threads, ~2.5 us vs 74 us!)
__global__ void __launch_bounds__(512) sigmoid_topk_router_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ expert_bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights,
    int32_t num_experts,
    int32_t topk,
    float scaling_factor) {
    __shared__ float   s_warp_val[16];
    __shared__ int32_t s_warp_idx[16];
    __shared__ float   s_top_prob[16];
    __shared__ int32_t s_top_id[16];

    const int tid = threadIdx.x;   // 0..511 (1 thread per expert!)
    const int lane = tid & 31;
    const int warp = tid >> 5;     // 0..15

    float my_prob  = (tid < num_experts) ? (1.0f / (1.0f + __expf(-logits[tid]))) : 0.0f;
    float my_score = (tid < num_experts) ? (my_prob + (expert_bias ? expert_bias[tid] : 0.0f)) : -1e30f;

    for (int k = 0; k < topk; ++k) {
        // Stage 1: Warp-level argmax across 32 threads (5 shuffle steps)
        float   bv = my_score;
        int32_t bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_warp_val[warp] = bv;
            s_warp_idx[warp] = bi;
        }
        __syncthreads();

        // Stage 2: Warp 0 reduces 16 warp winners (4 shuffle steps)
        if (warp == 0) {
            float   gv = (lane < 16) ? s_warp_val[lane] : -1e30f;
            int32_t gi = (lane < 16) ? s_warp_idx[lane] : 999999;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float   ov = __shfl_down_sync(0xFFFFFFFFu, gv, off);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, gi, off);
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            if (lane == 0) {
                s_top_id[k] = gi;
            }
        }
        __syncthreads();

        // Mask out the winning expert in register & capture its un-biased sigmoid prob
        int32_t winner = s_top_id[k];
        if (tid == winner) {
            s_top_prob[k] = my_prob;
            my_score = -1e30f;
        }
    }
    __syncthreads();

    if (tid < topk) {
        float sum_w = 0.0f;
        #pragma unroll
        for (int k = 0; k < topk; ++k) sum_w += s_top_prob[k];
        float inv = (sum_w > 1e-12f) ? (scaling_factor / sum_w) : 0.0f;
        out_ids[tid] = s_top_id[tid];
        out_weights[tid] = s_top_prob[tid] * inv;
    }
}

} // namespace

void launch_rmsnorm_fp32_to_fp16(
    const float* x, const float* weight, half* y, int32_t dim, float eps, cudaStream_t stream) {
    rmsnorm_fp32_to_fp16_kernel<<<1, 256, 0, stream>>>(x, weight, y, dim, eps);
}

void launch_ihc_pre_mix(
    const float* streams_4xD, const float* h_pre_4, float* out_D, int32_t D, cudaStream_t stream) {
    int blocks = (D + 255) / 256;
    ihc_pre_mix_kernel<<<blocks, 256, 0, stream>>>(streams_4xD, h_pre_4, out_D, D);
}

void launch_ihc_post_update(
    float* streams_4xD, const float* h_res_4x4, const float* h_post_4,
    const float* branch_out_D, int32_t D, cudaStream_t stream) {
    int blocks = (D + 255) / 256;
    ihc_post_update_kernel<<<blocks, 256, 0, stream>>>(
        streams_4xD, h_res_4x4, h_post_4, branch_out_D, D);
}

void launch_sigmoid_topk_router(
    const float* logits, const float* expert_bias,
    int32_t* out_expert_ids, float* out_expert_weights,
    int32_t num_experts, int32_t topk, float scaling_factor, cudaStream_t stream) {
    sigmoid_topk_router_kernel<<<1, 512, 0, stream>>>(
        logits, expert_bias, out_expert_ids, out_expert_weights, num_experts, topk, scaling_factor);
}

} // namespace cuda_ops
} // namespace huateng
