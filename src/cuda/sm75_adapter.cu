#include "huateng/adapter.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace huateng {
namespace cuda_ops {

namespace {

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Step 1 of LoRA bypass: tmp[r] = A[r, K] @ x[K]  (1 warp per rank row, K up to 16384)
__global__ void sm75_lora_A_gemv_kernel(
    const half* __restrict__ A,
    const half* __restrict__ x,
    float* __restrict__ tmp_r,
    int32_t rank,
    int32_t K) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= rank) return;

    const half* a_row = A + static_cast<size_t>(r) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc = fmaf(__half2float(a_row[k]), __half2float(x[k]), acc);
    }
    acc = warp_reduce_sum_f32(acc);
    if (lane == 0) tmp_r[r] = acc;
}

// Step 2 of LoRA bypass: y[n] += scale * sum_{r=0..rank-1} B[n, r] * tmp[r]
__global__ void sm75_lora_B_add_kernel(
    const half* __restrict__ B,
    const float* __restrict__ tmp_r,
    float* __restrict__ y,
    int32_t N,
    int32_t rank,
    float scale) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const half* b_row = B + static_cast<size_t>(n) * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        acc = fmaf(__half2float(b_row[r]), tmp_r[r], acc);
    }
    y[n] += scale * acc;
}

// Steering Step: additive or orthogonal directional projection on hidden_fp32[dim]
__global__ void sm75_steering_additive_kernel(
    float* __restrict__ h,
    const float* __restrict__ v,
    int32_t dim,
    float alpha) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < dim) {
        h[d] = fmaf(alpha, v[d], h[d]);
    }
}

__global__ void sm75_steering_ortho_kernel(
    float* __restrict__ h,
    const float* __restrict__ v_hat,
    int32_t dim,
    float alpha,
    float cap_limit,
    bool capped) {
    __shared__ float s_dot[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float local = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        local = fmaf(h[d], v_hat[d], local);
    }
    local = warp_reduce_sum_f32(local);
    if (lane == 0) s_dot[warp] = local;
    __syncthreads();

    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float tot = (lane < nw) ? s_dot[lane] : 0.0f;
        tot = warp_reduce_sum_f32(tot);
        if (lane == 0) {
            float excess = capped ? fmaxf(tot - cap_limit, 0.0f) : tot;
            s_dot[0] = excess * alpha;
        }
    }
    __syncthreads();

    const float coeff = s_dot[0];
    if (coeff == 0.0f) return;
    for (int d = tid; d < dim; d += blockDim.x) {
        h[d] -= coeff * v_hat[d];
    }
}

} // namespace

void launch_sm75_lora_add(
    const half* d_lora_A, const half* d_lora_B, const half* x_in,
    float* d_rank_scratch, float* y_out,
    int32_t N, int32_t K, int32_t rank, float scale, cudaStream_t stream) {
    if (rank <= 0 || N <= 0 || K <= 0 || scale == 0.0f) return;
    constexpr int kWarpsPerBlock = 4;
    int blocks_a = (rank + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_lora_A_gemv_kernel<<<blocks_a, kWarpsPerBlock * 32, 0, stream>>>(
        d_lora_A, x_in, d_rank_scratch, rank, K);

    int blocks_b = (N + 255) / 256;
    sm75_lora_B_add_kernel<<<blocks_b, 256, 0, stream>>>(
        d_lora_B, d_rank_scratch, y_out, N, rank, scale);
}

void launch_sm75_steering_apply(
    float* hidden_fp32, const float* d_vec, int32_t dim, float alpha,
    SteeringMode mode, cudaStream_t stream, float cap_limit) {
    if (dim <= 0 || alpha == 0.0f) return;
    if (mode == SteeringMode::ADDITIVE) {
        int blocks = (dim + 255) / 256;
        sm75_steering_additive_kernel<<<blocks, 256, 0, stream>>>(hidden_fp32, d_vec, dim, alpha);
    } else {
        sm75_steering_ortho_kernel<<<1, 256, 0, stream>>>(
            hidden_fp32, d_vec, dim, alpha, cap_limit, mode == SteeringMode::CAPPED_SUBTRACT);
    }
}

} // namespace cuda_ops
} // namespace huateng
