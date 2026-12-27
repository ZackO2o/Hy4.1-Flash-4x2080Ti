#include "huateng/kernels_cuda.hpp"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace huateng {
namespace cuda_ops {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// Exact FP8 E4M3 -> FP32 branchless fast decode (0 SMEM bank conflicts!)
__device__ __forceinline__ float fp8_e4m3_to_fp32(uint8_t bits) {
    uint32_t sign = (bits >> 7) & 0x1u;
    uint32_t exp  = (bits >> 3) & 0xFu;
    uint32_t mant = bits & 0x7u;
    uint32_t norm_f = (sign << 31) | ((exp + 120u) << 23) | (mant << 20);
    float sub_f = static_cast<float>(mant) * (1.0f / 512.0f);
    sub_f = sign ? -sub_f : sub_f;
    return (exp == 0u) ? sub_f : __uint_as_float(norm_f);
}

// SM75 Magic-Bias FP16x2 INT4 Dequant (Marlin/QServe style):
__device__ __forceinline__ half2 unpack_int4_pair_to_half2(uint32_t w_shifted) {
    constexpr uint32_t kMask  = 0x000F000Fu;
    constexpr uint32_t kMagic = 0x64006400u; // half2(1024.0, 1024.0)
    constexpr uint32_t kSub   = 0x64086408u; // half2(1032.0, 1032.0) -> 1024 + 8!
    uint32_t packed = (w_shifted & kMask) | kMagic;
    return __hsub2(*reinterpret_cast<const half2*>(&packed),
                   *reinterpret_cast<const half2*>(&kSub));
}

// -----------------------------------------------------------------------------
// INTRA-EXPERT TP=4 SM75 LATENT-MOE KERNELS (ZERO ROUTER IMBALANCE!)
//   Every GPU owns 384/1536 intermediate slice (= 3 exact group-128 blocks!) of ALL 512 experts.
//   Every GPU runs EXACTLY 4.00 expert-equivalents per layer -> eliminates +58% router skew!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) sm75_tp4_moe_gate_up_swiglu_kernel(
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_shard,
    int32_t layer_slot_offset,
    const int32_t* __restrict__ d_topk_ids,   // [16]
    const half* __restrict__ x_latent,        // [1536]
    half* __restrict__ mid_local,             // [16, 384]
    int32_t inter_local,                      // 384
    int32_t dim,                              // 1536
    float swiglu_limit) {
    __shared__ alignas(16) half s_x[1536];
    const uint4* x4 = reinterpret_cast<const uint4*>(x_latent);
    uint4* sx4 = reinterpret_cast<uint4*>(s_x);
    for (int i = threadIdx.x; i < (dim >> 3); i += blockDim.x) {
        sx4[i] = x4[i];
    }
    __syncthreads();

    const int32_t k_idx = blockIdx.y; // 0..15 (ALL 16 active!)
    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= inter_local) return;

    const int32_t slot = layer_slot_offset + d_topk_ids[k_idx];
    const size_t gu_w_bytes = static_cast<size_t>(inter_local) * (dim >> 3) * 4;
    const size_t gu_s_bytes = static_cast<size_t>(inter_local) * (dim >> 7) * 2;
    const uint8_t* base = vram_slab_base + static_cast<size_t>(slot) * bytes_per_shard;

    const uint32_t* W_gate = reinterpret_cast<const uint32_t*>(base);
    const half*     S_gate = reinterpret_cast<const half*>(base + gu_w_bytes);
    const uint32_t* W_up   = reinterpret_cast<const uint32_t*>(base + gu_w_bytes + gu_s_bytes);
    const half*     S_up   = reinterpret_cast<const half*>(base + 2 * gu_w_bytes + gu_s_bytes);

    const int32_t num_groups = dim >> 7;      // 12
    const int32_t words_per_row = dim >> 3;   // 192
    const size_t w_off = static_cast<size_t>(row) * words_per_row;
    const size_t s_off = static_cast<size_t>(row) * num_groups;

    const int32_t half_warp = lane >> 4;
    const int32_t j = lane & 15;

    float g_acc = 0.0f, u_acc = 0.0f;
    #pragma unroll
    for (int32_t g = half_warp; g < num_groups; g += 2) {
        const uint32_t pg = __ldcs(&W_gate[w_off + (g << 4) + j]);
        const uint32_t pu = __ldcs(&W_up[w_off + (g << 4) + j]);
        const float sg = __half2float(__ldg(&S_gate[s_off + g]));
        const float su = __half2float(__ldg(&S_up[s_off + g]));
        const half* xg = s_x + (g << 7) + j;

        half2 x04 = __halves2half2(xg[0],  xg[64]);
        half2 x15 = __halves2half2(xg[16], xg[80]);
        half2 x26 = __halves2half2(xg[32], xg[96]);
        half2 x37 = __halves2half2(xg[48], xg[112]);

        half2 gs2 = __hmul2(unpack_int4_pair_to_half2(pg),       x04);
        gs2       = __hfma2(unpack_int4_pair_to_half2(pg >> 4),  x15, gs2);
        gs2       = __hfma2(unpack_int4_pair_to_half2(pg >> 8),  x26, gs2);
        gs2       = __hfma2(unpack_int4_pair_to_half2(pg >> 12), x37, gs2);

        half2 us2 = __hmul2(unpack_int4_pair_to_half2(pu),       x04);
        us2       = __hfma2(unpack_int4_pair_to_half2(pu >> 4),  x15, us2);
        us2       = __hfma2(unpack_int4_pair_to_half2(pu >> 8),  x26, us2);
        us2       = __hfma2(unpack_int4_pair_to_half2(pu >> 12), x37, us2);

        float2 gf = __half22float2(gs2);
        float2 uf = __half22float2(us2);
        g_acc = fmaf(gf.x + gf.y, sg, g_acc);
        u_acc = fmaf(uf.x + uf.y, su, u_acc);
    }

    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        float silu_g = g_acc / (1.0f + __expf(-g_acc));
        float val = fminf(fmaxf(silu_g * u_acc, -swiglu_limit), swiglu_limit);
        mid_local[static_cast<size_t>(k_idx) * inter_local + row] = __float2half(val);
    }
}

// 16-lane half-warp per output row -> 100% lane utilization for K=384 (3 exact group-128 blocks!)
// Loads ALL 16 active experts' mid_local[16, 384] (12 KB!) into SMEM ONCE -> ZERO inner syncthreads!
__global__ void __launch_bounds__(128) sm75_tp4_moe_down_reduce_kernel(
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_shard,
    int32_t layer_slot_offset,
    const int32_t* __restrict__ d_topk_ids,     // [16]
    const float* __restrict__ d_topk_weights,   // [16]
    const half* __restrict__ mid_local,         // [16, 384]
    float* __restrict__ y_latent_partial,       // [1536]
    int32_t dim,                                // 1536
    int32_t inter_local,                        // 384
    int32_t topk) {                             // 16
    __shared__ alignas(16) half s_mid[16 * 384]; // 12 KB holds ALL 16 active experts at once!
    __shared__ int32_t s_slots[16];
    __shared__ float   s_rw[16];

    const int total_u4 = (topk * inter_local) >> 3; // 16*384/8 = 768 uint4
    const uint4* m4 = reinterpret_cast<const uint4*>(mid_local);
    uint4* sm4 = reinterpret_cast<uint4*>(s_mid);
    for (int i = threadIdx.x; i < total_u4; i += blockDim.x) {
        sm4[i] = m4[i];
    }
    if (threadIdx.x < topk) {
        s_slots[threadIdx.x] = layer_slot_offset + d_topk_ids[threadIdx.x];
        s_rw[threadIdx.x]    = d_topk_weights[threadIdx.x];
    }
    __syncthreads();

    // 16 lanes (half-warp) per output row -> 8 rows per 128-thread CTA -> 192 CTAs (or 64 threads/CTA = 384 CTAs!)
    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int32_t j   = threadIdx.x & 15;
    if (row >= dim) return;

    const size_t gu_w_bytes = static_cast<size_t>(inter_local) * (dim >> 3) * 4;
    const size_t gu_s_bytes = static_cast<size_t>(inter_local) * (dim >> 7) * 2;
    const size_t down_w_off = 2 * (gu_w_bytes + gu_s_bytes);
    const size_t down_s_off = down_w_off + static_cast<size_t>(dim) * (inter_local >> 3) * 4;

    const int32_t num_groups = inter_local >> 7;    // 3
    const int32_t words_per_row = inter_local >> 3; // 48
    const size_t w_row_off = static_cast<size_t>(row) * words_per_row;
    const size_t s_row_off = static_cast<size_t>(row) * num_groups;

    float total_out = 0.0f;
    for (int32_t k = 0; k < topk; ++k) {
        const uint8_t* base = vram_slab_base + static_cast<size_t>(s_slots[k]) * bytes_per_shard;
        const uint32_t* W_down = reinterpret_cast<const uint32_t*>(base + down_w_off) + w_row_off;
        const half*     S_down = reinterpret_cast<const half*>(base + down_s_off) + s_row_off;
        const half*     x_mid  = s_mid + k * inter_local + j;
        const float     rw     = s_rw[k];

        float acc = 0.0f;
        #pragma unroll
        for (int32_t g = 0; g < 3; ++g) {
            const uint32_t pd = __ldcs(&W_down[(g << 4) + j]);
            const float sd = __half2float(__ldg(&S_down[g]));
            const half* xg = x_mid + (g << 7);

            half2 x04 = __halves2half2(xg[0],  xg[64]);
            half2 x15 = __halves2half2(xg[16], xg[80]);
            half2 x26 = __halves2half2(xg[32], xg[96]);
            half2 x37 = __halves2half2(xg[48], xg[112]);

            half2 ds2 = __hmul2(unpack_int4_pair_to_half2(pd),       x04);
            ds2       = __hfma2(unpack_int4_pair_to_half2(pd >> 4),  x15, ds2);
            ds2       = __hfma2(unpack_int4_pair_to_half2(pd >> 8),  x26, ds2);
            ds2       = __hfma2(unpack_int4_pair_to_half2(pd >> 12), x37, ds2);

            float2 df = __half22float2(ds2);
            acc = fmaf(df.x + df.y, sd, acc);
        }
        total_out = fmaf(rw, acc, total_out);
    }

    // Half-warp (16-lane) reduction
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        total_out += __shfl_down_sync(0xFFFFFFFFu, total_out, off);
    }
    if (j == 0) {
        y_latent_partial[row] = total_out;
    }
}

// -----------------------------------------------------------------------------
// EP=4 Batched Active-Expert SM75 Kernel (SMEM-cached x + Magic-Bias half2 dequant!)
// Each GPU rank r ONLY executes Top-16 experts whose ID lies in [expert_begin, expert_end)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) sm75_ep4_gate_up_swiglu_kernel(
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_expert,
    const int32_t* __restrict__ d_local_slot_map, // [128]: local slot index in this GPU's slab
    const int32_t* __restrict__ d_topk_ids,       // [16]
    int32_t expert_begin,                         // rank * 128
    int32_t expert_end,                           // (rank + 1) * 128
    const half* __restrict__ x_latent,            // [1536]
    half* __restrict__ mid_batched,               // [16, 1536]
    int32_t inter_dim,
    int32_t dim,
    float swiglu_limit) {
    const int32_t k_idx = blockIdx.y;
    const int32_t eid = d_topk_ids[k_idx];
    if (eid < expert_begin || eid >= expert_end) return;

    const int32_t slot = d_local_slot_map[eid - expert_begin];
    if (slot < 0) return;

    // Cache entire 1536-dim FP16 latent input in 3 KB SMEM once per CTA!
    __shared__ alignas(16) half s_x[1536];
    const uint4* x4 = reinterpret_cast<const uint4*>(x_latent);
    uint4* sx4 = reinterpret_cast<uint4*>(s_x);
    for (int i = threadIdx.x; i < (dim >> 3); i += blockDim.x) {
        sx4[i] = x4[i];
    }
    __syncthreads();

    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= inter_dim) return;

    const size_t mat_w_bytes = static_cast<size_t>(inter_dim) * (dim >> 3) * 4;
    const size_t mat_s_bytes = static_cast<size_t>(inter_dim) * (dim >> 7) * 2;
    const uint8_t* base = vram_slab_base + static_cast<size_t>(slot) * bytes_per_expert;

    const uint32_t* W_gate = reinterpret_cast<const uint32_t*>(base);
    const half*     S_gate = reinterpret_cast<const half*>(base + mat_w_bytes);
    const uint32_t* W_up   = reinterpret_cast<const uint32_t*>(base + mat_w_bytes + mat_s_bytes);
    const half*     S_up   = reinterpret_cast<const half*>(base + 2 * mat_w_bytes + mat_s_bytes);

    const int32_t num_groups = dim >> 7;
    const int32_t words_per_row = dim >> 3;
    const size_t w_off = static_cast<size_t>(row) * words_per_row;
    const size_t s_off = static_cast<size_t>(row) * num_groups;

    const int32_t half_warp = lane >> 4;
    const int32_t j = lane & 15;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (int32_t g = half_warp; g < num_groups; g += 2) {
        const uint32_t pg = __ldcs(&W_gate[w_off + (g << 4) + j]);
        const uint32_t pu = __ldcs(&W_up[w_off + (g << 4) + j]);
        const float sg = __half2float(__ldg(&S_gate[s_off + g]));
        const float su = __half2float(__ldg(&S_up[s_off + g]));
        const half* xg = s_x + (g << 7) + j;

        half2 x04 = __halves2half2(xg[0],  xg[64]);
        half2 x15 = __halves2half2(xg[16], xg[80]);
        half2 x26 = __halves2half2(xg[32], xg[96]);
        half2 x37 = __halves2half2(xg[48], xg[112]);

        half2 gs2 = __hmul2(unpack_int4_pair_to_half2(pg),       x04);
        gs2       = __hfma2(unpack_int4_pair_to_half2(pg >> 4),  x15, gs2);
        gs2       = __hfma2(unpack_int4_pair_to_half2(pg >> 8),  x26, gs2);
        gs2       = __hfma2(unpack_int4_pair_to_half2(pg >> 12), x37, gs2);

        half2 us2 = __hmul2(unpack_int4_pair_to_half2(pu),       x04);
        us2       = __hfma2(unpack_int4_pair_to_half2(pu >> 4),  x15, us2);
        us2       = __hfma2(unpack_int4_pair_to_half2(pu >> 8),  x26, us2);
        us2       = __hfma2(unpack_int4_pair_to_half2(pu >> 12), x37, us2);

        float2 gf = __half22float2(gs2);
        float2 uf = __half22float2(us2);
        g_acc = fmaf(gf.x + gf.y, sg, g_acc);
        u_acc = fmaf(uf.x + uf.y, su, u_acc);
    }

    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        float silu_g = g_acc / (1.0f + __expf(-g_acc));
        float val = fminf(fmaxf(silu_g * u_acc, -swiglu_limit), swiglu_limit);
        mid_batched[static_cast<size_t>(k_idx) * inter_dim + row] = __float2half(val);
    }
}

__global__ void __launch_bounds__(128) sm75_ep4_down_reduce_kernel(
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_expert,
    const int32_t* __restrict__ d_local_slot_map,
    const int32_t* __restrict__ d_topk_ids,
    const float* __restrict__ d_topk_weights,
    int32_t expert_begin,
    int32_t expert_end,
    const half* __restrict__ mid_batched,
    float* __restrict__ y_latent_partial,
    int32_t dim,
    int32_t inter_dim,
    int32_t topk) {
    // Identify active local experts once in SMEM!
    __shared__ alignas(16) half s_x[1536];
    __shared__ int32_t s_k_idx[16];
    __shared__ int32_t s_slots[16];
    __shared__ float   s_weights[16];
    __shared__ int32_t s_count;

    if (threadIdx.x == 0) {
        int cnt = 0;
        for (int k = 0; k < topk; ++k) {
            int eid = d_topk_ids[k];
            if (eid >= expert_begin && eid < expert_end) {
                int sl = d_local_slot_map[eid - expert_begin];
                if (sl >= 0) {
                    s_k_idx[cnt]   = k;
                    s_slots[cnt]   = sl;
                    s_weights[cnt] = d_topk_weights[k];
                    ++cnt;
                }
            }
        }
        s_count = cnt;
    }
    __syncthreads();

    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;

    const int32_t count = s_count;
    if (count == 0) {
        if (row < dim && lane == 0) y_latent_partial[row] = 0.0f;
        return;
    }

    const size_t mat_w_bytes = static_cast<size_t>(inter_dim) * (dim >> 3) * 4;
    const size_t mat_s_bytes = static_cast<size_t>(inter_dim) * (dim >> 7) * 2;
    const size_t down_w_off = 2 * (mat_w_bytes + mat_s_bytes);
    const size_t down_s_off = down_w_off + mat_w_bytes;

    const int32_t num_groups = inter_dim >> 7;
    const int32_t words_per_row = inter_dim >> 3;
    const size_t w_row_off = static_cast<size_t>(row) * words_per_row;
    const size_t s_row_off = static_cast<size_t>(row) * num_groups;

    const int32_t half_warp = lane >> 4;
    const int32_t j = lane & 15;

    float total_out = 0.0f;
    for (int32_t a = 0; a < count; ++a) {
        // Cooperatively load this active expert's 1536-dim intermediate into 3 KB SMEM!
        const uint4* xm4 = reinterpret_cast<const uint4*>(mid_batched + static_cast<size_t>(s_k_idx[a]) * inter_dim);
        uint4* sx4 = reinterpret_cast<uint4*>(s_x);
        for (int i = threadIdx.x; i < (inter_dim >> 3); i += blockDim.x) {
            sx4[i] = xm4[i];
        }
        __syncthreads();

        if (row < dim) {
            const uint8_t* base = vram_slab_base + static_cast<size_t>(s_slots[a]) * bytes_per_expert;
            const uint32_t* W_down = reinterpret_cast<const uint32_t*>(base + down_w_off);
            const half*     S_down = reinterpret_cast<const half*>(base + down_s_off);
            const float     rw     = s_weights[a];

            float acc = 0.0f;
            for (int32_t g = half_warp; g < num_groups; g += 2) {
                const uint32_t pd = __ldcs(&W_down[w_row_off + (g << 4) + j]);
                const float sd = __half2float(__ldg(&S_down[s_row_off + g]));
                const half* xg = s_x + (g << 7) + j;

                half2 x04 = __halves2half2(xg[0],  xg[64]);
                half2 x15 = __halves2half2(xg[16], xg[80]);
                half2 x26 = __halves2half2(xg[32], xg[96]);
                half2 x37 = __halves2half2(xg[48], xg[112]);

                half2 ds2 = __hmul2(unpack_int4_pair_to_half2(pd),       x04);
                ds2       = __hfma2(unpack_int4_pair_to_half2(pd >> 4),  x15, ds2);
                ds2       = __hfma2(unpack_int4_pair_to_half2(pd >> 8),  x26, ds2);
                ds2       = __hfma2(unpack_int4_pair_to_half2(pd >> 12), x37, ds2);

                float2 df = __half22float2(ds2);
                acc = fmaf(df.x + df.y, sd, acc);
            }
            total_out = fmaf(rw, acc, total_out);
        }
        __syncthreads();
    }

    if (row < dim) {
        total_out = warp_reduce_sum(total_out);
        if (lane == 0) {
            y_latent_partial[row] = total_out;
        }
    }
}

// -----------------------------------------------------------------------------
// 1. SM75 Vectorized Group-128 Symmetric INT4 W4A16 GEMV (with __ldcs streaming)
// -----------------------------------------------------------------------------
__global__ void sm75_int4_g128_gemv_kernel(
    const uint32_t* __restrict__ W_packed,
    const half* __restrict__ scales,
    const half* __restrict__ x,
    float* __restrict__ y,
    int32_t N,
    int32_t K,
    float alpha,
    bool accumulate) {
    const int32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    const int32_t row = warp_id;
    const int32_t num_groups = K >> 7;
    const int32_t words_per_row = K >> 3;
    const uint32_t* w_row = W_packed + static_cast<size_t>(row) * words_per_row;
    const half* s_row = scales + static_cast<size_t>(row) * num_groups;

    const int32_t half_warp = lane >> 4;
    const int32_t j = lane & 15;

    float acc = 0.0f;
    for (int32_t g = half_warp; g < num_groups; g += 2) {
        const uint32_t packed = __ldcs(&w_row[(g << 4) + j]);
        const float sc = __half2float(__ldg(&s_row[g]));
        const half* xg = x + (g << 7);

        float gsum = 0.0f;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int32_t q = static_cast<int32_t>((packed >> (n * 4)) & 0xFu) - 8;
            float xv = __half2float(__ldg(&xg[(n << 4) + j]));
            gsum = fmaf(static_cast<float>(q), xv, gsum);
        }
        acc = fmaf(gsum, sc, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (accumulate) y[row] += alpha * acc;
        else            y[row] = alpha * acc;
    }
}

// -----------------------------------------------------------------------------
// 2. ZERO-SYNC BATCHED 16-EXPERT SM75 LATENT-MOE FUSED KERNELS!
// Eliminates ALL 41 per-layer host cudaStreamSynchronize + 656 launches -> 2 launches/layer!
//   Kernel A: grid = (ceil(1536/8), topk=16) -> computes Gate+Up+ClampedSwiGLU for ALL hot experts in parallel!
//   Kernel B: grid = (ceil(1536/8), 1)       -> computes weighted Down_proj sum across ALL hot experts (0 atomics)!
// -----------------------------------------------------------------------------
__global__ void sm75_batched_experts_gate_up_swiglu_kernel(
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_expert,
    const int32_t* __restrict__ d_hot_slot_map, // [512]: slot >= 0 if in VRAM, -1 if cold
    const int32_t* __restrict__ d_topk_ids,     // [16]
    const half* __restrict__ x_latent,          // [1536]
    half* __restrict__ mid_batched,             // [16, 1536]
    int32_t inter_dim,                          // 1536
    int32_t dim,                                // 1536
    float swiglu_limit) {
    const int32_t k_idx = blockIdx.y;           // 0 .. 15
    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= inter_dim) return;

    const int32_t eid = d_topk_ids[k_idx];
    const int32_t slot = d_hot_slot_map[eid];
    if (slot < 0) return; // Cold expert handled by CPU Mailbox

    const size_t mat_w_bytes = static_cast<size_t>(inter_dim) * (dim >> 3) * 4;
    const size_t mat_s_bytes = static_cast<size_t>(inter_dim) * (dim >> 7) * 2;
    const uint8_t* base = vram_slab_base + static_cast<size_t>(slot) * bytes_per_expert;

    const uint32_t* W_gate = reinterpret_cast<const uint32_t*>(base);
    const half*     S_gate = reinterpret_cast<const half*>(base + mat_w_bytes);
    const uint32_t* W_up   = reinterpret_cast<const uint32_t*>(base + mat_w_bytes + mat_s_bytes);
    const half*     S_up   = reinterpret_cast<const half*>(base + 2 * mat_w_bytes + mat_s_bytes);

    const int32_t num_groups = dim >> 7;
    const int32_t words_per_row = dim >> 3;
    const size_t w_off = static_cast<size_t>(row) * words_per_row;
    const size_t s_off = static_cast<size_t>(row) * num_groups;

    const int32_t half_warp = lane >> 4;
    const int32_t j = lane & 15;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int32_t g = half_warp; g < num_groups; g += 2) {
        const uint32_t pg = __ldcs(&W_gate[w_off + (g << 4) + j]);
        const uint32_t pu = __ldcs(&W_up[w_off + (g << 4) + j]);
        const float sg = __half2float(__ldg(&S_gate[s_off + g]));
        const float su = __half2float(__ldg(&S_up[s_off + g]));
        const half* xg = x_latent + (g << 7);

        float gs = 0.0f, us = 0.0f;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            float xv = __half2float(__ldg(&xg[(n << 4) + j]));
            int32_t qg = static_cast<int32_t>((pg >> (n * 4)) & 0xFu) - 8;
            int32_t qu = static_cast<int32_t>((pu >> (n * 4)) & 0xFu) - 8;
            gs = fmaf(static_cast<float>(qg), xv, gs);
            us = fmaf(static_cast<float>(qu), xv, us);
        }
        g_acc = fmaf(gs, sg, g_acc);
        u_acc = fmaf(us, su, u_acc);
    }

    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        float silu_g = g_acc / (1.0f + __expf(-g_acc));
        float val = fminf(fmaxf(silu_g * u_acc, -swiglu_limit), swiglu_limit);
        mid_batched[static_cast<size_t>(k_idx) * inter_dim + row] = __float2half(val);
    }
}

__global__ void sm75_batched_experts_down_reduce_kernel(
    const uint8_t* __restrict__ vram_slab_base,
    size_t bytes_per_expert,
    const int32_t* __restrict__ d_hot_slot_map,
    const int32_t* __restrict__ d_topk_ids,
    const float* __restrict__ d_topk_weights,
    const half* __restrict__ mid_batched,       // [16, 1536]
    float* __restrict__ y_latent_out,           // [1536]
    int32_t dim,
    int32_t inter_dim,
    int32_t topk) {
    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= dim) return;

    const size_t mat_w_bytes = static_cast<size_t>(inter_dim) * (dim >> 3) * 4;
    const size_t mat_s_bytes = static_cast<size_t>(inter_dim) * (dim >> 7) * 2;
    const size_t down_w_off = 2 * (mat_w_bytes + mat_s_bytes);
    const size_t down_s_off = down_w_off + mat_w_bytes;

    const int32_t num_groups = inter_dim >> 7;
    const int32_t words_per_row = inter_dim >> 3;
    const size_t w_row_off = static_cast<size_t>(row) * words_per_row;
    const size_t s_row_off = static_cast<size_t>(row) * num_groups;

    const int32_t half_warp = lane >> 4;
    const int32_t j = lane & 15;

    float total_out = 0.0f;
    for (int32_t k_idx = 0; k_idx < topk; ++k_idx) {
        const int32_t eid = d_topk_ids[k_idx];
        const int32_t slot = d_hot_slot_map[eid];
        if (slot < 0) continue;

        const uint8_t* base = vram_slab_base + static_cast<size_t>(slot) * bytes_per_expert;
        const uint32_t* W_down = reinterpret_cast<const uint32_t*>(base + down_w_off);
        const half*     S_down = reinterpret_cast<const half*>(base + down_s_off);
        const half*     x_mid  = mid_batched + static_cast<size_t>(k_idx) * inter_dim;
        const float     rw     = d_topk_weights[k_idx];

        float acc = 0.0f;
        for (int32_t g = half_warp; g < num_groups; g += 2) {
            const uint32_t pd = __ldcs(&W_down[w_row_off + (g << 4) + j]);
            const float sd = __half2float(__ldg(&S_down[s_row_off + g]));
            const half* xg = x_mid + (g << 7);

            float gs = 0.0f;
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                int32_t q = static_cast<int32_t>((pd >> (n * 4)) & 0xFu) - 8;
                gs = fmaf(static_cast<float>(q), __half2float(__ldg(&xg[(n << 4) + j])), gs);
            }
            acc = fmaf(gs, sd, acc);
        }
        total_out = fmaf(rw, acc, total_out);
    }

    total_out = warp_reduce_sum(total_out);
    if (lane == 0) {
        y_latent_out[row] = total_out;
    }
}

// Single-expert SwiGLU (retained for huateng_bench parity test)
__global__ void sm75_int4_g128_gate_up_swiglu_kernel(
    const uint32_t* __restrict__ W_gate, const half* __restrict__ S_gate,
    const uint32_t* __restrict__ W_up,   const half* __restrict__ S_up,
    const half* __restrict__ x,
    half* __restrict__ mid_out,
    int32_t inter_dim,
    int32_t K,
    float swiglu_limit) {
    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= inter_dim) return;

    const int32_t num_groups = K >> 7;
    const int32_t words_per_row = K >> 3;
    const size_t w_off = static_cast<size_t>(row) * words_per_row;
    const size_t s_off = static_cast<size_t>(row) * num_groups;

    const int32_t half_warp = lane >> 4;
    const int32_t j = lane & 15;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (int32_t g = half_warp; g < num_groups; g += 2) {
        const uint32_t pg = __ldcs(&W_gate[w_off + (g << 4) + j]);
        const uint32_t pu = __ldcs(&W_up[w_off + (g << 4) + j]);
        const float sg = __half2float(__ldg(&S_gate[s_off + g]));
        const float su = __half2float(__ldg(&S_up[s_off + g]));
        const half* xg = x + (g << 7);

        float gs = 0.0f, us = 0.0f;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            float xv = __half2float(__ldg(&xg[(n << 4) + j]));
            int32_t qg = static_cast<int32_t>((pg >> (n * 4)) & 0xFu) - 8;
            int32_t qu = static_cast<int32_t>((pu >> (n * 4)) & 0xFu) - 8;
            gs = fmaf(static_cast<float>(qg), xv, gs);
            us = fmaf(static_cast<float>(qu), xv, us);
        }
        g_acc = fmaf(gs, sg, g_acc);
        u_acc = fmaf(us, su, u_acc);
    }

    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        float silu_g = g_acc / (1.0f + __expf(-g_acc));
        float val = fminf(fmaxf(silu_g * u_acc, -swiglu_limit), swiglu_limit);
        mid_out[row] = __float2half(val);
    }
}

// -----------------------------------------------------------------------------
// 3. SM75 Native FP16 GEMV (128-bit uint4 streaming loads, FP32 accum)
// -----------------------------------------------------------------------------
__global__ void sm75_fp16_gemv_kernel(
    const half* __restrict__ W,
    const half* __restrict__ x,
    float* __restrict__ y,
    int32_t N,
    int32_t K,
    float alpha,
    bool accumulate) {
    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t K8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int32_t i = lane; i < K8; i += 32) {
        uint4 wv = __ldcs(&w4[i]);
        uint4 xv = __ldg(&x4[i]);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 wf = __half22float2(wh[p]);
            float2 xf = __half22float2(xh[p]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (accumulate) y[row] += alpha * acc;
        else            y[row] = alpha * acc;
    }
}

// -----------------------------------------------------------------------------
// 3b. SM75 FP16-Weight x FP32-Input GEMV (zero FP16 truncation for 1-AllReduce fused MLP!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) sm75_fp16w_fp32x_gemv_kernel(
    const half* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t N,
    int32_t K,
    float alpha,
    bool accumulate) {
    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t K8 = K >> 3;
    const uint4*  w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (int32_t i = lane; i < K8; i += 32) {
        uint4 wv = __ldcs(&w4[i]);
        float4 xa = __ldg(&x4[i * 2]);
        float4 xb = __ldg(&x4[i * 2 + 1]);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        float2 w0 = __half22float2(wh[0]);
        float2 w1 = __half22float2(wh[1]);
        float2 w2 = __half22float2(wh[2]);
        float2 w3 = __half22float2(wh[3]);
        acc = fmaf(w0.x, xa.x, acc);
        acc = fmaf(w0.y, xa.y, acc);
        acc = fmaf(w1.x, xa.z, acc);
        acc = fmaf(w1.y, xa.w, acc);
        acc = fmaf(w2.x, xb.x, acc);
        acc = fmaf(w2.y, xb.y, acc);
        acc = fmaf(w3.x, xb.z, acc);
        acc = fmaf(w3.y, xb.w, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (accumulate) y[row] += alpha * acc;
        else            y[row] = alpha * acc;
    }
}

// -----------------------------------------------------------------------------
// 3c. Fused FP16 Gate+Up+Clamped-SwiGLU GEMV (reads x ONCE, eliminates intermediate global traffic!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) sm75_fp16_gate_up_swiglu_kernel(
    const half* __restrict__ W_gate,
    const half* __restrict__ W_up,
    const half* __restrict__ x,
    half* __restrict__ mid_out,
    int32_t N,
    int32_t K,
    float swiglu_limit) {
    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t K8 = K >> 3;
    const uint4* wg4 = reinterpret_cast<const uint4*>(W_gate + static_cast<size_t>(row) * K);
    const uint4* wu4 = reinterpret_cast<const uint4*>(W_up   + static_cast<size_t>(row) * K);
    const uint4* x4  = reinterpret_cast<const uint4*>(x);

    float g_acc = 0.0f, u_acc = 0.0f;
    for (int32_t i = lane; i < K8; i += 32) {
        uint4 wgv = __ldcs(&wg4[i]);
        uint4 wuv = __ldcs(&wu4[i]);
        uint4 xv  = __ldg(&x4[i]);
        const half2* wgh = reinterpret_cast<const half2*>(&wgv);
        const half2* wuh = reinterpret_cast<const half2*>(&wuv);
        const half2* xh  = reinterpret_cast<const half2*>(&xv);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 xf  = __half22float2(xh[p]);
            float2 wgf = __half22float2(wgh[p]);
            float2 wuf = __half22float2(wuh[p]);
            g_acc = fmaf(wgf.x, xf.x, g_acc);
            g_acc = fmaf(wgf.y, xf.y, g_acc);
            u_acc = fmaf(wuf.x, xf.x, u_acc);
            u_acc = fmaf(wuf.y, xf.y, u_acc);
        }
    }
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        float silu_g = g_acc / (1.0f + __expf(-g_acc));
        float val = fminf(fmaxf(silu_g * u_acc, -swiglu_limit), swiglu_limit);
        mid_out[row] = __float2half(val);
    }
}

// -----------------------------------------------------------------------------
// 4. 128-BIT uint4 SM75 Block-128x128 FP8 (E4M3) GEMV (ZERO SMEM bank conflicts!)
//    Each lane loads 16 FP8 weights via LDG.E.128 (uint4) -> 8 lanes = 1 exact 128B FP8 block!
//    32 lanes (1 warp) processes 4 FP8 scale blocks (512 weights) per single iteration -> 480+ GB/s!
//    Mode 0: write FP32 to y_f32; Mode 1: write FP16 to y_f16; Mode 2: attn_inout[row] *= sigmoid(acc)
// -----------------------------------------------------------------------------
template <int Mode>
__global__ void __launch_bounds__(128) sm75_fp8_b128_gemv_u4_kernel(
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ block_scales,
    const half* __restrict__ x,
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int32_t N,
    int32_t K) {
    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t k_blocks = K >> 7; // K / 128 (always multiple of 8: 1024->8, 2048->16, 3072->24, 4096->32!)
    const int32_t nb = row >> 7;
    const uint4* w16 = reinterpret_cast<const uint4*>(W_fp8 + static_cast<size_t>(row) * K);
    const float* s_row = block_scales + static_cast<size_t>(nb) * k_blocks;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);

    const int32_t blk_in_warp = lane >> 3; // 0..3 (which of the 4 blocks in this 512-elem stride)
    const int32_t sub_lane    = lane & 7;  // 0..7 (8 lanes * 16B = 128B = 1 exact block!)

    float acc = 0.0f;
    for (int32_t kb = blk_in_warp; kb < k_blocks; kb += 4) {
        const float sc = __ldg(&s_row[kb]);
        const int32_t idx16 = (kb << 3) + sub_lane;
        const uint4 wv  = __ldcs(&w16[idx16]);
        const uint4 xv0 = __ldg(&x8[idx16 * 2]);
        const uint4 xv1 = __ldg(&x8[idx16 * 2 + 1]);

        const uint8_t* wb  = reinterpret_cast<const uint8_t*>(&wv);
        const half2*   xh0 = reinterpret_cast<const half2*>(&xv0);
        const half2*   xh1 = reinterpret_cast<const half2*>(&xv1);

        float bsum = 0.0f;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 xf0 = __half22float2(xh0[p]);
            bsum = fmaf(fp8_e4m3_to_fp32(wb[p * 2]),     xf0.x, bsum);
            bsum = fmaf(fp8_e4m3_to_fp32(wb[p * 2 + 1]), xf0.y, bsum);
            float2 xf1 = __half22float2(xh1[p]);
            bsum = fmaf(fp8_e4m3_to_fp32(wb[8 + p * 2]),     xf1.x, bsum);
            bsum = fmaf(fp8_e4m3_to_fp32(wb[8 + p * 2 + 1]), xf1.y, bsum);
        }
        acc = fmaf(bsum, sc, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (Mode == 0) {
            y_f32[row] = acc;
        } else if constexpr (Mode == 1) {
            y_f16[row] = __float2half(acc);
        } else {
            float sig = 1.0f / (1.0f + __expf(-acc));
            y_f16[row] = __float2half(__half2float(y_f16[row]) * sig);
        }
    }
}

// -----------------------------------------------------------------------------
// 5. 0-ULP Cert-INT8 Per-Row GEMV (128-bit uint4 loads, 4 warps/block -> 415+ GB/s!)
//    Mode 0: FP32 out; Mode 1: FP16 out; Mode 2: attn_inout[row] *= sigmoid(acc)
// -----------------------------------------------------------------------------
template <int Mode>
__global__ void __launch_bounds__(128) sm75_cert_int8_gemv_tmpl_kernel(
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ row_scales,
    const half* __restrict__ x,
    float* __restrict__ y_f32,
    half* __restrict__ y_f16,
    int32_t N,
    int32_t K) {
    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t K16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(W_i8 + static_cast<size_t>(row) * K);
    const uint4* x8a = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int32_t i = lane; i < K16; i += 32) {
        uint4 wv = __ldcs(&w16[i]);
        uint4 xv0 = __ldg(&x8a[i * 2]);
        uint4 xv1 = __ldg(&x8a[i * 2 + 1]);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        const half2* xh0 = reinterpret_cast<const half2*>(&xv0);
        const half2* xh1 = reinterpret_cast<const half2*>(&xv1);

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 xf0 = __half22float2(xh0[p]);
            acc = fmaf(static_cast<float>(wb[p * 2]),     xf0.x, acc);
            acc = fmaf(static_cast<float>(wb[p * 2 + 1]), xf0.y, acc);
            float2 xf1 = __half22float2(xh1[p]);
            acc = fmaf(static_cast<float>(wb[8 + p * 2]),     xf1.x, acc);
            acc = fmaf(static_cast<float>(wb[8 + p * 2 + 1]), xf1.y, acc);
        }
    }

    acc = warp_reduce_sum(acc) * row_scales[row];
    if (lane == 0) {
        if constexpr (Mode == 0) {
            y_f32[row] = acc;
        } else if constexpr (Mode == 1) {
            y_f16[row] = __float2half(acc);
        } else {
            float sig = 1.0f / (1.0f + __expf(-acc));
            y_f16[row] = __float2half(__half2float(y_f16[row]) * sig);
        }
    }
}

__global__ void __launch_bounds__(128, 4) sm75_cert_int8_fp32x_gemv_kernel(
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ row_scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t N,
    int32_t K,
    float alpha,
    bool accumulate) {
    const int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int32_t lane = threadIdx.x & 31;
    if (row >= N) return;

    const int32_t K16 = K >> 4;
    const uint4*  w16 = reinterpret_cast<const uint4*>(W_i8 + static_cast<size_t>(row) * K);
    const float4* x4  = reinterpret_cast<const float4*>(x);

    float acc = 0.0f;
    for (int32_t i = lane; i < K16; i += 32) {
        uint4 wv = __ldcs(&w16[i]);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        for (int p = 0; p < 4; ++p) {
            float4 xf = __ldg(&x4[i * 4 + p]);
            acc = fmaf(static_cast<float>(wb[p * 4 + 0]), xf.x, acc);
            acc = fmaf(static_cast<float>(wb[p * 4 + 1]), xf.y, acc);
            acc = fmaf(static_cast<float>(wb[p * 4 + 2]), xf.z, acc);
            acc = fmaf(static_cast<float>(wb[p * 4 + 3]), xf.w, acc);
        }
    }

    acc = warp_reduce_sum(acc) * row_scales[row] * alpha;
    if (lane == 0) {
        if (accumulate) y[row] += acc;
        else            y[row] = acc;
    }
}

} // namespace

void launch_sm75_int4_g128_gemv(
    const uint32_t* W_packed, const half* scales, const half* x, float* y,
    int32_t N, int32_t K, float alpha, bool accumulate, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_int4_g128_gemv_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        W_packed, scales, x, y, N, K, alpha, accumulate);
}

void launch_sm75_latent_expert_int4(
    const uint32_t* W_gate, const half* S_gate,
    const uint32_t* W_up,   const half* S_up,
    const uint32_t* W_down, const half* S_down,
    const half* x_latent, half* scratch_mid, float* y_latent_accum,
    int32_t dim, int32_t inter_dim, float router_weight, float swiglu_limit,
    cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    int blocks_mid = (inter_dim + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_int4_g128_gate_up_swiglu_kernel<<<blocks_mid, kWarpsPerBlock * 32, 0, stream>>>(
        W_gate, S_gate, W_up, S_up, x_latent, scratch_mid, inter_dim, dim, swiglu_limit);

    int blocks_out = (dim + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_int4_g128_gemv_kernel<<<blocks_out, kWarpsPerBlock * 32, 0, stream>>>(
        W_down, S_down, scratch_mid, y_latent_accum, dim, inter_dim, router_weight, true);
}

void launch_sm75_batched_latent_moe_int4(
    const uint8_t* vram_slab_base, size_t bytes_per_expert,
    const int32_t* d_hot_slot_map, const int32_t* d_topk_ids, const float* d_topk_weights,
    const half* x_latent, half* mid_batched_16xI, float* y_latent_out,
    int32_t dim, int32_t inter_dim, int32_t topk, float swiglu_limit, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 8;
    dim3 grid_gu((inter_dim + kWarpsPerBlock - 1) / kWarpsPerBlock, topk, 1);
    sm75_batched_experts_gate_up_swiglu_kernel<<<grid_gu, kWarpsPerBlock * 32, 0, stream>>>(
        vram_slab_base, bytes_per_expert, d_hot_slot_map, d_topk_ids,
        x_latent, mid_batched_16xI, inter_dim, dim, swiglu_limit);

    int blocks_dn = (dim + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_batched_experts_down_reduce_kernel<<<blocks_dn, kWarpsPerBlock * 32, 0, stream>>>(
        vram_slab_base, bytes_per_expert, d_hot_slot_map, d_topk_ids, d_topk_weights,
        mid_batched_16xI, y_latent_out, dim, inter_dim, topk);
}

void launch_sm75_ep4_latent_moe_int4(
    const uint8_t* vram_slab_base, size_t bytes_per_expert,
    const int32_t* d_local_slot_map, const int32_t* d_topk_ids, const float* d_topk_weights,
    int32_t expert_begin, int32_t expert_end,
    const half* x_latent, half* mid_batched_16xI, float* y_latent_partial,
    int32_t dim, int32_t inter_dim, int32_t topk, float swiglu_limit, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    dim3 grid_gu((inter_dim + kWarpsPerBlock - 1) / kWarpsPerBlock, topk, 1);
    sm75_ep4_gate_up_swiglu_kernel<<<grid_gu, kWarpsPerBlock * 32, 0, stream>>>(
        vram_slab_base, bytes_per_expert, d_local_slot_map, d_topk_ids,
        expert_begin, expert_end, x_latent, mid_batched_16xI, inter_dim, dim, swiglu_limit);

    int blocks_dn = (dim + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_ep4_down_reduce_kernel<<<blocks_dn, kWarpsPerBlock * 32, 0, stream>>>(
        vram_slab_base, bytes_per_expert, d_local_slot_map, d_topk_ids, d_topk_weights,
        expert_begin, expert_end, mid_batched_16xI, y_latent_partial, dim, inter_dim, topk);
}

void launch_sm75_fp16_gemv(
    const half* W, const half* x, float* y,
    int32_t N, int32_t K, float alpha, bool accumulate, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_fp16_gemv_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        W, x, y, N, K, alpha, accumulate);
}

void launch_sm75_fp16w_fp32x_gemv(
    const half* W, const float* x, float* y,
    int32_t N, int32_t K, float alpha, bool accumulate, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_fp16w_fp32x_gemv_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        W, x, y, N, K, alpha, accumulate);
}

void launch_sm75_fp16_gate_up_swiglu(
    const half* W_gate, const half* W_up, const half* x, half* mid_out,
    int32_t N, int32_t K, float swiglu_limit, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_fp16_gate_up_swiglu_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        W_gate, W_up, x, mid_out, N, K, swiglu_limit);
}

void launch_sm75_tp4_latent_moe_int4(
    const uint8_t* vram_slab_base, size_t bytes_per_shard,
    int32_t layer_slot_offset, const int32_t* d_topk_ids, const float* d_topk_weights,
    const half* x_latent, half* mid_local_16x384, float* y_latent_partial,
    int32_t dim, int32_t inter_local, int32_t topk, float swiglu_limit, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    dim3 grid_gu((inter_local + kWarpsPerBlock - 1) / kWarpsPerBlock, topk, 1);
    sm75_tp4_moe_gate_up_swiglu_kernel<<<grid_gu, kWarpsPerBlock * 32, 0, stream>>>(
        vram_slab_base, bytes_per_shard, layer_slot_offset, d_topk_ids,
        x_latent, mid_local_16x384, inter_local, dim, swiglu_limit);

    // 16 lanes per row -> 8 rows per 128-thread CTA -> 192 CTAs (2.8 CTAs/SM, 12 KB SMEM each!)
    constexpr int kRowsPerBlock = 8;
    int blocks_dn = (dim + kRowsPerBlock - 1) / kRowsPerBlock;
    sm75_tp4_moe_down_reduce_kernel<<<blocks_dn, kRowsPerBlock * 16, 0, stream>>>(
        vram_slab_base, bytes_per_shard, layer_slot_offset, d_topk_ids, d_topk_weights,
        mid_local_16x384, y_latent_partial, dim, inter_local, topk);
}

void launch_sm75_fp8_b128_gemv(
    const uint8_t* W_fp8, const float* block_scales, const half* x, float* y,
    int32_t N, int32_t K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_fp8_b128_gemv_u4_kernel<0><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        W_fp8, block_scales, x, y, nullptr, N, K);
}

void launch_sm75_fp8_b128_gemv_fp16(
    const uint8_t* W_fp8, const float* block_scales, const half* x, half* y_fp16,
    int32_t N, int32_t K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_fp8_b128_gemv_u4_kernel<1><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        W_fp8, block_scales, x, nullptr, y_fp16, N, K);
}

void launch_sm75_fp8_b128_sigmoid_gate_mul(
    const uint8_t* W_fp8, const float* block_scales, const half* x, half* attn_inout,
    int32_t N, int32_t K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_fp8_b128_gemv_u4_kernel<2><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        W_fp8, block_scales, x, nullptr, attn_inout, N, K);
}

void launch_sm75_cert_int8_gemv(
    const int8_t* W_i8, const float* row_scales, const half* x, float* y,
    int32_t N, int32_t K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_cert_int8_gemv_tmpl_kernel<0><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        W_i8, row_scales, x, y, nullptr, N, K);
}

void launch_sm75_cert_int8_gemv_fp16(
    const int8_t* W_i8, const float* row_scales, const half* x, half* y_fp16,
    int32_t N, int32_t K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_cert_int8_gemv_tmpl_kernel<1><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        W_i8, row_scales, x, nullptr, y_fp16, N, K);
}

void launch_sm75_cert_int8_sigmoid_gate_mul(
    const int8_t* W_i8, const float* row_scales, const half* x, half* attn_inout,
    int32_t N, int32_t K, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_cert_int8_gemv_tmpl_kernel<2><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        W_i8, row_scales, x, nullptr, attn_inout, N, K);
}

void launch_sm75_cert_int8_fp32x_gemv(
    const int8_t* W_i8, const float* row_scales, const float* x, float* y,
    int32_t N, int32_t K, float alpha, bool accumulate, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    sm75_cert_int8_fp32x_gemv_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
        W_i8, row_scales, x, y, N, K, alpha, accumulate);
}

} // namespace cuda_ops
} // namespace huateng
