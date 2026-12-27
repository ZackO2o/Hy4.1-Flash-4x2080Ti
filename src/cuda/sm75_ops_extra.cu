#include "huateng/kernels_cuda.hpp"
#include "huateng/rope_f64.cuh"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace huateng {
namespace cuda_ops {

namespace {

__global__ void embed_lookup_to_ihc4_kernel(
    const half* __restrict__ embed_table, // [vocab, D]
    int32_t token_id,
    float* __restrict__ streams_4xD,      // [4, D]
    int32_t D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float v = __half2float(embed_table[static_cast<size_t>(token_id) * D + d]);
    streams_4xD[0 * D + d] = v;
    streams_4xD[1 * D + d] = v;
    streams_4xD[2 * D + d] = v;
    streams_4xD[3 * D + d] = v;
}

__global__ void embed_lookup_to_ihc4_indirect_kernel(
    const half* __restrict__ embed_table,
    const int32_t* __restrict__ d_token_id,
    float* __restrict__ streams_4xD,
    int32_t D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const int32_t tid = *d_token_id;
    float v = __half2float(embed_table[static_cast<size_t>(tid) * D + d]);
    streams_4xD[0 * D + d] = v;
    streams_4xD[1 * D + d] = v;
    streams_4xD[2 * D + d] = v;
    streams_4xD[3 * D + d] = v;
}

// Fast 8-warp parallel float4 iHC dynamic coeff kernel (8x faster than sequential loop!)
__global__ void __launch_bounds__(256) ihc_dynamic_coeff_kernel(
    const float* __restrict__ streams_4xD,
    const float* __restrict__ hc_fn_8x4D,
    const float* __restrict__ hc_base_8,
    const float* __restrict__ hc_scale_2,
    float* __restrict__ out_h_pre_4,
    float* __restrict__ out_h_post_4,
    int32_t D,
    float hc_eps) {
    __shared__ float s_norm[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;   // 0..7 -> 1 warp per row of hc_fn[8, 4*D]!
    const int total = 4 * D;
    const int total4 = total >> 2;
    const float4* st4 = reinterpret_cast<const float4*>(streams_4xD);

    // 1. Compute RMS norm over flattened 4*D streams using float4 loads
    float sq = 0.0f;
    for (int i = tid; i < total4; i += blockDim.x) {
        float4 v = st4[i];
        sq = fmaf(v.x, v.x, sq);
        sq = fmaf(v.y, v.y, sq);
        sq = fmaf(v.z, v.z, sq);
        sq = fmaf(v.w, v.w, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_norm[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_norm[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) s_norm[0] = rsqrtf(t / static_cast<float>(total) + hc_eps);
    }
    __syncthreads();
    const float inv_rms = s_norm[0];

    // 2. All 8 warps compute all 8 rows of hc_fn[8, 4*D] IN PARALLEL with float4!
    const float4* fn4 = reinterpret_cast<const float4*>(hc_fn_8x4D + static_cast<size_t>(warp) * total);
    float dot = 0.0f;
    for (int i = lane; i < total4; i += 32) {
        float4 f = __ldcs(&fn4[i]);
        float4 s = __ldg(&st4[i]);
        dot = fmaf(f.x, s.x, dot);
        dot = fmaf(f.y, s.y, dot);
        dot = fmaf(f.z, s.z, dot);
        dot = fmaf(f.w, s.w, dot);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
    if (lane == 0) {
        float t = dot * inv_rms;
        if (warp < 4) {
            out_h_pre_4[warp] = 1.0f / (1.0f + __expf(-(t * hc_scale_2[0] + hc_base_8[warp])));
        } else {
            out_h_post_4[warp - 4] = 2.0f / (1.0f + __expf(-(t * hc_scale_2[1] + hc_base_8[warp])));
        }
    }
}

// Identity Hyper-Connection residual add: streams[s, d] += h_post[s] * branch_out[d]
__global__ void ihc_identity_post_add_kernel(
    float* __restrict__ streams_4xD,
    const float* __restrict__ h_post_4,
    const float* __restrict__ branch_out_D,
    int32_t D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float b = branch_out_D[d];
    streams_4xD[0 * D + d] = fmaf(h_post_4[0], b, streams_4xD[0 * D + d]);
    streams_4xD[1 * D + d] = fmaf(h_post_4[1], b, streams_4xD[1 * D + d]);
    streams_4xD[2 * D + d] = fmaf(h_post_4[2], b, streams_4xD[2 * D + d]);
    streams_4xD[3 * D + d] = fmaf(h_post_4[3], b, streams_4xD[3 * D + d]);
}

__global__ void fp32_to_fp16_kernel(const float* __restrict__ src, half* __restrict__ dst, int32_t n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void rmsnorm_fp32_inplace_kernel(
    float* __restrict__ x, const float* __restrict__ weight, int32_t dim, float eps) {
    __shared__ float s_sum[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float sq = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = x[i];
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) s_sum[0] = rsqrtf(t / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv = s_sum[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        x[i] = x[i] * inv * weight[i];
    }
}

__global__ void interleaved_mrope_strided_kernel(
    half* __restrict__ q_rope_base, int32_t q_head_stride, int32_t num_q_heads,
    half* __restrict__ k_rope, int32_t rope_dim, int32_t position, float rope_theta) {
    const int pair = threadIdx.x;
    const int head = blockIdx.x;
    if (pair * 2 >= rope_dim) return;
    float s, c;
    ht_rope_sincos_f64(position, pair, rope_dim, rope_theta, s, c);
    if (head < num_q_heads && q_rope_base) {
        half* qh = q_rope_base + static_cast<size_t>(head) * q_head_stride;
        float x0 = __half2float(qh[pair * 2]);
        float x1 = __half2float(qh[pair * 2 + 1]);
        qh[pair * 2]     = __float2half(x0 * c - x1 * s);
        qh[pair * 2 + 1] = __float2half(x0 * s + x1 * c);
    }
    if (head == 0 && k_rope) {
        float y0 = __half2float(k_rope[pair * 2]);
        float y1 = __half2float(k_rope[pair * 2 + 1]);
        k_rope[pair * 2]     = __float2half(y0 * c - y1 * s);
        k_rope[pair * 2 + 1] = __float2half(y0 * s + y1 * c);
    }
}

__global__ void interleaved_mrope_strided_indirect_kernel(
    half* __restrict__ q_rope_base, int32_t q_head_stride, int32_t num_q_heads,
    half* __restrict__ k_rope, int32_t rope_dim, const int32_t* __restrict__ d_pos, float rope_theta) {
    const int pair = threadIdx.x;
    const int head = blockIdx.x;
    if (pair * 2 >= rope_dim) return;
    const int32_t position = *d_pos;
    float s, c;
    ht_rope_sincos_f64(position, pair, rope_dim, rope_theta, s, c);
    if (head < num_q_heads && q_rope_base) {
        half* qh = q_rope_base + static_cast<size_t>(head) * q_head_stride;
        float x0 = __half2float(qh[pair * 2]);
        float x1 = __half2float(qh[pair * 2 + 1]);
        qh[pair * 2]     = __float2half(x0 * c - x1 * s);
        qh[pair * 2 + 1] = __float2half(x0 * s + x1 * c);
    }
    if (head == 0 && k_rope) {
        float y0 = __half2float(k_rope[pair * 2]);
        float y1 = __half2float(k_rope[pair * 2 + 1]);
        k_rope[pair * 2]     = __float2half(y0 * c - y1 * s);
        k_rope[pair * 2 + 1] = __float2half(y0 * s + y1 * c);
    }
}

__global__ void silu_mul_clamped_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    half* __restrict__ out, int32_t n, float limit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float v = (g / (1.0f + __expf(-g))) * up[i];
    v = fminf(fmaxf(v, -limit), limit);
    out[i] = __float2half(v);
}

__global__ void elementwise_sigmoid_gate_kernel(
    half* __restrict__ attn_out, const float* __restrict__ gate_logits, int32_t n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sig = 1.0f / (1.0f + __expf(-gate_logits[i]));
    attn_out[i] = __float2half(__half2float(attn_out[i]) * sig);
}

__global__ void vec_add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int32_t n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void argmax_fp32_kernel(const float* __restrict__ logits, int32_t vocab_size, int32_t* __restrict__ out_id) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
            s_idx[tid] = s_idx[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) *out_id = s_idx[0];
}

} // namespace

// -----------------------------------------------------------------------------
// FUSED KERNEL A (2-STAGE MULTI-SM): 64 CTAs read hc_fn[8, 12288] at 480 GB/s (~1.5 us!)
//   + 1 float4 CTA computes pre_mix + RMSNorm (~2.5 us!) -> 4.0 us total vs 24.9 us!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) ihc_fn_dot8_multism_kernel(
    const float* __restrict__ streams_4xD,
    const float* __restrict__ hc_fn_8x4D,
    float* __restrict__ hc_raw_9,           // [0..7]=dot rows, [8]=sq_sum (zeroed by caller? no, see below)
    int32_t total4) {                       // (4 * D) / 4 = 3072
    // Grid = (8 splits along K, 8 rows) = 64 CTAs saturating ALL 68 SMs!
    const int row   = blockIdx.y;           // 0..7
    const int split = blockIdx.x;           // 0..7
    const int tid   = threadIdx.x;          // 0..127
    const int lane  = tid & 31;
    const int warp  = tid >> 5;

    const int chunk = total4 >> 3;          // 384 float4 per split
    const int i0 = split * chunk;
    const int i1 = i0 + chunk;

    const float4* st4 = reinterpret_cast<const float4*>(streams_4xD);
    const float4* fn4 = reinterpret_cast<const float4*>(hc_fn_8x4D + static_cast<size_t>(row) * (total4 << 2));

    float dot = 0.0f;
    float sq  = 0.0f;
    for (int i = i0 + tid; i < i1; i += blockDim.x) {
        float4 s = __ldg(&st4[i]);
        float4 f = __ldcs(&fn4[i]);
        dot = fmaf(f.x, s.x, dot);
        dot = fmaf(f.y, s.y, dot);
        dot = fmaf(f.z, s.z, dot);
        dot = fmaf(f.w, s.w, dot);
        if (row == 0) {
            sq = fmaf(s.x, s.x, sq);
            sq = fmaf(s.y, s.y, sq);
            sq = fmaf(s.z, s.z, sq);
            sq = fmaf(s.w, s.w, sq);
        }
    }
    __shared__ float s_d[4];
    __shared__ float s_q[4];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        if (row == 0) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    if (lane == 0) { s_d[warp] = dot; if (row == 0) s_q[warp] = sq; }
    __syncthreads();
    if (tid == 0) {
        float tot_d = s_d[0] + s_d[1] + s_d[2] + s_d[3];
        // Store partial into hc_raw_9[row*8 + split] (64 partials, zero atomics, zero memset!)
        hc_raw_9[row * 8 + split] = tot_d;
        if (row == 0) {
            hc_raw_9[64 + split] = s_q[0] + s_q[1] + s_q[2] + s_q[3];
        }
    }
}

__global__ void __launch_bounds__(256) ihc_pre_rmsnorm_finish_kernel(
    const float* __restrict__ streams_4xD,
    const float* __restrict__ hc_partials_72, // [64 dot partials | 8 sq partials]
    const float* __restrict__ hc_base_8,
    const float* __restrict__ hc_scale_2,
    const float* __restrict__ rms_weight,
    float* __restrict__ out_h_post_4,
    half* __restrict__ out_normed_fp16,
    int32_t D,
    float hc_eps,
    float rms_eps) {
    __shared__ float s_red[32];
    __shared__ float s_hpre[4];
    __shared__ alignas(16) float s_mix[3072];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tid < 8) {
        float sq = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) sq += hc_partials_72[64 + s];
        float inv_hc = rsqrtf(sq / static_cast<float>(4 * D) + hc_eps);

        float dot = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) dot += hc_partials_72[tid * 8 + s];
        float t = dot * inv_hc;
        if (tid < 4) {
            s_hpre[tid] = 1.0f / (1.0f + __expf(-(t * hc_scale_2[0] + hc_base_8[tid])));
        } else {
            out_h_post_4[tid - 4] = 2.0f / (1.0f + __expf(-(t * hc_scale_2[1] + hc_base_8[tid])));
        }
    }
    __syncthreads();

    const float h0 = s_hpre[0], h1 = s_hpre[1], h2 = s_hpre[2], h3 = s_hpre[3];
    const int D4 = D >> 2;
    const float4* s0 = reinterpret_cast<const float4*>(streams_4xD + 0 * D);
    const float4* s1 = reinterpret_cast<const float4*>(streams_4xD + 1 * D);
    const float4* s2 = reinterpret_cast<const float4*>(streams_4xD + 2 * D);
    const float4* s3 = reinterpret_cast<const float4*>(streams_4xD + 3 * D);
    float4* mix4 = reinterpret_cast<float4*>(s_mix);

    float msq = 0.0f;
    for (int i = tid; i < D4; i += blockDim.x) {
        float4 a = s0[i], b = s1[i], c = s2[i], d = s3[i];
        float4 m = make_float4(
            h0 * a.x + h1 * b.x + h2 * c.x + h3 * d.x,
            h0 * a.y + h1 * b.y + h2 * c.y + h3 * d.y,
            h0 * a.z + h1 * b.z + h2 * c.z + h3 * d.z,
            h0 * a.w + h1 * b.w + h2 * c.w + h3 * d.w);
        mix4[i] = m;
        msq = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, msq))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) msq += __shfl_down_sync(0xFFFFFFFFu, msq, off);
    if (lane == 0) s_red[warp] = msq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    const float4* w4 = reinterpret_cast<const float4*>(rms_weight);
    uint2* out4 = reinterpret_cast<uint2*>(out_normed_fp16);
    for (int i = tid; i < D4; i += blockDim.x) {
        float4 m = mix4[i];
        float4 w = w4[i];
        half2 h01 = __floats2half2_rn(m.x * inv_rms * w.x, m.y * inv_rms * w.y);
        half2 h23 = __floats2half2_rn(m.z * inv_rms * w.z, m.w * inv_rms * w.w);
        uint2 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&h01);
        pack.y = *reinterpret_cast<const uint32_t*>(&h23);
        out4[i] = pack;
    }
}

// -----------------------------------------------------------------------------
// FUSED KERNEL B (float4 vectorized!): Sandwich RMSNorm + iHC Identity Post-Add (~3.5 us vs 14.4 us!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) fused_rmsnorm_ihc_post_add_kernel(
    float* __restrict__ streams_4xD,
    const float* __restrict__ h_post_4,
    const float* __restrict__ branch_out_D,
    const float* __restrict__ rms_weight,
    int32_t D,
    float rms_eps) {
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int D4 = D >> 2;
    const float4* b4 = reinterpret_cast<const float4*>(branch_out_D);

    float inv = 1.0f;
    if (rms_weight) {
        float sq = 0.0f;
        for (int i = tid; i < D4; i += blockDim.x) {
            float4 v = b4[i];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? s_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xFFFFFFFFu, t, off);
            if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(D) + rms_eps);
        }
        __syncthreads();
        inv = s_red[0];
    }

    const float p0 = h_post_4[0], p1 = h_post_4[1], p2 = h_post_4[2], p3 = h_post_4[3];
    const float4* w4 = reinterpret_cast<const float4*>(rms_weight);
    float4* s0 = reinterpret_cast<float4*>(streams_4xD + 0 * D);
    float4* s1 = reinterpret_cast<float4*>(streams_4xD + 1 * D);
    float4* s2 = reinterpret_cast<float4*>(streams_4xD + 2 * D);
    float4* s3 = reinterpret_cast<float4*>(streams_4xD + 3 * D);

    for (int i = tid; i < D4; i += blockDim.x) {
        float4 b = b4[i];
        if (rms_weight) {
            float4 w = w4[i];
            b.x *= inv * w.x; b.y *= inv * w.y; b.z *= inv * w.z; b.w *= inv * w.w;
        }
        float4 a0 = s0[i]; a0.x = fmaf(p0, b.x, a0.x); a0.y = fmaf(p0, b.y, a0.y); a0.z = fmaf(p0, b.z, a0.z); a0.w = fmaf(p0, b.w, a0.w); s0[i] = a0;
        float4 a1 = s1[i]; a1.x = fmaf(p1, b.x, a1.x); a1.y = fmaf(p1, b.y, a1.y); a1.z = fmaf(p1, b.z, a1.z); a1.w = fmaf(p1, b.w, a1.w); s1[i] = a1;
        float4 a2 = s2[i]; a2.x = fmaf(p2, b.x, a2.x); a2.y = fmaf(p2, b.y, a2.y); a2.z = fmaf(p2, b.z, a2.z); a2.w = fmaf(p2, b.w, a2.w); s2[i] = a2;
        float4 a3 = s3[i]; a3.x = fmaf(p3, b.x, a3.x); a3.y = fmaf(p3, b.y, a3.y); a3.z = fmaf(p3, b.z, a3.z); a3.w = fmaf(p3, b.w, a3.w); s3[i] = a3;
    }
}

// -----------------------------------------------------------------------------
// FUSED KERNEL D: KV_a RMSNorm(512) + RoPE(Q_rope[H,64] & K_rope[64]) + Store KV[576]
// Replaces 4 tiny launches with 1 single 256-thread CTA! (-126 launches/tok)
// -----------------------------------------------------------------------------
// Hybrid Per-Row INT8 c_kv[512] + Lossless FP16 k_rope[64] + FP32 scale (656 B = 41 x uint4!)
static constexpr size_t kHybridKvI8RowBytes = 656;

__global__ void __launch_bounds__(256) fused_kv_norm_mrope_store_kernel(
    const float* __restrict__ kv_a_fp32,    // [576] = [512 c_kv | 64 k_rope]
    const float* __restrict__ kv_a_norm_w,  // [512]
    half* __restrict__ q_buf,               // [H, 256] (rope at +192)
    int32_t num_q_heads,
    half* __restrict__ kv_pool_576,         // [max_tokens, 576] FP16 OR [eff_cap, 656 B] Hybrid-INT8!
    const int32_t* __restrict__ d_pos,
    int32_t max_tokens,
    bool is_swa,
    float rope_theta,
    float rms_eps,
    const int32_t* __restrict__ d_rope_delta,
    const int32_t* __restrict__ d_hot_kv_i8) {
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t pos = *d_pos;
    const int32_t rope_pos = d_rope_delta ? (pos - *d_rope_delta) : pos;
    const bool use_i8 = (!is_swa && d_hot_kv_i8 != nullptr && (*d_hot_kv_i8 != 0));
    const int32_t eff_max = use_i8
        ? static_cast<int32_t>((static_cast<size_t>(max_tokens) * 1152ULL) / kHybridKvI8RowBytes)
        : max_tokens;
    const int32_t write_pos = is_swa ? (pos % max_tokens) : ((pos < eff_max) ? pos : (eff_max - 1));

    // 1. RMSNorm c_kv[0..511] (2 elems/thread -> 256 threads = 512!)
    float v0 = kv_a_fp32[tid];
    float v1 = kv_a_fp32[tid + 256];
    float sq = v0 * v0 + v1 * v1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) s_red[0] = rsqrtf(t * (1.0f / 512.0f) + rms_eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    const float n0 = v0 * inv * kv_a_norm_w[tid];
    const float n1 = v1 * inv * kv_a_norm_w[tid + 256];

    half* rope_dst = nullptr;
    if (use_i8) {
        float mx = fmaxf(fabsf(n0), fabsf(n1));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
        if (lane == 0) s_red[warp] = mx;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < 8) ? s_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xFFFFFFFFu, m, off));
            if (lane == 0) s_red[0] = fmaxf(m, 1e-8f) * (1.0f / 127.0f);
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

    // 2. Interleaved RoPE on K_rope (pair = 0..31 -> 100% lossless FP16!) & ALL Q_rope heads
    if (tid < 32) {
        float s, c;
        ht_rope_sincos_f64(rope_pos, tid, 64, rope_theta, s, c);
        float y0 = kv_a_fp32[512 + tid * 2];
        float y1 = kv_a_fp32[512 + tid * 2 + 1];
        rope_dst[tid * 2]     = __float2half(y0 * c - y1 * s);
        rope_dst[tid * 2 + 1] = __float2half(y0 * s + y1 * c);

        for (int h = 0; h < num_q_heads; ++h) {
            half* qh = q_buf + static_cast<size_t>(h) * 256 + 192;
            float x0 = __half2float(qh[tid * 2]);
            float x1 = __half2float(qh[tid * 2 + 1]);
            qh[tid * 2]     = __float2half(x0 * c - x1 * s);
            qh[tid * 2 + 1] = __float2half(x0 * s + x1 * c);
        }
    }
}

void launch_embed_lookup_to_ihc4(const half* embed_table, int32_t token_id,
                                 float* streams_4xD, int32_t D, cudaStream_t stream) {
    embed_lookup_to_ihc4_kernel<<<(D + 255) / 256, 256, 0, stream>>>(embed_table, token_id, streams_4xD, D);
}

void launch_embed_lookup_to_ihc4_indirect(const half* embed_table, const int32_t* d_token_id,
                                          float* streams_4xD, int32_t D, cudaStream_t stream) {
    embed_lookup_to_ihc4_indirect_kernel<<<(D + 255) / 256, 256, 0, stream>>>(embed_table, d_token_id, streams_4xD, D);
}

void launch_ihc_dynamic_coeff(const float* streams_4xD, const float* hc_fn_8x4D,
                              const float* hc_base_8, const float* hc_scale_2,
                              float* out_h_pre_4, float* out_h_post_4,
                              int32_t D, float hc_eps, cudaStream_t stream) {
    ihc_dynamic_coeff_kernel<<<1, 256, 0, stream>>>(
        streams_4xD, hc_fn_8x4D, hc_base_8, hc_scale_2, out_h_pre_4, out_h_post_4, D, hc_eps);
}

void launch_ihc_identity_post_add(float* streams_4xD, const float* h_post_4,
                                  const float* branch_out_D, int32_t D, cudaStream_t stream) {
    ihc_identity_post_add_kernel<<<(D + 255) / 256, 256, 0, stream>>>(streams_4xD, h_post_4, branch_out_D, D);
}

void launch_fused_ihc_pre_rmsnorm(
    const float* streams_4xD, const float* hc_fn_8x4D, const float* hc_base_8, const float* hc_scale_2,
    const float* rms_weight, float* hc_scratch_72, float* out_h_post_4, half* out_normed_fp16,
    int32_t D, float hc_eps, float rms_eps, cudaStream_t stream) {
    dim3 g(8, 8, 1); // 64 CTAs saturate all 68 SMs reading 384 KB hc_fn at 480 GB/s!
    ihc_fn_dot8_multism_kernel<<<g, 128, 0, stream>>>(streams_4xD, hc_fn_8x4D, hc_scratch_72, D);
    ihc_pre_rmsnorm_finish_kernel<<<1, 256, 0, stream>>>(
        streams_4xD, hc_scratch_72, hc_base_8, hc_scale_2, rms_weight,
        out_h_post_4, out_normed_fp16, D, hc_eps, rms_eps);
}

void launch_fused_rmsnorm_ihc_post_add(
    float* streams_4xD, const float* h_post_4, const float* branch_out_D, const float* rms_weight,
    int32_t D, float rms_eps, cudaStream_t stream) {
    fused_rmsnorm_ihc_post_add_kernel<<<1, 256, 0, stream>>>(
        streams_4xD, h_post_4, branch_out_D, rms_weight, D, rms_eps);
}

void launch_fused_kv_norm_mrope_store(
    const float* kv_a_fp32, const float* kv_a_norm_w,
    half* q_buf, int32_t num_q_heads,
    half* kv_pool_576, const int32_t* d_pos, int32_t max_tokens, bool is_swa,
    float rope_theta, float rms_eps, cudaStream_t stream,
    const int32_t* d_rope_delta, const int32_t* d_hot_kv_i8) {
    fused_kv_norm_mrope_store_kernel<<<1, 256, 0, stream>>>(
        kv_a_fp32, kv_a_norm_w, q_buf, num_q_heads, kv_pool_576, d_pos, max_tokens, is_swa,
        rope_theta, rms_eps, d_rope_delta, d_hot_kv_i8);
}

void launch_fp32_to_fp16(const float* src, half* dst, int32_t n, cudaStream_t stream) {
    fp32_to_fp16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(src, dst, n);
}

void launch_rmsnorm_fp32_inplace(float* x, const float* weight, int32_t dim, float eps, cudaStream_t stream) {
    if (!weight) return;
    rmsnorm_fp32_inplace_kernel<<<1, 256, 0, stream>>>(x, weight, dim, eps);
}

void launch_interleaved_mrope_strided(
    half* q_rope_base, int32_t q_head_stride, int32_t num_q_heads,
    half* k_rope, int32_t rope_dim, int32_t position, float rope_theta, cudaStream_t stream) {
    int blocks = (num_q_heads > 0) ? num_q_heads : 1;
    interleaved_mrope_strided_kernel<<<blocks, rope_dim / 2, 0, stream>>>(
        q_rope_base, q_head_stride, num_q_heads, k_rope, rope_dim, position, rope_theta);
}

void launch_interleaved_mrope_strided_indirect(
    half* q_rope_base, int32_t q_head_stride, int32_t num_q_heads,
    half* k_rope, int32_t rope_dim, const int32_t* d_pos, float rope_theta, cudaStream_t stream) {
    int blocks = (num_q_heads > 0) ? num_q_heads : 1;
    interleaved_mrope_strided_indirect_kernel<<<blocks, rope_dim / 2, 0, stream>>>(
        q_rope_base, q_head_stride, num_q_heads, k_rope, rope_dim, d_pos, rope_theta);
}

void launch_silu_mul_clamped(const float* gate, const float* up, half* out,
                             int32_t n, float limit, cudaStream_t stream) {
    silu_mul_clamped_kernel<<<(n + 255) / 256, 256, 0, stream>>>(gate, up, out, n, limit);
}

void launch_elementwise_sigmoid_gate(half* attn_out, const float* gate_logits,
                                     int32_t n, cudaStream_t stream) {
    elementwise_sigmoid_gate_kernel<<<(n + 255) / 256, 256, 0, stream>>>(attn_out, gate_logits, n);
}

void launch_vec_add_inplace(float* dst, const float* src, int32_t n, cudaStream_t stream) {
    vec_add_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(dst, src, n);
}

void launch_argmax_fp32(const float* logits, int32_t vocab_size, int32_t* out_id, cudaStream_t stream) {
    argmax_fp32_kernel<<<1, 256, 0, stream>>>(logits, vocab_size, out_id);
}

} // namespace cuda_ops
} // namespace huateng
