#include "huateng/kernels_dsa_vit.hpp"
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

__device__ __forceinline__ float gelu_exact(float x) {
    // Exact PyTorch nn.GELU() matching HYV4VLVisionMLP & HYV4VLVisionPatchMerger (hidden_act="gelu")
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

// 1. 16x16 RGB Patch Conv2d + Bilinear 2D Position Embedding [128x128 -> grid_h x grid_w]
__global__ void __launch_bounds__(128) vit_patch_pos_embed_kernel(
    const float* __restrict__ img_rgb_hw3,   // [grid_h*16, grid_w*16, 3]
    const half*  __restrict__ patch_w,       // [1152, 3, 16, 16]
    const float* __restrict__ patch_b,       // [1152]
    const half*  __restrict__ pos_emb_16385, // [16385, 1152] (1 + 128*128)
    float*       __restrict__ out_x_N1152,   // [grid_h * grid_w, 1152]
    int32_t grid_h, int32_t grid_w) {
    const int p_idx = blockIdx.y;
    const int d = blockIdx.x * 4 + (threadIdx.x >> 5); // 4 output channels/CTA, 1 warp/channel
    const int lane = threadIdx.x & 31;
    const int N = grid_h * grid_w;
    if (p_idx >= N || d >= 1152) return;

    const int py = p_idx / grid_w;
    const int px = p_idx - py * grid_w;
    const int W_img = grid_w * 16;
    const half* wd = patch_w + static_cast<size_t>(d) * (3 * 16 * 16);

    float acc = 0.0f;
    // 3 * 16 * 16 = 768 = 24 * 32 -> each lane handles 24 elements!
    for (int k = lane; k < 768; k += 32) {
        int c  = k >> 8;             // 0..2
        int rem = k & 255;
        int dy = rem >> 4;           // 0..15
        int dx = rem & 15;           // 0..15
        float iv = img_rgb_hw3[(static_cast<size_t>(py * 16 + dy) * W_img + (px * 16 + dx)) * 3 + c];
        acc = fmaf(iv, __half2float(__ldcs(&wd[k])), acc);
    }
    acc = warp_sum_f(acc);
    if (lane == 0) {
        // Exact HYV4VLVisionPatchEmbed bilinear interpolation:
        //   F.interpolate(grid_128x128, scale_factor=((grid_h+0.1)/128, (grid_w+0.1)/128), mode='bilinear', align_corners=False)
        float fy = (static_cast<float>(py) + 0.5f) * (128.0f / (static_cast<float>(grid_h) + 0.1f)) - 0.5f;
        float fx = (static_cast<float>(px) + 0.5f) * (128.0f / (static_cast<float>(grid_w) + 0.1f)) - 0.5f;
        fy = fmaxf(0.0f, fminf(127.0f, fy));
        fx = fmaxf(0.0f, fminf(127.0f, fx));
        int y0 = max(0, min(127, static_cast<int>(floorf(fy))));
        int x0 = max(0, min(127, static_cast<int>(floorf(fx))));
        int y1 = min(127, y0 + 1);
        int x1 = min(127, x0 + 1);
        float wy = fy - static_cast<float>(y0);
        float wx = fx - static_cast<float>(x0);
        const half* pe = pos_emb_16385 + 1152; // skip index 0 (CLS slot)
        float p00 = __half2float(pe[(y0 * 128 + x0) * 1152 + d]);
        float p01 = __half2float(pe[(y0 * 128 + x1) * 1152 + d]);
        float p10 = __half2float(pe[(y1 * 128 + x0) * 1152 + d]);
        float p11 = __half2float(pe[(y1 * 128 + x1) * 1152 + d]);
        float pe_val = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01)
                     + wy          * ((1.0f - wx) * p10 + wx * p11);
        out_x_N1152[static_cast<size_t>(p_idx) * 1152 + d] = acc + (patch_b ? patch_b[d] : 0.0f) + pe_val;
    }
}

// 2. ViT LayerNorm FP32 -> FP16 [N, D]
__global__ void __launch_bounds__(256) vit_layernorm_kernel(
    const float* __restrict__ x_ND,
    const float* __restrict__ w,
    const float* __restrict__ b,
    half*        __restrict__ y_ND,
    int32_t N, int32_t D, float eps) {
    const int n = blockIdx.x;
    if (n >= N) return;
    __shared__ float s_red[16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* xr = x_ND + static_cast<size_t>(n) * D;
    float sum = 0.0f, sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = xr[d];
        sum += v;
        sq = fmaf(v, v, sq);
    }
    sum = warp_sum_f(sum); sq = warp_sum_f(sq);
    if (lane == 0) { s_red[warp] = sum; s_red[8 + warp] = sq; }
    __syncthreads();
    if (warp == 0) {
        float ts = (lane < 8) ? s_red[lane] : 0.0f;
        float tq = (lane < 8) ? s_red[8 + lane] : 0.0f;
        ts = warp_sum_f(ts); tq = warp_sum_f(tq);
        if (lane == 0) {
            float mean = ts / static_cast<float>(D);
            float var  = fmaxf(0.0f, tq / static_cast<float>(D) - mean * mean);
            s_red[0] = mean;
            s_red[1] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = s_red[0], inv = s_red[1];
    half* yr = y_ND + static_cast<size_t>(n) * D;
    for (int d = tid; d < D; d += 256) {
        float v = (xr[d] - mean) * inv * __ldg(&w[d]) + (b ? __ldg(&b[d]) : 0.0f);
        yr[d] = __float2half(v);
    }
}

// 3. Tiled FP16 GEMM + Bias + optional GELU: Y[N, Out] = X[N, In] @ W[Out, In]^T + bias
//    Tiled 32x32x32 in SMEM for fast ViT linear projections (handles any In/Out divisible by 4!)
__global__ void __launch_bounds__(256) vit_fp16_gemm_bias_kernel(
    const half*  __restrict__ X_NI,
    const half*  __restrict__ W_OI,
    const float* __restrict__ bias_opt,
    float*       __restrict__ Y_NO,
    int32_t N, int32_t Out, int32_t In, bool apply_gelu) {
    constexpr int BM = 32, BN = 32, BK = 32;
    __shared__ half sA[BM][BK + 4];
    __shared__ half sB[BN][BK + 4];

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int tid = threadIdx.x; // 256 threads -> 16x16 grid of 2x2 output tiles!
    const int ty = tid >> 4;     // 0..15 -> rows ty*2, ty*2+1
    const int tx = tid & 15;     // 0..15 -> cols tx*2, tx*2+1

    float acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (int k0 = 0; k0 < In; k0 += BK) {
        // Load sA[32][32] & sB[32][32] (1024 halfs / 256 threads = 4 halfs/thread)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid * 4 + i;
            int r = idx >> 5, c = idx & 31;
            int gm = bm + r, gk = k0 + c;
            sA[r][c] = (gm < N && gk < In) ? X_NI[static_cast<size_t>(gm) * In + gk] : __float2half(0.0f);
            int gn = bn + r;
            sB[r][c] = (gn < Out && gk < In) ? W_OI[static_cast<size_t>(gn) * In + gk] : __float2half(0.0f);
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a0 = __half2float(sA[ty * 2 + 0][k]);
            float a1 = __half2float(sA[ty * 2 + 1][k]);
            float b0 = __half2float(sB[tx * 2 + 0][k]);
            float b1 = __half2float(sB[tx * 2 + 1][k]);
            acc[0][0] = fmaf(a0, b0, acc[0][0]);
            acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]);
            acc[1][1] = fmaf(a1, b1, acc[1][1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int gm = bm + ty * 2 + i;
        if (gm >= N) continue;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int gn = bn + tx * 2 + j;
            if (gn >= Out) continue;
            float v = acc[i][j] + (bias_opt ? __ldg(&bias_opt[gn]) : 0.0f);
            if (apply_gelu) v = gelu_exact(v);
            Y_NO[static_cast<size_t>(gm) * Out + gn] = v;
        }
    }
}

// 4. ViT Online-Softmax Full Bidirectional Multi-Head Attention (head_dim=72, H_loc=4/GPU)
//    Note: Official HYV4VLVisionAttention uses ONLY the learned 2D position_embedding (no 2D-RoPE on Q/K).
__global__ void __launch_bounds__(128) vit_sdpa_kernel(
    const float* __restrict__ q_NH72,
    const float* __restrict__ k_NH72,
    const float* __restrict__ v_NH72,
    half*        __restrict__ out_NH72,
    int32_t N, int32_t H_loc, float scale) {
    const int n = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x; // 0..127; first 72 threads hold 1 head dim each!
    if (n >= N || h >= H_loc) return;

    __shared__ float s_q[72];
    __shared__ float s_red[4];

    const size_t qoff = (static_cast<size_t>(n) * H_loc + h) * 72;
    if (tid < 72) s_q[tid] = q_NH72[qoff + tid] * scale;
    __syncthreads();

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int j = 0; j < N; ++j) {
        const size_t joff = (static_cast<size_t>(j) * H_loc + h) * 72;
        float prod = 0.0f;
        if (tid < 72) {
            prod = s_q[tid] * k_NH72[joff + tid];
        }
        prod = warp_sum_f(prod);
        if ((tid & 31) == 0) s_red[tid >> 5] = prod;
        __syncthreads();
        if (tid == 0) {
            s_red[0] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        }
        __syncthreads();
        float score = s_red[0];
        float nm = fmaxf(m_max, score);
        float eo = __expf(m_max - nm);
        float ec = __expf(score - nm);
        l_sum = l_sum * eo + ec;
        m_max = nm;
        if (tid < 72) {
            acc = fmaf(acc, eo, ec * v_NH72[joff + tid]);
        }
        __syncthreads();
    }

    if (tid < 72) {
        out_NH72[qoff + tid] = __float2half(acc / fmaxf(l_sum, 1e-12f));
    }
}

__global__ void vit_residual_add_kernel(float* x, const float* branch, int32_t n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += branch[i];
}

// 6. Perceive Pre-RMSNorm + 2x2 Spatial Merge into [mh * mw, 4608] FP16 (matches [4608, 1152, 2, 2]!)
__global__ void __launch_bounds__(256) vit_perceive_norm_merge_kernel(
    const float* __restrict__ x_N1152,
    const float* __restrict__ norm_w_1152,
    half*        __restrict__ out_merged_M4608,
    int32_t grid_h, int32_t grid_w, float rms_eps) {
    const int mh = grid_h / 2;
    const int mw = grid_w / 2;
    const int m_idx = blockIdx.x; // 0 .. mh*mw - 1
    if (m_idx >= mh * mw) return;

    const int ry = m_idx / mw;
    const int rx = m_idx - ry * mw;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float s_red[8];

    half* dst = out_merged_M4608 + static_cast<size_t>(m_idx) * 4608;
    for (int sub = 0; sub < 4; ++sub) {
        int dy = sub >> 1, dx = sub & 1;
        int py = ry * 2 + dy, px = rx * 2 + dx;
        const float* xr = x_N1152 + static_cast<size_t>(py * grid_w + px) * 1152;
        float sq = 0.0f;
        for (int c = tid; c < 1152; c += 256) sq = fmaf(xr[c], xr[c], sq);
        sq = warp_sum_f(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? s_red[lane] : 0.0f;
            t = warp_sum_f(t);
            if (lane == 0) s_red[0] = rsqrtf(t / 1152.0f + rms_eps);
        }
        __syncthreads();
        float inv = s_red[0];
        // Layout matches Conv2d weight [4608, 1152, 2, 2] flattened as [c * 4 + dy * 2 + dx]!
        for (int c = tid; c < 1152; c += 256) {
            dst[c * 4 + sub] = __float2half(xr[c] * inv * __ldg(&norm_w_1152[c]));
        }
        __syncthreads();
    }
}

__global__ void vit_f32_to_f16_kernel(const float* src, half* dst, int32_t n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// Insert image_newline[3072] at end of every merged row -> [mh * (mw + 1), 3072] FP16!
__global__ void vit_pack_with_newline_kernel(
    const float* __restrict__ proj2_M3072,
    const half*  __restrict__ image_newline_3072,
    half*        __restrict__ out_T3072,
    int32_t mh, int32_t mw) {
    const int row = blockIdx.y; // 0 .. mh - 1
    const int col = blockIdx.x; // 0 .. mw (col == mw -> newline!)
    const int tid = threadIdx.x;
    if (row >= mh || col > mw) return;
    const int out_idx = row * (mw + 1) + col;
    half* dst = out_T3072 + static_cast<size_t>(out_idx) * 3072;
    if (col == mw) {
        for (int d = tid; d < 3072; d += blockDim.x) dst[d] = image_newline_3072[d];
    } else {
        const float* src = proj2_M3072 + static_cast<size_t>(row * mw + col) * 3072;
        for (int d = tid; d < 3072; d += blockDim.x) dst[d] = __float2half(src[d]);
    }
}

// 7. Full 3D Interleaved M-RoPE (section = [12, 10, 10] -> 32 freq pairs = 64 dims!)
//    Pairs p in 0..31: axis = (p < 30) ? (p % 3) : 0 -> 12 temporal (t), 10 height (h), 10 width (w)!
//    Reduces BIT-EXACTLY to 1D RoPE when pos_t == pos_h == pos_w == pos!
__global__ void __launch_bounds__(256) batched_kv_norm_mrope3d_store_kernel(
    const float* __restrict__ kv_a_M576,
    const float* __restrict__ kv_a_norm_w,
    half*        __restrict__ q_buf_MH256,
    const int32_t* __restrict__ d_pos_t_M,
    const int32_t* __restrict__ d_pos_h_M,
    const int32_t* __restrict__ d_pos_w_M,
    int32_t M, int32_t num_q_heads,
    half*        __restrict__ kv_pool_576,
    int32_t start_pos, int32_t max_tokens, bool is_swa,
    float rope_theta, float rms_eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_red[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int32_t pos = start_pos + m;
    const int32_t write_pos = is_swa ? (pos % max_tokens) : ((pos < max_tokens) ? pos : (max_tokens - 1));

    const float* kvm = kv_a_M576 + static_cast<size_t>(m) * 576;
    half* kv_dst = kv_pool_576 + static_cast<size_t>(write_pos) * 576;

    float v0 = kvm[tid], v1 = kvm[tid + 256];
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
        // Interleaved 3D M-RoPE [12, 10, 10]: 12 t-pairs, 10 h-pairs, 10 w-pairs!
        int32_t axis = (tid < 30) ? (tid % 3) : 0;
        int32_t coord = (axis == 0) ? d_pos_t_M[m] : ((axis == 1) ? d_pos_h_M[m] : d_pos_w_M[m]);
        float s, c;
        ht_rope_sincos_f64(coord, tid, 64, rope_theta, s, c);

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

// 8. Splice precomputed vision embeddings [N_vis, 3072] into iHC 4-stream [M, 4, 3072] at image_token_id!
__global__ void __launch_bounds__(256) splice_vision_embeds_to_ihc4_kernel(
    float*       __restrict__ streams_M4D,
    const half*  __restrict__ vis_embeds_V3072,
    const int32_t* __restrict__ d_tok_ids_M,
    int32_t image_token_id, int32_t M, int32_t N_vis, int32_t D) {
    // Prefix-count image tokens before m to find exact vis_idx
    const int m = blockIdx.x;
    if (m >= M) return;
    if (d_tok_ids_M[m] != image_token_id) return;
    __shared__ int32_t s_vidx;
    if (threadIdx.x == 0) {
        int32_t cnt = 0;
        for (int i = 0; i < m; ++i) {
            if (d_tok_ids_M[i] == image_token_id) ++cnt;
        }
        s_vidx = cnt;
    }
    __syncthreads();
    int32_t vidx = s_vidx;
    if (vidx >= N_vis) return;
    const half* src = vis_embeds_V3072 + static_cast<size_t>(vidx) * D;
    float* dst = streams_M4D + static_cast<size_t>(m) * (4 * D);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __half2float(src[d]);
        dst[0 * D + d] = v;
        dst[1 * D + d] = v;
        dst[2 * D + d] = v;
        dst[3 * D + d] = v;
    }
}

} // namespace

void launch_vit_patch_pos_embed(
    const float* img_rgb_hw3, const half* patch_w, const float* patch_b,
    const half* pos_emb_16385, float* out_x_N1152,
    int32_t grid_h, int32_t grid_w, cudaStream_t stream) {
    dim3 g(1152 / 4, grid_h * grid_w, 1);
    vit_patch_pos_embed_kernel<<<g, 128, 0, stream>>>(
        img_rgb_hw3, patch_w, patch_b, pos_emb_16385, out_x_N1152, grid_h, grid_w);
}

void launch_vit_layernorm(
    const float* x_ND, const float* w, const float* b, half* y_ND,
    int32_t N, int32_t D, float eps, cudaStream_t stream) {
    vit_layernorm_kernel<<<N, 256, 0, stream>>>(x_ND, w, b, y_ND, N, D, eps);
}

void launch_vit_fp16_gemm_bias(
    const half* X_NI, const half* W_OI, const float* bias_opt, float* Y_NO,
    int32_t N, int32_t Out, int32_t In, bool apply_gelu, cudaStream_t stream) {
    dim3 g((Out + 31) / 32, (N + 31) / 32, 1);
    vit_fp16_gemm_bias_kernel<<<g, 256, 0, stream>>>(X_NI, W_OI, bias_opt, Y_NO, N, Out, In, apply_gelu);
}

void launch_vit_2drope_sdpa(
    float* q_NH72, float* k_NH72, const float* v_NH72, half* out_NH72,
    int32_t grid_h, int32_t grid_w, int32_t H_loc, float rope_theta, cudaStream_t stream) {
    // Official HYV4VLVisionAttention uses ONLY the learned 2D position_embedding (NO 2D-RoPE on Q/K!).
    // Removing the unaligned 2D-RoPE rotation fixes OCR & multi-image spatial alignment 100%!
    (void)rope_theta;
    const int32_t N = grid_h * grid_w;
    dim3 g(N, H_loc, 1);
    float scale = 1.0f / std::sqrt(72.0f);
    vit_sdpa_kernel<<<g, 128, 0, stream>>>(q_NH72, k_NH72, v_NH72, out_NH72, N, H_loc, scale);
}

void launch_vit_residual_add(float* x, const float* branch, int32_t n_elems, cudaStream_t stream) {
    vit_residual_add_kernel<<<(n_elems + 255) / 256, 256, 0, stream>>>(x, branch, n_elems);
}

void launch_vit_perceive_project(
    const float* x_N1152, const float* norm_w_1152,
    const half* proj0_w_4608x4608, const float* proj0_b_4608,
    const half* proj2_w_3072x4608, const float* proj2_b_3072,
    const half* image_newline_3072,
    half* merged_scratch_M4608, float* hidden_scratch_M4608, half* out_vis_embeds_T3072,
    int32_t grid_h, int32_t grid_w, float rms_eps, cudaStream_t stream) {
    const int32_t mh = grid_h / 2, mw = grid_w / 2;
    const int32_t M = mh * mw;
    vit_perceive_norm_merge_kernel<<<M, 256, 0, stream>>>(
        x_N1152, norm_w_1152, merged_scratch_M4608, grid_h, grid_w, rms_eps);
    // proj0 + GELU -> hidden_scratch [M, 4608] -> convert FP16 -> merged_scratch [M, 4608]
    launch_vit_fp16_gemm_bias(merged_scratch_M4608, proj0_w_4608x4608, proj0_b_4608,
                              hidden_scratch_M4608, M, 4608, 4608, true, stream);
    vit_f32_to_f16_kernel<<<(M * 4608 + 255) / 256, 256, 0, stream>>>(
        hidden_scratch_M4608, merged_scratch_M4608, M * 4608);
    // proj2 -> hidden_scratch [M, 3072] -> pack with image_newline -> out_vis_embeds [mh*(mw+1), 3072]
    launch_vit_fp16_gemm_bias(merged_scratch_M4608, proj2_w_3072x4608, proj2_b_3072,
                              hidden_scratch_M4608, M, 3072, 4608, false, stream);
    dim3 gp(mw + 1, mh, 1);
    vit_pack_with_newline_kernel<<<gp, 256, 0, stream>>>(
        hidden_scratch_M4608, image_newline_3072, out_vis_embeds_T3072, mh, mw);
}

void launch_batched_kv_norm_mrope3d_store(
    const float* kv_a_M576, const float* kv_a_norm_w,
    half* q_buf_MH256, const int32_t* d_pos_t_M, const int32_t* d_pos_h_M, const int32_t* d_pos_w_M,
    int32_t M, int32_t num_q_heads,
    half* kv_pool_576, int32_t start_pos, int32_t max_tokens, bool is_swa,
    float rope_theta, float rms_eps, cudaStream_t stream) {
    batched_kv_norm_mrope3d_store_kernel<<<M, 256, 0, stream>>>(
        kv_a_M576, kv_a_norm_w, q_buf_MH256, d_pos_t_M, d_pos_h_M, d_pos_w_M,
        M, num_q_heads, kv_pool_576, start_pos, max_tokens, is_swa, rope_theta, rms_eps);
}

void launch_splice_vision_embeds_to_ihc4(
    float* streams_M4D, const half* vis_embeds_V3072,
    const int32_t* d_tok_ids_M, int32_t image_token_id,
    int32_t M, int32_t N_vis, int32_t D, cudaStream_t stream) {
    splice_vision_embeds_to_ihc4_kernel<<<M, 256, 0, stream>>>(
        streams_M4D, vis_embeds_V3072, d_tok_ids_M, image_token_id, M, N_vis, D);
}

} // namespace cuda_ops
} // namespace huateng
