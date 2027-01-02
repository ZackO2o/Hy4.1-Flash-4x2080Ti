#include "huateng/tp4_comm.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef __linux__
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace huateng {

namespace {

inline void ht_set_numa_membind(int node) {
#ifdef __linux__
    // MPOL_DEFAULT=0, MPOL_BIND=2 (pure Linux syscall, zero libnuma dependency!)
    if (node < 0) {
        syscall(SYS_set_mempolicy, 0, nullptr, 0UL);
    } else {
        unsigned long mask = (1UL << node);
        syscall(SYS_set_mempolicy, 2, &mask, 64UL);
    }
#else
    (void)node;
#endif
}

// Hardware system-scope acquire load & release store (zero PCIe fence storm!)
__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* addr) {
#if defined(__HIP_PLATFORM_AMD__)
    return __hip_atomic_load(const_cast<uint32_t*>(addr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
#endif
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* addr, uint32_t val) {
#if defined(__HIP_PLATFORM_AMD__)
    __hip_atomic_store(addr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
#endif
}

__device__ __forceinline__ void wait_sys_epoch(const uint32_t* flag, uint32_t target) {
#if defined(__HIP_PLATFORM_AMD__)
    // Poll with RELAXED system load to avoid L0/L1/L2 cache invalidation storm on every spin cycle,
    // followed by a single acquire fence once the peer flag lands.
    while (__hip_atomic_load(const_cast<uint32_t*>(flag), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < target) {
        __builtin_amdgcn_s_sleep(1);
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#else
    while (ld_acquire_sys_u32(flag) < target) {
        asm volatile("nanosleep.u32 16;");
    }
#endif
}

// Single-cycle RDNA3 Wave32 DPP butterfly sum (0 LDS, 0 ds_bpermute)
__device__ __forceinline__ float ht_ar_warp_sum_f32(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x141, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x140, 0xF, 0xF, true));
    float lo = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
    float hi = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
    return lo + hi;
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
#endif
}

__device__ __forceinline__ float ht_ar_warp_max_f32(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x141, 0xF, 0xF, true)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x140, 0xF, 0xF, true)));
    float lo = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
    float hi = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 16));
    return fmaxf(lo, hi);
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
#endif
}

__device__ __forceinline__ float ht_ar_halfwarp16_sum_f32(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x141, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x140, 0xF, 0xF, true));
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), 0));
#else
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
#endif
}

__device__ __forceinline__ uint32_t next_epoch(uint32_t* d_epoch, uint32_t* s_ep) {
    if (threadIdx.x == 0) {
        uint32_t ep = (*d_epoch) + 1u;
        *d_epoch = ep;
        *s_ep = ep;
    }
    __syncthreads();
    return *s_ep;
}

// -----------------------------------------------------------------------------
// Hierarchical 2+2 NVLink + Zero-Copy Pinned-IPC AllReduce Kernel (1 block, 256 threads)
//   - Vectorized float4 (128-bit) NVLink & pinned-IPC transfers
//   - Device-resident monotonic epoch -> 100% STATIC CUDA GRAPH CAPTURABLE!
//   - Stage 1: GPU 1/3 -> NVLink scratch; GPU 0/2 sums (leader + follower) -> sock{0,1}_sum
//   - Stage 2: GPU 0/2 exchange sock{0,1}_sum across UPI pinned RAM -> final sum -> NVLink scratch
//   - Stage 3: GPU 1/3 pull final sum directly from GPU 0/2 over 51.56 GB/s NVLink!
// -----------------------------------------------------------------------------
__global__ void tp4_hier_allreduce_fp32_kernel(
    int32_t rank,
    float* __restrict__ d_buf,
    float* __restrict__ d_my_scratch,
    float* __restrict__ d_nvlink_peer_scratch,
    Tp4CommChannel* __restrict__ my_ch,
    Tp4CommChannel* __restrict__ peer_ch,
    uint32_t* __restrict__ d_epoch,
    int32_t n_elems) {
    __shared__ uint32_t s_ep;
    const uint32_t epoch = next_epoch(d_epoch, &s_ep);
    const int tid = threadIdx.x;
    const bool is_socket_leader = (rank == 0 || rank == 2);
    const int peer_rank = rank ^ 1;
    const int other_leader = (rank == 0) ? 2 : 0;

    const int n4 = n_elems >> 2;
    const bool dbuf = (n_elems <= (HT_AR_MAX_ELEMS >> 1));
    const int32_t slot_off4 = dbuf ? static_cast<int32_t>((epoch & 1u) * (HT_AR_MAX_ELEMS >> 3)) : 0;
    auto* buf4      = reinterpret_cast<float4*>(d_buf);
    auto* my_scr4   = reinterpret_cast<float4*>(d_my_scratch) + slot_off4;
    auto* peer_scr4 = reinterpret_cast<float4*>(d_nvlink_peer_scratch) + slot_off4;

    if (!is_socket_leader) {
        // Followers (GPU 1 & GPU 3): publish partial sum into NVLink scratch
        for (int i = tid; i < n4; i += blockDim.x) {
            my_scr4[i] = buf4[i];
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(&my_ch->arrive_stage1[rank], epoch);
            wait_sys_epoch(&my_ch->arrive_stage3[peer_rank], epoch);
        }
        __syncthreads();
        // Pull final sum directly from leader over 51.56 GB/s NVLink
        for (int i = tid; i < n4; i += blockDim.x) {
            buf4[i] = peer_scr4[i];
        }
        if (!dbuf) {
            __syncthreads();
            if (tid == 0) {
                st_release_sys_u32(&my_ch->arrive_stage3[rank], epoch);
            }
        }
    } else {
        // Leaders (GPU 0 & GPU 2): wait for intra-socket follower on LOCAL NUMA!
        if (tid == 0) {
            wait_sys_epoch(&my_ch->arrive_stage1[peer_rank], epoch);
        }
        __syncthreads();

        // /G5: Posted PCIe Write into PEER NUMA, read/poll 100% on LOCAL NUMA!
        auto* peer_dst4 = reinterpret_cast<float4*>(peer_ch->sock0_sum) + slot_off4;
        auto* my_src4   = reinterpret_cast<float4*>(my_ch->sock0_sum) + slot_off4;

        for (int i = tid; i < n4; i += blockDim.x) {
            float4 a = buf4[i];
            float4 b = peer_scr4[i];
            float4 s = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            buf4[i] = s;
            peer_dst4[i] = s;
        }
        __syncthreads();

        if (tid == 0) {
            st_release_sys_u32(&peer_ch->arrive_stage2[rank], epoch);
            wait_sys_epoch(&my_ch->arrive_stage2[other_leader], epoch);
        }
        __syncthreads();

        for (int i = tid; i < n4; i += blockDim.x) {
            float4 a = buf4[i];
            float4 b = my_src4[i];
            float4 tot = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            buf4[i] = tot;
            my_scr4[i] = tot;
        }
        __syncthreads();

        if (tid == 0) {
            st_release_sys_u32(&my_ch->arrive_stage3[rank], epoch);
            if (!dbuf) {
                wait_sys_epoch(&my_ch->arrive_stage3[peer_rank], epoch);
            }
        }
    }
}


// -----------------------------------------------------------------------------
// SPLIT-HALF 2-CHANNEL FP16 PREFILL ALLREDUCE (32 CTAs, saturates NVLink + DUAL PCIe 0<->2 & 1<->3!)
//   Stage 1 (NVLink Reduce-Scatter, 51.56 GB/s):
//     Rank 0/2 sum [0 .. N/2) from peer -> write to sock{0,1}_half[0 .. N/2)
//     Rank 1/3 sum [N/2 .. N) from peer -> write to sock{0,1}_half[N/2 .. N)
//   Stage 2 (DUAL-LINK Cross-Socket Exchange: 0<->2 AND 1<->3 IN PARALLEL!):
//     Rank 0/2 sum sock0[0..N/2) + sock1[0..N/2) -> publish into d_my_half[0..N/2) & d_buf_fp32[0..N/2)
//     Rank 1/3 sum sock0[N/2..N) + sock1[N/2..N) -> publish into d_my_half[N/2..N) & d_buf_fp32[N/2..N)
//   Stage 3 (NVLink AllGather, 51.56 GB/s):
//     Rank 0/2 pull [N/2..N) from peer -> d_buf_fp32[N/2..N)
//     Rank 1/3 pull [0..N/2) from peer -> d_buf_fp32[0..N/2)
// -----------------------------------------------------------------------------
__global__ void pf_ar_stage0_pack_half_kernel(
    const float* __restrict__ d_buf_fp32, half* __restrict__ d_my_half, int32_t n_elems) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = n_elems >> 3; // 8 floats -> 1 uint4 (8 halfs, 16-byte coalesced!)
    const float4* src = reinterpret_cast<const float4*>(d_buf_fp32);
    uint4* dst = reinterpret_cast<uint4*>(d_my_half);
    for (int i = idx; i < n8; i += gridDim.x * blockDim.x) {
        float4 a = src[i * 2];
        float4 b = src[i * 2 + 1];
        uint4 p;
        auto* h2 = reinterpret_cast<half2*>(&p);
        h2[0] = __floats2half2_rn(a.x, a.y);
        h2[1] = __floats2half2_rn(a.z, a.w);
        h2[2] = __floats2half2_rn(b.x, b.y);
        h2[3] = __floats2half2_rn(b.z, b.w);
        dst[i] = p;
    }
}

__global__ void pf_ar_signal_wait_kernel(
    uint32_t* __restrict__ flags, int32_t my_slot, int32_t wait_slot, uint32_t epoch) {
    if (threadIdx.x == 0) {
        st_release_sys_u32(&flags[my_slot], epoch);
        wait_sys_epoch(&flags[wait_slot], epoch);
    }
}

// Pure-VRAM NVLink 1-Barrier Push Flag (0 PCIe polls, ~0.8 us!)
__global__ void pf_nv_signal_wait_kernel(
    uint32_t* __restrict__ my_vram_flag, uint32_t* __restrict__ peer_vram_flag, uint32_t epoch) {
    if (threadIdx.x == 0) {
        st_release_sys_u32(peer_vram_flag, epoch);
        wait_sys_epoch(my_vram_flag, epoch);
    }
}

// Group-128 INT8 Zero-Redundant-Read Stage 1 (NVLink Reduce-Scatter -> Local FP32 + PCIe INT8!)
//   1 warp = 128 elements -> writes exact FP32 sum to LOCAL d_buf_fp32 (0 PCIe read-back in Stage 2!)
//   AND writes 128B coalesced INT8 + 1 half scale to pinned cross-socket buffer (2.95x LESS PCIe traffic!)
__global__ void __launch_bounds__(256) pf_ar_stage1_nvlink_rs_g128i8_kernel(
    const half* __restrict__ d_my_half, const half* __restrict__ d_peer_half,
    float* __restrict__ d_buf_fp32,
    int8_t* __restrict__ h_my_sock_i8, half* __restrict__ h_my_sock_sc,
    int32_t off_elem, int32_t count_elem) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    const int num_g = count_elem >> 7;
    const int g0_base = off_elem >> 7;

    for (int g = warp_id; g < num_g; g += total_warps) {
        const int base = off_elem + (g << 7);
        uint2 ua = reinterpret_cast<const uint2*>(d_my_half + base)[lane];
        uint2 ub = reinterpret_cast<const uint2*>(d_peer_half + base)[lane];
        float2 fa0 = __half22float2(*reinterpret_cast<const half2*>(&ua.x));
        float2 fa1 = __half22float2(*reinterpret_cast<const half2*>(&ua.y));
        float2 fb0 = __half22float2(*reinterpret_cast<const half2*>(&ub.x));
        float2 fb1 = __half22float2(*reinterpret_cast<const half2*>(&ub.y));
        float4 s = make_float4(fa0.x + fb0.x, fa0.y + fb0.y, fa1.x + fb1.x, fa1.y + fb1.y);
        // Keep exact local socket sum in LOCAL VRAM (eliminates 6.3 MB PCIe read-back in Stage 2!)
        reinterpret_cast<float4*>(d_buf_fp32 + base)[lane] = s;

        float mx = fmaxf(fmaxf(fabsf(s.x), fabsf(s.y)), fmaxf(fabsf(s.z), fabsf(s.w)));
        mx = fmaxf(mx, 1e-8f);
        mx = ht_ar_warp_max_f32(mx);
        float sc = mx / 127.0f;
        float inv = 1.0f / sc;
        if (lane == 0) h_my_sock_sc[g0_base + g] = __float2half(sc);

        int q0 = max(-127, min(127, __float2int_rn(s.x * inv)));
        int q1 = max(-127, min(127, __float2int_rn(s.y * inv)));
        int q2 = max(-127, min(127, __float2int_rn(s.z * inv)));
        int q3 = max(-127, min(127, __float2int_rn(s.w * inv)));
        uint32_t pk = (static_cast<uint32_t>(q0 & 0xFF)) |
                      (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                      (static_cast<uint32_t>(q2 & 0xFF) << 16) |
                      (static_cast<uint32_t>(q3 & 0xFF) << 24);
        reinterpret_cast<uint32_t*>(h_my_sock_i8 + base)[lane] = pk;
    }
}

// Group-128 INT8 Zero-Redundant-Read Stage 2 (Reads ONLY other socket's INT8 over PCIe!)
__global__ void __launch_bounds__(256) pf_ar_stage2_xsock_sum_g128i8_kernel(
    const int8_t* __restrict__ h_other_sock_i8, const half* __restrict__ h_other_sock_sc,
    half* __restrict__ d_my_half, float* __restrict__ d_buf_fp32,
    int32_t off_elem, int32_t count_elem) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    const int num_g = count_elem >> 7;
    const int g0_base = off_elem >> 7;

    for (int g = warp_id; g < num_g; g += total_warps) {
        const int base = off_elem + (g << 7);
        float sc = (lane == 0) ? __half2float(h_other_sock_sc[g0_base + g]) : 0.0f;
        sc = __shfl_sync(0xFFFFFFFFu, sc, 0);

        uint32_t pk = reinterpret_cast<const uint32_t*>(h_other_sock_i8 + base)[lane];
        float4 loc = reinterpret_cast<const float4*>(d_buf_fp32 + base)[lane];
        int8_t b0 = static_cast<int8_t>(pk & 0xFF);
        int8_t b1 = static_cast<int8_t>((pk >> 8) & 0xFF);
        int8_t b2 = static_cast<int8_t>((pk >> 16) & 0xFF);
        int8_t b3 = static_cast<int8_t>((pk >> 24) & 0xFF);
        float4 tot = make_float4(
            fmaf(static_cast<float>(b0), sc, loc.x),
            fmaf(static_cast<float>(b1), sc, loc.y),
            fmaf(static_cast<float>(b2), sc, loc.z),
            fmaf(static_cast<float>(b3), sc, loc.w));
        reinterpret_cast<float4*>(d_buf_fp32 + base)[lane] = tot;

        half2 h0 = __floats2half2_rn(tot.x, tot.y);
        half2 h1 = __floats2half2_rn(tot.z, tot.w);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        reinterpret_cast<uint2*>(d_my_half + base)[lane] = out;
    }
}

__global__ void pf_ar_stage1_nvlink_rs_kernel(
    const half* __restrict__ d_my_half, const half* __restrict__ d_peer_half,
    float* __restrict__ d_buf_fp32, half* __restrict__ h_my_sock_half,
    int32_t off_elem, int32_t count_elem) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = count_elem >> 2;
    const uint2* a4 = reinterpret_cast<const uint2*>(d_my_half + off_elem);
    const uint2* b4 = reinterpret_cast<const uint2*>(d_peer_half + off_elem);
    float4* loc4 = reinterpret_cast<float4*>(d_buf_fp32 + off_elem);
    uint2* dst4 = reinterpret_cast<uint2*>(h_my_sock_half + off_elem);
    for (int i = idx; i < n4; i += gridDim.x * blockDim.x) {
        uint2 ua = a4[i], ub = b4[i];
        float2 fa0 = __half22float2(*reinterpret_cast<const half2*>(&ua.x));
        float2 fa1 = __half22float2(*reinterpret_cast<const half2*>(&ua.y));
        float2 fb0 = __half22float2(*reinterpret_cast<const half2*>(&ub.x));
        float2 fb1 = __half22float2(*reinterpret_cast<const half2*>(&ub.y));
        float4 s = make_float4(fa0.x + fb0.x, fa0.y + fb0.y, fa1.x + fb1.x, fa1.y + fb1.y);
        loc4[i] = s;
        half2 s0 = __floats2half2_rn(s.x, s.y), s1 = __floats2half2_rn(s.z, s.w);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&s0);
        out.y = *reinterpret_cast<const uint32_t*>(&s1);
        dst4[i] = out;
    }
}

__global__ void pf_ar_stage2_xsock_sum_kernel(
    const half* __restrict__ h_other_sock,
    half* __restrict__ d_my_half, float* __restrict__ d_buf_fp32,
    int32_t off_elem, int32_t count_elem) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = count_elem >> 2;
    const uint2* b4 = reinterpret_cast<const uint2*>(h_other_sock + off_elem);
    uint2* dh4 = reinterpret_cast<uint2*>(d_my_half + off_elem);
    float4* df4 = reinterpret_cast<float4*>(d_buf_fp32 + off_elem);
    for (int i = idx; i < n4; i += gridDim.x * blockDim.x) {
        float4 loc = df4[i];
        uint2 ub = b4[i];
        float2 fb0 = __half22float2(*reinterpret_cast<const half2*>(&ub.x));
        float2 fb1 = __half22float2(*reinterpret_cast<const half2*>(&ub.y));
        float4 tot = make_float4(loc.x + fb0.x, loc.y + fb0.y, loc.z + fb1.x, loc.w + fb1.y);
        df4[i] = tot;
        half2 h0 = __floats2half2_rn(tot.x, tot.y);
        half2 h1 = __floats2half2_rn(tot.z, tot.w);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        dh4[i] = out;
    }
}

// Pure-FP16 Zero-Stage0 Group-128 INT8 Cross-Socket AllReduce Kernels (2.57x less HBM!)
__global__ void __launch_bounds__(256) pf_ar_stage1_nvlink_rs_g128i8_fp16_kernel(
    const half* __restrict__ d_my_half, const half* __restrict__ d_peer_half,
    half* __restrict__ d_loc_half, int8_t* __restrict__ h_my_sock_i8, half* __restrict__ h_my_sock_sc,
    int32_t off_elem, int32_t count_elem) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    const int num_g   = count_elem >> 7;
    const int g0_base = off_elem >> 7;

    for (int g = warp_id; g < num_g; g += total_warps) {
        const int base = off_elem + (g << 7);
        uint2 ua = reinterpret_cast<const uint2*>(d_my_half + base)[lane];
        uint2 ub = reinterpret_cast<const uint2*>(d_peer_half + base)[lane];
        float2 fa0 = __half22float2(*reinterpret_cast<const half2*>(&ua.x));
        float2 fa1 = __half22float2(*reinterpret_cast<const half2*>(&ua.y));
        float2 fb0 = __half22float2(*reinterpret_cast<const half2*>(&ub.x));
        float2 fb1 = __half22float2(*reinterpret_cast<const half2*>(&ub.y));
        float4 s = make_float4(fa0.x + fb0.x, fa0.y + fb0.y, fa1.x + fb1.x, fa1.y + fb1.y);

        half2 lh0 = __floats2half2_rn(s.x, s.y);
        half2 lh1 = __floats2half2_rn(s.z, s.w);
        uint2 lpk;
        lpk.x = *reinterpret_cast<const uint32_t*>(&lh0);
        lpk.y = *reinterpret_cast<const uint32_t*>(&lh1);
        reinterpret_cast<uint2*>(d_loc_half + base)[lane] = lpk;

        float mx = fmaxf(fmaxf(fabsf(s.x), fabsf(s.y)), fmaxf(fabsf(s.z), fabsf(s.w)));
        mx = fmaxf(mx, 1e-8f);
        mx = ht_ar_warp_max_f32(mx);
        float sc = mx / 127.0f;
        float inv = 1.0f / sc;
        if (lane == 0) h_my_sock_sc[g0_base + g] = __float2half(sc);

        int q0 = max(-127, min(127, __float2int_rn(s.x * inv)));
        int q1 = max(-127, min(127, __float2int_rn(s.y * inv)));
        int q2 = max(-127, min(127, __float2int_rn(s.z * inv)));
        int q3 = max(-127, min(127, __float2int_rn(s.w * inv)));
        uint32_t pk = (static_cast<uint32_t>(q0 & 0xFF)) |
                      (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                      (static_cast<uint32_t>(q2 & 0xFF) << 16) |
                      (static_cast<uint32_t>(q3 & 0xFF) << 24);
        reinterpret_cast<uint32_t*>(h_my_sock_i8 + base)[lane] = pk;
    }
}

__global__ void __launch_bounds__(256) pf_ar_stage2_xsock_sum_g128i8_fp16_kernel(
    const int8_t* __restrict__ h_other_sock_i8, const half* __restrict__ h_other_sock_sc,
    const half* __restrict__ d_loc_half, half* __restrict__ d_my_half,
    int32_t off_elem, int32_t count_elem) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    const int num_g   = count_elem >> 7;
    const int g0_base = off_elem >> 7;

    for (int g = warp_id; g < num_g; g += total_warps) {
        const int base = off_elem + (g << 7);
        float sc = (lane == 0) ? __half2float(h_other_sock_sc[g0_base + g]) : 0.0f;
        sc = __shfl_sync(0xFFFFFFFFu, sc, 0);

        uint32_t pk = reinterpret_cast<const uint32_t*>(h_other_sock_i8 + base)[lane];
        uint2 lu    = reinterpret_cast<const uint2*>(d_loc_half + base)[lane];
        float2 l0 = __half22float2(*reinterpret_cast<const half2*>(&lu.x));
        float2 l1 = __half22float2(*reinterpret_cast<const half2*>(&lu.y));
        int8_t b0 = static_cast<int8_t>(pk & 0xFF);
        int8_t b1 = static_cast<int8_t>((pk >> 8) & 0xFF);
        int8_t b2 = static_cast<int8_t>((pk >> 16) & 0xFF);
        int8_t b3 = static_cast<int8_t>((pk >> 24) & 0xFF);
        half2 h0 = __floats2half2_rn(fmaf(static_cast<float>(b0), sc, l0.x),
                                     fmaf(static_cast<float>(b1), sc, l0.y));
        half2 h1 = __floats2half2_rn(fmaf(static_cast<float>(b2), sc, l1.x),
                                     fmaf(static_cast<float>(b3), sc, l1.y));
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        reinterpret_cast<uint2*>(d_my_half + base)[lane] = out;
    }
}

__global__ void __launch_bounds__(256) pf_ar_stage3_nvlink_ag_fp16_kernel(
    const half* __restrict__ d_peer_half, half* __restrict__ d_my_half,
    int32_t off_elem, int32_t count_elem) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n8  = count_elem >> 3;
    const uint4* p8 = reinterpret_cast<const uint4*>(d_peer_half + off_elem);
    uint4* m8       = reinterpret_cast<uint4*>(d_my_half + off_elem);
    for (int i = idx; i < n8; i += gridDim.x * blockDim.x) m8[i] = p8[i];
}

__global__ void pf_ar_stage3_nvlink_ag_kernel(
    const half* __restrict__ d_peer_half, float* __restrict__ d_buf_fp32,
    int32_t off_elem, int32_t count_elem) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = count_elem >> 3; // 16-byte uint4 NVLink burst!
    const uint4* p8 = reinterpret_cast<const uint4*>(d_peer_half + off_elem);
    float4* df4 = reinterpret_cast<float4*>(d_buf_fp32 + off_elem);
    for (int i = idx; i < n8; i += gridDim.x * blockDim.x) {
        uint4 u = p8[i];
        const auto* hp = reinterpret_cast<const half2*>(&u);
        float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
        float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
        df4[i * 2]     = make_float4(f0.x, f0.y, f1.x, f1.y);
        df4[i * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
}

// =============================================================================
// Universal N-Rank (N = 2, 3, 4) Coherent PCIe 4.0 Spin-AllReduce Kernels
//   - 1 single system-scope barrier per AllReduce (double-buffered, 100% race-free!)
//   - Zero NVLink / P2P requirement; 100% HIP/CUDA Graph capturable!
//   - Lives in CPU L3 cache (1.5 MiB total) for ~4-6 us M=1 AllReduce latency!
// =============================================================================
__global__ void __launch_bounds__(256) pcie_allreduce_fp32_kernel(
    int32_t rank, int32_t num_gpus,
    float* __restrict__ d_buf,
    Tp4CommChannel* __restrict__ ch,
    uint32_t* __restrict__ d_epoch,
    int32_t n_elems) {
    __shared__ uint32_t s_ep;
    const uint32_t ep = next_epoch(d_epoch, &s_ep);
    const int tid = threadIdx.x;
    const int slot = static_cast<int>(ep & 1u);
    float* my_slot = reinterpret_cast<float*>(ch->pcie_slots[rank][slot]);

    for (int i = tid; i < n_elems; i += 256) my_slot[i] = d_buf[i];
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(&ch->arrive_stage1[rank], ep);
        for (int p = 0; p < num_gpus; ++p) {
            if (p != rank) wait_sys_epoch(&ch->arrive_stage1[p], ep);
        }
    }
    __syncthreads();

    for (int i = tid; i < n_elems; i += 256) {
        float acc = 0.0f;
        for (int p = 0; p < num_gpus; ++p) {
            acc += (p == rank) ? d_buf[i] : reinterpret_cast<const float*>(ch->pcie_slots[p][slot])[i];
        }
        d_buf[i] = acc;
    }
}

__global__ void __launch_bounds__(256) pcie_p2p_allreduce_fp32_kernel(
    int32_t rank, int32_t num_gpus,
    float* __restrict__ d_buf,
    uint8_t* __restrict__ my_inbox,
    uint8_t* __restrict__ dst_p0,
    uint8_t* __restrict__ dst_p1,
    uint8_t* __restrict__ dst_p2,
    uint32_t* __restrict__ my_flags,
    uint32_t* __restrict__ peer_f0,
    uint32_t* __restrict__ peer_f1,
    uint32_t* __restrict__ peer_f2,
    uint32_t* __restrict__ d_epoch,
    int32_t n_elems) {
    __shared__ uint32_t s_ep;
    const uint32_t ep = next_epoch(d_epoch, &s_ep);
    const int tid = threadIdx.x;
    const int num_peers = num_gpus - 1;
    const size_t slot_stride_f = static_cast<size_t>(HT_AR_MAX_ELEMS) >> 1; // bytes = HT_AR_MAX_ELEMS*2 = FP32*slot_stride_f
    const size_t ep_off_f = static_cast<size_t>(ep & 1u) * static_cast<size_t>(num_peers) * slot_stride_f;
    if (dst_p0) { float* d = reinterpret_cast<float*>(dst_p0) + ep_off_f; for (int i = tid; i < n_elems; i += 256) d[i] = d_buf[i]; }
    if (dst_p1) { float* d = reinterpret_cast<float*>(dst_p1) + ep_off_f; for (int i = tid; i < n_elems; i += 256) d[i] = d_buf[i]; }
    if (dst_p2) { float* d = reinterpret_cast<float*>(dst_p2) + ep_off_f; for (int i = tid; i < n_elems; i += 256) d[i] = d_buf[i]; }
    __syncthreads();
    if (tid == 0) {
        if (peer_f0) st_release_sys_u32(peer_f0, ep);
        if (peer_f1) st_release_sys_u32(peer_f1, ep);
        if (peer_f2) st_release_sys_u32(peer_f2, ep);
        for (int p = 0; p < num_gpus; ++p) if (p != rank) wait_sys_epoch(&my_flags[p], ep);
    }
    __syncthreads();
    const float* in_base = reinterpret_cast<const float*>(my_inbox) + ep_off_f;
    for (int i = tid; i < n_elems; i += 256) {
        float acc = 0.0f;
        for (int r_id = 0; r_id < num_gpus; ++r_id) {
            acc += (r_id == rank)
                ? d_buf[i]
                : in_base[static_cast<size_t>((r_id < rank) ? r_id : (r_id - 1)) * slot_stride_f + i];
        }
        d_buf[i] = acc;
    }
}

__global__ void __launch_bounds__(512) pcie_p2p_allreduce_fp16_kernel(
    int32_t rank, int32_t num_gpus,
    float* __restrict__ d_buf_fp32,
    float* __restrict__ d_streams_M4D,
    const float* __restrict__ d_h_post_M4,
    const float* __restrict__ d_post_norm_w,
    uint8_t* __restrict__ my_inbox,
    uint8_t* __restrict__ dst_p0,
    uint8_t* __restrict__ dst_p1,
    uint8_t* __restrict__ dst_p2,
    uint32_t* __restrict__ my_flags,
    uint32_t* __restrict__ peer_f0,
    uint32_t* __restrict__ peer_f1,
    uint32_t* __restrict__ peer_f2,
    uint32_t* __restrict__ d_epoch,
    int32_t M, int32_t D, float rms_eps, bool fuse_ihc) {
    __shared__ uint32_t s_ep;
    __shared__ float s_red[16];
    __shared__ float s_hp[4];
    const int m    = static_cast<int>(blockIdx.x); // 0..M-1 (1 CTA per row -> M-way CU parallel!)
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t ep = next_epoch(&d_epoch[m], &s_ep);
    const int num_peers = num_gpus - 1;
    const int D8 = D >> 3;
    const int row_u4_off = m * D8;
    const size_t slot_stride_u4 = static_cast<size_t>(HT_AR_MAX_ELEMS) >> 3;
    const size_t ep_off_u4 = static_cast<size_t>(ep & 1u) * static_cast<size_t>(num_peers) * slot_stride_u4;

    // 1. Pack local row `m` FP32 -> uint4 (8 FP16) ONCE in registers/LDS, emit contiguous per-peer PCIe 4.0 WC bursts!
    //    Non-interleaved per-peer writes preserve RDNA 3 Write-Combining coalescing (~2x faster on 3x 7900 XTX at M>=4!).
    __shared__ uint4 s_pk[512];
    const float4* src4 = reinterpret_cast<const float4*>(d_buf_fp32);
    uint4* d0 = dst_p0 ? (reinterpret_cast<uint4*>(dst_p0) + ep_off_u4) : nullptr;
    uint4* d1 = dst_p1 ? (reinterpret_cast<uint4*>(dst_p1) + ep_off_u4) : nullptr;
    uint4* d2 = dst_p2 ? (reinterpret_cast<uint4*>(dst_p2) + ep_off_u4) : nullptr;
    float4 reg_a = make_float4(0, 0, 0, 0), reg_b = make_float4(0, 0, 0, 0);
    if (D8 <= 512) {
        if (tid < D8) {
            const int g8 = row_u4_off + tid;
            reg_a = src4[g8 * 2];
            reg_b = src4[g8 * 2 + 1];
            uint4 pk; half2* hp = reinterpret_cast<half2*>(&pk);
            hp[0] = __floats2half2_rn(reg_a.x, reg_a.y); hp[1] = __floats2half2_rn(reg_a.z, reg_a.w);
            hp[2] = __floats2half2_rn(reg_b.x, reg_b.y); hp[3] = __floats2half2_rn(reg_b.z, reg_b.w);
            s_pk[tid] = pk;
        }
        __syncthreads();
        if (d0 && tid < D8) d0[row_u4_off + tid] = s_pk[tid];
        if (d1) { __syncthreads(); if (tid < D8) d1[row_u4_off + tid] = s_pk[tid]; }
        if (d2) { __syncthreads(); if (tid < D8) d2[row_u4_off + tid] = s_pk[tid]; }
    } else {
        for (int i = tid; i < D8; i += 512) {
            const int g8 = row_u4_off + i;
            float4 a = src4[g8 * 2], b = src4[g8 * 2 + 1];
            uint4 pk; half2* hp = reinterpret_cast<half2*>(&pk);
            hp[0] = __floats2half2_rn(a.x, a.y); hp[1] = __floats2half2_rn(a.z, a.w);
            hp[2] = __floats2half2_rn(b.x, b.y); hp[3] = __floats2half2_rn(b.z, b.w);
            if (d0) d0[g8] = pk;
            if (d1) d1[g8] = pk;
            if (d2) d2[g8] = pk;
        }
    }
    __syncthreads();

    // 2. Per-Row Strict PCIe Posted-Write Barrier (same CU, same ordering domain -> zero inter-CTA sync!)
    const int fl_off = m * 4;
    if (tid == 0) {
        if (peer_f0) st_release_sys_u32(peer_f0 + fl_off, ep);
        if (peer_f1) st_release_sys_u32(peer_f1 + fl_off, ep);
        if (peer_f2) st_release_sys_u32(peer_f2 + fl_off, ep);
        for (int p = 0; p < num_gpus; ++p) {
            if (p != rank) wait_sys_epoch(&my_flags[fl_off + p], ep);
        }
    }
    __syncthreads();

    // 3. Bit-Identical Canonical Rank-Order Reduction (r=0..N-1 from identical FP16 operands -> 0 MoE Router skew!)
    const uint4* in_base = reinterpret_cast<const uint4*>(my_inbox) + ep_off_u4;
    if (fuse_ihc) {
        const int D4 = D >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(d_post_norm_w);
        if (tid < 4) s_hp[tid] = d_h_post_M4[m * 4 + tid];
        float4 wa = (tid < D8 && d_post_norm_w) ? __ldg(&w4[tid * 2])     : make_float4(1, 1, 1, 1);
        float4 wb = (tid < D8 && d_post_norm_w) ? __ldg(&w4[tid * 2 + 1]) : make_float4(1, 1, 1, 1);
        float sq = 0.0f;
        reg_a = make_float4(0, 0, 0, 0);
        reg_b = make_float4(0, 0, 0, 0);
        if (tid < D8) {
            const int g8 = row_u4_off + tid;
            for (int r_id = 0; r_id < num_gpus; ++r_id) {
                uint4 pk = (r_id == rank)
                    ? s_pk[tid]
                    : in_base[static_cast<size_t>((r_id < rank) ? r_id : (r_id - 1)) * slot_stride_u4 + g8];
                const half2* hp = reinterpret_cast<const half2*>(&pk);
                float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
                float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
                reg_a.x += f0.x; reg_a.y += f0.y; reg_a.z += f1.x; reg_a.w += f1.y;
                reg_b.x += f2.x; reg_b.y += f2.y; reg_b.z += f3.x; reg_b.w += f3.y;
            }
            sq = fmaf(reg_a.x, reg_a.x, fmaf(reg_a.y, reg_a.y, fmaf(reg_a.z, reg_a.z, fmaf(reg_a.w, reg_a.w,
                 fmaf(reg_b.x, reg_b.x, fmaf(reg_b.y, reg_b.y, fmaf(reg_b.z, reg_b.z, reg_b.w * reg_b.w)))))));
        }
        sq = ht_ar_warp_sum_f32(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 16) ? s_red[lane] : 0.0f;
            t = ht_ar_halfwarp16_sum_f32(t);
            if (lane == 0) s_red[0] = d_post_norm_w ? rsqrtf(t / static_cast<float>(D) + rms_eps) : 1.0f;
        }
        __syncthreads();
        if (tid < D8) {
            const float inv = s_red[0];
            float4 na = make_float4(reg_a.x * inv * wa.x, reg_a.y * inv * wa.y, reg_a.z * inv * wa.z, reg_a.w * inv * wa.w);
            float4 nb = make_float4(reg_b.x * inv * wb.x, reg_b.y * inv * wb.y, reg_b.z * inv * wb.z, reg_b.w * inv * wb.w);
            float4* st4 = reinterpret_cast<float4*>(d_streams_M4D + static_cast<size_t>(m) * 4 * D);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float hp = s_hp[s];
                float4 s0 = st4[s * D4 + tid * 2];
                float4 s1 = st4[s * D4 + tid * 2 + 1];
                st4[s * D4 + tid * 2]     = make_float4(fmaf(hp, na.x, s0.x), fmaf(hp, na.y, s0.y),
                                                        fmaf(hp, na.z, s0.z), fmaf(hp, na.w, s0.w));
                st4[s * D4 + tid * 2 + 1] = make_float4(fmaf(hp, nb.x, s1.x), fmaf(hp, nb.y, s1.y),
                                                        fmaf(hp, nb.z, s1.z), fmaf(hp, nb.w, s1.w));
            }
        }
        return;
    }

    float4* dst4 = reinterpret_cast<float4*>(d_buf_fp32);
    if (D8 <= 512) {
        if (tid < D8) {
            const int g8 = row_u4_off + tid;
            reg_a = make_float4(0, 0, 0, 0);
            reg_b = make_float4(0, 0, 0, 0);
            for (int r_id = 0; r_id < num_gpus; ++r_id) {
                uint4 pk = (r_id == rank)
                    ? s_pk[tid]
                    : in_base[static_cast<size_t>((r_id < rank) ? r_id : (r_id - 1)) * slot_stride_u4 + g8];
                const half2* hp = reinterpret_cast<const half2*>(&pk);
                float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
                float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
                reg_a.x += f0.x; reg_a.y += f0.y; reg_a.z += f1.x; reg_a.w += f1.y;
                reg_b.x += f2.x; reg_b.y += f2.y; reg_b.z += f3.x; reg_b.w += f3.y;
            }
            dst4[g8 * 2]     = reg_a;
            dst4[g8 * 2 + 1] = reg_b;
        }
    } else {
        for (int i = tid; i < D8; i += 512) {
            const int g8 = row_u4_off + i;
            float4 sa = dst4[g8 * 2], sb = dst4[g8 * 2 + 1];
            uint4 my_pk; half2* mhp = reinterpret_cast<half2*>(&my_pk);
            mhp[0] = __floats2half2_rn(sa.x, sa.y); mhp[1] = __floats2half2_rn(sa.z, sa.w);
            mhp[2] = __floats2half2_rn(sb.x, sb.y); mhp[3] = __floats2half2_rn(sb.z, sb.w);
            float4 a = make_float4(0, 0, 0, 0), b = make_float4(0, 0, 0, 0);
            for (int r_id = 0; r_id < num_gpus; ++r_id) {
                uint4 pk = (r_id == rank)
                    ? my_pk
                    : in_base[static_cast<size_t>((r_id < rank) ? r_id : (r_id - 1)) * slot_stride_u4 + g8];
                const half2* hp = reinterpret_cast<const half2*>(&pk);
                float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
                float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
                a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
                b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
            }
            dst4[g8 * 2]     = a;
            dst4[g8 * 2 + 1] = b;
        }
    }
}

// 2-Stage Halving-Doubling RS+AG 4-GPU PCIe 4.0 P2P AllReduce (M=1..32, D<=4096, D%16==0):
//   Stage 1 (0<->1, 2<->3): 1:1 half-row Reduce-Scatter  (0.5x bytes, 0 collision)
//   Stage 2 (0<->2, 1<->3): 1:1 half-row Cross-Reduce    (0.5x bytes, 0 collision)
//   Stage 3 (0<->1, 2<->3): 1:1 half-row AllGather       (0.5x bytes, 0 collision)
//   -> 1.5x total bytes (HALF of 3.0x A2A), 100% WC-coalesced: 4.0x faster @ M=7, 9.6x faster @ M=16 on 4x 7900 XTX!
__global__ void __launch_bounds__(512) pcie_p2p_allreduce_4gpu_rsag_fp16_kernel(
    int32_t rank,
    float* __restrict__ d_buf_fp32,
    float* __restrict__ d_streams_M4D,
    const float* __restrict__ d_h_post_M4,
    const float* __restrict__ d_post_norm_w,
    uint8_t* __restrict__ my_inbox,
    uint8_t* __restrict__ p1_inbox,
    uint8_t* __restrict__ p2_inbox,
    uint32_t* __restrict__ my_flags,
    uint32_t* __restrict__ p1_flags,
    uint32_t* __restrict__ p2_flags,
    uint32_t* __restrict__ d_epoch,
    int32_t M, int32_t D, float rms_eps, bool fuse_ihc) {
    __shared__ uint32_t s_ep;
    __shared__ float s_red[16];
    __shared__ float s_hp[4];
    const int m    = static_cast<int>(blockIdx.x);
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint32_t ep = next_epoch(&d_epoch[m], &s_ep);
    const int D8 = D >> 3;
    const int half_d = D8 >> 1;
    const int row_u4_off = m * D8;
    const int g8 = row_u4_off + tid;
    const size_t slot_stride_u4 = static_cast<size_t>(HT_AR_MAX_ELEMS) >> 3;
    const size_t ep_off_u4 = static_cast<size_t>(ep & 1u) * 3ULL * slot_stride_u4;
    const int keep1_off = (rank & 1) * half_d;
    const int send1_off = ((rank ^ 1) & 1) * half_d;
    const int fl = m * 4;

    const float4* src4 = reinterpret_cast<const float4*>(d_buf_fp32);
    float4 reg_a = make_float4(0, 0, 0, 0), reg_b = make_float4(0, 0, 0, 0);
    if (tid < D8) {
        reg_a = src4[g8 * 2];
        reg_b = src4[g8 * 2 + 1];
    }

    // Stage 1: send peer p1's half -> p1 slot 0
    if (tid >= send1_off && tid < send1_off + half_d) {
        uint4 pk; half2* hp = reinterpret_cast<half2*>(&pk);
        hp[0] = __floats2half2_rn(reg_a.x, reg_a.y); hp[1] = __floats2half2_rn(reg_a.z, reg_a.w);
        hp[2] = __floats2half2_rn(reg_b.x, reg_b.y); hp[3] = __floats2half2_rn(reg_b.z, reg_b.w);
        (reinterpret_cast<uint4*>(p1_inbox) + ep_off_u4)[g8] = pk;
    }
    __syncthreads();
    if (tid == 0) { st_release_sys_u32(p1_flags + fl + 0, ep); wait_sys_epoch(my_flags + fl + 0, ep); }
    __syncthreads();

    // Stage 2: reduce my half with p1, then send reduced half -> p2 slot 1 (round self->FP16 for bit-parity!)
    if (tid >= keep1_off && tid < keep1_off + half_d) {
        uint4 pk = (reinterpret_cast<const uint4*>(my_inbox) + ep_off_u4)[g8];
        const half2* hp = reinterpret_cast<const half2*>(&pk);
        float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
        float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
        reg_a.x += f0.x; reg_a.y += f0.y; reg_a.z += f1.x; reg_a.w += f1.y;
        reg_b.x += f2.x; reg_b.y += f2.y; reg_b.z += f3.x; reg_b.w += f3.y;
        uint4 pk2; half2* hp2 = reinterpret_cast<half2*>(&pk2);
        hp2[0] = __floats2half2_rn(reg_a.x, reg_a.y); hp2[1] = __floats2half2_rn(reg_a.z, reg_a.w);
        hp2[2] = __floats2half2_rn(reg_b.x, reg_b.y); hp2[3] = __floats2half2_rn(reg_b.z, reg_b.w);
        (reinterpret_cast<uint4*>(p2_inbox) + ep_off_u4 + slot_stride_u4)[g8] = pk2;
        // Unpack exact sent FP16 so Stage 3 sums identical FP16 operands on BOTH (0,2) and (1,3)!
        float2 s0 = __half22float2(hp2[0]), s1 = __half22float2(hp2[1]);
        float2 s2 = __half22float2(hp2[2]), s3 = __half22float2(hp2[3]);
        reg_a = make_float4(s0.x, s0.y, s1.x, s1.y);
        reg_b = make_float4(s2.x, s2.y, s3.x, s3.y);
    }
    __syncthreads();
    if (tid == 0) { st_release_sys_u32(p2_flags + fl + 1, ep); wait_sys_epoch(my_flags + fl + 1, ep); }
    __syncthreads();

    // Stage 3: reduce my half with p2 (final!), publish FP16 -> p1 slot 2 AND unpack exact FP16 locally!
    // Guaranteeing 100.000000% bit-identical output across ALL 4 GPUs (0 MoE Top-16 Router skew!)
    if (tid >= keep1_off && tid < keep1_off + half_d) {
        uint4 pk = (reinterpret_cast<const uint4*>(my_inbox) + ep_off_u4 + slot_stride_u4)[g8];
        const half2* hp = reinterpret_cast<const half2*>(&pk);
        float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
        float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
        reg_a.x += f0.x; reg_a.y += f0.y; reg_a.z += f1.x; reg_a.w += f1.y;
        reg_b.x += f2.x; reg_b.y += f2.y; reg_b.z += f3.x; reg_b.w += f3.y;
        uint4 pk3; half2* hp3 = reinterpret_cast<half2*>(&pk3);
        hp3[0] = __floats2half2_rn(reg_a.x, reg_a.y); hp3[1] = __floats2half2_rn(reg_a.z, reg_a.w);
        hp3[2] = __floats2half2_rn(reg_b.x, reg_b.y); hp3[3] = __floats2half2_rn(reg_b.z, reg_b.w);
        (reinterpret_cast<uint4*>(p1_inbox) + ep_off_u4 + 2ULL * slot_stride_u4)[g8] = pk3;
        float2 q0 = __half22float2(hp3[0]), q1 = __half22float2(hp3[1]);
        float2 q2 = __half22float2(hp3[2]), q3 = __half22float2(hp3[3]);
        reg_a = make_float4(q0.x, q0.y, q1.x, q1.y);
        reg_b = make_float4(q2.x, q2.y, q3.x, q3.y);
    }
    __syncthreads();
    if (tid == 0) { st_release_sys_u32(p1_flags + fl + 2, ep); wait_sys_epoch(my_flags + fl + 2, ep); }
    __syncthreads();

    if (tid >= send1_off && tid < send1_off + half_d) {
        uint4 pk = (reinterpret_cast<const uint4*>(my_inbox) + ep_off_u4 + 2ULL * slot_stride_u4)[g8];
        const half2* hp = reinterpret_cast<const half2*>(&pk);
        float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
        float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
        reg_a = make_float4(f0.x, f0.y, f1.x, f1.y);
        reg_b = make_float4(f2.x, f2.y, f3.x, f3.y);
    }

    if (fuse_ihc) {
        const int D4 = D >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(d_post_norm_w);
        if (tid < 4) s_hp[tid] = d_h_post_M4[m * 4 + tid];
        float4 wa = (tid < D8 && d_post_norm_w) ? __ldg(&w4[tid * 2])     : make_float4(1, 1, 1, 1);
        float4 wb = (tid < D8 && d_post_norm_w) ? __ldg(&w4[tid * 2 + 1]) : make_float4(1, 1, 1, 1);
        float sq = 0.0f;
        if (tid < D8) {
            sq = fmaf(reg_a.x, reg_a.x, fmaf(reg_a.y, reg_a.y, fmaf(reg_a.z, reg_a.z, fmaf(reg_a.w, reg_a.w,
                 fmaf(reg_b.x, reg_b.x, fmaf(reg_b.y, reg_b.y, fmaf(reg_b.z, reg_b.z, reg_b.w * reg_b.w)))))));
        }
        sq = ht_ar_warp_sum_f32(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 16) ? s_red[lane] : 0.0f;
            t = ht_ar_halfwarp16_sum_f32(t);
            if (lane == 0) s_red[0] = d_post_norm_w ? rsqrtf(t / static_cast<float>(D) + rms_eps) : 1.0f;
        }
        __syncthreads();
        if (tid < D8) {
            const float inv = s_red[0];
            float4 na = make_float4(reg_a.x * inv * wa.x, reg_a.y * inv * wa.y, reg_a.z * inv * wa.z, reg_a.w * inv * wa.w);
            float4 nb = make_float4(reg_b.x * inv * wb.x, reg_b.y * inv * wb.y, reg_b.z * inv * wb.z, reg_b.w * inv * wb.w);
            float4* st4 = reinterpret_cast<float4*>(d_streams_M4D + static_cast<size_t>(m) * 4 * D);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float hp = s_hp[s];
                float4 s0 = st4[s * D4 + tid * 2];
                float4 s1 = st4[s * D4 + tid * 2 + 1];
                st4[s * D4 + tid * 2]     = make_float4(fmaf(hp, na.x, s0.x), fmaf(hp, na.y, s0.y),
                                                        fmaf(hp, na.z, s0.z), fmaf(hp, na.w, s0.w));
                st4[s * D4 + tid * 2 + 1] = make_float4(fmaf(hp, nb.x, s1.x), fmaf(hp, nb.y, s1.y),
                                                        fmaf(hp, nb.z, s1.z), fmaf(hp, nb.w, s1.w));
            }
        }
        return;
    }

    if (tid < D8) {
        float4* dst4 = reinterpret_cast<float4*>(d_buf_fp32);
        dst4[g8 * 2]     = reg_a;
        dst4[g8 * 2 + 1] = reg_b;
    }
}

__global__ void __launch_bounds__(512) pcie_p2p_allreduce_4gpu_rsag_resadd_kernel(
    int32_t rank,
    float* __restrict__ d_buf_fp32,
    float* __restrict__ d_h_MD,
    const float* __restrict__ d_post_norm_w,
    uint8_t* __restrict__ my_inbox,
    uint8_t* __restrict__ p1_inbox,
    uint8_t* __restrict__ p2_inbox,
    uint32_t* __restrict__ my_flags,
    uint32_t* __restrict__ p1_flags,
    uint32_t* __restrict__ p2_flags,
    uint32_t* __restrict__ d_epoch,
    int32_t M, int32_t D, float rms_eps) {
    __shared__ uint32_t s_ep;
    __shared__ float s_red[16];
    const int m    = static_cast<int>(blockIdx.x);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t ep = next_epoch(&d_epoch[m], &s_ep);
    const int D8 = D >> 3;
    const int half_d = D8 >> 1;
    const int g8 = m * D8 + tid;
    const size_t slot_stride_u4 = static_cast<size_t>(HT_AR_MAX_ELEMS) >> 3;
    const size_t ep_off_u4 = static_cast<size_t>(ep & 1u) * 3ULL * slot_stride_u4;
    const int keep1_off = (rank & 1) * half_d;
    const int send1_off = ((rank ^ 1) & 1) * half_d;
    const int fl = m * 4;

    const float4* src4 = reinterpret_cast<const float4*>(d_buf_fp32);
    float4 reg_a = make_float4(0, 0, 0, 0), reg_b = make_float4(0, 0, 0, 0);
    if (tid < D8) { reg_a = src4[g8 * 2]; reg_b = src4[g8 * 2 + 1]; }

    if (tid >= send1_off && tid < send1_off + half_d) {
        uint4 pk; half2* hp = reinterpret_cast<half2*>(&pk);
        hp[0] = __floats2half2_rn(reg_a.x, reg_a.y); hp[1] = __floats2half2_rn(reg_a.z, reg_a.w);
        hp[2] = __floats2half2_rn(reg_b.x, reg_b.y); hp[3] = __floats2half2_rn(reg_b.z, reg_b.w);
        (reinterpret_cast<uint4*>(p1_inbox) + ep_off_u4)[g8] = pk;
    }
    __syncthreads();
    if (tid == 0) { st_release_sys_u32(p1_flags + fl + 0, ep); wait_sys_epoch(my_flags + fl + 0, ep); }
    __syncthreads();

    if (tid >= keep1_off && tid < keep1_off + half_d) {
        uint4 pk = (reinterpret_cast<const uint4*>(my_inbox) + ep_off_u4)[g8];
        const half2* hp = reinterpret_cast<const half2*>(&pk);
        float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
        float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
        reg_a.x += f0.x; reg_a.y += f0.y; reg_a.z += f1.x; reg_a.w += f1.y;
        reg_b.x += f2.x; reg_b.y += f2.y; reg_b.z += f3.x; reg_b.w += f3.y;
        uint4 pk2; half2* hp2 = reinterpret_cast<half2*>(&pk2);
        hp2[0] = __floats2half2_rn(reg_a.x, reg_a.y); hp2[1] = __floats2half2_rn(reg_a.z, reg_a.w);
        hp2[2] = __floats2half2_rn(reg_b.x, reg_b.y); hp2[3] = __floats2half2_rn(reg_b.z, reg_b.w);
        (reinterpret_cast<uint4*>(p2_inbox) + ep_off_u4 + slot_stride_u4)[g8] = pk2;
        float2 s0 = __half22float2(hp2[0]), s1 = __half22float2(hp2[1]);
        float2 s2 = __half22float2(hp2[2]), s3 = __half22float2(hp2[3]);
        reg_a = make_float4(s0.x, s0.y, s1.x, s1.y);
        reg_b = make_float4(s2.x, s2.y, s3.x, s3.y);
    }
    __syncthreads();
    if (tid == 0) { st_release_sys_u32(p2_flags + fl + 1, ep); wait_sys_epoch(my_flags + fl + 1, ep); }
    __syncthreads();

    if (tid >= keep1_off && tid < keep1_off + half_d) {
        uint4 pk = (reinterpret_cast<const uint4*>(my_inbox) + ep_off_u4 + slot_stride_u4)[g8];
        const half2* hp = reinterpret_cast<const half2*>(&pk);
        float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
        float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
        reg_a.x += f0.x; reg_a.y += f0.y; reg_a.z += f1.x; reg_a.w += f1.y;
        reg_b.x += f2.x; reg_b.y += f2.y; reg_b.z += f3.x; reg_b.w += f3.y;
        uint4 pk3; half2* hp3 = reinterpret_cast<half2*>(&pk3);
        hp3[0] = __floats2half2_rn(reg_a.x, reg_a.y); hp3[1] = __floats2half2_rn(reg_a.z, reg_a.w);
        hp3[2] = __floats2half2_rn(reg_b.x, reg_b.y); hp3[3] = __floats2half2_rn(reg_b.z, reg_b.w);
        (reinterpret_cast<uint4*>(p1_inbox) + ep_off_u4 + 2ULL * slot_stride_u4)[g8] = pk3;
        float2 q0 = __half22float2(hp3[0]), q1 = __half22float2(hp3[1]);
        float2 q2 = __half22float2(hp3[2]), q3 = __half22float2(hp3[3]);
        reg_a = make_float4(q0.x, q0.y, q1.x, q1.y);
        reg_b = make_float4(q2.x, q2.y, q3.x, q3.y);
    }
    __syncthreads();
    if (tid == 0) { st_release_sys_u32(p1_flags + fl + 2, ep); wait_sys_epoch(my_flags + fl + 2, ep); }
    __syncthreads();

    if (tid >= send1_off && tid < send1_off + half_d) {
        uint4 pk = (reinterpret_cast<const uint4*>(my_inbox) + ep_off_u4 + 2ULL * slot_stride_u4)[g8];
        const half2* hp = reinterpret_cast<const half2*>(&pk);
        float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
        float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
        reg_a = make_float4(f0.x, f0.y, f1.x, f1.y);
        reg_b = make_float4(f2.x, f2.y, f3.x, f3.y);
    }

    const float4* w4 = reinterpret_cast<const float4*>(d_post_norm_w);
    float4* h4 = reinterpret_cast<float4*>(d_h_MD + static_cast<size_t>(m) * D);
    float sq = 0.0f;
    if (tid < D8) {
        if (d_post_norm_w) {
            sq = fmaf(reg_a.x, reg_a.x, fmaf(reg_a.y, reg_a.y, fmaf(reg_a.z, reg_a.z, fmaf(reg_a.w, reg_a.w,
                 fmaf(reg_b.x, reg_b.x, fmaf(reg_b.y, reg_b.y, fmaf(reg_b.z, reg_b.z, reg_b.w * reg_b.w)))))));
        } else {
            float4 ha = h4[tid * 2], hb = h4[tid * 2 + 1];
            h4[tid * 2]     = make_float4(ha.x + reg_a.x, ha.y + reg_a.y, ha.z + reg_a.z, ha.w + reg_a.w);
            h4[tid * 2 + 1] = make_float4(hb.x + reg_b.x, hb.y + reg_b.y, hb.z + reg_b.z, hb.w + reg_b.w);
        }
    }
    if (d_post_norm_w) {
        sq = ht_ar_warp_sum_f32(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 16) ? s_red[lane] : 0.0f;
            t = ht_ar_halfwarp16_sum_f32(t);
            if (lane == 0) s_red[0] = d_post_norm_w ? rsqrtf(t / static_cast<float>(D) + rms_eps) : 1.0f;
        }
        __syncthreads();
        if (tid < D8) {
            const float inv = s_red[0];
            float4 wa = __ldg(&w4[tid * 2]), wb = __ldg(&w4[tid * 2 + 1]);
            float4 ha = h4[tid * 2], hb = h4[tid * 2 + 1];
            h4[tid * 2]     = make_float4(fmaf(reg_a.x * inv, wa.x, ha.x), fmaf(reg_a.y * inv, wa.y, ha.y),
                                          fmaf(reg_a.z * inv, wa.z, ha.z), fmaf(reg_a.w * inv, wa.w, ha.w));
            h4[tid * 2 + 1] = make_float4(fmaf(reg_b.x * inv, wb.x, hb.x), fmaf(reg_b.y * inv, wb.y, hb.y),
                                          fmaf(reg_b.z * inv, wb.z, hb.z), fmaf(reg_b.w * inv, wb.w, hb.w));
        }
    }
}

__global__ void __launch_bounds__(512) pcie_p2p_allreduce_smallM_fp16_resadd_kernel(
    int32_t rank, int32_t num_gpus,
    float* __restrict__ d_buf_fp32,
    float* __restrict__ d_h_MD,
    const float* __restrict__ d_post_norm_w,
    uint8_t* __restrict__ my_inbox,
    uint8_t* __restrict__ dst_p0,
    uint8_t* __restrict__ dst_p1,
    uint8_t* __restrict__ dst_p2,
    uint32_t* __restrict__ my_flags,
    uint32_t* __restrict__ peer_f0,
    uint32_t* __restrict__ peer_f1,
    uint32_t* __restrict__ peer_f2,
    uint32_t* __restrict__ d_epoch,
    int32_t M, int32_t D, float rms_eps) {
    __shared__ uint32_t s_ep;
    __shared__ float s_red[16];
    const int m    = static_cast<int>(blockIdx.x); // 0..M-1 (M-way row-parallel!)
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t ep = next_epoch(&d_epoch[m], &s_ep);
    const int num_peers = num_gpus - 1;
    const int D8 = D >> 3;
    const int row_u4_off = m * D8;
    const size_t slot_stride_u4 = static_cast<size_t>(HT_AR_MAX_ELEMS) >> 3;
    const size_t ep_off_u4 = static_cast<size_t>(ep & 1u) * static_cast<size_t>(num_peers) * slot_stride_u4;

    const float4* src4 = reinterpret_cast<const float4*>(d_buf_fp32);
    uint4* d0 = dst_p0 ? (reinterpret_cast<uint4*>(dst_p0) + ep_off_u4) : nullptr;
    uint4* d1 = dst_p1 ? (reinterpret_cast<uint4*>(dst_p1) + ep_off_u4) : nullptr;
    uint4* d2 = dst_p2 ? (reinterpret_cast<uint4*>(dst_p2) + ep_off_u4) : nullptr;
    float4 reg_a = make_float4(0, 0, 0, 0), reg_b = make_float4(0, 0, 0, 0);
    uint4 my_pk = make_uint4(0, 0, 0, 0);
    if (tid < D8) {
        const int g8 = row_u4_off + tid;
        reg_a = src4[g8 * 2];
        reg_b = src4[g8 * 2 + 1];
        half2* hp = reinterpret_cast<half2*>(&my_pk);
        hp[0] = __floats2half2_rn(reg_a.x, reg_a.y); hp[1] = __floats2half2_rn(reg_a.z, reg_a.w);
        hp[2] = __floats2half2_rn(reg_b.x, reg_b.y); hp[3] = __floats2half2_rn(reg_b.z, reg_b.w);
        if (d0) d0[g8] = my_pk;
        if (d1) d1[g8] = my_pk;
        if (d2) d2[g8] = my_pk;
    }
    __syncthreads();
    const int fl_off = m * 4;
    if (tid == 0) {
        if (peer_f0) st_release_sys_u32(peer_f0 + fl_off, ep);
        if (peer_f1) st_release_sys_u32(peer_f1 + fl_off, ep);
        if (peer_f2) st_release_sys_u32(peer_f2 + fl_off, ep);
        for (int p = 0; p < num_gpus; ++p) {
            if (p != rank) wait_sys_epoch(&my_flags[fl_off + p], ep);
        }
    }
    __syncthreads();

    const uint4* in_base = reinterpret_cast<const uint4*>(my_inbox) + ep_off_u4;
    const float4* w4 = reinterpret_cast<const float4*>(d_post_norm_w);
    float4* h4 = reinterpret_cast<float4*>(d_h_MD + static_cast<size_t>(m) * D);
    float sq = 0.0f;
    if (tid < D8) {
        const int g8 = row_u4_off + tid;
        reg_a = make_float4(0, 0, 0, 0);
        reg_b = make_float4(0, 0, 0, 0);
        for (int r_id = 0; r_id < num_gpus; ++r_id) {
            uint4 pk = (r_id == rank)
                ? my_pk
                : in_base[static_cast<size_t>((r_id < rank) ? r_id : (r_id - 1)) * slot_stride_u4 + g8];
            const half2* hp = reinterpret_cast<const half2*>(&pk);
            float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
            float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
            reg_a.x += f0.x; reg_a.y += f0.y; reg_a.z += f1.x; reg_a.w += f1.y;
            reg_b.x += f2.x; reg_b.y += f2.y; reg_b.z += f3.x; reg_b.w += f3.y;
        }
        if (d_post_norm_w) {
            sq = fmaf(reg_a.x, reg_a.x, fmaf(reg_a.y, reg_a.y, fmaf(reg_a.z, reg_a.z, fmaf(reg_a.w, reg_a.w,
                 fmaf(reg_b.x, reg_b.x, fmaf(reg_b.y, reg_b.y, fmaf(reg_b.z, reg_b.z, reg_b.w * reg_b.w)))))));
        } else {
            float4 ha = h4[tid * 2], hb = h4[tid * 2 + 1];
            h4[tid * 2]     = make_float4(ha.x + reg_a.x, ha.y + reg_a.y, ha.z + reg_a.z, ha.w + reg_a.w);
            h4[tid * 2 + 1] = make_float4(hb.x + reg_b.x, hb.y + reg_b.y, hb.z + reg_b.z, hb.w + reg_b.w);
        }
    }
    if (d_post_norm_w) {
        sq = ht_ar_warp_sum_f32(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 16) ? s_red[lane] : 0.0f;
            t = ht_ar_halfwarp16_sum_f32(t);
            if (lane == 0) s_red[0] = d_post_norm_w ? rsqrtf(t / static_cast<float>(D) + rms_eps) : 1.0f;
        }
        __syncthreads();
        if (tid < D8) {
            const float inv = s_red[0];
            float4 wa = __ldg(&w4[tid * 2]), wb = __ldg(&w4[tid * 2 + 1]);
            float4 ha = h4[tid * 2], hb = h4[tid * 2 + 1];
            h4[tid * 2]     = make_float4(fmaf(reg_a.x * inv, wa.x, ha.x), fmaf(reg_a.y * inv, wa.y, ha.y),
                                          fmaf(reg_a.z * inv, wa.z, ha.z), fmaf(reg_a.w * inv, wa.w, ha.w));
            h4[tid * 2 + 1] = make_float4(fmaf(reg_b.x * inv, wb.x, hb.x), fmaf(reg_b.y * inv, wb.y, hb.y),
                                          fmaf(reg_b.z * inv, wb.z, hb.z), fmaf(reg_b.w * inv, wb.w, hb.w));
        }
    }
}

__global__ void __launch_bounds__(512) pcie_allreduce_fp16_kernel(
    int32_t rank, int32_t num_gpus,
    float* __restrict__ d_buf_fp32,
    Tp4CommChannel* __restrict__ ch,
    uint32_t* __restrict__ d_epoch,
    int32_t n_elems) {
    __shared__ uint32_t s_ep;
    const uint32_t ep = next_epoch(d_epoch, &s_ep);
    const int tid = threadIdx.x;
    const int slot = static_cast<int>(ep & 1u);
    const int n8 = n_elems >> 3;

    const float4* src4 = reinterpret_cast<const float4*>(d_buf_fp32);
    uint4* my8 = reinterpret_cast<uint4*>(ch->pcie_slots[rank][slot]);
    for (int i = tid; i < n8; i += 512) {
        float4 a = src4[i * 2];
        float4 b = src4[i * 2 + 1];
        uint4 pk;
        half2* hp = reinterpret_cast<half2*>(&pk);
        hp[0] = __floats2half2_rn(a.x, a.y);
        hp[1] = __floats2half2_rn(a.z, a.w);
        hp[2] = __floats2half2_rn(b.x, b.y);
        hp[3] = __floats2half2_rn(b.z, b.w);
        my8[i] = pk;
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(&ch->arrive_stage1[rank], ep);
        for (int p = 0; p < num_gpus; ++p) {
            if (p != rank) wait_sys_epoch(&ch->arrive_stage1[p], ep);
        }
    }
    __syncthreads();

    float4* dst4 = reinterpret_cast<float4*>(d_buf_fp32);
    for (int i = tid; i < n8; i += 512) {
        float4 a = make_float4(0, 0, 0, 0), b = make_float4(0, 0, 0, 0);
        for (int p = 0; p < num_gpus; ++p) {
            uint4 pk = reinterpret_cast<const uint4*>(ch->pcie_slots[p][slot])[i];
            const half2* hp = reinterpret_cast<const half2*>(&pk);
            float2 f0 = __half22float2(hp[0]);
            float2 f1 = __half22float2(hp[1]);
            float2 f2 = __half22float2(hp[2]);
            float2 f3 = __half22float2(hp[3]);
            a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
            b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
        }
        dst4[i * 2]     = a;
        dst4[i * 2 + 1] = b;
    }
}

__global__ void __launch_bounds__(512) pcie_allreduce_smallM_fp16_resadd_kernel(
    int32_t rank, int32_t num_gpus,
    float* __restrict__ d_buf_fp32,
    float* __restrict__ d_h_MD,
    const float* __restrict__ d_post_norm_w,
    Tp4CommChannel* __restrict__ ch,
    uint32_t* __restrict__ d_epoch,
    int32_t M, int32_t D, float rms_eps) {
    __shared__ uint32_t s_ep;
    __shared__ float s_red[16];
    const uint32_t ep = next_epoch(d_epoch, &s_ep);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = static_cast<int>(ep & 1u);
    const int n8   = (M * D) >> 3;

    const float4* src4 = reinterpret_cast<const float4*>(d_buf_fp32);
    uint4* my8 = reinterpret_cast<uint4*>(ch->pcie_slots[rank][slot]);
    for (int i = tid; i < n8; i += 512) {
        float4 a = src4[i * 2];
        float4 b = src4[i * 2 + 1];
        uint4 pk;
        half2* hp = reinterpret_cast<half2*>(&pk);
        hp[0] = __floats2half2_rn(a.x, a.y);
        hp[1] = __floats2half2_rn(a.z, a.w);
        hp[2] = __floats2half2_rn(b.x, b.y);
        hp[3] = __floats2half2_rn(b.z, b.w);
        my8[i] = pk;
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(&ch->arrive_stage1[rank], ep);
        for (int p = 0; p < num_gpus; ++p) {
            if (p != rank) wait_sys_epoch(&ch->arrive_stage1[p], ep);
        }
    }
    __syncthreads();

    const int D8 = D >> 3;
    for (int m = 0; m < M; ++m) {
        float4* b4 = reinterpret_cast<float4*>(d_buf_fp32 + static_cast<size_t>(m) * D);
        float4* h4 = reinterpret_cast<float4*>(d_h_MD     + static_cast<size_t>(m) * D);
        float sq = 0.0f;
        for (int i = tid; i < D8; i += 512) {
            const int g8 = m * D8 + i;
            float4 a = b4[i * 2];
            float4 b = b4[i * 2 + 1];
            for (int p = 0; p < num_gpus; ++p) {
                if (p == rank) continue;
                uint4 pk = reinterpret_cast<const uint4*>(ch->pcie_slots[p][slot])[g8];
                const half2* hp = reinterpret_cast<const half2*>(&pk);
                float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
                float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
                a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
                b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
            }
            if (d_post_norm_w) {
                b4[i * 2] = a; b4[i * 2 + 1] = b;
                sq = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, sq))));
                sq = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, sq))));
            } else {
                float4 ha = h4[i * 2], hb = h4[i * 2 + 1];
                h4[i * 2]     = make_float4(ha.x + a.x, ha.y + a.y, ha.z + a.z, ha.w + a.w);
                h4[i * 2 + 1] = make_float4(hb.x + b.x, hb.y + b.y, hb.z + b.z, hb.w + b.w);
            }
        }
        if (d_post_norm_w) {
            sq = ht_ar_warp_sum_f32(sq);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                float t = (lane < 16) ? s_red[lane] : 0.0f;
                t = ht_ar_halfwarp16_sum_f32(t);
                if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(D) + rms_eps);
            }
            __syncthreads();
            const float inv = s_red[0];
            const float4* w4 = reinterpret_cast<const float4*>(d_post_norm_w);
            for (int i = tid; i < D8; i += 512) {
                float4 a = b4[i * 2], b = b4[i * 2 + 1];
                float4 wa = __ldg(&w4[i * 2]), wb = __ldg(&w4[i * 2 + 1]);
                float4 ha = h4[i * 2], hb = h4[i * 2 + 1];
                h4[i * 2]     = make_float4(fmaf(a.x * inv, wa.x, ha.x), fmaf(a.y * inv, wa.y, ha.y),
                                            fmaf(a.z * inv, wa.z, ha.z), fmaf(a.w * inv, wa.w, ha.w));
                h4[i * 2 + 1] = make_float4(fmaf(b.x * inv, wb.x, hb.x), fmaf(b.y * inv, wb.y, hb.y),
                                            fmaf(b.z * inv, wb.z, hb.z), fmaf(b.w * inv, wb.w, hb.w));
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256) pcie_pf_pack_f32_to_slot_kernel(
    const float* __restrict__ src_fp32, half* __restrict__ dst_slot, int32_t n_elems) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n8 = n_elems >> 3;
    const float4* s4 = reinterpret_cast<const float4*>(src_fp32);
    uint4* d8 = reinterpret_cast<uint4*>(dst_slot);
    for (int i = idx; i < n8; i += gridDim.x * blockDim.x) {
        float4 a = s4[i * 2], b = s4[i * 2 + 1];
        uint4 pk;
        half2* hp = reinterpret_cast<half2*>(&pk);
        hp[0] = __floats2half2_rn(a.x, a.y);
        hp[1] = __floats2half2_rn(a.z, a.w);
        hp[2] = __floats2half2_rn(b.x, b.y);
        hp[3] = __floats2half2_rn(b.z, b.w);
        d8[i] = pk;
    }
}

__global__ void __launch_bounds__(256) pcie_pf_copy_f16_to_slot_kernel(
    const half* __restrict__ src_fp16, half* __restrict__ dst_slot, int32_t n_elems) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n8 = n_elems >> 3;
    const uint4* s8 = reinterpret_cast<const uint4*>(src_fp16);
    uint4* d8 = reinterpret_cast<uint4*>(dst_slot);
    for (int i = idx; i < n8; i += gridDim.x * blockDim.x) d8[i] = s8[i];
}

__global__ void pcie_pf_barrier_kernel(
    uint32_t* __restrict__ flags, int32_t rank, int32_t num_gpus, uint32_t ep) {
    if (threadIdx.x != 0) return;
    st_release_sys_u32(&flags[rank], ep);
    for (int p = 0; p < num_gpus; ++p) {
        if (p != rank) wait_sys_epoch(&flags[p], ep);
    }
}

__global__ void pcie_pf_p2p_barrier_1to1_kernel(
    uint32_t* __restrict__ my_flag, uint32_t* __restrict__ peer_flag, uint32_t ep) {
    if (threadIdx.x != 0) return;
    st_release_sys_u32(peer_flag, ep);
    wait_sys_epoch(my_flag, ep);
}

__global__ void __launch_bounds__(256) pcie_pf_unpack_local_p2p_g128i8_kernel(
    const uint8_t* __restrict__ in0,
    float* __restrict__ d_buf_fp32,
    int32_t n_elems) {
    const int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_g = (gridDim.x * blockDim.x) >> 3;
    const int g_id = tid_g >> 3;
    const int sub  = tid_g & 7;
    const int num_g = n_elems >> 7;
    auto dec4 = [](uint32_t pk, float sc) -> float4 {
        return make_float4(
            static_cast<float>(static_cast<int8_t>(pk & 0xFF)) * sc,
            static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFF)) * sc,
            static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFF)) * sc,
            static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFF)) * sc);
    };
    for (int g = g_id; g < num_g; g += total_g) {
        const int base = (g << 7) + (sub << 4);
        const size_t u4_idx = static_cast<size_t>(base) >> 4;
        float sc = (sub == 0) ? __half2float(reinterpret_cast<const half*>(in0 + n_elems)[g]) : 0.0f;
        sc = __shfl_sync(0xFFFFFFFFu, sc, 0, 8);
        const uint4 pk4 = reinterpret_cast<const uint4*>(in0)[u4_idx];
        float4* bp = reinterpret_cast<float4*>(d_buf_fp32 + base);
        bp[0] = dec4(pk4.x, sc);
        bp[1] = dec4(pk4.y, sc);
        bp[2] = dec4(pk4.z, sc);
        bp[3] = dec4(pk4.w, sc);
    }
}

__global__ void pcie_pf_p2p_barrier_kernel(
    uint32_t* __restrict__ my_flags,
    uint32_t* __restrict__ peer_f0,
    uint32_t* __restrict__ peer_f1,
    uint32_t* __restrict__ peer_f2,
    int32_t rank, int32_t num_gpus, uint32_t ep) {
    if (threadIdx.x != 0) return;
    // Strict PCIe Posted-Write Ordering: writing flag to EACH peer's OWN uncached VRAM BAR
    // guarantees all prior posted payload writes to that peer's BAR have completed first!
    if (peer_f0) st_release_sys_u32(peer_f0, ep);
    if (peer_f1) st_release_sys_u32(peer_f1, ep);
    if (peer_f2) st_release_sys_u32(peer_f2, ep);
    for (int p = 0; p < num_gpus; ++p) {
        if (p != rank) wait_sys_epoch(&my_flags[p], ep);
    }
}

__global__ void __launch_bounds__(256) pcie_pf_pack_local_g128i8_kernel(
    const float* __restrict__ src_fp32,
    uint8_t* __restrict__ local_packed,
    int32_t n_elems) {
    // Quantize FP32 -> Group-128 INT8 + FP16 scale into LOCAL cached VRAM @ 960 GB/s!
    // Layout: [0..n_elems): int8 data (16B aligned); [n_elems..): half scales (padded to 16B!)
    const int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_g = (gridDim.x * blockDim.x) >> 3;
    const int g_id = tid_g >> 3;
    const int sub  = tid_g & 7;
    const int num_g = n_elems >> 7;
    auto pack4 = [](float4 v, float inv) -> uint32_t {
        const int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
        return (static_cast<uint32_t>(q0 & 0xFF)) |
               (static_cast<uint32_t>(q1 & 0xFF) << 8) |
               (static_cast<uint32_t>(q2 & 0xFF) << 16) |
               (static_cast<uint32_t>(q3 & 0xFF) << 24);
    };
    for (int g = g_id; g < num_g; g += total_g) {
        const int base = (g << 7) + (sub << 4);
        const float4* sp = reinterpret_cast<const float4*>(src_fp32 + base);
        const float4 s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3];
        float mx = fmaxf(fmaxf(fmaxf(fabsf(s0.x), fabsf(s0.y)), fmaxf(fabsf(s0.z), fabsf(s0.w))),
                         fmaxf(fmaxf(fabsf(s1.x), fabsf(s1.y)), fmaxf(fabsf(s1.z), fabsf(s1.w))));
        float m2 = fmaxf(fmaxf(fmaxf(fabsf(s2.x), fabsf(s2.y)), fmaxf(fabsf(s2.z), fabsf(s2.w))),
                         fmaxf(fmaxf(fabsf(s3.x), fabsf(s3.y)), fmaxf(fabsf(s3.z), fabsf(s3.w))));
        mx = fmaxf(fmaxf(mx, m2), 1e-8f);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off, 8));
        const float sc  = mx / 127.0f;
        const float inv = 1.0f / sc;
        const uint4 pk4 = make_uint4(pack4(s0, inv), pack4(s1, inv), pack4(s2, inv), pack4(s3, inv));
        reinterpret_cast<uint4*>(local_packed)[static_cast<size_t>(base) >> 4] = pk4;
        if (sub == 0) reinterpret_cast<half*>(local_packed + n_elems)[g] = __float2half(sc);
    }
}

__global__ void __launch_bounds__(256) pcie_pf_bcast_seq_u4_kernel(
    const uint8_t* __restrict__ local_packed,
    uint8_t* __restrict__ dst_p0,
    uint8_t* __restrict__ dst_p1,
    uint8_t* __restrict__ dst_p2,
    size_t n_u4) {
    // Contiguous per-block 128-bit uint4 Posted PCIe 4.0 Writes (4 blocks = optimal WC-buffer coalescing):
    //   - Measured 1.65x faster than 64-block strided writes on 3x RX 7900 XTX (18.6 vs 11.4 GB/s/GPU)
    //   - Uses only 4/96 CUs (4% of GPU), leaving 96% of CUs free for overlapped O_proj / SharedDown+RUP!
    const size_t chunk = (n_u4 + gridDim.x - 1) / gridDim.x;
    const size_t beg = static_cast<size_t>(blockIdx.x) * chunk;
    const size_t end = (beg + chunk < n_u4) ? (beg + chunk) : n_u4;
    const uint4* src = reinterpret_cast<const uint4*>(local_packed);
    if (dst_p0) {
        uint4* d = reinterpret_cast<uint4*>(dst_p0);
        for (size_t i = beg + threadIdx.x; i < end; i += blockDim.x) d[i] = src[i];
    }
    if (dst_p1) {
        uint4* d = reinterpret_cast<uint4*>(dst_p1);
        for (size_t i = beg + threadIdx.x; i < end; i += blockDim.x) d[i] = src[i];
    }
    if (dst_p2) {
        uint4* d = reinterpret_cast<uint4*>(dst_p2);
        for (size_t i = beg + threadIdx.x; i < end; i += blockDim.x) d[i] = src[i];
    }
}

__global__ void __launch_bounds__(256) pcie_pf_sum_local_p2p_g128i8_kernel(
    int32_t num_srcs,
    const uint8_t* __restrict__ in0,
    const uint8_t* __restrict__ in1,
    const uint8_t* __restrict__ in2,
    const uint8_t* __restrict__ in3,
    float* __restrict__ d_buf_fp32,
    int32_t n_elems,
    bool overwrite_zero = false) {
    // 8 threads = 1 group of 128 elems -> 128-bit uint4 coalesced local VRAM read @ 960 GB/s!
    const int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_g = (gridDim.x * blockDim.x) >> 3;
    const int g_id = tid_g >> 3;
    const int sub  = tid_g & 7;
    const int num_g = n_elems >> 7;
    const uint8_t* inboxes[4] = {in0, in1, in2, in3};
    auto acc4 = [](float4& t, uint32_t pk, float sc) {
        t.x = fmaf(static_cast<float>(static_cast<int8_t>(pk & 0xFF)), sc, t.x);
        t.y = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFF)), sc, t.y);
        t.z = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFF)), sc, t.z);
        t.w = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFF)), sc, t.w);
    };
    for (int g = g_id; g < num_g; g += total_g) {
        const int base = (g << 7) + (sub << 4);
        const size_t u4_idx = static_cast<size_t>(base) >> 4;
        float4* bp = reinterpret_cast<float4*>(d_buf_fp32 + base);
        float4 t0 = overwrite_zero ? make_float4(0, 0, 0, 0) : bp[0];
        float4 t1 = overwrite_zero ? make_float4(0, 0, 0, 0) : bp[1];
        float4 t2 = overwrite_zero ? make_float4(0, 0, 0, 0) : bp[2];
        float4 t3 = overwrite_zero ? make_float4(0, 0, 0, 0) : bp[3];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p >= num_srcs) break;
            const uint8_t* ib = inboxes[p];
            float sc = (sub == 0) ? __half2float(reinterpret_cast<const half*>(ib + n_elems)[g]) : 0.0f;
            sc = __shfl_sync(0xFFFFFFFFu, sc, 0, 8);
            const uint4 pk4 = reinterpret_cast<const uint4*>(ib)[u4_idx];
            acc4(t0, pk4.x, sc);
            acc4(t1, pk4.y, sc);
            acc4(t2, pk4.z, sc);
            acc4(t3, pk4.w, sc);
        }
        bp[0] = t0; bp[1] = t1; bp[2] = t2; bp[3] = t3;
    }
}

__global__ void __launch_bounds__(256) pcie_pf_pack_f32_to_g128i8_slot_kernel(
    const float* __restrict__ src_fp32, uint8_t* __restrict__ dst_slot, int32_t n_elems) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    const int num_g = n_elems >> 7;
    int8_t* dst_i8 = reinterpret_cast<int8_t*>(dst_slot);
    half*   dst_sc = reinterpret_cast<half*>(dst_slot + n_elems);
    for (int g = warp_id; g < num_g; g += total_warps) {
        const int base = g << 7;
        const float4 s = reinterpret_cast<const float4*>(src_fp32 + base)[lane];
        float mx = fmaxf(fmaxf(fabsf(s.x), fabsf(s.y)), fmaxf(fabsf(s.z), fabsf(s.w)));
        mx = fmaxf(mx, 1e-8f);
        mx = ht_ar_warp_max_f32(mx);
        const float sc  = mx / 127.0f;
        const float inv = 1.0f / sc;
        if (lane == 0) dst_sc[g] = __float2half(sc);
        const int q0 = max(-127, min(127, __float2int_rn(s.x * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(s.y * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(s.z * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(s.w * inv)));
        const uint32_t pk = (static_cast<uint32_t>(q0 & 0xFF)) |
                            (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                            (static_cast<uint32_t>(q2 & 0xFF) << 16) |
                            (static_cast<uint32_t>(q3 & 0xFF) << 24);
        reinterpret_cast<uint32_t*>(dst_i8 + base)[lane] = pk;
    }
}

__global__ void __launch_bounds__(256) pcie_pf_sum_g128i8_slots_to_f32_kernel(
    int32_t rank, int32_t num_gpus,
    const uint8_t* __restrict__ s0, const uint8_t* __restrict__ s1,
    const uint8_t* __restrict__ s2, const uint8_t* __restrict__ s3,
    float* __restrict__ d_buf_fp32, int32_t n_elems) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    const int num_g = n_elems >> 7;
    const uint8_t* slots[4] = {s0, s1, s2, s3};
    for (int g = warp_id; g < num_g; g += total_warps) {
        const int base = g << 7;
        float4 tot = make_float4(0, 0, 0, 0);
        for (int p = 0; p < num_gpus; ++p) {
            const int8_t* pi8 = reinterpret_cast<const int8_t*>(slots[p]);
            const half*   psc = reinterpret_cast<const half*>(slots[p] + n_elems);
            float sc = (lane == 0) ? __half2float(psc[g]) : 0.0f;
            sc = __shfl_sync(0xFFFFFFFFu, sc, 0);
            const uint32_t pk = reinterpret_cast<const uint32_t*>(pi8 + base)[lane];
            const int8_t b0 = static_cast<int8_t>(pk & 0xFF);
            const int8_t b1 = static_cast<int8_t>((pk >> 8) & 0xFF);
            const int8_t b2 = static_cast<int8_t>((pk >> 16) & 0xFF);
            const int8_t b3 = static_cast<int8_t>((pk >> 24) & 0xFF);
            tot.x = fmaf(static_cast<float>(b0), sc, tot.x);
            tot.y = fmaf(static_cast<float>(b1), sc, tot.y);
            tot.z = fmaf(static_cast<float>(b2), sc, tot.z);
            tot.w = fmaf(static_cast<float>(b3), sc, tot.w);
        }
        reinterpret_cast<float4*>(d_buf_fp32 + base)[lane] = tot;
    }
}

__global__ void __launch_bounds__(256) pcie_pf_sum_slots_to_f32_kernel(
    int32_t rank, int32_t num_gpus,
    const half* __restrict__ s0, const half* __restrict__ s1,
    const half* __restrict__ s2, const half* __restrict__ s3,
    float* __restrict__ d_buf_fp32, int32_t n_elems) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n8 = n_elems >> 3;
    const half* slots[4] = {s0, s1, s2, s3};
    float4* dst4 = reinterpret_cast<float4*>(d_buf_fp32);
    for (int i = idx; i < n8; i += gridDim.x * blockDim.x) {
        float4 a = dst4[i * 2], b = dst4[i * 2 + 1];
        for (int p = 0; p < num_gpus; ++p) {
            if (p == rank) continue;
            uint4 pk = reinterpret_cast<const uint4*>(slots[p])[i];
            const half2* hp = reinterpret_cast<const half2*>(&pk);
            float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
            float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
            a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
            b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
        }
        dst4[i * 2]     = a;
        dst4[i * 2 + 1] = b;
    }
}

__global__ void __launch_bounds__(256) pcie_pf_sum_slots_to_f16_kernel(
    int32_t rank, int32_t num_gpus,
    const half* __restrict__ s0, const half* __restrict__ s1,
    const half* __restrict__ s2, const half* __restrict__ s3,
    half* __restrict__ d_my_fp16, int32_t n_elems) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n8 = n_elems >> 3;
    const half* slots[4] = {s0, s1, s2, s3};
    uint4* dst8 = reinterpret_cast<uint4*>(d_my_fp16);
    for (int i = idx; i < n8; i += gridDim.x * blockDim.x) {
        uint4 mpk = dst8[i];
        const half2* mh = reinterpret_cast<const half2*>(&mpk);
        float2 a0 = __half22float2(mh[0]), a1 = __half22float2(mh[1]);
        float2 a2 = __half22float2(mh[2]), a3 = __half22float2(mh[3]);
        for (int p = 0; p < num_gpus; ++p) {
            if (p == rank) continue;
            uint4 pk = reinterpret_cast<const uint4*>(slots[p])[i];
            const half2* hp = reinterpret_cast<const half2*>(&pk);
            float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
            float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
            a0.x += f0.x; a0.y += f0.y; a1.x += f1.x; a1.y += f1.y;
            a2.x += f2.x; a2.y += f2.y; a3.x += f3.x; a3.y += f3.y;
        }
        uint4 out;
        half2* oh = reinterpret_cast<half2*>(&out);
        oh[0] = __floats2half2_rn(a0.x, a0.y);
        oh[1] = __floats2half2_rn(a1.x, a1.y);
        oh[2] = __floats2half2_rn(a2.x, a2.y);
        oh[3] = __floats2half2_rn(a3.x, a3.y);
        dst8[i] = out;
    }
}

// 0-Barrier Local-Only equivalents for pcie_only_ mode (when q_a/kv_a/router/routed_down/routed_up are replicated!)
__global__ void __launch_bounds__(256) local_qa_norm_quant_kernel(
    const float* __restrict__ d_qa, const float* __restrict__ qa_norm_w,
    int8_t* __restrict__ out_qa_i8, float* __restrict__ out_qa_sc,
    int32_t M, float rms_eps) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    __shared__ float s_red[8];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float4* w4 = reinterpret_cast<const float4*>(qa_norm_w);
    const int idx4 = (warp << 5) + lane;
    const float4 w = __ldg(&w4[idx4]);
    const float4 x = reinterpret_cast<const float4*>(d_qa + static_cast<size_t>(m) * 1024)[idx4];
    float sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, x.w * x.w)));
    sq = ht_ar_warp_sum_f32(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) t += __shfl_down_sync(0xFFFFFFFFu, t, off);
        if (lane == 0) s_red[0] = rsqrtf(t * (1.0f / 1024.0f) + rms_eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    const float v0 = x.x * inv * w.x, v1 = x.y * inv * w.y, v2 = x.z * inv * w.z, v3 = x.w * inv * w.w;
    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    mx = ht_ar_warp_max_f32(mx);
    const float sc = fmaxf(mx, 1e-8f) * (1.0f / 127.0f);
    const float isc = 1.0f / sc;
    if (lane == 0) out_qa_sc[m * 8 + warp] = sc;
    uint32_t b0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v0 * isc))) & 0xFF);
    uint32_t b1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v1 * isc))) & 0xFF);
    uint32_t b2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v2 * isc))) & 0xFF);
    uint32_t b3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v3 * isc))) & 0xFF);
    reinterpret_cast<uint32_t*>(out_qa_i8 + static_cast<size_t>(m) * 1024)[idx4] =
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__global__ void __launch_bounds__(256) local_router_topk_kernel(
    const float* __restrict__ d_router, const float* __restrict__ router_bias,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int32_t M, int32_t num_experts, int32_t topk, float scaling_factor) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    __shared__ float    s_warp_val[8];
    __shared__ int32_t  s_warp_idx[8];
    __shared__ float    s_top_prob[16];
    __shared__ int32_t  s_top_id[16];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e0 = tid, e1 = tid + 256;
    const float b0 = (router_bias && e0 < num_experts) ? __ldg(&router_bias[e0]) : 0.0f;
    const float b1 = (router_bias && e1 < num_experts) ? __ldg(&router_bias[e1]) : 0.0f;
    const float* rm = d_router + static_cast<size_t>(m) * num_experts;
    float p0 = (e0 < num_experts) ? (1.0f / (1.0f + __expf(-rm[e0]))) : 0.0f;
    float p1 = (e1 < num_experts) ? (1.0f / (1.0f + __expf(-rm[e1]))) : 0.0f;
    float s0 = (e0 < num_experts) ? (p0 + b0) : -1e30f;
    float s1 = (e1 < num_experts) ? (p1 + b1) : -1e30f;
    for (int k = 0; k < topk; ++k) {
        float bv = (s1 > s0) ? s1 : s0;
        int32_t bi = (s1 > s0) ? e1 : e0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_warp_val[warp] = bv; s_warp_idx[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float gv = (lane < 8) ? s_warp_val[lane] : -1e30f;
            int32_t gi = (lane < 8) ? s_warp_idx[lane] : 999999;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, gv, off);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, gi, off);
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            if (lane == 0) s_top_id[k] = gi;
        }
        __syncthreads();
        const int32_t win = s_top_id[k];
        if (e0 == win) { s_top_prob[k] = p0; s0 = -1e30f; }
        else if (e1 == win) { s_top_prob[k] = p1; s1 = -1e30f; }
    }
    __syncthreads();
    if (tid < topk) {
        float sum_w = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) if (k < topk) sum_w += s_top_prob[k];
        const float inv = (sum_w > 1e-12f) ? (scaling_factor / sum_w) : 0.0f;
        out_ids[m * topk + tid]     = s_top_id[tid];
        out_weights[m * topk + tid] = s_top_prob[tid] * inv;
    }
}

__global__ void __launch_bounds__(256) local_dual_quant_unc_kernel(
    const half*  __restrict__ A_fp16, int8_t* __restrict__ A_i8, float* __restrict__ A_sc, int32_t K1,
    const float* __restrict__ B_fp32, int8_t* __restrict__ B_i8, float* __restrict__ B_sc, int32_t K2,
    int32_t M,
    const float* __restrict__ q_ffn_2xK1,
    float*       __restrict__ alpha_M2_out) {
    const int m    = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto pack4_i8 = [](float x, float y, float z, float w, float inv) -> uint32_t {
        uint32_t b0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(x * inv))) & 0xFF);
        uint32_t b1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y * inv))) & 0xFF);
        uint32_t b2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(z * inv))) & 0xFF);
        uint32_t b3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(w * inv))) & 0xFF);
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };
    const int ngA = K1 >> 7;
    const int gA0 = m * ngA;
    for (int lg = warp; lg < ngA; lg += 8) {
        const int g = gA0 + lg;
        const int base = g << 7;
        uint2 u = reinterpret_cast<const uint2*>(A_fp16 + base)[lane];
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        float mx = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        mx = ht_ar_warp_max_f32(mx);
        float sc = fmaxf(mx, 1e-8f) / 127.0f;
        float inv = 1.0f / sc;
        reinterpret_cast<uint32_t*>(A_i8 + base)[lane] = pack4_i8(f0.x, f0.y, f1.x, f1.y, inv);
        if (lane == 0) A_sc[g] = sc;
    }
    if (q_ffn_2xK1 && alpha_M2_out && warp == 0) {
        const int K1_4 = K1 >> 2;
        const float4* q0 = reinterpret_cast<const float4*>(q_ffn_2xK1);
        const float4* q1 = reinterpret_cast<const float4*>(q_ffn_2xK1 + K1);
        const uint2* am = reinterpret_cast<const uint2*>(A_fp16 + static_cast<size_t>(m) * K1);
        float d0 = 0.0f, d1 = 0.0f;
        for (int i = lane; i < K1_4; i += 32) {
            uint2 u = am[i];
            float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
            float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
            float4 v0 = __ldg(&q0[i]), v1 = __ldg(&q1[i]);
            d0 = fmaf(f0.x, v0.x, fmaf(f0.y, v0.y, fmaf(f1.x, v0.z, fmaf(f1.y, v0.w, d0))));
            d1 = fmaf(f0.x, v1.x, fmaf(f0.y, v1.y, fmaf(f1.x, v1.z, fmaf(f1.y, v1.w, d1))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            d0 += __shfl_down_sync(0xFFFFFFFFu, d0, off);
            d1 += __shfl_down_sync(0xFFFFFFFFu, d1, off);
        }
        if (lane == 0) { alpha_M2_out[m * 2 + 0] = d0; alpha_M2_out[m * 2 + 1] = d1; }
    }
    const float4* srcB = reinterpret_cast<const float4*>(B_fp32);
    const int ngB = K2 >> 7;
    const int gB0 = m * ngB;
    for (int lg = warp; lg < ngB; lg += 8) {
        const int g = gB0 + lg;
        const int base = g << 7;
        float4 s = srcB[(base >> 2) + lane];
        float mx = fmaxf(fmaxf(fabsf(s.x), fabsf(s.y)), fmaxf(fabsf(s.z), fabsf(s.w)));
        mx = ht_ar_warp_max_f32(mx);
        float sc = fmaxf(mx, 1e-8f) / 127.0f;
        float inv = 1.0f / sc;
        reinterpret_cast<uint32_t*>(B_i8 + base)[lane] = pack4_i8(s.x, s.y, s.z, s.w, inv);
        if (lane == 0) B_sc[g] = sc;
    }
}

} // namespace

Tp4Communicator::~Tp4Communicator() {
    for (int g = 0; g < num_gpus_; ++g) {
        cudaSetDevice(g);
        if (d_peer_scratch_[g]) { cudaFree(d_peer_scratch_[g]); d_peer_scratch_[g] = nullptr; }
        if (d_epoch_[g])        { cudaFree(d_epoch_[g]);        d_epoch_[g] = nullptr; }
        if (d_nvlink_buf_[g])   { cudaFree(d_nvlink_buf_[g]);   d_nvlink_buf_[g] = nullptr; }
        if (d_nvlink_flag_[g])  { cudaFree(d_nvlink_flag_[g]);  d_nvlink_flag_[g] = nullptr; }
        if (d_nvlink_epoch_[g]) { cudaFree(d_nvlink_epoch_[g]); d_nvlink_epoch_[g] = nullptr; }
        if (d_pf_peer_half_[g]) { cudaFree(d_pf_peer_half_[g]); d_pf_peer_half_[g] = nullptr; }
        if (d_pf_ag_half_[g])   { cudaFree(d_pf_ag_half_[g]);   d_pf_ag_half_[g] = nullptr; }
        if (d_pf_nv_flags_[g])  { cudaFree(d_pf_nv_flags_[g]);  d_pf_nv_flags_[g] = nullptr; }
        if (h_pf_pcie_slots_[g]){ cudaFreeHost(h_pf_pcie_slots_[g]); h_pf_pcie_slots_[g] = nullptr; }
    }
    if (ch_)             { cudaFreeHost(ch_);             ch_ = nullptr; }
    if (ch_s1_)          { cudaFreeHost(ch_s1_);          ch_s1_ = nullptr; }
    if (h_pf_sock0_half_){ cudaFreeHost(h_pf_sock0_half_); h_pf_sock0_half_ = nullptr; }
    if (h_pf_sock1_half_){ cudaFreeHost(h_pf_sock1_half_); h_pf_sock1_half_ = nullptr; }
    if (h_pf_flags_)     { cudaFreeHost(h_pf_flags_);     h_pf_flags_ = nullptr; }
}

Status Tp4Communicator::init(int32_t num_gpus) {
    if (num_gpus < 2 || num_gpus > 4) {
        return Status::Error("Tp4Communicator supports 2, 3, or 4 GPUs (got " + std::to_string(num_gpus) + ")");
    }
    num_gpus_ = num_gpus;

    bool has_nvlink_pairs = false;
#if !defined(__HIP_PLATFORM_AMD__)
    if (num_gpus == 4) {
        const int pairs[4][2] = {{0, 1}, {1, 0}, {2, 3}, {3, 2}};
        bool all_ok = true;
        for (int p = 0; p < 4; ++p) {
            int a = pairs[p][0], b = pairs[p][1];
            cudaSetDevice(a);
            int can_p2p = 0;
            cudaDeviceCanAccessPeer(&can_p2p, a, b);
            if (!can_p2p) { all_ok = false; break; }
        }
        if (all_ok) {
            for (int p = 0; p < 4; ++p) {
                int a = pairs[p][0], b = pairs[p][1];
                cudaSetDevice(a);
                cudaError_t err = cudaDeviceEnablePeerAccess(b, 0);
                if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                    all_ok = false;
                    break;
                }
                if (err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            }
        }
        has_nvlink_pairs = all_ok;
    }
#endif
    pcie_only_ = !has_nvlink_pairs;

    unsigned int host_flags = cudaHostAllocMapped | cudaHostAllocPortable;
#if defined(__HIP_PLATFORM_AMD__)
    host_flags |= hipHostMallocCoherent;
#endif

    if (pcie_only_) {
        // Probe all-to-all PCIe P2P Posted-Write capability (20.9 GB/s/GPU, 54.6 GB/s 3-GPU ring, 0 DDR4!)
        bool p2p_ok = true;
        for (int a = 0; a < num_gpus_ && p2p_ok; ++a) {
            cudaSetDevice(a);
            for (int b = 0; b < num_gpus_; ++b) {
                if (a == b) continue;
                int can = 0;
                cudaDeviceCanAccessPeer(&can, a, b);
                if (!can) { p2p_ok = false; break; }
            }
        }
        if (p2p_ok) {
            for (int a = 0; a < num_gpus_ && p2p_ok; ++a) {
                cudaSetDevice(a);
                for (int b = 0; b < num_gpus_; ++b) {
                    if (a == b) continue;
                    cudaError_t err = cudaDeviceEnablePeerAccess(b, 0);
                    if (err != cudaSuccess && err != cudaErrorPeerAccessAlreadyEnabled) {
                        p2p_ok = false;
                        break;
                    }
                    if (err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                }
            }
        }
        has_p2p_ = p2p_ok;
        ht_set_numa_membind(0);
        cudaSetDevice(0);
        bool ok_ch = (cudaHostAlloc(&ch_, sizeof(Tp4CommChannel), host_flags) == cudaSuccess);
        ht_set_numa_membind(-1);
        if (!ok_ch) return Status::Error("cudaHostAlloc failed for PCIe Tp4CommChannel");
        std::memset(ch_, 0, sizeof(Tp4CommChannel));
        for (int g = 0; g < num_gpus_; ++g) {
            cudaSetDevice(g);
            if (cudaMalloc(&d_epoch_[g], 32 * sizeof(uint32_t)) != cudaSuccess) {
                return Status::Error("cudaMalloc failed for d_epoch on GPU " + std::to_string(g));
            }
            cudaMemset(d_epoch_[g], 0, 32 * sizeof(uint32_t));
            if (has_p2p_) {
                const size_t dec_inbox_bytes = 2ULL * static_cast<size_t>(num_gpus_ - 1) * static_cast<size_t>(HT_AR_MAX_ELEMS) * sizeof(half);
#if defined(__HIP_PLATFORM_AMD__)
                bool ok_dec_p2p = (hipExtMallocWithFlags(reinterpret_cast<void**>(&d_nvlink_buf_[g]), dec_inbox_bytes, hipDeviceMallocUncached) == hipSuccess) &&
                                  (hipExtMallocWithFlags(reinterpret_cast<void**>(&d_nvlink_flag_[g]), 128 * sizeof(uint32_t), hipDeviceMallocUncached) == hipSuccess);
#else
                bool ok_dec_p2p = (cudaMalloc(&d_nvlink_buf_[g], dec_inbox_bytes) == cudaSuccess) &&
                                  (cudaMalloc(&d_nvlink_flag_[g], 128 * sizeof(uint32_t)) == cudaSuccess);
#endif
                if (ok_dec_p2p) {
                    cudaMemset(d_nvlink_flag_[g], 0, 128 * sizeof(uint32_t));
                } else {
                    has_p2p_ = false;
                    for (int j = 0; j <= g; ++j) {
                        cudaSetDevice(j);
                        if (d_nvlink_buf_[j])  { cudaFree(d_nvlink_buf_[j]);  d_nvlink_buf_[j]  = nullptr; }
                        if (d_nvlink_flag_[j]) { cudaFree(d_nvlink_flag_[j]); d_nvlink_flag_[j] = nullptr; }
                    }
                    cudaSetDevice(g);
                }
            }
        }
        std::printf("[HuaTeng Comm] Universal %d-GPU Coherent PCIe 4.0 Spin-AllReduce active (Decode: %s | Prefill: %s)\n",
                    num_gpus_,
                    has_p2p_ ? "1-Kernel Fused Posted-Write P2P, 0 DDR4!" : "1-barrier Host",
                    has_p2p_ ? "Posted-Write P2P G128-INT8, 0 DDR4!" : "28GB/s Host G128-INT8");
        return Status::OK();
    }

    // NUMA-Symmetric Dual Channels (ch_ on NUMA 0 for GPU 0/1, ch_s1_ on NUMA 1 for GPU 2/3)
    //   -> 100% Posted PCIe Writes cross-socket + 100% Local-NUMA reads & flag polls (0 cross-UPI reads!)
    ht_set_numa_membind(0);
    cudaSetDevice(0);
    bool ok_ch0 = (cudaHostAlloc(&ch_, sizeof(Tp4CommChannel), host_flags) == cudaSuccess);
    if (ok_ch0) std::memset(ch_, 0, sizeof(Tp4CommChannel));
    ht_set_numa_membind(1);
    cudaSetDevice(2);
    bool ok_ch1 = (cudaHostAlloc(&ch_s1_, sizeof(Tp4CommChannel), host_flags) == cudaSuccess);
    if (ok_ch1) std::memset(ch_s1_, 0, sizeof(Tp4CommChannel));
    ht_set_numa_membind(-1);
    cudaSetDevice(0);
    if (!ok_ch0 || !ok_ch1) {
        return Status::Error("cudaHostAlloc failed for NUMA-symmetric Tp4CommChannel");
    }

    for (int g = 0; g < 4; ++g) {
        cudaSetDevice(g);
        if (cudaMalloc(&d_peer_scratch_[g], HT_AR_MAX_ELEMS * sizeof(float)) != cudaSuccess) {
            return Status::Error("cudaMalloc failed for peer scratch on GPU " + std::to_string(g));
        }
        if (cudaMalloc(&d_epoch_[g], sizeof(uint32_t)) != cudaSuccess) {
            return Status::Error("cudaMalloc failed for d_epoch on GPU " + std::to_string(g));
        }
        cudaMemset(d_epoch_[g], 0, sizeof(uint32_t));
        if (cudaMalloc(&d_nvlink_buf_[g], 2ULL * 65536 * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_nvlink_flag_[g], sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_nvlink_epoch_[g], sizeof(uint32_t)) != cudaSuccess) {
            return Status::Error("cudaMalloc failed for NVLink P2P buffers on GPU " + std::to_string(g));
        }
        cudaMemset(d_nvlink_flag_[g], 0, sizeof(uint32_t));
        cudaMemset(d_nvlink_epoch_[g], 0, sizeof(uint32_t));
    }
    return Status::OK();
}

void Tp4Communicator::reset() {
    auto zero_ch = [](Tp4CommChannel* c) {
        if (!c) return;
        std::memset(c->arrive_stage1, 0, sizeof(c->arrive_stage1));
        std::memset(c->arrive_stage2, 0, sizeof(c->arrive_stage2));
        std::memset(c->arrive_stage3, 0, sizeof(c->arrive_stage3));
        std::memset(c->arrive_stage4, 0, sizeof(c->arrive_stage4));
        std::memset(c->argmax_stage1, 0, sizeof(c->argmax_stage1));
        std::memset(c->argmax_stage2, 0, sizeof(c->argmax_stage2));
    };
    zero_ch(ch_);
    zero_ch(ch_s1_);
    for (int g = 0; g < num_gpus_; ++g) {
        cudaSetDevice(g);
        if (d_epoch_[g])        cudaMemset(d_epoch_[g], 0, (pcie_only_ ? 32 : 1) * sizeof(uint32_t));
        if (d_nvlink_flag_[g])  cudaMemset(d_nvlink_flag_[g], 0, (pcie_only_ ? 128 : 1) * sizeof(uint32_t));
        if (d_nvlink_epoch_[g]) cudaMemset(d_nvlink_epoch_[g], 0, sizeof(uint32_t));
    }
}

__device__ __forceinline__ void ht_l2_prefetch_range(const uint8_t* base, size_t n_bytes, int worker_tid, int worker_stride) {
#if defined(__HIP_PLATFORM_AMD__)
    (void)base; (void)n_bytes; (void)worker_tid; (void)worker_stride;
#else
    if (!base || n_bytes < 128) return;
    const size_t n_lines = n_bytes >> 7;
    for (size_t line = static_cast<size_t>(worker_tid); line < n_lines; line += static_cast<size_t>(worker_stride)) {
        const uint8_t* addr = base + (line << 7);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
    }
#endif
}

// -----------------------------------------------------------------------------
// Fast 512-Thread FP16 Hierarchical 3-Barrier AllReduce for Small-M (M=2..4, 100% CUDA Graph safe!)
//   Cuts cross-socket PCIe & NVLink bytes in HALF using vectorized uint4 (8 halfs/xfer)
//   AND saves 1 full cross-socket PCIe barrier vs split-half (with optional co-launched L2 prefetch)!
// -----------------------------------------------------------------------------

// Fused DFly2.1 Small-M NUMA Posted-Write FP16 AllReduce + Post-RMSNorm + Residual Add
__global__ void __launch_bounds__(512) tp4_hier_allreduce_smallM_fp16_resadd_kernel(
    int32_t rank,
    float* __restrict__ d_buf_fp32,
    float* __restrict__ d_h_MD,
    const float* __restrict__ d_post_norm_w,
    float* __restrict__ d_my_scratch,
    float* __restrict__ d_nvlink_peer_scratch,
    Tp4CommChannel* __restrict__ my_ch,
    Tp4CommChannel* __restrict__ peer_ch,
    uint32_t* __restrict__ d_epoch,
    int32_t M, int32_t D, float rms_eps) {
    __shared__ uint32_t s_ep;
    const uint32_t epoch = next_epoch(d_epoch, &s_ep);
    const int tid = threadIdx.x;
    const bool is_socket_leader = (rank == 0 || rank == 2);
    const int peer_rank = rank ^ 1;
    const int other_leader = (rank == 0) ? 2 : 0;

    const int n_elems = M * D;
    const int n8 = n_elems >> 3;
    const int32_t slot_off8 = static_cast<int32_t>((epoch & 1u) * (HT_AR_MAX_ELEMS >> 3));
    auto* buf4      = reinterpret_cast<float4*>(d_buf_fp32);
    auto* h4        = reinterpret_cast<float4*>(d_h_MD);
    auto* my_scr8   = reinterpret_cast<uint4*>(d_my_scratch) + slot_off8;
    auto* peer_scr8 = reinterpret_cast<uint4*>(d_nvlink_peer_scratch) + slot_off8;

    auto pack8 = [](float4 a, float4 b) -> uint4 {
        uint4 out;
        auto* h2 = reinterpret_cast<half2*>(&out);
        h2[0] = __floats2half2_rn(a.x, a.y);
        h2[1] = __floats2half2_rn(a.z, a.w);
        h2[2] = __floats2half2_rn(b.x, b.y);
        h2[3] = __floats2half2_rn(b.z, b.w);
        return out;
    };
    auto add_unpack8 = [](uint4 u, uint4 v, float4& o0, float4& o1) -> uint4 {
        const auto* ha = reinterpret_cast<const half2*>(&u);
        const auto* hb = reinterpret_cast<const half2*>(&v);
        float2 f0 = __half22float2(ha[0]), g0 = __half22float2(hb[0]);
        float2 f1 = __half22float2(ha[1]), g1 = __half22float2(hb[1]);
        float2 f2 = __half22float2(ha[2]), g2 = __half22float2(hb[2]);
        float2 f3 = __half22float2(ha[3]), g3 = __half22float2(hb[3]);
        o0 = make_float4(f0.x + g0.x, f0.y + g0.y, f1.x + g1.x, f1.y + g1.y);
        o1 = make_float4(f2.x + g2.x, f2.y + g2.y, f3.x + g3.x, f3.y + g3.y);
        uint4 out;
        auto* ho = reinterpret_cast<half2*>(&out);
        ho[0] = __floats2half2_rn(o0.x, o0.y);
        ho[1] = __floats2half2_rn(o0.z, o0.w);
        ho[2] = __floats2half2_rn(o1.x, o1.y);
        ho[3] = __floats2half2_rn(o1.z, o1.w);
        return out;
    };

    if (!is_socket_leader) {
        for (int i = tid; i < n8; i += blockDim.x) {
            my_scr8[i] = pack8(buf4[i * 2], buf4[i * 2 + 1]);
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(&my_ch->arrive_stage1[rank], epoch);
            wait_sys_epoch(&my_ch->arrive_stage3[peer_rank], epoch);
        }
        __syncthreads();
        if (!d_post_norm_w) {
            for (int i = tid; i < n8; i += blockDim.x) {
                uint4 p = peer_scr8[i];
                const auto* hp = reinterpret_cast<const half2*>(&p);
                float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
                float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
                float4 a0 = h4[i * 2], a1 = h4[i * 2 + 1];
                h4[i * 2]     = make_float4(a0.x + f0.x, a0.y + f0.y, a0.z + f1.x, a0.w + f1.y);
                h4[i * 2 + 1] = make_float4(a1.x + f2.x, a1.y + f2.y, a1.z + f3.x, a1.w + f3.y);
            }
        } else {
            for (int i = tid; i < n8; i += blockDim.x) {
                uint4 p = peer_scr8[i];
                const auto* hp = reinterpret_cast<const half2*>(&p);
                float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
                float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
                buf4[i * 2]     = make_float4(f0.x, f0.y, f1.x, f1.y);
                buf4[i * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
        }
    } else {
        if (tid == 0) wait_sys_epoch(&my_ch->arrive_stage1[peer_rank], epoch);
        __syncthreads();
        auto* peer_dst8 = reinterpret_cast<uint4*>(peer_ch->sock0_sum) + slot_off8;
        auto* my_src8   = reinterpret_cast<uint4*>(my_ch->sock0_sum) + slot_off8;

        for (int i = tid; i < n8; i += blockDim.x) {
            uint4 mine = pack8(buf4[i * 2], buf4[i * 2 + 1]);
            uint4 peer = peer_scr8[i];
            float4 s0, s1;
            uint4 s8 = add_unpack8(mine, peer, s0, s1);
            buf4[i * 2]     = s0;
            buf4[i * 2 + 1] = s1;
            peer_dst8[i]    = s8;
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(&peer_ch->arrive_stage2[rank], epoch);
            wait_sys_epoch(&my_ch->arrive_stage2[other_leader], epoch);
        }
        __syncthreads();
        if (!d_post_norm_w) {
            for (int i = tid; i < n8; i += blockDim.x) {
                uint4 mine  = pack8(buf4[i * 2], buf4[i * 2 + 1]);
                uint4 other = my_src8[i];
                float4 t0, t1;
                uint4 t8 = add_unpack8(mine, other, t0, t1);
                my_scr8[i] = t8;
                float4 a0 = h4[i * 2], a1 = h4[i * 2 + 1];
                h4[i * 2]     = make_float4(a0.x + t0.x, a0.y + t0.y, a0.z + t0.z, a0.w + t0.w);
                h4[i * 2 + 1] = make_float4(a1.x + t1.x, a1.y + t1.y, a1.z + t1.z, a1.w + t1.w);
            }
        } else {
            for (int i = tid; i < n8; i += blockDim.x) {
                uint4 mine  = pack8(buf4[i * 2], buf4[i * 2 + 1]);
                uint4 other = my_src8[i];
                float4 t0, t1;
                uint4 t8 = add_unpack8(mine, other, t0, t1);
                buf4[i * 2]     = t0;
                buf4[i * 2 + 1] = t1;
                my_scr8[i]      = t8;
            }
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(&my_ch->arrive_stage3[rank], epoch);
        }
    }

    if (d_post_norm_w) {
        __syncthreads();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int D4 = D >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(d_post_norm_w);
        for (int m = warp; m < M; m += 16) {
            const float4* bm = buf4 + static_cast<size_t>(m) * D4;
            float4*       hm = h4   + static_cast<size_t>(m) * D4;
            float sq = 0.0f;
            for (int i = lane; i < D4; i += 32) {
                float4 v = bm[i];
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
            sq = ht_ar_warp_sum_f32(sq);
            const float inv = rsqrtf(sq / static_cast<float>(D) + rms_eps);
            for (int i = lane; i < D4; i += 32) {
                float4 b = bm[i];
                float4 w = __ldg(&w4[i]);
                float4 h = hm[i];
                hm[i] = make_float4(
                    fmaf(b.x * inv, w.x, h.x), fmaf(b.y * inv, w.y, h.y),
                    fmaf(b.z * inv, w.z, h.z), fmaf(b.w * inv, w.w, h.w));
            }
        }
    }
}

void Tp4Communicator::allreduce_fp32(int32_t rank, float* d_buf, int32_t n_elems, cudaStream_t stream) {
    if (pcie_only_) {
        if (has_p2p_ && d_nvlink_buf_[rank] && d_nvlink_flag_[rank] && n_elems <= (HT_AR_MAX_ELEMS >> 1)) {
            const size_t slot_bytes = static_cast<size_t>(HT_AR_MAX_ELEMS) * sizeof(half);
            uint8_t* dsts[3] = {nullptr, nullptr, nullptr};
            uint32_t* pflags[3] = {nullptr, nullptr, nullptr};
            for (int step = 1; step < num_gpus_; ++step) {
                const int p = (rank + step) % num_gpus_;
                const int inbox_idx = (rank < p) ? rank : (rank - 1);
                dsts[step - 1]   = reinterpret_cast<uint8_t*>(d_nvlink_buf_[p]) + static_cast<size_t>(inbox_idx) * slot_bytes;
                pflags[step - 1] = &d_nvlink_flag_[p][rank];
            }
            pcie_p2p_allreduce_fp32_kernel<<<1, 256, 0, stream>>>(
                rank, num_gpus_, d_buf, reinterpret_cast<uint8_t*>(d_nvlink_buf_[rank]),
                dsts[0], dsts[1], dsts[2], d_nvlink_flag_[rank], pflags[0], pflags[1], pflags[2],
                d_epoch_[rank], n_elems);
            return;
        }
        pcie_allreduce_fp32_kernel<<<1, 256, 0, stream>>>(rank, num_gpus_, d_buf, ch_, d_epoch_[rank], n_elems);
        return;
    }
    int peer = rank ^ 1;
    Tp4CommChannel* my_ch   = (rank < 2) ? ch_    : ch_s1_;
    Tp4CommChannel* peer_ch = (rank < 2) ? ch_s1_ : ch_;
    tp4_hier_allreduce_fp32_kernel<<<1, 256, 0, stream>>>(
        rank, d_buf, d_peer_scratch_[rank], d_peer_scratch_[peer], my_ch, peer_ch, d_epoch_[rank], n_elems);
}

Status Tp4Communicator::init_prefill_buffers(int32_t max_elems) {
    if (prefill_max_elems_ >= max_elems) return Status::OK();
    // Free any smaller existing prefill AR buffers cleanly before growing (e.g., 2048 -> 4096)!
    if (h_pf_sock0_half_) { cudaFreeHost(h_pf_sock0_half_); h_pf_sock0_half_ = nullptr; }
    if (h_pf_sock1_half_) { cudaFreeHost(h_pf_sock1_half_); h_pf_sock1_half_ = nullptr; }
    if (h_pf_flags_)      { cudaFreeHost(h_pf_flags_);      h_pf_flags_ = nullptr; }
    for (int g = 0; g < num_gpus_; ++g) {
        cudaSetDevice(g);
        if (d_pf_peer_half_[g])  { cudaFree(d_pf_peer_half_[g]);     d_pf_peer_half_[g] = nullptr; }
        if (d_pf_ag_half_[g])    { cudaFree(d_pf_ag_half_[g]);       d_pf_ag_half_[g] = nullptr; }
        if (d_pf_nv_flags_[g])   { cudaFree(d_pf_nv_flags_[g]);      d_pf_nv_flags_[g] = nullptr; }
        if (h_pf_pcie_slots_[g]) { cudaFreeHost(h_pf_pcie_slots_[g]); h_pf_pcie_slots_[g] = nullptr; }
    }
    prefill_max_elems_ = max_elems;
    const size_t half_bytes = static_cast<size_t>(max_elems) * sizeof(half);
    unsigned int host_flags = cudaHostAllocMapped | cudaHostAllocPortable;
#if defined(__HIP_PLATFORM_AMD__)
    host_flags |= hipHostMallocCoherent;
#endif
    if (pcie_only_) {
        ht_set_numa_membind(0);
        cudaSetDevice(0);
        bool ok = (cudaHostAlloc(&h_pf_flags_, 64 * sizeof(uint32_t), host_flags) == cudaSuccess);
        if (ok) std::memset(h_pf_flags_, 0, 64 * sizeof(uint32_t));
        // Always keep host slots as safe fallback for non-128-aligned shapes
        unsigned int slot_flags = cudaHostAllocMapped | cudaHostAllocPortable;
        for (int g = 0; ok && g < num_gpus_; ++g) {
            ok = (cudaHostAlloc(&h_pf_pcie_slots_[g], 2 * half_bytes, slot_flags) == cudaSuccess);
            if (ok) std::memset(h_pf_pcie_slots_[g], 0, 2 * half_bytes);
        }
        ht_set_numa_membind(-1);
        if (!ok) return Status::Error("cudaHostAlloc failed for PCIe prefill AllReduce buffers");
        // Double-buffered Posted-Write P2P G128-INT8 inbox in each GPU's local UNCACHED VRAM:
        //   Capped at 2048*3072 elems/slice (~25.6 MiB/GPU on TP=3, ~12.8 MiB/GPU on TP=2) -> ZERO OOM!
        //   Larger payloads (e.g. N=4096) automatically slice across 2x 2048*3072 P2P passes!
        const int32_t p2p_slice_elems = std::min<int32_t>(max_elems, 2048 * 3072);
        pf_i8_slot_stride_ = ((static_cast<size_t>(p2p_slice_elems) + ((static_cast<size_t>(p2p_slice_elems) + 127) / 128) * sizeof(half) + 255) & ~size_t(255));
        for (int g = 0; g < num_gpus_; ++g) {
            cudaSetDevice(g);
            if (has_p2p_) {
                const size_t p2p_bytes = 2ULL * static_cast<size_t>(num_gpus_ - 1) * pf_i8_slot_stride_;
#if defined(__HIP_PLATFORM_AMD__)
                bool ok_p2p = (hipExtMallocWithFlags(&d_pf_peer_half_[g], p2p_bytes, hipDeviceMallocUncached) == hipSuccess) &&
                              (cudaMalloc(&d_pf_ag_half_[g], pf_i8_slot_stride_) == cudaSuccess) &&
                              (hipExtMallocWithFlags(reinterpret_cast<void**>(&d_pf_nv_flags_[g]), 16 * sizeof(uint32_t), hipDeviceMallocUncached) == hipSuccess);
#else
                bool ok_p2p = (cudaMalloc(&d_pf_peer_half_[g], p2p_bytes) == cudaSuccess) &&
                              (cudaMalloc(&d_pf_ag_half_[g], pf_i8_slot_stride_) == cudaSuccess) &&
                              (cudaMalloc(&d_pf_nv_flags_[g], 16 * sizeof(uint32_t)) == cudaSuccess);
#endif
                if (ok_p2p) {
                    cudaMemset(d_pf_nv_flags_[g], 0, 16 * sizeof(uint32_t));
                } else {
                    has_p2p_ = false;
                    if (d_pf_peer_half_[g]) { cudaFree(d_pf_peer_half_[g]); d_pf_peer_half_[g] = nullptr; }
                    if (d_pf_ag_half_[g])   { cudaFree(d_pf_ag_half_[g]);   d_pf_ag_half_[g] = nullptr; }
                    if (d_pf_nv_flags_[g])  { cudaFree(d_pf_nv_flags_[g]);  d_pf_nv_flags_[g] = nullptr; }
                    for (int j = 0; j < g; ++j) {
                        cudaSetDevice(j);
                        if (d_pf_peer_half_[j]) { cudaFree(d_pf_peer_half_[j]); d_pf_peer_half_[j] = nullptr; }
                        if (d_pf_ag_half_[j])   { cudaFree(d_pf_ag_half_[j]);   d_pf_ag_half_[j] = nullptr; }
                        if (d_pf_nv_flags_[j])  { cudaFree(d_pf_nv_flags_[j]);  d_pf_nv_flags_[j] = nullptr; }
                    }
                    cudaSetDevice(g);
                }
            }
            pf_epoch_[g] = 0;
            ag_epoch_[g] = 0;
        }
        return Status::OK();
    }
    // Double-buffered Group-128 INT8+scale slot size (per-rank half is contiguous: [count_i8][count_sc])
    const size_t half_max = static_cast<size_t>((max_elems + 1) / 2);
    const size_t half_slot_bytes = ((half_max + ((half_max + 127) / 128) * sizeof(half) + 255) & ~size_t(255));
    pf_i8_slot_stride_ = 2 * half_slot_bytes; // [lo-half rank][hi-half rank] per epoch slot
    const size_t host_bytes = (2 * pf_i8_slot_stride_ > half_bytes) ? (2 * pf_i8_slot_stride_) : half_bytes;

    // NUMA-Symmetric cudaHostAlloc!
    //   - h_pf_sock0_half_ bound to NUMA Node 0 (local to GPU 0/1 -> 0 UPI write traffic!)
    //   - h_pf_sock1_half_ bound to NUMA Node 1 (local to GPU 2/3 -> 0 UPI write traffic!)
    //   - Eliminates random single-socket UPI congestion (+386 ms penalty!) deterministically!
    ht_set_numa_membind(0);
    cudaSetDevice(0);
    bool ok0 = (cudaHostAlloc(&h_pf_sock0_half_, host_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) &&
               (cudaHostAlloc(&h_pf_flags_, 64 * sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    if (ok0) std::memset(h_pf_sock0_half_, 0, host_bytes);
    ht_set_numa_membind(1);
    cudaSetDevice(2);
    bool ok1 = (cudaHostAlloc(&h_pf_sock1_half_, host_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
    if (ok1) std::memset(h_pf_sock1_half_, 0, host_bytes);
    ht_set_numa_membind(-1);
    cudaSetDevice(0);
    if (!ok0 || !ok1) {
        return Status::Error("cudaHostAlloc failed for prefill AllReduce buffers");
    }
    std::memset(h_pf_flags_, 0, 64 * sizeof(uint32_t));
    for (int g = 0; g < 4; ++g) {
        cudaSetDevice(g);
        if (cudaMalloc(&d_pf_peer_half_[g], half_bytes) != cudaSuccess ||
            cudaMalloc(&d_pf_ag_half_[g], half_bytes) != cudaSuccess ||
            cudaMalloc(&d_pf_nv_flags_[g], 16 * sizeof(uint32_t)) != cudaSuccess) {
            return Status::Error("cudaMalloc failed for d_pf_peer_half on GPU " + std::to_string(g));
        }
        cudaMemset(d_pf_nv_flags_[g], 0, 16 * sizeof(uint32_t));
        pf_epoch_[g] = 0;
        ag_epoch_[g] = 0;
    }
    return Status::OK();
}

void Tp4Communicator::allreduce_batched_fp16(int32_t rank, float* d_buf_fp32, int32_t n_elems, cudaStream_t stream) {
    if (pcie_only_) {
        if (n_elems <= HT_AR_MAX_ELEMS) {
            if (has_p2p_ && d_nvlink_buf_[rank] && d_nvlink_flag_[rank] && (n_elems & 7) == 0 &&
                (n_elems <= 3072 || ((n_elems % 3072) == 0 && (n_elems / 3072) <= 32))) {
                const int32_t n_rows = (n_elems > 3072) ? (n_elems / 3072) : 1;
                const int32_t row_d  = (n_elems > 3072) ? 3072 : n_elems;
                if (num_gpus_ == 4 && n_rows >= 3 && row_d <= 4096 && (row_d & 15) == 0) {
                    const int p1 = rank ^ 1;
                    const int p2 = rank ^ 2;
                    pcie_p2p_allreduce_4gpu_rsag_fp16_kernel<<<n_rows, 512, 0, stream>>>(
                        rank, d_buf_fp32, nullptr, nullptr, nullptr,
                        reinterpret_cast<uint8_t*>(d_nvlink_buf_[rank]),
                        reinterpret_cast<uint8_t*>(d_nvlink_buf_[p1]),
                        reinterpret_cast<uint8_t*>(d_nvlink_buf_[p2]),
                        d_nvlink_flag_[rank], d_nvlink_flag_[p1], d_nvlink_flag_[p2],
                        d_epoch_[rank], n_rows, row_d, 0.0f, false);
                    return;
                }
                const size_t slot_bytes = static_cast<size_t>(HT_AR_MAX_ELEMS) * sizeof(half);
                uint8_t* dsts[3] = {nullptr, nullptr, nullptr};
                uint32_t* pflags[3] = {nullptr, nullptr, nullptr};
                for (int step = 1; step < num_gpus_; ++step) {
                    const int p = (rank + step) % num_gpus_;
                    const int inbox_idx = (rank < p) ? rank : (rank - 1);
                    dsts[step - 1]   = reinterpret_cast<uint8_t*>(d_nvlink_buf_[p]) + static_cast<size_t>(inbox_idx) * slot_bytes;
                    pflags[step - 1] = &d_nvlink_flag_[p][rank];
                }
                pcie_p2p_allreduce_fp16_kernel<<<n_rows, 512, 0, stream>>>(
                    rank, num_gpus_, d_buf_fp32, nullptr, nullptr, nullptr,
                    reinterpret_cast<uint8_t*>(d_nvlink_buf_[rank]),
                    dsts[0], dsts[1], dsts[2], d_nvlink_flag_[rank], pflags[0], pflags[1], pflags[2],
                    d_epoch_[rank], n_rows, row_d, 0.0f, false);
                return;
            }
            pcie_allreduce_fp16_kernel<<<1, 512, 0, stream>>>(rank, num_gpus_, d_buf_fp32, ch_, d_epoch_[rank], n_elems);
            return;
        }
        const uint32_t ep = ++pf_epoch_[rank];
        if (has_p2p_ && (n_elems & 127) == 0) {
            // 100% Strict-Ordered Posted-Write PCIe 4.0 P2P G128-INT8 Prefill AllReduce:
            //   - Uncached Peer VRAM payload + Uncached Peer VRAM barrier flag (PCIe Spec §2.4.1 strict ordering!)
            //   - Zero stale L2, zero P2P reads, zero DDR4-2133 traffic (4-block WC-optimal contiguous writes!)
            const int num_peers = num_gpus_ - 1;
            const int32_t max_slice = 2048 * 3072;
            for (int32_t off = 0; off < n_elems; off += max_slice) {
                const int32_t cur_n = std::min<int32_t>(max_slice, n_elems - off);
                const uint32_t slice_ep = (off == 0) ? ep : (++pf_epoch_[rank]);
                const size_t ep_off = static_cast<size_t>(slice_ep & 1u) * static_cast<size_t>(num_peers) * pf_i8_slot_stride_;
                auto* loc_pk = static_cast<uint8_t*>(d_pf_ag_half_[rank]);
                if (num_gpus_ == 4 && (cur_n & 511) == 0) {
                    // 4-GPU 4-Step Halving-Doubling RS+AG G128-INT8 P2P (1.5x total bytes, 1:1 zero collision, 24.8 GB/s/GPU -> 2.25x faster!)
                    const int p1 = rank ^ 1;
                    const int p2 = rank ^ 2;
                    const int32_t half_n = cur_n >> 1;
                    const int32_t qtr_n  = cur_n >> 2;
                    const int32_t my_half_off   = (rank & 1) * half_n;
                    const int32_t peer_half_off = ((rank ^ 1) & 1) * half_n;
                    const int32_t my_qtr_off    = my_half_off + ((rank >> 1) & 1) * qtr_n;
                    const int32_t p2_qtr_off    = my_half_off + (((rank >> 1) ^ 1) & 1) * qtr_n;
                    const size_t half_bytes = (static_cast<size_t>(half_n) + static_cast<size_t>(half_n >> 7) * sizeof(half) + 15) & ~size_t(15);
                    const size_t qtr_bytes  = (static_cast<size_t>(qtr_n)  + static_cast<size_t>(qtr_n  >> 7) * sizeof(half) + 15) & ~size_t(15);
                    const size_t s1_off = ep_off;
                    const size_t s2_off = ep_off + pf_i8_slot_stride_;
                    const size_t s3_off = ep_off + pf_i8_slot_stride_ + (pf_i8_slot_stride_ >> 1);
                    const size_t s4_off = ep_off + 2ULL * pf_i8_slot_stride_;
                    auto* my_base = static_cast<uint8_t*>(d_pf_peer_half_[rank]);
                    auto* p1_base = static_cast<uint8_t*>(d_pf_peer_half_[p1]);
                    auto* p2_base = static_cast<uint8_t*>(d_pf_peer_half_[p2]);

                    // Stage 1: RS half (0<->1, 2<->3)
                    pcie_pf_pack_local_g128i8_kernel<<<32, 256, 0, stream>>>(d_buf_fp32 + off + peer_half_off, loc_pk, half_n);
                    pcie_pf_bcast_seq_u4_kernel<<<4, 256, 0, stream>>>(loc_pk, p1_base + s1_off, nullptr, nullptr, half_bytes >> 4);
                    pcie_pf_p2p_barrier_1to1_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][4], &d_pf_nv_flags_[p1][4], slice_ep);
                    pcie_pf_sum_local_p2p_g128i8_kernel<<<32, 256, 0, stream>>>(1, my_base + s1_off, nullptr, nullptr, nullptr, d_buf_fp32 + off + my_half_off, half_n, false);

                    // Stage 2: RS quarter (0<->2, 1<->3)
                    pcie_pf_pack_local_g128i8_kernel<<<16, 256, 0, stream>>>(d_buf_fp32 + off + p2_qtr_off, loc_pk, qtr_n);
                    pcie_pf_bcast_seq_u4_kernel<<<4, 256, 0, stream>>>(loc_pk, p2_base + s2_off, nullptr, nullptr, qtr_bytes >> 4);
                    pcie_pf_p2p_barrier_1to1_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][5], &d_pf_nv_flags_[p2][5], slice_ep);
                    pcie_pf_sum_local_p2p_g128i8_kernel<<<16, 256, 0, stream>>>(1, my_base + s2_off, nullptr, nullptr, nullptr, d_buf_fp32 + off + my_qtr_off, qtr_n, false);

                    // Stage 3: AG quarter (0<->2, 1<->3) + unpack local packed quarter for bit-identical all-rank values!
                    pcie_pf_pack_local_g128i8_kernel<<<16, 256, 0, stream>>>(d_buf_fp32 + off + my_qtr_off, loc_pk, qtr_n);
                    pcie_pf_bcast_seq_u4_kernel<<<4, 256, 0, stream>>>(loc_pk, p2_base + s3_off, nullptr, nullptr, qtr_bytes >> 4);
                    pcie_pf_unpack_local_p2p_g128i8_kernel<<<16, 256, 0, stream>>>(loc_pk, d_buf_fp32 + off + my_qtr_off, qtr_n);
                    pcie_pf_p2p_barrier_1to1_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][6], &d_pf_nv_flags_[p2][6], slice_ep);
                    pcie_pf_unpack_local_p2p_g128i8_kernel<<<16, 256, 0, stream>>>(my_base + s3_off, d_buf_fp32 + off + p2_qtr_off, qtr_n);

                    // Stage 4: AG half (0<->1, 2<->3) + unpack local packed half -> 100% bit-identical across ALL 4 GPUs!
                    pcie_pf_pack_local_g128i8_kernel<<<32, 256, 0, stream>>>(d_buf_fp32 + off + my_half_off, loc_pk, half_n);
                    pcie_pf_bcast_seq_u4_kernel<<<4, 256, 0, stream>>>(loc_pk, p1_base + s4_off, nullptr, nullptr, half_bytes >> 4);
                    pcie_pf_unpack_local_p2p_g128i8_kernel<<<32, 256, 0, stream>>>(loc_pk, d_buf_fp32 + off + my_half_off, half_n);
                    pcie_pf_p2p_barrier_1to1_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][7], &d_pf_nv_flags_[p1][7], slice_ep);
                    pcie_pf_unpack_local_p2p_g128i8_kernel<<<32, 256, 0, stream>>>(my_base + s4_off, d_buf_fp32 + off + peer_half_off, half_n);
                    continue;
                }
                uint8_t* dsts[3] = {nullptr, nullptr, nullptr};
                uint32_t* pflags[3] = {nullptr, nullptr, nullptr};
                // Symmetric conflict-free ring order (0->1, 1->2, 2->0 then 0->2, 1->0, 2->1) eliminates 2:1 PCIe ingress collision!
                for (int step = 1; step < num_gpus_; ++step) {
                    const int p = (rank + step) % num_gpus_;
                    const int inbox_idx = (rank < p) ? rank : (rank - 1);
                    dsts[step - 1]   = static_cast<uint8_t*>(d_pf_peer_half_[p]) + ep_off + static_cast<size_t>(inbox_idx) * pf_i8_slot_stride_;
                    pflags[step - 1] = &d_pf_nv_flags_[p][rank];
                }
                const size_t cur_bytes = (static_cast<size_t>(cur_n) + static_cast<size_t>(cur_n >> 7) * sizeof(half) + 15) & ~size_t(15);
                pcie_pf_pack_local_g128i8_kernel<<<64, 256, 0, stream>>>(
                    d_buf_fp32 + off, loc_pk, cur_n);
                pcie_pf_bcast_seq_u4_kernel<<<4, 256, 0, stream>>>(
                    loc_pk, dsts[0], dsts[1], dsts[2], cur_bytes >> 4);
                pcie_pf_p2p_barrier_kernel<<<1, 1, 0, stream>>>(
                    d_pf_nv_flags_[rank], pflags[0], pflags[1], pflags[2], rank, num_gpus_, slice_ep);
                auto* my_ep = static_cast<const uint8_t*>(d_pf_peer_half_[rank]) + ep_off;
                const uint8_t* ord[4] = {nullptr, nullptr, nullptr, nullptr};
                for (int r_id = 0; r_id < num_gpus_; ++r_id) {
                    ord[r_id] = (r_id == rank)
                        ? loc_pk
                        : (my_ep + static_cast<size_t>((r_id < rank) ? r_id : (r_id - 1)) * pf_i8_slot_stride_);
                }
                pcie_pf_sum_local_p2p_g128i8_kernel<<<64, 256, 0, stream>>>(
                    num_gpus_, ord[0], ord[1], ord[2], ord[3], d_buf_fp32 + off, cur_n, true);
            }
            return;
        }
        const size_t slot_off = static_cast<size_t>(ep & 1u) * static_cast<size_t>(prefill_max_elems_);
        void** bases = h_pf_pcie_slots_;
        if ((n_elems & 127) == 0) {
            // 2.0x compressed Group-128 INT8 Host PCIe Prefill AllReduce fallback
            const size_t slot_off_b = slot_off * sizeof(half);
            auto* b0 = bases[0] ? (static_cast<uint8_t*>(bases[0]) + slot_off_b) : nullptr;
            auto* b1 = bases[1] ? (static_cast<uint8_t*>(bases[1]) + slot_off_b) : nullptr;
            auto* b2 = bases[2] ? (static_cast<uint8_t*>(bases[2]) + slot_off_b) : nullptr;
            auto* b3 = bases[3] ? (static_cast<uint8_t*>(bases[3]) + slot_off_b) : nullptr;
            auto* my_b = static_cast<uint8_t*>(bases[rank]) + slot_off_b;
            pcie_pf_pack_f32_to_g128i8_slot_kernel<<<64, 256, 0, stream>>>(d_buf_fp32, my_b, n_elems);
            pcie_pf_barrier_kernel<<<1, 1, 0, stream>>>(h_pf_flags_, rank, num_gpus_, ep);
            pcie_pf_sum_g128i8_slots_to_f32_kernel<<<64, 256, 0, stream>>>(rank, num_gpus_, b0, b1, b2, b3, d_buf_fp32, n_elems);
            return;
        }
        auto* s0 = bases[0] ? (static_cast<half*>(bases[0]) + slot_off) : nullptr;
        auto* s1 = bases[1] ? (static_cast<half*>(bases[1]) + slot_off) : nullptr;
        auto* s2 = bases[2] ? (static_cast<half*>(bases[2]) + slot_off) : nullptr;
        auto* s3 = bases[3] ? (static_cast<half*>(bases[3]) + slot_off) : nullptr;
        auto* my_slot = static_cast<half*>(bases[rank]) + slot_off;
        pcie_pf_pack_f32_to_slot_kernel<<<64, 256, 0, stream>>>(d_buf_fp32, my_slot, n_elems);
        pcie_pf_barrier_kernel<<<1, 1, 0, stream>>>(h_pf_flags_, rank, num_gpus_, ep);
        pcie_pf_sum_slots_to_f32_kernel<<<64, 256, 0, stream>>>(rank, num_gpus_, s0, s1, s2, s3, d_buf_fp32, n_elems);
        return;
    }
    if (n_elems <= HT_AR_MAX_ELEMS) {
        allreduce_fp32(rank, d_buf_fp32, n_elems, stream);
        return;
    }
    const uint32_t ep = ++pf_epoch_[rank];
    const int peer = rank ^ 1;         // Intra-socket NVLink peer: 0<->1, 2<->3
    const int xpeer = rank ^ 2;        // Cross-socket dual-link peer: 0<->2, 1<->3!
    const bool is_hi_half = (rank & 1) != 0;
    const int32_t half_n = (n_elems >> 1) & ~7;
    const int32_t my_off = is_hi_half ? half_n : 0;
    const int32_t my_cnt = is_hi_half ? (n_elems - half_n) : half_n;
    const int32_t peer_off = is_hi_half ? 0 : half_n;
    const int32_t peer_cnt = is_hi_half ? half_n : (n_elems - half_n);

    auto* my_h   = static_cast<half*>(d_pf_peer_half_[rank]);
    auto* peer_h = static_cast<half*>(d_pf_peer_half_[peer]);
    constexpr int kBlocks = 32;

    // Stage 0: Pack FP32 -> FP16 (uint4 16B) into NVLink VRAM + Pure-VRAM NVLink barrier!
    pf_ar_stage0_pack_half_kernel<<<kBlocks, 256, 0, stream>>>(d_buf_fp32, my_h, n_elems);
    pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][0], &d_pf_nv_flags_[peer][0], ep);

    if ((my_off & 127) == 0 && (my_cnt & 127) == 0) {
        // Zero-Switch Double-Buffered Group-128 INT8 Mapped-PCIe AllReduce:
        // Posted PCIe Write into PEER NUMA + 100% Local-NUMA Read (eliminates slow cross-UPI non-posted PCIe reads!)
        const size_t slot_off = static_cast<size_t>(ep & 1u) * pf_i8_slot_stride_;
        auto* peer_sock_base = static_cast<uint8_t*>((rank < 2) ? h_pf_sock1_half_ : h_pf_sock0_half_) + slot_off;
        auto* my_sock_base   = static_cast<uint8_t*>((rank < 2) ? h_pf_sock0_half_ : h_pf_sock1_half_) + slot_off;
        auto* peer_i8 = reinterpret_cast<int8_t*>(peer_sock_base);
        auto* peer_sc = reinterpret_cast<half*>(peer_sock_base + prefill_max_elems_);
        auto* my_i8   = reinterpret_cast<const int8_t*>(my_sock_base);
        auto* my_sc   = reinterpret_cast<const half*>(my_sock_base + prefill_max_elems_);

        pf_ar_stage1_nvlink_rs_g128i8_kernel<<<kBlocks, 256, 0, stream>>>(
            my_h, peer_h, d_buf_fp32, peer_i8, peer_sc, my_off, my_cnt);
        pf_ar_signal_wait_kernel<<<1, 1, 0, stream>>>(h_pf_flags_, 8 + rank, 8 + xpeer, ep);

        pf_ar_stage2_xsock_sum_g128i8_kernel<<<kBlocks, 256, 0, stream>>>(
            my_i8, my_sc, my_h, d_buf_fp32, my_off, my_cnt);
        pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][1], &d_pf_nv_flags_[peer][1], ep);

        pf_ar_stage3_nvlink_ag_kernel<<<kBlocks, 256, 0, stream>>>(peer_h, d_buf_fp32, peer_off, peer_cnt);
        pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][2], &d_pf_nv_flags_[peer][2], ep);
    } else {
        auto* peer_sock = static_cast<half*>((rank < 2) ? h_pf_sock1_half_ : h_pf_sock0_half_);
        auto* my_sock   = static_cast<half*>((rank < 2) ? h_pf_sock0_half_ : h_pf_sock1_half_);
        pf_ar_stage1_nvlink_rs_kernel<<<kBlocks, 256, 0, stream>>>(my_h, peer_h, d_buf_fp32, peer_sock, my_off, my_cnt);
        pf_ar_signal_wait_kernel<<<1, 1, 0, stream>>>(h_pf_flags_, 8 + rank, 8 + xpeer, ep);

        pf_ar_stage2_xsock_sum_kernel<<<kBlocks, 256, 0, stream>>>(my_sock, my_h, d_buf_fp32, my_off, my_cnt);
        pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][1], &d_pf_nv_flags_[peer][1], ep);

        pf_ar_stage3_nvlink_ag_kernel<<<kBlocks, 256, 0, stream>>>(peer_h, d_buf_fp32, peer_off, peer_cnt);
        pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][2], &d_pf_nv_flags_[peer][2], ep);
        pf_ar_signal_wait_kernel<<<1, 1, 0, stream>>>(h_pf_flags_, 32 + rank, 32 + xpeer, ep);
    }
}

void Tp4Communicator::allreduce_batched_fp16_direct(
    int32_t rank, int32_t elem_off, int32_t n_elems, void* d_loc_scratch_fp16, cudaStream_t stream) {
    if (pcie_only_) {
        const uint32_t ep = ++pf_epoch_[rank];
        const size_t slot_off = static_cast<size_t>(ep & 1u) * static_cast<size_t>(prefill_max_elems_);
        auto* my_h    = static_cast<half*>(d_pf_peer_half_[rank]) + elem_off;
        auto* my_slot = static_cast<half*>(h_pf_pcie_slots_[rank]) + slot_off;
        auto* s0 = h_pf_pcie_slots_[0] ? (static_cast<half*>(h_pf_pcie_slots_[0]) + slot_off) : nullptr;
        auto* s1 = h_pf_pcie_slots_[1] ? (static_cast<half*>(h_pf_pcie_slots_[1]) + slot_off) : nullptr;
        auto* s2 = h_pf_pcie_slots_[2] ? (static_cast<half*>(h_pf_pcie_slots_[2]) + slot_off) : nullptr;
        auto* s3 = h_pf_pcie_slots_[3] ? (static_cast<half*>(h_pf_pcie_slots_[3]) + slot_off) : nullptr;
        pcie_pf_copy_f16_to_slot_kernel<<<32, 256, 0, stream>>>(my_h, my_slot, n_elems);
        pcie_pf_barrier_kernel<<<1, 1, 0, stream>>>(h_pf_flags_, rank, num_gpus_, ep);
        pcie_pf_sum_slots_to_f16_kernel<<<32, 256, 0, stream>>>(rank, num_gpus_, s0, s1, s2, s3, my_h, n_elems);
        return;
    }
    const uint32_t ep = ++pf_epoch_[rank];
    const int peer  = rank ^ 1;
    const int xpeer = rank ^ 2;
    const bool is_hi_half = (rank & 1) != 0;
    const int32_t half_n  = (n_elems >> 1) & ~127;
    const int32_t my_off  = is_hi_half ? half_n : 0;
    const int32_t my_cnt  = is_hi_half ? (n_elems - half_n) : half_n;
    const int32_t peer_off = is_hi_half ? 0 : half_n;
    const int32_t peer_cnt = is_hi_half ? half_n : (n_elems - half_n);

    auto* my_h   = static_cast<half*>(d_pf_peer_half_[rank]) + elem_off;
    auto* peer_h = static_cast<half*>(d_pf_peer_half_[peer]) + elem_off;
    auto* loc_h  = static_cast<half*>(d_loc_scratch_fp16) + elem_off;
    constexpr int kBlocks = 32;

    // ZERO STAGE 0! Producer (o_proj / routed_up) already wrote FP16 directly to d_pf_peer_half_[rank]!
    pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][0], &d_pf_nv_flags_[peer][0], ep);

    // Posted PCIe Write into PEER NUMA + 100% Local-NUMA Read (eliminates slow cross-UPI PCIe reads!)
    const size_t slot_off = static_cast<size_t>(ep & 1u) * pf_i8_slot_stride_;
    auto* peer_sock_base = static_cast<uint8_t*>((rank < 2) ? h_pf_sock1_half_ : h_pf_sock0_half_) + slot_off;
    auto* my_sock_base   = static_cast<uint8_t*>((rank < 2) ? h_pf_sock0_half_ : h_pf_sock1_half_) + slot_off;
    auto* peer_i8 = reinterpret_cast<int8_t*>(peer_sock_base);
    auto* peer_sc = reinterpret_cast<half*>(peer_sock_base + prefill_max_elems_);
    auto* my_i8   = reinterpret_cast<const int8_t*>(my_sock_base);
    auto* my_sc   = reinterpret_cast<const half*>(my_sock_base + prefill_max_elems_);

    pf_ar_stage1_nvlink_rs_g128i8_fp16_kernel<<<kBlocks, 256, 0, stream>>>(
        my_h, peer_h, loc_h, peer_i8, peer_sc, my_off, my_cnt);
    pf_ar_signal_wait_kernel<<<1, 1, 0, stream>>>(h_pf_flags_, 8 + rank, 8 + xpeer, ep);

    pf_ar_stage2_xsock_sum_g128i8_fp16_kernel<<<kBlocks, 256, 0, stream>>>(
        my_i8, my_sc, loc_h, my_h, my_off, my_cnt);
    pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][1], &d_pf_nv_flags_[peer][1], ep);

    pf_ar_stage3_nvlink_ag_fp16_kernel<<<kBlocks, 256, 0, stream>>>(
        peer_h, my_h, peer_off, peer_cnt);
    pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][2], &d_pf_nv_flags_[peer][2], ep);
}

// NV2-Aware SP2 Split Reduce-Scatter (0-ULP identical to Stage 1+2, skips Stage 3 FP16 AG!)
void Tp4Communicator::allreduce_batched_fp16_direct_rs(
    int32_t rank, int32_t elem_off, int32_t n_elems, void* d_loc_scratch_fp16, cudaStream_t stream) {
    const uint32_t ep = ++pf_epoch_[rank];
    const int peer  = rank ^ 1;
    const int xpeer = rank ^ 2;
    const bool is_hi_half = (rank & 1) != 0;
    const int32_t half_n  = (n_elems >> 1) & ~127;
    const int32_t my_off  = is_hi_half ? half_n : 0;
    const int32_t my_cnt  = is_hi_half ? (n_elems - half_n) : half_n;

    auto* my_h   = static_cast<half*>(d_pf_peer_half_[rank]) + elem_off;
    auto* peer_h = static_cast<half*>(d_pf_peer_half_[peer]) + elem_off;
    auto* loc_h  = static_cast<half*>(d_loc_scratch_fp16) + elem_off;
    constexpr int kBlocks = 32;

    pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][0], &d_pf_nv_flags_[peer][0], ep);

    // Posted PCIe Write into PEER NUMA + 100% Local-NUMA Read (eliminates slow cross-UPI PCIe reads!)
    const size_t slot_off = static_cast<size_t>(ep & 1u) * pf_i8_slot_stride_;
    auto* peer_sock_base = static_cast<uint8_t*>((rank < 2) ? h_pf_sock1_half_ : h_pf_sock0_half_) + slot_off;
    auto* my_sock_base   = static_cast<uint8_t*>((rank < 2) ? h_pf_sock0_half_ : h_pf_sock1_half_) + slot_off;
    auto* peer_i8 = reinterpret_cast<int8_t*>(peer_sock_base);
    auto* peer_sc = reinterpret_cast<half*>(peer_sock_base + prefill_max_elems_);
    auto* my_i8   = reinterpret_cast<const int8_t*>(my_sock_base);
    auto* my_sc   = reinterpret_cast<const half*>(my_sock_base + prefill_max_elems_);

    pf_ar_stage1_nvlink_rs_g128i8_fp16_kernel<<<kBlocks, 256, 0, stream>>>(
        my_h, peer_h, loc_h, peer_i8, peer_sc, my_off, my_cnt);
    pf_ar_signal_wait_kernel<<<1, 1, 0, stream>>>(h_pf_flags_, 8 + rank, 8 + xpeer, ep);

    pf_ar_stage2_xsock_sum_g128i8_fp16_kernel<<<kBlocks, 256, 0, stream>>>(
        my_i8, my_sc, loc_h, my_h, my_off, my_cnt);
}

// -----------------------------------------------------------------------------
// Dual-Channel Split-Half FP16 AllReduce + Fused RMSNorm + iHC Post-Add
//   - Saturates BOTH PCIe 3.0 x16 links (0<->2 & 1<->3) in parallel with 2x smaller FP16 payload!
//   - For M=1: keeps entire reduced [3072] vector in 12 KB SMEM -> ZERO HBM roundtrip!
//   - Overlaps final Stage-4 release barrier with RMSNorm + iHC compute -> 0 stall cycles!
//   - 100% Static CUDA Graph safe via device-resident monotonic d_epoch!
// -----------------------------------------------------------------------------
template <bool IsSingleToken>
__global__ void __launch_bounds__(512) tp4_split2ch_fp16_ar_fused_ihc_kernel(
    int32_t rank,
    float* __restrict__ d_branch_MD,
    float* __restrict__ d_streams_M4D,
    const float* __restrict__ d_h_post_M4,
    const float* __restrict__ d_post_norm_w,
    float* __restrict__ d_my_scratch,
    float* __restrict__ d_nvlink_peer_scratch,
    Tp4CommChannel* __restrict__ my_ch,
    Tp4CommChannel* __restrict__ peer_ch,
    uint32_t* __restrict__ d_epoch,
    int32_t M, int32_t D, float rms_eps,
    const uint8_t* __restrict__ pf0 = nullptr, size_t pf0_bytes = 0,
    const uint8_t* __restrict__ pf1 = nullptr, size_t pf1_bytes = 0,
    const uint8_t* __restrict__ pf2 = nullptr, size_t pf2_bytes = 0) {
    if (blockIdx.x > 0) {
        const int wtid = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
        const int wstr = (gridDim.x - 1) * blockDim.x;
        ht_l2_prefetch_range(pf0, pf0_bytes, wtid, wstr);
        ht_l2_prefetch_range(pf1, pf1_bytes, wtid, wstr);
        ht_l2_prefetch_range(pf2, pf2_bytes, wtid, wstr);
        return;
    }
    __shared__ uint32_t s_ep;
    __shared__ float s_red[16];
    __shared__ alignas(16) float s_b1[IsSingleToken ? 3072 : 4];
    const uint32_t epoch = next_epoch(d_epoch, &s_ep);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int peer  = rank ^ 1;
    const int xpeer = rank ^ 2;
    const bool is_hi = (rank & 1) != 0;

    const int32_t n_elems = M * D;
    const int32_t n8 = n_elems >> 3;
    const int32_t half_n8 = n8 >> 1;
    const int32_t my_off8 = is_hi ? half_n8 : 0;
    const int32_t pr_off8 = is_hi ? 0 : half_n8;

    const int32_t slot_off8 = static_cast<int32_t>((epoch & 1u) * (HT_AR_MAX_ELEMS >> 3));
    auto* buf4      = reinterpret_cast<float4*>(d_branch_MD);
    auto* my_scr8   = reinterpret_cast<uint4*>(d_my_scratch) + slot_off8;
    auto* peer_scr8 = reinterpret_cast<uint4*>(d_nvlink_peer_scratch) + slot_off8;
    // Posted PCIe Write into peer_ch->sock0_sum (disjoint halves for 0/2 and 1/3!) + Local-NUMA Read from my_ch!
    auto* peer_dst8 = reinterpret_cast<uint4*>(peer_ch->sock0_sum) + slot_off8;
    auto* my_src8   = reinterpret_cast<uint4*>(my_ch->sock0_sum) + slot_off8;

    for (int i = tid; i < n8; i += 512) {
        float4 a = buf4[i * 2];
        float4 b = buf4[i * 2 + 1];
        uint4 out;
        auto* h2 = reinterpret_cast<half2*>(&out);
        h2[0] = __floats2half2_rn(a.x, a.y);
        h2[1] = __floats2half2_rn(a.z, a.w);
        h2[2] = __floats2half2_rn(b.x, b.y);
        h2[3] = __floats2half2_rn(b.z, b.w);
        my_scr8[i] = out;
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(&my_ch->arrive_stage1[rank], epoch);
        wait_sys_epoch(&my_ch->arrive_stage1[peer], epoch);
    }
    __syncthreads();

    for (int j = tid; j < half_n8; j += 512) {
        int i = my_off8 + j;
        uint4 ua = my_scr8[i];
        uint4 ub = peer_scr8[i];
        const auto* ha = reinterpret_cast<const half2*>(&ua);
        const auto* hb = reinterpret_cast<const half2*>(&ub);
        float2 fa0 = __half22float2(ha[0]), fb0 = __half22float2(hb[0]);
        float2 fa1 = __half22float2(ha[1]), fb1 = __half22float2(hb[1]);
        float2 fa2 = __half22float2(ha[2]), fb2 = __half22float2(hb[2]);
        float2 fa3 = __half22float2(ha[3]), fb3 = __half22float2(hb[3]);
        float4 loc0 = make_float4(fa0.x + fb0.x, fa0.y + fb0.y, fa1.x + fb1.x, fa1.y + fb1.y);
        float4 loc1 = make_float4(fa2.x + fb2.x, fa2.y + fb2.y, fa3.x + fb3.x, fa3.y + fb3.y);
        uint4 out;
        auto* ho = reinterpret_cast<half2*>(&out);
        ho[0] = __floats2half2_rn(loc0.x, loc0.y);
        ho[1] = __floats2half2_rn(loc0.z, loc0.w);
        ho[2] = __floats2half2_rn(loc1.x, loc1.y);
        ho[3] = __floats2half2_rn(loc1.z, loc1.w);
        peer_dst8[i] = out;
        // Store exact FP16-rounded pair sum so both sockets add identical FP16 operands!
        float2 q0 = __half22float2(ho[0]), q1 = __half22float2(ho[1]);
        float2 q2 = __half22float2(ho[2]), q3 = __half22float2(ho[3]);
        buf4[i * 2]     = make_float4(q0.x, q0.y, q1.x, q1.y);
        buf4[i * 2 + 1] = make_float4(q2.x, q2.y, q3.x, q3.y);
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(&peer_ch->arrive_stage2[rank], epoch);
        wait_sys_epoch(&my_ch->arrive_stage2[xpeer], epoch);
    }
    __syncthreads();

    float4* dst4 = IsSingleToken ? reinterpret_cast<float4*>(s_b1) : buf4;
    for (int j = tid; j < half_n8; j += 512) {
        int i = my_off8 + j;
        float4 loc0 = buf4[i * 2];
        float4 loc1 = buf4[i * 2 + 1];
        uint4 ub = my_src8[i];
        const auto* hb = reinterpret_cast<const half2*>(&ub);
        float2 g0 = __half22float2(hb[0]);
        float2 g1 = __half22float2(hb[1]);
        float2 g2 = __half22float2(hb[2]);
        float2 g3 = __half22float2(hb[3]);
        float4 o0 = make_float4(loc0.x + g0.x, loc0.y + g0.y, loc0.z + g1.x, loc0.w + g1.y);
        float4 o1 = make_float4(loc1.x + g2.x, loc1.y + g2.y, loc1.z + g3.x, loc1.w + g3.y);
        uint4 out;
        auto* ho = reinterpret_cast<half2*>(&out);
        ho[0] = __floats2half2_rn(o0.x, o0.y);
        ho[1] = __floats2half2_rn(o0.z, o0.w);
        ho[2] = __floats2half2_rn(o1.x, o1.y);
        ho[3] = __floats2half2_rn(o1.z, o1.w);
        my_scr8[i] = out;
        float2 r0 = __half22float2(ho[0]), r1 = __half22float2(ho[1]);
        float2 r2 = __half22float2(ho[2]), r3 = __half22float2(ho[3]);
        dst4[i * 2]     = make_float4(r0.x, r0.y, r1.x, r1.y);
        dst4[i * 2 + 1] = make_float4(r2.x, r2.y, r3.x, r3.y);
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(&my_ch->arrive_stage3[rank], epoch);
        wait_sys_epoch(&my_ch->arrive_stage3[peer], epoch);
    }
    __syncthreads();

    // Stage 3: NVLink AllGather (pull other half from peer)
    for (int j = tid; j < half_n8; j += 512) {
        int i = pr_off8 + j;
        uint4 p = peer_scr8[i];
        const auto* hp = reinterpret_cast<const half2*>(&p);
        float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
        float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
        dst4[i * 2]     = make_float4(f0.x, f0.y, f1.x, f1.y);
        dst4[i * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }

    // For M >= 2: Post-RMSNorm + iHC Post-Add runs in dedicated Multi-SM <<<M, 256>>> kernel (Mx HBM bandwidth!)
    if constexpr (IsSingleToken) {
        __syncthreads();
        const int D4 = D >> 2; // 768 float4s
        const float4* w4 = reinterpret_cast<const float4*>(d_post_norm_w);
        const float4* b4 = reinterpret_cast<const float4*>(s_b1);
        float inv = 1.0f;
        if (d_post_norm_w) {
            float sq = 0.0f;
            for (int i = tid; i < D4; i += 512) {
                float4 v = b4[i];
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
            sq = ht_ar_warp_sum_f32(sq);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                float t = (lane < 16) ? s_red[lane] : 0.0f;
                t = ht_ar_halfwarp16_sum_f32(t);
                if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(D) + rms_eps);
            }
            __syncthreads();
            inv = s_red[0];
        }
        const float p0 = d_h_post_M4[0], p1 = d_h_post_M4[1], p2 = d_h_post_M4[2], p3 = d_h_post_M4[3];
        float4* s0 = reinterpret_cast<float4*>(d_streams_M4D + 0 * D);
        float4* s1 = reinterpret_cast<float4*>(d_streams_M4D + 1 * D);
        float4* s2 = reinterpret_cast<float4*>(d_streams_M4D + 2 * D);
        float4* s3 = reinterpret_cast<float4*>(d_streams_M4D + 3 * D);
        for (int i = tid; i < D4; i += 512) {
            float4 b = b4[i];
            if (d_post_norm_w) {
                float4 w = __ldg(&w4[i]);
                b.x *= inv * w.x; b.y *= inv * w.y; b.z *= inv * w.z; b.w *= inv * w.w;
            }
            float4 a0 = s0[i]; a0.x = fmaf(p0, b.x, a0.x); a0.y = fmaf(p0, b.y, a0.y); a0.z = fmaf(p0, b.z, a0.z); a0.w = fmaf(p0, b.w, a0.w); s0[i] = a0;
            float4 a1 = s1[i]; a1.x = fmaf(p1, b.x, a1.x); a1.y = fmaf(p1, b.y, a1.y); a1.z = fmaf(p1, b.z, a1.z); a1.w = fmaf(p1, b.w, a1.w); s1[i] = a1;
            float4 a2 = s2[i]; a2.x = fmaf(p2, b.x, a2.x); a2.y = fmaf(p2, b.y, a2.y); a2.z = fmaf(p2, b.z, a2.z); a2.w = fmaf(p2, b.w, a2.w); s2[i] = a2;
            float4 a3 = s3[i]; a3.x = fmaf(p3, b.x, a3.x); a3.y = fmaf(p3, b.y, a3.y); a3.z = fmaf(p3, b.z, a3.z); a3.w = fmaf(p3, b.w, a3.w); s3[i] = a3;
        }
    }
}

// Zero-Spill 12KB-SMEM Multi-SM Parallel (opt Fused Rank-2 Uncensor) + Post-RMSNorm + iHC
//   512 threads (16 warps) -> bit-identical FP32 reduction tree to M=1..3 smallM_kernel!
__global__ void __launch_bounds__(512) tp4_post_rmsnorm_ihc_multism_kernel(
    const float* __restrict__ d_branch_MD,
    float*       __restrict__ d_streams_M4D,
    const float* __restrict__ d_h_post_M4,
    const float* __restrict__ d_post_norm_w,
    int32_t M, int32_t D, float rms_eps,
    const float*   __restrict__ unc_u_2D = nullptr,
    const float*   __restrict__ unc_v_2D = nullptr,
    float          unc_scale = 0.0f,
    const int32_t* __restrict__ d_unc_en = nullptr,
    const uint8_t* __restrict__ d_unc_mask = nullptr) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_red[16];
    __shared__ float s_red1[16];
    __shared__ float s_hp[4];
    __shared__ float4 s_b4[768]; // Exact 12 KB -> 0 spill!
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid < 4) s_hp[tid] = d_h_post_M4[m * 4 + tid];
    const int D4   = D >> 2; // 768 float4s
    const float4* b4 = reinterpret_cast<const float4*>(d_branch_MD + static_cast<size_t>(m) * D);

    const bool do_unc = (unc_u_2D != nullptr && unc_v_2D != nullptr && unc_scale != 0.0f) &&
                        (d_unc_mask ? (d_unc_mask[m] != 0) : (!d_unc_en || (*d_unc_en != 0)));
    float inv = 1.0f;
    if (do_unc) {
        {
            const float4* v0_4 = reinterpret_cast<const float4*>(unc_v_2D);
            const float4* v1_4 = reinterpret_cast<const float4*>(unc_v_2D + D);
            float d0 = 0.0f, d1 = 0.0f;
            for (int i = tid; i < D4; i += 512) {
                float4 v = b4[i];
                s_b4[i] = v;
                float4 a = __ldg(&v0_4[i]);
                float4 b = __ldg(&v1_4[i]);
                d0 = fmaf(v.x, a.x, fmaf(v.y, a.y, fmaf(v.z, a.z, fmaf(v.w, a.w, d0))));
                d1 = fmaf(v.x, b.x, fmaf(v.y, b.y, fmaf(v.z, b.z, fmaf(v.w, b.w, d1))));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_down_sync(0xFFFFFFFFu, d0, off);
                d1 += __shfl_down_sync(0xFFFFFFFFu, d1, off);
            }
            if (lane == 0) { s_red[warp] = d0; s_red1[warp] = d1; }
            __syncthreads();
            if (warp == 0) {
                float t0 = (lane < 16) ? s_red[lane]  : 0.0f;
                float t1 = (lane < 16) ? s_red1[lane] : 0.0f;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    t0 += __shfl_down_sync(0xFFFFFFFFu, t0, off);
                    t1 += __shfl_down_sync(0xFFFFFFFFu, t1, off);
                }
                if (lane == 0) { s_red[0] = -unc_scale * t0; s_red1[0] = -unc_scale * t1; }
            }
            __syncthreads();
        }
        const float c0 = s_red[0], c1 = s_red1[0];
        const float4* u0_4 = reinterpret_cast<const float4*>(unc_u_2D);
        const float4* u1_4 = reinterpret_cast<const float4*>(unc_u_2D + D);
        float sq = 0.0f;
        for (int i = tid; i < D4; i += 512) {
            float4 v = s_b4[i];
            float4 a = __ldg(&u0_4[i]);
            float4 b = __ldg(&u1_4[i]);
            v.x = fmaf(c1, b.x, fmaf(c0, a.x, v.x));
            v.y = fmaf(c1, b.y, fmaf(c0, a.y, v.y));
            v.z = fmaf(c1, b.z, fmaf(c0, a.z, v.z));
            v.w = fmaf(c1, b.w, fmaf(c0, a.w, v.w));
            s_b4[i] = v;
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
        if (d_post_norm_w) {
            sq = ht_ar_warp_sum_f32(sq);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                float t = (lane < 16) ? s_red[lane] : 0.0f;
                t = ht_ar_halfwarp16_sum_f32(t);
                if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(D) + rms_eps);
            }
            __syncthreads();
            inv = s_red[0];
        }
    } else if (d_post_norm_w) {
        float sq = 0.0f;
        for (int i = tid; i < D4; i += 512) {
            float4 v = b4[i];
            s_b4[i] = v;
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
        sq = ht_ar_warp_sum_f32(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 16) ? s_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) t += __shfl_down_sync(0xFFFFFFFFu, t, off);
            if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(D) + rms_eps);
        }
        __syncthreads();
        inv = s_red[0];
    } else {
        for (int i = tid; i < D4; i += 512) s_b4[i] = b4[i];
    }

    __syncthreads();
    const float4* w4 = reinterpret_cast<const float4*>(d_post_norm_w);
    float4* s_ptr = reinterpret_cast<float4*>(d_streams_M4D + static_cast<size_t>(m) * (4 * D));
    for (int i = tid; i < D4; i += 512) {
        float4 b = s_b4[i];
        if (d_post_norm_w) {
            float4 w = __ldg(&w4[i]);
            b.x *= inv * w.x; b.y *= inv * w.y; b.z *= inv * w.z; b.w *= inv * w.w;
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float ps = s_hp[s];
            float4 a = s_ptr[s * D4 + i];
            a.x = fmaf(ps, b.x, a.x); a.y = fmaf(ps, b.y, a.y); a.z = fmaf(ps, b.z, a.z); a.w = fmaf(ps, b.w, a.w);
            s_ptr[s * D4 + i] = a;
        }
    }
}

// -----------------------------------------------------------------------------
// Ultra-Light Fused 3-Barrier FP16 AllReduce + Rank-2 Uncensor + Post-RMSNorm + iHC
//   for M = 2 and M = 3 (24 KB / 36 KB SMEM -> eliminates 84 extra kernels & 84 HBM roundtrips!)
// -----------------------------------------------------------------------------
template <int M_FIX>
__global__ void __launch_bounds__(512) tp4_hier_fp16_ar_fused_ihc_smallM_kernel(
    int32_t rank,
    float* __restrict__ d_branch_MD,
    float* __restrict__ d_streams_M4D,
    const float* __restrict__ d_h_post_M4,
    const float* __restrict__ d_post_norm_w,
    float* __restrict__ d_my_scratch,
    float* __restrict__ d_nvlink_peer_scratch,
    Tp4CommChannel* __restrict__ my_ch,
    Tp4CommChannel* __restrict__ peer_ch,
    uint32_t* __restrict__ d_epoch,
    int32_t D, float rms_eps,
    const uint8_t* __restrict__ pf0 = nullptr, size_t pf0_bytes = 0,
    const uint8_t* __restrict__ pf1 = nullptr, size_t pf1_bytes = 0,
    const uint8_t* __restrict__ pf2 = nullptr, size_t pf2_bytes = 0,
    const float*   __restrict__ unc_u_2D = nullptr,
    const float*   __restrict__ unc_v_2D = nullptr,
    float          unc_scale = 0.0f,
    const int32_t* __restrict__ d_unc_en = nullptr,
    const uint8_t* __restrict__ d_unc_mask = nullptr) {
    if (blockIdx.x > 0) {
        const int wtid = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
        const int wstr = (gridDim.x - 1) * blockDim.x;
        ht_l2_prefetch_range(pf0, pf0_bytes, wtid, wstr);
        ht_l2_prefetch_range(pf1, pf1_bytes, wtid, wstr);
        ht_l2_prefetch_range(pf2, pf2_bytes, wtid, wstr);
        return;
    }
    __shared__ uint32_t s_ep;
    __shared__ float s_red[16];
    __shared__ float s_red1[16];
    __shared__ float4 s_b4[M_FIX * 768];
    const uint32_t epoch = next_epoch(d_epoch, &s_ep);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const bool is_leader = (rank == 0 || rank == 2);
    const int peer = rank ^ 1;
    const int other_leader = (rank == 0) ? 2 : 0;

    const int n8 = (M_FIX * D) >> 3;
    const int32_t slot_off8 = static_cast<int32_t>((epoch & 1u) * (HT_AR_MAX_ELEMS >> 3));
    auto* buf4      = reinterpret_cast<float4*>(d_branch_MD);
    auto* my_scr8   = reinterpret_cast<uint4*>(d_my_scratch) + slot_off8;
    auto* peer_scr8 = reinterpret_cast<uint4*>(d_nvlink_peer_scratch) + slot_off8;

    if (!is_leader) {
        for (int i = tid; i < n8; i += 512) {
            float4 a = buf4[i * 2];
            float4 b = buf4[i * 2 + 1];
            uint4 out;
            auto* h2 = reinterpret_cast<half2*>(&out);
            h2[0] = __floats2half2_rn(a.x, a.y);
            h2[1] = __floats2half2_rn(a.z, a.w);
            h2[2] = __floats2half2_rn(b.x, b.y);
            h2[3] = __floats2half2_rn(b.z, b.w);
            my_scr8[i] = out;
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(&my_ch->arrive_stage1[rank], epoch);
            wait_sys_epoch(&my_ch->arrive_stage3[peer], epoch);
        }
        __syncthreads();
        for (int i = tid; i < n8; i += 512) {
            uint4 p = peer_scr8[i];
            const auto* hp = reinterpret_cast<const half2*>(&p);
            float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
            float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
            s_b4[i * 2]     = make_float4(f0.x, f0.y, f1.x, f1.y);
            s_b4[i * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
        __syncthreads();
    } else {
        if (tid == 0) wait_sys_epoch(&my_ch->arrive_stage1[peer], epoch);
        __syncthreads();

        auto* peer_dst8 = reinterpret_cast<uint4*>(peer_ch->sock0_sum) + slot_off8;
        auto* my_src8   = reinterpret_cast<uint4*>(my_ch->sock0_sum) + slot_off8;

        for (int i = tid; i < n8; i += 512) {
            float4 loc0 = buf4[i * 2];
            float4 loc1 = buf4[i * 2 + 1];
            // Symmetric FP16 round-trip on local operand matching split2ch/smallM (0 cross-rank/M drift!)
            float2 l0 = __half22float2(__floats2half2_rn(loc0.x, loc0.y));
            float2 l1 = __half22float2(__floats2half2_rn(loc0.z, loc0.w));
            float2 l2 = __half22float2(__floats2half2_rn(loc1.x, loc1.y));
            float2 l3 = __half22float2(__floats2half2_rn(loc1.z, loc1.w));
            uint4 p = peer_scr8[i];
            const auto* hp = reinterpret_cast<const half2*>(&p);
            float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
            float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
            float4 sum0 = make_float4(l0.x + f0.x, l0.y + f0.y, l1.x + f1.x, l1.y + f1.y);
            float4 sum1 = make_float4(l2.x + f2.x, l2.y + f2.y, l3.x + f3.x, l3.y + f3.y);
            uint4 out;
            auto* ho = reinterpret_cast<half2*>(&out);
            ho[0] = __floats2half2_rn(sum0.x, sum0.y);
            ho[1] = __floats2half2_rn(sum0.z, sum0.w);
            ho[2] = __floats2half2_rn(sum1.x, sum1.y);
            ho[3] = __floats2half2_rn(sum1.z, sum1.w);
            peer_dst8[i] = out;
            float2 q0 = __half22float2(ho[0]), q1 = __half22float2(ho[1]);
            float2 q2 = __half22float2(ho[2]), q3 = __half22float2(ho[3]);
            s_b4[i * 2]     = make_float4(q0.x, q0.y, q1.x, q1.y);
            s_b4[i * 2 + 1] = make_float4(q2.x, q2.y, q3.x, q3.y);
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(&peer_ch->arrive_stage2[rank], epoch);
            wait_sys_epoch(&my_ch->arrive_stage2[other_leader], epoch);
        }
        __syncthreads();

        for (int i = tid; i < n8; i += 512) {
            float4 sum0 = s_b4[i * 2];
            float4 sum1 = s_b4[i * 2 + 1];
            uint4 ot = my_src8[i];
            const auto* ho = reinterpret_cast<const half2*>(&ot);
            float2 g0 = __half22float2(ho[0]), g1 = __half22float2(ho[1]);
            float2 g2 = __half22float2(ho[2]), g3 = __half22float2(ho[3]);
            float4 t0 = make_float4(sum0.x + g0.x, sum0.y + g0.y, sum0.z + g1.x, sum0.w + g1.y);
            float4 t1 = make_float4(sum1.x + g2.x, sum1.y + g2.y, sum1.z + g3.x, sum1.w + g3.y);
            uint4 out;
            auto* h2 = reinterpret_cast<half2*>(&out);
            h2[0] = __floats2half2_rn(t0.x, t0.y);
            h2[1] = __floats2half2_rn(t0.z, t0.w);
            h2[2] = __floats2half2_rn(t1.x, t1.y);
            h2[3] = __floats2half2_rn(t1.z, t1.w);
            my_scr8[i] = out;
            float2 r0 = __half22float2(h2[0]), r1 = __half22float2(h2[1]);
            float2 r2 = __half22float2(h2[2]), r3 = __half22float2(h2[3]);
            s_b4[i * 2]     = make_float4(r0.x, r0.y, r1.x, r1.y);
            s_b4[i * 2 + 1] = make_float4(r2.x, r2.y, r3.x, r3.y);
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u32(&my_ch->arrive_stage3[rank], epoch);
        }
    }

    // Fused per-token epilogue straight out of SMEM s_b4 (0 HBM roundtrip for d_branch_MD!)
    const int D4 = D >> 2; // 768
    const float4* w4 = reinterpret_cast<const float4*>(d_post_norm_w);
    const float4* v0_4 = reinterpret_cast<const float4*>(unc_v_2D);
    const float4* v1_4 = reinterpret_cast<const float4*>(unc_v_2D + D);
    const float4* u0_4 = reinterpret_cast<const float4*>(unc_u_2D);
    const float4* u1_4 = reinterpret_cast<const float4*>(unc_u_2D + D);
    const bool unc_base = (unc_u_2D != nullptr && unc_v_2D != nullptr && unc_scale != 0.0f);

    #pragma unroll
    for (int m = 0; m < M_FIX; ++m) {
        const int base4 = m * 768;
        const bool do_unc = unc_base && (d_unc_mask ? (d_unc_mask[m] != 0) : (!d_unc_en || (*d_unc_en != 0)));
        if (do_unc) {
            float d0 = 0.0f, d1 = 0.0f;
            for (int i = tid; i < D4; i += 512) {
                float4 v = s_b4[base4 + i];
                float4 a = __ldg(&v0_4[i]);
                float4 b = __ldg(&v1_4[i]);
                d0 = fmaf(v.x, a.x, fmaf(v.y, a.y, fmaf(v.z, a.z, fmaf(v.w, a.w, d0))));
                d1 = fmaf(v.x, b.x, fmaf(v.y, b.y, fmaf(v.z, b.z, fmaf(v.w, b.w, d1))));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_down_sync(0xFFFFFFFFu, d0, off);
                d1 += __shfl_down_sync(0xFFFFFFFFu, d1, off);
            }
            if (lane == 0) { s_red[warp] = d0; s_red1[warp] = d1; }
            __syncthreads();
            if (warp == 0) {
                float t0 = (lane < 16) ? s_red[lane]  : 0.0f;
                float t1 = (lane < 16) ? s_red1[lane] : 0.0f;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    t0 += __shfl_down_sync(0xFFFFFFFFu, t0, off);
                    t1 += __shfl_down_sync(0xFFFFFFFFu, t1, off);
                }
                if (lane == 0) { s_red[0] = -unc_scale * t0; s_red1[0] = -unc_scale * t1; }
            }
            __syncthreads();
            const float c0 = s_red[0], c1 = s_red1[0];
            for (int i = tid; i < D4; i += 512) {
                float4 v = s_b4[base4 + i];
                float4 a = __ldg(&u0_4[i]);
                float4 b = __ldg(&u1_4[i]);
                v.x = fmaf(c1, b.x, fmaf(c0, a.x, v.x));
                v.y = fmaf(c1, b.y, fmaf(c0, a.y, v.y));
                v.z = fmaf(c1, b.z, fmaf(c0, a.z, v.z));
                v.w = fmaf(c1, b.w, fmaf(c0, a.w, v.w));
                s_b4[base4 + i] = v;
            }
            __syncthreads();
        }

        float inv = 1.0f;
        if (d_post_norm_w) {
            float sq = 0.0f;
            for (int i = tid; i < D4; i += 512) {
                float4 v = s_b4[base4 + i];
                sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
            }
            sq = ht_ar_warp_sum_f32(sq);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                float t = (lane < 16) ? s_red[lane] : 0.0f;
                t = ht_ar_halfwarp16_sum_f32(t);
                if (lane == 0) s_red[0] = rsqrtf(t / static_cast<float>(D) + rms_eps);
            }
            __syncthreads();
            inv = s_red[0];
        }

        const float* hp = d_h_post_M4 + m * 4;
        const float p0 = hp[0], p1 = hp[1], p2 = hp[2], p3 = hp[3];
        float4* s_ptr = reinterpret_cast<float4*>(d_streams_M4D + static_cast<size_t>(m) * (4 * D));
        for (int i = tid; i < D4; i += 512) {
            float4 b = s_b4[base4 + i];
            if (d_post_norm_w) {
                float4 w = __ldg(&w4[i]);
                b.x *= inv * w.x; b.y *= inv * w.y; b.z *= inv * w.z; b.w *= inv * w.w;
            }
            float4 a;
            a = s_ptr[i];          a.x = fmaf(p0, b.x, a.x); a.y = fmaf(p0, b.y, a.y); a.z = fmaf(p0, b.z, a.z); a.w = fmaf(p0, b.w, a.w); s_ptr[i]          = a;
            a = s_ptr[D4 + i];     a.x = fmaf(p1, b.x, a.x); a.y = fmaf(p1, b.y, a.y); a.z = fmaf(p1, b.z, a.z); a.w = fmaf(p1, b.w, a.w); s_ptr[D4 + i]     = a;
            a = s_ptr[2 * D4 + i]; a.x = fmaf(p2, b.x, a.x); a.y = fmaf(p2, b.y, a.y); a.z = fmaf(p2, b.z, a.z); a.w = fmaf(p2, b.w, a.w); s_ptr[2 * D4 + i] = a;
            a = s_ptr[3 * D4 + i]; a.x = fmaf(p3, b.x, a.x); a.y = fmaf(p3, b.y, a.y); a.z = fmaf(p3, b.z, a.z); a.w = fmaf(p3, b.w, a.w); s_ptr[3 * D4 + i] = a;
        }
        __syncthreads();
    }
}


// =============================================================================
// M >= 8 Cross-PCIe Group-128 INT8 2x-Compressed Split-Half AllReduce
//   - Stage 1 (Intra-Pair NVLink 0<->1, 2<->3): Exact FP16 -> FP32 pair sum (0 loss!)
//   - Stage 2 (Cross-Socket PCIe Gen3 0<->2, 1<->3): Warp-level Group-128 INT8 + FP32 scale
//     (132 B vs 256 B = 1.94x LESS PCIe wire traffic, 128B coalesced posted writes, 0 extra memory!)
//   - Stage 3 (Intra-Pair NVLink AllGather): Exact FP16 -> FP32 (0 loss!)
//   - Co-launches Blocks 1..4 L2 weight prefetch during PCIe RTT, 0 spills, 100% Static CUDA Graph safe!
// =============================================================================
__global__ void __launch_bounds__(512) tp4_split2ch_g128i8_ar_kernel(
    int32_t rank,
    float*       __restrict__ d_branch_MD,
    float*       __restrict__ d_my_scratch,
    const float* __restrict__ d_nvlink_peer_scratch,
    Tp4CommChannel* my_ch,
    Tp4CommChannel* peer_ch,
    uint32_t*    __restrict__ d_epoch,
    int32_t M, int32_t D,
    const uint8_t* __restrict__ pf0 = nullptr, size_t pf0_bytes = 0,
    const uint8_t* __restrict__ pf1 = nullptr, size_t pf1_bytes = 0,
    const uint8_t* __restrict__ pf2 = nullptr, size_t pf2_bytes = 0) {
    if (blockIdx.x > 0) {
        const int workers = gridDim.x - 1;
        const int wtid    = (blockIdx.x - 1) * 512 + threadIdx.x;
        const int wstride = workers * 512;
        ht_l2_prefetch_range(pf0, pf0_bytes, wtid, wstride);
        ht_l2_prefetch_range(pf1, pf1_bytes, wtid, wstride);
        ht_l2_prefetch_range(pf2, pf2_bytes, wtid, wstride);
        return;
    }

    __shared__ uint32_t s_ep;
    const uint32_t epoch = next_epoch(d_epoch, &s_ep);
    const int tid  = threadIdx.x; // 0..511 (16 warps)
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int peer  = rank ^ 1;
    const int xpeer = rank ^ 2;
    const bool is_hi = (rank & 1) != 0;

    const int32_t n_elems = M * D; // divisible by 256 (M >= 8, D = 3072)
    const int32_t n8      = n_elems >> 3;
    const int32_t half_n8 = n8 >> 1;
    const int32_t num_g   = n_elems >> 7; // 128 elems per group
    const int32_t half_g  = num_g >> 1;
    const int32_t my_off_g = is_hi ? half_g : 0;
    const int32_t pr_off8  = is_hi ? 0 : half_n8;

    const int32_t slot_off8 = static_cast<int32_t>((epoch & 1u) * (HT_AR_MAX_ELEMS >> 3));
    auto* buf4      = reinterpret_cast<float4*>(d_branch_MD);
    auto* my_scr8   = reinterpret_cast<uint4*>(d_my_scratch) + slot_off8;
    auto* peer_scr8 = reinterpret_cast<const uint4*>(d_nvlink_peer_scratch) + slot_off8;
    auto* my_scr4   = reinterpret_cast<uint2*>(my_scr8);
    auto* peer_scr4 = reinterpret_cast<const uint2*>(peer_scr8);

    // Double-buffered INT8+scale layout inside existing sock0_sum (slot = 196,608 B: [0..98304) i8, [98304..) f32 scales)
    constexpr size_t kSlotBytes = static_cast<size_t>(HT_AR_MAX_ELEMS) * 2ULL; // 196,608 B
    constexpr size_t kScaleOff  = static_cast<size_t>(HT_AR_MAX_ELEMS);        //  98,304 B
    uint8_t* peer_slot = reinterpret_cast<uint8_t*>(peer_ch->sock0_sum) + static_cast<size_t>(epoch & 1u) * kSlotBytes;
    uint8_t* my_slot   = reinterpret_cast<uint8_t*>(my_ch->sock0_sum)   + static_cast<size_t>(epoch & 1u) * kSlotBytes;
    uint32_t* peer_i8_u32 = reinterpret_cast<uint32_t*>(peer_slot);
    float*    peer_sc     = reinterpret_cast<float*>(peer_slot + kScaleOff);
    const uint32_t* my_i8_u32 = reinterpret_cast<const uint32_t*>(my_slot);
    const float*    my_sc     = reinterpret_cast<const float*>(my_slot + kScaleOff);

    // Stage 1: Write local FP16 into NVLink scratch
    for (int i = tid; i < n8; i += 512) {
        float4 a = buf4[i * 2];
        float4 b = buf4[i * 2 + 1];
        uint4 out;
        auto* h2 = reinterpret_cast<half2*>(&out);
        h2[0] = __floats2half2_rn(a.x, a.y);
        h2[1] = __floats2half2_rn(a.z, a.w);
        h2[2] = __floats2half2_rn(b.x, b.y);
        h2[3] = __floats2half2_rn(b.z, b.w);
        my_scr8[i] = out;
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(&my_ch->arrive_stage1[rank], epoch);
        wait_sys_epoch(&my_ch->arrive_stage1[peer], epoch);
    }
    __syncthreads();

    // Stage 2A: NVLink Pair Sum (exact FP32) + Warp Group-128 INT8 Quant -> 128B Coalesced Posted PCIe Write!
    for (int g = warp; g < half_g; g += 16) {
        const int grp  = my_off_g + g;
        const int idx4 = (grp << 5) + lane; // 32 lanes x 4 elems = 128 elems
        uint2 ua = my_scr4[idx4];
        uint2 ub = peer_scr4[idx4];
        const auto* ha = reinterpret_cast<const half2*>(&ua);
        const auto* hb = reinterpret_cast<const half2*>(&ub);
        float2 fa0 = __half22float2(ha[0]), fb0 = __half22float2(hb[0]);
        float2 fa1 = __half22float2(ha[1]), fb1 = __half22float2(hb[1]);
        float4 loc = make_float4(fa0.x + fb0.x, fa0.y + fb0.y, fa1.x + fb1.x, fa1.y + fb1.y);
        buf4[idx4] = loc;

        float mx = fmaxf(fmaxf(fabsf(loc.x), fabsf(loc.y)), fmaxf(fabsf(loc.z), fabsf(loc.w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        }
        const float sc  = fmaxf(mx, 1e-8f) * (1.0f / 127.0f);
        const float inv = 1.0f / sc;
        const int q0 = max(-127, min(127, __float2int_rn(loc.x * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(loc.y * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(loc.z * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(loc.w * inv)));
        const uint32_t pk = (static_cast<uint32_t>(q0 & 0xFF))
                          | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                          | (static_cast<uint32_t>(q2 & 0xFF) << 16)
                          | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        peer_i8_u32[idx4] = pk;
        if (lane == 0) peer_sc[grp] = sc;
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(&peer_ch->arrive_stage2[rank], epoch);
        wait_sys_epoch(&my_ch->arrive_stage2[xpeer], epoch);
    }
    __syncthreads();

    // Stage 2B: Local-NUMA Read INT8 + Dequant + Sum + Exact FP16 Write into NVLink Scratch
    for (int g = warp; g < half_g; g += 16) {
        const int grp  = my_off_g + g;
        const int idx4 = (grp << 5) + lane;
        const float sc = my_sc[grp];
        const uint32_t pk = my_i8_u32[idx4];
        const float g0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * sc;
        const float g1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)) * sc;
        const float g2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)) * sc;
        const float g3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)) * sc;
        float4 loc = buf4[idx4];
        float4 o = make_float4(loc.x + g0, loc.y + g1, loc.z + g2, loc.w + g3);
        buf4[idx4] = o;
        uint2 out;
        auto* ho = reinterpret_cast<half2*>(&out);
        ho[0] = __floats2half2_rn(o.x, o.y);
        ho[1] = __floats2half2_rn(o.z, o.w);
        my_scr4[idx4] = out;
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(&my_ch->arrive_stage3[rank], epoch);
        wait_sys_epoch(&my_ch->arrive_stage3[peer], epoch);
    }
    __syncthreads();

    // Stage 3: NVLink AllGather (pull other half from peer in exact FP16)
    for (int j = tid; j < half_n8; j += 512) {
        int i = pr_off8 + j;
        uint4 p = peer_scr8[i];
        const auto* hp = reinterpret_cast<const half2*>(&p);
        float2 f0 = __half22float2(hp[0]), f1 = __half22float2(hp[1]);
        float2 f2 = __half22float2(hp[2]), f3 = __half22float2(hp[3]);
        buf4[i * 2]     = make_float4(f0.x, f0.y, f1.x, f1.y);
        buf4[i * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
}


void Tp4Communicator::allreduce_smallM_fp16_resadd(
    int32_t rank, float* d_buf_fp32, float* d_h_MD,
    const float* d_post_norm_w_opt, int32_t M, int32_t D, float rms_eps, cudaStream_t stream) {
    if (pcie_only_) {
        if (has_p2p_ && d_nvlink_buf_[rank] != nullptr && d_nvlink_flag_[rank] != nullptr &&
            M >= 1 && M <= 32 && D <= 4096 && (D & 7) == 0 && (M * D) <= HT_AR_MAX_ELEMS) {
            if (num_gpus_ == 4 && M >= 3 && (D & 15) == 0) {
                const int p1 = rank ^ 1;
                const int p2 = rank ^ 2;
                pcie_p2p_allreduce_4gpu_rsag_resadd_kernel<<<M, 512, 0, stream>>>(
                    rank, d_buf_fp32, d_h_MD, d_post_norm_w_opt,
                    reinterpret_cast<uint8_t*>(d_nvlink_buf_[rank]),
                    reinterpret_cast<uint8_t*>(d_nvlink_buf_[p1]),
                    reinterpret_cast<uint8_t*>(d_nvlink_buf_[p2]),
                    d_nvlink_flag_[rank], d_nvlink_flag_[p1], d_nvlink_flag_[p2],
                    d_epoch_[rank], M, D, rms_eps);
                return;
            }
            const size_t slot_stride_b = static_cast<size_t>(HT_AR_MAX_ELEMS) * sizeof(half);
            uint8_t*  dsts[3]   = {nullptr, nullptr, nullptr};
            uint32_t* pflags[3] = {nullptr, nullptr, nullptr};
            for (int step = 1; step < num_gpus_; ++step) {
                const int p = (rank + step) % num_gpus_;
                const int inbox_idx = (rank < p) ? rank : (rank - 1);
                dsts[step - 1]   = reinterpret_cast<uint8_t*>(d_nvlink_buf_[p]) + static_cast<size_t>(inbox_idx) * slot_stride_b;
                pflags[step - 1] = &d_nvlink_flag_[p][rank];
            }
            pcie_p2p_allreduce_smallM_fp16_resadd_kernel<<<M, 512, 0, stream>>>(
                rank, num_gpus_, d_buf_fp32, d_h_MD, d_post_norm_w_opt,
                reinterpret_cast<uint8_t*>(d_nvlink_buf_[rank]), dsts[0], dsts[1], dsts[2],
                d_nvlink_flag_[rank], pflags[0], pflags[1], pflags[2],
                d_epoch_[rank], M, D, rms_eps);
            return;
        }
        pcie_allreduce_smallM_fp16_resadd_kernel<<<1, 512, 0, stream>>>(
            rank, num_gpus_, d_buf_fp32, d_h_MD, d_post_norm_w_opt, ch_, d_epoch_[rank], M, D, rms_eps);
        return;
    }
    int peer = rank ^ 1;
    Tp4CommChannel* my_ch   = (rank < 2) ? ch_ : ch_s1_;
    Tp4CommChannel* peer_ch = (rank < 2) ? ch_s1_ : ch_;
    tp4_hier_allreduce_smallM_fp16_resadd_kernel<<<1, 512, 0, stream>>>(
        rank, d_buf_fp32, d_h_MD, d_post_norm_w_opt,
        d_peer_scratch_[rank], d_peer_scratch_[peer], my_ch, peer_ch, d_epoch_[rank], M, D, rms_eps);
}

void Tp4Communicator::allreduce_fp16_fused_rmsnorm_ihc(
    int32_t rank, float* d_branch_MD, float* d_streams_M4D,
    const float* d_h_post_M4, const float* d_post_norm_w,
    int32_t M, int32_t D, float rms_eps, cudaStream_t stream,
    const L2PrefetchHints* pf_hints,
    const FusedRank2Uncensor* unc) {
    const float*   u_u = unc ? unc->u_2D       : nullptr;
    const float*   u_v = unc ? unc->v_2D       : nullptr;
    const float    u_s = unc ? unc->scale      : 0.0f;
    const int32_t* u_e = unc ? unc->d_enabled  : nullptr;
    const uint8_t* u_m = unc ? unc->d_row_mask : nullptr;
    if (pcie_only_) {
        const bool can_p2p = (has_p2p_ && d_nvlink_buf_[rank] != nullptr && d_nvlink_flag_[rank] != nullptr && (M * D) <= HT_AR_MAX_ELEMS);
        if (can_p2p) {
            const bool fuse_ihc = (M >= 1 && M <= 32 && D == 3072 && u_u == nullptr);
            if (num_gpus_ == 4 && M >= 3 && M <= 32 && D <= 4096 && (D & 15) == 0) {
                const int p1 = rank ^ 1;
                const int p2 = rank ^ 2;
                pcie_p2p_allreduce_4gpu_rsag_fp16_kernel<<<M, 512, 0, stream>>>(
                    rank, d_branch_MD, d_streams_M4D, d_h_post_M4, d_post_norm_w,
                    reinterpret_cast<uint8_t*>(d_nvlink_buf_[rank]),
                    reinterpret_cast<uint8_t*>(d_nvlink_buf_[p1]),
                    reinterpret_cast<uint8_t*>(d_nvlink_buf_[p2]),
                    d_nvlink_flag_[rank], d_nvlink_flag_[p1], d_nvlink_flag_[p2],
                    d_epoch_[rank], M, D, rms_eps, fuse_ihc);
            } else {
                const size_t slot_stride_b = static_cast<size_t>(HT_AR_MAX_ELEMS) * sizeof(half);
                uint8_t*  dsts[3]   = {nullptr, nullptr, nullptr};
                uint32_t* pflags[3] = {nullptr, nullptr, nullptr};
                for (int step = 1; step < num_gpus_; ++step) {
                    const int p = (rank + step) % num_gpus_;
                    const int inbox_idx = (rank < p) ? rank : (rank - 1);
                    dsts[step - 1]   = reinterpret_cast<uint8_t*>(d_nvlink_buf_[p]) + static_cast<size_t>(inbox_idx) * slot_stride_b;
                    pflags[step - 1] = &d_nvlink_flag_[p][rank];
                }
                pcie_p2p_allreduce_fp16_kernel<<<M, 512, 0, stream>>>(
                    rank, num_gpus_, d_branch_MD, d_streams_M4D, d_h_post_M4, d_post_norm_w,
                    reinterpret_cast<uint8_t*>(d_nvlink_buf_[rank]), dsts[0], dsts[1], dsts[2],
                    d_nvlink_flag_[rank], pflags[0], pflags[1], pflags[2],
                    d_epoch_[rank], M, D, rms_eps, fuse_ihc);
            }
            if (!fuse_ihc) {
                tp4_post_rmsnorm_ihc_multism_kernel<<<M, 512, 0, stream>>>(
                    d_branch_MD, d_streams_M4D, d_h_post_M4, d_post_norm_w, M, D, rms_eps,
                    u_u, u_v, u_s, u_e, u_m);
            }
            return;
        }
        pcie_allreduce_fp16_kernel<<<1, 512, 0, stream>>>(
            rank, num_gpus_, d_branch_MD, ch_, d_epoch_[rank], M * D);
        tp4_post_rmsnorm_ihc_multism_kernel<<<M, 512, 0, stream>>>(
            d_branch_MD, d_streams_M4D, d_h_post_M4, d_post_norm_w, M, D, rms_eps,
            u_u, u_v, u_s, u_e, u_m);
        return;
    }
    static const bool s_l2pf_en = []() {
        const char* e = std::getenv("HUATENG_L2_PREFETCH");
        return !e || (std::atoi(e) != 0);
    }();
    const uint8_t* p0 = nullptr; size_t b0 = 0;
    const uint8_t* p1 = nullptr; size_t b1 = 0;
    const uint8_t* p2 = nullptr; size_t b2 = 0;
    if (s_l2pf_en && pf_hints) {
        p0 = static_cast<const uint8_t*>(pf_hints->ptr[0]); b0 = pf_hints->bytes[0];
        p1 = static_cast<const uint8_t*>(pf_hints->ptr[1]); b1 = pf_hints->bytes[1];
        p2 = static_cast<const uint8_t*>(pf_hints->ptr[2]); b2 = pf_hints->bytes[2];
    }
    const int ar_grid = (b0 > 0 || b1 > 0 || b2 > 0) ? 5 : 1;

    int peer = rank ^ 1;
    Tp4CommChannel* my_ch   = (rank < 2) ? ch_ : ch_s1_;
    Tp4CommChannel* peer_ch = (rank < 2) ? ch_s1_ : ch_;
    if (M == 1 && D == 3072) {
        tp4_hier_fp16_ar_fused_ihc_smallM_kernel<1><<<ar_grid, 512, 0, stream>>>(
            rank, d_branch_MD, d_streams_M4D, d_h_post_M4, d_post_norm_w,
            d_peer_scratch_[rank], d_peer_scratch_[peer], my_ch, peer_ch, d_epoch_[rank], D, rms_eps,
            p0, b0, p1, b1, p2, b2, u_u, u_v, u_s, u_e, u_m);
    } else if (M == 2 && D == 3072) {
        tp4_hier_fp16_ar_fused_ihc_smallM_kernel<2><<<ar_grid, 512, 0, stream>>>(
            rank, d_branch_MD, d_streams_M4D, d_h_post_M4, d_post_norm_w,
            d_peer_scratch_[rank], d_peer_scratch_[peer], my_ch, peer_ch, d_epoch_[rank], D, rms_eps,
            p0, b0, p1, b1, p2, b2, u_u, u_v, u_s, u_e, u_m);
    } else if (M == 3 && D == 3072) {
        tp4_hier_fp16_ar_fused_ihc_smallM_kernel<3><<<ar_grid, 512, 0, stream>>>(
            rank, d_branch_MD, d_streams_M4D, d_h_post_M4, d_post_norm_w,
            d_peer_scratch_[rank], d_peer_scratch_[peer], my_ch, peer_ch, d_epoch_[rank], D, rms_eps,
            p0, b0, p1, b1, p2, b2, u_u, u_v, u_s, u_e, u_m);
    } else {
        static const int32_t s_ar_i8_min_m = []() {
            const char* e = std::getenv("HUATENG_DECODE_AR_I8_MIN_M");
            return (e && e[0]) ? std::atoi(e) : 0;
        }();
        if (s_ar_i8_min_m > 0 && M >= s_ar_i8_min_m && M <= 32 && ((M * D) & 255) == 0) {
            tp4_split2ch_g128i8_ar_kernel<<<ar_grid, 512, 0, stream>>>(
                rank, d_branch_MD, d_peer_scratch_[rank], d_peer_scratch_[peer],
                my_ch, peer_ch, d_epoch_[rank], M, D, p0, b0, p1, b1, p2, b2);
        } else {
            tp4_split2ch_fp16_ar_fused_ihc_kernel<false><<<ar_grid, 512, 0, stream>>>(
                rank, d_branch_MD, d_streams_M4D, d_h_post_M4, d_post_norm_w,
                d_peer_scratch_[rank], d_peer_scratch_[peer], my_ch, peer_ch, d_epoch_[rank], M, D, rms_eps,
                p0, b0, p1, b1, p2, b2);
        }
        tp4_post_rmsnorm_ihc_multism_kernel<<<M, 512, 0, stream>>>(
            d_branch_MD, d_streams_M4D, d_h_post_M4, d_post_norm_w, M, D, rms_eps,
            u_u, u_v, u_s, u_e, u_m);
    }
}


// =============================================================================
// 1-Barrier PUSH Double-Buffered Intra-NVLink P2P (~1.8 us, 0 remote poll!)
//   Each GPU writes posted directly into PEER's VRAM slot -> st.release.sys to PEER's flag
//   -> polls ITS OWN LOCAL VRAM flag (L2 hit!) -> reads ITS OWN LOCAL VRAM slot!
//   100% race-free: peer cannot write to slot (ep&1) again until ep+2, which waits for ep+1!
// =============================================================================
__global__ void __launch_bounds__(256) nvlink_allgather_pair_fp32_kernel(
    int32_t is_hi,
    float* __restrict__ d_A, int32_t half_A,
    float* __restrict__ d_B, int32_t half_B,
    int32_t M,
    const float* __restrict__ my_nv_buf,
    float* __restrict__ peer_nv_buf,
    const uint32_t* __restrict__ my_flag,
    uint32_t* __restrict__ peer_flag,
    uint32_t* __restrict__ d_nv_epoch) {
    __shared__ uint32_t s_ep;
    const uint32_t ep = next_epoch(d_nv_epoch, &s_ep);
    const int tid = threadIdx.x;
    const int slot = ep & 1u;
    const float* my_slot = my_nv_buf + static_cast<size_t>(slot) * 65536;
    float* pr_slot = peer_nv_buf + static_cast<size_t>(slot) * 65536;

    const int full_A = half_A * 2;
    const int full_B = half_B * 2;
    const int my_offA = is_hi ? half_A : 0;
    const int pr_offA = is_hi ? 0 : half_A;
    const int my_offB = is_hi ? half_B : 0;
    const int pr_offB = is_hi ? 0 : half_B;
    const int totA4 = (M * half_A) >> 2;
    const int totB4 = (M * half_B) >> 2;
    const int hA4 = half_A >> 2;
    const int hB4 = half_B >> 2;

    // Posted NVLink PUSH directly to peer's VRAM slot!
    float4* pr4 = reinterpret_cast<float4*>(pr_slot);
    for (int idx = tid; idx < totA4; idx += 256) {
        int m = idx / hA4, c = idx - m * hA4;
        pr4[idx] = reinterpret_cast<const float4*>(d_A + static_cast<size_t>(m) * full_A + my_offA)[c];
    }
    for (int idx = tid; idx < totB4; idx += 256) {
        int m = idx / hB4, c = idx - m * hB4;
        pr4[totA4 + idx] = reinterpret_cast<const float4*>(d_B + static_cast<size_t>(m) * full_B + my_offB)[c];
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(peer_flag, ep);
        wait_sys_epoch(my_flag, ep);
    }
    __syncthreads();
    // Read peer's pushed payload straight from OUR OWN LOCAL VRAM!
    const float4* my4 = reinterpret_cast<const float4*>(my_slot);
    for (int idx = tid; idx < totA4; idx += 256) {
        int m = idx / hA4, c = idx - m * hA4;
        reinterpret_cast<float4*>(d_A + static_cast<size_t>(m) * full_A + pr_offA)[c] = my4[idx];
    }
    for (int idx = tid; idx < totB4; idx += 256) {
        int m = idx / hB4, c = idx - m * hB4;
        reinterpret_cast<float4*>(d_B + static_cast<size_t>(m) * full_B + pr_offB)[c] = my4[totA4 + idx];
    }
}

__global__ void __launch_bounds__(256) nvlink_allgather_fp32_fp16_kernel(
    int32_t is_hi,
    float* __restrict__ d_A, int32_t half_A,
    half*  __restrict__ d_B, int32_t half_B,
    int32_t M,
    const float* __restrict__ my_nv_buf,
    float* __restrict__ peer_nv_buf,
    const uint32_t* __restrict__ my_flag,
    uint32_t* __restrict__ peer_flag,
    uint32_t* __restrict__ d_nv_epoch) {
    __shared__ uint32_t s_ep;
    const uint32_t ep = next_epoch(d_nv_epoch, &s_ep);
    const int tid = threadIdx.x;
    const int slot = ep & 1u;
    const float* my_slot = my_nv_buf + static_cast<size_t>(slot) * 65536;
    float* pr_slot = peer_nv_buf + static_cast<size_t>(slot) * 65536;

    const int full_A = half_A * 2;
    const int full_B = half_B * 2;
    const int my_offA = is_hi ? half_A : 0;
    const int pr_offA = is_hi ? 0 : half_A;
    const int my_offB = is_hi ? half_B : 0;
    const int pr_offB = is_hi ? 0 : half_B;
    const int totA4 = (M * half_A) >> 2;   // float4 count
    const int totB8 = (M * half_B) >> 3;   // uint4 (8 halfs) count
    const int hA4 = half_A >> 2;
    const int hB8 = half_B >> 3;

    float4* pr_f4 = reinterpret_cast<float4*>(pr_slot);
    uint4*  pr_u4 = reinterpret_cast<uint4*>(pr_f4 + totA4);
    for (int idx = tid; idx < totA4; idx += 256) {
        int m = idx / hA4, c = idx - m * hA4;
        pr_f4[idx] = reinterpret_cast<const float4*>(d_A + static_cast<size_t>(m) * full_A + my_offA)[c];
    }
    for (int idx = tid; idx < totB8; idx += 256) {
        int m = idx / hB8, c = idx - m * hB8;
        pr_u4[idx] = reinterpret_cast<const uint4*>(d_B + static_cast<size_t>(m) * full_B + my_offB)[c];
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(peer_flag, ep);
        wait_sys_epoch(my_flag, ep);
    }
    __syncthreads();
    const float4* my_f4 = reinterpret_cast<const float4*>(my_slot);
    const uint4*  my_u4 = reinterpret_cast<const uint4*>(my_f4 + totA4);
    for (int idx = tid; idx < totA4; idx += 256) {
        int m = idx / hA4, c = idx - m * hA4;
        reinterpret_cast<float4*>(d_A + static_cast<size_t>(m) * full_A + pr_offA)[c] = my_f4[idx];
    }
    for (int idx = tid; idx < totB8; idx += 256) {
        int m = idx / hB8, c = idx - m * hB8;
        reinterpret_cast<uint4*>(d_B + static_cast<size_t>(m) * full_B + pr_offB)[c] = my_u4[idx];
    }
}

__global__ void __launch_bounds__(256) nvlink_pair_allreduce_fp32_kernel(
    float* __restrict__ d_buf, int32_t n_elems,
    const float* __restrict__ my_nv_buf,
    float* __restrict__ peer_nv_buf,
    const uint32_t* __restrict__ my_flag,
    uint32_t* __restrict__ peer_flag,
    uint32_t* __restrict__ d_nv_epoch) {
    __shared__ uint32_t s_ep;
    const uint32_t ep = next_epoch(d_nv_epoch, &s_ep);
    const int tid = threadIdx.x;
    const int slot = ep & 1u;
    const float4* my4 = reinterpret_cast<const float4*>(my_nv_buf + static_cast<size_t>(slot) * 65536);
    float4* pr4 = reinterpret_cast<float4*>(peer_nv_buf + static_cast<size_t>(slot) * 65536);
    float4* buf4 = reinterpret_cast<float4*>(d_buf);
    const int n4 = n_elems >> 2;
    for (int i = tid; i < n4; i += 256) pr4[i] = buf4[i];
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(peer_flag, ep);
        wait_sys_epoch(my_flag, ep);
    }
    __syncthreads();
    for (int i = tid; i < n4; i += 256) {
        float4 a = buf4[i], b = my4[i];
        buf4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

// Fused NVLink Pair-Reduce + Hidden-Latency A_fp16 Group-128 Quant + Exact FP32 FFN Uncensor Alpha
//   + Zero-Writeback B_fp32 Group-128 Quant! (1 CTA, 256 threads = 8 warps, 100% Static CUDA Graph safe!)
__global__ void __launch_bounds__(256) nvlink_pair_ar_dual_quant_unc_kernel(
    const half*  __restrict__ A_fp16, int8_t* __restrict__ A_i8, float* __restrict__ A_sc, int32_t K1,
    const float* __restrict__ B_fp32, int8_t* __restrict__ B_i8, float* __restrict__ B_sc, int32_t K2,
    int32_t M,
    const float* __restrict__ q_ffn_2xK1,
    float*       __restrict__ alpha_M2_out,
    const float* __restrict__ my_nv_buf,
    float*       __restrict__ peer_nv_buf,
    const uint32_t* __restrict__ my_flag,
    uint32_t*    __restrict__ peer_flag,
    uint32_t*    __restrict__ d_nv_epoch) {
    __shared__ uint32_t s_ep;
    const uint32_t ep = next_epoch(d_nv_epoch, &s_ep);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = ep & 1u;

    const float4* my4  = reinterpret_cast<const float4*>(my_nv_buf   + static_cast<size_t>(slot) * 65536);
    float4*       pr4  = reinterpret_cast<float4*>(peer_nv_buf + static_cast<size_t>(slot) * 65536);
    const float4* srcB = reinterpret_cast<const float4*>(B_fp32);

    const int nB4 = (M * K2) >> 2;
    for (int i = tid; i < nB4; i += 256) pr4[i] = srcB[i];
    __syncthreads();
    if (tid == 0) st_release_sys_u32(peer_flag, ep);

    auto pack4_i8 = [](float x, float y, float z, float w, float inv) -> uint32_t {
        uint32_t b0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(x * inv))) & 0xFF);
        uint32_t b1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y * inv))) & 0xFF);
        uint32_t b2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(z * inv))) & 0xFF);
        uint32_t b3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(w * inv))) & 0xFF);
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    };

    // Hidden inside NVLink RTT: Group-128 quantize A_fp16[M, K1] + exact FP32 alpha[M, 2] = <q_ffn, A_fp16>!
    const int tot_gA = M * (K1 >> 7);
    for (int g = warp; g < tot_gA; g += 8) {
        const int base = g << 7;
        uint2 u = reinterpret_cast<const uint2*>(A_fp16 + base)[lane];
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        float mx = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        mx = ht_ar_warp_max_f32(mx);
        float sc  = fmaxf(mx, 1e-8f) / 127.0f;
        float inv = 1.0f / sc;
        reinterpret_cast<uint32_t*>(A_i8 + base)[lane] = pack4_i8(f0.x, f0.y, f1.x, f1.y, inv);
        if (lane == 0) A_sc[g] = sc;
    }
    if (q_ffn_2xK1 && alpha_M2_out) {
        const int K1_4 = K1 >> 2;
        const float4* q0 = reinterpret_cast<const float4*>(q_ffn_2xK1);
        const float4* q1 = reinterpret_cast<const float4*>(q_ffn_2xK1 + K1);
        for (int m = warp; m < M; m += 8) {
            const uint2* am = reinterpret_cast<const uint2*>(A_fp16 + static_cast<size_t>(m) * K1);
            float d0 = 0.0f, d1 = 0.0f;
            for (int i = lane; i < K1_4; i += 32) {
                uint2 u = am[i];
                float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
                float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
                float4 v0 = __ldg(&q0[i]);
                float4 v1 = __ldg(&q1[i]);
                d0 = fmaf(f0.x, v0.x, fmaf(f0.y, v0.y, fmaf(f1.x, v0.z, fmaf(f1.y, v0.w, d0))));
                d1 = fmaf(f0.x, v1.x, fmaf(f0.y, v1.y, fmaf(f1.x, v1.z, fmaf(f1.y, v1.w, d1))));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_down_sync(0xFFFFFFFFu, d0, off);
                d1 += __shfl_down_sync(0xFFFFFFFFu, d1, off);
            }
            if (lane == 0) {
                alpha_M2_out[m * 2 + 0] = d0;
                alpha_M2_out[m * 2 + 1] = d1;
            }
        }
    }

    if (tid == 0) wait_sys_epoch(my_flag, ep);
    __syncthreads();

    const int tot_gB = M * (K2 >> 7);
    for (int g = warp; g < tot_gB; g += 8) {
        const int base = g << 7;
        float4 a = srcB[(base >> 2) + lane];
        float4 b = my4[(base >> 2) + lane];
        float4 s = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        float mx = fmaxf(fmaxf(fabsf(s.x), fabsf(s.y)), fmaxf(fabsf(s.z), fabsf(s.w)));
        mx = ht_ar_warp_max_f32(mx);
        float sc  = fmaxf(mx, 1e-8f) / 127.0f;
        float inv = 1.0f / sc;
        reinterpret_cast<uint32_t*>(B_i8 + base)[lane] = pack4_i8(s.x, s.y, s.z, s.w, inv);
        if (lane == 0) B_sc[g] = sc;
    }
}

__global__ void tp4_distributed_argmax_scalar_kernel(
    int32_t rank,
    int32_t num_gpus,
    const float* __restrict__ d_my_val,
    const int32_t* __restrict__ d_my_idx,
    Tp4CommChannel* __restrict__ ch,
    uint32_t* __restrict__ d_epoch,
    int32_t* __restrict__ d_global_best_id) {
    if (threadIdx.x != 0) return;
    uint32_t epoch = (*d_epoch) + 1u;
    *d_epoch = epoch;
    ch->rank_max_val[rank] = *d_my_val;
    ch->rank_max_idx[rank] = *d_my_idx;
    st_release_sys_u32(&ch->argmax_stage1[rank], epoch);
    for (int r = 0; r < num_gpus; ++r) wait_sys_epoch(&ch->argmax_stage1[r], epoch);

    float gv = ch->rank_max_val[0];
    int32_t gi = ch->rank_max_idx[0];
    for (int r = 1; r < num_gpus; ++r) {
        if (ch->rank_max_val[r] > gv) { gv = ch->rank_max_val[r]; gi = ch->rank_max_idx[r]; }
    }
    *d_global_best_id = gi;
    st_release_sys_u32(&ch->argmax_stage2[rank], epoch);
    for (int r = 0; r < num_gpus; ++r) wait_sys_epoch(&ch->argmax_stage2[r], epoch);
}

// 2: Fused NVLink AllGather(q_a, kv_a) + q_a RMSNorm + Group-128 INT8 Quant (-47 kernels/step!)
__global__ void __launch_bounds__(256) nvlink_allgather_pair_qa_norm_quant_kernel(
    int32_t is_hi,
    float* __restrict__ d_qa, int32_t half_qa,
    float* __restrict__ d_kva, int32_t half_kva,
    const float* __restrict__ qa_norm_w,
    int8_t* __restrict__ out_qa_i8,
    float*  __restrict__ out_qa_sc,
    int32_t M, float rms_eps,
    const float*    __restrict__ my_nv_buf,
    float*          __restrict__ peer_nv_buf,
    const uint32_t* __restrict__ my_flag,
    uint32_t*       __restrict__ peer_flag,
    uint32_t*       __restrict__ d_nv_epoch) {
    __shared__ uint32_t s_ep;
    __shared__ float s_red[8];
    const uint32_t ep = next_epoch(d_nv_epoch, &s_ep);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = ep & 1u;
    const float* my_slot = my_nv_buf + static_cast<size_t>(slot) * 65536;
    float*       pr_slot = peer_nv_buf + static_cast<size_t>(slot) * 65536;

    const int full_A = half_qa * 2;  // 1024
    const int full_B = half_kva * 2; // 576
    const int my_offA = is_hi ? half_qa : 0;
    const int pr_offA = is_hi ? 0 : half_qa;
    const int my_offB = is_hi ? half_kva : 0;
    const int pr_offB = is_hi ? 0 : half_kva;
    const int totA4 = (M * half_qa) >> 2;
    const int totB4 = (M * half_kva) >> 2;
    const int hA4 = half_qa >> 2;
    const int hB4 = half_kva >> 2;

    float4* pr4 = reinterpret_cast<float4*>(pr_slot);
    for (int idx = tid; idx < totA4; idx += 256) {
        int m = idx / hA4, c = idx - m * hA4;
        pr4[idx] = reinterpret_cast<const float4*>(d_qa + static_cast<size_t>(m) * full_A + my_offA)[c];
    }
    for (int idx = tid; idx < totB4; idx += 256) {
        int m = idx / hB4, c = idx - m * hB4;
        pr4[totA4 + idx] = reinterpret_cast<const float4*>(d_kva + static_cast<size_t>(m) * full_B + my_offB)[c];
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(peer_flag, ep);
        wait_sys_epoch(my_flag, ep);
    }
    __syncthreads();
    const float4* my4 = reinterpret_cast<const float4*>(my_slot);
    for (int idx = tid; idx < totA4; idx += 256) {
        int m = idx / hA4, c = idx - m * hA4;
        reinterpret_cast<float4*>(d_qa + static_cast<size_t>(m) * full_A + pr_offA)[c] = my4[idx];
    }
    for (int idx = tid; idx < totB4; idx += 256) {
        int m = idx / hB4, c = idx - m * hB4;
        reinterpret_cast<float4*>(d_kva + static_cast<size_t>(m) * full_B + pr_offB)[c] = my4[totA4 + idx];
    }
    __syncthreads();

    // Fused q_a[M, 1024] RMSNorm + Group-128 INT8 Quant (8 warps = exact 8 groups of 128!)
    const float4* w4 = reinterpret_cast<const float4*>(qa_norm_w);
    const int idx4 = (warp << 5) + lane; // 0..255 -> 1024 floats total!
    const float4 w = __ldg(&w4[idx4]);
    for (int m = 0; m < M; ++m) {
        const float4 x = reinterpret_cast<const float4*>(d_qa + static_cast<size_t>(m) * full_A)[idx4];
        float sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, x.w * x.w)));
        sq = ht_ar_warp_sum_f32(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? s_red[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) t += __shfl_down_sync(0xFFFFFFFFu, t, off);
            if (lane == 0) s_red[0] = rsqrtf(t * (1.0f / 1024.0f) + rms_eps);
        }
        __syncthreads();
        const float inv = s_red[0];
        const float v0 = x.x * inv * w.x;
        const float v1 = x.y * inv * w.y;
        const float v2 = x.z * inv * w.z;
        const float v3 = x.w * inv * w.w;
        float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        mx = ht_ar_warp_max_f32(mx);
        const float sc  = fmaxf(mx, 1e-8f) * (1.0f / 127.0f);
        const float isc = 1.0f / sc;
        if (lane == 0) out_qa_sc[m * 8 + warp] = sc;
        uint32_t b0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v0 * isc))) & 0xFF);
        uint32_t b1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v1 * isc))) & 0xFF);
        uint32_t b2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v2 * isc))) & 0xFF);
        uint32_t b3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v3 * isc))) & 0xFF);
        reinterpret_cast<uint32_t*>(out_qa_i8 + static_cast<size_t>(m) * full_A)[idx4] =
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        __syncthreads();
    }
}

// 3: Fused NVLink AllGather(router, latent) + Sigmoid Top-16 Router (-41 kernels/step!)
__global__ void __launch_bounds__(256) nvlink_allgather_router_topk_kernel(
    int32_t is_hi,
    float* __restrict__ d_router, int32_t half_rtr,
    half*  __restrict__ d_latent, int32_t half_lat,
    const float* __restrict__ router_bias,
    int32_t* __restrict__ out_ids,
    float*   __restrict__ out_weights,
    int32_t M, int32_t num_experts, int32_t topk, float scaling_factor,
    const float*    __restrict__ my_nv_buf,
    float*          __restrict__ peer_nv_buf,
    const uint32_t* __restrict__ my_flag,
    uint32_t*       __restrict__ peer_flag,
    uint32_t*       __restrict__ d_nv_epoch) {
    __shared__ uint32_t s_ep;
    __shared__ float    s_warp_val[8];
    __shared__ int32_t  s_warp_idx[8];
    __shared__ float    s_top_prob[16];
    __shared__ int32_t  s_top_id[16];
    const uint32_t ep = next_epoch(d_nv_epoch, &s_ep);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = ep & 1u;
    const float* my_slot = my_nv_buf + static_cast<size_t>(slot) * 65536;
    float*       pr_slot = peer_nv_buf + static_cast<size_t>(slot) * 65536;

    const int full_A = half_rtr * 2; // 512
    const int full_B = half_lat * 2; // 1536
    const int my_offA = is_hi ? half_rtr : 0;
    const int pr_offA = is_hi ? 0 : half_rtr;
    const int my_offB = is_hi ? half_lat : 0;
    const int pr_offB = is_hi ? 0 : half_lat;
    const int totA4 = (M * half_rtr) >> 2;
    const int totB8 = (M * half_lat) >> 3;
    const int hA4 = half_rtr >> 2;
    const int hB8 = half_lat >> 3;

    float4* pr_f4 = reinterpret_cast<float4*>(pr_slot);
    uint4*  pr_u4 = reinterpret_cast<uint4*>(pr_f4 + totA4);
    for (int idx = tid; idx < totA4; idx += 256) {
        int m = idx / hA4, c = idx - m * hA4;
        pr_f4[idx] = reinterpret_cast<const float4*>(d_router + static_cast<size_t>(m) * full_A + my_offA)[c];
    }
    for (int idx = tid; idx < totB8; idx += 256) {
        int m = idx / hB8, c = idx - m * hB8;
        pr_u4[idx] = reinterpret_cast<const uint4*>(d_latent + static_cast<size_t>(m) * full_B + my_offB)[c];
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u32(peer_flag, ep);
        wait_sys_epoch(my_flag, ep);
    }
    __syncthreads();
    const float4* my_f4 = reinterpret_cast<const float4*>(my_slot);
    const uint4*  my_u4 = reinterpret_cast<const uint4*>(my_f4 + totA4);
    for (int idx = tid; idx < totA4; idx += 256) {
        int m = idx / hA4, c = idx - m * hA4;
        reinterpret_cast<float4*>(d_router + static_cast<size_t>(m) * full_A + pr_offA)[c] = my_f4[idx];
    }
    for (int idx = tid; idx < totB8; idx += 256) {
        int m = idx / hB8, c = idx - m * hB8;
        reinterpret_cast<uint4*>(d_latent + static_cast<size_t>(m) * full_B + pr_offB)[c] = my_u4[idx];
    }
    __syncthreads();

    // Fused exact Sigmoid Top-16 Router over all 512 experts (2 experts/thread!)
    const int e0 = tid;
    const int e1 = tid + 256;
    const float b0 = (router_bias && e0 < num_experts) ? __ldg(&router_bias[e0]) : 0.0f;
    const float b1 = (router_bias && e1 < num_experts) ? __ldg(&router_bias[e1]) : 0.0f;
    for (int m = 0; m < M; ++m) {
        const float* rm = d_router + static_cast<size_t>(m) * full_A;
        float p0 = (e0 < num_experts) ? (1.0f / (1.0f + __expf(-rm[e0]))) : 0.0f;
        float p1 = (e1 < num_experts) ? (1.0f / (1.0f + __expf(-rm[e1]))) : 0.0f;
        float s0 = (e0 < num_experts) ? (p0 + b0) : -1e30f;
        float s1 = (e1 < num_experts) ? (p1 + b1) : -1e30f;

        for (int k = 0; k < topk; ++k) {
            float   bv = (s1 > s0) ? s1 : s0;
            int32_t bi = (s1 > s0) ? e1 : e0;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float   ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_warp_val[warp] = bv; s_warp_idx[warp] = bi; }
            __syncthreads();
            if (warp == 0) {
                float   gv = (lane < 8) ? s_warp_val[lane] : -1e30f;
                int32_t gi = (lane < 8) ? s_warp_idx[lane] : 999999;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    float   ov = __shfl_down_sync(0xFFFFFFFFu, gv, off);
                    int32_t oi = __shfl_down_sync(0xFFFFFFFFu, gi, off);
                    if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
                }
                if (lane == 0) s_top_id[k] = gi;
            }
            __syncthreads();
            const int32_t win = s_top_id[k];
            if (e0 == win) { s_top_prob[k] = p0; s0 = -1e30f; }
            else if (e1 == win) { s_top_prob[k] = p1; s1 = -1e30f; }
        }
        __syncthreads();
        if (tid < topk) {
            float sum_w = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) if (k < topk) sum_w += s_top_prob[k];
            const float inv = (sum_w > 1e-12f) ? (scaling_factor / sum_w) : 0.0f;
            out_ids[m * topk + tid]     = s_top_id[tid];
            out_weights[m * topk + tid] = s_top_prob[tid] * inv;
        }
        __syncthreads();
    }
}

void Tp4Communicator::nvlink_allgather_pair_fp32(
    int32_t rank, float* d_A, int32_t half_A, float* d_B, int32_t half_B,
    int32_t M, cudaStream_t stream) {
    if (pcie_only_) return;
    int peer = rank ^ 1;
    nvlink_allgather_pair_fp32_kernel<<<1, 256, 0, stream>>>(
        rank & 1, d_A, half_A, d_B, half_B, M,
        d_nvlink_buf_[rank], d_nvlink_buf_[peer],
        d_nvlink_flag_[rank], d_nvlink_flag_[peer], d_nvlink_epoch_[rank]);
}

void Tp4Communicator::nvlink_allgather_pair_fp32_qa_norm_quant(
    int32_t rank, float* d_qa, int32_t half_qa, float* d_kva, int32_t half_kva,
    const float* qa_norm_w, int8_t* out_qa_i8, float* out_qa_sc,
    int32_t M, float rms_eps, cudaStream_t stream) {
    if (pcie_only_) {
        local_qa_norm_quant_kernel<<<M, 256, 0, stream>>>(d_qa, qa_norm_w, out_qa_i8, out_qa_sc, M, rms_eps);
        return;
    }
    int peer = rank ^ 1;
    nvlink_allgather_pair_qa_norm_quant_kernel<<<1, 256, 0, stream>>>(
        rank & 1, d_qa, half_qa, d_kva, half_kva, qa_norm_w, out_qa_i8, out_qa_sc, M, rms_eps,
        d_nvlink_buf_[rank], d_nvlink_buf_[peer],
        d_nvlink_flag_[rank], d_nvlink_flag_[peer], d_nvlink_epoch_[rank]);
}

void Tp4Communicator::nvlink_allgather_fp32_fp16(
    int32_t rank, float* d_A_fp32, int32_t half_A, void* d_B_fp16, int32_t half_B,
    int32_t M, cudaStream_t stream) {
    if (pcie_only_) return;
    int peer = rank ^ 1;
    nvlink_allgather_fp32_fp16_kernel<<<1, 256, 0, stream>>>(
        rank & 1, d_A_fp32, half_A, static_cast<half*>(d_B_fp16), half_B, M,
        d_nvlink_buf_[rank], d_nvlink_buf_[peer],
        d_nvlink_flag_[rank], d_nvlink_flag_[peer], d_nvlink_epoch_[rank]);
}

void Tp4Communicator::nvlink_allgather_fp32_fp16_router_topk(
    int32_t rank, float* d_router, int32_t half_rtr, void* d_latent_fp16, int32_t half_lat,
    const float* router_bias, int32_t* out_topk_ids, float* out_topk_weights,
    int32_t M, int32_t num_experts, int32_t topk, float scaling_factor, cudaStream_t stream) {
    if (pcie_only_) {
        local_router_topk_kernel<<<M, 256, 0, stream>>>(
            d_router, router_bias, out_topk_ids, out_topk_weights, M, num_experts, topk, scaling_factor);
        return;
    }
    int peer = rank ^ 1;
    nvlink_allgather_router_topk_kernel<<<1, 256, 0, stream>>>(
        rank & 1, d_router, half_rtr, static_cast<half*>(d_latent_fp16), half_lat,
        router_bias, out_topk_ids, out_topk_weights, M, num_experts, topk, scaling_factor,
        d_nvlink_buf_[rank], d_nvlink_buf_[peer],
        d_nvlink_flag_[rank], d_nvlink_flag_[peer], d_nvlink_epoch_[rank]);
}

// 1-Barrier Pure-VRAM NVLink Pair FP16 AllReduce + optional Post-RMSNorm + Residual Add (~1.8 us!)
//   Eliminates all 10 cross-socket PCIe AllReduces in NVLink-only TP=2 DFly2.1 (solo M<=7 & batch B<=16)!

void Tp4Communicator::nvlink_pair_allreduce_fp32(
    int32_t rank, float* d_buf, int32_t n_elems, cudaStream_t stream) {
    if (pcie_only_) return;
    int peer = rank ^ 1;
    nvlink_pair_allreduce_fp32_kernel<<<1, 256, 0, stream>>>(
        d_buf, n_elems,
        d_nvlink_buf_[rank], d_nvlink_buf_[peer],
        d_nvlink_flag_[rank], d_nvlink_flag_[peer], d_nvlink_epoch_[rank]);
}


void Tp4Communicator::nvlink_pair_allreduce_dual_quant_unc_alpha(
    int32_t rank,
    const void*  A_fp16, int8_t* A_i8, float* A_sc, int32_t K1,
    const float* B_fp32, int8_t* B_i8, float* B_sc, int32_t K2,
    int32_t M,
    const float* q_ffn_2xK1_opt, float* alpha_M2_out_opt,
    cudaStream_t stream) {
    if (pcie_only_) {
        local_dual_quant_unc_kernel<<<M, 256, 0, stream>>>(
            static_cast<const half*>(A_fp16), A_i8, A_sc, K1,
            B_fp32, B_i8, B_sc, K2, M, q_ffn_2xK1_opt, alpha_M2_out_opt);
        return;
    }
    int peer = rank ^ 1;
    nvlink_pair_ar_dual_quant_unc_kernel<<<1, 256, 0, stream>>>(
        static_cast<const half*>(A_fp16), A_i8, A_sc, K1,
        B_fp32, B_i8, B_sc, K2, M,
        q_ffn_2xK1_opt, alpha_M2_out_opt,
        d_nvlink_buf_[rank], d_nvlink_buf_[peer],
        d_nvlink_flag_[rank], d_nvlink_flag_[peer], d_nvlink_epoch_[rank]);
}

// Pure-VRAM 1-Barrier PUSH FP16 NVLink AllGather (2x less NVLink bytes, 0 PCIe flag polls!)
__global__ void pf_nvlink_push_pair_fp16_kernel(
    const float* __restrict__ srcA, int32_t halfA, int32_t colA,
    const float* __restrict__ srcB, int32_t halfB, int32_t colB,
    half* __restrict__ peer_slot_h, int32_t M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int fullA = halfA * 2, fullB = halfB * 2;
    const int hA8 = halfA >> 3, hB8 = halfB >> 3;
    const int totA8 = M * hA8, totB8 = M * hB8;
    uint4* dst8 = reinterpret_cast<uint4*>(peer_slot_h);
    for (int i = idx; i < totA8; i += stride) {
        int m = i / hA8, c = i - m * hA8;
        const float4* s4 = reinterpret_cast<const float4*>(srcA + static_cast<size_t>(m) * fullA + colA);
        float4 a = s4[c * 2], b = s4[c * 2 + 1];
        uint4 p; auto* h2 = reinterpret_cast<half2*>(&p);
        h2[0] = __floats2half2_rn(a.x, a.y); h2[1] = __floats2half2_rn(a.z, a.w);
        h2[2] = __floats2half2_rn(b.x, b.y); h2[3] = __floats2half2_rn(b.z, b.w);
        dst8[i] = p;
    }
    if (srcB && halfB > 0) {
        uint4* dstB8 = dst8 + totA8;
        for (int i = idx; i < totB8; i += stride) {
            int m = i / hB8, c = i - m * hB8;
            const float4* s4 = reinterpret_cast<const float4*>(srcB + static_cast<size_t>(m) * fullB + colB);
            float4 a = s4[c * 2], b = s4[c * 2 + 1];
            uint4 p; auto* h2 = reinterpret_cast<half2*>(&p);
            h2[0] = __floats2half2_rn(a.x, a.y); h2[1] = __floats2half2_rn(a.z, a.w);
            h2[2] = __floats2half2_rn(b.x, b.y); h2[3] = __floats2half2_rn(b.z, b.w);
            dstB8[i] = p;
        }
    }
}

__global__ void pf_nvlink_unpack_pair_fp16_kernel(
    const half* __restrict__ my_slot_h,
    float* __restrict__ dstA, int32_t halfA, int32_t colA,
    float* __restrict__ dstB, int32_t halfB, int32_t colB,
    int32_t M) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int fullA = halfA * 2, fullB = halfB * 2;
    const int hA8 = halfA >> 3, hB8 = halfB >> 3;
    const int totA8 = M * hA8, totB8 = M * hB8;
    const uint4* src8 = reinterpret_cast<const uint4*>(my_slot_h);
    for (int i = idx; i < totA8; i += stride) {
        int m = i / hA8, c = i - m * hA8;
        uint4 p = src8[i];
        const auto* h2 = reinterpret_cast<const half2*>(&p);
        float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
        float4* d4 = reinterpret_cast<float4*>(dstA + static_cast<size_t>(m) * fullA + colA);
        d4[c * 2]     = make_float4(f0.x, f0.y, f1.x, f1.y);
        d4[c * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
    if (dstB && halfB > 0) {
        const uint4* srcB8 = src8 + totA8;
        for (int i = idx; i < totB8; i += stride) {
            int m = i / hB8, c = i - m * hB8;
            uint4 p = srcB8[i];
            const auto* h2 = reinterpret_cast<const half2*>(&p);
            float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
            float2 f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
            float4* d4 = reinterpret_cast<float4*>(dstB + static_cast<size_t>(m) * fullB + colB);
            d4[c * 2]     = make_float4(f0.x, f0.y, f1.x, f1.y);
            d4[c * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
    }
}


void Tp4Communicator::nvlink_batched_allgather_pair_fp16(
    int32_t rank, float* d_A_full, int32_t half_A, float* d_B_full, int32_t half_B,
    int32_t M, cudaStream_t stream) {
    if (pcie_only_) return;
    const uint32_t ep = ++ag_epoch_[rank];
    const int peer = rank ^ 1;
    const bool is_hi = (rank & 1) != 0;
    const int32_t myA = is_hi ? half_A : 0, prA = is_hi ? 0 : half_A;
    const int32_t myB = is_hi ? half_B : 0, prB = is_hi ? 0 : half_B;
    const size_t slot_off = static_cast<size_t>(ep & 1u) * static_cast<size_t>(prefill_max_elems_ >> 1);
    auto* my_h   = static_cast<half*>(d_pf_ag_half_[rank]) + slot_off;
    auto* peer_h = static_cast<half*>(d_pf_ag_half_[peer]) + slot_off;
    constexpr int kBlocks = 32;
    pf_nvlink_push_pair_fp16_kernel<<<kBlocks, 256, 0, stream>>>(d_A_full, half_A, myA, d_B_full, half_B, myB, peer_h, M);
    pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][4], &d_pf_nv_flags_[peer][4], ep);
    pf_nvlink_unpack_pair_fp16_kernel<<<kBlocks, 256, 0, stream>>>(my_h, d_A_full, half_A, prA, d_B_full, half_B, prB, M);
}

__global__ void pf_nvlink_add_fp16_inplace_kernel(half* __restrict__ dst, const half* __restrict__ my_slot_h, int32_t n_elems) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n8 = n_elems >> 3;
    uint4* d8 = reinterpret_cast<uint4*>(dst);
    const uint4* s8 = reinterpret_cast<const uint4*>(my_slot_h);
    for (int i = idx; i < n8; i += gridDim.x * blockDim.x) {
        uint4 a = d8[i], b = s8[i];
        auto* ha = reinterpret_cast<half2*>(&a);
        const auto* hb = reinterpret_cast<const half2*>(&b);
        ha[0] = __hadd2(ha[0], hb[0]);
        ha[1] = __hadd2(ha[1], hb[1]);
        ha[2] = __hadd2(ha[2], hb[2]);
        ha[3] = __hadd2(ha[3], hb[3]);
        d8[i] = a;
    }
}


__global__ void pf_nvlink_push_raw_fp16_kernel(const half* __restrict__ src, half* __restrict__ peer_slot_h, int32_t n_elems) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n8 = n_elems >> 3;
    const uint4* s8 = reinterpret_cast<const uint4*>(src);
    uint4* d8 = reinterpret_cast<uint4*>(peer_slot_h);
    for (int i = idx; i < n8; i += gridDim.x * blockDim.x) d8[i] = s8[i];
}

void Tp4Communicator::nvlink_batched_pair_reduce_fp16(
    int32_t rank, void* d_buf_fp16, int32_t n_elems, cudaStream_t stream) {
    if (pcie_only_) return;
    const uint32_t ep = ++ag_epoch_[rank];
    const int peer = rank ^ 1;
    const size_t slot_off = static_cast<size_t>(ep & 1u) * static_cast<size_t>(prefill_max_elems_ >> 1);
    auto* my_h   = static_cast<half*>(d_pf_ag_half_[rank]) + slot_off;
    auto* peer_h = static_cast<half*>(d_pf_ag_half_[peer]) + slot_off;
    // Pure-kernel posted 16B uint4 NVLink push + 1-barrier + vectorized half2 add (0 DMA switch!)
    pf_nvlink_push_raw_fp16_kernel<<<32, 256, 0, stream>>>(static_cast<const half*>(d_buf_fp16), peer_h, n_elems);
    pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][4], &d_pf_nv_flags_[peer][4], ep);
    pf_nvlink_add_fp16_inplace_kernel<<<32, 256, 0, stream>>>(static_cast<half*>(d_buf_fp16), my_h, n_elems);
}

// NV2-Aware SP2 Pure-NVLink INT8+Scale (+ optional DSA FP16 normed) AllGather (16B uint4 posted push!)
__global__ void __launch_bounds__(256) pf_nvlink_push_i8_sc_kernel(
    const int8_t* __restrict__ src_i8,
    const float*  __restrict__ src_sc,
    const half*   __restrict__ src_norm_opt,
    uint8_t*      __restrict__ peer_slot,
    int32_t half_m, int32_t D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int i8_bytes = half_m * D;
    const int i8_u4 = i8_bytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(src_i8);
    uint4* d4 = reinterpret_cast<uint4*>(peer_slot);
    for (int i = idx; i < i8_u4; i += stride) d4[i] = s4[i];

    const size_t sc_off = (static_cast<size_t>(i8_bytes) + 15u) & ~size_t(15u);
    float* d_sc = reinterpret_cast<float*>(peer_slot + sc_off);
    for (int i = idx; i < half_m; i += stride) d_sc[i] = src_sc[i];

    if (src_norm_opt) {
        const size_t n_off = (sc_off + static_cast<size_t>(half_m) * sizeof(float) + 15u) & ~size_t(15u);
        const int n_u4 = (half_m * D * 2) >> 4;
        const uint4* sn4 = reinterpret_cast<const uint4*>(src_norm_opt);
        uint4* dn4 = reinterpret_cast<uint4*>(peer_slot + n_off);
        for (int i = idx; i < n_u4; i += stride) dn4[i] = sn4[i];
    }
}

__global__ void __launch_bounds__(256) pf_nvlink_unpack_i8_sc_kernel(
    const uint8_t* __restrict__ my_slot,
    int8_t*        __restrict__ dst_i8,
    float*         __restrict__ dst_sc,
    half*          __restrict__ dst_norm_opt,
    int32_t half_m, int32_t D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int i8_bytes = half_m * D;
    const int i8_u4 = i8_bytes >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(my_slot);
    uint4* d4 = reinterpret_cast<uint4*>(dst_i8);
    for (int i = idx; i < i8_u4; i += stride) d4[i] = s4[i];

    const size_t sc_off = (static_cast<size_t>(i8_bytes) + 15u) & ~size_t(15u);
    const float* s_sc = reinterpret_cast<const float*>(my_slot + sc_off);
    for (int i = idx; i < half_m; i += stride) dst_sc[i] = s_sc[i];

    if (dst_norm_opt) {
        const size_t n_off = (sc_off + static_cast<size_t>(half_m) * sizeof(float) + 15u) & ~size_t(15u);
        const int n_u4 = (half_m * D * 2) >> 4;
        const uint4* sn4 = reinterpret_cast<const uint4*>(my_slot + n_off);
        uint4* dn4 = reinterpret_cast<uint4*>(dst_norm_opt);
        for (int i = idx; i < n_u4; i += stride) dn4[i] = sn4[i];
    }
}

void Tp4Communicator::nvlink_batched_allgather_i8_scales(
    int32_t rank, int8_t* d_x_i8, float* d_x_scales, void* d_normed_fp16_opt,
    int32_t M_seg, int32_t D, cudaStream_t stream) {
    const uint32_t ep = ++ag_epoch_[rank];
    const int peer = rank ^ 1;
    const bool is_hi = (rank & 1) != 0;
    const int32_t half_m = M_seg >> 1;
    const int32_t my_m0 = is_hi ? half_m : 0;
    const int32_t pr_m0 = is_hi ? 0 : half_m;
    const size_t slot_off_bytes = static_cast<size_t>(ep & 1u) * static_cast<size_t>(prefill_max_elems_);
    auto* my_slot   = reinterpret_cast<uint8_t*>(d_pf_ag_half_[rank]) + slot_off_bytes;
    auto* peer_slot = reinterpret_cast<uint8_t*>(d_pf_ag_half_[peer]) + slot_off_bytes;
    auto* norm_h = static_cast<half*>(d_normed_fp16_opt);
    pf_nvlink_push_i8_sc_kernel<<<32, 256, 0, stream>>>(
        d_x_i8 + static_cast<size_t>(my_m0) * D, d_x_scales + my_m0,
        norm_h ? (norm_h + static_cast<size_t>(my_m0) * D) : nullptr,
        peer_slot, half_m, D);
    pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][4], &d_pf_nv_flags_[peer][4], ep);
    pf_nvlink_unpack_i8_sc_kernel<<<32, 256, 0, stream>>>(
        my_slot, d_x_i8 + static_cast<size_t>(pr_m0) * D, d_x_scales + pr_m0,
        norm_h ? (norm_h + static_cast<size_t>(pr_m0) * D) : nullptr,
        half_m, D);
}

__global__ void __launch_bounds__(256) pf_nvlink_copy_f32_kernel(
    const float* __restrict__ src, float* __restrict__ dst, int32_t n_elems) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = n_elems >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int i = idx; i < n4; i += gridDim.x * blockDim.x) d4[i] = s4[i];
}

void Tp4Communicator::nvlink_copy_odd_to_even_fp32(
    int32_t rank, float* d_buf_fp32, int32_t n_elems, cudaStream_t stream) {
    const uint32_t ep = ++ag_epoch_[rank];
    const int peer = rank ^ 1;
    const bool is_odd = (rank & 1) != 0;
    const size_t slot_off_bytes = static_cast<size_t>(ep & 1u) * static_cast<size_t>(prefill_max_elems_);
    auto* my_slot   = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_pf_ag_half_[rank]) + slot_off_bytes);
    auto* peer_slot = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_pf_ag_half_[peer]) + slot_off_bytes);
    if (is_odd) {
        pf_nvlink_copy_f32_kernel<<<8, 256, 0, stream>>>(d_buf_fp32, peer_slot, n_elems);
    }
    pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][4], &d_pf_nv_flags_[peer][4], ep);
    if (!is_odd) {
        pf_nvlink_copy_f32_kernel<<<8, 256, 0, stream>>>(my_slot, d_buf_fp32, n_elems);
    }
}

void Tp4Communicator::nvlink_sync_sp2_streams_fp32(
    int32_t rank, float* d_my_streams, const float* d_peer_streams,
    int32_t M0, int32_t M1, int32_t stride_floats, cudaStream_t stream) {
    const int peer = rank ^ 1;
    const int32_t peer_half = (rank ^ 1) & 1;
    const int32_t M0_h = M0 >> 1;
    const int32_t M1_h = M1 >> 1;
    const int32_t pr_m0 = peer_half * M0_h;
    const int32_t pr_m1 = M0 + peer_half * M1_h;

    const uint32_t ep1 = ++ag_epoch_[rank];
    pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][4], &d_pf_nv_flags_[peer][4], ep1);

    const size_t off0 = static_cast<size_t>(pr_m0) * stride_floats;
    const size_t off1 = static_cast<size_t>(pr_m1) * stride_floats;
    if (M0_h > 0) {
        pf_nvlink_copy_f32_kernel<<<32, 256, 0, stream>>>(
            d_peer_streams + off0, d_my_streams + off0, M0_h * stride_floats);
    }
    if (M1_h > 0) {
        pf_nvlink_copy_f32_kernel<<<32, 256, 0, stream>>>(
            d_peer_streams + off1, d_my_streams + off1, M1_h * stride_floats);
    }

    const uint32_t ep2 = ++ag_epoch_[rank];
    pf_nv_signal_wait_kernel<<<1, 1, 0, stream>>>(&d_pf_nv_flags_[rank][4], &d_pf_nv_flags_[peer][4], ep2);
}


void Tp4Communicator::distributed_argmax_scalar(int32_t rank, const float* d_my_val, const int32_t* d_my_idx,
                                                int32_t* d_global_best_id, cudaStream_t stream) {
    tp4_distributed_argmax_scalar_kernel<<<1, 1, 0, stream>>>(
        rank, num_gpus_, d_my_val, d_my_idx, ch_, d_epoch_[rank], d_global_best_id);
}

} // namespace huateng
