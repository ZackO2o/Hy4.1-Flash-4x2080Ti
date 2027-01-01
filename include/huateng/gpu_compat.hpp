#pragma once

#if defined(__HIP_PLATFORM_AMD__) || defined(HUATENG_USE_HIP)
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

// -----------------------------------------------------------------------------
// Unified CUDA -> HIP Runtime API Mapping (Zero Overhead, 100% Source Compatible)
// -----------------------------------------------------------------------------
using cudaError_t             = hipError_t;
using cudaStream_t            = hipStream_t;
using cudaEvent_t             = hipEvent_t;
using cudaGraph_t             = hipGraph_t;
using cudaGraphExec_t         = hipGraphExec_t;
using cudaIpcMemHandle_t      = hipIpcMemHandle_t;
using cudaDeviceProp          = hipDeviceProp_t;
using cudaPointerAttributes   = hipPointerAttribute_t;
using cudaMemcpyKind          = hipMemcpyKind;
using cudaLimit               = hipLimit_t;
using cudaFuncAttribute       = hipFuncAttribute;
using cudaStreamCaptureMode   = hipStreamCaptureMode;
using cudaMemoryAdvise        = hipMemoryAdvise;

#define cudaSuccess                                 hipSuccess
#define cudaErrorPeerAccessAlreadyEnabled           hipErrorPeerAccessAlreadyEnabled
#define cudaMemcpyHostToDevice                      hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost                      hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice                    hipMemcpyDeviceToDevice
#define cudaMemcpyDefault                           hipMemcpyDefault
#define cudaHostAllocDefault                        hipHostMallocDefault
#define cudaHostAllocMapped                         hipHostMallocMapped
#define cudaHostAllocPortable                       hipHostMallocPortable
#define cudaHostAllocWriteCombined                  hipHostMallocWriteCombined
#define cudaStreamDefault                           hipStreamDefault
#define cudaStreamNonBlocking                       hipStreamNonBlocking
#define cudaEventDefault                            hipEventDefault
#define cudaEventDisableTiming                      hipEventDisableTiming
#define cudaStreamCaptureModeGlobal                 hipStreamCaptureModeGlobal
#define cudaStreamCaptureModeThreadLocal            hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeRelaxed                hipStreamCaptureModeRelaxed
#define cudaIpcMemLazyEnablePeerAccess              hipIpcMemLazyEnablePeerAccess
#define cudaMemoryTypeDevice                        hipMemoryTypeDevice
#define cudaMemoryTypeHost                          hipMemoryTypeHost
#define cudaMemoryTypeManaged                       hipMemoryTypeManaged
#define cudaLimitMallocHeapSize                     hipLimitMallocHeapSize
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaMemAdviseSetReadMostly                  hipMemAdviseSetReadMostly
#define cudaMemAdviseSetPreferredLocation           hipMemAdviseSetPreferredLocation
#define cudaMemAdviseSetAccessedBy                  hipMemAdviseSetAccessedBy
#define cudaCpuDeviceId                             hipCpuDeviceId
#define cudaHostRegisterDefault                     hipHostRegisterDefault
#define cudaHostRegisterMapped                      hipHostRegisterMapped
#define cudaHostRegisterPortable                    hipHostRegisterPortable
#define cudaDeviceScheduleSpin                      hipDeviceScheduleSpin

#define cudaSetDevice                hipSetDevice
#define cudaSetDeviceFlags           hipSetDeviceFlags
#define cudaGetDevice                hipGetDevice
#define cudaGetDeviceCount           hipGetDeviceCount
#define cudaGetDeviceProperties      hipGetDeviceProperties
#define cudaDeviceGetPCIBusId        hipDeviceGetPCIBusId
#define cudaDeviceSynchronize        hipDeviceSynchronize
#define cudaDeviceReset              hipDeviceReset
#define cudaMalloc                   hipMalloc
#define cudaFree                     hipFree
#define cudaHostAlloc                hipHostMalloc
#define cudaMallocHost               hipHostMalloc
#define cudaFreeHost                 hipHostFree
#define cudaHostRegister             hipHostRegister
#define cudaHostUnregister           hipHostUnregister
#define cudaMallocManaged            hipMallocManaged
#define cudaMemcpy                   hipMemcpy
#define cudaMemcpyAsync              hipMemcpyAsync
#define cudaMemcpyPeerAsync          hipMemcpyPeerAsync
#define cudaMemset                   hipMemset
#define cudaMemsetAsync              hipMemsetAsync
#define cudaMemGetInfo               hipMemGetInfo
#define cudaGetLastError             hipGetLastError
#define cudaPeekAtLastError          hipPeekAtLastError
#define cudaGetErrorString           hipGetErrorString
#define cudaStreamCreate             hipStreamCreate
#define cudaStreamCreateWithFlags    hipStreamCreateWithFlags
#define cudaStreamDestroy            hipStreamDestroy
#define cudaStreamSynchronize        hipStreamSynchronize
#define cudaStreamWaitEvent          hipStreamWaitEvent
#define cudaEventCreate              hipEventCreate
#define cudaEventCreateWithFlags     hipEventCreateWithFlags
#define cudaEventDestroy             hipEventDestroy
#define cudaEventRecord              hipEventRecord
#define cudaEventSynchronize         hipEventSynchronize
#define cudaEventElapsedTime         hipEventElapsedTime
#define cudaEventQuery               hipEventQuery
#define cudaStreamBeginCapture       hipStreamBeginCapture
#define cudaStreamEndCapture         hipStreamEndCapture
#define cudaGraphLaunch              hipGraphLaunch
#define cudaGraphDestroy             hipGraphDestroy
#define cudaGraphExecDestroy         hipGraphExecDestroy
#define cudaDeviceCanAccessPeer      hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess   hipDeviceEnablePeerAccess
#define cudaIpcGetMemHandle          hipIpcGetMemHandle
#define cudaIpcOpenMemHandle         hipIpcOpenMemHandle
#define cudaIpcCloseMemHandle        hipIpcCloseMemHandle
#define cudaPointerGetAttributes     hipPointerGetAttributes
#define cudaMemAdvise                hipMemAdvise
#define cudaMemPrefetchAsync         hipMemPrefetchAsync
#define cudaDeviceSetLimit           hipDeviceSetLimit

// Template wrapper matching CUDA's typed cudaHostGetDevicePointer(T**, void*, unsigned int)
template <typename T>
inline hipError_t cudaHostGetDevicePointer(T** pDevice, void* pHost, unsigned int flags) {
    void* tmp = nullptr;
    hipError_t err = hipHostGetDevicePointer(&tmp, pHost, flags);
    if (err == hipSuccess) *pDevice = reinterpret_cast<T*>(tmp);
    return err;
}

// Template wrapper matching CUDA's typed cudaFuncSetAttribute(const T*, ...)
template <typename T>
inline hipError_t cudaFuncSetAttribute(T func, hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}

// Support both 5-arg CUDA 11 and 2-arg CUDA 12 cudaGraphInstantiate signatures
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* pGraphExec, hipGraph_t graph,
                                       hipGraphNode_t* pErrorNode = nullptr,
                                       char* pLogBuffer = nullptr, size_t bufferSize = 0) {
    return hipGraphInstantiate(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize);
}

// -----------------------------------------------------------------------------
// Device-Side RDNA 3 (gfx1100, Wave32) Intrinsics & Bit-Exact SM75 Tile Drop-Ins
// -----------------------------------------------------------------------------
#if defined(__HIPCC__)

template <typename T>
__device__ __forceinline__ T __shfl_sync(unsigned /*mask*/, T val, int srcLane, int width = 32) {
    return __shfl(val, srcLane, width);
}

template <typename T>
__device__ __forceinline__ T __shfl_down_sync(unsigned /*mask*/, T val, unsigned int delta, int width = 32) {
    return __shfl_down(val, delta, width);
}

template <typename T>
__device__ __forceinline__ T __shfl_up_sync(unsigned /*mask*/, T val, unsigned int delta, int width = 32) {
    return __shfl_up(val, delta, width);
}

template <typename T>
__device__ __forceinline__ T __shfl_xor_sync(unsigned /*mask*/, T val, int laneMask, int width = 32) {
    return __shfl_xor(val, laneMask, width);
}

__device__ __forceinline__ uint32_t __ballot_sync(unsigned /*mask*/, int pred) {
    return static_cast<uint32_t>(__ballot(pred));
}

__device__ __forceinline__ int __any_sync(unsigned /*mask*/, int pred) {
    return __any(pred);
}

__device__ __forceinline__ int __all_sync(unsigned /*mask*/, int pred) {
    return __all(pred);
}

__device__ __forceinline__ void __syncwarp(unsigned /*mask*/ = 0xFFFFFFFFu) {
    __builtin_amdgcn_wave_barrier();
}

template <typename T>
__device__ __forceinline__ T __ldcs(const T* ptr) {
    return *ptr;
}

template <>
__device__ __forceinline__ uint32_t __ldcs<uint32_t>(const uint32_t* ptr) {
    return __builtin_nontemporal_load(ptr);
}

template <>
__device__ __forceinline__ int32_t __ldcs<int32_t>(const int32_t* ptr) {
    return __builtin_nontemporal_load(ptr);
}

template <>
__device__ __forceinline__ uint4 __ldcs<uint4>(const uint4* ptr) {
    using v4u32 = uint32_t __attribute__((ext_vector_type(4)));
    v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

template <>
__device__ __forceinline__ int4 __ldcs<int4>(const int4* ptr) {
    using v4i32 = int32_t __attribute__((ext_vector_type(4)));
    v4i32 v = __builtin_nontemporal_load(reinterpret_cast<const v4i32*>(ptr));
    return make_int4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ int32_t __dp4a(int32_t a, int32_t b, int32_t c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return __builtin_amdgcn_sdot4(a, b, c, false);
#endif
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define HUATENG_RDNA3_WMMA 1
using ht_i32x4  = int32_t __attribute__((ext_vector_type(4)));
using ht_i32x8  = int32_t __attribute__((ext_vector_type(8)));
using ht_f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using ht_f32x8  = float __attribute__((ext_vector_type(8)));
#endif

__device__ __forceinline__ void __nanosleep(unsigned int /*ns*/) {
    __builtin_amdgcn_s_sleep(1);
}

// Broadcast a 64-bit pointer across Wave32 lanes
__device__ __forceinline__ const void* hip_shfl_ptr(const void* ptr, int srcLane) {
    uintptr_t u = reinterpret_cast<uintptr_t>(ptr);
    uint32_t lo = __shfl(static_cast<uint32_t>(u & 0xFFFFFFFFULL), srcLane);
    uint32_t hi = __shfl(static_cast<uint32_t>(u >> 32), srcLane);
    return reinterpret_cast<const void*>((static_cast<uintptr_t>(hi) << 32) | static_cast<uintptr_t>(lo));
}

// Bit-exact Wave32 equivalents of SM75 ldmatrix.x1 / x2 / x4 / x4.trans
__device__ __forceinline__ void hip_ldmatrix_x1(uint32_t& r0, const void* smem_ptr) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, tig = lane & 3;
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(hip_shfl_ptr(smem_ptr, g));
    r0 = p0[tig];
}

__device__ __forceinline__ void hip_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, tig = lane & 3;
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(hip_shfl_ptr(smem_ptr, g));
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(hip_shfl_ptr(smem_ptr, 8 + g));
    r0 = p0[tig];
    r1 = p1[tig];
}

__device__ __forceinline__ void hip_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, tig = lane & 3;
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(hip_shfl_ptr(smem_ptr, g));
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(hip_shfl_ptr(smem_ptr, 8 + g));
    const uint32_t* p2 = reinterpret_cast<const uint32_t*>(hip_shfl_ptr(smem_ptr, 16 + g));
    const uint32_t* p3 = reinterpret_cast<const uint32_t*>(hip_shfl_ptr(smem_ptr, 24 + g));
    r0 = p0[tig];
    r1 = p1[tig];
    r2 = p2[tig];
    r3 = p3[tig];
}

__device__ __forceinline__ void hip_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, tig = lane & 3;
    auto load_t = [&](int base) -> uint32_t {
        const uint16_t* q0 = reinterpret_cast<const uint16_t*>(hip_shfl_ptr(smem_ptr, base + (tig << 1)));
        const uint16_t* q1 = reinterpret_cast<const uint16_t*>(hip_shfl_ptr(smem_ptr, base + (tig << 1) + 1));
        return static_cast<uint32_t>(q0[g]) | (static_cast<uint32_t>(q1[g]) << 16);
    };
    r0 = load_t(0);
    r1 = load_t(8);
    r2 = load_t(16);
    r3 = load_t(24);
}

// Bit-exact Wave32 equivalents of SM75 mma.sync.aligned.m8n8k16 (INT8) & m16n8k8 (FP16->FP16/FP32)
__device__ __forceinline__ void hip_mma_s8_m8n8k16(
    int32_t& d0, int32_t& d1, uint32_t a0, uint32_t b0, int32_t c0, int32_t c1) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int n0 = tig << 1, n1 = n0 + 1;
    int32_t acc0 = c0, acc1 = c1;
    #pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
        int32_t ak  = static_cast<int32_t>(__shfl(a0, (g << 2) | k4));
        int32_t b0k = static_cast<int32_t>(__shfl(b0, (n0 << 2) | k4));
        int32_t b1k = static_cast<int32_t>(__shfl(b0, (n1 << 2) | k4));
        acc0 = __dp4a(ak, b0k, acc0);
        acc1 = __dp4a(ak, b1k, acc1);
    }
    d0 = acc0;
    d1 = acc1;
}

__device__ __forceinline__ void hip_mma_f16_f32_m16n8k8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0,
    float c0, float c1, float c2, float c3) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int n0 = tig << 1, n1 = n0 + 1;
    float s0 = c0, s1 = c1, s2 = c2, s3 = c3;
    #pragma unroll
    for (int k2 = 0; k2 < 4; ++k2) {
        uint32_t ua0 = __shfl(a0, (g << 2) | k2);
        uint32_t ua1 = __shfl(a1, (g << 2) | k2);
        uint32_t ub0 = __shfl(b0, (n0 << 2) | k2);
        uint32_t ub1 = __shfl(b0, (n1 << 2) | k2);
        float2 fa0 = __half22float2(*reinterpret_cast<const half2*>(&ua0));
        float2 fa1 = __half22float2(*reinterpret_cast<const half2*>(&ua1));
        float2 fb0 = __half22float2(*reinterpret_cast<const half2*>(&ub0));
        float2 fb1 = __half22float2(*reinterpret_cast<const half2*>(&ub1));
        s0 = fmaf(fa0.x, fb0.x, fmaf(fa0.y, fb0.y, s0));
        s1 = fmaf(fa0.x, fb1.x, fmaf(fa0.y, fb1.y, s1));
        s2 = fmaf(fa1.x, fb0.x, fmaf(fa1.y, fb0.y, s2));
        s3 = fmaf(fa1.x, fb1.x, fmaf(fa1.y, fb1.y, s3));
    }
    d0 = s0; d1 = s1; d2 = s2; d3 = s3;
}

__device__ __forceinline__ void hip_mma_f16_f16_m16n8k8(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t b0,
    uint32_t c0, uint32_t c1) {
    float2 fc0 = __half22float2(*reinterpret_cast<const half2*>(&c0));
    float2 fc1 = __half22float2(*reinterpret_cast<const half2*>(&c1));
    float s0, s1, s2, s3;
    hip_mma_f16_f32_m16n8k8(s0, s1, s2, s3, a0, a1, b0, fc0.x, fc0.y, fc1.x, fc1.y);
    half2 h0 = __floats2half2_rn(s0, s1);
    half2 h1 = __floats2half2_rn(s2, s3);
    d0 = *reinterpret_cast<const uint32_t*>(&h0);
    d1 = *reinterpret_cast<const uint32_t*>(&h1);
}

// LDS-only workgroup barrier on RDNA 3/4: avoids draining unrelated in-flight global HBM loads (vmcnt(0))
__device__ __forceinline__ void ht_lds_sync() {
#if defined(__GFX11__) || defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

#endif // __HIPCC__

#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if defined(__CUDACC__)
static __device__ __forceinline__ void ht_lds_sync() {
    __syncthreads();
}
#endif
#endif
