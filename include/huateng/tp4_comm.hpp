#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include "huateng/types.hpp"

namespace huateng {

// Lock-free Hierarchical 2+2 NVLink (51.56 GB/s) + Zero-Copy Pinned-IPC Cross-Socket AllReduce
// Supports BOTH:
//   1) Decode ultra-low-latency FP32 AllReduce (1 CTA, ~17 us/layer, 100% CUDA Graph safe!)
//   2) Prefill Split-Half 2-Channel FP16 AllReduce (32 CTAs, dual PCIe 0<->2 & 1<->3 simultaneously!)
static constexpr int32_t HT_AR_MAX_ELEMS = 32 * 3072;       // Decode / Speculative verify / Wide-Batch C=16 Spec (up to 32 tokens!)
static constexpr int32_t HT_PREFILL_AR_MAX_ELEMS = 2048 * 3072; // Up to M=2048 prefill chunk (12 MiB FP16!)

struct alignas(64) Tp4CommChannel {
    // Monotonic barrier flags in zero-copy pinned host memory (cache-line padded to avoid false sharing)
    alignas(64) uint32_t arrive_stage1[4];
    alignas(64) uint32_t arrive_stage2[4];
    alignas(64) uint32_t arrive_stage3[4];
    alignas(64) uint32_t arrive_stage4[4];
    alignas(64) uint32_t argmax_stage1[4];
    alignas(64) uint32_t argmax_stage2[4];

    // Cross-socket exchange buffers (only GPU 0 & GPU 2 write/read here: 12 KB/token!)
    alignas(64) float sock0_sum[HT_AR_MAX_ELEMS];
    alignas(64) float sock1_sum[HT_AR_MAX_ELEMS];

    // Tiny 4-rank distributed Argmax merge buffer
    alignas(64) float   rank_max_val[4];
    alignas(64) int32_t rank_max_idx[4];
};

class Tp4Communicator {
public:
    Tp4Communicator() = default;
    ~Tp4Communicator();

    // Enables NVLink P2P (0<->1, 2<->3), allocates zero-copy pinned channel + peer buffers + d_epoch
    Status init(int32_t num_gpus);

    // Resets all barrier flags and device epochs (call only when all streams are idle)
    void reset();

    // Launches hierarchical AllReduce on `rank` (in-place on `d_buf[n_elems]`, 100% CUDA Graph safe!)
    void allreduce_fp32(int32_t rank, float* d_buf, int32_t n_elems, cudaStream_t stream);

    // Fast 512-thread FP16 Hierarchical AllReduce for Small-M (M=2..8, 100% CUDA Graph safe!)
    void allreduce_smallM_fp16(int32_t rank, float* d_buf_fp32, int32_t n_elems, cudaStream_t stream);

    // Fused DFly2.1 Small-M FP16 AllReduce + optional Post-RMSNorm + Residual Add (-10 kernels/draft!)
    void allreduce_smallM_fp16_resadd(
        int32_t rank, float* d_buf_fp32, float* d_h_MD,
        const float* d_post_norm_w_opt, int32_t M, int32_t D, float rms_eps, cudaStream_t stream);

    // Co-launched Multi-CTA L2 Prefetch hints & Fused Linear Rank-2 Subspace Projection
    struct L2PrefetchHints {
        const void* ptr[3]   = {nullptr, nullptr, nullptr};
        size_t      bytes[3] = {0, 0, 0};
    };
    struct FusedRank2Uncensor {
        const float*   u_2D       = nullptr;
        const float*   v_2D       = nullptr;
        float          scale      = 0.0f;
        const int32_t* d_enabled  = nullptr;
        const uint8_t* d_row_mask = nullptr;
    };

    // Dual-Channel Split-Half FP16 AllReduce (0<->2 & 1<->3 PCIe in parallel!)
    // Fused directly with optional Linear Rank-2 Uncensor + Post-RMSNorm + iHC Identity Post-Add
    // + optional co-launched Multi-CTA L2 Prefetch of next-sublayer weights during PCIe RTT!
    void allreduce_fp16_fused_rmsnorm_ihc(
        int32_t rank, float* d_branch_MD, float* d_streams_M4D,
        const float* d_h_post_M4, const float* d_post_norm_w,
        int32_t M, int32_t D, float rms_eps, cudaStream_t stream,
        const L2PrefetchHints* pf_hints = nullptr,
        const FusedRank2Uncensor* unc = nullptr);

    // Multi-CTA Split-Half 2-Channel FP16 AllReduce for Batched Prefill (M <= 2048, dual PCIe 0<->2 & 1<->3!)
    // Allocates prefill staging buffers lazily on first call so pure-decode mode uses 0 extra VRAM.
    Status init_prefill_buffers(int32_t max_elems = HT_PREFILL_AR_MAX_ELEMS);
    void allreduce_batched_fp16(int32_t rank, float* d_buf_fp32, int32_t n_elems, cudaStream_t stream);
    // Zero-Stage0 Pure-FP16 Direct NVLink AllReduce (2.57x less HBM, 0 Stage0 launches!)
    void* prefill_peer_half(int32_t rank) { return d_pf_peer_half_[rank]; }
    void allreduce_batched_fp16_direct(int32_t rank, int32_t elem_off, int32_t n_elems,
                                       void* d_loc_scratch_fp16, cudaStream_t stream);
    // NV2-Aware SP2 Split Reduce-Scatter (stops after Stage 2 cross-socket sum -> even ranks own [0..M/2), odd own [M/2..M)!)
    void allreduce_batched_fp16_direct_rs(int32_t rank, int32_t elem_off, int32_t n_elems,
                                          void* d_loc_scratch_fp16, cudaStream_t stream);
    // Pure-NVLink INT8+Scale (+ optional DSA FP16 normed) AllGather (2x smaller than FP16 AG, 0 PCIe hops!)
    void nvlink_batched_allgather_i8_scales(int32_t rank, int8_t* d_x_i8, float* d_x_scales,
                                            void* d_normed_fp16_opt, int32_t M_seg, int32_t D, cudaStream_t stream);
    // Copy 1 final token [4*D] FP32 from odd rank (1/3) to even rank (0/2) over NVLink (~2 us)
    void nvlink_copy_odd_to_even_fp32(int32_t rank, float* d_buf_fp32, int32_t n_elems, cudaStream_t stream);

    // Replicate SP2-split streams_M4D[M, 4*D] over 51.56 GB/s NVLink P2P before Engram layers 11, 21, 31!
    void nvlink_sync_sp2_streams_fp32(int32_t rank, float* d_my_streams, const float* d_peer_streams,
                                      int32_t M0, int32_t M1, int32_t stride_floats, cudaStream_t stream);

    // Broadcasts [n_elems] FP32 from GPU 0 to all 4 GPUs (100% CUDA Graph safe!)
    void broadcast_from_rank0_fp32(int32_t rank, float* d_buf, int32_t n_elems, cudaStream_t stream);

    // Ultra-low-latency 1-Barrier Double-Buffered Intra-NVLink P2P Primitives (~1.5 us, 0 PCIe hops!)
    //   Pair (0<->1) and (2<->3): each rank owns half of A and/or B, exchanges directly over 51.56 GB/s NVLink!
    void nvlink_allgather_pair_fp32(
        int32_t rank, float* d_A, int32_t half_A, float* d_B, int32_t half_B,
        int32_t M, cudaStream_t stream);
    // 2: Fused NVLink AllGather(q_a, kv_a) + q_a RMSNorm + Group-128 INT8 Quant (-47 kernels/step!)
    void nvlink_allgather_pair_fp32_qa_norm_quant(
        int32_t rank, float* d_qa, int32_t half_qa, float* d_kva, int32_t half_kva,
        const float* qa_norm_w, int8_t* out_qa_i8, float* out_qa_sc,
        int32_t M, float rms_eps, cudaStream_t stream);
    void nvlink_allgather_fp32_fp16(
        int32_t rank, float* d_A_fp32, int32_t half_A, void* d_B_fp16, int32_t half_B,
        int32_t M, cudaStream_t stream);
    // 3: Fused NVLink AllGather(router, latent) + Sigmoid Top-16 Router (-41 kernels/step!)
    void nvlink_allgather_fp32_fp16_router_topk(
        int32_t rank, float* d_router, int32_t half_rtr, void* d_latent_fp16, int32_t half_lat,
        const float* router_bias, int32_t* out_topk_ids, float* out_topk_weights,
        int32_t M, int32_t num_experts, int32_t topk, float scaling_factor, cudaStream_t stream);
    // Intra-NVLink pairwise sum of [M * dim] FP32 (e.g. latent_partial[M, 1536] for 2-way split routed_up & DFly LC!)
    void nvlink_pair_allreduce_fp32(
        int32_t rank, float* d_buf, int32_t n_elems, cudaStream_t stream);

    // 1-Barrier Pure-VRAM NVLink Pair FP16 AllReduce + optional Post-RMSNorm + Residual Add (~1.8 us!)
    //   Replaces all 10 cross-socket PCIe AllReduces in NVLink-only TP=2 DFly2.1 Stage-1 & Batch DFly!
    void nvlink_pair_allreduce_smallM_fp16_resadd(
        int32_t rank, float* d_buf_fp32, float* d_h_MD,
        const float* d_post_norm_w_opt,
        int32_t M, int32_t D, float rms_eps, cudaStream_t stream);

    // Fused NVLink Pair-Reduce + Hidden-Latency Dual Group-128 Quant + Exact FP32 FFN Uncensor Alpha!
    //   Eliminates 40 quant_dual launches + 40 latent_fp32 HBM write/read roundtrips + precomputes alpha[M,2] in 0 us!
    void nvlink_pair_allreduce_dual_quant_unc_alpha(
        int32_t rank,
        const void*  A_fp16, int8_t* A_i8, float* A_sc, int32_t K1,
        const float* B_fp32, int8_t* B_i8, float* B_sc, int32_t K2,
        int32_t M,
        const float* q_ffn_2xK1_opt, float* alpha_M2_out_opt,
        cudaStream_t stream);

    // Multi-CTA Batched Prefill Intra-NVLink P2P AllGather & Pair-Reduce (pure-VRAM FP16!)
    void nvlink_batched_allgather_fp32(
        int32_t rank, float* d_mat_M_full, int32_t M, int32_t half_cols, cudaStream_t stream);
    void nvlink_batched_allgather_pair_fp16(
        int32_t rank, float* d_A_full, int32_t half_A, float* d_B_full, int32_t half_B,
        int32_t M, cudaStream_t stream);
    void nvlink_batched_pair_reduce_fp32(
        int32_t rank, float* d_buf_fp32, int32_t n_elems, cudaStream_t stream);
    void nvlink_batched_pair_reduce_fp16(
        int32_t rank, void* d_buf_fp16, int32_t n_elems, cudaStream_t stream);

    // Distributed TP=4 exact Argmax across 4 vocab shards (30,208 rows each -> exact global argmax!)
    void distributed_argmax(int32_t rank, const float* d_local_logits,
                            int32_t local_vocab, int32_t vocab_offset,
                            int32_t* d_global_best_id, cudaStream_t stream);

    // Distributed 4-rank scalar (val, idx) argmax for 0-ULP Two-Stage HeadScreen (~3 us!)
    void distributed_argmax_scalar(int32_t rank, const float* d_my_val, const int32_t* d_my_idx,
                                   int32_t* d_global_best_id, cudaStream_t stream);

    Tp4CommChannel* channel() { return ch_; }
    float* peer_scratch(int32_t rank) { return d_peer_scratch_[rank]; }

private:
    int32_t num_gpus_ = 0;
    Tp4CommChannel* ch_    = nullptr; // NUMA Node 0 pinned mapped channel (local to GPU 0/1)
    Tp4CommChannel* ch_s1_ = nullptr; // NUMA Node 1 pinned mapped channel (local to GPU 2/3 -> Posted-Write AR!)
    float*    d_peer_scratch_[4] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t* d_epoch_[4]        = {nullptr, nullptr, nullptr, nullptr};

    // Pure-VRAM NVLink P2P Double-Buffered Scratch & Monotonic Flags (0 host/PCIe touches!)
    float*    d_nvlink_buf_[4]   = {nullptr, nullptr, nullptr, nullptr}; // 2 slots x 32K floats = 256 KB
    uint32_t* d_nvlink_flag_[4]  = {nullptr, nullptr, nullptr, nullptr}; // 1 uint32 in VRAM (P2P readable!)
    uint32_t* d_nvlink_epoch_[4] = {nullptr, nullptr, nullptr, nullptr}; // device-resident monotonic counter!

    // Lazy Split-Half 2-Channel Group-128 INT8 / FP16 Prefill AllReduce buffers
    int32_t  prefill_max_elems_ = 0;
    size_t   pf_i8_slot_stride_ = 0;      // bytes per double-buffered INT8+scale slot in h_pf_sock{0,1}_half_
    void*    h_pf_sock0_half_ = nullptr;  // double-buffered INT8+scale (or FP16) in pinned mapped host RAM
    void*    h_pf_sock1_half_ = nullptr;  // double-buffered INT8+scale (or FP16) in pinned mapped host RAM
    void*    d_pf_peer_half_[4] = {nullptr, nullptr, nullptr, nullptr}; // NVLink-accessible [max_elems] half (AR)
    void*    d_pf_ag_half_[4]   = {nullptr, nullptr, nullptr, nullptr}; // Disjoint NVLink [max_elems] half (AG/PairR)
    uint32_t* d_pf_nv_flags_[4] = {nullptr, nullptr, nullptr, nullptr}; // Pure-VRAM NVLink flags (0 PCIe polls!)
    uint32_t* h_pf_flags_ = nullptr;      // [64] monotonic cross-socket stage flags
    uint32_t  pf_epoch_[4] = {0, 0, 0, 0};
    uint32_t  ag_epoch_[4] = {0, 0, 0, 0};
};

} // namespace huateng
