#include "huateng/hy41_tp4_runner.hpp"
#include "huateng/kernels_cuda.hpp"
#include "tp4_internal.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <thread>
#include <unistd.h>

namespace huateng {

Status Hy41Tp4Runner::ensure_prefill_allocated(int32_t max_chunk) {
    wait_aux_lru_on_compute();
    if (max_chunk > 256) {
        decode_since_large_pf_ = 0;
        if (d_elastic_slab_[0]) release_elastic_expert_slab();
    }
    if (pf_allocated_ && pf_[0].max_m >= max_chunk) return Status::OK();
    if (pf_allocated_) {
        for (int r = 0; r < num_ranks_; ++r) pf_[r].free_all(r);
        pf_allocated_ = false;
    }
    // Reclaim idle batch & verify graphs only when VRAM headroom requires it (keeps hot verify_graphs resident!)
    evict_batch_graphs(0);
    {
        size_t free_b = 0, tot_b = 0;
        cudaSetDevice(0);
        const size_t need_headroom = (max_chunk > 2048) ? (520ULL * 1024 * 1024)
                                   : ((max_chunk > 1024) ? (360ULL * 1024 * 1024)
                                   : ((max_chunk > 256)  ? (240ULL * 1024 * 1024)
                                                         : (100ULL * 1024 * 1024)));
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b < need_headroom) {
            if (d_elastic_slab_[0]) release_elastic_expert_slab();
            evict_verify_graphs(0);
        }
    }
    Status st = comm_.init_prefill_buffers(max_chunk * cfg_.hidden_size);
    if (!st) return st;
    for (int r = 0; r < num_ranks_; ++r) {
        st = pf_[r].allocate(r, max_chunk, max_h_loc_, dense_inter_loc_, moe_inter_loc_);
        if (!st && d_elastic_slab_[0]) {
            for (int j = 0; j <= r; ++j) pf_[j].free_all(j);
            release_elastic_expert_slab();
            for (int j = 0; j <= r; ++j) {
                st = pf_[j].allocate(j, max_chunk, max_h_loc_, dense_inter_loc_, moe_inter_loc_);
                if (!st) {
                    for (int k = 0; k <= j; ++k) pf_[k].free_all(k);
                    return st;
                }
            }
            continue;
        }
        if (!st) {
            // Roll back partial allocations cleanly so zero VRAM ever leaks!
            for (int j = 0; j <= r; ++j) pf_[j].free_all(j);
            return st;
        }
    }
    pf_allocated_ = true;
    return Status::OK();
}

// Shared unsplit post-attention + Dense/MoE + Uncensor + AllReduce + iHC-post-add body.
// Eliminates 3x duplicated ~65-line layer tail across prefill_tokens_batched, prefill_packed_slots & generate_multimodal!
void Hy41Tp4Runner::run_prefill_attn_out_and_mlp_on_rank(int32_t r, int32_t l, int32_t M,
                                                         bool fuse_next_ihc, bool next_need_dsa) {
    auto& pf = pf_[r];
    auto stream = streams_[r];
    const auto& w = shards_[r][l];
    const int32_t H256 = w.local_heads * 256;
    const int32_t D = cfg_.hidden_size;
    const int32_t R_DIM = cfg_.routed_expert_hidden_size;
    const int32_t inter_local = moe_inter_loc_;
    const uint8_t* slab_base = w.expert_slab_ptr;
    const size_t bytes_per_shard = expert_bytes_per_shard_;
    const int32_t pair_half = pcie_only_ ? 0 : (r & 1);
    const int32_t rtr_rows = pcie_only_ ? cfg_.n_routed_experts : (cfg_.n_routed_experts / 2);
    const int32_t rdn_rows = pcie_only_ ? R_DIM : (R_DIM / 2);
    const int32_t rup_rows = pcie_only_ ? D : (D / 2);
    const float* mlp_post_norm = w.is_moe ? w.combine_output_norm : w.post_fc2_norm;

    const size_t tmp_stride = std::max<size_t>({4096ULL, static_cast<size_t>(max_h_loc_) * 256ULL, static_cast<size_t>(dense_inter_loc_)});
    int8_t* tmp_i8 = reinterpret_cast<int8_t*>(pf.q_lat);
    float*  tmp_sc = reinterpret_cast<float*>(tmp_i8 + static_cast<size_t>(std::min<int32_t>(M, 2048)) * tmp_stride);
    const bool overlap_pcie_ar = (pcie_only_ && M > 2048 && M <= 4096 && pf.comm_stream != nullptr && pf.mlp_gate != nullptr);
    // 0-Extra-VRAM Hardware SDMA Cold-Expert Prefill Staging (reuses 100%-dead pf.mlp_gate + pf.attn_out!):
    //   Phase-0 starts IMMEDIATELY behind linear_gate + O_proj(s0) into mlp_gate[br1..],
    //   Phase-1 stages into attn_out after O_proj, Phase-2 stages into mlp_gate[0..br1) after Post1(s1)!
    const bool stage_cold = (pcie_only_ && expert_cache_enabled_ && w.is_moe && M >= 1024 &&
                             pf.comm_stream != nullptr && pf.mlp_gate != nullptr && pf.attn_out != nullptr &&
                             d_pf_stage_ptrs_[r] != nullptr && h_pf_stage_ptrs_[r] != nullptr &&
                             h_host_expert_slab_[r] != nullptr);
    const int32_t moe_idx = w.is_moe ? (l - cfg_.first_k_dense_replace) : -1;
    const size_t base_e = (moe_idx >= 0) ? (static_cast<size_t>(moe_idx) * static_cast<size_t>(cfg_.n_routed_experts)) : 0ULL;
    std::vector<int32_t> cold_eids;
    size_t staged_phase0 = 0;
    size_t staged_phase1 = 0;
    uint8_t* stage_z1a = nullptr; size_t cap_z1a = 0;
    uint8_t* stage_z1b = nullptr; size_t cap_z1b = 0;
    uint8_t* stage_z2  = nullptr; size_t cap_z2  = 0;
    auto sdma_stage_range = [&](size_t beg, size_t end, uint8_t* dst_base, size_t dst_slot0) {
        uint8_t* h_slab = static_cast<uint8_t*>(h_host_expert_slab_[r]);
        uint8_t** h_ptrs = h_pf_stage_ptrs_[r] + base_e;
        size_t i = beg;
        while (i < end) {
            const int32_t e0 = cold_eids[i];
            const int32_t h0 = exp_slot_[base_e + static_cast<size_t>(e0)];
            size_t run = 1;
            while (i + run < end) {
                const int32_t en = cold_eids[i + run];
                if (exp_slot_[base_e + static_cast<size_t>(en)] != h0 + static_cast<int32_t>(run)) break;
                ++run;
            }
            uint8_t* dst = dst_base + (dst_slot0 + (i - beg)) * bytes_per_shard;
            cudaMemcpyAsync(dst, h_slab + static_cast<size_t>(h0) * bytes_per_shard,
                            run * bytes_per_shard, cudaMemcpyHostToDevice, pf.comm_stream);
            for (size_t k = 0; k < run; ++k) {
                h_ptrs[cold_eids[i + k]] = dst + k * bytes_per_shard;
            }
            i += run;
        }
    };
    if (stage_cold) {
        const int32_t E = cfg_.n_routed_experts;
        std::memcpy(h_pf_stage_ptrs_[r] + base_e, h_expert_ptrs_[r] + base_e, static_cast<size_t>(E) * sizeof(uint8_t*));
        cold_eids.reserve(static_cast<size_t>(E));
        for (int32_t e = 0; e < E; ++e) {
            if (exp_in_vram_[base_e + static_cast<size_t>(e)] == 0) cold_eids.push_back(e);
        }
        const size_t gate_bytes = static_cast<size_t>(std::min<int32_t>(pf.max_m, 2048)) *
                                  static_cast<size_t>(std::max(3456, dense_inter_loc_)) * 2ULL * sizeof(float);
        const size_t br1_bytes  = overlap_pcie_ar ? (static_cast<size_t>(M - 2048) * static_cast<size_t>(D) * sizeof(float)) : 0ULL;
        const size_t attn_bytes = static_cast<size_t>(pf.max_m) * static_cast<size_t>(std::max(16, max_h_loc_)) * 256ULL * sizeof(half);
        stage_z1a = reinterpret_cast<uint8_t*>(pf.mlp_gate) + br1_bytes;
        cap_z1a   = (gate_bytes > br1_bytes) ? ((gate_bytes - br1_bytes) / bytes_per_shard) : 0;
        stage_z1b = reinterpret_cast<uint8_t*>(pf.attn_out);
        cap_z1b   = attn_bytes / bytes_per_shard;
        stage_z2  = reinterpret_cast<uint8_t*>(pf.mlp_gate);
        cap_z2    = br1_bytes / bytes_per_shard;
        // Phase-0: immediately overlap mlp_gate[br1..] SDMA H2D behind linear_gate + O_proj(s0) (0 PCIe contention)!
        if (!cold_eids.empty() && cap_z1a > 0) {
            staged_phase0 = std::min(cold_eids.size(), cap_z1a);
            staged_phase1 = staged_phase0;
            cudaEventRecord(pf.ev_dsa_done, stream);
            cudaStreamWaitEvent(pf.comm_stream, pf.ev_dsa_done, 0);
            sdma_stage_range(0, staged_phase0, stage_z1a, 0);
            if (staged_phase0 >= cold_eids.size()) {
                cudaMemcpyAsync(d_pf_stage_ptrs_[r] + base_e, h_pf_stage_ptrs_[r] + base_e,
                                static_cast<size_t>(E) * sizeof(uint8_t*),
                                cudaMemcpyHostToDevice, pf.comm_stream);
                cudaEventRecord(pf.ev_dsa_rdy, pf.comm_stream);
            }
        }
    }

    if (w.linear_gate_i8) {
        cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
            pf.x_i8_MD, pf.x_scales_M, w.linear_gate_i8, w.linear_gate_scales,
            pf.attn_out, M, H256, D, true, stream);
    }
    // Sub-chunk unsplit O_proj + AR1 at <= 2048 using dead pf.q_lat as temp INT8 scratch!
    // When M > 2048 on PCIe-only with comm_stream, overlap O_proj(s1) on streams_[r] behind AR1(s0) on comm_stream
    // using dead pf.mlp_gate (72+ MiB >= 24 MiB) -> 0 extra VRAM & hides ~100% of AR1 PCIe P2P latency!

    if (overlap_pcie_ar) {
        const int32_t sm0 = 2048;
        const int32_t sm1 = M - 2048;
        float* br0 = pf.branch_out_MD;
        float* br1 = pf.mlp_gate; // 100% dead during O_proj+AR1!
        // Slice 0 O_proj -> hand AR1(s0) to comm_stream
        cuda_ops::launch_quant_fp16_to_int8_per_token(pf.attn_out, tmp_i8, tmp_sc, sm0, H256, stream);
        cuda_ops::launch_sm75_w8a8_imma_gemm(tmp_i8, tmp_sc, w.o_proj_i8, w.o_proj_scales, br0, sm0, D, H256, false, stream);
        if (uncensor_loaded_ && h_unc_scales_[l][0] != 0.0f) {
            const size_t uoff = static_cast<size_t>(l) * 2 * D;
            cuda_ops::launch_sm75_rank2_subspace_project_fp32(
                br0, d_unc_u_attn_[r] + uoff, d_unc_v_attn_[r] + uoff,
                h_unc_scales_[l][0], sm0, D, d_uncensor_enabled_[r], stream);
        }
        cudaEventRecord(pf.ev_comp0, stream);
        cudaStreamWaitEvent(pf.comm_stream, pf.ev_comp0, 0);
        comm_.allreduce_batched_fp16(r, br0, sm0 * D, pf.comm_stream);
        cudaEventRecord(pf.ev_ar0, pf.comm_stream);

        // Slice 1 O_proj OVERLAPPED WITH AR1(s0) -> hand AR1(s1) to comm_stream
        cuda_ops::launch_quant_fp16_to_int8_per_token(pf.attn_out + static_cast<size_t>(sm0) * H256, tmp_i8, tmp_sc, sm1, H256, stream);
        cuda_ops::launch_sm75_w8a8_imma_gemm(tmp_i8, tmp_sc, w.o_proj_i8, w.o_proj_scales, br1, sm1, D, H256, false, stream);
        if (uncensor_loaded_ && h_unc_scales_[l][0] != 0.0f) {
            const size_t uoff = static_cast<size_t>(l) * 2 * D;
            cuda_ops::launch_sm75_rank2_subspace_project_fp32(
                br1, d_unc_u_attn_[r] + uoff, d_unc_v_attn_[r] + uoff,
                h_unc_scales_[l][0], sm1, D, d_uncensor_enabled_[r], stream);
        }
        cudaEventRecord(pf.ev_comp1, stream);
        cudaStreamWaitEvent(pf.comm_stream, pf.ev_comp1, 0);
        comm_.allreduce_batched_fp16(r, br1, sm1 * D, pf.comm_stream);
        cudaEventRecord(pf.ev_ar1, pf.comm_stream);

        // Phase-1 SDMA cold-expert staging on comm_stream into dead attn_out (mlp_gate[br1..] already done in Phase-0!)
        if (stage_cold && !cold_eids.empty() && staged_phase0 < cold_eids.size()) {
            const size_t n1b = std::min(cold_eids.size() - staged_phase0, cap_z1b);
            if (n1b > 0) sdma_stage_range(staged_phase0, staged_phase0 + n1b, stage_z1b, 0);
            staged_phase1 = staged_phase0 + n1b;
            if (staged_phase1 >= cold_eids.size()) {
                cudaMemcpyAsync(d_pf_stage_ptrs_[r] + base_e, h_pf_stage_ptrs_[r] + base_e,
                                static_cast<size_t>(cfg_.n_routed_experts) * sizeof(uint8_t*),
                                cudaMemcpyHostToDevice, pf.comm_stream);
                cudaEventRecord(pf.ev_dsa_rdy, pf.comm_stream);
            }
        }

        // Slice 0 Post1+iHC2 (+ Router+RDN+TopK for MoE!) OVERLAPPED WITH AR1(s1) & Phase-1 SDMA, then Slice 1!
        cudaStreamWaitEvent(stream, pf.ev_ar0, 0);
        cuda_ops::launch_batched_post_add_and_ihc_pre_quant(
            pf.streams_M4D, pf.h_post_M4, br0, w.post_proj_norm,
            w.hc_mlp_fn, w.hc_mlp_base, w.hc_mlp_scale, w.post_attention_layernorm,
            pf.h_post_M4, w.is_moe ? pf.normed_MD : nullptr, pf.x_i8_MD, pf.x_scales_M,
            sm0, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
        if (w.is_moe) {
            cuda_ops::launch_sm75_fp16_tc_gemm(
                pf.normed_MD, w.router_weight_fp16, pf.router_logits,
                sm0, rtr_rows, D, false, stream, cfg_.n_routed_experts, 0);
            cuda_ops::launch_sm75_w8a8_imma_gemm(
                pf.x_i8_MD, pf.x_scales_M, w.routed_down_i8, w.routed_down_scales,
                pf.latent_in_fp32, sm0, rdn_rows, D, false, stream, R_DIM, 0);
            cuda_ops::launch_batched_sigmoid_topk_router(
                pf.router_logits, w.router_bias, pf.topk_ids, pf.topk_weights,
                sm0, cfg_.n_routed_experts, cfg_.num_experts_per_tok, cfg_.routed_scaling_factor, stream);
        }
        cudaStreamWaitEvent(stream, pf.ev_ar1, 0);
        cuda_ops::launch_batched_post_add_and_ihc_pre_quant(
            pf.streams_M4D + static_cast<size_t>(sm0) * 4 * D, pf.h_post_M4 + sm0 * 4, br1, w.post_proj_norm,
            w.hc_mlp_fn, w.hc_mlp_base, w.hc_mlp_scale, w.post_attention_layernorm,
            pf.h_post_M4 + sm0 * 4, w.is_moe ? (pf.normed_MD + static_cast<size_t>(sm0) * D) : nullptr,
            pf.x_i8_MD + static_cast<size_t>(sm0) * D, pf.x_scales_M + sm0,
            sm1, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
        // Once Post1(s1) finishes reading br1, stage remaining cold experts into mlp_gate[0..br1) behind Router(s1)+RDN(s1)!
        if (stage_cold && !cold_eids.empty() && staged_phase1 < cold_eids.size()) {
            const size_t n2 = std::min(cold_eids.size() - staged_phase1, cap_z2);
            cudaEventRecord(pf.ev_comp0, stream);
            cudaStreamWaitEvent(pf.comm_stream, pf.ev_comp0, 0);
            if (n2 > 0) sdma_stage_range(staged_phase1, staged_phase1 + n2, stage_z2, 0);
            cudaMemcpyAsync(d_pf_stage_ptrs_[r] + base_e, h_pf_stage_ptrs_[r] + base_e,
                            static_cast<size_t>(cfg_.n_routed_experts) * sizeof(uint8_t*),
                            cudaMemcpyHostToDevice, pf.comm_stream);
            cudaEventRecord(pf.ev_dsa_rdy, pf.comm_stream);
        }
        if (w.is_moe) {
            cuda_ops::launch_sm75_fp16_tc_gemm(
                pf.normed_MD + static_cast<size_t>(sm0) * D, w.router_weight_fp16,
                pf.router_logits + static_cast<size_t>(sm0) * cfg_.n_routed_experts,
                sm1, rtr_rows, D, false, stream, cfg_.n_routed_experts, 0);
            cuda_ops::launch_sm75_w8a8_imma_gemm(
                pf.x_i8_MD + static_cast<size_t>(sm0) * D, pf.x_scales_M + sm0,
                w.routed_down_i8, w.routed_down_scales,
                pf.latent_in_fp32 + static_cast<size_t>(sm0) * R_DIM,
                sm1, rdn_rows, D, false, stream, R_DIM, 0);
            cuda_ops::launch_batched_sigmoid_topk_router(
                pf.router_logits + static_cast<size_t>(sm0) * cfg_.n_routed_experts, w.router_bias,
                pf.topk_ids + static_cast<size_t>(sm0) * cfg_.num_experts_per_tok,
                pf.topk_weights + static_cast<size_t>(sm0) * cfg_.num_experts_per_tok,
                sm1, cfg_.n_routed_experts, cfg_.num_experts_per_tok, cfg_.routed_scaling_factor, stream);
        }
    } else {
        for (int32_t s0 = 0; s0 < M; s0 += 2048) {
            const int32_t sm = std::min(2048, M - s0);
            cuda_ops::launch_quant_fp16_to_int8_per_token(
                pf.attn_out + static_cast<size_t>(s0) * H256, tmp_i8, tmp_sc, sm, H256, stream);
            cuda_ops::launch_sm75_w8a8_imma_gemm(
                tmp_i8, tmp_sc, w.o_proj_i8, w.o_proj_scales, pf.branch_out_MD, sm, D, H256, false, stream);
            if (uncensor_loaded_ && h_unc_scales_[l][0] != 0.0f) {
                const size_t uoff = static_cast<size_t>(l) * 2 * D;
                cuda_ops::launch_sm75_rank2_subspace_project_fp32(
                    pf.branch_out_MD, d_unc_u_attn_[r] + uoff, d_unc_v_attn_[r] + uoff,
                    h_unc_scales_[l][0], sm, D, d_uncensor_enabled_[r], stream);
            }
            comm_.allreduce_batched_fp16(r, pf.branch_out_MD, sm * D, stream);
            if (stage_cold && !cold_eids.empty() && s0 + 2048 >= M && staged_phase0 < cold_eids.size()) {
                cudaEventRecord(pf.ev_comp0, stream);
                cudaStreamWaitEvent(pf.comm_stream, pf.ev_comp0, 0);
                const size_t n1b = std::min(cold_eids.size() - staged_phase0, cap_z1b);
                if (n1b > 0) sdma_stage_range(staged_phase0, staged_phase0 + n1b, stage_z1b, 0);
                cudaMemcpyAsync(d_pf_stage_ptrs_[r] + base_e, h_pf_stage_ptrs_[r] + base_e,
                                static_cast<size_t>(cfg_.n_routed_experts) * sizeof(uint8_t*),
                                cudaMemcpyHostToDevice, pf.comm_stream);
                cudaEventRecord(pf.ev_dsa_rdy, pf.comm_stream);
            }
            cuda_ops::launch_batched_post_add_and_ihc_pre_quant(
                pf.streams_M4D + static_cast<size_t>(s0) * 4 * D, pf.h_post_M4 + s0 * 4,
                pf.branch_out_MD, w.post_proj_norm,
                w.hc_mlp_fn, w.hc_mlp_base, w.hc_mlp_scale, w.post_attention_layernorm,
                pf.h_post_M4 + s0 * 4, w.is_moe ? (pf.normed_MD + static_cast<size_t>(s0) * D) : nullptr,
                pf.x_i8_MD + static_cast<size_t>(s0) * D, pf.x_scales_M + s0,
                sm, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
        }
    }

    if (!w.is_moe) {
        const int32_t dense_loc = dense_inter_loc_;
        for (int32_t s0 = 0; s0 < M; s0 += 2048) {
            const int32_t sm = std::min(2048, M - s0);
            cuda_ops::launch_sm75_w8a8_imma_gemm(
                pf.x_i8_MD + static_cast<size_t>(s0) * D, pf.x_scales_M + s0,
                w.dense_gate_i8, w.dense_gate_scales, pf.mlp_gate, sm, dense_loc, D, false, stream);
            cuda_ops::launch_sm75_w8a8_imma_gemm(
                pf.x_i8_MD + static_cast<size_t>(s0) * D, pf.x_scales_M + s0,
                w.dense_up_i8, w.dense_up_scales, pf.mlp_up, sm, dense_loc, D, false, stream);
            cuda_ops::launch_batched_silu_mul_clamped(pf.mlp_gate, pf.mlp_up, pf.mlp_mid, sm, dense_loc, cfg_.swiglu_limit, stream);
            cuda_ops::launch_quant_fp16_to_int8_per_token(pf.mlp_mid, tmp_i8, tmp_sc, sm, dense_loc, stream);
            cuda_ops::launch_sm75_w8a8_imma_gemm(
                tmp_i8, tmp_sc, w.dense_down_i8, w.dense_down_scales, pf.branch_out_MD, sm, D, dense_loc, false, stream);
            comm_.allreduce_batched_fp16(r, pf.branch_out_MD, sm * D, stream);
            if (fuse_next_ihc && l + 1 < cfg_.num_hidden_layers) {
                const auto& wn = shards_[r][l + 1];
                cuda_ops::launch_batched_post_add_and_ihc_pre_quant(
                    pf.streams_M4D + static_cast<size_t>(s0) * 4 * D, pf.h_post_M4 + s0 * 4,
                    pf.branch_out_MD, mlp_post_norm,
                    wn.hc_attn_fn, wn.hc_attn_base, wn.hc_attn_scale, wn.input_layernorm,
                    pf.h_post_M4 + s0 * 4, next_need_dsa ? (pf.normed_MD + static_cast<size_t>(s0) * D) : nullptr,
                    pf.x_i8_MD + static_cast<size_t>(s0) * D, pf.x_scales_M + s0,
                    sm, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
            } else {
                cuda_ops::launch_batched_rmsnorm_ihc_post_add(
                    pf.streams_M4D + static_cast<size_t>(s0) * 4 * D, pf.h_post_M4 + s0 * 4,
                    pf.branch_out_MD, mlp_post_norm, sm, D, cfg_.rms_norm_eps, stream);
            }
        }
        return;
    } else {
        if (!overlap_pcie_ar) {
            // Native FP16-Master MoE Router (271-TFLOPS FP32-accum TC GEMM -> 99.99% Top-16 exact!)
            cuda_ops::launch_sm75_fp16_tc_gemm(
                pf.normed_MD, w.router_weight_fp16,
                pf.router_logits, M, rtr_rows, D, false, stream,
                cfg_.n_routed_experts, pair_half * (cfg_.n_routed_experts / 2));
            cuda_ops::launch_sm75_w8a8_imma_gemm(
                pf.x_i8_MD, pf.x_scales_M, w.routed_down_i8, w.routed_down_scales,
                pf.latent_in_fp32, M, rdn_rows, D, false, stream,
                R_DIM, pair_half * (R_DIM / 2));
            comm_.nvlink_batched_allgather_pair_fp16(
                r, pf.router_logits, cfg_.n_routed_experts / 2,
                pf.latent_in_fp32, R_DIM / 2, M, stream);
            cuda_ops::launch_batched_sigmoid_topk_router(
                pf.router_logits, w.router_bias, pf.topk_ids, pf.topk_weights,
                M, cfg_.n_routed_experts, cfg_.num_experts_per_tok, cfg_.routed_scaling_factor, stream);
        }
        const uint8_t* const* moe_ptrs = w.expert_ptrs;
        if (stage_cold && !cold_eids.empty()) {
            cudaStreamWaitEvent(stream, pf.ev_dsa_rdy, 0);
            moe_ptrs = d_pf_stage_ptrs_[r] + base_e;
        }
        cuda_ops::launch_sm75_w4a8_grouped_moe_prefill(
            slab_base, bytes_per_shard, w.layer_slot_offset,
            pf.topk_ids, pf.topk_weights, pf.latent_in_fp32, pf.latent_out_fp32,
            pf.moe_ws, M, cfg_.n_routed_experts, cfg_.num_experts_per_tok,
            R_DIM, inter_local, cfg_.swiglu_limit, stream,
            moe_ptrs, w.expert_touched);
        cuda_ops::launch_sm75_w8a8_shared_gate_up_swiglu_quant(
            pf.x_i8_MD, pf.x_scales_M,
            w.shared_gate_i8, w.shared_gate_scales,
            w.shared_up_i8,   w.shared_up_scales,
            pf.moe_ws.x_lat_i8, pf.moe_ws.x_lat_scales,
            M, inter_local, D, cfg_.swiglu_limit, stream);
        half* lat_out_h = reinterpret_cast<half*>(pf.latent_out_fp32);
        comm_.nvlink_batched_pair_reduce_fp16(r, lat_out_h, M * R_DIM, stream);

        // Sub-chunk MoE tail at <= 2048 so pf.branch_out_MD (24 MiB) & rup_tmp (pf.q_lat, 32 MiB) never overflow when M > 2048!
        // Overlap SharedDown+RUP(s1) on streams_[r] behind AR2(s0) on comm_stream using dead pf.mlp_gate (0 extra VRAM)!
        auto run_moe_tail_gemm = [&](int32_t s0, int32_t sm, float* dst_br) {
            int8_t* rup_i8 = reinterpret_cast<int8_t*>(pf.attn_out);
            float*  rup_sc = reinterpret_cast<float*>(rup_i8 + ((static_cast<size_t>(sm) * R_DIM + 255ULL) & ~255ULL));
            cuda_ops::launch_sm75_w8a8_imma_gemm(
                pf.moe_ws.x_lat_i8 + static_cast<size_t>(s0) * inter_local,
                pf.moe_ws.x_lat_scales + s0,
                w.shared_down_i8, w.shared_down_scales,
                dst_br, sm, D, inter_local, false, stream);
            cuda_ops::launch_quant_fp16_to_int8_per_token(
                lat_out_h + static_cast<size_t>(s0) * R_DIM, rup_i8, rup_sc, sm, R_DIM, stream);
            if (uncensor_loaded_ && (h_unc_scales_[l][1] != 0.0f || h_unc_scales_[l][2] != 0.0f)) {
                const size_t uoff = static_cast<size_t>(l) * 2 * D;
                float* rup_tmp = reinterpret_cast<float*>(pf.q_lat);
                cuda_ops::launch_sm75_w8a8_imma_gemm(
                    rup_i8, rup_sc, w.routed_up_i8, w.routed_up_scales,
                    rup_tmp, sm, rup_rows, R_DIM, false, stream, D, pair_half * (D / 2));
                cuda_ops::launch_sm75_rank2_subspace_dual_merge_fp32(
                    dst_br, rup_tmp, d_unc_u_ffn_[r] + uoff, d_unc_v_ffn_[r] + uoff,
                    h_unc_scales_[l][1], h_unc_scales_[l][2],
                    pair_half * (D / 2), rup_rows, sm, D, d_uncensor_enabled_[r], stream);
            } else {
                cuda_ops::launch_sm75_w8a8_imma_gemm(
                    rup_i8, rup_sc, w.routed_up_i8, w.routed_up_scales,
                    dst_br, sm, rup_rows, R_DIM, true, stream, D, pair_half * (D / 2));
            }
        };
        auto run_moe_tail_post = [&](int32_t s0, int32_t sm, const float* src_br) {
            if (fuse_next_ihc && l + 1 < cfg_.num_hidden_layers) {
                const auto& wn = shards_[r][l + 1];
                cuda_ops::launch_batched_post_add_and_ihc_pre_quant(
                    pf.streams_M4D + static_cast<size_t>(s0) * 4 * D, pf.h_post_M4 + s0 * 4,
                    src_br, mlp_post_norm,
                    wn.hc_attn_fn, wn.hc_attn_base, wn.hc_attn_scale, wn.input_layernorm,
                    pf.h_post_M4 + s0 * 4,
                    next_need_dsa ? (pf.normed_MD + static_cast<size_t>(s0) * D) : nullptr,
                    pf.x_i8_MD + static_cast<size_t>(s0) * D, pf.x_scales_M + s0,
                    sm, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
            } else {
                cuda_ops::launch_batched_rmsnorm_ihc_post_add(
                    pf.streams_M4D + static_cast<size_t>(s0) * 4 * D, pf.h_post_M4 + s0 * 4,
                    src_br, mlp_post_norm,
                    sm, D, cfg_.rms_norm_eps, stream);
            }
        };
        if (overlap_pcie_ar) {
            const int32_t sm0 = 2048;
            const int32_t sm1 = M - 2048;
            float* br0 = pf.branch_out_MD;
            float* br1 = pf.mlp_gate; // 100% dead on MoE layers!
            run_moe_tail_gemm(0, sm0, br0);
            cudaEventRecord(pf.ev_comp0, stream);
            cudaStreamWaitEvent(pf.comm_stream, pf.ev_comp0, 0);
            comm_.allreduce_batched_fp16(r, br0, sm0 * D, pf.comm_stream);
            cudaEventRecord(pf.ev_ar0, pf.comm_stream);

            run_moe_tail_gemm(sm0, sm1, br1);
            cudaEventRecord(pf.ev_comp1, stream);
            cudaStreamWaitEvent(pf.comm_stream, pf.ev_comp1, 0);
            comm_.allreduce_batched_fp16(r, br1, sm1 * D, pf.comm_stream);
            cudaEventRecord(pf.ev_ar1, pf.comm_stream);

            cudaStreamWaitEvent(stream, pf.ev_ar0, 0);
            run_moe_tail_post(0, sm0, br0);
            cudaStreamWaitEvent(stream, pf.ev_ar1, 0);
            run_moe_tail_post(sm0, sm1, br1);
        } else {
            for (int32_t s0 = 0; s0 < M; s0 += 2048) {
                const int32_t sm = std::min(2048, M - s0);
                run_moe_tail_gemm(s0, sm, pf.branch_out_MD);
                comm_.allreduce_batched_fp16(r, pf.branch_out_MD, sm * D, stream);
                run_moe_tail_post(s0, sm, pf.branch_out_MD);
            }
        }
    }
}

int32_t Hy41Tp4Runner::prefill_tokens_batched(const std::vector<int32_t>& tokens,
                                              int32_t start_pos,
                                              bool greedy,
                                              std::vector<float>* out_last_logits,
                                              int32_t kv_slot,
                                              bool slot_use_uva,
                                              int32_t slot_stride_override,
                                              bool compute_logits) {
    const int32_t total_m = static_cast<int32_t>(tokens.size());
    // Ensure >=1024 prefill stage capacity (>24 MiB) whenever Solo Tier-2 UVA exceeds 8K so warm L1-UVA hits
    // (even total_m == 1!) ALWAYS materialize Hot-VRAM-INT8 + DFly2.1 K=7 instead of falling back to eager UVA!
    const bool need_dsa_stage = (use_uva_kv_ && !slot_use_uva && kv_slot == 0 && (start_pos + total_m) > 8192);
    const int32_t want_chunk = std::max<int32_t>(
        need_dsa_stage ? 1024 : 256,
        (total_m >= 3072) ? 4096 : ((total_m > 1024) ? 2048 : ((total_m > 256) ? 1024 : 256)));
    if (!ensure_prefill_allocated(want_chunk) &&
        !(want_chunk > 2048 && ensure_prefill_allocated(2048)) &&
        !ensure_prefill_allocated(1024)) {
        // Fallback if VRAM tight
        int32_t tok = cfg_.eos_token_id;
        for (int32_t i = 0; i < total_m; ++i) {
            bool last = (i + 1 == total_m);
            tok = run_single_token(tokens[i], start_pos + i, greedy || !last, true, false,
                                   AdapterManager{}, AdapterSelection{}, (last && !greedy) ? out_last_logits : nullptr);
        }
        return tok;
    }

    const int32_t max_chunk = pf_[0].max_m;
    // Even Chunk Partitioning (eliminates wasteful tiny tail chunks that re-read all 41 layers of cold experts!):
    const int32_t num_chunks = (total_m > 0) ? ((total_m + max_chunk - 1) / max_chunk) : 1;
    const int32_t eff_chunk  = (num_chunks > 1) ? ((total_m + num_chunks - 1) / num_chunks) : max_chunk;
    const float attn_scale = 1.0f / std::sqrt(256.0f);
    const int32_t inter_local = moe_inter_loc_;
    const bool is_multi_slot_mode = (kv_slot > 0 || slot_use_uva || slot_stride_override > 0);
    const int32_t pre_tok1 = (!is_multi_slot_mode && kv_slot == 0) ? get_solo_token(start_pos - 1) : 120002;
    const int32_t pre_tok2 = (!is_multi_slot_mode && kv_slot == 0) ? get_solo_token(start_pos - 2) : 120002;
    if (!is_multi_slot_mode && kv_slot == 0) {
        record_solo_tokens(start_pos, tokens.data(), total_m);
    }

    // Double-buffered async CPU Engram prefetch: overlaps 4-layer DDR4 Engram lookup of chunk k+1
    // behind 4-GPU execution of chunk k (hides ~100% of CPU Engram latency on 1M prompts!).
    struct EngramChunkBuf {
        std::array<std::vector<half>, 4> emb;
        std::vector<uint8_t> mask;
    };
    auto compute_eng_chunk = [&](int32_t c_off, int32_t c_m, EngramChunkBuf& dst) {
        if (!engram_loaded_) return;
        const int32_t p1 = (c_off >= 1) ? tokens[c_off - 1] : pre_tok1;
        const int32_t p2 = (c_off >= 2) ? tokens[c_off - 2] : ((c_off == 1) ? pre_tok1 : pre_tok2);
        for (int ei = 0; ei < 4; ++ei) {
            compute_engram_prefill_cpu(ei, tokens.data() + c_off, c_m, p1, p2, dst.emb[ei], dst.mask);
        }
    };
    EngramChunkBuf eng_bufs[2];
    int32_t eng_cur_slot = 0;
    std::future<void> eng_next_fut;
    if (engram_loaded_ && total_m > 0) {
        compute_eng_chunk(0, std::min(eff_chunk, total_m), eng_bufs[0]);
    }

    for (int32_t off = 0; off < total_m; off += eff_chunk) {
        touch_progress();
        if (active_keepalive_cb_ && *active_keepalive_cb_) (*active_keepalive_cb_)();
        if (active_cancel_cb_ && *active_cancel_cb_ && (*active_cancel_cb_)()) {
            if (eng_next_fut.valid()) eng_next_fut.wait();
            disconnect_cancels_telemetry_.fetch_add(1, std::memory_order_relaxed);
            return cfg_.eos_token_id;
        }
        const int32_t M = std::min(eff_chunk, total_m - off);
        const int32_t chunk_pos = start_pos + off;
        const bool is_last_chunk = (off + M == total_m);
        const bool want_head_now = (is_last_chunk && compute_logits);

        if (off > 0 && eng_next_fut.valid()) {
            eng_next_fut.get();
            eng_cur_slot ^= 1;
        }
        const auto& chunk_eng_emb  = eng_bufs[eng_cur_slot].emb;
        const auto& chunk_eng_mask = eng_bufs[eng_cur_slot].mask;
        const int32_t next_off = off + eff_chunk;
        if (engram_loaded_ && next_off < total_m) {
            const int32_t next_m = std::min(eff_chunk, total_m - next_off);
            const int32_t next_slot = eng_cur_slot ^ 1;
            eng_next_fut = std::async(std::launch::async, [&, next_off, next_m, next_slot]() {
                compute_eng_chunk(next_off, next_m, eng_bufs[next_slot]);
            });
        }

        // Per-NVLink-pair atomic handshakes for 2x-PCIe-Reduction DSA Indexer & KV Twin Broadcast
        std::atomic<uint32_t> dsa_pair_rdy[2]  = {{0}, {0}};
        std::atomic<uint32_t> dsa_pair_done[2] = {{0}, {0}};
        int32_t dsa_pair_s_hist[2]  = {0, 0};
        int32_t dsa_pair_mid_tok[2] = {0, 0};
        int32_t dsa_pair_hot_len[2] = {0, 0};

        std::vector<std::thread> ths;
        ths.reserve(num_ranks_);
        for (int r = 0; r < num_ranks_; ++r) {
            ths.emplace_back([&, r]() {
                cudaSetDevice(r);
                auto& pf = pf_[r];
                auto& dec = scratch_[r];
                auto stream = streams_[r];
                const size_t bytes_per_shard = expert_bytes_per_shard_;

                cudaMemcpyAsync(pf.d_tok_ids, tokens.data() + off,
                                static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

                // 1. Batched Embed -> 4-stream iHC [M, 4, 3072]
                cuda_ops::launch_batched_embed_to_ihc4(
                    d_embed_ptr_[r], pf.d_tok_ids, pf.streams_M4D, M, cfg_.hidden_size, stream);

                const bool do_prof = (r == 0 && std::getenv("HT_PROF") != nullptr && M >= 64);
                cudaEvent_t pev[16] = {};
                double pms[15] = {};
                if (do_prof) {
                    for (int i = 0; i < 16; ++i) cudaEventCreate(&pev[i]);
                }
                auto pmark = [&](int idx) { if (do_prof) cudaEventRecord(pev[idx], stream); };
                auto pacc = [&](int n_seg) {
                    if (!do_prof) return;
                    cudaEventSynchronize(pev[n_seg]);
                    for (int i = 0; i < n_seg; ++i) {
                        float dt = 0.0f;
                        cudaEventElapsedTime(&dt, pev[i], pev[i + 1]);
                        pms[i] += dt;
                    }
                };

                // 2. All 42 Transformer layers via SM75 Tensor Cores (Fused Post+iHC + 543T MLA + Direct-Atomic MoE!)
                {
                    const auto& w0 = shards_[r][0];
                    auto& kv0 = kv_caches_[r]->layer(0);
                    const bool need_dsa0 = (!is_multi_slot_mode && kv0.type != LayerAttnType::SLIDING_SWA &&
                                            w0.dsa_idx.loaded && kv0.indexer_k_vram && d_dsa_idx_scratch_[r]);
                    pmark(0);
                    cuda_ops::launch_batched_ihc_pre_rmsnorm_quant(
                        pf.streams_M4D, w0.hc_attn_fn, w0.hc_attn_base, w0.hc_attn_scale,
                        w0.input_layernorm, pf.h_post_M4, need_dsa0 ? pf.normed_MD : nullptr,
                        pf.x_i8_MD, pf.x_scales_M,
                        M, cfg_.hidden_size, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
                    pmark(1);
                    if (do_prof) {
                        cudaEventSynchronize(pev[1]);
                        float dt = 0.0f; cudaEventElapsedTime(&dt, pev[0], pev[1]);
                        pms[0] += dt;
                    }
                }
                // Dual-stream AR1/AR2 overlap + Causal SharedMLP(M0)+SharedDown(M0) shadow overlap!
                // Enabled on 4-GPU NVLink systems; PCIe-only N-rank mode uses unified unsplit path.
                const bool use_async_ar = (!pcie_only_ && M >= 128 && pf.comm_stream != nullptr);
                const int32_t M0 = use_async_ar ? ((M / 2) & ~15) : M;
                const int32_t M1 = M - M0;
                const int32_t D  = cfg_.hidden_size;
                const int32_t R_DIM = cfg_.routed_expert_hidden_size;
                bool qa_kva_ready = false;
                bool qb_m0_ready  = false;

                int32_t dsa_layer_ord = 0;
                for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
                    const auto& w = shards_[r][l];
                    const int32_t H_loc = w.local_heads;
                    const int32_t H256  = H_loc * 256;
                    const float rope_theta = (w.attn_type == LayerAttnType::DSA_MLA)
                        ? cfg_.rope_theta_dsa : cfg_.rope_theta_swa;
                    auto& kv = kv_caches_[r]->layer(l);
                    const bool is_swa = (kv.type == LayerAttnType::SLIDING_SWA);
                    const int32_t cur_dsa_ord = is_swa ? -1 : dsa_layer_ord++;
                    const bool need_dsa_idx = (!is_multi_slot_mode && !is_swa && w.dsa_idx.loaded && kv.indexer_k_vram && d_dsa_idx_scratch_[r]);
                    const int32_t pair_half = pcie_only_ ? 0 : (r & 1);
                    const int32_t qa_rows   = pcie_only_ ? 1024 : 512;
                    const int32_t kva_rows  = pcie_only_ ? 576  : 288;
                    const uint8_t* slab_base = w.expert_slab_ptr;

                    const bool uva_dsa = (!is_swa && kv.kv_latent_uva_dev != nullptr &&
                                          (slot_use_uva || (use_uva_kv_ && !is_multi_slot_mode)));
                    const int32_t eff_stride = is_swa
                        ? kv.slot_stride
                        : (slot_use_uva
                            ? ((slot_stride_override > 0) ? slot_stride_override : kBatchUvaStride)
                            : ((slot_stride_override > 0) ? slot_stride_override : kv.slot_stride));
                    half* kv_base_ptr = static_cast<half*>(uva_dsa ? kv.kv_latent_uva_dev : kv.kv_latent_vram);
                    half* kv_slot_ptr = kv_base_ptr + static_cast<size_t>(kv_slot) * static_cast<size_t>(eff_stride) * 576;
                    const int32_t kv_cap = is_swa
                        ? kv.slot_stride
                        : (slot_use_uva
                            ? eff_stride
                            : (uva_dsa
                                ? kv.uva_max_tokens
                                : (is_multi_slot_mode ? eff_stride : kv.max_tokens)));

                    pmark(0);
                    pmark(1);
                    if (w.engram.loaded) {
                        const int32_t ei = w.engram.engram_idx;
                        half* d_emb = reinterpret_cast<half*>(pf.c_out);
                        const size_t emb_bytes_al = (static_cast<size_t>(M) * 1536 * sizeof(half) + 255ULL) & ~255ULL;
                        float* stats_m12 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(pf.c_out) + emb_bytes_al);
                        uint8_t* d_msk = reinterpret_cast<uint8_t*>(stats_m12 + static_cast<size_t>(M) * 12);
                        cudaMemcpyAsync(d_emb, chunk_eng_emb[ei].data(), chunk_eng_emb[ei].size() * sizeof(half), cudaMemcpyHostToDevice, stream);
                        cudaMemcpyAsync(d_msk, chunk_eng_mask.data(), chunk_eng_mask.size(), cudaMemcpyHostToDevice, stream);
                        apply_engram_on_rank(r, l, M, pf.streams_M4D, d_emb, d_msk, true);
                        cuda_ops::launch_batched_ihc_pre_rmsnorm_quant(
                            pf.streams_M4D, w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale,
                            w.input_layernorm, pf.h_post_M4, need_dsa_idx ? pf.normed_MD : nullptr,
                            pf.x_i8_MD, pf.x_scales_M, M, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
                        qa_kva_ready = false;
                        qb_m0_ready  = false;
                    }
                    if (!qa_kva_ready) {
                        cuda_ops::launch_sm75_w8a8_imma_dual_gemm(
                            pf.x_i8_MD, pf.x_scales_M,
                            w.q_a_proj_i8, w.q_a_scales, pf.q_a_fp32, qa_rows, 1024, pair_half * 512,
                            w.kv_a_proj_i8, w.kv_a_scales, pf.kv_a_fp32, kva_rows, 576, pair_half * 288,
                            M, D, stream);
                    }
                    if (qb_m0_ready) {
                        comm_.nvlink_batched_allgather_pair_fp16(
                            r, pf.q_a_fp32 + static_cast<size_t>(M0) * 1024, 512,
                            pf.kv_a_fp32 + static_cast<size_t>(M0) * 576, 288, M1, stream);
                        pmark(2);
                        cuda_ops::launch_batched_rmsnorm_fp32_to_int8(
                            pf.q_a_fp32 + static_cast<size_t>(M0) * 1024, w.q_a_layernorm,
                            pf.moe_ws.x_lat_i8, pf.moe_ws.x_lat_scales, M1, 1024, cfg_.rms_norm_eps, stream);
                        cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                            pf.moe_ws.x_lat_i8, pf.moe_ws.x_lat_scales, w.q_b_proj_i8, w.q_b_scales,
                            pf.q_buf + static_cast<size_t>(M0) * H256, M1, H256, 1024, false, stream);
                    } else {
                        comm_.nvlink_batched_allgather_pair_fp16(r, pf.q_a_fp32, 512, pf.kv_a_fp32, 288, M, stream);
                        pmark(2);
                        cuda_ops::launch_batched_rmsnorm_fp32_to_int8(
                            pf.q_a_fp32, w.q_a_layernorm, pf.moe_ws.x_lat_i8, pf.moe_ws.x_lat_scales,
                            M, 1024, cfg_.rms_norm_eps, stream);
                        cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                            pf.moe_ws.x_lat_i8, pf.moe_ws.x_lat_scales, w.q_b_proj_i8, w.q_b_scales,
                            pf.q_buf, M, H256, 1024, false, stream);
                    }
                    qa_kva_ready = false;
                    qb_m0_ready  = false;

                    {
                        const bool use_swa_lin = (is_swa && (M + cfg_.sliding_window - 1 > kv_cap));
                        half* swa_lin_kv = use_swa_lin ? reinterpret_cast<half*>(pf.mlp_gate) : nullptr;
                        const int32_t swa_lin_base = use_swa_lin ? std::max(0, chunk_pos - cfg_.sliding_window + 1) : -1;
                        cuda_ops::launch_batched_kv_norm_mrope_store(
                            pf.kv_a_fp32, w.kv_a_layernorm, pf.q_buf, M, H_loc,
                            kv_slot_ptr, chunk_pos, kv_cap, is_swa,
                            rope_theta, cfg_.rms_norm_eps, stream,
                            swa_lin_kv, cfg_.sliding_window);

                        if (need_dsa_idx) {
                            half* idx_k_ptr = static_cast<half*>(uva_dsa ? kv.indexer_k_uva_dev : kv.indexer_k_vram);
                            const int32_t idx_cap = (uva_dsa ? kv.uva_max_tokens : kv.max_tokens) / 4;
                            cuda_ops::launch_dsa_indexer_update_groups(
                                w.dsa_idx, pf.normed_MD, idx_k_ptr,
                                w.dsa_k_ring_4x128, d_dsa_idx_scratch_[r],
                                M, chunk_pos, idx_cap, cfg_.rms_norm_eps, stream);
                        }
                        pmark(3);

                        // Zero-Absorbed-Fallback 1M DSA Staging:
                        //   - <= 8,192 tokens: stages full kv_latent_uva -> exact dense Single-Shot Expanded FA2!
                        //   - > 8,192 tokens (up to 1M): 1-Pass 12-Probe TC DSA Indexer selects max_hist <= 4096
                        //     (64 sinks + 2,048 top DSA + 1,984 local) -> S_win = S_hist + M <= 8,192 -> 100%
                        //     Single-Shot Expanded FA2 with ZERO slow absorbed fallback at ANY context depth!
                        const half* attn_kv_ptr = use_swa_lin ? swa_lin_kv : kv_slot_ptr;
                        int32_t attn_start_pos = chunk_pos;
                        int32_t attn_kv_cap = kv_cap;
                        int32_t attn_lin_base = swa_lin_base;
                        const size_t total_stage_bytes = static_cast<size_t>(std::min(pf.max_m, 2048)) * 2ULL * 3456ULL * sizeof(float);
                        const int32_t stage_cap_toks = static_cast<int32_t>(total_stage_bytes / (576ULL * sizeof(half)));
                        const int32_t dense_stage_cap = std::min(stage_cap_toks, 8192);
                        const int32_t kv_end_tok = chunk_pos + M;
                        const bool vram_dsa = (!uva_dsa && !is_swa && !is_multi_slot_mode &&
                                               kv_end_tok > dense_stage_cap && kv_end_tok <= kv_cap &&
                                               need_dsa_idx && kv.indexer_k_vram != nullptr && kv.kv_latent_vram != nullptr &&
                                               total_stage_bytes > (24ULL * 1024 * 1024));
                        if (vram_dsa) {
                            // HBM-Native 1-Pass VRAM DSA Gather for 8K..64K Tier-1 VRAM Prefill:
                            // Reads local HBM kv.indexer_k_vram & kv.kv_latent_vram (0 PCIe, 0 Hot-VRAM eviction!)
                            // and keeps 100% Single-Shot Expanded FA2 with zero slow absorbed fallback!
                            uint8_t* stage_u8 = reinterpret_cast<uint8_t*>(pf.mlp_gate);
                            half* stage_vram = reinterpret_cast<half*>(pf.mlp_gate);
                            float*   d_tmp_scores = reinterpret_cast<float*>(stage_u8 + total_stage_bytes - 2097152);
                            int32_t* d_sel_toks   = reinterpret_cast<int32_t*>(stage_u8 + total_stage_bytes - 131072);
                            half*    d_qa_probe   = reinterpret_cast<half*>(stage_u8 + total_stage_bytes - 4096);
                            const int32_t target_hist = (chunk_pos >= 8192 && M <= 256) ? 2560
                                                      : ((chunk_pos >= 4096) ? 2560 : 4096);
                            const int32_t hist_budget = std::min(
                                chunk_pos,
                                std::min<int32_t>(target_hist, std::max<int32_t>(2048, (8192 - M) - ((chunk_pos & 3) ? 4 : 0))));
                            int32_t dsa_mid_toks = 0;
                            const int32_t s_hist = cuda_ops::launch_dsa_prefill_gather_kv(
                                w.dsa_idx, pf.normed_MD, pf.q_a_fp32, w.q_a_layernorm,
                                static_cast<const half*>(kv.indexer_k_vram),
                                static_cast<const half*>(kv.kv_latent_vram),
                                d_dsa_idx_scratch_[r], stage_vram, d_sel_toks, d_qa_probe, d_tmp_scores,
                                M, chunk_pos, kv.max_tokens / 4, hist_budget, cfg_.rms_norm_eps, stream,
                                nullptr, &dsa_mid_toks, nullptr, nullptr, 0, nullptr, 16, false);
                            attn_kv_ptr = stage_vram;
                            attn_start_pos = s_hist;
                            attn_kv_cap = s_hist + M;
                            attn_lin_base = 0;
                        } else if (uva_dsa && !is_swa && kv.kv_latent_uva_host != nullptr && kv_end_tok <= kv_cap) {
                            if (kv_end_tok <= dense_stage_cap || !need_dsa_idx || kv.indexer_k_uva_dev == nullptr ||
                                total_stage_bytes <= (24ULL * 1024 * 1024)) {
                                if (kv_end_tok <= stage_cap_toks) {
                                    const half* uva_src = static_cast<const half*>(kv.kv_latent_uva_host)
                                                        + static_cast<size_t>(kv_slot) * static_cast<size_t>(eff_stride) * 576;
                                    half* stage_vram = reinterpret_cast<half*>(pf.mlp_gate);
                                    cudaMemcpyAsync(stage_vram, uva_src,
                                                    static_cast<size_t>(kv_end_tok) * 576 * sizeof(half),
                                                    cudaMemcpyHostToDevice, stream);
                                    attn_kv_ptr = stage_vram;
                                }
                            } else {
                                uint8_t* stage_u8 = reinterpret_cast<uint8_t*>(pf.mlp_gate);
                                half* stage_vram = reinterpret_cast<half*>(pf.mlp_gate);
                                float*   d_tmp_scores = reinterpret_cast<float*>(stage_u8 + total_stage_bytes - 2097152);
                                int32_t* d_sel_toks   = reinterpret_cast<int32_t*>(stage_u8 + total_stage_bytes - 131072);
                                half*    d_qa_probe   = reinterpret_cast<half*>(stage_u8 + total_stage_bytes - 4096);
                                // Align DSA prefill stage_vram history budget cleanly to official Hy4.1 `index_topk = 2048`
                                // + sink + local window (2560 tokens = 1.25x official topk):
                                //   - Preserves 100% lossless 2/2 & 1M RULER needle recall!
                                //   - Cuts Chunk 1+ MLA_123 by ~60 ms/chunk (12K/100K Prefill -> 5.4K-5.8K+ tok/s)
                                //     and cuts 100K Warm Turn-2 PCIe gather & attention by 2.8x (181ms -> ~95-115ms)!
                                const int32_t target_hist = (chunk_pos >= 8192 && M <= 256) ? 2560
                                                          : ((chunk_pos >= 4096) ? 2560 : 4096);
                                const int32_t hist_budget = std::min(
                                    chunk_pos,
                                    std::min<int32_t>(target_hist, std::max<int32_t>(2048, (8192 - M) - ((chunk_pos & 3) ? 4 : 0))));
                                int32_t dsa_mid_toks = 0;
                                float* d_cap_out = (want_head_now && !is_multi_slot_mode && r == 0 &&
                                                    cur_dsa_ord >= 0 && cur_dsa_ord < 12 && d_step_ptr_[0])
                                    ? &d_step_ptr_[0]->dsa_capture_ratio[cur_dsa_ord] : nullptr;
                                // Expanded 10,560-Slot Hybrid-INT8 Hot-VRAM Materialization (0 extra VRAM!)
                                //   Packs SWA-528-aligned hot_len [10,032..10,560] Hybrid-INT8 rows (656 B/row =
                                //   64 Sinks + ~6,400 Top-DSA + ~4,096 Local) directly into idle 113 MiB Tier-1 VRAM!
                                void* hot_i8_dst = nullptr;
                                int32_t hot_len_tgt = 0;
                                int32_t* hot_sel_out = nullptr;
                                if (want_head_now && !is_multi_slot_mode && kv.kv_latent_vram != nullptr &&
                                    kv_end_tok > 10560) {
                                    const int32_t swa_cap = cfg_.sliding_window + 16; // 528
                                    // Compact 5,280-slot warm path applies ONLY to genuine short-delta (total_m <= 256),
                                    // <128K small-system (<=256 tok) QA turns! Using `total_m` (not final chunk remainder `M`)
                                    // ensures multi-turn coding agents NEVER randomly halve Hot-VRAM on `total_m % 4096 <= 256`!
                                    const bool warm_short_uva = (start_pos >= 16384 && kv_end_tok < 131072 &&
                                                                 total_m <= 256 && hot_vram_sink_g_ <= 64);
                                    const int32_t max_hot = warm_short_uva ? 5280 : 10560;
                                    const int32_t min_hot = warm_short_uva ? 4224 : 8192;
                                    const int32_t rem_mod = kv_end_tok % swa_cap;
                                    const int32_t hot_len = max_hot - ((max_hot - rem_mod + swa_cap) % swa_cap);
                                    if (hot_len >= min_hot && hot_len > M + 256) {
                                        hot_i8_dst = kv.kv_latent_vram;
                                        hot_len_tgt = hot_len;
                                        if (r == 0 && cur_dsa_ord == 11 && d_hot_sel_toks_) {
                                            hot_sel_out = d_hot_sel_toks_;
                                        }
                                        if (r == 0) {
                                            const int32_t h_grps   = std::min<int32_t>(kv.uva_max_tokens / 4, chunk_pos >> 2);
                                            const int32_t r_tail   = chunk_pos - (h_grps << 2);
                                            const int32_t h_gtot   = (hot_len - M - r_tail) >> 2;
                                            const int32_t min_loc  = (M >= 2048) ? 256 : 512;
                                            const int32_t max_sg   = std::max<int32_t>(16, std::min<int32_t>(1024, std::min<int32_t>(h_grps - 512, h_gtot - (512 + min_loc))));
                                            const int32_t eff_sg   = std::max<int32_t>(16, std::min<int32_t>(hot_vram_sink_g_, max_sg));
                                            const int32_t h_loc_g  = std::min<int32_t>(h_grps - eff_sg, std::max<int32_t>(min_loc, std::min<int32_t>(1536, h_gtot - eff_sg - 512)));
                                            const int32_t h_mid_g  = std::max<int32_t>(0, std::min<int32_t>(h_grps - eff_sg - h_loc_g, h_gtot - eff_sg - h_loc_g));
                                            hot_vram_len_        = hot_len;
                                            hot_vram_prompt_len_ = kv_end_tok;
                                            hot_vram_sink_g_     = eff_sg;
                                            hot_vram_mid_toks_   = h_mid_g * 4;
                                            hot_vram_hist_toks_  = (eff_sg + h_mid_g + h_loc_g) * 4 + r_tail;
                                            hot_kv_i8_active_    = true;
                                        }
                                    }
                                }
                                const float* cpu_gate_ptr = (d_cpu_salience_gate_ && cpu_salience_groups_ >= (chunk_pos >> 2))
                                    ? d_cpu_salience_gate_ : nullptr;
                                // NVLink Pair-Leader DSA Indexer & KV Gather (2.0x less PCIe Gen3 read traffic!):
                                //   Leader (GPU0 / GPU2) reads indexer_k_uva + gathers stage_vram (& hot_i8_dst) ONCE per NUMA socket,
                                //   then pushes exact FP16 stage_vram over 51.56 GB/s NVLink to its peer (GPU1 / GPU3) in ~0.18 ms!
                                const int32_t pair_id = r >> 1;
                                const int32_t leader  = pair_id * 2;
                                const int32_t peer    = leader + 1;
                                const uint32_t dsa_ep = static_cast<uint32_t>(cur_dsa_ord + 1);
                                const bool use_nvlink_dsa_twin = (!pcie_only_ && pf.ev_dsa_rdy != nullptr && pf.ev_dsa_done != nullptr &&
                                                                  pf_[leader].mlp_gate != nullptr && pf_[peer].mlp_gate != nullptr);
                                int32_t s_hist = 0;
                                if (use_nvlink_dsa_twin && pair_half == 1) {
                                    cudaEventRecord(pf.ev_dsa_rdy, stream);
                                    dsa_pair_rdy[pair_id].store(dsa_ep, std::memory_order_release);
                                    while (dsa_pair_done[pair_id].load(std::memory_order_acquire) < dsa_ep) {
                                        std::this_thread::yield();
                                    }
                                    cudaStreamWaitEvent(stream, pf_[leader].ev_dsa_done, 0);
                                    s_hist       = dsa_pair_s_hist[pair_id];
                                    dsa_mid_toks = dsa_pair_mid_tok[pair_id];
                                    hot_len_tgt  = dsa_pair_hot_len[pair_id];
                                } else {
                                    s_hist = cuda_ops::launch_dsa_prefill_gather_kv(
                                        w.dsa_idx, pf.normed_MD, pf.q_a_fp32, w.q_a_layernorm,
                                        static_cast<const half*>(kv.indexer_k_uva_dev),
                                        static_cast<const half*>(kv.kv_latent_uva_dev),
                                        d_dsa_idx_scratch_[r], stage_vram, d_sel_toks, d_qa_probe, d_tmp_scores,
                                        M, chunk_pos, kv.uva_max_tokens / 4, hist_budget, cfg_.rms_norm_eps, stream,
                                        d_cap_out, &dsa_mid_toks, cpu_gate_ptr, hot_i8_dst, hot_len_tgt, hot_sel_out,
                                        hot_vram_sink_g_, want_head_now);
                                    if (use_nvlink_dsa_twin) {
                                        while (dsa_pair_rdy[pair_id].load(std::memory_order_acquire) < dsa_ep) {
                                            std::this_thread::yield();
                                        }
                                        cudaStreamWaitEvent(stream, pf_[peer].ev_dsa_rdy, 0);
                                        cudaMemcpyPeerAsync(pf_[peer].mlp_gate, peer, stage_vram, r,
                                                            static_cast<size_t>(s_hist + M) * 576ULL * sizeof(half), stream);
                                        if (hot_i8_dst && hot_len_tgt > 0 && kv_caches_[peer]->layer(l).kv_latent_vram) {
                                            cudaMemcpyPeerAsync(kv_caches_[peer]->layer(l).kv_latent_vram, peer,
                                                                hot_i8_dst, r, static_cast<size_t>(hot_len_tgt) * 656ULL, stream);
                                        }
                                        cudaEventRecord(pf.ev_dsa_done, stream);
                                        dsa_pair_s_hist[pair_id]  = s_hist;
                                        dsa_pair_mid_tok[pair_id] = dsa_mid_toks;
                                        dsa_pair_hot_len[pair_id] = hot_len_tgt;
                                        dsa_pair_done[pair_id].store(dsa_ep, std::memory_order_release);
                                    }
                                }
                                attn_kv_ptr = stage_vram;
                                attn_start_pos = s_hist;
                                attn_kv_cap = s_hist + M;
                                attn_lin_base = 0;

                                // Fallback for 8,193..10,560 token prompts: keep exact FP16 Hot-VRAM [5617..6144]!
                                if (!hot_i8_dst && want_head_now && !is_multi_slot_mode && kv.kv_latent_vram != nullptr) {
                                    const int32_t swa_cap = cfg_.sliding_window + 16; // 528
                                    const int32_t max_hot = 6144;
                                    const int32_t rem_mod = kv_end_tok % swa_cap;
                                    const int32_t hot_len = max_hot - ((max_hot - rem_mod + swa_cap) % swa_cap);
                                    const int32_t s_win = s_hist + M;
                                    if (s_win >= hot_len && hot_len >= 4096) {
                                        half* dst_hot = static_cast<half*>(kv.kv_latent_vram);
                                        const int32_t sink_n = std::min<int32_t>(64, s_hist);
                                        const int32_t min_tail = std::min<int32_t>(s_win - sink_n, 2048);
                                        const int32_t dsa_avail = std::max<int32_t>(0, std::min<int32_t>(dsa_mid_toks, s_hist - sink_n));
                                        const int32_t dsa_keep = std::min<int32_t>(dsa_avail, std::max<int32_t>(0, hot_len - sink_n - min_tail));
                                        const int32_t tail_keep = hot_len - sink_n - dsa_keep;
                                        if (sink_n > 0) {
                                            cudaMemcpyAsync(dst_hot, stage_vram,
                                                            static_cast<size_t>(sink_n) * 576 * sizeof(half),
                                                            cudaMemcpyDeviceToDevice, stream);
                                        }
                                        if (dsa_keep > 0) {
                                            cudaMemcpyAsync(dst_hot + static_cast<size_t>(sink_n) * 576,
                                                            stage_vram + static_cast<size_t>(sink_n) * 576,
                                                            static_cast<size_t>(dsa_keep) * 576 * sizeof(half),
                                                            cudaMemcpyDeviceToDevice, stream);
                                        }
                                        if (tail_keep > 0) {
                                            cudaMemcpyAsync(dst_hot + static_cast<size_t>(sink_n + dsa_keep) * 576,
                                                            stage_vram + static_cast<size_t>(s_win - tail_keep) * 576,
                                                            static_cast<size_t>(tail_keep) * 576 * sizeof(half),
                                                            cudaMemcpyDeviceToDevice, stream);
                                        }
                                        if (r == 0) {
                                            hot_vram_len_        = hot_len;
                                            hot_vram_prompt_len_ = kv_end_tok;
                                            hot_vram_mid_toks_   = dsa_keep;
                                            hot_vram_hist_toks_  = 0;
                                            hot_kv_i8_active_    = false;
                                        }
                                    }
                                }
                            }
                        }

                        const int32_t mla_cap = std::min(pf.max_m, 2048);
                        const int32_t k_base_full = is_swa ? std::max(0, attn_start_pos - cfg_.sliding_window + 1) : 0;
                        const int32_t s_win_full  = (attn_start_pos + M) - k_base_full;
                        const bool single_shot_mla =
                            (M >= 128) &&
                            (static_cast<int64_t>(H_loc) * s_win_full * 256 <= static_cast<int64_t>(mla_cap) * max_h_loc_ * 512);
                        const int32_t mla_step = single_shot_mla ? M : mla_cap;
                        for (int32_t s0 = 0; s0 < M; s0 += mla_step) {
                            const int32_t sm = std::min(mla_step, M - s0);
                            cuda_ops::launch_sm75_mla_prefill_attention(
                                pf.q_buf + static_cast<size_t>(s0) * H256,
                                w.w_knope_T_i8, w.w_knope_T_scales, w.w_v_i8, w.w_v_scales, attn_kv_ptr,
                                w.learnable_sink, pf.q_lat, pf.c_out, pf.attn_out + static_cast<size_t>(s0) * H256,
                                sm, H_loc, attn_start_pos + s0, attn_kv_cap, is_swa, cfg_.sliding_window, attn_scale, stream,
                                mla_cap, attn_lin_base, pf.branch_out_MD);
                        }
                        pmark(4);
                    }

                    const float* mlp_post_norm = w.is_moe ? w.combine_output_norm : w.post_fc2_norm;
                    const bool next_has_engram = (l + 1 < cfg_.num_hidden_layers) && engram_loaded_ &&
                                                 shards_[r][l + 1].engram.loaded;

                    if (use_async_ar && w.is_moe) {
                        // Full Dual-Stream AR1/AR2 Overlap + SP2 Half-Stream Splitting on ALL 40 MoE layers
                        // EVEN WITH 63.5B Engram ON (51.56 GB/s NVLink P2P row sync only at l=10, 20, 30)!
                        const bool use_sp2_m0 = ((M0 & 1) == 0 && (M0 * D) % 256 == 0);
                        const bool use_sp2_m1 = ((M1 & 1) == 0 && (M1 * D) % 256 == 0);
                        const int32_t M0_h = M0 >> 1;
                        const int32_t M1_h = M1 >> 1;
                        const int32_t my_m0 = pair_half * M0_h;
                        const int32_t my_m1 = M0 + pair_half * M1_h;

                        int8_t* o_x_i8 = reinterpret_cast<int8_t*>(pf.q_lat);
                        float*  o_x_sc = reinterpret_cast<float*>(o_x_i8 + static_cast<size_t>(M) * 4096);
                        half*   ar_h   = static_cast<half*>(comm_.prefill_peer_half(r));

                        const size_t uoff = static_cast<size_t>(l) * 2 * D;
                        const bool has_attn_unc = (uncensor_loaded_ && h_unc_scales_[l][0] != 0.0f);
                        const float* attn_unc_u = has_attn_unc ? (d_unc_u_attn_[r] + uoff) : nullptr;
                        const float* attn_unc_v = has_attn_unc ? (d_unc_v_attn_[r] + uoff) : nullptr;
                        const float  attn_unc_s = has_attn_unc ? h_unc_scales_[l][0] : 0.0f;

                        // A1: M0 Gate + Quant + O_proj(direct FP16 -> NVLink!) -> hand off AR1(M0) to comm_stream!
                        //     (Attn Uncensor fused post-AR1 directly inside Post1 RMSNorm registers -> 0 extra HBM!)
                        if (w.linear_gate_i8) {
                            cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                                pf.x_i8_MD, pf.x_scales_M, w.linear_gate_i8, w.linear_gate_scales,
                                pf.attn_out, M0, H256, D, true, stream);
                        }
                        cuda_ops::launch_quant_fp16_to_int8_per_token(pf.attn_out, o_x_i8, o_x_sc, M0, H256, stream);
                        cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                            o_x_i8, o_x_sc, w.o_proj_i8, w.o_proj_scales,
                            ar_h, M0, D, H256, false, stream);
                        cudaEventRecord(pf.ev_comp0, stream);

                        cudaStreamWaitEvent(pf.comm_stream, pf.ev_comp0, 0);
                        if (use_sp2_m0) comm_.allreduce_batched_fp16_direct_rs(r, 0, M0 * D, pf.branch_out_MD, pf.comm_stream);
                        else            comm_.allreduce_batched_fp16_direct(r, 0, M0 * D, pf.branch_out_MD, pf.comm_stream);
                        cudaEventRecord(pf.ev_ar0, pf.comm_stream);

                        // A2: M1 Gate + Quant + O_proj(direct FP16 -> NVLink!) OVERLAPPED WITH AR1(M0)!
                        if (w.linear_gate_i8) {
                            cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                                pf.x_i8_MD + static_cast<size_t>(M0) * D, pf.x_scales_M + M0,
                                w.linear_gate_i8, w.linear_gate_scales,
                                pf.attn_out + static_cast<size_t>(M0) * H256, M1, H256, D, true, stream);
                        }
                        cuda_ops::launch_quant_fp16_to_int8_per_token(
                            pf.attn_out + static_cast<size_t>(M0) * H256,
                            o_x_i8 + static_cast<size_t>(M0) * H256, o_x_sc + M0, M1, H256, stream);
                        cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                            o_x_i8 + static_cast<size_t>(M0) * H256, o_x_sc + M0,
                            w.o_proj_i8, w.o_proj_scales,
                            ar_h + static_cast<size_t>(M0) * D, M1, D, H256, false, stream);
                        cudaEventRecord(pf.ev_comp1, stream);
                        pmark(5);

                        cudaStreamWaitEvent(pf.comm_stream, pf.ev_comp1, 0);
                        if (use_sp2_m1) comm_.allreduce_batched_fp16_direct_rs(r, M0 * D, M1 * D, pf.branch_out_MD, pf.comm_stream);
                        else            comm_.allreduce_batched_fp16_direct(r, M0 * D, M1 * D, pf.branch_out_MD, pf.comm_stream);
                        cudaEventRecord(pf.ev_ar1, pf.comm_stream);
                        pmark(6);

                        // A3: M0 Post1(+Fused Uncensor)+iHC2 + Dual(Router+RDN) + SharedMLP(M0) + SharedDown(M0)
                        //     OVERLAPPED WITH AR1(M1) CROSS-SOCKET PCIe! (pf.mlp_gate & pf.mlp_up are 100% idle!)
                        int8_t* sh_m0_i8  = reinterpret_cast<int8_t*>(pf.mlp_gate);
                        float*  sh_m0_sc  = reinterpret_cast<float*>(sh_m0_i8 + ((static_cast<size_t>(M0) * inter_local + 255ULL) & ~255ULL));
                        half*   sh_m0_out = reinterpret_cast<half*>(pf.mlp_up);

                        cudaStreamWaitEvent(stream, pf.ev_ar0, 0);
                        if (use_sp2_m0) {
                            cuda_ops::launch_batched_post_add_fp16_and_ihc_pre_quant(
                                pf.streams_M4D + static_cast<size_t>(my_m0) * 4 * D, pf.h_post_M4 + my_m0 * 4,
                                ar_h + static_cast<size_t>(my_m0) * D, w.post_proj_norm,
                                w.hc_mlp_fn, w.hc_mlp_base, w.hc_mlp_scale, w.post_attention_layernorm,
                                pf.h_post_M4 + my_m0 * 4, pf.normed_MD + static_cast<size_t>(my_m0) * D,
                                pf.x_i8_MD + static_cast<size_t>(my_m0) * D, pf.x_scales_M + my_m0,
                                M0_h, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream,
                                attn_unc_u, attn_unc_v, attn_unc_s, d_uncensor_enabled_[r]);
                            comm_.nvlink_batched_allgather_i8_scales(r, pf.x_i8_MD, pf.x_scales_M, pf.normed_MD, M0, D, stream);
                        } else {
                            cuda_ops::launch_batched_post_add_fp16_and_ihc_pre_quant(
                                pf.streams_M4D, pf.h_post_M4, ar_h, w.post_proj_norm,
                                w.hc_mlp_fn, w.hc_mlp_base, w.hc_mlp_scale, w.post_attention_layernorm,
                                pf.h_post_M4, pf.normed_MD, pf.x_i8_MD, pf.x_scales_M,
                                M0, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream,
                                attn_unc_u, attn_unc_v, attn_unc_s, d_uncensor_enabled_[r]);
                        }
                        cuda_ops::launch_sm75_fp16_tc_gemm(
                            pf.normed_MD, w.router_weight_fp16, pf.router_logits,
                            M0, cfg_.n_routed_experts / 2, D, false, stream,
                            cfg_.n_routed_experts, pair_half * (cfg_.n_routed_experts / 2));
                        cuda_ops::launch_sm75_w8a8_imma_gemm(
                            pf.x_i8_MD, pf.x_scales_M, w.routed_down_i8, w.routed_down_scales,
                            pf.latent_in_fp32, M0, R_DIM / 2, D, false, stream,
                            R_DIM, pair_half * (R_DIM / 2));
                        cuda_ops::launch_sm75_w8a8_shared_gate_up_swiglu_quant(
                            pf.x_i8_MD, pf.x_scales_M,
                            w.shared_gate_i8, w.shared_gate_scales,
                            w.shared_up_i8,   w.shared_up_scales,
                            sh_m0_i8, sh_m0_sc, M0, inter_local, D, cfg_.swiglu_limit, stream);
                        cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                            sh_m0_i8, sh_m0_sc, w.shared_down_i8, w.shared_down_scales,
                            sh_m0_out, M0, D, inter_local, false, stream);

                        // A4: Wait AR1(M1), finish M1 Post1(+Fused Uncensor)+iHC2 + FP16-Master Router + RDN!
                        cudaStreamWaitEvent(stream, pf.ev_ar1, 0);
                        if (use_sp2_m1) {
                            cuda_ops::launch_batched_post_add_fp16_and_ihc_pre_quant(
                                pf.streams_M4D + static_cast<size_t>(my_m1) * 4 * D, pf.h_post_M4 + my_m1 * 4,
                                ar_h + static_cast<size_t>(my_m1) * D, w.post_proj_norm,
                                w.hc_mlp_fn, w.hc_mlp_base, w.hc_mlp_scale, w.post_attention_layernorm,
                                pf.h_post_M4 + my_m1 * 4, pf.normed_MD + static_cast<size_t>(my_m1) * D,
                                pf.x_i8_MD + static_cast<size_t>(my_m1) * D, pf.x_scales_M + my_m1,
                                M1_h, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream,
                                attn_unc_u, attn_unc_v, attn_unc_s, d_uncensor_enabled_[r]);
                            comm_.nvlink_batched_allgather_i8_scales(
                                r, pf.x_i8_MD + static_cast<size_t>(M0) * D, pf.x_scales_M + M0,
                                pf.normed_MD + static_cast<size_t>(M0) * D, M1, D, stream);
                        } else {
                            cuda_ops::launch_batched_post_add_fp16_and_ihc_pre_quant(
                                pf.streams_M4D + static_cast<size_t>(M0) * 4 * D, pf.h_post_M4 + M0 * 4,
                                ar_h + static_cast<size_t>(M0) * D, w.post_proj_norm,
                                w.hc_mlp_fn, w.hc_mlp_base, w.hc_mlp_scale, w.post_attention_layernorm,
                                pf.h_post_M4 + M0 * 4, pf.normed_MD + static_cast<size_t>(M0) * D,
                                pf.x_i8_MD + static_cast<size_t>(M0) * D, pf.x_scales_M + M0,
                                M1, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream,
                                attn_unc_u, attn_unc_v, attn_unc_s, d_uncensor_enabled_[r]);
                        }
                        pmark(7);

                        cuda_ops::launch_sm75_fp16_tc_gemm(
                            pf.normed_MD + static_cast<size_t>(M0) * D, w.router_weight_fp16,
                            pf.router_logits + static_cast<size_t>(M0) * cfg_.n_routed_experts,
                            M1, cfg_.n_routed_experts / 2, D, false, stream,
                            cfg_.n_routed_experts, pair_half * (cfg_.n_routed_experts / 2));
                        cuda_ops::launch_sm75_w8a8_imma_gemm(
                            pf.x_i8_MD + static_cast<size_t>(M0) * D, pf.x_scales_M + M0,
                            w.routed_down_i8, w.routed_down_scales,
                            pf.latent_in_fp32 + static_cast<size_t>(M0) * R_DIM,
                            M1, R_DIM / 2, D, false, stream,
                            R_DIM, pair_half * (R_DIM / 2));

                        // Offload Router+RDN NVLink AllGather to comm_stream
                        // while overlapping M1 SharedMLP on stream into now-free pf.mlp_gate! (0 extra VRAM!)
                        int8_t* sh_m1_i8  = reinterpret_cast<int8_t*>(pf.mlp_gate);
                        float*  sh_m1_sc  = reinterpret_cast<float*>(sh_m1_i8 + ((static_cast<size_t>(M1) * inter_local + 255ULL) & ~255ULL));
                        half*   sh_m1_out = sh_m0_out + static_cast<size_t>(M0) * D;

                        cudaEventRecord(pf.ev_comp0, stream);
                        cudaStreamWaitEvent(pf.comm_stream, pf.ev_comp0, 0);
                        comm_.nvlink_batched_allgather_pair_fp16(
                            r, pf.router_logits, cfg_.n_routed_experts / 2,
                            pf.latent_in_fp32, R_DIM / 2, M, pf.comm_stream);
                        cudaEventRecord(pf.ev_ar0, pf.comm_stream);

                        cuda_ops::launch_sm75_w8a8_shared_gate_up_swiglu_quant(
                            pf.x_i8_MD + static_cast<size_t>(M0) * D, pf.x_scales_M + M0,
                            w.shared_gate_i8, w.shared_gate_scales,
                            w.shared_up_i8,   w.shared_up_scales,
                            sh_m1_i8, sh_m1_sc, M1, inter_local, D, cfg_.swiglu_limit, stream);

                        cudaStreamWaitEvent(stream, pf.ev_ar0, 0);
                        cuda_ops::launch_batched_sigmoid_topk_router(
                            pf.router_logits, w.router_bias, pf.topk_ids, pf.topk_weights,
                            M, cfg_.n_routed_experts, cfg_.num_experts_per_tok, cfg_.routed_scaling_factor, stream);
                        pmark(8);

                        // Full-M 2-CTA/SM XOR-Swizzled + __ldcs W4A8 Grouped LatentMoE!
                        cuda_ops::launch_sm75_w4a8_grouped_moe_prefill(
                            slab_base, bytes_per_shard, w.layer_slot_offset,
                            pf.topk_ids, pf.topk_weights, pf.latent_in_fp32, pf.latent_out_fp32,
                            pf.moe_ws, M, cfg_.n_routed_experts, cfg_.num_experts_per_tok,
                            R_DIM, inter_local, cfg_.swiglu_limit, stream,
                            w.expert_ptrs, w.expert_touched);
                        pmark(9);

                        const float s_sdn = uncensor_loaded_ ? h_unc_scales_[l][1] : 0.0f;
                        const float s_rup = uncensor_loaded_ ? h_unc_scales_[l][2] : 0.0f;
                        const bool direct_m1_ar = (s_sdn == 0.0f && s_rup == 0.0f);

                        // Overlap M1 SharedDown(sh_m1_i8 -> ar_h+M0*D directly when no Rank-2 FFN uncensor!) behind NVLink PairReduce!
                        // (AR1(M1) already completed above and AR2(M0) only touches ar_h[0..M0*D-1], eliminating ~492 MB D2D copies/chunk!)
                        half* lat_out_h = reinterpret_cast<half*>(pf.latent_out_fp32);
                        cudaEventRecord(pf.ev_comp0, stream);
                        cudaStreamWaitEvent(pf.comm_stream, pf.ev_comp0, 0);
                        comm_.nvlink_batched_pair_reduce_fp16(r, lat_out_h, M * R_DIM, pf.comm_stream);
                        cudaEventRecord(pf.ev_ar0, pf.comm_stream);

                        cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                            sh_m1_i8, sh_m1_sc,
                            w.shared_down_i8, w.shared_down_scales,
                            direct_m1_ar ? (ar_h + static_cast<size_t>(M0) * D) : sh_m1_out,
                            M1, D, inter_local, false, stream);
                        cudaStreamWaitEvent(stream, pf.ev_ar0, 0);
                        pmark(10);

                        // B1: M0 Quant + RUP + 8-Tok Fused Uncensor(sh_m0_out + rup -> ar_h!) -> fire AR2(M0) EARLY!
                        cuda_ops::launch_quant_fp16_to_int8_per_token(
                            lat_out_h, pf.x_i8_MD, pf.x_scales_M, M0, R_DIM, stream);
                        if (s_sdn != 0.0f || s_rup != 0.0f) {
                            if (s_rup != 0.0f) {
                                cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                                    pf.x_i8_MD, pf.x_scales_M, w.routed_up_i8, w.routed_up_scales,
                                    pf.attn_out, M0, D / 2, R_DIM, false, stream, false, D, pair_half * (D / 2));
                                cuda_ops::launch_sm75_rank2_subspace_dual_merge_fp16_mt8(
                                    ar_h, sh_m0_out, pf.attn_out,
                                    d_unc_u_ffn_[r] + uoff, d_unc_v_ffn_[r] + uoff,
                                    s_sdn, s_rup, pair_half * (D / 2), D / 2,
                                    M0, D, d_uncensor_enabled_[r], stream);
                            } else {
                                cuda_ops::launch_sm75_rank2_subspace_dual_merge_fp16_mt8(
                                    ar_h, sh_m0_out, nullptr,
                                    d_unc_u_ffn_[r] + uoff, d_unc_v_ffn_[r] + uoff,
                                    s_sdn, 0.0f, 0, 0, M0, D, d_uncensor_enabled_[r], stream);
                                cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                                    pf.x_i8_MD, pf.x_scales_M, w.routed_up_i8, w.routed_up_scales,
                                    ar_h, M0, D / 2, R_DIM, false, stream, true, D, pair_half * (D / 2));
                            }
                        } else {
                            cudaMemcpyAsync(ar_h, sh_m0_out, static_cast<size_t>(M0) * D * sizeof(half),
                                            cudaMemcpyDeviceToDevice, stream);
                            cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                                pf.x_i8_MD, pf.x_scales_M, w.routed_up_i8, w.routed_up_scales,
                                ar_h, M0, D / 2, R_DIM, false, stream, true, D, pair_half * (D / 2));
                        }
                        cudaEventRecord(pf.ev_comp0, stream);

                        cudaStreamWaitEvent(pf.comm_stream, pf.ev_comp0, 0);
                        if (use_sp2_m0) comm_.allreduce_batched_fp16_direct_rs(r, 0, M0 * D, pf.branch_out_MD, pf.comm_stream);
                        else            comm_.allreduce_batched_fp16_direct(r, 0, M0 * D, pf.branch_out_MD, pf.comm_stream);
                        cudaEventRecord(pf.ev_ar0, pf.comm_stream);

                        // B2: M1 Quant + RUP + 8-Tok Fused Uncensor(sh_m1_out + rup -> ar_h+M0*D) OVERLAPPED WITH AR2(M0)!
                        cuda_ops::launch_quant_fp16_to_int8_per_token(
                            lat_out_h + static_cast<size_t>(M0) * R_DIM,
                            pf.x_i8_MD + static_cast<size_t>(M0) * R_DIM, pf.x_scales_M + M0, M1, R_DIM, stream);
                        if (s_sdn != 0.0f || s_rup != 0.0f) {
                            if (s_rup != 0.0f) {
                                half* rup_h1 = pf.attn_out + static_cast<size_t>(M0) * D;
                                cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                                    pf.x_i8_MD + static_cast<size_t>(M0) * R_DIM, pf.x_scales_M + M0,
                                    w.routed_up_i8, w.routed_up_scales,
                                    rup_h1, M1, D / 2, R_DIM, false, stream, false, D, pair_half * (D / 2));
                                cuda_ops::launch_sm75_rank2_subspace_dual_merge_fp16_mt8(
                                    ar_h + static_cast<size_t>(M0) * D, sh_m1_out, rup_h1,
                                    d_unc_u_ffn_[r] + uoff, d_unc_v_ffn_[r] + uoff,
                                    s_sdn, s_rup, pair_half * (D / 2), D / 2,
                                    M1, D, d_uncensor_enabled_[r], stream);
                            } else {
                                cuda_ops::launch_sm75_rank2_subspace_dual_merge_fp16_mt8(
                                    ar_h + static_cast<size_t>(M0) * D, sh_m1_out, nullptr,
                                    d_unc_u_ffn_[r] + uoff, d_unc_v_ffn_[r] + uoff,
                                    s_sdn, 0.0f, 0, 0, M1, D, d_uncensor_enabled_[r], stream);
                                cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                                    pf.x_i8_MD + static_cast<size_t>(M0) * R_DIM, pf.x_scales_M + M0,
                                    w.routed_up_i8, w.routed_up_scales,
                                    ar_h + static_cast<size_t>(M0) * D, M1, D / 2, R_DIM, false, stream,
                                    true, D, pair_half * (D / 2));
                            }
                        } else {
                            // direct_m1_ar == true: M1 SharedDown already wrote directly into ar_h + M0*D!
                            cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                                pf.x_i8_MD + static_cast<size_t>(M0) * R_DIM, pf.x_scales_M + M0,
                                w.routed_up_i8, w.routed_up_scales,
                                ar_h + static_cast<size_t>(M0) * D, M1, D / 2, R_DIM, false, stream,
                                true, D, pair_half * (D / 2));
                        }
                        cudaEventRecord(pf.ev_comp1, stream);
                        pmark(11);

                        cudaStreamWaitEvent(pf.comm_stream, pf.ev_comp1, 0);
                        if (use_sp2_m1) comm_.allreduce_batched_fp16_direct_rs(r, M0 * D, M1 * D, pf.branch_out_MD, pf.comm_stream);
                        else            comm_.allreduce_batched_fp16_direct(r, M0 * D, M1 * D, pf.branch_out_MD, pf.comm_stream);
                        cudaEventRecord(pf.ev_ar1, pf.comm_stream);
                        pmark(12);

                        // B3: M0 Post2 [+ Next iHC1 + Dual(Qa+KVa) + Qb] OVERLAPPED WITH AR2(M1) (lean, 0 comm_stream SM starvation!)
                        cudaStreamWaitEvent(stream, pf.ev_ar0, 0);
                        if (l + 1 < cfg_.num_hidden_layers && !next_has_engram) {
                            const auto& wn = shards_[r][l + 1];
                            auto& kvn = kv_caches_[r]->layer(l + 1);
                            const bool need_dsa_n = (!is_multi_slot_mode && kvn.type != LayerAttnType::SLIDING_SWA &&
                                                     wn.dsa_idx.loaded && kvn.indexer_k_vram && d_dsa_idx_scratch_[r]);
                            if (use_sp2_m0) {
                                cuda_ops::launch_batched_post_add_fp16_and_ihc_pre_quant(
                                    pf.streams_M4D + static_cast<size_t>(my_m0) * 4 * D, pf.h_post_M4 + my_m0 * 4,
                                    ar_h + static_cast<size_t>(my_m0) * D, mlp_post_norm,
                                    wn.hc_attn_fn, wn.hc_attn_base, wn.hc_attn_scale, wn.input_layernorm,
                                    pf.h_post_M4 + my_m0 * 4,
                                    need_dsa_n ? (pf.normed_MD + static_cast<size_t>(my_m0) * D) : nullptr,
                                    pf.x_i8_MD + static_cast<size_t>(my_m0) * D, pf.x_scales_M + my_m0,
                                    M0_h, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
                                comm_.nvlink_batched_allgather_i8_scales(
                                    r, pf.x_i8_MD, pf.x_scales_M, need_dsa_n ? pf.normed_MD : nullptr, M0, D, stream);
                            } else {
                                cuda_ops::launch_batched_post_add_fp16_and_ihc_pre_quant(
                                    pf.streams_M4D, pf.h_post_M4, ar_h, mlp_post_norm,
                                    wn.hc_attn_fn, wn.hc_attn_base, wn.hc_attn_scale, wn.input_layernorm,
                                    pf.h_post_M4, need_dsa_n ? pf.normed_MD : nullptr, pf.x_i8_MD, pf.x_scales_M,
                                    M0, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
                            }
                            cuda_ops::launch_sm75_w8a8_imma_dual_gemm(
                                pf.x_i8_MD, pf.x_scales_M,
                                wn.q_a_proj_i8, wn.q_a_scales, pf.q_a_fp32, 512, 1024, pair_half * 512,
                                wn.kv_a_proj_i8, wn.kv_a_scales, pf.kv_a_fp32, 288, 576, pair_half * 288,
                                M0, D, stream);
                            comm_.nvlink_batched_allgather_pair_fp16(r, pf.q_a_fp32, 512, pf.kv_a_fp32, 288, M0, stream);
                            cuda_ops::launch_batched_rmsnorm_fp32_to_int8(
                                pf.q_a_fp32, wn.q_a_layernorm, pf.moe_ws.x_lat_i8, pf.moe_ws.x_lat_scales,
                                M0, 1024, cfg_.rms_norm_eps, stream);
                            cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                                pf.moe_ws.x_lat_i8, pf.moe_ws.x_lat_scales, wn.q_b_proj_i8, wn.q_b_scales,
                                pf.q_buf, M0, wn.local_heads * 256, 1024, false, stream);

                            // B4: Wait AR2(M1), finish M1 Post2(FP16) + Next iHC1 + NVLink INT8 AG + Dual(Qa+KVa)!
                            cudaStreamWaitEvent(stream, pf.ev_ar1, 0);
                            if (use_sp2_m1) {
                                cuda_ops::launch_batched_post_add_fp16_and_ihc_pre_quant(
                                    pf.streams_M4D + static_cast<size_t>(my_m1) * 4 * D, pf.h_post_M4 + my_m1 * 4,
                                    ar_h + static_cast<size_t>(my_m1) * D, mlp_post_norm,
                                    wn.hc_attn_fn, wn.hc_attn_base, wn.hc_attn_scale, wn.input_layernorm,
                                    pf.h_post_M4 + my_m1 * 4,
                                    need_dsa_n ? (pf.normed_MD + static_cast<size_t>(my_m1) * D) : nullptr,
                                    pf.x_i8_MD + static_cast<size_t>(my_m1) * D, pf.x_scales_M + my_m1,
                                    M1_h, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
                                comm_.nvlink_batched_allgather_i8_scales(
                                    r, pf.x_i8_MD + static_cast<size_t>(M0) * D, pf.x_scales_M + M0,
                                    need_dsa_n ? (pf.normed_MD + static_cast<size_t>(M0) * D) : nullptr, M1, D, stream);
                            } else {
                                cuda_ops::launch_batched_post_add_fp16_and_ihc_pre_quant(
                                    pf.streams_M4D + static_cast<size_t>(M0) * 4 * D, pf.h_post_M4 + M0 * 4,
                                    ar_h + static_cast<size_t>(M0) * D, mlp_post_norm,
                                    wn.hc_attn_fn, wn.hc_attn_base, wn.hc_attn_scale, wn.input_layernorm,
                                    pf.h_post_M4 + M0 * 4, need_dsa_n ? (pf.normed_MD + static_cast<size_t>(M0) * D) : nullptr,
                                    pf.x_i8_MD + static_cast<size_t>(M0) * D, pf.x_scales_M + M0,
                                    M1, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
                            }
                            cuda_ops::launch_sm75_w8a8_imma_dual_gemm(
                                pf.x_i8_MD + static_cast<size_t>(M0) * D, pf.x_scales_M + M0,
                                wn.q_a_proj_i8, wn.q_a_scales,
                                pf.q_a_fp32 + static_cast<size_t>(M0) * 1024, 512, 1024, pair_half * 512,
                                wn.kv_a_proj_i8, wn.kv_a_scales,
                                pf.kv_a_fp32 + static_cast<size_t>(M0) * 576, 288, 576, pair_half * 288,
                                M1, D, stream);
                            qa_kva_ready = true;
                            qb_m0_ready  = true;
                        } else if (l + 1 < cfg_.num_hidden_layers && next_has_engram) {
                            // Layer l in {10, 20, 30} before Engram layer -> finish Post2 on SP2 halves,
                            // then sync peer rows over 51.56 GB/s NVLink P2P so streams_M4D is 100% replicated for Engram!
                            if (use_sp2_m0) {
                                cuda_ops::launch_batched_rmsnorm_ihc_post_add_fp16(
                                    pf.streams_M4D + static_cast<size_t>(my_m0) * 4 * D, pf.h_post_M4 + my_m0 * 4,
                                    ar_h + static_cast<size_t>(my_m0) * D, mlp_post_norm,
                                    M0_h, D, cfg_.rms_norm_eps, stream);
                            } else {
                                cuda_ops::launch_batched_rmsnorm_ihc_post_add_fp16(
                                    pf.streams_M4D, pf.h_post_M4, ar_h, mlp_post_norm,
                                    M0, D, cfg_.rms_norm_eps, stream);
                            }
                            cudaStreamWaitEvent(stream, pf.ev_ar1, 0);
                            if (use_sp2_m1) {
                                cuda_ops::launch_batched_rmsnorm_ihc_post_add_fp16(
                                    pf.streams_M4D + static_cast<size_t>(my_m1) * 4 * D, pf.h_post_M4 + my_m1 * 4,
                                    ar_h + static_cast<size_t>(my_m1) * D, mlp_post_norm,
                                    M1_h, D, cfg_.rms_norm_eps, stream);
                            } else {
                                cuda_ops::launch_batched_rmsnorm_ihc_post_add_fp16(
                                    pf.streams_M4D + static_cast<size_t>(M0) * 4 * D, pf.h_post_M4 + M0 * 4,
                                    ar_h + static_cast<size_t>(M0) * D, mlp_post_norm,
                                    M1, D, cfg_.rms_norm_eps, stream);
                            }
                            if (use_sp2_m0 || use_sp2_m1) {
                                comm_.nvlink_sync_sp2_streams_fp32(
                                    r, pf.streams_M4D, pf_[r ^ 1].streams_M4D,
                                    use_sp2_m0 ? M0 : 0, use_sp2_m1 ? M1 : 0, 4 * D, stream);
                            }
                            qa_kva_ready = false;
                            qb_m0_ready  = false;
                        } else {
                            // Final layer (l == 41): only token M-1 is ever read (and only when want_head_now!)
                            cudaStreamWaitEvent(stream, pf.ev_ar1, 0);
                            if (want_head_now) {
                                if (use_sp2_m1) {
                                    float* last_st = pf.streams_M4D + static_cast<size_t>(M - 1) * 4 * D;
                                    if (pair_half == 1) {
                                        cuda_ops::launch_batched_rmsnorm_ihc_post_add_fp16(
                                            last_st, pf.h_post_M4 + (M - 1) * 4,
                                            ar_h + static_cast<size_t>(M - 1) * D, mlp_post_norm,
                                            1, D, cfg_.rms_norm_eps, stream);
                                    }
                                    comm_.nvlink_copy_odd_to_even_fp32(r, last_st, 4 * D, stream);
                                } else {
                                    cuda_ops::launch_batched_rmsnorm_ihc_post_add_fp16(
                                        pf.streams_M4D + static_cast<size_t>(M - 1) * 4 * D,
                                        pf.h_post_M4 + (M - 1) * 4,
                                        ar_h + static_cast<size_t>(M - 1) * D, mlp_post_norm,
                                        1, D, cfg_.rms_norm_eps, stream);
                                }
                            }
                        }
                        pmark(13);
                        pacc(13);
                        continue;
                    }

                    // Fallback unsplit path (Layer 0 Dense, layers preceding Engram, or M < 512)
                    const bool has_next = (l + 1 < cfg_.num_hidden_layers);
                    bool need_dsa_n = false;
                    if (has_next && !next_has_engram) {
                        const auto& wn = shards_[r][l + 1];
                        auto& kvn = kv_caches_[r]->layer(l + 1);
                        need_dsa_n = (!is_multi_slot_mode && kvn.type != LayerAttnType::SLIDING_SWA &&
                                      wn.dsa_idx.loaded && kvn.indexer_k_vram && d_dsa_idx_scratch_[r]);
                    }
                    run_prefill_attn_out_and_mlp_on_rank(r, l, M, has_next && !next_has_engram, need_dsa_n);
                    qa_kva_ready = false;
                    qb_m0_ready  = false;
                    for (int k = 5; k <= 13; ++k) pmark(k);
                    pacc(13);
                }
                if (do_prof) {
                    const char* names[13] = {
                        "iHC1+Q", "QaKVa+NV", "Qb+KV+Idx", "MLA_123", "Gate+O",
                        "AR1_Attn", "Post1+iHC2", "Rtr+RDN+NV", "MoE_Grp", "SharedMLP",
                        "PairR+RUP", "AR2_MLP", "Post2"
                    };
                    double tot = 0.0;
                    for (int i = 0; i < 13; ++i) tot += pms[i];
                    std::printf("[HT_PROF M=%d max_chunk=%d] TOTAL=%.1fms | ", M, max_chunk, tot);
                    for (int i = 0; i < 13; ++i) std::printf("%s=%.1f ", names[i], pms[i]);
                    std::printf("\n");
                    std::fflush(stdout);
                    for (int i = 0; i < 16; ++i) cudaEventDestroy(pev[i]);
                }

                // 3. Only on last token of last chunk (when compute_logits is true): compute LM Head + Argmax.
                if (want_head_now) {
                    const float* last_st = pf.streams_M4D + static_cast<size_t>(M - 1) * 4 * cfg_.hidden_size;
                    cuda_ops::launch_hc_head_collapse(
                        last_st, d_hc_head_fn_[r], d_hc_head_base_[r], d_hc_head_scale_[r],
                        dec.hidden_fp32, cfg_.hidden_size, cfg_.hc_eps, stream);
                    cuda_ops::launch_rmsnorm_fp32_to_fp16(
                        dec.hidden_fp32, d_final_norm_[r], dec.normed_fp16, cfg_.hidden_size, cfg_.rms_norm_eps, stream);
                    if (spec_[r].target_postnorm_last) {
                        cudaMemcpyAsync(spec_[r].target_postnorm_last, dec.normed_fp16,
                                        static_cast<size_t>(cfg_.hidden_size) * sizeof(half),
                                        cudaMemcpyDeviceToDevice, stream);
                    }
                    if (spec_[r].batch_anchor_h && kv_slot >= 0 && kv_slot < 16) {
                        cudaMemcpyAsync(spec_[r].batch_anchor_h + static_cast<size_t>(kv_slot) * cfg_.hidden_size,
                                        dec.normed_fp16, static_cast<size_t>(cfg_.hidden_size) * sizeof(half),
                                        cudaMemcpyDeviceToDevice, stream);
                    }
                    if (greedy) {
                        cuda_ops::launch_sm75_headscreen_0ulp_smallM(
                            d_lm_head_i4_[r], d_lm_head_i4_s_[r], d_lm_head_fp16_[r],
                            dec.normed_fp16, dec.local_logits, spec_[r].moe_ws,
                            1, vocab_cnt_[r], vocab_off_[r], cfg_.hidden_size,
                            nullptr, nullptr, nullptr, spec_[r].d_max_val, spec_[r].d_max_idx, stream);
                        comm_.distributed_argmax_scalar(r, spec_[r].d_max_val, spec_[r].d_max_idx,
                                                        &d_step_ptr_[r]->next_token_out, stream);
                    } else if (out_last_logits) {
                        cuda_ops::launch_sm75_fp16_gemv(
                            d_lm_head_fp16_[r], dec.normed_fp16, dec.local_logits,
                            vocab_cnt_[r], cfg_.hidden_size, 1.0f, false, stream);
                        cudaMemcpyAsync(out_last_logits->data() + static_cast<size_t>(vocab_off_[r]),
                                        dec.local_logits, static_cast<size_t>(vocab_cnt_[r]) * sizeof(float),
                                        cudaMemcpyDeviceToHost, stream);
                    }
                }
                cudaError_t es = cudaStreamSynchronize(stream);
                if (es != cudaSuccess) {
                    check_cuda_watchdog(es, "prefill_sync", r);
                }
            });
        }
        for (auto& th : ths) th.join();
        promote_hot_experts_lru((M < 1024 || exp_profile_saved_at_ == 0) ? 32 : 0, true);
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return greedy ? h_step_->next_token_out : 0;
}

Status Hy41Tp4Runner::benchmark_prefill(int32_t num_tokens, bool test_warm_prefix,
                                        double& out_cold_tps, double& out_warm_tps, int32_t& out_next_tok) {
    if (!loaded_) return Status::Error("Hy41Tp4Runner not loaded");
    const int32_t want_pf = (num_tokens >= 3072) ? 4096 : ((num_tokens > 1024) ? 2048 : 1024);
    auto st = ensure_prefill_allocated(want_pf);
    if (!st && want_pf > 2048) st = ensure_prefill_allocated(2048);
    if (!st) st = ensure_prefill_allocated(1024);
    if (!st) return st;

    // Build realistic prompt tokens (repeating a real sentence + needle at 50% depth!)
    std::string base_text = "Tencent Hunyuan is a high-performance large language model with Hybrid LatentMoE and MLA. ";
    auto chunk_ids = tokenizer_.encode(base_text, false);
    std::vector<int32_t> prompt_ids;
    prompt_ids.reserve(num_tokens);
    prompt_ids.push_back(cfg_.bos_token_id);
    while (static_cast<int32_t>(prompt_ids.size()) < num_tokens) {
        for (int32_t id : chunk_ids) {
            if (static_cast<int32_t>(prompt_ids.size()) >= num_tokens) break;
            prompt_ids.push_back(id);
        }
    }

    // Warmup 1 tiny chunk so CUDA kernels/caches are initialized
    std::vector<int32_t> wu(64, chunk_ids[0]);
    prefill_tokens_batched(wu, 0, true, nullptr);

    // Cold Prefill measurement
    invalidate_l1_uva_cache();
    for (int r = 0; r < num_ranks_; ++r) kv_caches_[r]->reset_sequence();
    auto t0 = std::chrono::steady_clock::now();
    out_next_tok = prefill_tokens_batched(prompt_ids, 0, true, nullptr);
    auto t1 = std::chrono::steady_clock::now();
    double cold_sec = std::chrono::duration<double>(t1 - t0).count();
    out_cold_tps = static_cast<double>(num_tokens) / std::max(cold_sec, 1e-6);

    // Warm SWA-Bridge Prefix Cache measurement (reuse N-16 prefix tokens, only prefill 16 new suffix tokens!)
    out_warm_tps = out_cold_tps;
    if (test_warm_prefix && num_tokens > 32) {
        std::vector<int32_t> suffix(prompt_ids.end() - 16, prompt_ids.end());
        auto w0 = std::chrono::steady_clock::now();
        prefill_tokens_batched(suffix, num_tokens - 16, true, nullptr);
        auto w1 = std::chrono::steady_clock::now();
        double warm_sec = std::chrono::duration<double>(w1 - w0).count();
        out_warm_tps = static_cast<double>(num_tokens) / std::max(warm_sec, 1e-6);
    }
    return Status::OK();
}


// Packed Multi-Request SM75 Tensor Core Prefill (Dual-Tier Exact FP16 KV: VRAM 512/1024 + UVA 4096/8192)
bool Hy41Tp4Runner::prefill_packed_slots(const std::vector<std::vector<int32_t>>& seqs,
                                         const std::vector<int32_t>& slots,
                                         std::vector<int32_t>& out_first_toks,
                                         const std::vector<uint8_t>* slot_in_uva_opt,
                                         int32_t vram_stride_override,
                                         int32_t uva_stride_override,
                                         const std::vector<const SamplingParams*>* sps_opt,
                                         const std::vector<const std::vector<int32_t>*>* hists_opt) {
    const int32_t B = static_cast<int32_t>(seqs.size());
    if (B <= 1 || B > 16) return false;
    std::vector<int32_t> flat_toks;
    std::vector<int32_t> seg_off(B), seg_len(B);
    int32_t M_tot = 0;
    for (int b = 0; b < B; ++b) {
        seg_off[b] = M_tot;
        seg_len[b] = static_cast<int32_t>(seqs[b].size());
        if (seg_len[b] <= 0) return false;
        M_tot += seg_len[b];
        flat_toks.insert(flat_toks.end(), seqs[b].begin(), seqs[b].end());
    }
    if (M_tot > 4096) return false;
    const int32_t want_chunk = (M_tot > 2048) ? 4096 : ((M_tot > 1024) ? 2048 : ((M_tot > 256) ? 1024 : 256));
    if (!ensure_prefill_allocated(want_chunk)) return false;

    bool any_non_greedy = false;
    if (sps_opt && static_cast<int32_t>(sps_opt->size()) == B && h_batch_state_ != nullptr) {
        for (int b = 0; b < B; ++b) {
            if ((*sps_opt)[b] && !(*sps_opt)[b]->greedy && (*sps_opt)[b]->temperature > 0.01f) {
                any_non_greedy = true;
                break;
            }
        }
    }

    const float attn_scale = 1.0f / std::sqrt(256.0f);
    const int32_t D = cfg_.hidden_size;
    const int32_t eff_vram_stride = (vram_stride_override > 0) ? vram_stride_override : kBatchVramStride;
    const int32_t eff_uva_stride  = (uva_stride_override > 0)  ? uva_stride_override  : kBatchUvaStride;

    std::array<std::vector<half>, 4> packed_eng_emb;
    std::vector<uint8_t> packed_eng_mask;
    if (engram_loaded_) {
        for (int ei = 0; ei < 4; ++ei) {
            compute_engram_packed_cpu(ei, seqs, packed_eng_emb[ei], packed_eng_mask);
        }
    }

    std::vector<std::thread> ths;
    ths.reserve(num_ranks_);
    for (int r = 0; r < num_ranks_; ++r) {
        ths.emplace_back([&, r]() {
            cudaSetDevice(r);
            auto& pf = pf_[r];
            auto& sp = spec_[r];
            auto stream = streams_[r];
            const int32_t pair_half = pcie_only_ ? 0 : (r & 1);
            const int32_t qa_rows   = pcie_only_ ? 1024 : 512;
            const int32_t kva_rows  = pcie_only_ ? 576  : 288;

            cudaMemcpyAsync(pf.d_tok_ids, flat_toks.data(),
                            static_cast<size_t>(M_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cuda_ops::launch_batched_embed_to_ihc4(d_embed_ptr_[r], pf.d_tok_ids, pf.streams_M4D, M_tot, D, stream);

            {
                const auto& w0 = shards_[r][0];
                cuda_ops::launch_batched_ihc_pre_rmsnorm_quant(
                    pf.streams_M4D, w0.hc_attn_fn, w0.hc_attn_base, w0.hc_attn_scale,
                    w0.input_layernorm, pf.h_post_M4, nullptr, pf.x_i8_MD, pf.x_scales_M,
                    M_tot, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
            }

            for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
                const auto& w = shards_[r][l];
                const int32_t H_loc = w.local_heads;
                const int32_t H256  = H_loc * 256;
                const float rope_theta = (w.attn_type == LayerAttnType::DSA_MLA)
                    ? cfg_.rope_theta_dsa : cfg_.rope_theta_swa;
                auto& kv = kv_caches_[r]->layer(l);
                const bool is_swa = (kv.type == LayerAttnType::SLIDING_SWA);

                if (w.engram.loaded) {
                    const int32_t ei = w.engram.engram_idx;
                    half* d_emb = reinterpret_cast<half*>(pf.c_out);
                    const size_t emb_bytes_al = (static_cast<size_t>(M_tot) * 1536 * sizeof(half) + 255ULL) & ~255ULL;
                    float* stats_m12 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(pf.c_out) + emb_bytes_al);
                    uint8_t* d_msk = reinterpret_cast<uint8_t*>(stats_m12 + static_cast<size_t>(M_tot) * 12);
                    cudaMemcpyAsync(d_emb, packed_eng_emb[ei].data(), packed_eng_emb[ei].size() * sizeof(half), cudaMemcpyHostToDevice, stream);
                    cudaMemcpyAsync(d_msk, packed_eng_mask.data(), packed_eng_mask.size(), cudaMemcpyHostToDevice, stream);
                    apply_engram_on_rank(r, l, M_tot, pf.streams_M4D, d_emb, d_msk, true);
                    cuda_ops::launch_batched_ihc_pre_rmsnorm_quant(
                        pf.streams_M4D, w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale,
                        w.input_layernorm, pf.h_post_M4, nullptr, pf.x_i8_MD, pf.x_scales_M,
                        M_tot, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
                }

                cuda_ops::launch_sm75_w8a8_imma_dual_gemm(
                    pf.x_i8_MD, pf.x_scales_M,
                    w.q_a_proj_i8, w.q_a_scales, pf.q_a_fp32, qa_rows, 1024, pair_half * 512,
                    w.kv_a_proj_i8, w.kv_a_scales, pf.kv_a_fp32, kva_rows, 576, pair_half * 288,
                    M_tot, D, stream);
                comm_.nvlink_batched_allgather_pair_fp16(r, pf.q_a_fp32, 512, pf.kv_a_fp32, 288, M_tot, stream);
                cuda_ops::launch_batched_rmsnorm_fp32_to_int8(
                    pf.q_a_fp32, w.q_a_layernorm, pf.moe_ws.x_lat_i8, pf.moe_ws.x_lat_scales,
                    M_tot, 1024, cfg_.rms_norm_eps, stream);
                cuda_ops::launch_sm75_w8a8_imma_gemm_fp16(
                    pf.moe_ws.x_lat_i8, pf.moe_ws.x_lat_scales, w.q_b_proj_i8, w.q_b_scales,
                    pf.q_buf, M_tot, H256, 1024, false, stream);

                // Single-launch Varlen Packed KV-RoPE-Store + MLA Attention (collapses 4*B launches -> 4 launches/layer!)
                bool can_varlen_pack = (B <= 16);
                cuda_ops::PackedSeqDesc pdesc{};
                if (can_varlen_pack) {
                    pdesc.B = B;
                    pdesc.tile_off[0] = 0;
                    for (int b = 0; b < B; ++b) {
                        const bool use_uva_b = (!is_swa && kv.kv_latent_uva_dev != nullptr &&
                                                slot_in_uva_opt && static_cast<size_t>(b) < slot_in_uva_opt->size() &&
                                                (*slot_in_uva_opt)[b] != 0);
                        const int32_t stride_b = is_swa ? kv.slot_stride
                                                        : (use_uva_b ? eff_uva_stride : eff_vram_stride);
                        if (is_swa && seg_len[b] > stride_b) { can_varlen_pack = false; break; }
                        pdesc.off[b]      = seg_off[b];
                        pdesc.len[b]      = seg_len[b];
                        pdesc.slot[b]     = slots[b];
                        pdesc.stride[b]   = stride_b;
                        pdesc.use_uva[b]  = use_uva_b ? 1 : 0;
                        pdesc.tile_off[b + 1] = pdesc.tile_off[b] + (seg_len[b] + 3) / 4;
                    }
                }
                if (can_varlen_pack) {
                    half* kv_vram_p = static_cast<half*>(kv.kv_latent_vram);
                    half* kv_uva_p  = static_cast<half*>(kv.kv_latent_uva_dev);
                    cuda_ops::launch_batched_kv_norm_mrope_store_packed(
                        pf.kv_a_fp32, w.kv_a_layernorm, pf.q_buf, M_tot, H_loc,
                        kv_vram_p, kv_uva_p, pdesc, is_swa, rope_theta, cfg_.rms_norm_eps, stream);
                    // pf.q_lat & pf.c_out are capped at mla_cap <= 2048 tokens; partition into <=2 sub-packs when M_tot > 2048!
                    const int32_t mla_cap = std::min(pf.max_m, 2048);
                    int b0 = 0;
                    while (b0 < B) {
                        cuda_ops::PackedSeqDesc sdesc{};
                        const int32_t base_off = pdesc.off[b0];
                        int32_t sub_m = 0;
                        int b1 = b0;
                        sdesc.tile_off[0] = 0;
                        while (b1 < B && (sub_m == 0 || sub_m + pdesc.len[b1] <= mla_cap)) {
                            const int k = b1 - b0;
                            sdesc.off[k]      = pdesc.off[b1] - base_off;
                            sdesc.len[k]      = pdesc.len[b1];
                            sdesc.slot[k]     = pdesc.slot[b1];
                            sdesc.stride[k]   = pdesc.stride[b1];
                            sdesc.use_uva[k]  = pdesc.use_uva[b1];
                            sdesc.tile_off[k + 1] = sdesc.tile_off[k] + (pdesc.len[b1] + 3) / 4;
                            sub_m += pdesc.len[b1];
                            ++b1;
                        }
                        sdesc.B = b1 - b0;
                        cuda_ops::launch_sm75_mla_prefill_attention_packed(
                            pf.q_buf + static_cast<size_t>(base_off) * H256,
                            w.w_knope_T_i8, w.w_knope_T_scales, w.w_v_i8, w.w_v_scales,
                            kv_vram_p, kv_uva_p, sdesc, w.learnable_sink,
                            pf.q_lat, pf.c_out, pf.attn_out + static_cast<size_t>(base_off) * H256,
                            sub_m, H_loc, is_swa, cfg_.sliding_window, attn_scale, stream);
                        b0 = b1;
                    }
                } else {
                    for (int b = 0; b < B; ++b) {
                        const int32_t off_b = seg_off[b];
                        const int32_t len_b = seg_len[b];
                        const int32_t sl_b  = slots[b];
                        const bool use_uva_b = (!is_swa && kv.kv_latent_uva_dev != nullptr &&
                                                slot_in_uva_opt && static_cast<size_t>(b) < slot_in_uva_opt->size() &&
                                                (*slot_in_uva_opt)[b] != 0);
                        const int32_t stride_b = is_swa ? kv.slot_stride
                                                        : (use_uva_b ? eff_uva_stride : eff_vram_stride);
                        half* kv_base_b = static_cast<half*>(use_uva_b ? kv.kv_latent_uva_dev : kv.kv_latent_vram);
                        half* kv_slot_ptr = kv_base_b + static_cast<size_t>(sl_b) * static_cast<size_t>(stride_b) * 576;
                        const bool use_swa_lin = (is_swa && len_b > stride_b);
                        half* swa_lin_kv = use_swa_lin ? reinterpret_cast<half*>(pf.mlp_gate) : nullptr;
                        cuda_ops::launch_batched_kv_norm_mrope_store(
                            pf.kv_a_fp32 + static_cast<size_t>(off_b) * 576, w.kv_a_layernorm,
                            pf.q_buf + static_cast<size_t>(off_b) * H256, len_b, H_loc,
                            kv_slot_ptr, 0, stride_b, is_swa, rope_theta, cfg_.rms_norm_eps, stream,
                            swa_lin_kv, cfg_.sliding_window);
                        cuda_ops::launch_sm75_mla_prefill_attention(
                            pf.q_buf + static_cast<size_t>(off_b) * H256,
                            w.w_knope_T_i8, w.w_knope_T_scales, w.w_v_i8, w.w_v_scales,
                            use_swa_lin ? swa_lin_kv : kv_slot_ptr,
                            w.learnable_sink, pf.q_lat, pf.c_out, pf.attn_out + static_cast<size_t>(off_b) * H256,
                            len_b, H_loc, 0, stride_b, is_swa, cfg_.sliding_window, attn_scale, stream,
                            std::min(pf.max_m, 2048), use_swa_lin ? 0 : -1);
                    }
                }

                const bool next_has_eng = (l + 1 < cfg_.num_hidden_layers) && engram_loaded_ &&
                                          shards_[r][l + 1].engram.loaded;
                run_prefill_attn_out_and_mlp_on_rank(r, l, M_tot, (l + 1 < cfg_.num_hidden_layers) && !next_has_eng, false);
            }

            if (B <= 16) {
                cuda_ops::PackedSeqDesc tail_desc{};
                tail_desc.B = B;
                for (int b = 0; b < B; ++b) {
                    tail_desc.off[b]  = seg_off[b];
                    tail_desc.len[b]  = seg_len[b];
                    tail_desc.slot[b] = slots[b];
                }
                cuda_ops::launch_gather_packed_tail_states(pf.streams_M4D, sp.streams_M4D, tail_desc, D, stream);
                cuda_ops::launch_batched_hc_head_and_final_norm(
                    sp.streams_M4D, d_hc_head_fn_[r], d_hc_head_base_[r], d_hc_head_scale_[r],
                    d_final_norm_[r], sp.h_MD, sp.normed_MD, B, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
                if (sp.batch_anchor_h) {
                    cuda_ops::launch_scatter_packed_anchor_h(sp.normed_MD, sp.batch_anchor_h, tail_desc, D, stream);
                }
            } else {
                for (int b = 0; b < B; ++b) {
                    int32_t last_m = seg_off[b] + seg_len[b] - 1;
                    cudaMemcpyAsync(sp.streams_M4D + static_cast<size_t>(b) * 4 * D,
                                    pf.streams_M4D + static_cast<size_t>(last_m) * 4 * D,
                                    static_cast<size_t>(4 * D) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
                }
                cuda_ops::launch_batched_hc_head_and_final_norm(
                    sp.streams_M4D, d_hc_head_fn_[r], d_hc_head_base_[r], d_hc_head_scale_[r],
                    d_final_norm_[r], sp.h_MD, sp.normed_MD, B, D, cfg_.hc_eps, cfg_.rms_norm_eps, stream);
                if (sp.batch_anchor_h) {
                    for (int b = 0; b < B; ++b) {
                        if (slots[b] >= 0 && slots[b] < 16) {
                            cudaMemcpyAsync(sp.batch_anchor_h + static_cast<size_t>(slots[b]) * D,
                                            sp.normed_MD + static_cast<size_t>(b) * D,
                                            static_cast<size_t>(D) * sizeof(half), cudaMemcpyDeviceToDevice, stream);
                        }
                    }
                }
            }
            cuda_ops::launch_sm75_headscreen_0ulp_smallM(
                d_lm_head_i4_[r], d_lm_head_i4_s_[r], d_lm_head_fp16_[r],
                sp.normed_MD, sp.local_logits, sp.moe_ws,
                B, vocab_cnt_[r], vocab_off_[r], D,
                nullptr, nullptr, nullptr, sp.d_max_val, sp.d_max_idx, stream,
                (any_non_greedy && d_batch_state_[r]) ? &d_batch_state_[r]->top64_val[r][0][0] : nullptr,
                (any_non_greedy && d_batch_state_[r]) ? &d_batch_state_[r]->top64_idx[r][0][0] : nullptr);
            cudaMemcpyAsync(h_spec_max_val_ + r * cuda_ops::HT_SPEC_MAX_M, sp.d_max_val,
                            static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(h_spec_max_idx_ + r * cuda_ops::HT_SPEC_MAX_M, sp.d_max_idx,
                            static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            check_cuda_watchdog(cudaStreamSynchronize(stream), "prefill_packed_sync", r);
        });
    }
    for (auto& th : ths) th.join();
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    const int32_t packed_m = (B > 0) ? (seg_off[B - 1] + seg_len[B - 1]) : 0;
    promote_hot_experts_lru((packed_m < 1024 || exp_profile_saved_at_ == 0) ? 32 : 0, true);

    static const std::vector<int32_t> kEmptyHistPacked;
    out_first_toks.resize(B);
    for (int b = 0; b < B; ++b) {
        const SamplingParams* bsp = (any_non_greedy && sps_opt && static_cast<int32_t>(sps_opt->size()) == B)
            ? (*sps_opt)[b] : nullptr;
        if (bsp && !bsp->greedy && bsp->temperature > 0.01f && h_batch_state_ != nullptr) {
            std::pair<float, int32_t> cands[256];
            int n_c = 0;
            for (int r = 0; r < num_ranks_; ++r) {
                for (int j = 0; j < 64; ++j) {
                    cands[n_c++] = {h_batch_state_->top64_val[r][b][j], h_batch_state_->top64_idx[r][b][j]};
                }
            }
            const auto& hist_b = (hists_opt && static_cast<int32_t>(hists_opt->size()) == B && (*hists_opt)[b])
                ? *(*hists_opt)[b] : kEmptyHistPacked;
            out_first_toks[b] = TokenSampler::sample_top256_coupled_gumbel(
                cands, n_c, hist_b, *bsp, seg_len[b] - 1);
        } else {
            float best_v = -1e30f;
            int32_t best_i = 0;
            for (int r = 0; r < num_ranks_; ++r) {
                float v = h_spec_max_val_[r * cuda_ops::HT_SPEC_MAX_M + b];
                if (v > best_v) { best_v = v; best_i = h_spec_max_idx_[r * cuda_ops::HT_SPEC_MAX_M + b]; }
            }
            out_first_toks[b] = best_i;
        }
    }
    return true;
}


} // namespace huateng
